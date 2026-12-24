//! The Nelder–Mead simplex and its step.

use coeus_core::FloatElement;

use super::amoeba::Amoeba;
use super::coefficients::{Coefficients, SimplexRule};
use super::evaluate::Counted;
use super::observer::{IterationEvent, Observer};
use super::report::MinimizerError;
use crate::objective::{Objective, ObjectiveScalar};

/// `f` at the scaled `point`, through the `unscaled` buffer.
fn value_at<T, P>(
    counted: &mut Counted<'_, P>,
    (unscaled, scales): (&mut [T], &[T]),
    point: &[T],
    iteration: usize,
) -> Result<T, MinimizerError>
where
    T: ObjectiveScalar,
    P: Objective<T> + ?Sized,
{
    for ((slot, x), scale) in unscaled.iter_mut().zip(point).zip(scales) {
        *slot = *x / *scale;
    }
    counted.value(unscaled, iteration)
}

/// `target = from + λ(to − from)`.
fn blend<T: ObjectiveScalar>(target: &mut [T], from: &[T], to: &[T], lambda: T) {
    for ((slot, start), end) in target.iter_mut().zip(from).zip(to) {
        *slot = *start + lambda * (*end - *start);
    }
}

#[derive(Clone, Copy)]
enum Trial {
    First,
    Second,
}

/// Which point a contraction pulls the centroid toward.
#[derive(Clone, Copy)]
enum Toward {
    /// The reflection (an outside contraction).
    Reflection,
    /// The worst vertex (an inside contraction).
    Worst,
}

/// `n + 1` vertices in scaled coordinates, row `i` at `i * n..(i + 1) * n`,
/// kept sorted by value so row 0 is the best.
pub(crate) struct Simplex<'s, T> {
    vertices: Vec<T>,
    values: Vec<T>,
    n: usize,
    scales: &'s [T],
    centroid: Vec<T>,
    first: Vec<T>,
    second: Vec<T>,
    unscaled: Vec<T>,
}

impl<'s, T: ObjectiveScalar> Simplex<'s, T> {
    /// A simplex whose best vertex will start at `start`.
    pub(crate) fn new(start: &[T], scales: &'s [T]) -> Self {
        let n = start.len();
        Self {
            vertices: start.repeat(n + 1),
            values: vec![T::ZERO; n + 1],
            n,
            scales,
            centroid: vec![T::ZERO; n],
            first: vec![T::ZERO; n],
            second: vec![T::ZERO; n],
            unscaled: vec![T::ZERO; n],
        }
    }

    pub(crate) fn best(&self) -> &[T] {
        &self.vertices[..self.n]
    }

    pub(crate) fn best_value(&self) -> T {
        self.values[0]
    }

    /// `vnl_amoeba`'s simplex diameter: the largest scaled infinity-norm gap
    /// between vertices adjacent in value order.
    pub(crate) fn size(&self) -> T {
        let n = self.n.max(1);
        self.vertices
            .chunks_exact(n)
            .zip(self.vertices.chunks_exact(n).skip(1))
            .flat_map(|(row, next)| row.iter().zip(next))
            .map(|(x, y)| (*x - *y).abs_val())
            .fold(
                T::ZERO,
                |largest, gap| if gap > largest { gap } else { largest },
            )
    }

    /// Run from the stored start with `delta` until a tolerance, `budget`
    /// step evaluations or the observer stops it: `Some(true)` converged,
    /// `Some(false)` out of budget, `None` stopped by the observer.
    pub(crate) fn run<P, O>(
        &mut self,
        optimizer: &Amoeba<T>,
        delta: &[T],
        (counted, budget): (&mut Counted<'_, P>, usize),
        iteration: &mut usize,
        observer: &mut O,
    ) -> Result<Option<bool>, MinimizerError>
    where
        P: Objective<T> + ?Sized,
        O: Observer<T>,
    {
        let n = self.n;
        for row in 0..=n {
            if row > 0 {
                self.vertices[row * n + row - 1] += delta[row - 1];
            }
            self.values[row] = value_at(
                counted,
                (&mut self.unscaled, self.scales),
                &self.vertices[row * n..(row + 1) * n],
                *iteration,
            )?;
        }
        self.sort_from(1);
        let charged_from = counted.evaluations;
        loop {
            let spread = self.values[n] - self.values[0];
            if self.size() < optimizer.parameters_convergence_tolerance
                && spread < optimizer.function_convergence_tolerance
            {
                return Ok(Some(true));
            }
            if counted.evaluations - charged_from >= budget {
                return Ok(Some(false));
            }
            self.step(optimizer, counted, *iteration)?;
            let event = IterationEvent {
                iteration: *iteration,
                value: self.values[0],
                parameters: &self.vertices[..n],
                step: self.size(),
            };
            *iteration += 1;
            if observer.observe(&event).is_break() {
                return Ok(None);
            }
        }
    }

    /// One step: reflect, then expand, contract or shrink under the rule.
    fn step<P: Objective<T> + ?Sized>(
        &mut self,
        optimizer: &Amoeba<T>,
        counted: &mut Counted<'_, P>,
        iteration: usize,
    ) -> Result<(), MinimizerError> {
        let n = self.n;
        let coefficients = &optimizer.coefficients;
        let count = <T as FloatElement>::from_f64(n as f64);
        for j in 0..n {
            self.centroid[j] =
                (0..n).fold(T::ZERO, |sum, row| sum + self.vertices[row * n + j]) / count;
        }
        let worst_vertex = &self.vertices[n * n..];
        blend(
            &mut self.first,
            &self.centroid,
            worst_vertex,
            T::ZERO - coefficients.reflection,
        );
        let reflected = self.trial_value(Trial::First, counted, iteration)?;
        let accepted = match optimizer.rule {
            SimplexRule::Lagarias => self.lagarias(coefficients, reflected, counted, iteration)?,
            SimplexRule::Vnl => self.vnl(coefficients, reflected, counted, iteration)?,
        };
        if let Some((trial, value)) = accepted {
            let point = match trial {
                Trial::First => &self.first,
                Trial::Second => &self.second,
            };
            self.vertices[n * n..].copy_from_slice(point);
            self.values[n] = value;
            self.sort_from(n);
            return Ok(());
        }
        for row in 1..=n {
            for j in 0..n {
                let best = self.vertices[j];
                let entry = &mut self.vertices[row * n + j];
                *entry = best + coefficients.shrink * (*entry - best);
            }
            self.values[row] = value_at(
                counted,
                (&mut self.unscaled, self.scales),
                &self.vertices[row * n..(row + 1) * n],
                iteration,
            )?;
        }
        self.sort_from(1);
        Ok(())
    }

    /// Lagarias et al.'s choice after the reflection; `None` shrinks.
    fn lagarias<P: Objective<T> + ?Sized>(
        &mut self,
        coefficients: &Coefficients<T>,
        reflected: T,
        counted: &mut Counted<'_, P>,
        iteration: usize,
    ) -> Result<Option<(Trial, T)>, MinimizerError> {
        let n = self.n;
        let worst = self.values[n];
        Ok(if reflected < self.values[0] {
            let expanded = self.expansion(coefficients, counted, iteration)?;
            if expanded < reflected {
                Some((Trial::Second, expanded))
            } else {
                Some((Trial::First, reflected))
            }
        } else if n > 0 && reflected < self.values[n - 1] {
            Some((Trial::First, reflected))
        } else if reflected < worst {
            let outside = self.contraction(coefficients, Toward::Reflection, counted, iteration)?;
            (outside <= reflected).then_some((Trial::Second, outside))
        } else {
            let inside = self.contraction(coefficients, Toward::Worst, counted, iteration)?;
            (inside < worst).then_some((Trial::Second, inside))
        })
    }

    /// `vnl_amoeba`'s choice after the reflection; `None` shrinks.
    fn vnl<P: Objective<T> + ?Sized>(
        &mut self,
        coefficients: &Coefficients<T>,
        reflected: T,
        counted: &mut Counted<'_, P>,
        iteration: usize,
    ) -> Result<Option<(Trial, T)>, MinimizerError> {
        let n = self.n;
        let best = self.values[0];
        if n > 0 && reflected < self.values[n - 1] {
            if reflected < best {
                let expanded = self.expansion(coefficients, counted, iteration)?;
                if expanded < best {
                    return Ok(Some((Trial::Second, expanded)));
                }
            }
            return Ok(Some((Trial::First, reflected)));
        }
        let toward = if reflected < self.values[n] {
            Toward::Reflection
        } else {
            Toward::Worst
        };
        let contracted = self.contraction(coefficients, toward, counted, iteration)?;
        Ok((contracted < best).then_some((Trial::Second, contracted)))
    }

    /// `f` at the expansion `c + χ(r − c)` of the reflection, held in the
    /// second trial.
    fn expansion<P: Objective<T> + ?Sized>(
        &mut self,
        coefficients: &Coefficients<T>,
        counted: &mut Counted<'_, P>,
        iteration: usize,
    ) -> Result<T, MinimizerError> {
        blend(
            &mut self.second,
            &self.centroid,
            &self.first,
            coefficients.expansion,
        );
        self.trial_value(Trial::Second, counted, iteration)
    }

    /// `f` at the contraction `c + γ(v − c)` toward `toward`, held in the
    /// second trial.
    fn contraction<P: Objective<T> + ?Sized>(
        &mut self,
        coefficients: &Coefficients<T>,
        toward: Toward,
        counted: &mut Counted<'_, P>,
        iteration: usize,
    ) -> Result<T, MinimizerError> {
        let n = self.n;
        let target = match toward {
            Toward::Reflection => &self.first,
            Toward::Worst => &self.vertices[n * n..],
        };
        blend(
            &mut self.second,
            &self.centroid,
            target,
            coefficients.contraction,
        );
        self.trial_value(Trial::Second, counted, iteration)
    }

    fn trial_value<P: Objective<T> + ?Sized>(
        &mut self,
        trial: Trial,
        counted: &mut Counted<'_, P>,
        iteration: usize,
    ) -> Result<T, MinimizerError> {
        let point = match trial {
            Trial::First => &self.first,
            Trial::Second => &self.second,
        };
        value_at(counted, (&mut self.unscaled, self.scales), point, iteration)
    }

    /// Insertion-sort rows `from..=n` into the sorted prefix; a tie keeps the
    /// older vertex first (Lagarias et al.'s tie rule).
    fn sort_from(&mut self, from: usize) {
        let n = self.n;
        for start in from..=n {
            let mut row = start;
            while row > 0 && self.values[row] < self.values[row - 1] {
                self.values.swap(row, row - 1);
                for j in 0..n {
                    self.vertices.swap(row * n + j, (row - 1) * n + j);
                }
                row -= 1;
            }
        }
    }
}
