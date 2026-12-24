//! The Nelder–Mead simplex and its step.

use coeus_core::FloatElement;

use super::amoeba::Amoeba;
use super::coefficients::Coefficients;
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

    /// The largest scaled infinity-norm distance from the best vertex.
    pub(crate) fn size(&self) -> T {
        let (best, rest) = self.vertices.split_at(self.n);
        rest.chunks_exact(self.n.max(1))
            .flat_map(|row| row.iter().zip(best))
            .map(|(x, b)| (*x - *b).abs_val())
            .fold(
                T::ZERO,
                |largest, gap| if gap > largest { gap } else { largest },
            )
    }

    /// Run from the stored start with `delta` until a tolerance, the shared
    /// iteration cap or the observer stops it: `Some(true)` converged,
    /// `Some(false)` capped, `None` stopped by the observer.
    pub(crate) fn run<P, O>(
        &mut self,
        optimizer: &Amoeba<T>,
        delta: &[T],
        counted: &mut Counted<'_, P>,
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
        loop {
            let spread = self.values[n] - self.values[0];
            if self.size() <= optimizer.parameters_convergence_tolerance
                && spread <= optimizer.function_convergence_tolerance
            {
                return Ok(Some(true));
            }
            if *iteration >= optimizer.max_iterations {
                return Ok(Some(false));
            }
            self.step(&optimizer.coefficients, counted, *iteration)?;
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

    /// One Lagarias et al. step: reflect, then expand, contract or shrink.
    fn step<P: Objective<T> + ?Sized>(
        &mut self,
        coefficients: &Coefficients<T>,
        counted: &mut Counted<'_, P>,
        iteration: usize,
    ) -> Result<(), MinimizerError> {
        let n = self.n;
        let count = <T as FloatElement>::from_f64(n as f64);
        for j in 0..n {
            self.centroid[j] =
                (0..n).fold(T::ZERO, |sum, row| sum + self.vertices[row * n + j]) / count;
        }
        let worst = self.values[n];
        let (centroid, worst_vertex) = (&self.centroid, &self.vertices[n * n..]);
        blend(
            &mut self.first,
            centroid,
            worst_vertex,
            T::ZERO - coefficients.reflection,
        );
        let reflected = self.trial_value(Trial::First, counted, iteration)?;
        let accepted = if reflected < self.values[0] {
            blend(
                &mut self.second,
                &self.centroid,
                &self.first,
                coefficients.expansion,
            );
            let expanded = self.trial_value(Trial::Second, counted, iteration)?;
            if expanded < reflected {
                Some((Trial::Second, expanded))
            } else {
                Some((Trial::First, reflected))
            }
        } else if n > 0 && reflected < self.values[n - 1] {
            Some((Trial::First, reflected))
        } else if reflected < worst {
            blend(
                &mut self.second,
                &self.centroid,
                &self.first,
                coefficients.contraction,
            );
            let outside = self.trial_value(Trial::Second, counted, iteration)?;
            (outside <= reflected).then_some((Trial::Second, outside))
        } else {
            let (centroid, worst_vertex) = (&self.centroid, &self.vertices[n * n..]);
            blend(
                &mut self.second,
                centroid,
                worst_vertex,
                coefficients.contraction,
            );
            let inside = self.trial_value(Trial::Second, counted, iteration)?;
            (inside < worst).then_some((Trial::Second, inside))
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
