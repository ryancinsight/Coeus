//! The (1+1) evolution strategy with an adapted search distribution.

use coeus_core::FloatElement;

use super::evaluate::{non_negative, positive, prepare, within, Counted};
use super::normal::NormalVariates;
use super::observer::{IterationEvent, Minimizer, Observer};
use super::report::{ConfigError, MinimizerError, MinimizerReport, StopReason};
use crate::dense::dot;
use crate::objective::{Objective, ObjectiveScalar};

/// A (1+1) evolution strategy: one parent, one Gaussian child per generation,
/// the better survives, and the search distribution adapts to the outcome.
///
/// This is ITK `OnePlusOneEvolutionaryOptimizerv4` (Styner et al. 2000,
/// "Parametric estimate of intensity inhomogeneities applied to MRI", IEEE TMI
/// 19(3) 153–165). The child is `parent + A·z` with `z ~ N(0, I)`, where the
/// search matrix `A` starts as `diag(initial_radius / scale)`. After each
/// generation `A ← A + ((c − 1)/‖z‖²)·(A z) zᵀ` with `c` the growth factor on
/// success and the shrink factor on failure, which stretches `A` along
/// successful steps and contracts it elsewhere. The run stops once
/// `‖A‖_F ≤ epsilon`.
///
/// Deviates come from Leto's seeded `Xorshift64` through the Marsaglia–Bray
/// polar method, so one seed reproduces one run exactly; ITK draws from its
/// `NormalVariateGenerator`, so the two never share a sequence. An iteration
/// is one generation; the observer sees the surviving parent with `‖A‖_F` as
/// [`IterationEvent::step`].
#[derive(Clone, Debug)]
pub struct OnePlusOneEvolutionary<T> {
    /// Initial search radius along every scaled axis.
    pub initial_radius: T,
    /// Factor above 1 the distribution grows by after a success.
    pub growth_factor: T,
    /// Factor in `(0, 1)` the distribution shrinks by after a failure.
    pub shrink_factor: T,
    /// Stop once the search matrix's Frobenius norm falls to this.
    pub epsilon: T,
    /// Generation cap; zero evaluates the start and returns it.
    pub max_iterations: usize,
    /// Seed of the deviate stream.
    pub seed: u64,
    /// Per-parameter scales dividing the initial radius; `None` is the
    /// identity.
    pub scales: Option<Vec<T>>,
}

impl<T: ObjectiveScalar> Default for OnePlusOneEvolutionary<T> {
    /// ITK's defaults: radius 1.01, growth 1.05, shrink `1.05^(−1/4)`, epsilon
    /// `1.5·10⁻⁴`, 100 generations; seed 1.
    fn default() -> Self {
        Self {
            initial_radius: <T as FloatElement>::from_f64(1.01),
            growth_factor: <T as FloatElement>::from_f64(1.05),
            shrink_factor: <T as FloatElement>::from_f64(1.05_f64.powf(-0.25)),
            epsilon: <T as FloatElement>::from_f64(1.5e-4),
            max_iterations: 100,
            seed: 1,
            scales: None,
        }
    }
}

impl<T: ObjectiveScalar> OnePlusOneEvolutionary<T> {
    /// Check every setting.
    ///
    /// # Errors
    ///
    /// [`ConfigError`] naming the first invalid field.
    pub fn validate(&self) -> Result<(), ConfigError> {
        positive("initial_radius", self.initial_radius)?;
        within("growth_factor", self.growth_factor, 1.0, f64::INFINITY)?;
        within("shrink_factor", self.shrink_factor, 0.0, 1.0)?;
        non_negative("epsilon", self.epsilon)
    }
}

impl<T, P> Minimizer<T, P> for OnePlusOneEvolutionary<T>
where
    T: ObjectiveScalar,
    P: Objective<T> + ?Sized,
{
    fn minimize<O: Observer<T>>(
        &self,
        problem: &P,
        initial: &[T],
        observer: &mut O,
    ) -> Result<MinimizerReport<T>, MinimizerError> {
        self.validate()?;
        let scales = prepare(problem, initial, self.scales.as_deref())?;
        let n = initial.len();
        let mut counted = Counted::new(problem);
        let mut deviates = NormalVariates::new(self.seed);
        // Row-major `n × n`: entry `(r, c)` at `r * n + c`.
        let mut search = vec![T::ZERO; n * n];
        for (axis, scale) in scales.iter().enumerate() {
            search[axis * n + axis] = self.initial_radius / *scale;
        }
        let mut parent = initial.to_vec();
        let mut child = vec![T::ZERO; n];
        let mut draw = vec![T::ZERO; n];
        let mut delta = vec![T::ZERO; n];
        let mut value = counted.value(&parent, 0)?;
        let mut norm = frobenius(&search);

        let mut iteration = 0;
        let stop_reason = loop {
            if iteration >= self.max_iterations {
                break StopReason::IterationLimit;
            }
            for slot in &mut draw {
                *slot = <T as FloatElement>::from_f64(deviates.next());
            }
            for (row, (slot, start)) in delta.iter_mut().zip(parent.iter()).enumerate() {
                *slot = dot(&search[row * n..(row + 1) * n], &draw);
                child[row] = *start + *slot;
            }
            let child_value = counted.value(&child, iteration)?;
            let adjust = if child_value < value {
                value = child_value;
                parent.copy_from_slice(&child);
                self.growth_factor
            } else {
                self.shrink_factor
            };
            norm = frobenius(&search);
            let event = IterationEvent {
                iteration,
                value,
                parameters: &parent,
                step: norm,
            };
            iteration += 1;
            if observer.observe(&event).is_break() {
                break StopReason::ObserverStopped;
            }
            if norm <= self.epsilon {
                break StopReason::SearchRadiusTolerance;
            }
            let alpha = (adjust - T::ONE) / dot(&draw, &draw);
            for (row, change) in delta.iter().enumerate() {
                for (entry, component) in search[row * n..(row + 1) * n].iter_mut().zip(&draw) {
                    *entry += alpha * *change * *component;
                }
            }
        };

        Ok(MinimizerReport {
            parameters: parent,
            value,
            iterations: iteration,
            evaluations: counted.evaluations,
            step: norm,
            stop_reason,
        })
    }
}

fn frobenius<T: ObjectiveScalar>(matrix: &[T]) -> T {
    dot(matrix, matrix).sqrt_val()
}
