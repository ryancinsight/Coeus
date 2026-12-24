//! Gradient descent with a golden-section line search on the learning rate.

use coeus_core::FloatElement;

use super::evaluate::{positive, prepare, within, Counted};
use super::line::golden_section;
use super::observer::{IterationEvent, Minimizer, Observer};
use super::report::{ConfigError, MinimizerError, MinimizerReport, StopReason};
use super::window::ConvergenceWindow;
use crate::objective::{ObjectiveScalar, SmoothObjective};

/// Gradient descent whose learning rate is re-chosen every iteration by a
/// golden-section search along the scaled gradient.
///
/// This is ITK `GradientDescentLineSearchOptimizerv4`. Each iteration divides
/// the gradient `g` by the scales and searches `x ↦ f(p − x·g)` over
/// `[η·lower_limit, η·upper_limit]` from the current learning rate `η`, which
/// becomes the midpoint of the final search interval and is then the step:
/// `p ← p − η·g`. The rate carries over to the next iteration, so the search
/// interval follows it. Like ITK it returns the best evaluated iterate by
/// default, and stops on ITK's windowed convergence monitor (window 50,
/// minimum convergence value `10⁻⁸`) or the iteration cap.
///
/// ITK's optional learning-rate estimation needs a registration's
/// parameter-scales estimator and is not part of this problem-agnostic type.
/// Iterations count gradient evaluations; the observer sees each iterate with
/// the learning rate its search starts from as [`IterationEvent::step`].
#[derive(Clone, Debug)]
pub struct GradientDescentLineSearch<T> {
    /// The initial learning rate `η`.
    pub learning_rate: T,
    /// Lower end of the search interval as a multiple of `η`; below 1.
    pub lower_limit: T,
    /// Upper end of the search interval as a multiple of `η`; above 1.
    pub upper_limit: T,
    /// Relative interval width at which the search stops.
    pub epsilon: T,
    /// Probes per search beyond the first. ITK `MaximumLineSearchIterations`.
    pub max_line_search_iterations: usize,
    /// Iteration cap; zero evaluates nothing and returns the start.
    pub max_iterations: usize,
    /// Values in the convergence window; zero disables the monitor.
    pub convergence_window_size: usize,
    /// Stop once the window's convergence value falls to or below this.
    pub minimum_convergence_value: T,
    /// Per-parameter scales dividing the gradient; `None` is the identity.
    pub scales: Option<Vec<T>>,
    /// Return the best evaluated iterate instead of the last one.
    pub return_best_parameters: bool,
}

impl<T: ObjectiveScalar> Default for GradientDescentLineSearch<T> {
    /// ITK's defaults: learning rate 1, limits `[0, 5]`, epsilon 0.01, 20
    /// line-search iterations, 100 iterations, window 50 at `10⁻⁸`, best
    /// iterate returned.
    fn default() -> Self {
        Self {
            learning_rate: T::ONE,
            lower_limit: T::ZERO,
            upper_limit: <T as FloatElement>::from_f64(5.0),
            epsilon: <T as FloatElement>::from_f64(0.01),
            max_line_search_iterations: 20,
            max_iterations: 100,
            convergence_window_size: 50,
            minimum_convergence_value: <T as FloatElement>::from_f64(1e-8),
            scales: None,
            return_best_parameters: true,
        }
    }
}

impl<T: ObjectiveScalar> GradientDescentLineSearch<T> {
    /// Check every setting.
    ///
    /// # Errors
    ///
    /// [`ConfigError`] naming the first invalid field.
    pub fn validate(&self) -> Result<(), ConfigError> {
        positive("learning_rate", self.learning_rate)?;
        within("lower_limit", self.lower_limit, f64::NEG_INFINITY, 1.0)?;
        within("upper_limit", self.upper_limit, 1.0, f64::INFINITY)?;
        positive("epsilon", self.epsilon)?;
        if self.convergence_window_size == 1 {
            return Err(ConfigError::OutOfRange {
                field: "convergence_window_size",
                value: 1.0,
                lower: 1.0,
                upper: f64::INFINITY,
            });
        }
        within(
            "minimum_convergence_value",
            self.minimum_convergence_value,
            f64::NEG_INFINITY,
            f64::INFINITY,
        )
    }
}

impl<T, P> Minimizer<T, P> for GradientDescentLineSearch<T>
where
    T: ObjectiveScalar,
    P: SmoothObjective<T> + ?Sized,
{
    fn minimize<O: Observer<T>>(
        &self,
        problem: &P,
        initial: &[T],
        observer: &mut O,
    ) -> Result<MinimizerReport<T>, MinimizerError> {
        self.validate()?;
        let scales = prepare(problem, initial, self.scales.as_deref())?;
        let mut counted = Counted::new(problem);
        let mut window = (self.convergence_window_size > 0)
            .then(|| ConvergenceWindow::new(self.convergence_window_size));
        let mut parameters = initial.to_vec();
        let mut gradient = vec![T::ZERO; parameters.len()];
        let mut trial = vec![T::ZERO; parameters.len()];
        let mut best: Option<(Vec<T>, T)> = None;
        let mut learning_rate = self.learning_rate;

        let mut iteration = 0;
        let (value, stop_reason) = loop {
            if iteration >= self.max_iterations {
                break (None, StopReason::IterationLimit);
            }
            let value = counted.value_and_gradient(&parameters, &mut gradient, iteration)?;
            if self.return_best_parameters && best.as_ref().is_none_or(|(_, held)| value < *held) {
                best = Some((parameters.clone(), value));
            }
            if let Some(window) = window.as_mut() {
                window.push(value);
                if window
                    .convergence_value()
                    .is_some_and(|converged| converged <= self.minimum_convergence_value)
                {
                    break (Some(value), StopReason::ConvergenceWindow);
                }
            }
            let event = IterationEvent {
                iteration,
                value,
                parameters: &parameters,
                step: learning_rate,
            };
            if observer.observe(&event).is_break() {
                break (Some(value), StopReason::ObserverStopped);
            }

            for (component, scale) in gradient.iter_mut().zip(scales.iter()) {
                *component = *component / *scale;
            }
            let mut line = |rate: T| {
                for ((slot, parameter), component) in
                    trial.iter_mut().zip(parameters.iter()).zip(gradient.iter())
                {
                    *slot = *parameter - rate * *component;
                }
                counted.value(&trial, iteration)
            };
            learning_rate = golden_section(
                [
                    learning_rate * self.lower_limit,
                    learning_rate,
                    learning_rate * self.upper_limit,
                ],
                None,
                self.epsilon,
                self.max_line_search_iterations,
                &mut line,
            )?;
            for (parameter, component) in parameters.iter_mut().zip(gradient.iter()) {
                *parameter -= learning_rate * *component;
            }
            iteration += 1;
        };

        let mut value = match value {
            Some(value) => value,
            None => counted.value(&parameters, iteration)?,
        };
        if let Some((held, held_value)) = best {
            if held_value < value {
                parameters = held;
                value = held_value;
            }
        }
        Ok(MinimizerReport {
            parameters,
            value,
            iterations: iteration,
            evaluations: counted.evaluations,
            step: learning_rate,
            stop_reason,
        })
    }
}
