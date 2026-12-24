//! Regular-step gradient descent.

use coeus_core::FloatElement;

use super::evaluate::{non_negative, positive, prepare, within, Counted};
use super::observer::{IterationEvent, Minimizer, Observer};
use super::report::{ConfigError, MinimizerError, MinimizerReport, StopReason};
use crate::dense::{dot, euclidean_norm};
use crate::objective::{ObjectiveScalar, SmoothObjective};

/// Gradient descent with a fixed-length step along the normalized scaled
/// gradient, relaxed whenever the gradient direction reverses.
///
/// This is ITK `RegularStepGradientDescentOptimizerv4`. Each iteration divides
/// the gradient by the scales, stops if its magnitude is under
/// [`Self::gradient_magnitude_tolerance`], multiplies the current relaxation by
/// [`Self::relaxation_factor`] when the scaled gradient's inner product with the
/// previous one is negative (the iterate stepped over a minimum; see
/// [`ReversalProduct`] for which product), and moves
/// `relaxation · learning_rate` along `−g/‖g‖`, stopping instead when that
/// length is under [`Self::minimum_step_length`].
///
/// ITK's optional learning-rate estimation needs a registration's
/// parameter-scales estimator and is not part of this problem-agnostic type;
/// set [`Self::learning_rate`] directly. ITK disables its window convergence
/// monitor for this optimizer, and so does this one.
///
/// Iterations count gradient evaluations; the observer sees each iterate
/// before it is stepped from, with the step length about to be taken as
/// [`IterationEvent::step`]. A domain error at an iterate is fatal, since no
/// step exists without a gradient.
#[derive(Clone, Debug)]
pub struct RegularStepGradientDescent<T> {
    /// The inner product whose sign detects a direction reversal.
    pub reversal_product: ReversalProduct,
    /// The initial (and largest) step length. ITK `LearningRate`.
    pub learning_rate: T,
    /// Factor in `(0, 1)` the step length shrinks by on a direction reversal.
    pub relaxation_factor: T,
    /// Stop once the relaxed step length falls below this.
    pub minimum_step_length: T,
    /// Stop once the scaled gradient magnitude falls below this.
    pub gradient_magnitude_tolerance: T,
    /// Iteration cap; zero evaluates nothing and returns the start.
    pub max_iterations: usize,
    /// Per-parameter scales dividing the gradient; `None` is the identity.
    pub scales: Option<Vec<T>>,
    /// Return the best evaluated iterate instead of the last one.
    pub return_best_parameters: bool,
}

impl<T: ObjectiveScalar> Default for RegularStepGradientDescent<T> {
    /// ITK's defaults: learning rate 1, relaxation 0.5, minimum step and
    /// gradient tolerance `10⁻⁴`, 100 iterations.
    fn default() -> Self {
        Self {
            learning_rate: T::ONE,
            relaxation_factor: <T as FloatElement>::from_f64(0.5),
            minimum_step_length: <T as FloatElement>::from_f64(1e-4),
            gradient_magnitude_tolerance: <T as FloatElement>::from_f64(1e-4),
            max_iterations: 100,
            scales: None,
            return_best_parameters: false,
            reversal_product: ReversalProduct::ItkV4,
        }
    }
}

/// Which inner product of successive gradients `g` (current) and `g′`
/// (previous), with scales `s`, signals a direction reversal. The two agree
/// whenever every scale is equal.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ReversalProduct {
    /// `Σ gᵢg′ᵢ/sᵢ³`, ITK v4's (`RegularStepGradientDescentOptimizerv4`):
    /// `ModifyGradientByScalesOverSubRange` divides both the current and the
    /// previous gradient by the scales each step, and the previous one was
    /// already divided (and multiplied by the positive step length) the step
    /// before. The default, for parity with ITK v4 and SimpleITK.
    #[default]
    ItkV4,
    /// `Σ gᵢg′ᵢ/sᵢ²`, ITK v3's (`RegularStepGradientDescentBaseOptimizer`):
    /// the product of the two scaled gradients, each divided once.
    ItkV3,
}

impl ReversalProduct {
    /// The product from the scaled gradients `gᵢ/sᵢ` and `g′ᵢ/sᵢ`.
    fn of<T: ObjectiveScalar>(self, gradient: &[T], previous: &[T], scales: &[T]) -> T {
        match self {
            Self::ItkV4 => gradient
                .iter()
                .zip(previous.iter())
                .zip(scales.iter())
                .fold(T::ZERO, |sum, ((now, before), scale)| {
                    sum + *now * (*before / *scale)
                }),
            Self::ItkV3 => dot(gradient, previous),
        }
    }
}

impl<T: ObjectiveScalar> RegularStepGradientDescent<T> {
    /// Check every setting.
    ///
    /// # Errors
    ///
    /// [`ConfigError`] naming the first invalid field.
    pub fn validate(&self) -> Result<(), ConfigError> {
        positive("learning_rate", self.learning_rate)?;
        within("relaxation_factor", self.relaxation_factor, 0.0, 1.0)?;
        non_negative("minimum_step_length", self.minimum_step_length)?;
        non_negative(
            "gradient_magnitude_tolerance",
            self.gradient_magnitude_tolerance,
        )
    }
}

impl<T, P> Minimizer<T, P> for RegularStepGradientDescent<T>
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
        let mut parameters = initial.to_vec();
        let mut gradient = vec![T::ZERO; parameters.len()];
        let mut previous = vec![T::ZERO; parameters.len()];
        let mut best: Option<(Vec<T>, T)> = None;
        let mut relaxation = T::ONE;
        let mut step = self.learning_rate;

        let mut iteration = 0;
        let (value, stop_reason) = loop {
            if iteration >= self.max_iterations {
                break (None, StopReason::IterationLimit);
            }
            core::mem::swap(&mut previous, &mut gradient);
            let value = counted.value_and_gradient(&parameters, &mut gradient, iteration)?;
            for (component, scale) in gradient.iter_mut().zip(scales.iter()) {
                *component = *component / *scale;
            }
            if self.return_best_parameters && best.as_ref().is_none_or(|(_, held)| value < *held) {
                best = Some((parameters.clone(), value));
            }
            let event = IterationEvent {
                iteration,
                value,
                parameters: &parameters,
                step,
            };
            if observer.observe(&event).is_break() {
                break (Some(value), StopReason::ObserverStopped);
            }

            let magnitude = euclidean_norm(&gradient);
            if magnitude < self.gradient_magnitude_tolerance {
                break (Some(value), StopReason::GradientMagnitudeTolerance);
            }
            if self.reversal_product.of(&gradient, &previous, &scales) < T::ZERO {
                relaxation *= self.relaxation_factor;
            }
            step = relaxation * self.learning_rate;
            if step < self.minimum_step_length {
                break (Some(value), StopReason::StepTooSmall);
            }
            let factor = step / magnitude;
            for (parameter, component) in parameters.iter_mut().zip(gradient.iter()) {
                *parameter -= factor * *component;
            }
            iteration += 1;
        };

        // The cap leaves the last step unevaluated; value it so the report
        // pairs parameters with their own value.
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
            step,
            stop_reason,
        })
    }
}
