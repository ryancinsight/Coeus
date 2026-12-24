//! Adaptive stochastic gradient descent.

use coeus_core::{FloatElement, NumericElement};

use super::evaluate::{non_negative, positive, prepare, within, Counted};
use super::observer::{IterationEvent, Minimizer, Observer};
use super::report::{ConfigError, MinimizerError, MinimizerReport, StopReason};
use crate::objective::{ObjectiveScalar, SmoothObjective};

/// Stochastic gradient descent whose gain decays on an adaptive clock.
///
/// This is elastix's `AdaptiveStochasticGradientDescent` (Klein, Pluim,
/// Staring & Viergever 2009, "Adaptive stochastic gradient descent
/// optimisation for image registration", IJCV 81 227–239). The step is
/// `p ← p − γ(tₖ)·g/scale` with the gain `γ(t) = a / (A + t + 1)^α`. With
/// adaptive step sizes the clock advances by a sigmoid of the negated inner
/// product of successive scaled gradients,
/// `tₖ₊₁ = max(0, tₖ + f(−gₖ·gₖ₋₁))`, where
/// `f(x) = (f_max − f_min) / (1 + exp(−(x − β)/ω)) + f_min` and
/// `β = ω·ln(−f_max/f_min)` makes `f(0) = 0`: aligned gradients (still
/// descending) slow the decay, opposed ones (oscillating about a minimum)
/// speed it. Without adaptive step sizes the clock advances by
/// `(f_max + f_min)/2` per iteration, elastix's "almost Robbins–Monro".
///
/// The problem's [`SmoothObjective::value_and_gradient`] is the stochastic
/// gradient: a registration metric draws a fresh sample set on every call.
/// `a`, `α` and the sigmoid are set directly or by elastix's automatic
/// parameter estimation, [`Self::with_estimated_parameters`]. elastix
/// has no convergence test, so neither does this: the run stops at the
/// iteration cap or the observer. Scales follow this family's ITK v4
/// convention (the gradient is divided by the scale), so an elastix scale
/// `sₑ` corresponds to a scale `s = sₑ²` here. The clock takes its inner
/// product where elastix does, between the gradients with respect to
/// elastix's scaled parameters `p·sₑ`: `Σ gᵢg′ᵢ/sᵢ`, the same space the
/// automatic parameter estimation measures `ω` in.
///
/// Iterations count gradient evaluations; the observer sees each iterate with
/// the gain about to be applied as [`IterationEvent::step`].
#[derive(Clone, Debug)]
pub struct AdaptiveStochasticGradientDescent<T> {
    /// Gain numerator `a`. elastix `SP_a`.
    pub step_gain: T,
    /// Gain offset `A`. elastix `SP_A`.
    pub gain_offset: T,
    /// Gain decay exponent `α`. elastix `SP_alpha`.
    pub gain_decay: T,
    /// Advance the clock by the sigmoid of successive gradients (elastix
    /// `UseAdaptiveStepSizes`).
    pub adaptive_step_sizes: bool,
    /// Keep the gain at `γ(0)` (elastix `UseConstantStep`).
    pub constant_step: bool,
    /// Sigmoid upper asymptote `f_max > 0`.
    pub sigmoid_max: T,
    /// Sigmoid lower asymptote `f_min < 0`.
    pub sigmoid_min: T,
    /// Sigmoid width `ω > 0`.
    pub sigmoid_scale: T,
    /// The clock's starting time `t₀ ≥ 0`. elastix `SigmoidInitialTime`.
    pub initial_time: T,
    /// Iteration cap; zero evaluates the start and returns it.
    pub max_iterations: usize,
    /// Per-parameter scales dividing the gradient; `None` is the identity.
    pub scales: Option<Vec<T>>,
}

impl<T: ObjectiveScalar> Default for AdaptiveStochasticGradientDescent<T> {
    /// elastix's defaults when `AutomaticParameterEstimation` is off:
    /// `SP_a = 400`, `SP_A = 20`, `SP_alpha = 0.602`, adaptive steps with
    /// sigmoid `(SigmoidMax, SigmoidMin, SigmoidScale) = (1, −0.8, 10⁻⁸)`,
    /// `SigmoidInitialTime = 0`, 500 iterations, no constant step. Source:
    /// `elxAdaptiveStochasticGradientDescent.hxx` `BeforeEachResolution`
    /// (SuperElastix/elastix 0590b636). `SP_A = 50` is the default of
    /// elastix's separate `StandardGradientDescent` component, not this one.
    /// `SP_a = 400` is elastix's own "arbitrary guess"; it assumes image
    /// registration magnitudes, so set `step_gain` or use
    /// [`Self::with_estimated_parameters`] for other problems.
    fn default() -> Self {
        Self {
            step_gain: <T as FloatElement>::from_f64(400.0),
            gain_offset: <T as FloatElement>::from_f64(20.0),
            gain_decay: <T as FloatElement>::from_f64(0.602),
            adaptive_step_sizes: true,
            constant_step: false,
            sigmoid_max: T::ONE,
            sigmoid_min: <T as FloatElement>::from_f64(-0.8),
            sigmoid_scale: <T as FloatElement>::from_f64(1e-8),
            initial_time: T::ZERO,
            max_iterations: 500,
            scales: None,
        }
    }
}

impl<T: ObjectiveScalar> AdaptiveStochasticGradientDescent<T> {
    /// Check every setting.
    ///
    /// # Errors
    ///
    /// [`ConfigError`] naming the first invalid field.
    pub fn validate(&self) -> Result<(), ConfigError> {
        positive("step_gain", self.step_gain)?;
        non_negative("gain_offset", self.gain_offset)?;
        positive("gain_decay", self.gain_decay)?;
        positive("sigmoid_max", self.sigmoid_max)?;
        within("sigmoid_min", self.sigmoid_min, f64::NEG_INFINITY, 0.0)?;
        positive("sigmoid_scale", self.sigmoid_scale)?;
        non_negative("initial_time", self.initial_time)
    }

    /// `γ(t) = a / (A + t + 1)^α`.
    fn gain(&self, time: f64) -> T {
        let [a, offset, decay] =
            [self.step_gain, self.gain_offset, self.gain_decay].map(NumericElement::to_f64);
        <T as FloatElement>::from_f64(a / (offset + time + 1.0).powf(decay))
    }

    /// elastix's clock inner product `Σ gᵢg′ᵢ/sᵢ` from the family's scaled
    /// gradients `gᵢ/sᵢ`: the product of the gradients with respect to
    /// elastix's scaled parameters `p·√s`.
    fn clock_product(previous: &[T], gradient: &[T], scales: &[T]) -> f64 {
        previous
            .iter()
            .zip(gradient.iter())
            .zip(scales.iter())
            .map(|((before, now), scale)| NumericElement::to_f64(*before * *now * *scale))
            .sum()
    }

    /// The sigmoid `f(x)` with `f(0) = 0`.
    fn sigmoid(&self, x: f64) -> f64 {
        let [max, min, scale] =
            [self.sigmoid_max, self.sigmoid_min, self.sigmoid_scale].map(NumericElement::to_f64);
        let beta = scale * (-max / min).ln();
        (max - min) / (1.0 + (-(x - beta) / scale).exp()) + min
    }
}

impl<T, P> Minimizer<T, P> for AdaptiveStochasticGradientDescent<T>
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
        let mut time = NumericElement::to_f64(self.initial_time);
        let drift = NumericElement::to_f64(self.sigmoid_max + self.sigmoid_min) / 2.0;
        let mut gain = self.gain(if self.constant_step { 0.0 } else { time });

        let mut iteration = 0;
        let (value, stop_reason) = loop {
            if iteration >= self.max_iterations {
                break (None, StopReason::IterationLimit);
            }
            let value = counted.value_and_gradient(&parameters, &mut gradient, iteration)?;
            for (component, scale) in gradient.iter_mut().zip(scales.iter()) {
                *component = *component / *scale;
            }
            gain = self.gain(if self.constant_step { 0.0 } else { time });
            let event = IterationEvent {
                iteration,
                value,
                parameters: &parameters,
                step: gain,
            };
            if observer.observe(&event).is_break() {
                break (Some(value), StopReason::ObserverStopped);
            }
            for (parameter, component) in parameters.iter_mut().zip(gradient.iter()) {
                *parameter -= gain * *component;
            }
            if self.adaptive_step_sizes {
                if iteration > 0 {
                    let product = Self::clock_product(&previous, &gradient, &scales);
                    time = (time + self.sigmoid(-product)).max(0.0);
                }
                previous.copy_from_slice(&gradient);
            } else {
                time += drift;
            }
            iteration += 1;
        };

        let value = match value {
            Some(value) => value,
            None => counted.value(&parameters, iteration)?,
        };
        Ok(MinimizerReport {
            parameters,
            value,
            iterations: iteration,
            evaluations: counted.evaluations,
            step: gain,
            stop_reason,
        })
    }
}
