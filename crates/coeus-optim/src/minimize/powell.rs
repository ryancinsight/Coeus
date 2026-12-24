//! Powell's direction-set method.

use coeus_core::FloatElement;

use super::evaluate::{non_negative, positive, prepare, Counted};
use super::line::{bracket_minimum, brent};
use super::observer::{IterationEvent, Minimizer, Observer};
use super::report::{ConfigError, MinimizerError, MinimizerReport, StopReason};
use crate::objective::{Objective, ObjectiveScalar};

/// Derivative-free minimization by successive line searches along a set of
/// directions that Powell's rule updates toward conjugacy.
///
/// This is ITK `PowellOptimizerv4` (Powell 1964, in the Numerical Recipes
/// `powell` form). A sweep line-minimizes along each direction in turn — each
/// line bracketed by golden-ratio expansion from [`Self::step_length`] and
/// refined by Brent's method to [`Self::step_tolerance`] within
/// [`Self::max_line_iterations`] evaluations — then stops if the sweep changed
/// the value by less than [`Self::value_tolerance`] relative to its magnitude
/// (`2|f₀ − f₁| ≤ tol·(|f₀| + |f₁|)`). Otherwise it extrapolates the sweep's
/// net displacement and, where Powell's test says the new direction helps,
/// searches along it and replaces the direction of largest decrease with it.
///
/// Directions start as the coordinate axes and live in scaled space: the line
/// abscissa along axis `j` moves parameter `j` by `x / scale[j]`, so the step
/// length and step tolerance are in scaled units, as in ITK. An iteration is
/// one sweep. As in ITK, sweeps `0` through [`Self::max_iterations`] run
/// (`max_iterations + 1` in all), and the observer is called where ITK fires
/// `IterationEvent`: after the direction update of each sweep that did not
/// meet the value tolerance, with the iterate and its Euclidean displacement
/// over that sweep as [`IterationEvent::step`].
#[derive(Clone, Debug)]
pub struct Powell<T> {
    /// Initial trial step of each line bracket, in scaled units.
    pub step_length: T,
    /// Brent's absolute tolerance on the line abscissa, in scaled units.
    pub step_tolerance: T,
    /// Relative value change per sweep below which the run stops.
    pub value_tolerance: T,
    /// Last sweep index, ITK `MaximumIteration`: `max_iterations + 1` sweeps
    /// run at most.
    pub max_iterations: usize,
    /// Evaluation cap of each Brent refinement.
    pub max_line_iterations: usize,
    /// Per-parameter scales; `None` is the identity.
    pub scales: Option<Vec<T>>,
}

impl<T: ObjectiveScalar> Default for Powell<T> {
    /// Step length 1, tolerances `10⁻⁶`, 100 sweeps and 100 line iterations;
    /// ITK's zero step length and tolerances would leave the bracket degenerate.
    fn default() -> Self {
        Self {
            step_length: T::ONE,
            step_tolerance: <T as FloatElement>::from_f64(1e-6),
            value_tolerance: <T as FloatElement>::from_f64(1e-6),
            max_iterations: 100,
            max_line_iterations: 100,
            scales: None,
        }
    }
}

impl<T: ObjectiveScalar> Powell<T> {
    /// Check every setting.
    ///
    /// # Errors
    ///
    /// [`ConfigError`] naming the first invalid field.
    pub fn validate(&self) -> Result<(), ConfigError> {
        positive("step_length", self.step_length)?;
        non_negative("step_tolerance", self.step_tolerance)?;
        non_negative("value_tolerance", self.value_tolerance)
    }
}

/// A search ray in scaled space.
struct Ray<'a, T> {
    direction: &'a [T],
    scales: &'a [T],
}

/// Line-minimize `f(origin + x · direction / scales)` and move `origin` to the
/// minimum. Returns the abscissa and the value there.
fn line_minimize<T, P>(
    counted: &mut Counted<'_, P>,
    optimizer: &Powell<T>,
    ray: &Ray<'_, T>,
    origin: &mut [T],
    trial: &mut [T],
    (origin_value, first_step, iteration): (T, T, usize),
) -> Result<(T, T), MinimizerError>
where
    T: ObjectiveScalar,
    P: Objective<T> + ?Sized,
{
    let Ray { direction, scales } = *ray;
    let mut line = |x: T| {
        for (((slot, start), axis), scale) in trial
            .iter_mut()
            .zip(origin.iter())
            .zip(direction.iter())
            .zip(scales.iter())
        {
            *slot = *start + x * *axis / *scale;
        }
        counted.value(trial, iteration)
    };
    let bracket = bracket_minimum(origin_value, first_step, &mut line)?;
    let (abscissa, value) = brent(
        bracket,
        optimizer.step_tolerance,
        optimizer.max_line_iterations,
        &mut line,
    )?;
    for ((slot, axis), scale) in origin.iter_mut().zip(direction.iter()).zip(scales.iter()) {
        *slot += abscissa * *axis / *scale;
    }
    Ok((abscissa, value))
}

/// `‖now − then‖₂`.
fn displacement<T: ObjectiveScalar>(now: &[T], then: &[T]) -> T {
    now.iter()
        .zip(then.iter())
        .fold(T::ZERO, |sum, (a, b)| sum + (*a - *b) * (*a - *b))
        .sqrt_val()
}

impl<T, P> Minimizer<T, P> for Powell<T>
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
        let two = <T as FloatElement>::from_f64(2.0);
        let mut counted = Counted::new(problem);
        let mut directions = vec![T::ZERO; n * n];
        for axis in 0..n {
            directions[axis * n + axis] = T::ONE;
        }
        let mut position = initial.to_vec();
        let mut origin = initial.to_vec();
        let mut sweep_start = initial.to_vec();
        let mut extrapolated = vec![T::ZERO; n];
        let mut direction = vec![T::ZERO; n];
        let mut trial = vec![T::ZERO; n];
        let mut value = counted.value(&position, 0)?;
        let mut step = T::ZERO;

        let mut iteration = 0;
        let stop_reason = loop {
            if iteration > self.max_iterations {
                break StopReason::IterationLimit;
            }
            origin.copy_from_slice(&position);
            let start_value = value;
            let (mut largest, mut largest_decrease) = (0, T::ZERO);
            for index in 0..n {
                direction.copy_from_slice(&directions[index * n..(index + 1) * n]);
                let before = value;
                let ray = Ray {
                    direction: &direction,
                    scales: &scales,
                };
                value = line_minimize(
                    &mut counted,
                    self,
                    &ray,
                    &mut position,
                    &mut trial,
                    (value, self.step_length, iteration),
                )?
                .1;
                if (before - value).abs_val() > largest_decrease {
                    largest_decrease = (before - value).abs_val();
                    largest = index;
                }
            }
            iteration += 1;
            if two * (start_value - value).abs_val()
                <= self.value_tolerance * (start_value.abs_val() + value.abs_val())
            {
                step = displacement(&position, &origin);
                break StopReason::ValueTolerance;
            }

            for j in 0..n {
                extrapolated[j] = two * position[j] - sweep_start[j];
                direction[j] = (position[j] - sweep_start[j]) * scales[j];
                sweep_start[j] = position[j];
            }
            let extrapolated_value = counted.value(&extrapolated, iteration - 1)?;
            if extrapolated_value < start_value {
                let sweep_gap = start_value - value - largest_decrease;
                let curvature =
                    two * (start_value - two * value + extrapolated_value) * sweep_gap * sweep_gap
                        - largest_decrease
                            * (start_value - extrapolated_value)
                            * (start_value - extrapolated_value);
                if curvature < T::ZERO {
                    let abscissa;
                    let ray = Ray {
                        direction: &direction,
                        scales: &scales,
                    };
                    (abscissa, value) = line_minimize(
                        &mut counted,
                        self,
                        &ray,
                        &mut position,
                        &mut trial,
                        (value, T::ONE, iteration - 1),
                    )?;
                    for (slot, axis) in directions[largest * n..(largest + 1) * n]
                        .iter_mut()
                        .zip(direction.iter())
                    {
                        *slot = abscissa * *axis;
                    }
                }
            }
            step = displacement(&position, &origin);
            let event = IterationEvent {
                iteration: iteration - 1,
                value,
                parameters: &position,
                step,
            };
            if observer.observe(&event).is_break() {
                break StopReason::ObserverStopped;
            }
        };

        Ok(MinimizerReport {
            parameters: position,
            value,
            iterations: iteration,
            evaluations: counted.evaluations,
            step,
            stop_reason,
        })
    }
}
