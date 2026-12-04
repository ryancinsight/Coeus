//! Wolfe line search for the L-BFGS solver.
//!
//! Phase one doubles the trial step until it brackets a point satisfying the
//! strong Wolfe conditions; phase two (`zoom`) bisects the bracket. A
//! [`ObjectiveError::Domain`](super::problem::ObjectiveError) at a trial
//! point is treated exactly like a Wolfe violation. When no bracket ever
//! forms, plain Armijo backtracking takes over from the last trial, so a
//! merely non-Wolfe ray still makes progress.

use coeus_core::{FloatElement, Scalar};

use super::config::LbfgsConfig;
use super::problem::{ObjectiveError, SmoothObjective};
use super::solver::{LbfgsError, LbfgsScalar};
use super::vector::{dot, is_finite};

/// Bracketing is abandoned past this many doublings; beyond it the ray
/// descends monotonically without ever flattening, and the Armijo fallback
/// takes over from the last trial.
const MAX_BRACKET_EXPANSIONS: usize = 20;

/// Bisection is abandoned past this many halvings; the interval is then at
/// the scale of the step floor and further bisection only spends evaluations
/// on noise.
const MAX_ZOOM_ITERATIONS: usize = 40;

/// Backtracking-then-zoom line search for the Wolfe conditions.
///
/// Phase one doubles the trial step until it brackets a point satisfying the
/// strong Wolfe conditions — sufficient decrease plus a curvature condition
/// that keeps the accepted step long enough to build useful `(s, y)` history.
/// Phase two (`zoom`) bisects the bracket. A [`ObjectiveError::Domain`] at a
/// trial point is treated exactly like a Wolfe violation: the bracket shrinks
/// back toward the last accepted point.
///
/// Returns the accepted cost and step length, or `None` when the bracket
/// collapses below [`LbfgsConfig::min_step`] without satisfying the
/// conditions.
#[allow(clippy::too_many_arguments)]
pub(crate) fn backtrack<T: LbfgsScalar, P: SmoothObjective<T>>(
    problem: &P,
    parameters: &[T],
    cost: T,
    direction: &[T],
    directional_derivative: T,
    trial_parameters: &mut [T],
    trial_gradient: &mut [T],
    config: &LbfgsConfig<T>,
) -> Result<Option<(T, T)>, LbfgsError> {
    // Phase one: step outward until the ray brackets a Wolfe point.
    let mut step_previous = T::ZERO;
    let mut cost_previous = cost;
    let mut step_length = T::ONE;
    let mut trial_cost;
    copy_trial(parameters, direction, step_length, trial_parameters);
    match problem.value_and_gradient(trial_parameters, trial_gradient) {
        Ok(evaluated) if is_finite(evaluated) && trial_gradient.iter().all(|v| is_finite(*v)) => {
            trial_cost = evaluated;
        }
        Ok(_) => return Ok(None),
        Err(ObjectiveError::Domain { .. }) => {
            return zoom(
                problem,
                parameters,
                cost,
                direction,
                directional_derivative,
                step_previous,
                step_length,
                cost,
                trial_parameters,
                trial_gradient,
                config,
            );
        }
        Err(error) => return Err(error.into()),
    }

    for _ in 0..MAX_BRACKET_EXPANSIONS {
        let sufficient_decrease =
            trial_cost <= cost + config.armijo_constant * step_length * directional_derivative;
        let trial_slope = dot(trial_gradient, direction);
        let curvature_bound = (T::ZERO - config.wolfe_curvature) * directional_derivative;
        if !sufficient_decrease || (trial_slope >= T::ZERO && trial_slope <= curvature_bound) {
            // Overshot (or already Wolfe): the bracket is [previous, current].
            return zoom(
                problem,
                parameters,
                cost,
                direction,
                directional_derivative,
                step_previous,
                step_length,
                cost_previous,
                trial_parameters,
                trial_gradient,
                config,
            );
        }
        if trial_slope.abs_val() <= curvature_bound {
            return Ok(Some((trial_cost, step_length)));
        }
        // Still descending and too shallow: widen the bracket.
        step_previous = step_length;
        cost_previous = trial_cost;
        step_length *= config.bracket_factor;
        copy_trial(parameters, direction, step_length, trial_parameters);
        match problem.value_and_gradient(trial_parameters, trial_gradient) {
            Ok(evaluated)
                if is_finite(evaluated) && trial_gradient.iter().all(|v| is_finite(*v)) =>
            {
                trial_cost = evaluated;
            }
            Ok(_) => return Ok(None),
            Err(ObjectiveError::Domain { .. }) => {
                return zoom(
                    problem,
                    parameters,
                    cost,
                    direction,
                    directional_derivative,
                    step_previous,
                    step_length,
                    cost_previous,
                    trial_parameters,
                    trial_gradient,
                    config,
                );
            }
            Err(error) => return Err(error.into()),
        }
    }

    // Never bracketed: fall back to plain Armijo backtracking from the last
    // trial, so a merely non-Wolfe ray still makes progress.
    armijo_backtrack(
        problem,
        parameters,
        cost,
        direction,
        directional_derivative,
        step_length,
        trial_parameters,
        trial_gradient,
        config,
    )
}

/// Bisection phase of the Wolfe line search.
///
/// `step_low` is the best point so far (sufficient decrease holds there) and
/// `step_high` brackets a violation; each iteration halves the interval and
/// keeps the half that still brackets. Returns the first point satisfying the
/// strong Wolfe conditions, or `None` when the interval collapses below
/// [`LbfgsConfig::min_step`].
#[allow(clippy::too_many_arguments)]
fn zoom<T: LbfgsScalar, P: SmoothObjective<T>>(
    problem: &P,
    parameters: &[T],
    cost: T,
    direction: &[T],
    directional_derivative: T,
    mut step_low: T,
    mut step_high: T,
    mut cost_low: T,
    trial_parameters: &mut [T],
    trial_gradient: &mut [T],
    config: &LbfgsConfig<T>,
) -> Result<Option<(T, T)>, LbfgsError> {
    let curvature_bound = (T::ZERO - config.wolfe_curvature) * directional_derivative;
    for _ in 0..MAX_ZOOM_ITERATIONS {
        let step_length = (step_low + step_high) / <T as FloatElement>::from_f64(2.0);
        // Absolute width: the endpoints are unordered labels, not an ordered
        // interval — the slope-sign update can swap their roles, so a signed
        // difference goes negative and would report a collapse immediately.
        if (step_high - step_low).abs_val() < config.min_step {
            // The bracket collapsed at the step floor without satisfying the
            // curvature condition. The low endpoint still satisfies sufficient
            // decrease (it holds trivially at zero and was verified everywhere
            // else), so re-evaluate there and hand the caller a tiny but real
            // step instead of failing: the step-tolerance test then fires on
            // the next iteration. Only a zero-length bracket — no progress is
            // possible along this direction — is a genuine line-search failure.
            if step_low <= T::ZERO {
                return Ok(None);
            }
            copy_trial(parameters, direction, step_low, trial_parameters);
            match problem.value_and_gradient(trial_parameters, trial_gradient) {
                Ok(trial_cost)
                    if is_finite(trial_cost) && trial_gradient.iter().all(|v| is_finite(*v)) =>
                {
                    return Ok(Some((trial_cost, step_low)));
                }
                Ok(_) | Err(ObjectiveError::Domain { .. }) => return Ok(None),
                Err(error) => return Err(error.into()),
            }
        }
        copy_trial(parameters, direction, step_length, trial_parameters);
        let trial_cost = match problem.value_and_gradient(trial_parameters, trial_gradient) {
            Ok(evaluated)
                if is_finite(evaluated) && trial_gradient.iter().all(|v| is_finite(*v)) =>
            {
                evaluated
            }
            Ok(_) | Err(ObjectiveError::Domain { .. }) => {
                step_high = step_length;
                continue;
            }
            Err(error) => return Err(error.into()),
        };

        if trial_cost > cost + config.armijo_constant * step_length * directional_derivative
            || trial_cost >= cost_low
        {
            step_high = step_length;
            continue;
        }
        let trial_slope = dot(trial_gradient, direction);
        if trial_slope.abs_val() <= curvature_bound {
            return Ok(Some((trial_cost, step_length)));
        }
        if trial_slope * (step_high - step_low) >= T::ZERO {
            step_high = step_low;
            // `cost_high` is intentionally not tracked: the high endpoint only
            // needs its position — the bracket decision compares against the
            // low endpoint's cost, which always satisfies sufficient decrease.
        }
        step_low = step_length;
        cost_low = trial_cost;
    }
    Ok(None)
}

/// Plain Armijo backtracking from `step_length` downward.
///
/// Fallback when phase one never brackets a Wolfe point — for example on a
/// ray that descends monotonically without ever flattening. Shrinks by
/// [`LbfgsConfig::backtrack_factor`] until sufficient decrease holds or the
/// step drops below [`LbfgsConfig::min_step`].
#[allow(clippy::too_many_arguments)]
fn armijo_backtrack<T: LbfgsScalar, P: SmoothObjective<T>>(
    problem: &P,
    parameters: &[T],
    cost: T,
    direction: &[T],
    directional_derivative: T,
    mut step_length: T,
    trial_parameters: &mut [T],
    trial_gradient: &mut [T],
    config: &LbfgsConfig<T>,
) -> Result<Option<(T, T)>, LbfgsError> {
    loop {
        copy_trial(parameters, direction, step_length, trial_parameters);
        match problem.value_and_gradient(trial_parameters, trial_gradient) {
            Ok(trial_cost)
                if is_finite(trial_cost) && trial_gradient.iter().all(|v| is_finite(*v)) =>
            {
                if trial_cost
                    <= cost + config.armijo_constant * step_length * directional_derivative
                {
                    return Ok(Some((trial_cost, step_length)));
                }
            }
            Ok(_) => {}
            Err(ObjectiveError::Domain { .. }) => {}
            Err(error) => return Err(error.into()),
        }
        step_length *= config.backtrack_factor;
        if step_length < config.min_step {
            return Ok(None);
        }
    }
}

/// `trial = parameters + step_length * direction`.
fn copy_trial<T: Scalar>(parameters: &[T], direction: &[T], step_length: T, trial: &mut [T]) {
    for (slot, (current, step)) in trial
        .iter_mut()
        .zip(parameters.iter().zip(direction.iter()))
    {
        *slot = *current + step_length * *step;
    }
}
