//! Limited-memory BFGS for small dense smooth problems.

use coeus_core::{FloatElement, Scalar};

use super::config::{LbfgsConfig, LbfgsReport, LbfgsTermination};
use super::problem::{ObjectiveError, SmoothObjective};
use super::search::backtrack;
use super::vector::{
    axpy, check_finite, check_finite_value, dot, euclidean_norm, euclidean_norm_of_scaled,
    infinity_norm, negate_in_place, report, scale_in_place,
};

/// Failure modes of the solver itself, as distinct from the problem's.
#[derive(Debug, thiserror::Error)]
pub enum LbfgsError {
    /// The initial parameter vector length disagrees with the problem.
    #[error("expected {expected} parameters, got {actual}")]
    ParameterCount {
        /// What the problem declares.
        expected: usize,
        /// What the caller supplied.
        actual: usize,
    },

    /// The problem reported an unrecoverable evaluation failure.
    #[error(transparent)]
    Problem(#[from] ObjectiveError),

    /// The backtracking line search shrank the step below the minimum without
    /// finding sufficient decrease.
    ///
    /// The search direction is a descent direction by construction, so this
    /// means the objective is not smooth along the ray at the working
    /// precision — a cliff, a cusp, or noise at the scale of the step.
    #[error("line search failed at iteration {iteration}: no sufficient-decrease step above the minimum")]
    LineSearchFailed {
        /// The iteration whose line search exhausted the step budget.
        iteration: usize,
    },

    /// The model produced a non-finite objective or gradient entry.
    #[error("non-finite value in {evaluation} at iteration {iteration}")]
    NonFinite {
        /// Which evaluation produced it.
        evaluation: &'static str,
        /// Iteration it appeared at.
        iteration: usize,
    },
}

/// Scalars this solver operates on.
///
/// The solver's arithmetic is coeus's throughout — the two-loop recursion and
/// the backtracking search are dense vector operations on host slices, with no
/// leto factorization needed.
pub trait LbfgsScalar: Scalar + FloatElement {}

impl<T: Scalar + FloatElement> LbfgsScalar for T {}

/// Solve `min f(p)` by limited-memory BFGS from `initial_parameters`.
///
/// Each iteration forms the search direction with the two-loop recursion over
/// the retained `(s, y)` curvature pairs, scaled by the Barzilai–Borwein
/// factor `γ = (sᵀy)/(yᵀy)` from the most recent pair (or `1` before the
/// first update), then searches along the ray until the Wolfe conditions
/// hold (see [`super::search`]).
///
/// Convergence is decided by the derived criteria in [`LbfgsConfig`]; the
/// iteration cap is a runaway guard and is reported as a non-converged
/// [`LbfgsTermination::IterationLimit`].
///
/// # Errors
///
/// [`LbfgsError`] for a malformed problem, an unrecoverable evaluation
/// failure, a non-finite model value, or an exhausted line search.
pub fn lbfgs<T, P>(
    problem: &P,
    initial_parameters: &[T],
    config: &LbfgsConfig<T>,
) -> Result<LbfgsReport<T>, LbfgsError>
where
    T: LbfgsScalar,
    P: SmoothObjective<T>,
{
    let parameter_count = problem.parameter_count();
    if initial_parameters.len() != parameter_count {
        return Err(LbfgsError::ParameterCount {
            expected: parameter_count,
            actual: initial_parameters.len(),
        });
    }
    let history_size = config.history_size.max(1);

    let mut parameters = initial_parameters.to_vec();
    let mut gradient = vec![T::ZERO; parameter_count];
    let mut cost = problem.value_and_gradient(&parameters, &mut gradient)?;
    check_finite_value(cost, "objective", 0)?;
    check_finite(&gradient, "gradient", 0)?;

    // Ring buffers of curvature pairs; `history_len` counts valid entries and
    // `history_start` is the index of the oldest.
    let mut steps: Vec<Vec<T>> = Vec::with_capacity(history_size);
    let mut gradient_differences: Vec<Vec<T>> = Vec::with_capacity(history_size);
    let mut step_scalars: Vec<T> = Vec::with_capacity(history_size);
    let mut history_start = 0usize;
    let mut history_len = 0usize;

    let mut trial_parameters = vec![T::ZERO; parameter_count];
    let mut trial_gradient = vec![T::ZERO; parameter_count];
    let mut direction = vec![T::ZERO; parameter_count];

    for iteration in 0..config.max_iterations {
        let gradient_norm = infinity_norm(&gradient);
        if gradient_norm <= config.gradient_tolerance {
            return Ok(report(
                parameters,
                cost,
                gradient_norm,
                iteration,
                LbfgsTermination::GradientTolerance,
            ));
        }

        two_loop_direction(
            &gradient,
            &steps,
            &gradient_differences,
            &step_scalars,
            history_start,
            history_len,
            history_size,
            &mut direction,
        );

        let directional_derivative = dot(&gradient, &direction);
        debug_assert!(
            directional_derivative <= T::ZERO,
            "the two-loop direction is a descent direction"
        );

        let Some((trial_cost, step_length)) = backtrack(
            problem,
            &parameters,
            cost,
            &direction,
            directional_derivative,
            &mut trial_parameters,
            &mut trial_gradient,
            config,
        )?
        else {
            return Err(LbfgsError::LineSearchFailed { iteration });
        };

        let step_norm = euclidean_norm_of_scaled(&direction, step_length);
        let parameter_norm = euclidean_norm(&parameters);
        let previous_cost = cost;

        update_history(
            &direction,
            step_length,
            &trial_gradient,
            &gradient,
            &mut steps,
            &mut gradient_differences,
            &mut step_scalars,
            &mut history_start,
            &mut history_len,
            history_size,
        );
        gradient.copy_from_slice(&trial_gradient);
        parameters.copy_from_slice(&trial_parameters);
        cost = trial_cost;

        if step_norm <= config.step_tolerance * (parameter_norm + config.step_tolerance) {
            return Ok(report(
                parameters,
                cost,
                gradient_norm,
                iteration + 1,
                LbfgsTermination::StepTolerance,
            ));
        }
        // Relative against the previous cost, so the test means the same thing
        // whether the objective is in millimetres or signal counts.
        if previous_cost > T::ZERO
            && (previous_cost - cost) <= config.cost_tolerance * previous_cost
        {
            return Ok(report(
                parameters,
                cost,
                gradient_norm,
                iteration + 1,
                LbfgsTermination::CostTolerance,
            ));
        }
    }

    let gradient_norm = infinity_norm(&gradient);
    Ok(report(
        parameters,
        cost,
        gradient_norm,
        config.max_iterations,
        LbfgsTermination::IterationLimit,
    ))
}

/// The L-BFGS two-loop recursion: `direction = -Hₖ∇f`.
///
/// The initial Hessian approximation is the Barzilai–Borwein scalar `γI`
/// with `γ = (sᵀy)/(yᵀy)` from the most recent pair — the step length a
/// gradient step would take along the latest curvature — or the identity
/// before the first update. With an empty history the direction is plain
/// steepest descent, which is exactly the correct first iteration.
#[allow(clippy::too_many_arguments)]
fn two_loop_direction<T: LbfgsScalar>(
    gradient: &[T],
    steps: &[Vec<T>],
    gradient_differences: &[Vec<T>],
    step_scalars: &[T],
    history_start: usize,
    history_len: usize,
    history_size: usize,
    direction: &mut [T],
) {
    direction.copy_from_slice(gradient);
    if history_len == 0 {
        negate_in_place(direction);
        return;
    }

    // Ring order: position 0 is the oldest pair, position `history_len - 1`
    // the newest. While the history is still growing `history_start` is zero,
    // so this degenerates to plain indexing; once full it wraps modulo the
    // fixed size (never the spare `Vec` capacity, which may exceed it).
    let mut alphas = vec![T::ZERO; history_len];
    for position in (0..history_len).rev() {
        let index = (history_start + position) % history_size;
        let rho = step_scalars[index];
        let alpha = rho * dot(&steps[index], direction);
        alphas[position] = alpha;
        axpy(T::ZERO - alpha, &gradient_differences[index], direction);
    }

    let newest = (history_start + history_len - 1) % history_size;
    let curvature = dot(&steps[newest], &gradient_differences[newest]);
    let squared = dot(&gradient_differences[newest], &gradient_differences[newest]);
    if squared > T::ZERO {
        let gamma = curvature / squared;
        if gamma > T::ZERO {
            scale_in_place(direction, gamma);
        }
    }

    for (position, alpha) in alphas.iter().enumerate().take(history_len) {
        let index = (history_start + position) % history_size;
        let rho = step_scalars[index];
        let beta = rho * dot(&gradient_differences[index], direction);
        axpy(*alpha - beta, &steps[index], direction);
    }
    negate_in_place(direction);
}

/// Record the `(s, y)` curvature pair from the accepted step.
///
/// The pair is skipped unless `sᵀy > 0` — the curvature condition that keeps
/// the inverse-Hessian approximation positive definite. A non-positive inner
/// product means the objective curved the wrong way along the step (numerical
/// noise or non-convexity at this scale), and retaining it would poison every
/// subsequent direction.
#[allow(clippy::too_many_arguments)]
fn update_history<T: LbfgsScalar>(
    direction: &[T],
    step_length: T,
    new_gradient: &[T],
    old_gradient: &[T],
    steps: &mut Vec<Vec<T>>,
    gradient_differences: &mut Vec<Vec<T>>,
    step_scalars: &mut Vec<T>,
    history_start: &mut usize,
    history_len: &mut usize,
    history_size: usize,
) {
    let step: Vec<T> = direction.iter().map(|d| step_length * *d).collect();
    let difference: Vec<T> = new_gradient
        .iter()
        .zip(old_gradient.iter())
        .map(|(new, old)| *new - *old)
        .collect();
    let curvature = dot(&step, &difference);
    if curvature <= T::ZERO {
        return;
    }
    let rho = T::ONE / curvature;

    if *history_len < history_size {
        steps.push(step);
        gradient_differences.push(difference);
        step_scalars.push(rho);
        *history_len += 1;
    } else {
        let index = *history_start;
        steps[index] = step;
        gradient_differences[index] = difference;
        step_scalars[index] = rho;
        *history_start = (*history_start + 1) % history_size;
    }
}
