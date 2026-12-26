//! Damped Gauss-Newton (Levenberg-Marquardt) for small dense problems.

use coeus_core::{FloatElement, Scalar};
use leto::{Array1, Array2};
use leto_ops::{cholesky_solve, RealScalar};

use crate::dense::{dot, euclidean_norm, infinity_norm, is_finite};

use super::config::{
    ActiveBound, LeastSquaresReport, LevenbergMarquardtConfig, ParameterBounds, Termination,
};
use super::problem::{LeastSquaresProblem, ProblemError};

/// Failure modes of the solver itself, as distinct from the problem's.
#[derive(Debug, thiserror::Error)]
pub enum SolverError {
    /// The initial parameter vector length disagrees with the problem.
    #[error("expected {expected} parameters, got {actual}")]
    ParameterCount {
        /// What the problem declares.
        expected: usize,
        /// What the caller supplied.
        actual: usize,
    },

    /// A least-squares problem needs at least as many residuals as parameters.
    ///
    /// With fewer, `JᵀJ` is singular by construction and the fit is
    /// underdetermined: damping would mask that rather than solve it.
    #[error("underdetermined: {residuals} residuals for {parameters} parameters")]
    Underdetermined {
        /// Residual count.
        residuals: usize,
        /// Parameter count.
        parameters: usize,
    },

    /// The problem reported an unrecoverable evaluation failure.
    #[error(transparent)]
    Problem(#[from] ProblemError),

    /// The damped normal equations stayed unsolvable up to the damping cap.
    ///
    /// Damping drives `JᵀJ + λ·diag(JᵀJ)` toward diagonal dominance, so this
    /// means the Jacobian is degenerate rather than merely ill-conditioned.
    #[error("normal equations remained singular at maximum damping")]
    Singular,

    /// The model produced a non-finite residual or Jacobian entry.
    #[error("non-finite value in {evaluation} at iteration {iteration}")]
    NonFinite {
        /// Which evaluation produced it.
        evaluation: &'static str,
        /// Iteration it appeared at.
        iteration: usize,
    },

    /// The supplied [`ParameterBounds`] do not form a box over the
    /// problem's parameters: a length mismatch, a lower entry above its
    /// upper entry, or a NaN entry (which fences nothing, since every
    /// comparison against NaN is false).
    #[error("invalid parameter bounds: {reason}")]
    InvalidBounds {
        /// What makes the bounds invalid.
        reason: String,
    },
}

/// Scalars this solver operates on.
///
/// Composes coeus's element vocabulary with leto's dense-linear-algebra
/// vocabulary, the same bridge `AttentionScalar` uses in `coeus-cpu`: the
/// solver's arithmetic is coeus's, and the normal-equations solve is leto's.
pub trait LeastSquaresScalar: Scalar + RealScalar + FloatElement {}

impl<T: Scalar + RealScalar + FloatElement> LeastSquaresScalar for T {}

/// Damping is abandoned past this factor; beyond it the step is numerically a
/// zero-length gradient step and further increases cannot recover a solve.
const MAX_DAMPING_EXPONENT: u32 = 30;

/// Solve `min 0.5‖r(p)‖²` by damped Gauss-Newton from `initial_parameters`.
///
/// Each iteration solves the damped normal equations
///
/// ```text
/// (JᵀJ + λ · diag(JᵀJ)) δ = -Jᵀr
/// ```
///
/// and accepts `p + δ` when it reduces the cost. Damping is scaled by
/// `diag(JᵀJ)` rather than the identity (Marquardt's modification), which makes
/// the step invariant to rescaling of individual parameters — a diffusion model
/// mixing diffusivities near `1e-3` with signal amplitudes near `1e3` is
/// exactly the badly-scaled case that motivates it.
///
/// Convergence is decided by the derived criteria in
/// [`LevenbergMarquardtConfig`]; the iteration cap is a runaway guard and is
/// reported as a non-converged [`Termination::IterationLimit`].
///
/// # Errors
///
/// [`SolverError`] for a malformed problem, an unrecoverable evaluation
/// failure, a non-finite model value, or a Jacobian degenerate enough that
/// damping cannot produce a solvable system.
pub fn levenberg_marquardt<T, P>(
    problem: &P,
    initial_parameters: &[T],
    config: &LevenbergMarquardtConfig<T>,
) -> Result<LeastSquaresReport<T>, SolverError>
where
    T: LeastSquaresScalar,
    P: LeastSquaresProblem<T>,
{
    let parameter_count = problem.parameter_count();
    let residual_count = problem.residual_count();

    if initial_parameters.len() != parameter_count {
        return Err(SolverError::ParameterCount {
            expected: parameter_count,
            actual: initial_parameters.len(),
        });
    }
    if residual_count < parameter_count {
        return Err(SolverError::Underdetermined {
            residuals: residual_count,
            parameters: parameter_count,
        });
    }

    let mut parameters = initial_parameters.to_vec();
    let mut residuals = vec![T::ZERO; residual_count];
    let mut jacobian = vec![T::ZERO; residual_count * parameter_count];
    let mut trial_parameters = vec![T::ZERO; parameter_count];
    let mut trial_residuals = vec![T::ZERO; residual_count];

    problem.residuals(&parameters, &mut residuals)?;
    check_finite(&residuals, "residuals", 0)?;
    let mut cost = half_sum_of_squares(&residuals);
    let mut damping = config.initial_damping;

    for iteration in 0..config.max_iterations {
        problem.jacobian(&parameters, &mut jacobian)?;
        check_finite(&jacobian, "jacobian", iteration)?;

        let gradient = jacobian_transpose_times(&jacobian, &residuals, parameter_count);
        let gradient_norm = infinity_norm(&gradient);
        if gradient_norm <= config.gradient_tolerance {
            return Ok(report(
                parameters,
                cost,
                gradient_norm,
                iteration,
                Termination::GradientTolerance,
            ));
        }

        let normal_matrix = jacobian_transpose_jacobian(&jacobian, parameter_count);
        let Some(step) = solve_damped(
            &normal_matrix,
            &gradient,
            parameter_count,
            &mut damping,
            config,
        ) else {
            return Err(SolverError::Singular);
        };

        for (slot, (current, delta)) in trial_parameters
            .iter_mut()
            .zip(parameters.iter().zip(step.iter()))
        {
            *slot = *current + *delta;
        }

        // A domain error is a statement about the trial point, not the solve:
        // treat it exactly like a cost increase and let damping pull the next
        // trial back toward the last accepted point.
        let trial_cost = match problem.residuals(&trial_parameters, &mut trial_residuals) {
            Ok(()) if trial_residuals.iter().all(|value| is_finite(*value)) => {
                Some(half_sum_of_squares(&trial_residuals))
            }
            Ok(()) => None,
            Err(ProblemError::Domain { .. }) => None,
            Err(error) => return Err(error.into()),
        };

        let accepted = trial_cost.is_some_and(|trial| trial < cost);
        if !accepted {
            damping *= config.damping_increase;
            continue;
        }

        let step_norm = euclidean_norm(&step);
        let parameter_norm = euclidean_norm(&parameters);
        let previous_cost = cost;

        parameters.copy_from_slice(&trial_parameters);
        residuals.copy_from_slice(&trial_residuals);
        cost = trial_cost.unwrap_or(cost);
        damping = damping / config.damping_decrease;

        if step_norm <= config.step_tolerance * (parameter_norm + config.step_tolerance) {
            return Ok(report(
                parameters,
                cost,
                gradient_norm,
                iteration + 1,
                Termination::StepTolerance,
            ));
        }
        // Relative against the previous cost, so the test means the same thing
        // whether residuals are in millimetres or signal counts.
        if previous_cost > T::ZERO
            && (previous_cost - cost) <= config.cost_tolerance * previous_cost
        {
            return Ok(report(
                parameters,
                cost,
                gradient_norm,
                iteration + 1,
                Termination::CostTolerance,
            ));
        }
    }

    problem.jacobian(&parameters, &mut jacobian)?;
    let gradient = jacobian_transpose_times(&jacobian, &residuals, parameter_count);
    let gradient_norm = infinity_norm(&gradient);
    Ok(report(
        parameters,
        cost,
        gradient_norm,
        config.max_iterations,
        Termination::IterationLimit,
    ))
}

/// Solve `min 0.5‖r(p)‖²` subject to the box `bounds`, by bounded
/// Levenberg-Marquardt.
///
/// The method is the unbounded solver's active-set extension, not a
/// reparameterization. At each iteration a parameter sitting on a bound
/// whose gradient points out of the box — the unconstrained step would
/// push it further against the fence — is pinned: it leaves the free set,
/// and the damped normal equations are solved over the free parameters
/// only. The trial point is the step clamped back into the box, so the
/// problem is never evaluated at an infeasible point, and a parameter
/// whose optimum lies on a bound lands on it exactly and stays there
/// while its gradient keeps pointing outward. A pinned parameter whose
/// gradient turns inward re-enters the free set on the next iteration.
///
/// Termination mirrors the unbounded criteria with one substitution: the
/// gradient test uses the projected gradient, whose pinned components
/// contribute zero, so a bound-active optimum — where `‖Jᵀr‖_∞` itself is
/// generally nonzero — can still certify. The report's `gradient_norm`
/// remains the unconstrained `‖Jᵀr‖_∞`; [`LeastSquaresReport::active_bounds`]
/// names the bounds the solution terminated on.
///
/// An infeasible start is projected into the box before the first
/// evaluation, not refused: the solver already treats a start as a guess
/// to be corrected (a domain error mid-solve is a rejected step, not a
/// failure), and projection is the same posture at iteration zero. The
/// projection is visible in that the first evaluation is the projected
/// point.
///
/// Bounds that never activate change nothing: with an empty active set
/// and no clamped step, each iteration is arithmetically the unbounded
/// one, and [`ParameterBounds::unbounded`] reproduces
/// [`levenberg_marquardt`] bit for bit.
///
/// # Errors
///
/// As [`levenberg_marquardt`], plus [`SolverError::InvalidBounds`] when
/// the bounds do not form a box over the problem's parameters.
pub fn levenberg_marquardt_bounded<T, P>(
    problem: &P,
    initial_parameters: &[T],
    config: &LevenbergMarquardtConfig<T>,
    bounds: &ParameterBounds<T>,
) -> Result<LeastSquaresReport<T>, SolverError>
where
    T: LeastSquaresScalar,
    P: LeastSquaresProblem<T>,
{
    let parameter_count = problem.parameter_count();
    let residual_count = problem.residual_count();

    if initial_parameters.len() != parameter_count {
        return Err(SolverError::ParameterCount {
            expected: parameter_count,
            actual: initial_parameters.len(),
        });
    }
    if residual_count < parameter_count {
        return Err(SolverError::Underdetermined {
            residuals: residual_count,
            parameters: parameter_count,
        });
    }
    validate_bounds(bounds, parameter_count)?;

    let mut parameters = initial_parameters.to_vec();
    for ((value, lower), upper) in parameters
        .iter_mut()
        .zip(bounds.lower())
        .zip(bounds.upper())
    {
        *value = clamp(*value, *lower, *upper);
    }

    let mut residuals = vec![T::ZERO; residual_count];
    let mut jacobian = vec![T::ZERO; residual_count * parameter_count];
    let mut trial_parameters = vec![T::ZERO; parameter_count];
    let mut trial_residuals = vec![T::ZERO; residual_count];

    problem.residuals(&parameters, &mut residuals)?;
    check_finite(&residuals, "residuals", 0)?;
    let mut cost = half_sum_of_squares(&residuals);
    let mut damping = config.initial_damping;

    for iteration in 0..config.max_iterations {
        problem.jacobian(&parameters, &mut jacobian)?;
        check_finite(&jacobian, "jacobian", iteration)?;

        let gradient = jacobian_transpose_times(&jacobian, &residuals, parameter_count);
        let gradient_norm = infinity_norm(&gradient);
        let pinned = pinned_parameters(&gradient, &parameters, bounds);
        if projected_gradient_norm(&gradient, &pinned) <= config.gradient_tolerance {
            return Ok(bounded_report(
                parameters,
                cost,
                gradient_norm,
                iteration,
                Termination::GradientTolerance,
                bounds,
            ));
        }

        let normal_matrix = jacobian_transpose_jacobian(&jacobian, parameter_count);
        let Some(step) = solve_free_step(
            &normal_matrix,
            &gradient,
            &pinned,
            parameter_count,
            &mut damping,
            config,
        ) else {
            return Err(SolverError::Singular);
        };

        for (((slot, (current, delta)), lower), upper) in trial_parameters
            .iter_mut()
            .zip(parameters.iter().zip(step.iter()))
            .zip(bounds.lower())
            .zip(bounds.upper())
        {
            *slot = clamp(*current + *delta, *lower, *upper);
        }

        // As in the unbounded solver, a domain error is a rejected step.
        // Clamping already keeps every trial inside the box; a domain error
        // here is the model's own narrower restriction.
        let trial_cost = match problem.residuals(&trial_parameters, &mut trial_residuals) {
            Ok(()) if trial_residuals.iter().all(|value| is_finite(*value)) => {
                Some(half_sum_of_squares(&trial_residuals))
            }
            Ok(()) => None,
            Err(ProblemError::Domain { .. }) => None,
            Err(error) => return Err(error.into()),
        };

        let accepted = trial_cost.is_some_and(|trial| trial < cost);
        if !accepted {
            damping *= config.damping_increase;
            continue;
        }

        let step_norm = euclidean_norm(&step);
        let parameter_norm = euclidean_norm(&parameters);
        let previous_cost = cost;

        parameters.copy_from_slice(&trial_parameters);
        residuals.copy_from_slice(&trial_residuals);
        cost = trial_cost.unwrap_or(cost);
        damping = damping / config.damping_decrease;

        if step_norm <= config.step_tolerance * (parameter_norm + config.step_tolerance) {
            return Ok(bounded_report(
                parameters,
                cost,
                gradient_norm,
                iteration + 1,
                Termination::StepTolerance,
                bounds,
            ));
        }
        if previous_cost > T::ZERO
            && (previous_cost - cost) <= config.cost_tolerance * previous_cost
        {
            return Ok(bounded_report(
                parameters,
                cost,
                gradient_norm,
                iteration + 1,
                Termination::CostTolerance,
                bounds,
            ));
        }
    }

    problem.jacobian(&parameters, &mut jacobian)?;
    let gradient = jacobian_transpose_times(&jacobian, &residuals, parameter_count);
    let gradient_norm = infinity_norm(&gradient);
    Ok(bounded_report(
        parameters,
        cost,
        gradient_norm,
        config.max_iterations,
        Termination::IterationLimit,
        bounds,
    ))
}

/// Refuse bounds that do not form a box over `parameter_count` parameters.
///
/// The ordering test covers an inverted pair and any NaN entry alike:
/// `partial_cmp` returns `None` for a NaN fence, so it is refused by the
/// same branch as an inverted one.
fn validate_bounds<T: Scalar>(
    bounds: &ParameterBounds<T>,
    parameter_count: usize,
) -> Result<(), SolverError> {
    if bounds.lower().len() != parameter_count || bounds.upper().len() != parameter_count {
        return Err(SolverError::InvalidBounds {
            reason: format!(
                "expected {parameter_count} lower and upper entries, got {} and {}",
                bounds.lower().len(),
                bounds.upper().len()
            ),
        });
    }
    for (index, (lower, upper)) in bounds.lower().iter().zip(bounds.upper()).enumerate() {
        // `partial_cmp` returns `None` exactly when an entry is NaN, so the
        // NaN fence and the inverted fence are the same refusal.
        let ordered = matches!(
            lower.partial_cmp(upper),
            Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
        );
        if !ordered {
            return Err(SolverError::InvalidBounds {
                reason: format!(
                    "parameter {index}: lower bound is not below or equal to the upper bound"
                ),
            });
        }
    }
    Ok(())
}

fn clamp<T: Scalar>(value: T, lower: T, upper: T) -> T {
    if value < lower {
        lower
    } else if value > upper {
        upper
    } else {
        value
    }
}

/// The active set: parameter `i` is pinned when it sits on a bound and its
/// gradient points out of the box — at the lower bound with a positive
/// gradient (the descent direction leaves through the floor), or at the
/// upper bound with a negative gradient.
fn pinned_parameters<T: Scalar>(
    gradient: &[T],
    parameters: &[T],
    bounds: &ParameterBounds<T>,
) -> Vec<bool> {
    gradient
        .iter()
        .zip(parameters)
        .zip(bounds.lower())
        .zip(bounds.upper())
        .map(|(((gradient, value), lower), upper)| {
            (*value <= *lower && *gradient > T::ZERO) || (*value >= *upper && *gradient < T::ZERO)
        })
        .collect()
}

/// `‖Jᵀr‖_∞` with pinned components zeroed: the stationarity measure of
/// the constrained problem, zero at a bound-active optimum whose raw
/// gradient is not.
fn projected_gradient_norm<T: Scalar>(gradient: &[T], pinned: &[bool]) -> T {
    gradient
        .iter()
        .zip(pinned)
        .fold(T::ZERO, |best, (value, is_pinned)| {
            if *is_pinned {
                best
            } else {
                let magnitude = value.abs_val();
                if magnitude > best {
                    magnitude
                } else {
                    best
                }
            }
        })
}

/// The damped step over the free parameters, embedded in a full-length
/// vector whose pinned entries are zero.
///
/// With nothing pinned this is exactly the unbounded `solve_damped` call:
/// the reduced system is the full system, entry for entry.
fn solve_free_step<T: LeastSquaresScalar>(
    normal_matrix: &[T],
    gradient: &[T],
    pinned: &[bool],
    parameter_count: usize,
    damping: &mut T,
    config: &LevenbergMarquardtConfig<T>,
) -> Option<Vec<T>> {
    let free: Vec<usize> = (0..parameter_count)
        .filter(|index| !pinned[*index])
        .collect();
    if free.len() == parameter_count {
        return solve_damped(normal_matrix, gradient, parameter_count, damping, config);
    }
    // An empty free set cannot reach here: it would make the projected
    // gradient zero, and the caller's gradient test fires first.
    let reduced_matrix: Vec<T> = free
        .iter()
        .flat_map(|row| {
            free.iter()
                .map(move |column| normal_matrix[row * parameter_count + column])
        })
        .collect();
    let reduced_gradient: Vec<T> = free.iter().map(|index| gradient[*index]).collect();
    let reduced_step = solve_damped(
        &reduced_matrix,
        &reduced_gradient,
        free.len(),
        damping,
        config,
    )?;
    let mut step = vec![T::ZERO; parameter_count];
    for (slot, value) in free.iter().zip(reduced_step) {
        step[*slot] = value;
    }
    Some(step)
}

/// The bounds active at `parameters`, for the report.
fn active_bounds_at<T: Scalar + FloatElement>(
    parameters: &[T],
    bounds: &ParameterBounds<T>,
) -> Vec<Option<ActiveBound>> {
    parameters
        .iter()
        .zip(bounds.lower())
        .zip(bounds.upper())
        .map(|((value, lower), upper)| {
            if is_finite(*lower) && *value <= *lower {
                Some(ActiveBound::Lower)
            } else if is_finite(*upper) && *value >= *upper {
                Some(ActiveBound::Upper)
            } else {
                None
            }
        })
        .collect()
}

fn bounded_report<T: Scalar + FloatElement>(
    parameters: Vec<T>,
    cost: T,
    gradient_norm: T,
    iterations: usize,
    termination: Termination,
    bounds: &ParameterBounds<T>,
) -> LeastSquaresReport<T> {
    let mut outcome = report(
        parameters.clone(),
        cost,
        gradient_norm,
        iterations,
        termination,
    );
    outcome.active_bounds = active_bounds_at(&parameters, bounds);
    outcome
}

/// Solve the damped system, raising damping until it is solvable.
///
/// Returns the step `δ`, or `None` once damping passes the cap without
/// producing a solvable system. `damping` is left at the value that worked, so
/// the caller's accept/reject update continues from it.
fn solve_damped<T: LeastSquaresScalar>(
    normal_matrix: &[T],
    gradient: &[T],
    parameter_count: usize,
    damping: &mut T,
    config: &LevenbergMarquardtConfig<T>,
) -> Option<Vec<T>> {
    let mut damped = vec![T::ZERO; parameter_count * parameter_count];
    let negative_gradient: Vec<T> = gradient.iter().map(|value| T::ZERO - *value).collect();

    let rhs = Array1::from_shape_vec([parameter_count], negative_gradient).ok()?;

    for _ in 0..MAX_DAMPING_EXPONENT {
        damped.copy_from_slice(normal_matrix);
        for index in 0..parameter_count {
            let diagonal = normal_matrix[index * parameter_count + index];
            // A structurally zero diagonal means the parameter has no local
            // influence; fall back to absolute damping so the row stays
            // solvable rather than scaling by nothing.
            let scale = if diagonal > T::ZERO { diagonal } else { T::ONE };
            damped[index * parameter_count + index] = diagonal + *damping * scale;
        }

        // The damped matrix is symmetric positive definite whenever damping is
        // positive and the Jacobian has full column rank, so Cholesky is the
        // correct factorization and its failure is the signal to raise damping.
        let matrix =
            Array2::from_shape_vec([parameter_count, parameter_count], damped.clone()).ok()?;
        if let Ok(step) = cholesky_solve(&matrix.view(), &rhs.view()) {
            if let Some(values) = step.as_slice() {
                return Some(values.to_vec());
            }
        }

        *damping *= config.damping_increase;
    }

    None
}

/// `JᵀJ`, row-major and symmetric.
fn jacobian_transpose_jacobian<T: Scalar>(jacobian: &[T], parameter_count: usize) -> Vec<T> {
    let residual_count = jacobian.len() / parameter_count;
    let mut product = vec![T::ZERO; parameter_count * parameter_count];
    for row in 0..parameter_count {
        for column in row..parameter_count {
            let mut sum = T::ZERO;
            for residual in 0..residual_count {
                let base = residual * parameter_count;
                sum += jacobian[base + row] * jacobian[base + column];
            }
            product[row * parameter_count + column] = sum;
            product[column * parameter_count + row] = sum;
        }
    }
    product
}

/// `Jᵀr`, the gradient of `0.5‖r‖²`.
fn jacobian_transpose_times<T: Scalar>(
    jacobian: &[T],
    residuals: &[T],
    parameter_count: usize,
) -> Vec<T> {
    let mut gradient = vec![T::ZERO; parameter_count];
    for (residual_index, residual) in residuals.iter().enumerate() {
        let base = residual_index * parameter_count;
        for (parameter, slot) in gradient.iter_mut().enumerate() {
            *slot += jacobian[base + parameter] * *residual;
        }
    }
    gradient
}

fn half_sum_of_squares<T: Scalar + FloatElement>(values: &[T]) -> T {
    dot(values, values) / <T as FloatElement>::from_f64(2.0)
}

fn check_finite<T: Scalar + FloatElement>(
    values: &[T],
    evaluation: &'static str,
    iteration: usize,
) -> Result<(), SolverError> {
    if values.iter().all(|value| is_finite(*value)) {
        Ok(())
    } else {
        Err(SolverError::NonFinite {
            evaluation,
            iteration,
        })
    }
}

fn report<T>(
    parameters: Vec<T>,
    cost: T,
    gradient_norm: T,
    iterations: usize,
    termination: Termination,
) -> LeastSquaresReport<T> {
    LeastSquaresReport {
        parameters,
        cost,
        gradient_norm,
        iterations,
        termination,
        active_bounds: Vec::new(),
    }
}
