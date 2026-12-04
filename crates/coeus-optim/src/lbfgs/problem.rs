//! The smooth-unconstrained-minimization problem contract.
//!
//! A scalar objective with its gradient. The solver owns the iteration,
//! the inverse-Hessian approximation, the line search, and the convergence
//! tests; it never differentiates on its own.

use coeus_core::Scalar;

/// Failure modes a problem definition can report to the solver.
#[derive(Debug, thiserror::Error)]
pub enum ObjectiveError {
    /// The objective is undefined at the trial parameters — a log of a
    /// non-positive signal, a square root of a negative diffusivity.
    ///
    /// This is not a solver failure: L-BFGS responds by rejecting the trial
    /// step, which the backtracking line search treats exactly like an
    /// insufficient-decrease step and shrinks from.
    #[error("objective undefined at the trial parameters: {reason}")]
    Domain {
        /// What made the evaluation invalid.
        reason: String,
    },

    /// Evaluation failed for a reason the solver cannot recover from.
    #[error("objective evaluation failed: {reason}")]
    Evaluation {
        /// What failed.
        reason: String,
    },
}

/// A smooth unconstrained problem: minimize `f(p)` given `∇f(p)`.
///
/// Implementors supply the objective value and its gradient at the same
/// point in one call, so a shared forward evaluation is never computed
/// twice. The solver owns the iteration, the inverse-Hessian approximation,
/// and the line search; it never differentiates or optimizes on its own.
///
/// # Why an objective contract rather than an [`Optimizer`](crate::Optimizer)
///
/// The gradient-descent optimizers in this crate step on gradients already
/// accumulated into parameters, which suits network training. A quasi-Newton
/// solver instead re-evaluates the model at trial points to decide whether a
/// step is acceptable, and builds its own curvature history from successive
/// gradients. The two are different contracts, not two spellings of one.
pub trait SmoothObjective<T: Scalar> {
    /// Number of free parameters.
    fn parameter_count(&self) -> usize;

    /// Evaluate `f(parameters)` and `∇f(parameters)` together.
    ///
    /// # Errors
    ///
    /// [`ObjectiveError::Domain`] when the model is undefined at these
    /// parameters, which the solver treats as a rejected trial step rather
    /// than a failure. [`ObjectiveError::Evaluation`] for unrecoverable
    /// failures.
    fn value_and_gradient(&self, parameters: &[T], gradient: &mut [T])
        -> Result<T, ObjectiveError>;
}
