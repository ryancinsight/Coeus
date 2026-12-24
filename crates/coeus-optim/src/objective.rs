//! The objective contract shared by every solver that re-evaluates a scalar
//! cost at trial points.
//!
//! The gradient-descent optimizers in this crate step on gradients already
//! accumulated into parameters, which suits network training. The solvers
//! built on this contract instead own the iteration: they evaluate the cost
//! (and, where they need it, its gradient) at parameter vectors of their own
//! choosing, so the problem is a function, not a parameter inventory.
//!
//! Two levels share one parameter count and one error vocabulary:
//!
//! - [`Objective`] — the value alone. Derivative-free methods (Powell,
//!   Nelder–Mead, the (1+1) evolution strategy) need nothing more, and a
//!   line search along a fixed ray evaluates only values.
//! - [`SmoothObjective`] — the value with its gradient at the same point, for
//!   L-BFGS and the gradient-descent members of [`crate::minimize`].
//!
//! A smooth objective is an objective, so every derivative-free method also
//! accepts a smooth problem, and calls only its cheaper value path.

use coeus_core::{FloatElement, Scalar};

/// Real scalars the objective-driven solvers operate on.
///
/// The solvers' arithmetic is coeus's throughout — dense vector operations on
/// host slices — so any scalar with float conversions qualifies.
pub trait ObjectiveScalar: Scalar + FloatElement {}

impl<T: Scalar + FloatElement> ObjectiveScalar for T {}

/// Failure modes a problem definition can report to the solver.
#[derive(Debug, thiserror::Error)]
pub enum ObjectiveError {
    /// The objective is undefined at the trial parameters — a log of a
    /// non-positive signal, a square root of a negative diffusivity, a
    /// transform outside the region a metric can sample.
    ///
    /// This is not a solver failure. A solver that chose the trial point
    /// rejects it: the L-BFGS line search shrinks from it, and the
    /// derivative-free methods rank it worse than every defined point. Only
    /// at the iterate a gradient method must step from is it fatal.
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

/// A scalar objective `f(p)` over a dense parameter vector.
///
/// The solver owns the iteration and decides where to evaluate; it never
/// differentiates or optimizes on its own.
pub trait Objective<T: Scalar> {
    /// Number of free parameters.
    fn parameter_count(&self) -> usize;

    /// Evaluate `f(parameters)`.
    ///
    /// # Errors
    ///
    /// [`ObjectiveError::Domain`] when the model is undefined at these
    /// parameters, which a solver treats as a rejected trial point rather
    /// than a failure. [`ObjectiveError::Evaluation`] for unrecoverable
    /// failures.
    fn value(&self, parameters: &[T]) -> Result<T, ObjectiveError>;
}

/// A smooth objective: `f(p)` together with `∇f(p)`.
///
/// Implementors supply the value and the gradient at the same point in one
/// call, so a shared forward evaluation is never computed twice. The value
/// alone stays available through [`Objective::value`], which a line search or
/// a derivative-free method calls when it has no use for the gradient.
pub trait SmoothObjective<T: Scalar>: Objective<T> {
    /// Evaluate `f(parameters)` and write `∇f(parameters)` into `gradient`.
    ///
    /// # Errors
    ///
    /// As [`Objective::value`].
    fn value_and_gradient(&self, parameters: &[T], gradient: &mut [T])
        -> Result<T, ObjectiveError>;
}
