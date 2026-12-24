//! The outcome and failure vocabulary every minimizer in the family shares.

use crate::objective::ObjectiveError;

/// Why a minimizer stopped.
///
/// One vocabulary for the whole family, so a caller that swaps optimizers
/// reads the outcome the same way. Each optimizer documents which variants it
/// can produce; [`Self::is_converged`] separates the derived criteria from the
/// effort and caller stops.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum StopReason {
    /// The iteration cap was reached with no criterion met.
    IterationLimit,
    /// The scaled gradient magnitude fell below the configured tolerance.
    GradientMagnitudeTolerance,
    /// The relaxed step length fell below the configured minimum.
    StepTooSmall,
    /// The windowed energy-profile slope fell to the configured minimum
    /// convergence value.
    ConvergenceWindow,
    /// Successive sweeps changed the value by less than the relative value
    /// tolerance.
    ValueTolerance,
    /// The simplex shrank below both its parameter and its value tolerance.
    SimplexTolerance,
    /// The search distribution's Frobenius norm fell below its epsilon.
    SearchRadiusTolerance,
    /// The observer returned [`ControlFlow::Break`](std::ops::ControlFlow).
    ObserverStopped,
}

impl StopReason {
    /// Whether a derived convergence criterion was met.
    ///
    /// `false` for [`Self::IterationLimit`] (budget exhausted) and
    /// [`Self::ObserverStopped`] (the caller ended the run): the returned
    /// parameters are then the optimizer's current answer, not a certified one.
    #[must_use]
    pub const fn is_converged(self) -> bool {
        !matches!(self, Self::IterationLimit | Self::ObserverStopped)
    }
}

/// Outcome of a minimization.
#[derive(Clone, Debug)]
pub struct MinimizerReport<T> {
    /// The parameters the optimizer returns — its final iterate, or its best
    /// point where the optimizer documents that it returns the best.
    pub parameters: Vec<T>,
    /// `f` at [`Self::parameters`].
    pub value: T,
    /// Iterations executed, counted as each optimizer documents its iteration.
    pub iterations: usize,
    /// Objective evaluations spent, gradient evaluations included.
    pub evaluations: usize,
    /// The optimizer's step measure at the last iteration, as each optimizer
    /// documents it (a step length, a learning rate, a search radius).
    pub step: T,
    /// Why the optimizer stopped.
    pub stop_reason: StopReason,
}

/// Invalid optimizer configuration, reported before any evaluation.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ConfigError {
    /// A field that must be finite is not.
    #[error("{field} must be finite")]
    NonFinite {
        /// The offending field.
        field: &'static str,
    },
    /// A field that must be strictly positive is not.
    #[error("{field} must be positive, got {value}")]
    NotPositive {
        /// The offending field.
        field: &'static str,
        /// Its value.
        value: f64,
    },
    /// A field that must be non-negative is negative.
    #[error("{field} must be non-negative, got {value}")]
    Negative {
        /// The offending field.
        field: &'static str,
        /// Its value.
        value: f64,
    },
    /// A field lies outside the open interval it must occupy.
    #[error("{field} must lie in ({lower}, {upper}), got {value}")]
    OutOfRange {
        /// The offending field.
        field: &'static str,
        /// Its value.
        value: f64,
        /// Exclusive lower bound.
        lower: f64,
        /// Exclusive upper bound.
        upper: f64,
    },
    /// A count that must be at least one is zero.
    #[error("{field} must be at least one")]
    ZeroCount {
        /// The offending field.
        field: &'static str,
    },
    /// A per-parameter vector (scales, simplex offsets) does not match the
    /// parameter count.
    #[error("{field} needs {expected} entries, got {actual}")]
    LengthMismatch {
        /// The offending field.
        field: &'static str,
        /// The problem's parameter count.
        expected: usize,
        /// The number of entries supplied.
        actual: usize,
    },
    /// A per-parameter scale is not finite and positive.
    #[error("parameter scale {index} must be finite and positive, got {value}")]
    InvalidScale {
        /// Index of the offending scale.
        index: usize,
        /// Its value.
        value: f64,
    },
}

/// Failure of a minimization, as distinct from a stop.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum MinimizerError {
    /// The initial parameter vector length disagrees with the problem.
    #[error("expected {expected} parameters, got {actual}")]
    ParameterCount {
        /// What the problem declares.
        expected: usize,
        /// What the caller supplied.
        actual: usize,
    },
    /// The configuration is invalid.
    #[error(transparent)]
    Config(#[from] ConfigError),
    /// The problem reported an unrecoverable failure — an evaluation error, or
    /// a domain error at an iterate a gradient method must step from.
    #[error(transparent)]
    Problem(#[from] ObjectiveError),
    /// The objective produced a NaN or `-∞` value, or a non-finite gradient.
    #[error("non-finite {evaluation} at iteration {iteration}")]
    NonFinite {
        /// Which evaluation produced it.
        evaluation: &'static str,
        /// Iteration it appeared at.
        iteration: usize,
    },
}
