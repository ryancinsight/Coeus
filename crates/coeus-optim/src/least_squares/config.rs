//! Solver configuration and termination vocabulary.

use coeus_core::{FloatElement, Scalar};

use crate::dense::machine_epsilon;

/// Why the solver stopped.
///
/// Every variant except [`Self::IterationLimit`] is a derived criterion — a
/// statement about the problem's own quantities, not about effort spent.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Termination {
    /// `‖Jᵀr‖_∞ ≤ gradient_tolerance`: the point is stationary to tolerance.
    ///
    /// This certifies stationarity to tolerance, not uniqueness, global
    /// optimality, or local identifiability. The others say only that progress stopped.
    GradientTolerance,

    /// `‖Dδ‖ ≤ step_tolerance · (‖Dp‖ + step_tolerance)`: the step is negligible
    /// relative to the parameter scale.
    StepTolerance,

    /// Both actual and predicted relative cost reductions fell below `cost_tolerance`.
    CostTolerance,

    /// The iteration cap was reached with no criterion met.
    ///
    /// The returned parameters are the best accepted point, but they are not
    /// certified: treat this as a diagnostic, not a converged fit.
    IterationLimit,
}

impl Termination {
    /// Whether a derived convergence criterion was met. This does not imply
    /// parameter identifiability; see [`super::diagnose_jacobian`].
    ///
    /// `false` only for [`Self::IterationLimit`], where the solver ran out of
    /// budget rather than converging.
    #[must_use]
    pub const fn is_converged(self) -> bool {
        !matches!(self, Self::IterationLimit)
    }
}

/// Levenberg-Marquardt tuning.
///
/// The tolerance defaults are `sqrt(ε)` for the working scalar type, the
/// standard choice for a first-order criterion evaluated in floating point: a
/// residual computed to relative accuracy `ε` cannot certify stationarity below
/// roughly `sqrt(ε)`, so a tighter request only buys iterations spent on noise.
#[derive(Clone, Copy, Debug)]
pub struct LevenbergMarquardtConfig<T> {
    /// Stop when `‖Jᵀr‖_∞` falls to or below this.
    pub gradient_tolerance: T,
    /// Stop when the relative parameter step falls to or below this.
    pub step_tolerance: T,
    /// Stop when both actual and predicted relative cost reductions are this small.
    pub cost_tolerance: T,
    /// Maximum trial steps, including rejections, before reporting [`Termination::IterationLimit`].
    pub max_iterations: usize,
    /// Initial damping factor `λ`, bounded to `[ε², 1/ε]`.
    pub initial_damping: T,
    /// Maximum damping multiplier on repeated rejections (starts at two).
    pub damping_increase: T,
    /// Maximum damping divisor on agreement with the local model.
    pub damping_decrease: T,
}

impl<T: Scalar + FloatElement> Default for LevenbergMarquardtConfig<T> {
    fn default() -> Self {
        let sqrt_epsilon = machine_epsilon::<T>().sqrt_val();
        Self {
            gradient_tolerance: sqrt_epsilon,
            step_tolerance: sqrt_epsilon,
            cost_tolerance: sqrt_epsilon,
            // Small dense problems of the kind this solver targets converge in
            // single-digit iterations; the cap is a runaway guard, not a budget
            // callers are expected to tune.
            max_iterations: 100,
            initial_damping: <T as FloatElement>::from_f64(1e-3),
            damping_increase: <T as FloatElement>::from_f64(10.0),
            damping_decrease: <T as FloatElement>::from_f64(3.0),
        }
    }
}

/// Outcome of a Levenberg-Marquardt solve.
#[derive(Clone, Debug)]
pub struct LeastSquaresReport<T> {
    /// Best accepted parameters.
    pub parameters: Vec<T>,
    /// `0.5‖r‖²` at [`Self::parameters`].
    pub cost: T,
    /// `‖Jᵀr‖_∞` at [`Self::parameters`].
    pub gradient_norm: T,
    /// Trial steps executed, including rejected steps.
    pub iterations: usize,
    /// Why the solver stopped.
    pub termination: Termination,
}
