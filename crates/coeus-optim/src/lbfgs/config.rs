//! Solver configuration and termination vocabulary.

use coeus_core::{FloatElement, Scalar};

/// Why the solver stopped.
///
/// Every variant except [`Self::IterationLimit`] is a derived criterion — a
/// statement about the problem's own quantities, not about effort spent.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LbfgsTermination {
    /// `‖∇f‖_∞ ≤ gradient_tolerance`: the point is stationary to tolerance.
    ///
    /// This is the criterion that actually certifies a minimum. The others say
    /// only that progress stopped.
    GradientTolerance,

    /// `‖δ‖ ≤ step_tolerance · (‖p‖ + step_tolerance)`: the step is negligible
    /// relative to the parameter scale.
    StepTolerance,

    /// The relative reduction in `f` fell below `cost_tolerance`.
    CostTolerance,

    /// The iteration cap was reached with no criterion met.
    ///
    /// The returned parameters are the best accepted point, but they are not
    /// certified: treat this as a diagnostic, not a converged fit.
    IterationLimit,
}

impl LbfgsTermination {
    /// Whether a derived convergence criterion was met.
    ///
    /// `false` only for [`Self::IterationLimit`], where the solver ran out of
    /// budget rather than converging.
    #[must_use]
    pub const fn is_converged(self) -> bool {
        !matches!(self, Self::IterationLimit)
    }
}

/// L-BFGS tuning.
///
/// The tolerance defaults are `sqrt(ε)` for the working scalar type, the
/// standard choice for a first-order criterion evaluated in floating point:
/// an objective computed to relative accuracy `ε` cannot certify stationarity
/// below roughly `sqrt(ε)`, so a tighter request only buys iterations spent on
/// noise. The backtracking constants are the Nocedal–Wright recommendations:
/// `c1 = 1e-4` for the sufficient-decrease (Armijo) condition and a halving
/// backtrack, which together guarantee a finite line search on any smooth
/// objective bounded below along the search ray.
#[derive(Clone, Copy, Debug)]
pub struct LbfgsConfig<T> {
    /// Stop when `‖∇f‖_∞` falls to or below this.
    pub gradient_tolerance: T,
    /// Stop when the relative parameter step falls to or below this.
    pub step_tolerance: T,
    /// Stop when the relative cost reduction falls to or below this.
    pub cost_tolerance: T,
    /// Maximum iterations before reporting [`LbfgsTermination::IterationLimit`].
    pub max_iterations: usize,
    /// Number of `(s, y)` curvature pairs retained in the history.
    pub history_size: usize,
    /// Armijo sufficient-decrease constant.
    pub armijo_constant: T,
    /// Curvature constant for the strong Wolfe conditions.
    ///
    /// The accepted step satisfies `|∇f(p + αd)ᵀd| ≤ c₂|∇f(p)ᵀd|` with
    /// `c₂ = wolfe_curvature`. The Nocedal–Wright recommendation for
    /// quasi-Newton methods is `0.9`: lenient enough to accept long steps that
    /// build useful curvature history, strict enough to keep the `sᵀy > 0`
    /// update guard meaningful.
    pub wolfe_curvature: T,
    /// Factor the trial step is multiplied by on each backtrack.
    pub backtrack_factor: T,
    /// Factor the trial step is multiplied by on each bracket expansion.
    pub bracket_factor: T,
    /// Smallest trial step before the line search gives up the iteration.
    pub min_step: T,
}

impl<T: Scalar + FloatElement> LbfgsConfig<T> {
    /// Machine epsilon of `T`, obtained through the scalar's own round-trip.
    ///
    /// `Scalar` exposes no epsilon associated constant, so this derives it by
    /// bisection on the round-tripped value — exact for IEEE binary formats and
    /// evaluated once per construction, not per iteration.
    fn epsilon() -> T {
        let mut epsilon = T::ONE;
        let two = <T as FloatElement>::from_f64(2.0);
        while T::ONE + epsilon / two > T::ONE {
            epsilon = epsilon / two;
        }
        epsilon
    }
}

impl<T: Scalar + FloatElement> Default for LbfgsConfig<T> {
    fn default() -> Self {
        let sqrt_epsilon = Self::epsilon().sqrt_val();
        Self {
            gradient_tolerance: sqrt_epsilon,
            step_tolerance: sqrt_epsilon,
            cost_tolerance: sqrt_epsilon,
            // Small dense problems of the kind this solver targets converge in
            // single-digit iterations; the cap is a runaway guard, not a budget
            // callers are expected to tune.
            max_iterations: 100,
            history_size: 10,
            armijo_constant: <T as FloatElement>::from_f64(1e-4),
            wolfe_curvature: <T as FloatElement>::from_f64(0.9),
            backtrack_factor: <T as FloatElement>::from_f64(0.5),
            bracket_factor: <T as FloatElement>::from_f64(2.0),
            min_step: <T as FloatElement>::from_f64(1e-20),
        }
    }
}

/// Outcome of an L-BFGS solve.
#[derive(Clone, Debug)]
pub struct LbfgsReport<T> {
    /// Best accepted parameters.
    pub parameters: Vec<T>,
    /// `f` at [`Self::parameters`].
    pub cost: T,
    /// `‖∇f‖_∞` at [`Self::parameters`].
    pub gradient_norm: T,
    /// Iterations executed.
    pub iterations: usize,
    /// Why the solver stopped.
    pub termination: LbfgsTermination,
}
