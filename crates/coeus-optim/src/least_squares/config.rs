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

    /// `‖δ‖ ≤ step_tolerance · (‖p‖ + step_tolerance)`: the step is negligible
    /// relative to the parameter scale.
    StepTolerance,

    /// The relative reduction in `0.5‖r‖²` fell below `cost_tolerance`.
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
    /// Stop when the relative cost reduction falls to or below this.
    pub cost_tolerance: T,
    /// Maximum iterations before reporting [`Termination::IterationLimit`].
    pub max_iterations: usize,
    /// Initial damping factor `λ`.
    pub initial_damping: T,
    /// Factor damping is multiplied by on a rejected step.
    pub damping_increase: T,
    /// Factor damping is divided by on an accepted step.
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
            damping_decrease: <T as FloatElement>::from_f64(10.0),
        }
    }
}

/// Which side of a box bound a parameter terminated on.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ActiveBound {
    /// The parameter sits on its lower bound.
    Lower,
    /// The parameter sits on its upper bound.
    Upper,
}

/// Per-parameter box bounds for
/// [`levenberg_marquardt_bounded`](super::levenberg_marquardt_bounded).
///
/// Entry `i` of the lower and upper vectors fences parameter `i` to
/// `lower[i] ≤ p[i] ≤ upper[i]`. An infinite entry is an open side: a
/// parameter fenced only by infinities is unconstrained, and
/// [`Self::unbounded`] — infinities everywhere — makes the bounded solver
/// reproduce the unbounded one bit for bit. A finite bound may equal its
/// counterpart, pinning the parameter at that value.
///
/// Validation is the solver's, at entry: a length that disagrees with the
/// problem, a lower entry above its upper entry, or a NaN entry is refused
/// with [`super::SolverError::InvalidBounds`]. NaN in particular fences
/// nothing — every comparison against it is false — so it is an error, not
/// an open side.
#[derive(Clone, Debug)]
pub struct ParameterBounds<T> {
    lower: Vec<T>,
    upper: Vec<T>,
}

impl<T: Scalar + FloatElement> ParameterBounds<T> {
    /// Bounds from explicit lower and upper vectors, one entry per
    /// parameter; use `±∞` for an open side.
    pub fn new(lower: Vec<T>, upper: Vec<T>) -> Self {
        Self { lower, upper }
    }

    /// No constraint on any of the `parameter_count` parameters.
    pub fn unbounded(parameter_count: usize) -> Self {
        Self {
            lower: vec![<T as FloatElement>::from_f64(f64::NEG_INFINITY); parameter_count],
            upper: vec![<T as FloatElement>::from_f64(f64::INFINITY); parameter_count],
        }
    }
}

impl<T> ParameterBounds<T> {
    /// The lower fence, one entry per parameter.
    #[must_use]
    pub fn lower(&self) -> &[T] {
        &self.lower
    }

    /// The upper fence, one entry per parameter.
    #[must_use]
    pub fn upper(&self) -> &[T] {
        &self.upper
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
    ///
    /// This is the unconstrained gradient even for a bounded solve: at a
    /// bound-active optimum it is generally nonzero, because the bound, not
    /// stationarity, is what holds the parameter. [`Self::active_bounds`]
    /// carries that side of the result.
    pub gradient_norm: T,
    /// Iterations executed.
    pub iterations: usize,
    /// Why the solver stopped.
    pub termination: Termination,
    /// Bounds active at [`Self::parameters`], one entry per parameter:
    /// `Some(side)` when the parameter sits on that side of its box.
    ///
    /// Empty when the solve ran without bounds.
    pub active_bounds: Vec<Option<ActiveBound>>,
}
