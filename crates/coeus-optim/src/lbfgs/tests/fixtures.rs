//! Analytical problem fixtures for the L-BFGS verification.

use crate::{Objective, ObjectiveError, SmoothObjective};
use coeus_core::{FloatElement, NumericElement, Scalar};

/// `sqrt(ε)` for `T`, the accuracy floor of a first-order criterion.
pub(super) fn sqrt_epsilon<T: Scalar + FloatElement>() -> T {
    let mut epsilon = T::ONE;
    let two = <T as FloatElement>::from_f64(2.0);
    while T::ONE + epsilon / two > T::ONE {
        epsilon = epsilon / two;
    }
    epsilon.sqrt_val()
}

/// Separable quadratic `f = Σ (pᵢ - targetᵢ)²`, the line-search oracle.
///
/// The gradient is exact and the objective is perfectly conditioned, so any
/// failure here is in the two-loop recursion or the Armijo test, not in the
/// problem. L-BFGS with an exact line search converges on a quadratic in at
/// most `n` steps; backtracking only approximates that, so the test allows a
/// small multiple.
pub(super) struct QuadraticProblem<T> {
    pub(super) target: Vec<T>,
}

impl<T: Scalar + FloatElement> Objective<T> for QuadraticProblem<T> {
    fn parameter_count(&self) -> usize {
        self.target.len()
    }

    fn value(&self, parameters: &[T]) -> Result<T, ObjectiveError> {
        let mut gradient = vec![T::ZERO; parameters.len()];
        self.value_and_gradient(parameters, &mut gradient)
    }
}

impl<T: Scalar + FloatElement> SmoothObjective<T> for QuadraticProblem<T> {
    fn value_and_gradient(
        &self,
        parameters: &[T],
        gradient: &mut [T],
    ) -> Result<T, ObjectiveError> {
        let two = <T as FloatElement>::from_f64(2.0);
        let mut cost = T::ZERO;
        for ((slot, parameter), target) in gradient
            .iter_mut()
            .zip(parameters.iter())
            .zip(self.target.iter())
        {
            let residual = *parameter - *target;
            *slot = two * residual;
            cost += residual * residual;
        }
        Ok(cost)
    }
}

/// Rosenbrock in objective form: `f = (1 - x)² + 100(y - x²)²`.
///
/// The published minimum is `(1, 1)` with zero cost. Its curved valley is the
/// standard check that the curvature history adapts rather than taking
/// repeated steepest-descent steps — gradient descent needs thousands of
/// iterations here, L-BFGS needs dozens.
pub(super) struct RosenbrockObjective;

impl<T: Scalar + FloatElement> Objective<T> for RosenbrockObjective {
    fn parameter_count(&self) -> usize {
        2
    }

    fn value(&self, parameters: &[T]) -> Result<T, ObjectiveError> {
        let mut gradient = vec![T::ZERO; parameters.len()];
        self.value_and_gradient(parameters, &mut gradient)
    }
}

impl<T: Scalar + FloatElement> SmoothObjective<T> for RosenbrockObjective {
    fn value_and_gradient(
        &self,
        parameters: &[T],
        gradient: &mut [T],
    ) -> Result<T, ObjectiveError> {
        let (x, y) = (parameters[0], parameters[1]);
        let hundred = <T as FloatElement>::from_f64(100.0);
        let two = <T as FloatElement>::from_f64(2.0);
        let gap = y - x * x;
        gradient[0] = two * (x - T::ONE) - <T as FloatElement>::from_f64(400.0) * x * gap;
        gradient[1] = hundred * two * gap;
        let cost = (T::ONE - x) * (T::ONE - x) + hundred * gap * gap;
        Ok(cost)
    }
}

/// An objective undefined for a negative parameter, to exercise the
/// line-search rejection path: `f = (sqrt(p) - 2)²` for `p ≥ 0`.
///
/// The minimum is at `p = 4`. Starting near zero with a steep gradient, the
/// first trial steps go negative, where the model is undefined; the
/// backtracking search must shrink past them rather than propagate the
/// domain error.
pub(super) struct DomainLimitedObjective;

impl<T: Scalar + FloatElement> Objective<T> for DomainLimitedObjective {
    fn parameter_count(&self) -> usize {
        1
    }

    fn value(&self, parameters: &[T]) -> Result<T, ObjectiveError> {
        let mut gradient = vec![T::ZERO; parameters.len()];
        self.value_and_gradient(parameters, &mut gradient)
    }
}

impl<T: Scalar + FloatElement> SmoothObjective<T> for DomainLimitedObjective {
    fn value_and_gradient(
        &self,
        parameters: &[T],
        gradient: &mut [T],
    ) -> Result<T, ObjectiveError> {
        if parameters[0] < T::ZERO {
            return Err(ObjectiveError::Domain {
                reason: "parameter must be non-negative".to_owned(),
            });
        }
        let guarded = if parameters[0] > T::ZERO {
            parameters[0]
        } else {
            <T as FloatElement>::from_f64(1e-300)
        };
        let root = guarded.sqrt_val();
        let residual = root - <T as FloatElement>::from_f64(2.0);
        gradient[0] = residual / root;
        Ok(residual * residual)
    }
}

/// A one-dimensional exponential whose gradient vanishes only at infinity,
/// to exercise the iteration-limit path: `f = exp(-p)`.
///
/// The cost decreases monotonically toward zero without ever reaching
/// stationarity, so a capped budget must report `IterationLimit` rather than
/// any convergence criterion.
pub(super) struct RunawayObjective;

impl<T: Scalar + FloatElement> Objective<T> for RunawayObjective {
    fn parameter_count(&self) -> usize {
        1
    }

    fn value(&self, parameters: &[T]) -> Result<T, ObjectiveError> {
        let mut gradient = vec![T::ZERO; parameters.len()];
        self.value_and_gradient(parameters, &mut gradient)
    }
}

impl<T: Scalar + FloatElement> SmoothObjective<T> for RunawayObjective {
    fn value_and_gradient(
        &self,
        parameters: &[T],
        gradient: &mut [T],
    ) -> Result<T, ObjectiveError> {
        let cost = <T as FloatElement>::from_f64((-NumericElement::to_f64(parameters[0])).exp());
        gradient[0] = T::ZERO - cost;
        Ok(cost)
    }
}
