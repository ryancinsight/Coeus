//! Analytical objectives with known minima for the minimizer verification.
//!
//! Each fixture evaluates in `f64` and converts at the boundary, so one body
//! serves every scalar type and the oracle is the same at every precision.

use coeus_core::{FloatElement, NumericElement};

use crate::{Objective, ObjectiveError, ObjectiveScalar, SmoothObjective};

fn widen<T: ObjectiveScalar>(parameters: &[T]) -> Vec<f64> {
    parameters
        .iter()
        .map(|p| NumericElement::to_f64(*p))
        .collect()
}

fn narrow<T: ObjectiveScalar>(value: f64) -> T {
    <T as FloatElement>::from_f64(value)
}

/// `|actual - expected| ≤ tolerance` for every component.
pub(super) fn assert_near<T: ObjectiveScalar>(actual: &[T], expected: &[f64], tolerance: f64) {
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        let a = NumericElement::to_f64(*a);
        assert!(
            (a - e).abs() <= tolerance,
            "component {index}: expected {e} ± {tolerance}, got {a}"
        );
    }
}

/// Every fixture's value and gradient in `f64`.
pub(super) trait Analytic {
    fn count(&self) -> usize;
    fn evaluate(&self, p: &[f64], gradient: &mut [f64]) -> Result<f64, ObjectiveError>;
}

impl<T: ObjectiveScalar, A: Analytic> Objective<T> for A {
    fn parameter_count(&self) -> usize {
        self.count()
    }

    fn value(&self, parameters: &[T]) -> Result<T, ObjectiveError> {
        let mut gradient = vec![0.0; self.count()];
        self.evaluate(&widen(parameters), &mut gradient).map(narrow)
    }
}

impl<T: ObjectiveScalar, A: Analytic> SmoothObjective<T> for A {
    fn value_and_gradient(
        &self,
        parameters: &[T],
        gradient: &mut [T],
    ) -> Result<T, ObjectiveError> {
        let mut wide = vec![0.0; self.count()];
        let value = self.evaluate(&widen(parameters), &mut wide)?;
        for (slot, entry) in gradient.iter_mut().zip(wide) {
            *slot = narrow(entry);
        }
        Ok(narrow(value))
    }
}

/// The quadratic every ITK `Optimizersv4` test minimizes:
/// `f = ½(3x² + 4xy + 6y²) − 2x + 8y`, minimum `f(2, −2) = −10`.
pub(super) struct ItkQuadratic;

impl Analytic for ItkQuadratic {
    fn count(&self) -> usize {
        2
    }

    fn evaluate(&self, p: &[f64], gradient: &mut [f64]) -> Result<f64, ObjectiveError> {
        let (x, y) = (p[0], p[1]);
        gradient[0] = 3.0 * x + 2.0 * y - 2.0;
        gradient[1] = 2.0 * x + 6.0 * y + 8.0;
        Ok(0.5 * (3.0 * x * x + 4.0 * x * y + 6.0 * y * y) - 2.0 * x + 8.0 * y)
    }
}

/// `f = exp(−p)`: descending forever, stationary nowhere.
pub(super) struct Runaway;

impl Analytic for Runaway {
    fn count(&self) -> usize {
        1
    }

    fn evaluate(&self, p: &[f64], gradient: &mut [f64]) -> Result<f64, ObjectiveError> {
        let value = (-p[0]).exp();
        gradient[0] = -value;
        Ok(value)
    }
}
