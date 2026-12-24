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

/// Rosenbrock's valley `(1 − x)² + 100(y − x²)²`, minimum `f(1, 1) = 0`.
pub(super) struct Rosenbrock;

impl Analytic for Rosenbrock {
    fn count(&self) -> usize {
        2
    }

    fn evaluate(&self, p: &[f64], gradient: &mut [f64]) -> Result<f64, ObjectiveError> {
        let (x, y) = (p[0], p[1]);
        let gap = y - x * x;
        gradient[0] = -2.0 * (1.0 - x) - 400.0 * x * gap;
        gradient[1] = 200.0 * gap;
        Ok((1.0 - x) * (1.0 - x) + 100.0 * gap * gap)
    }
}

/// A separable bowl `Σ wⱼ(pⱼ − cⱼ)²` whose axes differ in curvature by the
/// ratio a rotation (radians) and a translation (millimetres) do in a rigid
/// registration, so per-parameter scales matter.
pub(super) struct ScaledBowl {
    pub(super) weights: Vec<f64>,
    pub(super) centre: Vec<f64>,
}

impl Analytic for ScaledBowl {
    fn count(&self) -> usize {
        self.centre.len()
    }

    fn evaluate(&self, p: &[f64], gradient: &mut [f64]) -> Result<f64, ObjectiveError> {
        let mut value = 0.0;
        for (j, slot) in gradient.iter_mut().enumerate() {
            let offset = p[j] - self.centre[j];
            *slot = 2.0 * self.weights[j] * offset;
            value += self.weights[j] * offset * offset;
        }
        Ok(value)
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

/// `(p − 3)²` fenced to `p ≤ 2` by a domain error: the constrained minimum
/// is the fence itself.
pub(super) struct Fenced;

impl Analytic for Fenced {
    fn count(&self) -> usize {
        1
    }

    fn evaluate(&self, p: &[f64], gradient: &mut [f64]) -> Result<f64, ObjectiveError> {
        if p[0] > 2.0 {
            return Err(ObjectiveError::Domain {
                reason: "outside the fence".to_owned(),
            });
        }
        gradient[0] = 2.0 * (p[0] - 3.0);
        Ok((p[0] - 3.0) * (p[0] - 3.0))
    }
}

/// ITK's Amoeba test metric 2: `x² + 4x` for `x < 0`, `2x² − 8x` otherwise,
/// with a local minimum `f(−2) = −4` and the global `f(2) = −8`.
pub(super) struct TwoParabolas;

impl Analytic for TwoParabolas {
    fn count(&self) -> usize {
        1
    }

    fn evaluate(&self, p: &[f64], gradient: &mut [f64]) -> Result<f64, ObjectiveError> {
        let x = p[0];
        if x < 0.0 {
            gradient[0] = 2.0 * x + 4.0;
            Ok(x * x + 4.0 * x)
        } else {
            gradient[0] = 4.0 * x - 8.0;
            Ok(2.0 * x * x - 8.0 * x)
        }
    }
}

/// [`ScaledBowl`] seen through a noisy gradient: each call adds independent
/// `N(0, noise²)` to every component, as a metric on a fresh random sample
/// set does. The value stays exact.
pub(super) struct NoisyBowl {
    pub(super) bowl: ScaledBowl,
    pub(super) noise: f64,
    pub(super) deviates: std::cell::RefCell<crate::minimize::normal::NormalVariates>,
}

impl Analytic for NoisyBowl {
    fn count(&self) -> usize {
        self.bowl.count()
    }

    fn evaluate(&self, p: &[f64], gradient: &mut [f64]) -> Result<f64, ObjectiveError> {
        let value = self.bowl.evaluate(p, gradient)?;
        let mut deviates = self.deviates.borrow_mut();
        for component in gradient.iter_mut() {
            *component += self.noise * deviates.next();
        }
        Ok(value)
    }
}

/// Replays a fixed gradient sequence, one entry per evaluation, holding the
/// last; the value is zero everywhere.
pub(super) struct Scripted {
    pub(super) gradients: Vec<Vec<f64>>,
    pub(super) calls: std::cell::Cell<usize>,
}

impl Analytic for Scripted {
    fn count(&self) -> usize {
        self.gradients.first().map_or(0, Vec::len)
    }

    fn evaluate(&self, _: &[f64], gradient: &mut [f64]) -> Result<f64, ObjectiveError> {
        let call = self.calls.get();
        self.calls.set(call + 1);
        let last = self.gradients.len().saturating_sub(1);
        if let Some(entry) = self.gradients.get(call.min(last)) {
            gradient.copy_from_slice(entry);
        }
        Ok(0.0)
    }
}
