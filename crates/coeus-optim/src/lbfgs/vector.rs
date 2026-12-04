//! Dense vector primitives for the L-BFGS solver.
//!
//! Host-slice arithmetic with no provider surface: dot products, scaled
//! accumulation, norms, finiteness guards, and the report constructor. Kept
//! in one leaf so the solver and the line search share exactly one
//! implementation of each.

use coeus_core::{FloatElement, Scalar};

use super::config::{LbfgsReport, LbfgsTermination};
use super::solver::LbfgsError;

pub(crate) fn dot<T: Scalar>(left: &[T], right: &[T]) -> T {
    left.iter()
        .zip(right.iter())
        .fold(T::ZERO, |sum, (a, b)| sum + *a * *b)
}

/// `target += scale * source`.
pub(crate) fn axpy<T: Scalar>(scale: T, source: &[T], target: &mut [T]) {
    for (slot, value) in target.iter_mut().zip(source.iter()) {
        *slot += scale * *value;
    }
}

pub(crate) fn negate_in_place<T: Scalar>(values: &mut [T]) {
    for value in values.iter_mut() {
        *value = T::ZERO - *value;
    }
}

pub(crate) fn scale_in_place<T: Scalar>(values: &mut [T], scale: T) {
    for value in values.iter_mut() {
        *value *= scale;
    }
}

pub(crate) fn euclidean_norm<T: Scalar>(values: &[T]) -> T {
    values
        .iter()
        .fold(T::ZERO, |sum, value| sum + *value * *value)
        .sqrt_val()
}

pub(crate) fn euclidean_norm_of_scaled<T: Scalar>(direction: &[T], step_length: T) -> T {
    direction
        .iter()
        .fold(T::ZERO, |sum, value| {
            let scaled = step_length * *value;
            sum + scaled * scaled
        })
        .sqrt_val()
}

pub(crate) fn infinity_norm<T: Scalar>(values: &[T]) -> T {
    values.iter().fold(T::ZERO, |best, value| {
        let magnitude = value.abs_val();
        if magnitude > best {
            magnitude
        } else {
            best
        }
    })
}

/// Whether `value` is finite, using only the ordering `Scalar` guarantees.
///
/// NaN fails every comparison, and an infinity fails the bound against the
/// largest finite magnitude the type round-trips.
pub(crate) fn is_finite<T: Scalar + FloatElement>(value: T) -> bool {
    let magnitude = value.abs_val();
    magnitude >= T::ZERO && magnitude <= <T as FloatElement>::from_f64(f64::MAX)
}

pub(crate) fn check_finite<T: Scalar + FloatElement>(
    values: &[T],
    evaluation: &'static str,
    iteration: usize,
) -> Result<(), LbfgsError> {
    if values.iter().all(|value| is_finite(*value)) {
        Ok(())
    } else {
        Err(LbfgsError::NonFinite {
            evaluation,
            iteration,
        })
    }
}

pub(crate) fn check_finite_value<T: Scalar + FloatElement>(
    value: T,
    evaluation: &'static str,
    iteration: usize,
) -> Result<(), LbfgsError> {
    if is_finite(value) {
        Ok(())
    } else {
        Err(LbfgsError::NonFinite {
            evaluation,
            iteration,
        })
    }
}

pub(crate) fn report<T>(
    parameters: Vec<T>,
    cost: T,
    gradient_norm: T,
    iterations: usize,
    termination: LbfgsTermination,
) -> LbfgsReport<T> {
    LbfgsReport {
        parameters,
        cost,
        gradient_norm,
        iterations,
        termination,
    }
}
