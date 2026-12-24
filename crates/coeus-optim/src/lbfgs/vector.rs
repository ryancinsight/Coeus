//! Dense vector primitives specific to the L-BFGS solver.
//!
//! The primitives every objective-driven solver shares live in
//! `crate::dense` and are re-exported here; this leaf adds the in-place
//! updates, the solver's finiteness guards, and the report constructor, so
//! the solver and the line search share exactly one implementation of each.

use coeus_core::{FloatElement, Scalar};

use super::config::{LbfgsReport, LbfgsTermination};
use super::solver::LbfgsError;
pub(crate) use crate::dense::{axpy, dot, euclidean_norm, infinity_norm, is_finite};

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

pub(crate) fn euclidean_norm_of_scaled<T: Scalar>(direction: &[T], step_length: T) -> T {
    direction
        .iter()
        .fold(T::ZERO, |sum, value| {
            let scaled = step_length * *value;
            sum + scaled * scaled
        })
        .sqrt_val()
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
