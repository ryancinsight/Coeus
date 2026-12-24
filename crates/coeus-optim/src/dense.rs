//! Dense host-slice arithmetic shared by the objective-driven solvers.
//!
//! One implementation of each primitive — dot products, scaled accumulation,
//! norms, the finiteness guard, machine epsilon — so L-BFGS and the
//! `minimize` family cannot drift apart on what "finite" or "the
//! gradient norm" means.

use coeus_core::{FloatElement, Scalar};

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

pub(crate) fn euclidean_norm<T: Scalar>(values: &[T]) -> T {
    dot(values, values).sqrt_val()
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

/// Machine epsilon of `T`, obtained through the scalar's own round-trip.
///
/// `Scalar` exposes no epsilon associated constant, so this derives it by
/// bisection on the round-tripped value — exact for IEEE binary formats and
/// evaluated once per construction, not per iteration.
pub(crate) fn machine_epsilon<T: Scalar + FloatElement>() -> T {
    let mut epsilon = T::ONE;
    let two = <T as FloatElement>::from_f64(2.0);
    while T::ONE + epsilon / two > T::ONE {
        epsilon = epsilon / two;
    }
    epsilon
}
