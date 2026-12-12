//! Borrow without a copy. The Hermes reduction owns the accumulator policy:
//! binary64 covers all squared binary32 and narrower values, even summed
//! across an addressable slice. Binary64 inputs use scaled blocks as needed.
use hermes_simd::{FloatElement, SimdArch, SimdCow, SimdKernel, Unaligned};

#[inline]
pub(super) fn reduce<T: FloatElement, A: SimdArch + SimdKernel<T>>(values: &[T]) -> T {
    SimdCow::<T, A, Unaligned>::borrow_slice(values)
        .expect("unaligned borrow on an executable architecture")
        .norm()
}
