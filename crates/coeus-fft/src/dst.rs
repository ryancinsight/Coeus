//! Apollo-backed 1-D discrete sine transform kernels for Coeus tensors.
//!
//! [`dst2`] and [`dst3`] compose the verified [`crate::dct`] primitives
//! with reversal and alternating negation — no new provider opcode, no
//! provider dispatch change:
//!
//! ```text
//! dst2(x) = reverse(dct2(alternate_negate(x)))
//! dst3(y) = alternate_negate(dct3(reverse(y)))
//! ```
//!
//! The first identity is the sine/cosine shift
//! `sin(π(k+1)(2n+1)/2N) = (−1)ⁿ·cos(π(N−1−k)(2n+1)/2N)`; the second is its
//! transpose dual. Placement matches the other wrappers: everything runs on
//! the host through the DCT kernels, and the result is copied back into
//! provider storage.
//!
//! # Numerical contract
//!
//! `dst2` uses the unnormalized textbook kernel:
//! `Y[k] = Σ_n x[n]·sin(π(k+1)(2n+1)/2N)`.
//! `dst3` uses the halved-last convention:
//! `Y[n] = Σ_{k<N−1} y[k]·sin(π(k+1)(2n+1)/2N) + (y[N−1]/2)·(−1)ⁿ`.
//! The pair inverts up to the diagonal scale: `idst2(y) = (2/N)·dst3(y)` and
//! `idst3(z) = (2/N)·dst2(z)`, so `idst2(dst2(x)) == x` and
//! `idst3(dst3(x)) == x` up to floating-point rounding.

use coeus_core::{ComputeBackend, Float, FloatElement};
use coeus_tensor::Tensor;
use std::ops::Neg;

use crate::dct::DctScalar;

/// Scalar types supported by the Apollo-backed DST operations.
///
/// Exactly the [`crate::dct::DctScalar`] vocabulary: the DST kernels call
/// straight through to the DCT kernels, so no new trait is introduced.
pub trait DstScalar: DctScalar {}

impl DstScalar for f32 {}
impl DstScalar for f64 {}

/// Negate every odd lane: `y[n] = (−1)ⁿ·x[n]`.
pub(crate) fn alternate_negate<T: Float + Neg<Output = T> + Copy>(signal: &[T]) -> Vec<T> {
    signal
        .iter()
        .enumerate()
        .map(|(index, value)| {
            if index % 2 == 0 {
                *value
            } else {
                T::ZERO - *value
            }
        })
        .collect()
}

/// Reverse lane order.
pub(crate) fn reverse<T: Copy>(signal: &[T]) -> Vec<T> {
    signal.iter().rev().copied().collect()
}

/// DST-II through DCT-II: `dst2(x) = reverse(dct2(alternate_negate(x)))`.
///
/// The sine/cosine shift identity, applied on the host through the verified
/// DCT-II kernel.
fn dst2_via_dct<T: DstScalar>(signal: &[T]) -> Vec<T> {
    let n = signal.len();
    assert!(n > 0, "dst2 requires a non-empty signal");
    let negated = alternate_negate(signal);
    let spectrum = T::dct2_impl(&negated);
    reverse(&spectrum)
}

/// DST-III (halved-last) through DCT-III:
/// `dst3(y) = alternate_negate(dct3(reverse(y)))`.
///
/// The transpose-dual identity: the reversal moves the halved DCT-III zero
/// lane onto the DST-III last lane (so no explicit halving helper is
/// needed), and the alternating negation carries the `(−1)ⁿ` factor.
fn dst3_via_dct<T: DstScalar>(signal: &[T]) -> Vec<T> {
    let n = signal.len();
    assert!(n > 0, "dst3 requires a non-empty signal");
    let reversed = reverse(signal);
    let spectrum = T::dct3_impl(&reversed);
    alternate_negate(&spectrum)
}

/// Apollo-backed DST-II forward transform for Coeus tensors.
///
/// The input must be 1-D with length `n`; the output holds the `n`
/// unnormalized sine coefficients. See the module docs for the kernel.
///
/// # Errors
///
/// Returns the backend error when reading the input or allocating the output fails.
pub fn dst2<T, B>(signal: &Tensor<T, B>) -> Result<Tensor<T, B>, B::Error>
where
    T: DstScalar,
    B: ComputeBackend + Default,
{
    assert_eq!(signal.ndim(), 1, "dst2 requires 1-D input");
    let backend = B::default();
    let input = crate::fft::tensor_to_vec(signal)?;
    let spectrum = dst2_via_dct::<T>(&input);
    Tensor::from_slice_on(signal.shape_cloned(), &spectrum, &backend)
}

/// Apollo-backed DST-III forward transform for Coeus tensors.
///
/// The input must be 1-D with length `n`; the output holds the `n`
/// halved-last sine coefficients. See the module docs for the kernel.
///
/// # Errors
///
/// Returns the backend error when reading the input or allocating the output fails.
pub fn dst3<T, B>(signal: &Tensor<T, B>) -> Result<Tensor<T, B>, B::Error>
where
    T: DstScalar,
    B: ComputeBackend + Default,
{
    assert_eq!(signal.ndim(), 1, "dst3 requires 1-D input");
    let backend = B::default();
    let input = crate::fft::tensor_to_vec(signal)?;
    let spectrum = dst3_via_dct::<T>(&input);
    Tensor::from_slice_on(signal.shape_cloned(), &spectrum, &backend)
}

/// DST-II on a host slice (the tensor wrapper [`dst2`] delegates here).
pub(crate) fn dst2_host<T: DstScalar>(signal: &[T]) -> Vec<T> {
    dst2_via_dct::<T>(signal)
}

/// DST-III on a host slice (the tensor wrapper [`dst3`] delegates here).
pub(crate) fn dst3_host<T: DstScalar>(signal: &[T]) -> Vec<T> {
    dst3_via_dct::<T>(signal)
}

/// Inverse DST-II for Coeus tensors: `(2/N)·dst3`.
///
/// # Errors
///
/// Returns the backend error when reading the input or allocating the output fails.
pub fn idst2<T, B>(spectrum: &Tensor<T, B>) -> Result<Tensor<T, B>, B::Error>
where
    T: DstScalar,
    B: ComputeBackend + Default,
{
    assert_eq!(spectrum.ndim(), 1, "idst2 requires 1-D input");
    let backend = B::default();
    let input = crate::fft::tensor_to_vec(spectrum)?;
    let n = input.len();
    let full = dst3_via_dct::<T>(&input);
    let scale = T::from_count(2) / T::from_count(n);
    let signal: Vec<T> = full.iter().map(|value| *value * scale).collect();
    Tensor::from_slice_on(spectrum.shape_cloned(), &signal, &backend)
}

/// Inverse DST-III for Coeus tensors: `(2/N)·dst2`.
///
/// # Errors
///
/// Returns the backend error when reading the input or allocating the output fails.
pub fn idst3<T, B>(spectrum: &Tensor<T, B>) -> Result<Tensor<T, B>, B::Error>
where
    T: DstScalar,
    B: ComputeBackend + Default,
{
    assert_eq!(spectrum.ndim(), 1, "idst3 requires 1-D input");
    let backend = B::default();
    let input = crate::fft::tensor_to_vec(spectrum)?;
    let n = input.len();
    let full = dst2_via_dct::<T>(&input);
    let scale = T::from_count(2) / T::from_count(n);
    let signal: Vec<T> = full.iter().map(|value| *value * scale).collect();
    Tensor::from_slice_on(spectrum.shape_cloned(), &signal, &backend)
}

/// Double the first lane (transpose lane fix shared by the DCT/DST backward maps).
pub(crate) fn double_first<T: Float + FloatElement + Copy>(values: &[T]) -> Vec<T> {
    let mut fixed = values.to_vec();
    if let Some(first) = fixed.first_mut() {
        *first = *first + *first;
    }
    fixed
}

/// Halve the first lane (transpose lane fix shared with the DCT-III backward).
pub(crate) fn halve_first<T: Float + FloatElement + Copy>(values: &[T]) -> Vec<T> {
    let mut fixed = values.to_vec();
    if let Some(first) = fixed.first_mut() {
        *first = *first / T::from_count(2);
    }
    fixed
}
