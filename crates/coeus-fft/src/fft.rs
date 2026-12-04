//! Apollo-backed 1-D FFT kernels and the scalar contract.

use coeus_autograd::GradBuffer;
use coeus_core::{Complex, ComputeBackend, Float, FloatElement, Scalar};
use coeus_tensor::Tensor;
use std::ops::Neg;
use std::sync::Arc;

mod inverse;

/// Scalar types supported by Apollo-backed Coeus FFT operations.
pub trait FftScalar: Float + FloatElement + Neg<Output = Self> {
    /// Compute a 1-D forward FFT for a contiguous real signal.
    fn fft_1d_impl(signal: &[Self]) -> Vec<Complex<Self>>;

    /// Compute the real part of the normalized 1-D inverse of a full spectrum.
    fn ifft_1d_impl(spectrum: &[Complex<Self>]) -> Vec<Self>;
}

impl FftScalar for f32 {
    #[inline]
    fn fft_1d_impl(signal: &[Self]) -> Vec<Complex<Self>> {
        apollo_fft::fft_1d_slice::<Self>(signal)
    }

    #[inline]
    fn ifft_1d_impl(spectrum: &[Complex<Self>]) -> Vec<Self> {
        inverse::inverse::<Self>(spectrum)
    }
}

impl FftScalar for f64 {
    #[inline]
    fn fft_1d_impl(signal: &[Self]) -> Vec<Complex<Self>> {
        apollo_fft::fft_1d_slice::<Self>(signal)
    }

    #[inline]
    fn ifft_1d_impl(spectrum: &[Complex<Self>]) -> Vec<Self> {
        inverse::inverse::<Self>(spectrum)
    }
}

pub(crate) fn accumulate_grad<T, B>(
    grad: &Arc<GradBuffer<T, B>>,
    delta: &Tensor<T, B>,
) -> Result<(), B::Error>
where
    T: Scalar,
    B: ComputeBackend + Default,
{
    let backend = B::default();
    let mut current = vec![T::ZERO; delta.numel()];
    let delta_host = tensor_to_vec(delta)?;
    let guard = grad.write();
    backend.copy_to_host(guard.storage(), &mut current)?;
    for (dst, src) in current.iter_mut().zip(delta_host) {
        *dst += src;
    }
    backend.copy_to_device(&current, guard.storage_mut()?)?;
    Ok(())
}

pub(crate) fn tensor_to_vec<T, B>(tensor: &Tensor<T, B>) -> Result<Vec<T>, B::Error>
where
    T: Scalar,
    B: ComputeBackend + Default,
{
    let backend = B::default();
    let contiguous = tensor.to_contiguous()?;
    let mut host = vec![T::ZERO; contiguous.numel()];
    backend.copy_to_host(contiguous.storage(), &mut host)?;
    Ok(host)
}

#[inline]
fn transform_1d<T, U, B>(
    tensor: &Tensor<T, B>,
    name: &'static str,
    transform: impl FnOnce(&[T]) -> Vec<U>,
) -> Result<Tensor<U, B>, B::Error>
where
    T: Scalar,
    U: Scalar,
    B: ComputeBackend + Default,
{
    assert_eq!(tensor.ndim(), 1, "{name} requires 1-D input");
    let backend = B::default();
    let input = tensor.host_cow_on(&backend)?;
    let output = transform(&input);
    Tensor::from_slice_on(tensor.shape_cloned(), &output, &backend)
}

/// Apollo-backed 1-D forward FFT for Coeus tensors.
///
/// # Errors
///
/// Returns the backend error when reading the input or allocating the output fails.
///
/// # Panics
/// Panics if the input rank differs from one. The built-in scalar routes
/// also require a nonempty input.
pub fn fft_1d<T, B>(signal: &Tensor<T, B>) -> Result<Tensor<Complex<T>, B>, B::Error>
where
    T: FftScalar,
    B: ComputeBackend + Default,
{
    transform_1d(signal, "fft_1d", T::fft_1d_impl)
}

/// Real part of Apollo's normalized 1-D inverse FFT of a full spectrum.
///
/// The provider slice inverse assumes Hermitian symmetry (a real-signal
/// spectrum) and folds accordingly; pass only spectra of real signals.
/// General complex spectra need the complex inverse instead.
///
/// # Errors
///
/// Returns the backend error when reading the input or allocating the output fails.
///
/// # Panics
/// Panics if the input rank differs from one. The built-in scalar routes
/// also require a nonempty input.
pub fn ifft_1d<T, B>(spectrum: &Tensor<Complex<T>, B>) -> Result<Tensor<T, B>, B::Error>
where
    T: FftScalar,
    B: ComputeBackend + Default,
{
    transform_1d(spectrum, "ifft_1d", T::ifft_1d_impl)
}
