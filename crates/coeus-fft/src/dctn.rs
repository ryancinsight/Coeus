//! Separable 2-D discrete cosine/sine transform kernels for Coeus tensors.
//!
//! [`dct2_2d`]/[`dst2_2d`] apply the verified 1-D [`crate::dct`]/[`crate::dst`]
//! kernels first along the rows then along the columns (both directions are
//! linear and separable, so the order is immaterial). Inverses reuse the 1-D
//! `(2/N)`-sibling scale per axis, giving an overall `(2/nx)·(2/ny)` factor.
//! No new provider opcode, no provider dispatch change.

use coeus_core::{ComputeBackend, Float, FloatElement};
use coeus_tensor::Tensor;
use std::ops::Neg;

use crate::dct::DctScalar;
use crate::dst::DstScalar;

/// Apply a 1-D row kernel to every row of a row-major `[nx, ny]` buffer.
fn apply_rows<T, F>(signal: &[T], nx: usize, ny: usize, mut kernel: F) -> Vec<T>
where
    F: FnMut(&[T]) -> Vec<T>,
{
    let mut out = Vec::with_capacity(nx * ny);
    for row in 0..nx {
        out.extend(kernel(&signal[row * ny..(row + 1) * ny]));
    }
    out
}

/// Apply a 1-D column kernel to every column of a row-major `[nx, ny]` buffer.
fn apply_columns<T: Clone, F>(signal: &[T], nx: usize, ny: usize, mut kernel: F) -> Vec<T>
where
    F: FnMut(&[T]) -> Vec<T>,
{
    let mut out = vec![signal[0].clone(); nx * ny];
    let mut lane = Vec::with_capacity(nx);
    for column in 0..ny {
        lane.clear();
        for row in 0..nx {
            lane.push(signal[row * ny + column].clone());
        }
        let transformed = kernel(&lane);
        for (row, value) in transformed.into_iter().enumerate() {
            out[row * ny + column] = value;
        }
    }
    out
}

/// Separable 2-D DCT-II: rows then columns through [`crate::dct::DctScalar::dct2_impl`].
///
/// The input must be 2-D with shape `[nx, ny]`.
///
/// # Errors
///
/// Returns the backend error when reading the input or allocating the output fails.
pub fn dct2_2d<T, B>(signal: &Tensor<T, B>) -> Result<Tensor<T, B>, B::Error>
where
    T: DctScalar,
    B: ComputeBackend + Default,
{
    assert_eq!(signal.ndim(), 2, "dct2_2d requires 2-D input");
    let backend = B::default();
    let shape = signal.shape();
    let (nx, ny) = (shape[0], shape[1]);
    let input = crate::fft::tensor_to_vec(signal)?;
    let rows = apply_rows(&input, nx, ny, T::dct2_impl);
    let full = apply_columns(&rows, nx, ny, T::dct2_impl);
    Tensor::from_slice_on(vec![nx, ny], &full, &backend)
}

/// Separable 2-D DCT-III (halved-zero per axis): rows then columns.
///
/// # Errors
///
/// Returns the backend error when reading the input or allocating the output fails.
pub fn dct3_2d<T, B>(signal: &Tensor<T, B>) -> Result<Tensor<T, B>, B::Error>
where
    T: DctScalar,
    B: ComputeBackend + Default,
{
    assert_eq!(signal.ndim(), 2, "dct3_2d requires 2-D input");
    let backend = B::default();
    let shape = signal.shape();
    let (nx, ny) = (shape[0], shape[1]);
    let input = crate::fft::tensor_to_vec(signal)?;
    let rows = apply_rows(&input, nx, ny, T::dct3_impl);
    let full = apply_columns(&rows, nx, ny, T::dct3_impl);
    Tensor::from_slice_on(vec![nx, ny], &full, &backend)
}

/// Inverse 2-D DCT-II: `(2/nx)·(2/ny)`-scaled DCT-III.
///
/// # Errors
///
/// Returns the backend error when reading the input or allocating the output fails.
pub fn idct2_2d<T, B>(spectrum: &Tensor<T, B>) -> Result<Tensor<T, B>, B::Error>
where
    T: DctScalar,
    B: ComputeBackend + Default,
{
    assert_eq!(spectrum.ndim(), 2, "idct2_2d requires 2-D input");
    let backend = B::default();
    let shape = spectrum.shape();
    let (nx, ny) = (shape[0], shape[1]);
    let input = crate::fft::tensor_to_vec(spectrum)?;
    let rows = apply_rows(&input, nx, ny, T::dct3_impl);
    let full = apply_columns(&rows, nx, ny, T::dct3_impl);
    let scale = T::from_count(4) / (T::from_count(nx) * T::from_count(ny));
    let signal: Vec<T> = full.iter().map(|value| *value * scale).collect();
    Tensor::from_slice_on(vec![nx, ny], &signal, &backend)
}

/// Inverse 2-D DCT-III: `(2/nx)·(2/ny)`-scaled DCT-II.
///
/// # Errors
///
/// Returns the backend error when reading the input or allocating the output fails.
pub fn idct3_2d<T, B>(spectrum: &Tensor<T, B>) -> Result<Tensor<T, B>, B::Error>
where
    T: DctScalar,
    B: ComputeBackend + Default,
{
    assert_eq!(spectrum.ndim(), 2, "idct3_2d requires 2-D input");
    let backend = B::default();
    let shape = spectrum.shape();
    let (nx, ny) = (shape[0], shape[1]);
    let input = crate::fft::tensor_to_vec(spectrum)?;
    let rows = apply_rows(&input, nx, ny, T::dct2_impl);
    let full = apply_columns(&rows, nx, ny, T::dct2_impl);
    let scale = T::from_count(4) / (T::from_count(nx) * T::from_count(ny));
    let signal: Vec<T> = full.iter().map(|value| *value * scale).collect();
    Tensor::from_slice_on(vec![nx, ny], &signal, &backend)
}

/// Separable 2-D DST-II: rows then columns through the 1-D DST-II kernel.
///
/// # Errors
///
/// Returns the backend error when reading the input or allocating the output fails.
pub fn dst2_2d<T, B>(signal: &Tensor<T, B>) -> Result<Tensor<T, B>, B::Error>
where
    T: DstScalar,
    B: ComputeBackend + Default,
{
    assert_eq!(signal.ndim(), 2, "dst2_2d requires 2-D input");
    let backend = B::default();
    let shape = signal.shape();
    let (nx, ny) = (shape[0], shape[1]);
    let input = crate::fft::tensor_to_vec(signal)?;
    let rows = apply_rows(&input, nx, ny, |lane| crate::dst::dst2_host(lane));
    let full = apply_columns(&rows, nx, ny, |lane| crate::dst::dst2_host(lane));
    Tensor::from_slice_on(vec![nx, ny], &full, &backend)
}

/// Separable 2-D DST-III (halved-last per axis): rows then columns.
///
/// # Errors
///
/// Returns the backend error when reading the input or allocating the output fails.
pub fn dst3_2d<T, B>(signal: &Tensor<T, B>) -> Result<Tensor<T, B>, B::Error>
where
    T: DstScalar,
    B: ComputeBackend + Default,
{
    assert_eq!(signal.ndim(), 2, "dst3_2d requires 2-D input");
    let backend = B::default();
    let shape = signal.shape();
    let (nx, ny) = (shape[0], shape[1]);
    let input = crate::fft::tensor_to_vec(signal)?;
    let rows = apply_rows(&input, nx, ny, |lane| crate::dst::dst3_host(lane));
    let full = apply_columns(&rows, nx, ny, |lane| crate::dst::dst3_host(lane));
    Tensor::from_slice_on(vec![nx, ny], &full, &backend)
}

/// Inverse 2-D DST-II: `(2/nx)·(2/ny)`-scaled DST-III.
///
/// # Errors
///
/// Returns the backend error when reading the input or allocating the output fails.
pub fn idst2_2d<T, B>(spectrum: &Tensor<T, B>) -> Result<Tensor<T, B>, B::Error>
where
    T: DstScalar,
    B: ComputeBackend + Default,
{
    assert_eq!(spectrum.ndim(), 2, "idst2_2d requires 2-D input");
    let backend = B::default();
    let shape = spectrum.shape();
    let (nx, ny) = (shape[0], shape[1]);
    let input = crate::fft::tensor_to_vec(spectrum)?;
    let rows = apply_rows(&input, nx, ny, |lane| crate::dst::dst3_host(lane));
    let full = apply_columns(&rows, nx, ny, |lane| crate::dst::dst3_host(lane));
    let scale = T::from_count(4) / (T::from_count(nx) * T::from_count(ny));
    let signal: Vec<T> = full.iter().map(|value| *value * scale).collect();
    Tensor::from_slice_on(vec![nx, ny], &signal, &backend)
}

/// Inverse 2-D DST-III: `(2/nx)·(2/ny)`-scaled DST-II.
///
/// # Errors
///
/// Returns the backend error when reading the input or allocating the output fails.
pub fn idst3_2d<T, B>(spectrum: &Tensor<T, B>) -> Result<Tensor<T, B>, B::Error>
where
    T: DstScalar,
    B: ComputeBackend + Default,
{
    assert_eq!(spectrum.ndim(), 2, "idst3_2d requires 2-D input");
    let backend = B::default();
    let shape = spectrum.shape();
    let (nx, ny) = (shape[0], shape[1]);
    let input = crate::fft::tensor_to_vec(spectrum)?;
    let rows = apply_rows(&input, nx, ny, |lane| crate::dst::dst2_host(lane));
    let full = apply_columns(&rows, nx, ny, |lane| crate::dst::dst2_host(lane));
    let scale = T::from_count(4) / (T::from_count(nx) * T::from_count(ny));
    let signal: Vec<T> = full.iter().map(|value| *value * scale).collect();
    Tensor::from_slice_on(vec![nx, ny], &signal, &backend)
}

/// Scalar types supported by the separable 2-D DCT/DST operations.
///
/// Exactly the 1-D vocabularies: the 2-D kernels only rearrange lanes.
pub trait DctDst2DScalar:
    DctScalar + DstScalar + Float + FloatElement + Neg<Output = Self>
{
}

impl DctDst2DScalar for f32 {}
impl DctDst2DScalar for f64 {}
