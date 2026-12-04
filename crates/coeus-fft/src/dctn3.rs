//! Separable 3-D discrete cosine/sine transform kernels for Coeus tensors.
//!
//! [`dct2_3d`]/[`dct3_3d`]/[`dst2_3d`]/[`dst3_3d`] apply the verified 1-D
//! [`crate::dct`]/[`crate::dst`] kernels along rows, then columns, then
//! fibers — all three transforms are Kronecker-separable, so axis order is
//! immaterial. Inverses reuse the 1-D `(2/N)`-sibling scale per axis,
//! giving an overall `(2/nx)·(2/ny)·(2/nz)` factor. No new provider opcode,
//! no provider dispatch change.

use coeus_core::{ComputeBackend, Float, FloatElement};
use coeus_tensor::Tensor;
use std::ops::Neg;

use crate::dct::DctScalar;
use crate::dst::{dst2_host, dst3_host, DstScalar};

/// Scalar types supported by the separable 3-D DCT/DST operations.
///
/// Exactly the 1-D vocabularies: the 3-D kernels only rearrange lanes.
pub trait DctDst3DScalar:
    DctScalar + DstScalar + Float + FloatElement + Neg<Output = Self>
{
}

impl DctDst3DScalar for f32 {}
impl DctDst3DScalar for f64 {}

/// Apply a 1-D lane kernel to every row of a row-major `[nx, ny, nz]` buffer.
fn apply_rows<T: Clone, F>(signal: &[T], nx: usize, ny: usize, nz: usize, mut kernel: F) -> Vec<T>
where
    F: FnMut(&[T]) -> Vec<T>,
{
    let mut out = Vec::with_capacity(nx * ny * nz);
    for row in 0..nx {
        for col in 0..ny {
            let base = (row * ny + col) * nz;
            out.extend(kernel(&signal[base..base + nz]));
        }
    }
    out
}

/// Apply a 1-D lane kernel to every column of a row-major `[nx, ny, nz]` buffer.
fn apply_columns<T: Clone, F>(
    signal: &[T],
    nx: usize,
    ny: usize,
    nz: usize,
    mut kernel: F,
) -> Vec<T>
where
    F: FnMut(&[T]) -> Vec<T>,
{
    let mut out = vec![signal[0].clone(); nx * ny * nz];
    let mut lane = Vec::with_capacity(nx);
    for row in 0..nx {
        for depth in 0..nz {
            lane.clear();
            for col in 0..ny {
                lane.push(signal[(row * ny + col) * nz + depth].clone());
            }
            for (col, value) in kernel(&lane).into_iter().enumerate() {
                out[(row * ny + col) * nz + depth] = value;
            }
        }
    }
    out
}

/// Apply a 1-D lane kernel to every fiber of a row-major `[nx, ny, nz]` buffer.
///
/// Fibers run along the first axis with stride `ny * nz`.
fn apply_fibers<T: Clone, F>(signal: &[T], nx: usize, ny: usize, nz: usize, mut kernel: F) -> Vec<T>
where
    F: FnMut(&[T]) -> Vec<T>,
{
    let mut out = vec![signal[0].clone(); nx * ny * nz];
    let mut lane = Vec::with_capacity(nx);
    for col in 0..ny {
        for depth in 0..nz {
            lane.clear();
            for row in 0..nx {
                lane.push(signal[(row * ny + col) * nz + depth].clone());
            }
            for (row, value) in kernel(&lane).into_iter().enumerate() {
                out[(row * ny + col) * nz + depth] = value;
            }
        }
    }
    out
}

macro_rules! separable_3d {
    ($name:ident, $doc:literal, $kernel:expr) => {
        #[doc = concat!("Separable 3-D ", $doc, ": rows, then columns, then fibers.")]
        ///
        /// # Errors
        ///
        /// Returns the backend error when reading the input or allocating the output fails.
        pub fn $name<T, B>(signal: &Tensor<T, B>) -> Result<Tensor<T, B>, B::Error>
        where
            T: DctDst3DScalar,
            B: ComputeBackend + Default,
        {
            assert_eq!(
                signal.ndim(),
                3,
                concat!(stringify!($name), " requires 3-D input")
            );
            let backend = B::default();
            let shape = signal.shape();
            let (nx, ny, nz) = (shape[0], shape[1], shape[2]);
            let input = crate::fft::tensor_to_vec(signal)?;
            let rows = apply_rows(&input, nx, ny, nz, $kernel);
            let cols = apply_columns(&rows, nx, ny, nz, $kernel);
            let full = apply_fibers(&cols, nx, ny, nz, $kernel);
            Tensor::from_slice_on(vec![nx, ny, nz], &full, &backend)
        }
    };
}

macro_rules! separable_3d_inverse {
    ($name:ident, $doc:literal, $kernel:expr) => {
        #[doc = concat!("Inverse separable 3-D ", $doc, ": `(2/nx)·(2/ny)·(2/nz)`-scaled sibling.")]
        ///
        /// # Errors
        ///
        /// Returns the backend error when reading the input or allocating the output fails.
        pub fn $name<T, B>(spectrum: &Tensor<T, B>) -> Result<Tensor<T, B>, B::Error>
        where
            T: DctDst3DScalar,
            B: ComputeBackend + Default,
        {
            assert_eq!(
                spectrum.ndim(),
                3,
                concat!(stringify!($name), " requires 3-D input")
            );
            let backend = B::default();
            let shape = spectrum.shape();
            let (nx, ny, nz) = (shape[0], shape[1], shape[2]);
            let input = crate::fft::tensor_to_vec(spectrum)?;
            let rows = apply_rows(&input, nx, ny, nz, $kernel);
            let cols = apply_columns(&rows, nx, ny, nz, $kernel);
            let full = apply_fibers(&cols, nx, ny, nz, $kernel);
            let scale =
                T::from_count(8) / (T::from_count(nx) * T::from_count(ny) * T::from_count(nz));
            let signal: Vec<T> = full.iter().map(|value| *value * scale).collect();
            Tensor::from_slice_on(vec![nx, ny, nz], &signal, &backend)
        }
    };
}

separable_3d!(dct2_3d, "DCT-II", |lane: &[T]| T::dct2_impl(lane));
separable_3d!(dct3_3d, "DCT-III", |lane: &[T]| T::dct3_impl(lane));
separable_3d!(dst2_3d, "DST-II", |lane: &[T]| dst2_host(lane));
separable_3d!(dst3_3d, "DST-III", |lane: &[T]| dst3_host(lane));
separable_3d_inverse!(idct2_3d, "DCT-II", |lane: &[T]| T::dct3_impl(lane));
separable_3d_inverse!(idct3_3d, "DCT-III", |lane: &[T]| T::dct2_impl(lane));
separable_3d_inverse!(idst2_3d, "DST-II", |lane: &[T]| dst3_host(lane));
separable_3d_inverse!(idst3_3d, "DST-III", |lane: &[T]| dst2_host(lane));
