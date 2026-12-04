//! Apollo-backed 1-D discrete cosine transform kernels for Coeus tensors.
//!
//! [`dct2`] and [`dct3`] are composed from the verified [`crate::fft`]
//! primitives by the Makhoul FFT arrangement — no new provider opcode, no
//! provider dispatch change. Placement matches the other wrappers: the
//! strided tensor is materialized contiguous on the host, the Apollo
//! transform runs there, and the result is copied back into provider storage.
//!
//! # Numerical contract
//!
//! `dct2` uses the unnormalized textbook kernel without a leading factor:
//! `Y[k] = Σ_n x[n]·cos(πk(2n+1)/2N)`.
//! `dct3` uses the halved-zero convention:
//! `Y[n] = y[0]/2 + Σ_{k≥1} y[k]·cos(πk(2n+1)/2N)`.
//! The pair inverts up to the diagonal scale: `idct2(y) = (2/N)·dct3(y)` and
//! `idct3(z) = (2/N)·dct2(z)`, so `idct2(dct2(x)) == x` and
//! `idct3(dct3(x)) == x` up to floating-point rounding.

use coeus_core::{Complex, ComputeBackend, Float, FloatElement};
use coeus_tensor::Tensor;
use std::ops::Neg;

/// Scalar types supported by the Apollo-backed DCT operations.
///
/// `f32`/`f64` only, matching [`crate::fft::FftScalar`]: the Apollo
/// plan traits are implemented for the native precisions. Each impl routes
/// through the Apollo slice transforms for its own precision, so the
/// tensor-level wrappers below stay free of provider-trait bounds —
/// exactly the `FftScalar` pattern.
pub trait DctScalar: Float + FloatElement + Neg<Output = Self> {
    /// Forward 1-D FFT of a contiguous real signal (provider slice transform).
    fn fft_impl(signal: &[Self]) -> Vec<Complex<Self>>;

    /// General complex inverse 1-D FFT of a contiguous spectrum (provider
    /// complex transform, no symmetry assumption).
    fn ifft_impl(spectrum: &[Complex<Self>]) -> Vec<Complex<Self>>;

    /// Compute the unnormalized DCT-II of a contiguous real signal.
    fn dct2_impl(signal: &[Self]) -> Vec<Self> {
        dct2_via_fft::<Self>(signal)
    }

    /// Compute the halved-zero DCT-III of a contiguous real signal.
    fn dct3_impl(signal: &[Self]) -> Vec<Self> {
        dct3_via_fft::<Self>(signal)
    }
}

/// Even–odd reorder for the Makhoul DCT-II arrangement.
///
/// `v = [x₀, x₂, … | …, x₃, x₁]`: even indices in order, then odd indices
/// in reverse. Its inverse restores the natural order.
fn makhoul_reorder<T: Copy>(signal: &[T]) -> Vec<T> {
    let n = signal.len();
    let mut reordered = Vec::with_capacity(n);
    let mut index = 0;
    while index < n {
        reordered.push(signal[index]);
        index += 2;
    }
    let mut index = if n % 2 == 1 { n - 2 } else { n - 1 };
    loop {
        reordered.push(signal[index]);
        if index < 2 {
            break;
        }
        index -= 2;
    }
    reordered
}

/// Inverse of [`makhoul_reorder`]: even slots take the first half in order,
/// odd slots take the second half in reverse.
fn makhoul_unreorder<T: Copy>(reordered: &[T]) -> Vec<T> {
    let n = reordered.len();
    let half = n.div_ceil(2);
    let (evens, odds) = reordered.split_at(half);
    let mut signal = Vec::with_capacity(n);
    for position in 0..n {
        if position % 2 == 0 {
            signal.push(evens[position / 2]);
        } else {
            signal.push(odds[odds.len() - 1 - position / 2]);
        }
    }
    signal
}

/// Twiddle `exp(−iπk/2N)` for `k = 0..n`.
fn forward_twiddles<T: DctScalar>(n: usize) -> Vec<Complex<T>> {
    // π via `2·asin(1)`: exact to working precision without a `RealField`
    // bound the generic scalar cannot name.
    let pi = <T as FloatElement>::asin(T::ONE) + <T as FloatElement>::asin(T::ONE);
    (0..n)
        .map(|k| {
            let angle = pi * T::from_count(k) / (T::from_count(2 * n));
            Complex::new(
                <T as FloatElement>::cos(angle),
                T::ZERO - <T as FloatElement>::sin(angle),
            )
        })
        .collect()
}

/// Twiddle `exp(+iπk/2N)` for `k = 0..n`: the conjugate direction, used by
/// the DCT-III arrangement.
fn inverse_twiddles<T: DctScalar>(n: usize) -> Vec<Complex<T>> {
    let pi = <T as FloatElement>::asin(T::ONE) + <T as FloatElement>::asin(T::ONE);
    (0..n)
        .map(|k| {
            let angle = pi * T::from_count(k) / (T::from_count(2 * n));
            Complex::new(
                <T as FloatElement>::cos(angle),
                <T as FloatElement>::sin(angle),
            )
        })
        .collect()
}

/// DCT-II through the Makhoul arrangement: reorder, forward FFT, twiddle,
/// real part.
///
/// `Y[k] = Re{V[k]·e^(−iπk/2N)}` with `V = FFT(Px)`. (Makhoul's identity
/// carries a factor of 2 for SciPy's doubled convention; this kernel uses
/// the undoubled textbook kernel stated in the module docs.)
fn dct2_via_fft<T: DctScalar>(signal: &[T]) -> Vec<T> {
    let n = signal.len();
    assert!(n > 0, "dct2 requires a non-empty signal");
    let reordered = makhoul_reorder(signal);
    let spectrum = T::fft_impl(&reordered);
    let twiddles = forward_twiddles::<T>(n);
    spectrum
        .iter()
        .zip(twiddles.iter())
        .map(|(bin, twiddle)| bin.re * twiddle.re - bin.im * twiddle.im)
        .collect()
}

/// DCT-III (halved-zero) through the mirrored arrangement.
///
/// The input's zero lane is halved first; the spectrum is twiddled by the
/// conjugate direction, inverted through the general complex FFT, and
/// un-reordered: `Y = N·P⁻¹·Re{IFFT(Z)}` with `Z[0] = y[0]/2`,
/// `Z[k] = y[k]·e^(+iπk/2N)`. The `N` undoes the complex inverse's `1/N`
/// normalization; the transpose duality `D3h = D2ᵀ·diag(1/2,1,…)`
/// (documented in `nodesdct`) is what makes this the exact transpose
/// partner of [`dct2_via_fft`].
fn dct3_via_fft<T: DctScalar>(signal: &[T]) -> Vec<T> {
    let n = signal.len();
    assert!(n > 0, "dct3 requires a non-empty signal");
    let half = T::from_count(2);
    let twiddles = inverse_twiddles::<T>(n);
    let spectrum: Vec<Complex<T>> = signal
        .iter()
        .zip(twiddles.iter())
        .enumerate()
        .map(|(k, (value, twiddle))| {
            let scaled = if k == 0 { *value / half } else { *value };
            Complex::new(scaled * twiddle.re, scaled * twiddle.im)
        })
        .collect();
    let full = T::ifft_impl(&spectrum);
    let scale = T::from_count(n);
    let reordered: Vec<T> = full.iter().map(|bin| bin.re * scale).collect();
    makhoul_unreorder(&reordered)
}

/// Build a C-contiguous Leto `Array1` from a host buffer.
fn array_1d<T: Clone>(data: Vec<T>) -> leto::Array1<T> {
    let layout = leto::Layout::<1>::c_contiguous([data.len()])
        .expect("invariant: [n] from a live tensor shape is a valid layout");
    leto::Array::<T, leto::VecStorage<T>, 1>::new(layout, leto::VecStorage::new(data))
        .expect("invariant: contiguous host buffer matches [n]")
}

impl DctScalar for f32 {
    #[inline]
    fn fft_impl(signal: &[Self]) -> Vec<Complex<Self>> {
        apollo_fft::fft_1d_slice::<f32>(signal)
    }

    #[inline]
    fn ifft_impl(spectrum: &[Complex<Self>]) -> Vec<Complex<Self>> {
        // The general complex inverse: `ifft_1d_slice` assumes Hermitian
        // symmetry (real-signal spectra) and folds accordingly, which would
        // corrupt the non-symmetric twiddled spectra here.
        let field_hat = array_1d(spectrum.to_vec());
        apollo_fft::ifft_1d_complex(&field_hat)
            .as_slice()
            .expect("invariant: Apollo complex spectrum is contiguous")
            .to_vec()
    }
}

impl DctScalar for f64 {
    #[inline]
    fn fft_impl(signal: &[Self]) -> Vec<Complex<Self>> {
        apollo_fft::fft_1d_slice::<f64>(signal)
    }

    #[inline]
    fn ifft_impl(spectrum: &[Complex<Self>]) -> Vec<Complex<Self>> {
        // The general complex inverse: `ifft_1d_slice` assumes Hermitian
        // symmetry (real-signal spectra) and folds accordingly, which would
        // corrupt the non-symmetric twiddled spectra here.
        let field_hat = array_1d(spectrum.to_vec());
        apollo_fft::ifft_1d_complex(&field_hat)
            .as_slice()
            .expect("invariant: Apollo complex spectrum is contiguous")
            .to_vec()
    }
}

/// Apollo-backed DCT-II forward transform for Coeus tensors.
///
/// The input must be 1-D with length `n`; the output holds the `n`
/// unnormalized cosine coefficients. See the module docs for the kernel.
///
/// # Errors
///
/// Returns the backend error when reading the input or allocating the output fails.
pub fn dct2<T, B>(signal: &Tensor<T, B>) -> Result<Tensor<T, B>, B::Error>
where
    T: DctScalar,
    B: ComputeBackend + Default,
{
    assert_eq!(signal.ndim(), 1, "dct2 requires 1-D input");
    let backend = B::default();
    let input = crate::fft::tensor_to_vec(signal)?;
    let spectrum = T::dct2_impl(&input);
    Tensor::from_slice_on(signal.shape_cloned(), &spectrum, &backend)
}

/// Apollo-backed DCT-III forward transform for Coeus tensors.
///
/// The input must be 1-D with length `n`; the output holds the `n`
/// halved-zero cosine coefficients. See the module docs for the kernel.
///
/// # Errors
///
/// Returns the backend error when reading the input or allocating the output fails.
pub fn dct3<T, B>(signal: &Tensor<T, B>) -> Result<Tensor<T, B>, B::Error>
where
    T: DctScalar,
    B: ComputeBackend + Default,
{
    assert_eq!(signal.ndim(), 1, "dct3 requires 1-D input");
    let backend = B::default();
    let input = crate::fft::tensor_to_vec(signal)?;
    let spectrum = T::dct3_impl(&input);
    Tensor::from_slice_on(signal.shape_cloned(), &spectrum, &backend)
}

/// Inverse DCT-II for Coeus tensors: `(2/N)·dct3`.
///
/// # Errors
///
/// Returns the backend error when reading the input or allocating the output fails.
pub fn idct2<T, B>(spectrum: &Tensor<T, B>) -> Result<Tensor<T, B>, B::Error>
where
    T: DctScalar,
    B: ComputeBackend + Default,
{
    assert_eq!(spectrum.ndim(), 1, "idct2 requires 1-D input");
    let backend = B::default();
    let input = crate::fft::tensor_to_vec(spectrum)?;
    let n = input.len();
    let full = T::dct3_impl(&input);
    let scale = T::from_count(2) / T::from_count(n);
    let signal: Vec<T> = full.iter().map(|value| *value * scale).collect();
    Tensor::from_slice_on(spectrum.shape_cloned(), &signal, &backend)
}

/// Inverse DCT-III for Coeus tensors: `(2/N)·dct2`.
///
/// # Errors
///
/// Returns the backend error when reading the input or allocating the output fails.
pub fn idct3<T, B>(spectrum: &Tensor<T, B>) -> Result<Tensor<T, B>, B::Error>
where
    T: DctScalar,
    B: ComputeBackend + Default,
{
    assert_eq!(spectrum.ndim(), 1, "idct3 requires 1-D input");
    let backend = B::default();
    let input = crate::fft::tensor_to_vec(spectrum)?;
    let n = input.len();
    let full = T::dct2_impl(&input);
    let scale = T::from_count(2) / T::from_count(n);
    let signal: Vec<T> = full.iter().map(|value| *value * scale).collect();
    Tensor::from_slice_on(spectrum.shape_cloned(), &signal, &backend)
}
