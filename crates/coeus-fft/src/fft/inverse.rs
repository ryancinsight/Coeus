//! Dispatch a full spectrum to the appropriate Apollo inverse.

use apollo_fft::{PlanCacheProvider, PlanScratch, RealFftData, Shape1D};
use coeus_core::{Complex, Float};
use std::ops::Neg;

/// The real split reconstructs the upper bins as conjugates of the lower
/// bins. That yields the real part of the full inverse when the paired bins
/// already agree. The imaginary parts of DC and Nyquist contribute only to
/// the imaginary output. Arbitrary spectra require Apollo's full plan.
#[inline]
pub(super) fn inverse<T>(spectrum: &[Complex<T::PlanScalar>]) -> Vec<T>
where
    T: RealFftData + PlanCacheProvider,
    T::PlanScalar: Float + Neg<Output = T::PlanScalar> + PlanCacheProvider,
    Complex<T::PlanScalar>: PlanScratch,
{
    let n = spectrum.len();
    if T::real_split_applies(n)
        && spectrum[1..n / 2]
            .iter()
            .zip(spectrum[n / 2 + 1..].iter().rev())
            .any(|(lower, upper)| lower.re != upper.re || lower.im != -upper.im)
    {
        let shape = Shape1D::new(n).expect("real split applies to nonzero lengths");
        let plan = T::get_1d_plan(shape);
        return T::inverse_1d_slice_owned(&plan, spectrum);
    }
    apollo_fft::ifft_1d_slice::<T>(spectrum)
}
