//! CPU-addressable storage only. Contiguous rows borrow the logical span.
use coeus_core::{BackendError, ComputeBackend, Float, StorageMut};
use coeus_tensor::Tensor;

/// Move the reduced dimension last without changing the order of the others.
fn rows<T: Float, B: ComputeBackend>(
    input: &Tensor<T, B>,
    axis: Option<usize>,
) -> (Tensor<T, B>, usize) {
    match axis {
        Some(d) if d + 1 != input.ndim() => {
            let order: Vec<_> = (0..input.ndim()).filter(|&i| i != d).chain([d]).collect();
            (input.permute(&order), input.shape()[d])
        }
        _ => (
            input.clone(),
            axis.map_or(input.numel(), |d| input.shape()[d]),
        ),
    }
}

pub(super) fn reduce<T: Float, B: ComputeBackend>(
    input: &Tensor<T, B>,
    axis: Option<usize>,
    backend: &B,
) -> Result<Tensor<T, B>, B::Error> {
    let Some(d) = axis else {
        return Tensor::full_on([1], T::norm_slice(&input.host_cow_on(backend)?), backend);
    };
    let mut shape = input.shape_cloned();
    shape[d] = 1;
    let (view, width) = rows(input, axis);
    let data = view.host_cow_on(backend)?;
    let norms: Vec<_> = data.chunks_exact(width).map(T::norm_slice).collect();
    Tensor::from_slice_on(shape, &norms, backend)
}

/// A rounded subnormal or overflowing length loses relative precision.
/// Reconstruct its two finite factors only for those exceptional rows.
fn factors<T: Float>(x: &[T], norm: T) -> (T, T) {
    if norm == T::ZERO {
        return (T::ONE, T::ONE);
    }
    if norm < T::MIN_POSITIVE || norm == <T as Float>::INFINITY {
        let m = x.iter().fold(T::ZERO, |m, &v| m.max_scalar(v.abs_val()));
        if m > T::ZERO && m < <T as Float>::INFINITY {
            let scaled: Vec<_> = x.iter().map(|&v| v / m).collect();
            return (m, T::norm_slice(&scaled));
        }
    }
    (norm, T::ONE)
}

pub(super) fn pullback<T: Float, B: ComputeBackend>(
    input: &Tensor<T, B>,
    axis: Option<usize>,
    norm: &Tensor<T, B>,
    seed: &Tensor<T, B>,
    backend: &B,
) -> Result<Tensor<T, B>, B::Error> {
    let (view, width) = rows(input, axis);
    let data = view.host_cow_on(backend)?;
    let norms = norm.host_cow_on(backend)?;
    let seeds = seed.host_cow_on(backend)?;
    let stride = axis.map_or(1, |d| input.shape()[d + 1..].iter().product());
    let mut grad = Tensor::<T, B>::zeros_on(input.shape_cloned(), backend)?;
    let out = grad
        .storage_mut()?
        .try_as_mut_slice()?
        .ok_or_else(|| BackendError::Storage {
            operation: "Euclidean pullback",
            reason: "host input requires a writable host output".into(),
        })?;
    for (index, row) in data.chunks_exact(width).enumerate() {
        let (m, r) = factors(row, norms[index]);
        let g = seeds[index];
        let start = (index / stride) * width * stride + index % stride;
        let target = out[start..].iter_mut().step_by(stride).take(width);
        // Divide first for the common case. If |g| and m exceed one, a
        // tiny x/m can round to zero before g rescues it. Then |g/m| is
        // finite and at least 1/MAX. Only use this ordering on weak lanes.
        if g.abs_val() > T::ONE && m > T::ONE && m < <T as Float>::INFINITY {
            let weight = g / m;
            for (dst, &x) in target.zip(row) {
                *dst = if x.abs_val() < T::ONE {
                    (x * weight) / r
                } else {
                    ((x / m) * g) / r
                };
            }
        } else if g.abs_val() > T::ONE && m >= T::MIN_POSITIVE && m <= T::ONE {
            // For a subnormal x, x/m can round too early. Transfer the
            // smallest normal power of two from x to g. Both transfers
            // are exact and |(x/min)/m| <= 1/min stays finite.
            for (dst, &x) in target.zip(row) {
                *dst = if x.abs_val() < T::MIN_POSITIVE {
                    ((x / T::MIN_POSITIVE) / m) * (g * T::MIN_POSITIVE) / r
                } else {
                    ((x / m) * g) / r
                };
            }
        } else if r == T::ONE {
            for (dst, &x) in target.zip(row) {
                *dst = (x / m) * g;
            }
        } else {
            for (dst, &x) in target.zip(row) {
                *dst = ((x / m) * g) / r;
            }
        }
    }
    Ok(grad)
}
