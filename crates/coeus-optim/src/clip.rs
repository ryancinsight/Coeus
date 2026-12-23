// ── Gradient clipping ──
//
// Global L2 gradient norm clipping across all parameter variables.
// Uses a zero-allocation slice fast path on CPU-addressable backends and a
// provider-resident mul/sum/mul_assign path on accelerator backends.

use coeus_autograd::Var;
use coeus_core::{Float, Storage, StorageMut};
use coeus_tensor::Tensor;

/// Clip the global L2 gradient norm across `params` to `max_norm`.
///
/// Uses overflow-safe max-abs scaling (BLAS `dnrm2` style) so large `f32`/`f16`
/// gradients never overflow `v * v` and silently zero out all gradients.
/// Returns the pre-clip total norm (in `T` precision).
///
/// # Errors
///
/// Returns a backend error if reduction, device-to-host scalar readback, or
/// copy-on-write storage detachment fails while scaling gradients.
///
/// # Examples
///
/// ```
/// use coeus_autograd::Var;
/// use coeus_optim::clip_grad_norm;
/// use coeus_tensor::Tensor;
///
/// let x: Var<f32> = Var::new(
///     Tensor::from_slice(vec![2], &[1.0f32, 1.0]).expect("example tensor allocation succeeds"),
///     true,
/// )
/// .expect("example variable allocation succeeds");
/// // Gradient [3.0, 4.0] has L2 norm 5.0; clipping to 2.5 scales by 0.5.
/// x.set_grad(
///     Tensor::from_slice(vec![2], &[3.0f32, 4.0])
///         .expect("example gradient allocation succeeds"),
/// );
///
/// let pre_norm = clip_grad_norm(&[x.clone()], 2.5f32)
///     .expect("invariant: example gradient storage is writable");
/// assert!((pre_norm - 5.0).abs() < 1e-5);
///
/// let g = x.grad().unwrap();
/// assert!((g.as_slice()[0] - 1.5).abs() < 1e-5);
/// assert!((g.as_slice()[1] - 2.0).abs() < 1e-5);
/// ```
pub fn clip_grad_norm<T, B>(params: &[Var<T, B>], max_norm: T) -> Result<T, B::Error>
where
    T: Float,
    B: coeus_ops::BackendOps<T> + Default,
{
    clip_grad_norm_iter(params.iter(), max_norm)
}

pub(crate) fn clip_grad_norm_iter<'a, T, B, I>(params: I, max_norm: T) -> Result<T, B::Error>
where
    T: Float + 'a,
    B: coeus_ops::BackendOps<T> + Default + 'a,
    I: Iterator<Item = &'a Var<T, B>> + Clone,
{
    let backend = B::default();

    // Pass 1: overflow-safe L2 norm using max-abs scaling (BLAS `dnrm2` style).
    // Keeps every squared term `<= 1.0` so large gradients never overflow to +inf.
    let mut scale = T::ZERO;
    let mut ssq = T::ONE;
    let mut saw_nonfinite = false;
    let mut saw_nan = false;

    let mut push_abs = |x: T| {
        if Float::is_nan(x) {
            saw_nan = true;
            saw_nonfinite = true;
        } else if Float::is_infinite(x) {
            saw_nonfinite = true;
        } else if x > T::ZERO {
            if scale < x {
                let ratio = scale / x;
                ssq = T::ONE + ssq * ratio * ratio;
                scale = x;
            } else {
                let ratio = x / scale;
                ssq += ratio * ratio;
            }
        }
    };

    let mut device_grads: Vec<Tensor<T, B>> = Vec::new();
    let mut host_saw_nan = false;
    for param in params.clone() {
        let Some(ref grad_arc) = param.grad else {
            continue;
        };
        let grad = grad_arc.read();
        let numel = grad.numel();
        if numel == 0 {
            continue;
        }
        if let Some(slice) = grad.storage().try_as_slice() {
            if grad.layout().is_contiguous() {
                let offset = grad.layout().offset();
                for &v in &slice[offset..offset + numel] {
                    if Float::is_nan(v) {
                        host_saw_nan = true;
                    }
                    push_abs(Float::abs(v));
                }
                continue;
            }
        }
        // Guard rank > 6 because `reshape_layout` supports up to rank 6.
        if grad.ndim() > 6 {
            let host = grad.host_cow_on(&backend)?;
            for &v in host.iter() {
                if Float::is_nan(v) {
                    host_saw_nan = true;
                }
                push_abs(Float::abs(v));
            }
            continue;
        }
        device_grads.push(grad.clone());
    }

    if !device_grads.is_empty() && !host_saw_nan {
        // Phase 1: single-sync batched sum-of-squares across all device grads.
        // `mul(g, g)` handles strided inputs natively on GPU (no host round-trip).
        let mut sum_sq_dev: Option<Tensor<T, B>> = None;
        for g in &device_grads {
            let numel = g.numel();
            let sq = coeus_ops::mul(g, g, &backend)?;
            let sq_sum = coeus_ops::sum_axis(&sq.reshape([numel]), 0, &backend)?;
            sum_sq_dev = Some(match sum_sq_dev {
                Some(acc) => coeus_ops::add(&acc, &sq_sum, &backend)?,
                None => sq_sum,
            });
        }
        let mut s_buf = [T::ZERO; 1];
        if let Some(ref s_t) = sum_sq_dev {
            backend.copy_to_host(s_t.storage(), &mut s_buf)?;
        }
        let s = s_buf[0];
        let safe_floor = if <T as coeus_core::NumericElement>::to_f64(T::MAX) < 1e5 {
            1e-2_f64
        } else {
            1e-24_f64
        };
        let s_f64 = <T as coeus_core::NumericElement>::to_f64(s);

        if Float::is_nan(s) {
            push_abs(<T as Float>::NAN);
        } else if Float::is_finite(s) && s_f64 >= safe_floor {
            push_abs(Float::sqrt(s));
        } else if Float::is_infinite(s) {
            // Overflow in sum-of-squares (or pure +Inf): exact per-param dnrm2 fallback.
            accumulate_device_dnrm2(&device_grads, &backend, &mut push_abs)?;
        } else {
            // `s == 0` or `s < safe_floor`: 2nd sync for GPU L1 norm to distinguish
            // exact zero gradients from tiny/subnormal-square gradients.
            // Note: catches normal values whose square underflows (e.g. `1e-22` in
            // `f32`), though true hardware subnormals strictly below min-normal
            // (`< 1.175e-38` in `f32`) may still be flushed to `0.0` by GPU FTZ/DAZ.
            let mut l1_dev: Option<Tensor<T, B>> = None;
            for g in &device_grads {
                let numel = g.numel();
                let abs_g = coeus_ops::abs(g, &backend)?;
                let abs_sum = coeus_ops::sum_axis(&abs_g.reshape([numel]), 0, &backend)?;
                l1_dev = Some(match l1_dev {
                    Some(acc) => coeus_ops::add(&acc, &abs_sum, &backend)?,
                    None => abs_sum,
                });
            }
            let mut l1_buf = [T::ZERO; 1];
            if let Some(ref l1_t) = l1_dev {
                backend.copy_to_host(l1_t.storage(), &mut l1_buf)?;
            }
            let l1 = l1_buf[0];
            if Float::is_nan(l1) {
                push_abs(<T as Float>::NAN);
            } else if l1 != T::ZERO {
                accumulate_device_dnrm2(&device_grads, &backend, &mut push_abs)?;
            }
        }
    }

    // Release our cloned handles before Pass 2 so `mul_assign` does not force
    // a COW copy of every clipped device gradient buffer.
    drop(device_grads);

    let total_norm = if saw_nan {
        <T as Float>::NAN
    } else if saw_nonfinite {
        <T as Float>::INFINITY
    } else {
        scale * Float::sqrt(ssq)
    };

    // Pass 2: scale only for finite, non-negative max_norm and positive finite norm.
    if Float::is_finite(max_norm)
        && max_norm >= T::ZERO
        && Float::is_finite(total_norm)
        && total_norm > T::ZERO
        && total_norm > max_norm
    {
        let clip_coef = max_norm / total_norm;
        let mut scale_tensor: Option<Tensor<T, B>> = None;
        for param in params {
            let Some(ref grad_arc) = param.grad else {
                continue;
            };
            let grad = grad_arc.write();
            let numel = grad.numel();
            if numel == 0 {
                continue;
            }
            let handled_on_host = if grad.layout().is_contiguous() {
                let offset = grad.layout().offset();
                if let Some(slice) = grad.storage_mut()?.try_as_mut_slice()? {
                    for v in &mut slice[offset..offset + numel] {
                        *v *= clip_coef;
                    }
                    true
                } else {
                    false
                }
            } else {
                false
            };
            if !handled_on_host {
                let scale = match scale_tensor {
                    Some(ref s) => s,
                    None => scale_tensor.insert(Tensor::full_on([1], clip_coef, &backend)?),
                };
                coeus_ops::mul_assign(grad, scale, &backend)?;
            }
        }
    }

    Ok(total_norm)
}

/// Exact per-parameter max-abs scaled (`dnrm2`) norm fallback for accelerator
/// tensors when batched sum-of-squares overflows (`+inf`) or falls below the
/// safe normal floor (`< safe_floor`).
fn accumulate_device_dnrm2<T, B, F>(
    device_grads: &[Tensor<T, B>],
    backend: &B,
    push_abs: &mut F,
) -> Result<(), B::Error>
where
    T: Float,
    B: coeus_ops::BackendOps<T> + Default,
    F: FnMut(T),
{
    for grad in device_grads {
        let numel = grad.numel();
        // `abs(grad)` handles strided inputs natively on GPU and outputs a
        // compact contiguous non-negative buffer (sign cancels in squaring).
        let abs_g = coeus_ops::abs(grad, backend)?.reshape([numel]);
        let max_t = coeus_ops::max_axis(&abs_g, 0, backend)?;
        let mut max_scalar = [T::ZERO; 1];
        backend.copy_to_host(max_t.storage(), &mut max_scalar)?;
        let m = max_scalar[0];
        if Float::is_nan(m) || Float::is_infinite(m) || m <= T::ZERO {
            // Hephaestus `MaxOp` uses finite identity `-T::MAX` and can drop `NaN`;
            // summing non-negative `abs_g` avoids `Inf - Inf` and always propagates `NaN`.
            let sum_abs_t = coeus_ops::sum_axis(&abs_g, 0, backend)?;
            let mut sa = [T::ZERO; 1];
            backend.copy_to_host(sum_abs_t.storage(), &mut sa)?;
            if Float::is_nan(sa[0]) {
                push_abs(sa[0]);
            } else if Float::is_infinite(m) {
                push_abs(m);
            }
        } else if <T as coeus_core::NumericElement>::to_f64(m) < 1e-30 {
            // Avoid GPU FTZ/DAZ flushing tiny subnormal `m` to zero during division.
            let host = grad.host_cow_on(backend)?;
            for &v in host.iter() {
                push_abs(Float::abs(v));
            }
        } else {
            let m_t = Tensor::full_on([1], m, backend)?;
            let scaled = coeus_ops::div(&abs_g, &m_t, backend)?;
            let sq = coeus_ops::mul(&scaled, &scaled, backend)?;
            let reduced = coeus_ops::sum_axis(&sq, 0, backend)?;
            let mut sum_scalar = [T::ZERO; 1];
            backend.copy_to_host(reduced.storage(), &mut sum_scalar)?;
            if Float::is_nan(sum_scalar[0]) {
                push_abs(sum_scalar[0]);
            } else if Float::is_infinite(sum_scalar[0]) {
                // `f16` sum can overflow 65504 even when every scaled term <= 1.0.
                let host = grad.host_cow_on(backend)?;
                for &v in host.iter() {
                    push_abs(Float::abs(v));
                }
            } else if sum_scalar[0] > T::ZERO {
                push_abs(m * Float::sqrt(sum_scalar[0]));
            }
        }
    }
    Ok(())
}
