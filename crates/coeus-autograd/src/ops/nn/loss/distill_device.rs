//! Device-resident GPU implementations for masked cross-entropy and
//! knowledge-distillation losses (dense and sparse top-K).
//!
//! All intermediate tensors stay on-device with zero full-vocabulary host
//! copies and zero per-loss GPU->CPU synchronizations.

use super::DivergenceKind;
use crate::grad_buffer::GradBuffer;
use crate::node::BackwardNode;
use crate::var::Var;
use coeus_core::{Float, FloatElement, Layout, NumericElement, Scalar, Shape, Storage};
use coeus_tensor::Tensor;
use std::collections::HashMap;
use std::sync::Arc;

#[inline]
pub(in crate::ops::nn::loss) fn tensor_from_buf<
    T: Scalar,
    B: coeus_core::ComputeBackend,
    S: Into<Shape>,
>(
    buf: B::DeviceBuffer<T>,
    shape: S,
) -> Tensor<T, B> {
    Tensor::from_raw_parts(buf, Layout::new(shape.into()))
}

const LOGPROB_ROUNDING_TOL: f64 = 1e-6;

/// Precision-aware numerical epsilon matching `clip.rs`: `1e-4` for `f16`
/// (avoids underflowing `1e-12` to `0.0`), `1e-12` for `f32`/`f64`.
#[inline]
pub(super) fn kl_eps<T: Float>() -> f64 {
    if <T as NumericElement>::to_f64(T::MAX) < 1e5 {
        1e-4_f64
    } else {
        1e-12_f64
    }
}

/// Pack `(threshold, value)` as little-endian `f32` halves for `UnaryOp::Threshold`.
#[inline]
fn pack_f32_pair(threshold: f64, value: f64) -> u64 {
    let lo = u64::from((threshold as f32).to_bits());
    let hi = u64::from((value as f32).to_bits()) << 32;
    lo | hi
}

/// Element-wise `if x > threshold { x } else { value }` using IEEE-754 select semantics
/// (avoids `(-inf) * 0 = NaN` hazards present in arithmetic `where_cond`).
///
/// **Warning (`NaN` semantics):** Because IEEE-754 `NaN > threshold` evaluates to
/// `false`, `ThresholdOp` maps `NaN` inputs to `value`. Callers that must preserve
/// `NaN` from an upstream tensor should carry a separate zero-sync `0.0 * x` check.
#[inline]
pub(in crate::ops::nn::loss) fn threshold_op<T: Float, B: coeus_ops::BackendOps<T> + Default>(
    x: &Tensor<T, B>,
    threshold: f64,
    value: f64,
    backend: &B,
) -> Result<Tensor<T, B>, B::Error> {
    coeus_ops::elementwise_unary(
        x,
        backend,
        coeus_ops::UnaryOp::Threshold(pack_f32_pair(threshold, value)),
    )
}

/// Element-wise indicator `if x > threshold { 1 } else { 0 }`.
///
/// **Warning (`NaN` semantics):** Because IEEE-754 `NaN > threshold` evaluates to
/// `false`, `ThresholdGradOp` maps `NaN` inputs to `0.0`.
#[inline]
fn gt_indicator_op<T: Float, B: coeus_ops::BackendOps<T> + Default>(
    x: &Tensor<T, B>,
    threshold: f64,
    backend: &B,
) -> Result<Tensor<T, B>, B::Error> {
    coeus_ops::elementwise_unary(
        x,
        backend,
        coeus_ops::UnaryOp::ThresholdGrad(pack_f32_pair(threshold, 0.0)),
    )
}

/// Returns `0.0` everywhere except where `p > 0`, `log_q == -inf`, and
/// `row_mask` (if supplied) is non-zero, where it yields `+inf` via
/// `recip(1.0 - poison) - 1.0` without triggering `0.0 * (-inf) = NaN`.
#[inline]
fn forward_kl_neg_inf_penalty<T: Float, B: coeus_ops::BackendOps<T> + Default>(
    p: &Tensor<T, B>,
    log_q: &Tensor<T, B>,
    row_mask: Option<&Tensor<T, B>>,
    one_t: &Tensor<T, B>,
    backend: &B,
) -> Result<Tensor<T, B>, B::Error> {
    let p_pos = gt_indicator_op(p, 0.0, backend)?;
    let q_finite = gt_indicator_op(log_q, f64::NEG_INFINITY, backend)?;
    let q_neg_inf = coeus_ops::sub(one_t, &q_finite, backend)?;
    drop(q_finite);
    let mut poison = coeus_ops::mul(&p_pos, &q_neg_inf, backend)?;
    drop(p_pos);
    drop(q_neg_inf);
    if let Some(rm) = row_mask {
        coeus_ops::mul_assign(&mut poison, rm, backend)?;
    }
    let denom = coeus_ops::sub(one_t, &poison, backend)?;
    drop(poison);
    let mut inv = coeus_ops::elementwise_unary(&denom, backend, coeus_ops::UnaryOp::Recip)?;
    drop(denom);
    coeus_ops::sub_assign(&mut inv, one_t, backend)?;
    Ok(inv)
}

/// Materialize a compact, contiguous, zero-offset copy on-device without any
/// host transfer. Returns a cheap `Clone` when `tensor` is already compact.
#[inline]
pub(in crate::ops::nn::loss) fn ensure_compact_contiguous_device<
    T: Float,
    B: coeus_ops::BackendOps<T> + Default,
>(
    tensor: &Tensor<T, B>,
    backend: &B,
) -> Result<Tensor<T, B>, B::Error> {
    if tensor.is_contiguous()
        && tensor.layout().offset() == 0
        && tensor.storage().len() == tensor.numel()
    {
        return Ok(tensor.clone());
    }
    coeus_ops::elementwise_identity(tensor, backend)
}

/// Check whether `m * v` fits in `u32` (required by flat `[M*V, 1]` embedding indices).
#[inline]
pub(in crate::ops::nn::loss) fn checked_mv_u32(m: usize, v: usize) -> Option<usize> {
    let mv = m.checked_mul(v)?;
    u32::try_from(mv).ok()?;
    Some(mv)
}

/// Gathered active `[M, V]` rows paired with their `[M]` source row indices.
type GatheredRows<T, B> = (Tensor<T, B>, Tensor<u32, B>);

/// Gather `[M, V]` active rows from a compact contiguous `[N, V]` tensor.
pub(in crate::ops::nn::loss) fn gather_active_rows<T, B>(
    compact: &Tensor<T, B>,
    n: usize,
    v: usize,
    active_rows: &[u32],
    backend: &B,
) -> Result<GatheredRows<T, B>, B::Error>
where
    T: Float,
    B: coeus_ops::BackendOps<T> + coeus_ops::EmbeddingOps<T> + Default,
{
    let m = active_rows.len();
    let rows_t = Tensor::from_slice_on([m], active_rows, backend)?;
    let gathered_buf =
        backend.embedding_gather_storage(compact.storage(), n, v, rows_t.storage(), m)?;
    let gathered = tensor_from_buf(gathered_buf, [m, v]);
    Ok((gathered, rows_t))
}

/// Backward node that defers `grad_scale` multiplication until `backward()`
/// (`eff_scale = mul(grad_out, grad_scale_t)`), saving one full `[M, V]` pass
/// during forward.
pub(in crate::ops::nn::loss) struct DeferredScaleGradNode<
    T: Scalar,
    B: coeus_ops::BackendOps<T> + Default,
> {
    pub(in crate::ops::nn::loss) output_grad: Arc<GradBuffer<T, B>>,
    pub(in crate::ops::nn::loss) inputs: Vec<Var<T, B>>,
    pub(in crate::ops::nn::loss) grad_unit: Tensor<T, B>,
    pub(in crate::ops::nn::loss) grad_scale: T,
    pub(in crate::ops::nn::loss) op: &'static str,
}

impl<T: Float + FloatElement, B: coeus_ops::BackendOps<T> + Default> BackwardNode<T, B>
    for DeferredScaleGradNode<T, B>
{
    fn op_name(&self) -> &'static str {
        self.op
    }

    fn output_grad(&self) -> &Arc<GradBuffer<T, B>> {
        &self.output_grad
    }

    fn inputs(&self) -> &[Var<T, B>] {
        &self.inputs
    }

    fn backward(
        &self,
        grad_out: &Tensor<T, B>,
        input_grads: &[Option<Arc<GradBuffer<T, B>>>],
    ) -> Result<(), B::Error> {
        if let Some(Some(g)) = input_grads.first() {
            let backend = B::default();
            let scale_t = Tensor::full_on([1], self.grad_scale, &backend)?;
            let eff_scale = coeus_ops::mul(grad_out, &scale_t, &backend)?;
            let scaled = coeus_ops::mul(&self.grad_unit, &eff_scale, &backend)?;
            coeus_ops::add_assign(g.write(), &scaled, &backend)?;
        }
        Ok(())
    }
}

/// Backward node that defers `grad_scale` multiplication and scatters `[M, V]`
/// active-row gradients back into `[N, V]` using `EmbeddingOps`.
pub(in crate::ops::nn::loss) struct DeferredScaleScatterGradNode<
    T: Scalar,
    B: coeus_ops::BackendOps<T> + coeus_ops::EmbeddingOps<T> + Default,
> {
    pub(in crate::ops::nn::loss) output_grad: Arc<GradBuffer<T, B>>,
    pub(in crate::ops::nn::loss) inputs: Vec<Var<T, B>>,
    pub(in crate::ops::nn::loss) grad_unit_active: Tensor<T, B>,
    pub(in crate::ops::nn::loss) active_rows: Tensor<u32, B>,
    pub(in crate::ops::nn::loss) n: usize,
    pub(in crate::ops::nn::loss) v: usize,
    pub(in crate::ops::nn::loss) grad_scale: T,
    pub(in crate::ops::nn::loss) op: &'static str,
}

impl<T, B> BackwardNode<T, B> for DeferredScaleScatterGradNode<T, B>
where
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + coeus_ops::EmbeddingOps<T> + Default,
{
    fn op_name(&self) -> &'static str {
        self.op
    }

    fn output_grad(&self) -> &Arc<GradBuffer<T, B>> {
        &self.output_grad
    }

    fn inputs(&self) -> &[Var<T, B>] {
        &self.inputs
    }

    fn backward(
        &self,
        grad_out: &Tensor<T, B>,
        input_grads: &[Option<Arc<GradBuffer<T, B>>>],
    ) -> Result<(), B::Error> {
        if let Some(Some(g)) = input_grads.first() {
            let backend = B::default();
            let scale_t = Tensor::full_on([1], self.grad_scale, &backend)?;
            let eff_scale = coeus_ops::mul(grad_out, &scale_t, &backend)?;
            let scaled_active = coeus_ops::mul(&self.grad_unit_active, &eff_scale, &backend)?;
            let full_buf = backend.embedding_scatter_add_storage(
                self.n,
                self.v,
                self.active_rows.storage(),
                self.active_rows.numel(),
                scaled_active.storage(),
                None,
            )?;
            let full_grad = tensor_from_buf(full_buf, [self.n, self.v]);
            coeus_ops::add_assign(g.write(), &full_grad, &backend)?;
        }
        Ok(())
    }
}

/// Device-resident masked cross-entropy loss.
///
/// Returns `Ok(None)` if `M * V` or `N`/`V` overflows `u32`, signalling the
/// caller to fall back to the host path.
pub(super) fn masked_cross_entropy_device<T, B>(
    logits: &Var<T, B>,
    targets: &[usize],
    ignore_index: usize,
    n: usize,
    v: usize,
    requires_grad: bool,
    backend: &B,
) -> Result<Option<Var<T, B>>, B::Error>
where
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + coeus_ops::EmbeddingOps<T> + Default,
{
    let m = targets.iter().filter(|&&t| t != ignore_index).count();
    let Some(mv) = checked_mv_u32(m, v) else {
        return Ok(None);
    };
    if u32::try_from(n).is_err() || u32::try_from(v).is_err() {
        return Ok(None);
    }

    let mut active_rows = Vec::with_capacity(if m < n { m } else { 0 });
    let mut flat_target_ids = Vec::with_capacity(m);
    let mut active_idx = 0usize;
    for (row, &target) in targets.iter().enumerate() {
        if target == ignore_index {
            continue;
        }
        if m < n {
            active_rows.push(row as u32);
        }
        flat_target_ids.push((active_idx * v + target) as u32);
        active_idx += 1;
    }

    let compact = ensure_compact_contiguous_device(&logits.tensor, backend)?;
    let (active_logits, rows_opt) = if m < n {
        let (g, rows_t) = gather_active_rows(&compact, n, v, &active_rows, backend)?;
        drop(compact);
        (g, Some(rows_t))
    } else {
        (compact, None)
    };

    let log_q = coeus_ops::log_softmax_axis(&active_logits, 1, backend)?;
    drop(active_logits);
    let flat_target_t = Tensor::from_slice_on([m], &flat_target_ids, backend)?;
    let target_lp_buf =
        backend.embedding_gather_storage(log_q.storage(), mv, 1, flat_target_t.storage(), m)?;
    let target_lp = tensor_from_buf(target_lp_buf, [m]);
    let sum_lp = coeus_ops::sum_axis(&target_lp, 0, backend)?.reshape([1]);
    let inv_m_val = <T as FloatElement>::from_f64(1.0 / <f64 as FloatElement>::from_count(m));
    let neg_inv_m = Tensor::full_on([1], T::ZERO - inv_m_val, backend)?;
    let loss_tensor = coeus_ops::mul(&sum_lp, &neg_inv_m, backend)?;

    if !requires_grad {
        return Var::new(loss_tensor, false).map(Some);
    }

    let mut probs = log_q;
    coeus_ops::exp_assign(&mut probs, backend)?;
    let neg_ones = Tensor::full_on([m], T::ZERO - T::ONE, backend)?;
    let neg_one_hot_buf = backend.embedding_scatter_add_storage(
        mv,
        1,
        flat_target_t.storage(),
        m,
        neg_ones.storage(),
        None,
    )?;
    let neg_one_hot = tensor_from_buf(neg_one_hot_buf, [m, v]);
    coeus_ops::add_assign(&mut probs, &neg_one_hot, backend)?;
    drop(neg_one_hot);
    let grad_unit = probs;

    let out = if let Some(rows_t) = rows_opt {
        Var::from_tracked_op(loss_tensor, true, backend, |output_grad| {
            DeferredScaleScatterGradNode {
                output_grad,
                inputs: vec![logits.clone()],
                grad_unit_active: grad_unit,
                active_rows: rows_t,
                n,
                v,
                grad_scale: inv_m_val,
                op: "masked_cross_entropy_loss",
            }
        })?
    } else {
        Var::from_tracked_op(loss_tensor, true, backend, |output_grad| {
            DeferredScaleGradNode {
                output_grad,
                inputs: vec![logits.clone()],
                grad_unit,
                grad_scale: inv_m_val,
                op: "masked_cross_entropy_loss",
            }
        })?
    };
    Ok(Some(out))
}

/// Device-resident dense knowledge-distillation divergence (`ForwardKl`,
/// `ReverseKl`, `GeneralizedJsd`). Requires no `EmbeddingOps` bound.
#[allow(clippy::too_many_arguments)]
pub(super) fn distillation_kl_loss_dense_device<T, B>(
    student_logits: &Var<T, B>,
    teacher_logits: &Tensor<T, B>,
    temperature: f64,
    divergence: DivergenceKind,
    mask: Option<&[bool]>,
    active_count: usize,
    requires_grad: bool,
    backend: &B,
) -> Result<Var<T, B>, B::Error>
where
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + Default,
{
    let n = student_logits.tensor.shape()[0];
    let inv_t = 1.0 / temperature;
    let temp_sq = temperature * temperature;
    let inv_active = 1.0 / <f64 as FloatElement>::from_count(active_count);
    let grad_scale = <T as FloatElement>::from_f64(temperature * inv_active);
    let loss_scale_t = Tensor::full_on(
        [1],
        <T as FloatElement>::from_f64(temp_sq * inv_active),
        backend,
    )?;

    let s_u = if (temperature - 1.0).abs() == 0.0 {
        ensure_compact_contiguous_device(&student_logits.tensor, backend)?
    } else {
        let inv_t_t = Tensor::full_on([1], <T as FloatElement>::from_f64(inv_t), backend)?;
        coeus_ops::mul(&student_logits.tensor, &inv_t_t, backend)?
    };
    let t_u = if (temperature - 1.0).abs() == 0.0 {
        ensure_compact_contiguous_device(teacher_logits, backend)?
    } else {
        let inv_t_t = Tensor::full_on([1], <T as FloatElement>::from_f64(inv_t), backend)?;
        coeus_ops::mul(teacher_logits, &inv_t_t, backend)?
    };

    // Student log-softmax (reuse `s_exp` in-place for `q`).
    let s_max = coeus_ops::max_axis(&s_u, 1, backend)?;
    let s_shifted = coeus_ops::sub(&s_u, &s_max, backend)?;
    drop(s_u);
    let mut s_exp = coeus_ops::exp(&s_shifted, backend)?;
    let s_sum = coeus_ops::sum_axis(&s_exp, 1, backend)?;
    let s_log_sum = coeus_ops::log(&s_sum, backend)?;
    let log_q = coeus_ops::sub(&s_shifted, &s_log_sum, backend)?;
    drop(s_shifted);
    coeus_ops::div_assign(&mut s_exp, &s_sum, backend)?;
    let q = s_exp;
    let log_q_safe = threshold_op(&log_q, f64::NEG_INFINITY, 0.0, backend)?;
    let log_q_for_penalty = if matches!(divergence, DivergenceKind::ForwardKl) {
        Some(log_q)
    } else {
        drop(log_q);
        None
    };

    // Teacher log-softmax (safe against individual `-inf` entries and all-`-inf` masked rows;
    // reuse `t_exp` in-place for `p`).
    let t_max_raw = coeus_ops::max_axis(&t_u, 1, backend)?;
    let t_max_safe = threshold_op(&t_max_raw, f64::NEG_INFINITY, 0.0, backend)?;
    let t_shifted = coeus_ops::sub(&t_u, &t_max_safe, backend)?;
    let mut t_exp = coeus_ops::exp(&t_shifted, backend)?;
    drop(t_shifted);
    let t_sum = coeus_ops::sum_axis(&t_exp, 1, backend)?;
    let t_sum_safe = threshold_op(&t_sum, 0.0, 1.0, backend)?;
    let t_log_sum = coeus_ops::log(&t_sum_safe, backend)?;
    let t_lse = coeus_ops::add(&t_max_safe, &t_log_sum, backend)?;
    let log_p = coeus_ops::sub(&t_u, &t_lse, backend)?;
    drop(t_u);
    coeus_ops::div_assign(&mut t_exp, &t_sum_safe, backend)?;
    let p = t_exp;

    let eps = kl_eps::<T>();
    let one_t = Tensor::full_on([1], T::ONE, backend)?;
    let zero_t = Tensor::full_on([1], T::ZERO, backend)?;
    let row_mask = if let Some(m_slice) = mask {
        if active_count < n {
            let mask_vals: Vec<T> = m_slice
                .iter()
                .map(|&flag| if flag { T::ONE } else { T::ZERO })
                .collect();
            Some(Tensor::from_slice_on([n, 1], &mask_vals, backend)?)
        } else {
            None
        }
    } else {
        None
    };

    let (row_div, grad_unit_opt) = match divergence {
        DivergenceKind::ForwardKl => {
            let log_p_nz = threshold_op(&log_p, f64::NEG_INFINITY, 0.0, backend)?;
            drop(log_p);
            let diff = coeus_ops::sub(&log_p_nz, &log_q_safe, backend)?;
            drop(log_p_nz);
            drop(log_q_safe);
            let log_q = log_q_for_penalty.expect("invariant: ForwardKl retains log_q");
            let inf_pen =
                forward_kl_neg_inf_penalty(&p, &log_q, row_mask.as_ref(), &one_t, backend)?;
            drop(log_q);
            let mut elem = coeus_ops::mul(&p, &diff, backend)?;
            drop(diff);
            coeus_ops::add_assign(&mut elem, &inf_pen, backend)?;
            drop(inf_pen);
            let rdiv = coeus_ops::sum_axis(&elem, 1, backend)?;
            drop(elem);
            let g = if requires_grad {
                let mut g = q;
                coeus_ops::sub_assign(&mut g, &p, backend)?;
                drop(p);
                Some(g)
            } else {
                drop(q);
                drop(p);
                None
            };
            (rdiv, g)
        }
        DivergenceKind::ReverseKl => {
            drop(p);
            let log_p_clamped = threshold_op(&log_p, f64::NEG_INFINITY, eps.ln(), backend)?;
            drop(log_p);
            let mut r = coeus_ops::sub(&log_q_safe, &log_p_clamped, backend)?;
            drop(log_q_safe);
            drop(log_p_clamped);
            let elem = coeus_ops::mul(&q, &r, backend)?;
            let rdiv = coeus_ops::sum_axis(&elem, 1, backend)?;
            drop(elem);
            let g = if requires_grad {
                coeus_ops::sub_assign(&mut r, &rdiv, backend)?;
                coeus_ops::mul_assign(&mut r, &q, backend)?;
                drop(q);
                Some(r)
            } else {
                drop(r);
                drop(q);
                None
            };
            (rdiv, g)
        }
        DivergenceKind::GeneralizedJsd { beta } => {
            let beta_t = Tensor::full_on([1], <T as FloatElement>::from_f64(beta), backend)?;
            let omb_t = Tensor::full_on([1], <T as FloatElement>::from_f64(1.0 - beta), backend)?;
            let bp = coeus_ops::mul(&p, &beta_t, backend)?;
            drop(p);
            let ombq = coeus_ops::mul(&q, &omb_t, backend)?;
            let m_raw = coeus_ops::add(&bp, &ombq, backend)?;
            drop(ombq);
            let m = threshold_op(&m_raw, eps, eps, backend)?;
            drop(m_raw);
            let log_m = coeus_ops::log(&m, backend)?;
            drop(m);
            let log_p_nz = threshold_op(&log_p, f64::NEG_INFINITY, 0.0, backend)?;
            drop(log_p);
            let mut term_p = coeus_ops::sub(&log_p_nz, &log_m, backend)?;
            drop(log_p_nz);
            coeus_ops::mul_assign(&mut term_p, &bp, backend)?;
            drop(bp);
            let mut w = coeus_ops::sub(&log_q_safe, &log_m, backend)?;
            drop(log_q_safe);
            drop(log_m);
            coeus_ops::mul_assign(&mut w, &omb_t, backend)?;
            let term_q = coeus_ops::mul(&q, &w, backend)?;
            let sum_terms = coeus_ops::add(&term_p, &term_q, backend)?;
            drop(term_p);
            let rdiv = coeus_ops::sum_axis(&sum_terms, 1, backend)?;
            drop(sum_terms);
            let g = if requires_grad {
                let wq = coeus_ops::sum_axis(&term_q, 1, backend)?;
                drop(term_q);
                coeus_ops::sub_assign(&mut w, &wq, backend)?;
                coeus_ops::mul_assign(&mut w, &q, backend)?;
                drop(q);
                Some(w)
            } else {
                drop(term_q);
                drop(w);
                drop(q);
                None
            };
            (rdiv, g)
        }
    };

    // Mask inactive rows and add a zero-sync poison check for all-`-inf` active teacher rows.
    // Invariant: masked rows may be all `-inf`, but must not contain `+inf`/`NaN` (which
    // would produce `0.0 * inf = NaN` when multiplied by `row_mask`).
    let (masked_row_div, masked_grad_opt, t_sum_checked) = if let Some(ref rm) = row_mask {
        let rdiv = coeus_ops::mul(&row_div, rm, backend)?;
        let g_opt = match grad_unit_opt {
            Some(g) => Some(coeus_ops::mul(&g, rm, backend)?),
            None => None,
        };
        let inv_mask = coeus_ops::sub(&one_t, rm, backend)?;
        let tsc = coeus_ops::add(&t_sum, &inv_mask, backend)?;
        (rdiv, g_opt, tsc)
    } else {
        (row_div, grad_unit_opt, t_sum)
    };

    // Relies on IEEE `log(0.0) == -inf` and `0.0 * (-inf) == NaN` to flag all-`-inf` active
    // teacher rows without stalling the GPU pipeline with a per-chunk sync.
    let t_check = coeus_ops::mul(&zero_t, &coeus_ops::log(&t_sum_checked, backend)?, backend)?;
    let total_div = coeus_ops::add(
        &coeus_ops::sum_axis(&masked_row_div, 0, backend)?,
        &coeus_ops::sum_axis(&t_check, 0, backend)?,
        backend,
    )?
    .reshape([1]);
    // Preserve `NaN` from `student_logits` that `threshold_op` would otherwise map to
    // finite defaults (valid `s_sum` values are strictly positive and finite).
    let s_nan_check = coeus_ops::mul(&zero_t, &s_sum, backend)?;
    let s_nan_sum = coeus_ops::sum_axis(&s_nan_check, 0, backend)?.reshape([1]);
    let total_div = coeus_ops::add(&total_div, &s_nan_sum, backend)?;
    let loss_tensor = coeus_ops::mul(&total_div, &loss_scale_t, backend)?;

    let Some(grad_unit) = masked_grad_opt else {
        return Var::new(loss_tensor, false);
    };

    Var::from_tracked_op(loss_tensor, true, backend, |output_grad| {
        DeferredScaleGradNode {
            output_grad,
            inputs: vec![student_logits.clone()],
            grad_unit,
            grad_scale,
            op: "distillation_kl_loss_dense",
        }
    })
}

/// Deduplicated sparse top-K host metadata built in `O(N * K)` time with no
/// `O(V)` allocation.
struct SparseTopKHostMeta<T> {
    m: usize,
    mv: usize,
    active_rows: Vec<u32>,
    flat_top_indices: Vec<u32>,
    top_row_indices: Vec<u32>,
    top_p: Vec<T>,
    top_log_p_nz: Vec<T>,
    row_p_tail: Vec<T>,
    row_log_p_tail_nz: Vec<T>,
    row_has_tail: Vec<T>,
    has_tail_any: bool,
}

fn prepare_sparse_topk_meta<T: Float + FloatElement>(
    teacher_top_ids: &[u32],
    teacher_top_logprobs: &[T],
    n: usize,
    v: usize,
    k: usize,
    mask: Option<&[bool]>,
    active_count: usize,
) -> Result<Option<SparseTopKHostMeta<T>>, coeus_core::BackendError> {
    let Some(mv) = checked_mv_u32(active_count, v) else {
        return Ok(None);
    };
    if u32::try_from(n).is_err() || u32::try_from(v).is_err() {
        return Ok(None);
    }

    let cap = active_count.checked_mul(k).unwrap_or(0);
    let mut active_rows = Vec::with_capacity(if active_count < n { active_count } else { 0 });
    let mut flat_top_indices = Vec::with_capacity(cap);
    let mut top_row_indices = Vec::with_capacity(cap);
    let mut top_p = Vec::with_capacity(cap);
    let mut top_log_p_nz = Vec::with_capacity(cap);
    let mut row_p_tail = Vec::with_capacity(active_count);
    let mut row_log_p_tail_nz = Vec::with_capacity(active_count);
    let mut row_has_tail = Vec::with_capacity(active_count);
    let mut has_tail_any = false;

    let mut dedup: HashMap<u32, usize> = HashMap::with_capacity(k);
    let mut entries: Vec<(u32, f64)> = Vec::with_capacity(k);
    let mut active_r = 0usize;

    for row in 0..n {
        if mask.is_some_and(|m| !m[row]) {
            continue;
        }
        let k_base = row * k;
        dedup.clear();
        entries.clear();
        let mut p_top_sum = 0.0_f64;

        for j in 0..k {
            let raw_id = teacher_top_ids[k_base + j];
            let id = raw_id as usize;
            if id >= v {
                return Err(coeus_core::BackendError::IndexOutOfRange {
                    operation: "distillation_kl_loss_sparse_topk",
                    position: k_base + j,
                    index: id,
                    bound: v,
                });
            }
            let lp = <T as NumericElement>::to_f64(teacher_top_logprobs[k_base + j]);
            if lp.is_nan() || lp == f64::INFINITY || lp > LOGPROB_ROUNDING_TOL {
                return Err(coeus_core::BackendError::Storage {
                    operation: "distillation_kl_loss_sparse_topk",
                    reason: format!(
                        "teacher_top_logprobs[{pos}] must be <= 0 or -inf, got {lp}",
                        pos = k_base + j
                    ),
                });
            }
            let prob = if lp == f64::NEG_INFINITY {
                0.0
            } else {
                lp.min(0.0).exp()
            };
            p_top_sum += prob;
            if let Some(&idx) = dedup.get(&raw_id) {
                entries[idx].1 += prob;
            } else {
                dedup.insert(raw_id, entries.len());
                entries.push((raw_id, prob));
            }
        }

        let norm_factor = if p_top_sum > 1.0 {
            1.0 / p_top_sum
        } else {
            1.0
        };
        let row_offset = active_r * v;
        if active_count < n {
            active_rows.push(row as u32);
        }
        for &(raw_id, p_raw) in &entries {
            let p_c = (p_raw * norm_factor).max(0.0);
            let lp_nz = if p_c > 0.0 { p_c.ln() } else { 0.0 };
            flat_top_indices.push((row_offset + raw_id as usize) as u32);
            top_row_indices.push(active_r as u32);
            top_p.push(<T as FloatElement>::from_f64(p_c));
            top_log_p_nz.push(<T as FloatElement>::from_f64(lp_nz));
        }

        let has_tail = entries.len() < v;
        has_tail_any |= has_tail;
        let p_tail = if has_tail {
            (1.0 - p_top_sum * norm_factor).max(0.0)
        } else {
            0.0
        };
        let lp_tail_nz = if has_tail && p_tail > 0.0 {
            p_tail.ln()
        } else {
            0.0
        };
        row_p_tail.push(<T as FloatElement>::from_f64(p_tail));
        row_log_p_tail_nz.push(<T as FloatElement>::from_f64(lp_tail_nz));
        row_has_tail.push(if has_tail { T::ONE } else { T::ZERO });
        active_r += 1;
    }

    Ok(Some(SparseTopKHostMeta {
        m: active_count,
        mv,
        active_rows,
        flat_top_indices,
        top_row_indices,
        top_p,
        top_log_p_nz,
        row_p_tail,
        row_log_p_tail_nz,
        row_has_tail,
        has_tail_any,
    }))
}

/// Device-resident sparse top-K distillation loss using `EmbeddingOps` flat
/// gather/scatter-add over `[M * V, 1]` and cancellation-free masked log-sum-exp
/// for the residual tail bucket.
///
/// Returns `Ok(None)` if `M * V` or `N`/`V` overflows `u32`, signalling the
/// caller to fall back to the host path.
#[allow(clippy::too_many_arguments)]
pub(super) fn distillation_kl_loss_sparse_topk_device<T, B>(
    student_logits: &Var<T, B>,
    teacher_top_ids: &[u32],
    teacher_top_logprobs: &[T],
    n: usize,
    v: usize,
    k: usize,
    temperature: f64,
    divergence: DivergenceKind,
    mask: Option<&[bool]>,
    active_count: usize,
    requires_grad: bool,
    backend: &B,
) -> Result<Option<Var<T, B>>, B::Error>
where
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + coeus_ops::EmbeddingOps<T> + Default,
{
    let Some(meta) = prepare_sparse_topk_meta(
        teacher_top_ids,
        teacher_top_logprobs,
        n,
        v,
        k,
        mask,
        active_count,
    )?
    else {
        return Ok(None);
    };

    let m = meta.m;
    let mv = meta.mv;
    let e = meta.flat_top_indices.len();
    let inv_t = 1.0 / temperature;
    let temp_sq = temperature * temperature;
    let inv_active = 1.0 / <f64 as FloatElement>::from_count(m);
    let grad_scale = <T as FloatElement>::from_f64(temperature * inv_active);
    let loss_scale_t = Tensor::full_on(
        [1],
        <T as FloatElement>::from_f64(temp_sq * inv_active),
        backend,
    )?;

    let compact = ensure_compact_contiguous_device(&student_logits.tensor, backend)?;
    let (active_logits, rows_opt) = if m < n {
        let (g, rows_t) = gather_active_rows(&compact, n, v, &meta.active_rows, backend)?;
        drop(compact);
        (g, Some(rows_t))
    } else {
        (compact, None)
    };

    let s_u = if (temperature - 1.0).abs() == 0.0 {
        active_logits
    } else {
        let inv_t_t = Tensor::full_on([1], <T as FloatElement>::from_f64(inv_t), backend)?;
        let scaled = coeus_ops::mul(&active_logits, &inv_t_t, backend)?;
        drop(active_logits);
        scaled
    };

    // Full student log-softmax over [M, V] (reuse `s_exp` for `q` only when needed).
    let s_max = coeus_ops::max_axis(&s_u, 1, backend)?;
    let s_shifted = coeus_ops::sub(&s_u, &s_max, backend)?;
    drop(s_u);
    let mut s_exp = coeus_ops::exp(&s_shifted, backend)?;
    let s_sum = coeus_ops::sum_axis(&s_exp, 1, backend)?;
    let s_log_sum = coeus_ops::log(&s_sum, backend)?;
    let log_q = coeus_ops::sub(&s_shifted, &s_log_sum, backend)?;
    drop(s_shifted);
    let q_opt = if requires_grad {
        coeus_ops::div_assign(&mut s_exp, &s_sum, backend)?;
        Some(s_exp)
    } else {
        drop(s_exp);
        None
    };

    // Upload deduplicated O(M*K) sparse metadata.
    let flat_idx_t = Tensor::from_slice_on([e], &meta.flat_top_indices, backend)?;
    let row_idx_t = Tensor::from_slice_on([e], &meta.top_row_indices, backend)?;
    let p_top = Tensor::from_slice_on([e], &meta.top_p, backend)?;
    let log_p_top_nz = Tensor::from_slice_on([e], &meta.top_log_p_nz, backend)?;
    let one_t = Tensor::full_on([1], T::ONE, backend)?;

    // Gather log_q at unique top-K positions.
    let log_q_top_buf =
        backend.embedding_gather_storage(log_q.storage(), mv, 1, flat_idx_t.storage(), e)?;
    let log_q_top = tensor_from_buf(log_q_top_buf, [e]);
    let q_top = coeus_ops::exp(&log_q_top, backend)?;
    let log_q_top_safe = threshold_op(&log_q_top, f64::NEG_INFINITY, 0.0, backend)?;

    // Cancellation-free masked log-sum-exp for the residual tail bucket.
    let retain_t_exp_tail = matches!(divergence, DivergenceKind::ForwardKl) && requires_grad;
    let tail_state = if meta.has_tail_any {
        let p_tail = Tensor::from_slice_on([m, 1], &meta.row_p_tail, backend)?;
        let log_p_tail_nz = Tensor::from_slice_on([m, 1], &meta.row_log_p_tail_nz, backend)?;
        let has_tail_mask = Tensor::from_slice_on([m, 1], &meta.row_has_tail, backend)?;

        let ones_e = Tensor::full_on([e], T::ONE, backend)?;
        let is_top_buf = backend.embedding_scatter_add_storage(
            mv,
            1,
            flat_idx_t.storage(),
            e,
            ones_e.storage(),
            None,
        )?;
        let mut is_top = tensor_from_buf(is_top_buf, [m, v]);
        let is_tail = coeus_ops::sub(&one_t, &is_top, backend)?;

        // Add finite negative penalty on top-K entries so `0 * (-inf) = NaN` and
        // `exp(log_q_top - t_max) = +inf` can never occur.
        let neg_huge = -(<T as NumericElement>::to_f64(T::MAX) * 0.25).min(1e30);
        let neg_huge_t = Tensor::full_on([1], <T as FloatElement>::from_f64(neg_huge), backend)?;
        coeus_ops::mul_assign(&mut is_top, &neg_huge_t, backend)?;
        let mut log_q_tail_masked = is_top;
        coeus_ops::add_assign(&mut log_q_tail_masked, &log_q, backend)?;
        drop(log_q);

        let t_max = coeus_ops::max_axis(&log_q_tail_masked, 1, backend)?;
        let t_max_safe = threshold_op(&t_max, f64::NEG_INFINITY, 0.0, backend)?;
        let mut t_exp_tail = log_q_tail_masked;
        coeus_ops::sub_assign(&mut t_exp_tail, &t_max_safe, backend)?;
        coeus_ops::exp_assign(&mut t_exp_tail, backend)?;
        coeus_ops::mul_assign(&mut t_exp_tail, &is_tail, backend)?;
        drop(is_tail);
        let t_sum = coeus_ops::sum_axis(&t_exp_tail, 1, backend)?;
        let t_exp_tail_opt = if retain_t_exp_tail {
            Some(t_exp_tail)
        } else {
            drop(t_exp_tail);
            None
        };
        let t_sum_pos = gt_indicator_op(&t_sum, 0.0, backend)?;
        let tail_active = coeus_ops::mul(&has_tail_mask, &t_sum_pos, backend)?;
        let t_sum_safe = threshold_op(&t_sum, 0.0, 1.0, backend)?;
        let log_q_tail_raw =
            coeus_ops::add(&t_max_safe, &coeus_ops::log(&t_sum_safe, backend)?, backend)?;
        let log_q_tail_safe = coeus_ops::mul(&log_q_tail_raw, &tail_active, backend)?;
        let q_tail = coeus_ops::mul(
            &coeus_ops::exp(&log_q_tail_safe, backend)?,
            &tail_active,
            backend,
        )?;
        Some((
            p_tail,
            log_p_tail_nz,
            has_tail_mask,
            tail_active,
            t_exp_tail_opt,
            t_sum_safe,
            log_q_tail_safe,
            q_tail,
        ))
    } else {
        drop(log_q);
        None
    };

    let eps = kl_eps::<T>();
    let zero_t = Tensor::full_on([1], T::ZERO, backend)?;
    let (total_div, grad_unit_opt) = match divergence {
        DivergenceKind::ForwardKl => {
            let top_diff = coeus_ops::sub(&log_p_top_nz, &log_q_top_safe, backend)?;
            let inf_pen = forward_kl_neg_inf_penalty(&p_top, &log_q_top, None, &one_t, backend)?;
            let top_elem = coeus_ops::add(
                &coeus_ops::mul(&p_top, &top_diff, backend)?,
                &inf_pen,
                backend,
            )?;
            let sum_top = coeus_ops::sum_axis(&top_elem, 0, backend)?.reshape([1]);

            let div = if let Some((
                ref p_tail,
                ref log_p_tail_nz,
                _,
                ref tail_active,
                _,
                _,
                ref log_q_tail_safe,
                _,
            )) = tail_state
            {
                let tail_diff = coeus_ops::sub(log_p_tail_nz, log_q_tail_safe, backend)?;
                let tail_div = coeus_ops::mul(
                    &coeus_ops::mul(p_tail, tail_active, backend)?,
                    &tail_diff,
                    backend,
                )?;
                let sum_tail = coeus_ops::sum_axis(&tail_div, 0, backend)?.reshape([1]);
                coeus_ops::add(&sum_top, &sum_tail, backend)?
            } else {
                sum_top
            };

            let g = if requires_grad {
                // Non-dividing exact gradient: `q - (p_top_dense + tail_share)`.
                let p_top_dense_buf = backend.embedding_scatter_add_storage(
                    mv,
                    1,
                    flat_idx_t.storage(),
                    e,
                    p_top.storage(),
                    None,
                )?;
                let mut p_dense = tensor_from_buf(p_top_dense_buf, [m, v]);
                if let Some((p_tail, _, _, tail_active, t_exp_tail_opt, t_sum_safe, _, _)) =
                    tail_state
                {
                    let mut tail_share = t_exp_tail_opt
                        .expect("invariant: ForwardKl with requires_grad retains t_exp_tail");
                    coeus_ops::div_assign(&mut tail_share, &t_sum_safe, backend)?;
                    let tail_weight = coeus_ops::mul(&p_tail, &tail_active, backend)?;
                    coeus_ops::mul_assign(&mut tail_share, &tail_weight, backend)?;
                    coeus_ops::add_assign(&mut p_dense, &tail_share, backend)?;
                    drop(tail_share);
                }
                let mut g = q_opt.expect("invariant: requires_grad computes q");
                coeus_ops::sub_assign(&mut g, &p_dense, backend)?;
                drop(p_dense);
                Some(g)
            } else {
                None
            };
            (div, g)
        }
        DivergenceKind::ReverseKl => {
            let p_top_eps = threshold_op(&p_top, eps, eps, backend)?;
            let ratio_log_top = coeus_ops::sub(
                &log_q_top_safe,
                &coeus_ops::log(&p_top_eps, backend)?,
                backend,
            )?;
            let div_top_e = coeus_ops::mul(&q_top, &ratio_log_top, backend)?;
            let sum_div_top = coeus_ops::sum_axis(&div_top_e, 0, backend)?.reshape([1]);
            let a_top = coeus_ops::add(&ratio_log_top, &one_t, backend)?;

            let (div, a_tail, a_bar_tail) = if let Some((
                ref p_tail,
                _,
                _,
                ref tail_active,
                _,
                _,
                ref log_q_tail_safe,
                ref q_tail,
            )) = tail_state
            {
                let p_tail_eps = threshold_op(p_tail, eps, eps, backend)?;
                let ratio_log_tail = coeus_ops::sub(
                    log_q_tail_safe,
                    &coeus_ops::log(&p_tail_eps, backend)?,
                    backend,
                )?;
                let div_tail = coeus_ops::mul(q_tail, &ratio_log_tail, backend)?;
                let sum_div_tail = coeus_ops::sum_axis(&div_tail, 0, backend)?.reshape([1]);
                let a_t = coeus_ops::mul(
                    &coeus_ops::add(&ratio_log_tail, &one_t, backend)?,
                    tail_active,
                    backend,
                )?;
                let ab_t = coeus_ops::mul(q_tail, &a_t, backend)?;
                (
                    coeus_ops::add(&sum_div_top, &sum_div_tail, backend)?,
                    Some(a_t),
                    Some(ab_t),
                )
            } else {
                (sum_div_top, None, None)
            };

            let g = if requires_grad {
                let qa_top = coeus_ops::mul(&q_top, &a_top, backend)?;
                let a_bar_top_buf = backend.embedding_scatter_add_storage(
                    m,
                    1,
                    row_idx_t.storage(),
                    e,
                    qa_top.storage(),
                    None,
                )?;
                let a_bar_top = tensor_from_buf(a_bar_top_buf, [m, 1]);
                let a_bar = match a_bar_tail {
                    Some(ref abt) => coeus_ops::add(&a_bar_top, abt, backend)?,
                    None => a_bar_top,
                };
                let (base_coeff, delta_a) = if let Some(ref a_t) = a_tail {
                    let a_tail_at_top_buf = backend.embedding_gather_storage(
                        a_t.storage(),
                        m,
                        1,
                        row_idx_t.storage(),
                        e,
                    )?;
                    let a_tail_at_top = tensor_from_buf(a_tail_at_top_buf, [e]);
                    let da = coeus_ops::sub(&a_top, &a_tail_at_top, backend)?;
                    (coeus_ops::sub(a_t, &a_bar, backend)?, da)
                } else {
                    (coeus_ops::neg(&a_bar, backend)?, a_top)
                };
                let delta_dense_buf = backend.embedding_scatter_add_storage(
                    mv,
                    1,
                    flat_idx_t.storage(),
                    e,
                    delta_a.storage(),
                    None,
                )?;
                let mut coeff = tensor_from_buf(delta_dense_buf, [m, v]);
                coeus_ops::add_assign(&mut coeff, &base_coeff, backend)?;
                let q = q_opt.expect("invariant: requires_grad computes q");
                coeus_ops::mul_assign(&mut coeff, &q, backend)?;
                drop(q);
                Some(coeff)
            } else {
                None
            };
            (div, g)
        }
        DivergenceKind::GeneralizedJsd { beta } => {
            let beta_t = Tensor::full_on([1], <T as FloatElement>::from_f64(beta), backend)?;
            let omb_t = Tensor::full_on([1], <T as FloatElement>::from_f64(1.0 - beta), backend)?;
            let bp_top = coeus_ops::mul(&p_top, &beta_t, backend)?;
            let ombq_top = coeus_ops::mul(&q_top, &omb_t, backend)?;
            let m_top = threshold_op(
                &coeus_ops::add(&bp_top, &ombq_top, backend)?,
                0.0,
                1.0,
                backend,
            )?;
            let log_m_top = coeus_ops::log(&m_top, backend)?;
            let term_p_top = coeus_ops::mul(
                &bp_top,
                &coeus_ops::sub(&log_p_top_nz, &log_m_top, backend)?,
                backend,
            )?;
            let a_top = coeus_ops::mul(
                &coeus_ops::sub(&log_q_top_safe, &log_m_top, backend)?,
                &omb_t,
                backend,
            )?;
            let term_q_top = coeus_ops::mul(&q_top, &a_top, backend)?;
            let sum_div_top = coeus_ops::sum_axis(
                &coeus_ops::add(&term_p_top, &term_q_top, backend)?,
                0,
                backend,
            )?
            .reshape([1]);

            let (div, a_tail, a_bar_tail) = if let Some((
                ref p_tail,
                ref log_p_tail_nz,
                ref has_tail_mask,
                ref tail_active,
                _,
                _,
                ref log_q_tail_safe,
                ref q_tail,
            )) = tail_state
            {
                let bp_tail = coeus_ops::mul(
                    &coeus_ops::mul(p_tail, has_tail_mask, backend)?,
                    &beta_t,
                    backend,
                )?;
                let ombq_tail = coeus_ops::mul(q_tail, &omb_t, backend)?;
                let m_tail = threshold_op(
                    &coeus_ops::add(&bp_tail, &ombq_tail, backend)?,
                    0.0,
                    1.0,
                    backend,
                )?;
                let log_m_tail = coeus_ops::log(&m_tail, backend)?;
                let term_p_tail = coeus_ops::mul(
                    &bp_tail,
                    &coeus_ops::sub(log_p_tail_nz, &log_m_tail, backend)?,
                    backend,
                )?;
                let a_t = coeus_ops::mul(
                    &coeus_ops::mul(
                        &coeus_ops::sub(log_q_tail_safe, &log_m_tail, backend)?,
                        &omb_t,
                        backend,
                    )?,
                    tail_active,
                    backend,
                )?;
                let term_q_tail = coeus_ops::mul(q_tail, &a_t, backend)?;
                let sum_div_tail = coeus_ops::sum_axis(
                    &coeus_ops::add(&term_p_tail, &term_q_tail, backend)?,
                    0,
                    backend,
                )?
                .reshape([1]);
                (
                    coeus_ops::add(&sum_div_top, &sum_div_tail, backend)?,
                    Some(a_t),
                    Some(term_q_tail),
                )
            } else {
                (sum_div_top, None, None)
            };

            let g = if requires_grad {
                let a_bar_top_buf = backend.embedding_scatter_add_storage(
                    m,
                    1,
                    row_idx_t.storage(),
                    e,
                    term_q_top.storage(),
                    None,
                )?;
                let a_bar_top = tensor_from_buf(a_bar_top_buf, [m, 1]);
                let a_bar = match a_bar_tail {
                    Some(ref abt) => coeus_ops::add(&a_bar_top, abt, backend)?,
                    None => a_bar_top,
                };
                let (base_coeff, delta_a) = if let Some(ref a_t) = a_tail {
                    let a_tail_at_top_buf = backend.embedding_gather_storage(
                        a_t.storage(),
                        m,
                        1,
                        row_idx_t.storage(),
                        e,
                    )?;
                    let a_tail_at_top = tensor_from_buf(a_tail_at_top_buf, [e]);
                    let da = coeus_ops::sub(&a_top, &a_tail_at_top, backend)?;
                    (coeus_ops::sub(a_t, &a_bar, backend)?, da)
                } else {
                    (coeus_ops::neg(&a_bar, backend)?, a_top)
                };
                let delta_dense_buf = backend.embedding_scatter_add_storage(
                    mv,
                    1,
                    flat_idx_t.storage(),
                    e,
                    delta_a.storage(),
                    None,
                )?;
                let mut coeff = tensor_from_buf(delta_dense_buf, [m, v]);
                coeus_ops::add_assign(&mut coeff, &base_coeff, backend)?;
                let q = q_opt.expect("invariant: requires_grad computes q");
                coeus_ops::mul_assign(&mut coeff, &q, backend)?;
                drop(q);
                Some(coeff)
            } else {
                None
            };
            (div, g)
        }
    };

    // Preserve `NaN` from `student_logits` that `threshold_op` would otherwise map to
    // finite defaults (valid `s_sum` values are strictly positive and finite).
    let s_nan_check = coeus_ops::mul(&zero_t, &s_sum, backend)?;
    let s_nan_sum = coeus_ops::sum_axis(&s_nan_check, 0, backend)?.reshape([1]);
    let total_div = coeus_ops::add(&total_div, &s_nan_sum, backend)?;
    let loss_tensor = coeus_ops::mul(&total_div, &loss_scale_t, backend)?;
    let Some(grad_unit) = grad_unit_opt else {
        return Var::new(loss_tensor, false).map(Some);
    };

    let out = if let Some(rows_t) = rows_opt {
        Var::from_tracked_op(loss_tensor, true, backend, |output_grad| {
            DeferredScaleScatterGradNode {
                output_grad,
                inputs: vec![student_logits.clone()],
                grad_unit_active: grad_unit,
                active_rows: rows_t,
                n,
                v,
                grad_scale,
                op: "distillation_kl_loss_sparse_topk",
            }
        })?
    } else {
        Var::from_tracked_op(loss_tensor, true, backend, |output_grad| {
            DeferredScaleGradNode {
                output_grad,
                inputs: vec![student_logits.clone()],
                grad_unit,
                grad_scale,
                op: "distillation_kl_loss_sparse_topk",
            }
        })?
    };
    Ok(Some(out))
}
