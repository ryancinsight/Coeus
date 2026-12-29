//! Masked cross-entropy and knowledge-distillation divergence losses
//! (dense and sparse top-K Forward KL, Reverse KL, and Generalized JSD).

#[path = "distill_device.rs"]
pub(in crate::ops::nn::loss) mod distill_device;

use crate::grad_buffer::GradBuffer;
use crate::node::BackwardNode;
use crate::var::Var;
use coeus_core::{Float, FloatElement, NumericElement, Scalar, Storage};
use coeus_tensor::Tensor;
use std::sync::Arc;

/// Divergence objective used for logit-level knowledge distillation.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum DivergenceKind {
    /// Forward KL divergence `KL(p_teacher || p_student)` (mean-seeking, standard Hinton KD).
    #[default]
    ForwardKl,
    /// Reverse KL divergence `KL(p_student || p_teacher)` (mode-seeking, MiniLLM / GKD).
    ReverseKl,
    /// Generalized Jensen-Shannon Divergence with mixing weight `beta in (0, 1)`.
    ///
    /// `m = beta * p_teacher + (1 - beta) * p_student`
    /// `JSD_beta = beta * KL(p_teacher || m) + (1 - beta) * KL(p_student || m)`
    GeneralizedJsd {
        /// Teacher mixing weight (`0.5` gives symmetric JSD).
        beta: f64,
    },
}

struct MaskedCrossEntropyNode<T: Scalar, B: coeus_ops::BackendOps<T> + Default> {
    output_grad: Arc<GradBuffer<T, B>>,
    inputs: Vec<Var<T, B>>,
    logit_grad_unit: Tensor<T, B>,
}

impl<T: Float + FloatElement, B: coeus_ops::BackendOps<T> + Default> BackwardNode<T, B>
    for MaskedCrossEntropyNode<T, B>
{
    fn op_name(&self) -> &'static str {
        "masked_cross_entropy_loss"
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
            let scaled = coeus_ops::mul(&self.logit_grad_unit, grad_out, &backend)?;
            coeus_ops::add_assign(g.write(), &scaled, &backend)?;
        }
        Ok(())
    }
}

/// Assistant-token-masked cross-entropy loss over `[N, V]` logits.
///
/// Rows where `targets[i] == ignore_index` contribute `0` to both loss and
/// gradient. The loss is averaged over the count of active (non-ignored) rows
/// rather than `N`. Returns `0` when all rows are ignored.
///
/// # Errors
///
/// Returns a typed backend error if `logits` is not rank-2, `targets.len() != N`,
/// any active target is `>= V`, or a backend operation fails.
pub fn masked_cross_entropy_loss<T, B>(
    logits: &Var<T, B>,
    targets: &[usize],
    ignore_index: usize,
) -> Result<Var<T, B>, B::Error>
where
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + coeus_ops::EmbeddingOps<T> + Default,
{
    masked_cross_entropy_loss_impl(logits, targets, ignore_index, false)
}

#[doc(hidden)]
pub fn masked_cross_entropy_loss_device<T, B>(
    logits: &Var<T, B>,
    targets: &[usize],
    ignore_index: usize,
) -> Result<Var<T, B>, B::Error>
where
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + coeus_ops::EmbeddingOps<T> + Default,
{
    masked_cross_entropy_loss_impl(logits, targets, ignore_index, true)
}

#[doc(hidden)]
#[inline]
pub fn kl_eps_for_test<T: Float>() -> f64 {
    distill_device::kl_eps::<T>()
}

fn masked_cross_entropy_loss_impl<T, B>(
    logits: &Var<T, B>,
    targets: &[usize],
    ignore_index: usize,
    force_device: bool,
) -> Result<Var<T, B>, B::Error>
where
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + coeus_ops::EmbeddingOps<T> + Default,
{
    let shape = logits.tensor.shape();
    if shape.len() != 2 {
        return Err(coeus_core::BackendError::UnsupportedRank {
            operation: "masked_cross_entropy_loss",
            rank: shape.len(),
            max_rank: 2,
        }
        .into());
    }
    let n = shape[0];
    let v = shape[1];
    if targets.len() != n {
        return Err(coeus_core::BackendError::ShapeMismatch {
            operation: "masked_cross_entropy_loss",
            lhs: vec![targets.len()],
            rhs: vec![n],
        }
        .into());
    }
    for (pos, &t) in targets.iter().enumerate() {
        if t != ignore_index && t >= v {
            return Err(coeus_core::BackendError::IndexOutOfRange {
                operation: "masked_cross_entropy_target",
                position: pos,
                index: t,
                bound: v,
            }
            .into());
        }
    }

    let backend = B::default();
    let active_count = targets.iter().filter(|&&t| t != ignore_index).count();
    let requires_grad = crate::grad_mode::should_track_var(logits);
    if active_count == 0 {
        let zero_loss = Tensor::zeros_on([1], &backend)?;
        return Var::new(zero_loss, false);
    }

    if force_device || logits.tensor.storage().try_as_slice().is_none() {
        if let Some(out) = distill_device::masked_cross_entropy_device(
            logits,
            targets,
            ignore_index,
            n,
            v,
            requires_grad,
            &backend,
        )? {
            return Ok(out);
        }
    }

    let host_logits = logits.tensor.host_cow_on(&backend)?;
    let mut grad_data = if requires_grad {
        vec![T::ZERO; n * v]
    } else {
        Vec::new()
    };
    let inv_active = 1.0 / <f64 as FloatElement>::from_count(active_count);
    let mut total_loss = 0.0_f64;

    for (row, &target) in targets.iter().enumerate() {
        if target == ignore_index {
            continue;
        }
        let base = row * v;
        let mut max_val = f64::NEG_INFINITY;
        for c in 0..v {
            let x = <T as NumericElement>::to_f64(host_logits[base + c]);
            if x > max_val {
                max_val = x;
            }
        }
        let mut sum_exp = 0.0_f64;
        for c in 0..v {
            sum_exp += (<T as NumericElement>::to_f64(host_logits[base + c]) - max_val).exp();
        }
        let log_sum_exp = max_val + sum_exp.ln();
        let target_logit = <T as NumericElement>::to_f64(host_logits[base + target]);
        total_loss += log_sum_exp - target_logit;

        if requires_grad {
            for c in 0..v {
                let p = (<T as NumericElement>::to_f64(host_logits[base + c]) - log_sum_exp).exp();
                let indicator = if c == target { 1.0 } else { 0.0 };
                grad_data[base + c] = <T as FloatElement>::from_f64((p - indicator) * inv_active);
            }
        }
    }

    let loss_scalar = <T as FloatElement>::from_f64(total_loss * inv_active);
    let loss_tensor = Tensor::full_on([1], loss_scalar, &backend)?;
    if !requires_grad {
        return Var::new(loss_tensor, false);
    }

    let logit_grad_unit = Tensor::from_slice_on([n, v], &grad_data, &backend)?;
    Var::from_tracked_op(loss_tensor, true, &backend, |output_grad| {
        MaskedCrossEntropyNode {
            output_grad,
            inputs: vec![logits.clone()],
            logit_grad_unit,
        }
    })
}

struct DistillationLossNode<T: Scalar, B: coeus_ops::BackendOps<T> + Default> {
    output_grad: Arc<GradBuffer<T, B>>,
    inputs: Vec<Var<T, B>>,
    student_grad_unit: Tensor<T, B>,
    op: &'static str,
}

impl<T: Float + FloatElement, B: coeus_ops::BackendOps<T> + Default> BackwardNode<T, B>
    for DistillationLossNode<T, B>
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
            let scaled = coeus_ops::mul(&self.student_grad_unit, grad_out, &backend)?;
            coeus_ops::add_assign(g.write(), &scaled, &backend)?;
        }
        Ok(())
    }
}

/// Temperature-scaled `batchmean` knowledge-distillation divergence over dense
/// `[N, V]` student and teacher logits.
///
/// The teacher tensor is treated as a fixed target (detached). Output is already
/// scaled by `temperature * temperature` and averaged over active (unmasked) rows.
///
/// # Errors
///
/// Returns a typed backend error for invalid ranks, shape mismatches,
/// non-positive temperature, invalid JSD `beta`, or backend failures.
pub fn distillation_kl_loss_dense<T, B>(
    student_logits: &Var<T, B>,
    teacher_logits: &Tensor<T, B>,
    temperature: f64,
    divergence: DivergenceKind,
    mask: Option<&[bool]>,
) -> Result<Var<T, B>, B::Error>
where
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + Default,
{
    distillation_kl_loss_dense_impl(
        student_logits,
        teacher_logits,
        temperature,
        divergence,
        mask,
        false,
    )
}

#[doc(hidden)]
pub fn distillation_kl_loss_dense_device<T, B>(
    student_logits: &Var<T, B>,
    teacher_logits: &Tensor<T, B>,
    temperature: f64,
    divergence: DivergenceKind,
    mask: Option<&[bool]>,
) -> Result<Var<T, B>, B::Error>
where
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + Default,
{
    distillation_kl_loss_dense_impl(
        student_logits,
        teacher_logits,
        temperature,
        divergence,
        mask,
        true,
    )
}

fn distillation_kl_loss_dense_impl<T, B>(
    student_logits: &Var<T, B>,
    teacher_logits: &Tensor<T, B>,
    temperature: f64,
    divergence: DivergenceKind,
    mask: Option<&[bool]>,
    force_device: bool,
) -> Result<Var<T, B>, B::Error>
where
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + Default,
{
    let s_shape = student_logits.tensor.shape();
    let t_shape = teacher_logits.shape();
    if s_shape.len() != 2 || t_shape.len() != 2 {
        return Err(coeus_core::BackendError::UnsupportedRank {
            operation: "distillation_kl_loss_dense",
            rank: s_shape.len().max(t_shape.len()),
            max_rank: 2,
        }
        .into());
    }
    if s_shape != t_shape {
        return Err(coeus_core::BackendError::ShapeMismatch {
            operation: "distillation_kl_loss_dense",
            lhs: s_shape.to_vec(),
            rhs: t_shape.to_vec(),
        }
        .into());
    }
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(coeus_core::BackendError::Storage {
            operation: "distillation_kl_loss_dense",
            reason: format!("temperature must be finite and > 0, got {temperature}"),
        }
        .into());
    }
    if let DivergenceKind::GeneralizedJsd { beta } = divergence {
        if !beta.is_finite() || beta <= 0.0 || beta >= 1.0 {
            return Err(coeus_core::BackendError::Storage {
                operation: "distillation_kl_loss_dense",
                reason: format!("JSD beta must be in (0, 1), got {beta}"),
            }
            .into());
        }
    }

    let n = s_shape[0];
    let v = s_shape[1];
    if let Some(m) = mask {
        if m.len() != n {
            return Err(coeus_core::BackendError::ShapeMismatch {
                operation: "distillation_kl_loss_dense",
                lhs: vec![m.len()],
                rhs: vec![n],
            }
            .into());
        }
    }

    let active_count = mask.map_or(n, |m| m.iter().filter(|&&flag| flag).count());
    let backend = B::default();
    let requires_grad = crate::grad_mode::should_track_var(student_logits);
    if active_count == 0 {
        return Var::new(Tensor::zeros_on([1], &backend)?, false);
    }

    let inv_t = 1.0 / temperature;
    if !inv_t.is_finite() {
        return Err(coeus_core::BackendError::Storage {
            operation: "distillation_kl_loss_dense",
            reason: format!("temperature {temperature} is too small (1/T overflows)"),
        }
        .into());
    }

    if force_device
        || student_logits.tensor.storage().try_as_slice().is_none()
        || teacher_logits.storage().try_as_slice().is_none()
    {
        return distill_device::distillation_kl_loss_dense_device(
            student_logits,
            teacher_logits,
            temperature,
            divergence,
            mask,
            active_count,
            requires_grad,
            &backend,
        );
    }

    let s_host = student_logits.tensor.host_cow_on(&backend)?;
    let t_host = teacher_logits.host_cow_on(&backend)?;

    let temp_sq = temperature * temperature;
    let inv_active = 1.0 / <f64 as FloatElement>::from_count(active_count);
    let grad_scale = temperature * inv_active; // (T^2 / N_active) * (1 / T)
    const EPS: f64 = 1e-12;

    let mut total_div = 0.0_f64;
    let mut grad_data = if requires_grad {
        vec![T::ZERO; n * v]
    } else {
        Vec::new()
    };

    let mut log_q = vec![0.0_f64; v];
    let mut q = vec![0.0_f64; v];
    let mut log_p = vec![0.0_f64; v];
    let mut p = vec![0.0_f64; v];

    for row in 0..n {
        if mask.is_some_and(|m| !m[row]) {
            continue;
        }
        let base = row * v;

        // Compute log-softmax for student and teacher at temperature T.
        let mut s_max = f64::NEG_INFINITY;
        let mut t_max = f64::NEG_INFINITY;
        for c in 0..v {
            let su = <T as NumericElement>::to_f64(s_host[base + c]) * inv_t;
            let tu = <T as NumericElement>::to_f64(t_host[base + c]) * inv_t;
            if su > s_max {
                s_max = su;
            }
            if tu > t_max {
                t_max = tu;
            }
        }
        let mut s_sum = 0.0_f64;
        let mut t_sum = 0.0_f64;
        for c in 0..v {
            let su = <T as NumericElement>::to_f64(s_host[base + c]) * inv_t;
            let tu = <T as NumericElement>::to_f64(t_host[base + c]) * inv_t;
            s_sum += (su - s_max).exp();
            t_sum += (tu - t_max).exp();
        }
        let s_lse = s_max + s_sum.ln();
        let t_lse = t_max + t_sum.ln();
        if !t_lse.is_finite() {
            return Err(coeus_core::BackendError::Storage {
                operation: "distillation_kl_loss_dense",
                reason: format!("teacher logits row {row} are all -inf or non-finite"),
            }
            .into());
        }
        for c in 0..v {
            let su = <T as NumericElement>::to_f64(s_host[base + c]) * inv_t;
            let tu = <T as NumericElement>::to_f64(t_host[base + c]) * inv_t;
            log_q[c] = su - s_lse;
            q[c] = log_q[c].exp();
            log_p[c] = tu - t_lse;
            p[c] = log_p[c].exp();
        }

        match divergence {
            DivergenceKind::ForwardKl => {
                for c in 0..v {
                    if p[c] > 0.0 {
                        total_div += p[c] * (log_p[c] - log_q[c]);
                    }
                    if requires_grad {
                        grad_data[base + c] =
                            <T as FloatElement>::from_f64((q[c] - p[c]) * grad_scale);
                    }
                }
            }
            DivergenceKind::ReverseKl => {
                let mut row_kl = 0.0_f64;
                let log_eps = EPS.ln();
                for c in 0..v {
                    if q[c] > 0.0 {
                        let lp = if log_p[c].is_finite() {
                            log_p[c]
                        } else {
                            log_eps
                        };
                        let r = log_q[c] - lp;
                        row_kl += q[c] * r;
                    }
                }
                total_div += row_kl;
                if requires_grad {
                    for c in 0..v {
                        if q[c] > 0.0 {
                            let lp = if log_p[c].is_finite() {
                                log_p[c]
                            } else {
                                log_eps
                            };
                            let r = log_q[c] - lp;
                            grad_data[base + c] =
                                <T as FloatElement>::from_f64(q[c] * (r - row_kl) * grad_scale);
                        }
                    }
                }
            }
            DivergenceKind::GeneralizedJsd { beta } => {
                let one_minus_beta = 1.0 - beta;
                let mut weighted_q = 0.0_f64;
                for c in 0..v {
                    let m = (beta * p[c] + one_minus_beta * q[c]).max(EPS);
                    let log_m = m.ln();
                    if p[c] > 0.0 {
                        total_div += beta * p[c] * (log_p[c] - log_m);
                    }
                    if q[c] > 0.0 {
                        let term = one_minus_beta * (log_q[c] - log_m);
                        total_div += q[c] * term;
                        weighted_q += q[c] * term;
                    }
                }
                if requires_grad {
                    for c in 0..v {
                        if q[c] > 0.0 {
                            let m = (beta * p[c] + one_minus_beta * q[c]).max(EPS);
                            let w = one_minus_beta * (log_q[c] - m.ln());
                            grad_data[base + c] =
                                <T as FloatElement>::from_f64(q[c] * (w - weighted_q) * grad_scale);
                        }
                    }
                }
            }
        }
    }

    let loss_scalar = <T as FloatElement>::from_f64(total_div * temp_sq * inv_active);
    let loss_tensor = Tensor::full_on([1], loss_scalar, &backend)?;
    if !requires_grad {
        return Var::new(loss_tensor, false);
    }

    let student_grad_unit = Tensor::from_slice_on([n, v], &grad_data, &backend)?;
    Var::from_tracked_op(loss_tensor, true, &backend, |output_grad| {
        DistillationLossNode {
            output_grad,
            inputs: vec![student_logits.clone()],
            student_grad_unit,
            op: "distillation_kl_loss_dense",
        }
    })
}

/// Temperature-scaled sparse top-K distillation loss with a single residual tail bucket.
///
/// For each row `i in 0..N`, `teacher_top_ids[i*k..(i+1)*k]` and
/// `teacher_top_logprobs[i*k..(i+1)*k]` specify the top-K teacher probabilities
/// (evaluated at the same temperature `T`). All remaining vocabulary mass is
/// aggregated into a single tail bucket `(p_tail, q_tail)`, enabling ~2,300×
/// smaller offline teacher caches with exact analytic gradients back through
/// `log_softmax` over all `V` logits.
///
/// # Errors
///
/// Returns a typed backend error for invalid shapes, indices `>= V`,
/// non-positive temperature, invalid `beta`, or backend failures.
pub fn distillation_kl_loss_sparse_topk<T, B>(
    student_logits: &Var<T, B>,
    teacher_top_ids: &[u32],
    teacher_top_logprobs: &[T],
    k: usize,
    temperature: f64,
    divergence: DivergenceKind,
    mask: Option<&[bool]>,
) -> Result<Var<T, B>, B::Error>
where
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + coeus_ops::EmbeddingOps<T> + Default,
{
    distillation_kl_loss_sparse_topk_impl(
        student_logits,
        teacher_top_ids,
        teacher_top_logprobs,
        k,
        temperature,
        divergence,
        mask,
        false,
    )
}

#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn distillation_kl_loss_sparse_topk_device<T, B>(
    student_logits: &Var<T, B>,
    teacher_top_ids: &[u32],
    teacher_top_logprobs: &[T],
    k: usize,
    temperature: f64,
    divergence: DivergenceKind,
    mask: Option<&[bool]>,
) -> Result<Var<T, B>, B::Error>
where
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + coeus_ops::EmbeddingOps<T> + Default,
{
    distillation_kl_loss_sparse_topk_impl(
        student_logits,
        teacher_top_ids,
        teacher_top_logprobs,
        k,
        temperature,
        divergence,
        mask,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn distillation_kl_loss_sparse_topk_impl<T, B>(
    student_logits: &Var<T, B>,
    teacher_top_ids: &[u32],
    teacher_top_logprobs: &[T],
    k: usize,
    temperature: f64,
    divergence: DivergenceKind,
    mask: Option<&[bool]>,
    force_device: bool,
) -> Result<Var<T, B>, B::Error>
where
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + coeus_ops::EmbeddingOps<T> + Default,
{
    let shape = student_logits.tensor.shape();
    if shape.len() != 2 {
        return Err(coeus_core::BackendError::UnsupportedRank {
            operation: "distillation_kl_loss_sparse_topk",
            rank: shape.len(),
            max_rank: 2,
        }
        .into());
    }
    let n = shape[0];
    let v = shape[1];
    if k == 0 || k > v {
        return Err(coeus_core::BackendError::Storage {
            operation: "distillation_kl_loss_sparse_topk",
            reason: format!("top-K ({k}) must satisfy 0 < k <= vocab_size ({v})"),
        }
        .into());
    }
    if teacher_top_ids.len() != n * k || teacher_top_logprobs.len() != n * k {
        return Err(coeus_core::BackendError::ShapeMismatch {
            operation: "distillation_kl_loss_sparse_topk",
            lhs: vec![teacher_top_ids.len(), teacher_top_logprobs.len()],
            rhs: vec![n * k, n * k],
        }
        .into());
    }
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(coeus_core::BackendError::Storage {
            operation: "distillation_kl_loss_sparse_topk",
            reason: format!("temperature must be finite and > 0, got {temperature}"),
        }
        .into());
    }
    if let DivergenceKind::GeneralizedJsd { beta } = divergence {
        if !beta.is_finite() || beta <= 0.0 || beta >= 1.0 {
            return Err(coeus_core::BackendError::Storage {
                operation: "distillation_kl_loss_sparse_topk",
                reason: format!("JSD beta must be in (0, 1), got {beta}"),
            }
            .into());
        }
    }
    if let Some(m) = mask {
        if m.len() != n {
            return Err(coeus_core::BackendError::ShapeMismatch {
                operation: "distillation_kl_loss_sparse_topk",
                lhs: vec![m.len()],
                rhs: vec![n],
            }
            .into());
        }
    }

    let active_count = mask.map_or(n, |m| m.iter().filter(|&&flag| flag).count());
    let backend = B::default();
    let requires_grad = crate::grad_mode::should_track_var(student_logits);
    if active_count == 0 {
        return Var::new(Tensor::zeros_on([1], &backend)?, false);
    }

    let inv_t = 1.0 / temperature;
    if !inv_t.is_finite() {
        return Err(coeus_core::BackendError::Storage {
            operation: "distillation_kl_loss_sparse_topk",
            reason: format!("temperature {temperature} is too small (1/T overflows)"),
        }
        .into());
    }

    if force_device || student_logits.tensor.storage().try_as_slice().is_none() {
        if let Some(out) = distill_device::distillation_kl_loss_sparse_topk_device(
            student_logits,
            teacher_top_ids,
            teacher_top_logprobs,
            n,
            v,
            k,
            temperature,
            divergence,
            mask,
            active_count,
            requires_grad,
            &backend,
        )? {
            return Ok(out);
        }
    }

    let s_host = student_logits.tensor.host_cow_on(&backend)?;
    let temp_sq = temperature * temperature;
    let inv_active = 1.0 / <f64 as FloatElement>::from_count(active_count);
    let grad_scale = temperature * inv_active;
    const EPS: f64 = 1e-12;
    const LOGPROB_ROUNDING_TOL: f64 = 1e-6;

    let mut total_div = 0.0_f64;
    let mut grad_data = if requires_grad {
        vec![T::ZERO; n * v]
    } else {
        Vec::new()
    };
    let mut log_q = vec![0.0_f64; v];
    let mut q_full = vec![0.0_f64; v];
    let mut top_pos = vec![usize::MAX; v];

    for row in 0..n {
        if mask.is_some_and(|m| !m[row]) {
            continue;
        }
        let base = row * v;
        let k_base = row * k;

        // Compute full student log-softmax and probabilities at temperature T.
        let mut s_max = f64::NEG_INFINITY;
        for c in 0..v {
            let su = <T as NumericElement>::to_f64(s_host[base + c]) * inv_t;
            if su > s_max {
                s_max = su;
            }
        }
        let mut s_sum = 0.0_f64;
        for c in 0..v {
            let su = <T as NumericElement>::to_f64(s_host[base + c]) * inv_t;
            s_sum += (su - s_max).exp();
        }
        let s_lse = s_max + s_sum.ln();
        for c in 0..v {
            let su = <T as NumericElement>::to_f64(s_host[base + c]) * inv_t;
            let lq = su - s_lse;
            log_q[c] = lq;
            q_full[c] = lq.exp();
        }

        // Deduplicate/accumulate top-K teacher probabilities in O(K) using top_pos.
        let mut top_entries: Vec<(usize, f64)> = Vec::with_capacity(k);
        for j in 0..k {
            let id = teacher_top_ids[k_base + j] as usize;
            if id >= v {
                return Err(coeus_core::BackendError::IndexOutOfRange {
                    operation: "distillation_kl_loss_sparse_topk",
                    position: k_base + j,
                    index: id,
                    bound: v,
                }
                .into());
            }
            let lp = <T as NumericElement>::to_f64(teacher_top_logprobs[k_base + j]);
            if lp.is_nan() || lp == f64::INFINITY || lp > LOGPROB_ROUNDING_TOL {
                return Err(coeus_core::BackendError::Storage {
                    operation: "distillation_kl_loss_sparse_topk",
                    reason: format!(
                        "teacher_top_logprobs[{pos}] must be <= 0 or -inf, got {lp}",
                        pos = k_base + j
                    ),
                }
                .into());
            }
            let prob = if lp == f64::NEG_INFINITY {
                0.0
            } else {
                lp.min(0.0).exp()
            };
            let existing = top_pos[id];
            if existing != usize::MAX {
                top_entries[existing].1 += prob;
            } else {
                top_pos[id] = top_entries.len();
                top_entries.push((id, prob));
            }
        }

        let mut p_top_sum = 0.0_f64;
        for &(_, p_val) in &top_entries {
            p_top_sum += p_val;
        }
        // Renormalize top entries only if teacher probabilities slightly exceed 1.
        let norm_factor = if p_top_sum > 1.0 {
            1.0 / p_top_sum
        } else {
            1.0
        };
        let has_tail = top_entries.len() < v;
        let p_tail = if has_tail {
            (1.0 - p_top_sum * norm_factor).max(0.0)
        } else {
            0.0
        };

        // Compute exact log_q_tail via log-sum-exp over all non-top indices.
        let (log_q_tail, q_tail) = if has_tail {
            let mut t_max = f64::NEG_INFINITY;
            for (c, &lq) in log_q.iter().enumerate() {
                if top_pos[c] == usize::MAX && lq > t_max {
                    t_max = lq;
                }
            }
            if t_max == f64::NEG_INFINITY {
                (f64::NEG_INFINITY, 0.0)
            } else {
                let mut t_sum = 0.0_f64;
                for (c, &lq) in log_q.iter().enumerate() {
                    if top_pos[c] == usize::MAX {
                        t_sum += (lq - t_max).exp();
                    }
                }
                let lqt = t_max + t_sum.ln();
                (lqt, lqt.exp())
            }
        } else {
            (f64::NEG_INFINITY, 0.0)
        };

        match divergence {
            DivergenceKind::ForwardKl => {
                // Exact Forward KL loss & gradient without dividing by q_c, so
                // mispredicted tokens with q_c << 1e-12 keep full gradient signal.
                for &(id, p_raw) in &top_entries {
                    let p_c = (p_raw * norm_factor).max(0.0);
                    if p_c > 0.0 {
                        total_div += p_c * (p_c.ln() - log_q[id]);
                    }
                    if requires_grad {
                        grad_data[base + id] =
                            <T as FloatElement>::from_f64((q_full[id] - p_c) * grad_scale);
                    }
                }
                if has_tail && p_tail > 0.0 && log_q_tail.is_finite() {
                    total_div += p_tail * (p_tail.ln() - log_q_tail);
                }
                if requires_grad {
                    for c in 0..v {
                        if top_pos[c] == usize::MAX {
                            let tail_share = if has_tail && p_tail > 0.0 && log_q_tail.is_finite() {
                                p_tail * (log_q[c] - log_q_tail).exp()
                            } else {
                                0.0
                            };
                            grad_data[base + c] = <T as FloatElement>::from_f64(
                                (q_full[c] - tail_share) * grad_scale,
                            );
                        }
                    }
                }
            }
            DivergenceKind::ReverseKl => {
                let mut a_top = vec![0.0_f64; top_entries.len()];
                let mut a_bar = 0.0_f64;
                for (idx, &(id, p_raw)) in top_entries.iter().enumerate() {
                    let q_c = q_full[id];
                    if q_c > 0.0 {
                        let p_c = (p_raw * norm_factor).max(EPS);
                        let ratio_log = log_q[id] - p_c.ln();
                        total_div += q_c * ratio_log;
                        let a_c = ratio_log + 1.0;
                        a_top[idx] = a_c;
                        a_bar += q_c * a_c;
                    }
                }
                let a_tail = if has_tail && q_tail > 0.0 {
                    let p_t = p_tail.max(EPS);
                    let tail_ratio_log = log_q_tail - p_t.ln();
                    total_div += q_tail * tail_ratio_log;
                    let a_t = tail_ratio_log + 1.0;
                    a_bar += q_tail * a_t;
                    a_t
                } else {
                    0.0
                };
                if requires_grad {
                    for c in 0..v {
                        if top_pos[c] == usize::MAX {
                            let q_c = q_full[c];
                            if q_c > 0.0 {
                                grad_data[base + c] = <T as FloatElement>::from_f64(
                                    q_c * (a_tail - a_bar) * grad_scale,
                                );
                            }
                        }
                    }
                    for (idx, &(id, _)) in top_entries.iter().enumerate() {
                        let q_c = q_full[id];
                        if q_c > 0.0 {
                            grad_data[base + id] = <T as FloatElement>::from_f64(
                                q_c * (a_top[idx] - a_bar) * grad_scale,
                            );
                        }
                    }
                }
            }
            DivergenceKind::GeneralizedJsd { beta } => {
                let one_minus_beta = 1.0 - beta;
                let mut a_top = vec![0.0_f64; top_entries.len()];
                let mut a_bar = 0.0_f64;
                for (idx, &(id, p_raw)) in top_entries.iter().enumerate() {
                    let p_c = (p_raw * norm_factor).max(0.0);
                    let q_c = q_full[id];
                    let m_c = beta * p_c + one_minus_beta * q_c;
                    if m_c > 0.0 {
                        let log_m = m_c.ln();
                        if p_c > 0.0 {
                            total_div += beta * p_c * (p_c.ln() - log_m);
                        }
                        if q_c > 0.0 {
                            let term = one_minus_beta * (log_q[id] - log_m);
                            total_div += q_c * term;
                            a_top[idx] = term;
                            a_bar += q_c * term;
                        }
                    }
                }
                let a_tail = if has_tail {
                    let m_tail = beta * p_tail + one_minus_beta * q_tail;
                    if m_tail > 0.0 {
                        let log_m = m_tail.ln();
                        if p_tail > 0.0 {
                            total_div += beta * p_tail * (p_tail.ln() - log_m);
                        }
                        if q_tail > 0.0 {
                            let term = one_minus_beta * (log_q_tail - log_m);
                            total_div += q_tail * term;
                            a_bar += q_tail * term;
                            term
                        } else {
                            0.0
                        }
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                if requires_grad {
                    for c in 0..v {
                        if top_pos[c] == usize::MAX {
                            let q_c = q_full[c];
                            if q_c > 0.0 {
                                grad_data[base + c] = <T as FloatElement>::from_f64(
                                    q_c * (a_tail - a_bar) * grad_scale,
                                );
                            }
                        }
                    }
                    for (idx, &(id, _)) in top_entries.iter().enumerate() {
                        let q_c = q_full[id];
                        if q_c > 0.0 {
                            grad_data[base + id] = <T as FloatElement>::from_f64(
                                q_c * (a_top[idx] - a_bar) * grad_scale,
                            );
                        }
                    }
                }
            }
        }

        for &(id, _) in &top_entries {
            top_pos[id] = usize::MAX;
        }
    }

    let loss_scalar = <T as FloatElement>::from_f64(total_div * temp_sq * inv_active);
    let loss_tensor = Tensor::full_on([1], loss_scalar, &backend)?;
    if !requires_grad {
        return Var::new(loss_tensor, false);
    }

    let student_grad_unit = Tensor::from_slice_on([n, v], &grad_data, &backend)?;
    Var::from_tracked_op(loss_tensor, true, &backend, |output_grad| {
        DistillationLossNode {
            output_grad,
            inputs: vec![student_logits.clone()],
            student_grad_unit,
            op: "distillation_kl_loss_sparse_topk",
        }
    })
}
