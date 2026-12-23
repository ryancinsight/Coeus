//! Hybrid knowledge-distillation losses, chunked LM-head projection, offline
//! top-K teacher logit cache, sequence packing, and training loop.

/// Offline top-K teacher logit caching and JSONL shard reader/writer.
pub mod teacher_cache;
/// Sequence packer and gradient-accumulating distillation trainer.
pub mod trainer;

use crate::model::CausalLm;
use coeus_autograd::{
    distillation_kl_loss_dense, distillation_kl_loss_sparse_topk, masked_cross_entropy_loss,
    no_grad_guard, DivergenceKind, Var,
};
use coeus_core::{FloatElement, NumericElement, Storage};
use coeus_tensor::Tensor;

pub use teacher_cache::{
    extract_teacher_topk_logits, extract_teacher_topk_logits_chunked, TeacherExampleRecord,
    TeacherShardReader, TeacherShardWriter,
};
pub use trainer::{
    DistillationTrainer, SequencePacker, StepMetrics, TrainerConfig, TrainingSample,
};

/// Sentinel target index masked out of cross-entropy loss and gradients.
pub const IGNORE_INDEX: usize = usize::MAX;

/// Weights and hyperparameters for hybrid distillation loss:
///
/// `L = ce_weight * CE_masked + kd_weight * T^2 * Div(p_t || p_s) + anchor_kl_weight * KL(p_ref || p_s)`
#[derive(Debug, Clone)]
pub struct HybridDistillationConfig {
    /// Weight on assistant-masked hard-label cross-entropy.
    pub ce_weight: f64,
    /// Weight on temperature-scaled teacher divergence (dense or sparse top-K).
    pub kd_weight: f64,
    /// Weight on Anchor-KL regularization against the frozen pre-update reference model.
    pub anchor_kl_weight: f64,
    /// Softmax temperature `T` for teacher/student KD divergence.
    pub temperature: f64,
    /// Divergence measure (`ForwardKl`, `ReverseKl`, or `GeneralizedJsd`).
    pub divergence: DivergenceKind,
    /// Maximum tokens projected through the LM head per chunk to bound peak VRAM.
    pub chunk_tokens: usize,
}

impl Default for HybridDistillationConfig {
    fn default() -> Self {
        Self {
            ce_weight: 0.5,
            kd_weight: 0.5,
            anchor_kl_weight: 0.05,
            temperature: 2.0,
            divergence: DivergenceKind::ReverseKl,
            chunk_tokens: 128,
        }
    }
}

/// Optional teacher supervision attached to a flattened `[N, ...]` token batch.
pub enum TeacherSupervision<'a, T: coeus_core::Float, B: coeus_ops::BackendOps<T> + Default> {
    /// Black-box sequence-level KD (no teacher logits; CE only).
    None,
    /// Full dense teacher logits `[N, V]`.
    Dense(&'a Tensor<T, B>),
    /// Sparse top-K teacher IDs and temperature-scaled log-probabilities.
    SparseTopK {
        /// Top-K token IDs flattened `[N * k]`.
        ids: &'a [u32],
        /// Top-K log-probabilities flattened `[N * k]`.
        logprobs: &'a [T],
        /// Number of retained teacher tokens per position.
        k: usize,
    },
}

struct HybridLossWeights<T: coeus_core::Float, B: coeus_ops::BackendOps<T> + Default> {
    ce_w: Option<Var<T, B>>,
    kd_w: Option<Var<T, B>>,
    anchor_w: Option<Var<T, B>>,
}

impl<T: coeus_core::Float + FloatElement, B: coeus_ops::BackendOps<T> + Default>
    HybridLossWeights<T, B>
{
    fn new(cfg: &HybridDistillationConfig, backend: &B) -> Result<Self, String> {
        let make = |w: f64| -> Result<Option<Var<T, B>>, String> {
            // Skip `* 1.0` autograd nodes when the loss weight is exactly unity.
            if (w - 1.0).abs() == 0.0 {
                Ok(None)
            } else {
                Ok(Some(
                    Var::new(
                        Tensor::full_on([1], <T as FloatElement>::from_f64(w), backend)
                            .map_err(|e| e.to_string())?,
                        false,
                    )
                    .map_err(|e| e.to_string())?,
                ))
            }
        };
        Ok(Self {
            ce_w: if cfg.ce_weight > 0.0 {
                make(cfg.ce_weight)?
            } else {
                None
            },
            kd_w: if cfg.kd_weight > 0.0 {
                make(cfg.kd_weight)?
            } else {
                None
            },
            anchor_w: if cfg.anchor_kl_weight > 0.0 {
                make(cfg.anchor_kl_weight)?
            } else {
                None
            },
        })
    }
}

#[inline]
fn ensure_compact_contiguous_device<T, B>(
    tensor: &Tensor<T, B>,
    backend: &B,
) -> Result<Tensor<T, B>, String>
where
    T: coeus_core::Float,
    B: coeus_ops::BackendOps<T> + Default,
{
    if tensor.is_contiguous()
        && tensor.layout().offset() == 0
        && tensor.storage().len() == tensor.numel()
    {
        return Ok(tensor.clone());
    }
    let one = Tensor::full_on([1], T::ONE, backend).map_err(|e| e.to_string())?;
    coeus_ops::mul(tensor, &one, backend).map_err(|e| e.to_string())
}

#[inline]
fn validate_loss_weights(cfg: &HybridDistillationConfig) -> Result<(), String> {
    if !cfg.ce_weight.is_finite() || cfg.ce_weight < 0.0 {
        return Err(format!(
            "ce_weight must be finite and >= 0, got {}",
            cfg.ce_weight
        ));
    }
    if !cfg.kd_weight.is_finite() || cfg.kd_weight < 0.0 {
        return Err(format!(
            "kd_weight must be finite and >= 0, got {}",
            cfg.kd_weight
        ));
    }
    if !cfg.anchor_kl_weight.is_finite() || cfg.anchor_kl_weight < 0.0 {
        return Err(format!(
            "anchor_kl_weight must be finite and >= 0, got {}",
            cfg.anchor_kl_weight
        ));
    }
    Ok(())
}

#[inline]
fn scale_loss_term<T, B>(loss: Var<T, B>, weight: Option<&Var<T, B>>) -> Result<Var<T, B>, String>
where
    T: coeus_core::Float,
    B: coeus_ops::BackendOps<T> + Default,
{
    match weight {
        Some(w) => coeus_autograd::mul(&loss, w).map_err(|e| e.to_string()),
        None => Ok(loss),
    }
}

/// Compute hybrid distillation loss over `[N, V]` student logits.
///
/// # Errors
///
/// Returns an error string if any component loss fails validation or dispatch.
pub fn hybrid_distill_loss<T, B>(
    student_logits: &Var<T, B>,
    targets: &[usize],
    assistant_mask: &[bool],
    teacher: TeacherSupervision<'_, T, B>,
    anchor_logits: Option<&Tensor<T, B>>,
    cfg: &HybridDistillationConfig,
) -> Result<Var<T, B>, String>
where
    T: coeus_ops::AttentionScalar + FloatElement + coeus_cpu::RealScalar,
    B: coeus_ops::BackendOps<T> + coeus_ops::EmbeddingOps<T> + Default,
{
    validate_loss_weights(cfg)?;
    let backend = B::default();
    let weights = HybridLossWeights::new(cfg, &backend)?;
    hybrid_distill_loss_with_weights(
        student_logits,
        targets,
        assistant_mask,
        teacher,
        anchor_logits,
        cfg,
        &weights,
        &backend,
    )
}

#[allow(clippy::too_many_arguments)]
fn hybrid_distill_loss_with_weights<T, B>(
    student_logits: &Var<T, B>,
    targets: &[usize],
    assistant_mask: &[bool],
    teacher: TeacherSupervision<'_, T, B>,
    anchor_logits: Option<&Tensor<T, B>>,
    cfg: &HybridDistillationConfig,
    weights: &HybridLossWeights<T, B>,
    backend: &B,
) -> Result<Var<T, B>, String>
where
    T: coeus_ops::AttentionScalar + FloatElement + coeus_cpu::RealScalar,
    B: coeus_ops::BackendOps<T> + coeus_ops::EmbeddingOps<T> + Default,
{
    let masked_targets: Vec<usize> = targets
        .iter()
        .zip(assistant_mask.iter())
        .map(|(&t, &m)| if m { t } else { IGNORE_INDEX })
        .collect();

    let mut total: Option<Var<T, B>> = None;

    if cfg.ce_weight > 0.0 {
        let ce = masked_cross_entropy_loss(student_logits, &masked_targets, IGNORE_INDEX)
            .map_err(|e| e.to_string())?;
        total = Some(scale_loss_term(ce, weights.ce_w.as_ref())?);
    }

    if cfg.kd_weight > 0.0 {
        let kd_opt = match teacher {
            TeacherSupervision::None => None,
            TeacherSupervision::Dense(t_logits) => Some(
                distillation_kl_loss_dense(
                    student_logits,
                    t_logits,
                    cfg.temperature,
                    cfg.divergence,
                    Some(assistant_mask),
                )
                .map_err(|e| e.to_string())?,
            ),
            TeacherSupervision::SparseTopK { ids, logprobs, k } => Some(
                distillation_kl_loss_sparse_topk(
                    student_logits,
                    ids,
                    logprobs,
                    k,
                    cfg.temperature,
                    cfg.divergence,
                    Some(assistant_mask),
                )
                .map_err(|e| e.to_string())?,
            ),
        };
        if let Some(kd) = kd_opt {
            let term = scale_loss_term(kd, weights.kd_w.as_ref())?;
            total = Some(match total {
                Some(acc) => coeus_autograd::add(&acc, &term).map_err(|e| e.to_string())?,
                None => term,
            });
        }
    }

    if cfg.anchor_kl_weight > 0.0 {
        if let Some(ref_logits) = anchor_logits {
            let anchor = distillation_kl_loss_dense(
                student_logits,
                ref_logits,
                1.0,
                DivergenceKind::ForwardKl,
                Some(assistant_mask),
            )
            .map_err(|e| e.to_string())?;
            let term = scale_loss_term(anchor, weights.anchor_w.as_ref())?;
            total = Some(match total {
                Some(acc) => coeus_autograd::add(&acc, &term).map_err(|e| e.to_string())?,
                None => term,
            });
        }
    }

    match total {
        Some(loss) => Ok(loss),
        None => Var::new(
            Tensor::zeros_on([1], backend).map_err(|e| e.to_string())?,
            false,
        )
        .map_err(|e| e.to_string()),
    }
}

/// Compute chunked LM-head distillation loss directly from `[B, S, D]` hidden
/// states without materializing the full `[B*S, V]` logits matrix at once.
///
/// For `V = 152,064` and `chunk_tokens = 128`, each chunk holds ~78 MB in
/// `f32`, staying under the 128 MiB Metal shader binding limit.
///
/// Returns `(scalar_loss_value, hidden_grad_tensor)` after accumulating exact
/// gradients w.r.t. `hidden` (and any trainable `lm_head` weights).
///
/// # Errors
///
/// Returns an error string if projection, loss, or backward fails.
#[allow(clippy::too_many_arguments)]
pub fn chunked_lm_head_distill_loss_and_grad<T, B>(
    model: &CausalLm<T, B>,
    hidden: &Var<T, B>,
    targets: &[usize],
    assistant_mask: &[bool],
    teacher_topk: Option<(&[u32], &[T], usize)>,
    anchor_hidden: Option<&Tensor<T, B>>,
    cfg: &HybridDistillationConfig,
    loss_scale: f64,
) -> Result<(f64, Tensor<T, B>), String>
where
    T: coeus_ops::AttentionScalar + FloatElement + coeus_cpu::RealScalar + 'static,
    B: coeus_ops::BackendOps<T>
        + coeus_ops::AttentionOps<T>
        + coeus_ops::RotateHalfOps<T>
        + coeus_ops::RandomInitOps<T>
        + coeus_ops::CatOps<T>
        + coeus_ops::EmbeddingOps<T>
        + Default
        + 'static,
{
    validate_loss_weights(cfg)?;
    if !loss_scale.is_finite() || loss_scale < 0.0 {
        return Err(format!(
            "loss_scale must be finite and >= 0, got {loss_scale}"
        ));
    }
    let shape = hidden.tensor.shape();
    if shape.is_empty() {
        return Err("hidden tensor must have rank >= 1".to_owned());
    }
    let d = shape[shape.len() - 1];
    let total_tokens: usize = shape[..shape.len() - 1].iter().product();
    if targets.len() != total_tokens || assistant_mask.len() != total_tokens {
        return Err(format!(
            "target/mask len ({}/{}) mismatch with hidden token count {total_tokens}",
            targets.len(),
            assistant_mask.len()
        ));
    }
    if let Some((ids, lps, k)) = teacher_topk {
        let expected = total_tokens
            .checked_mul(k)
            .ok_or("teacher_topk length overflows usize")?;
        if k == 0 || ids.len() != expected || lps.len() != expected {
            return Err(format!(
                "teacher_topk lengths ({}/{}) mismatch with total_tokens * k ({expected})",
                ids.len(),
                lps.len()
            ));
        }
    }
    let total_active = assistant_mask.iter().filter(|&&m| m).count();
    let backend = B::default();
    if total_active == 0 {
        return Ok((
            0.0,
            Tensor::zeros_on(shape, &backend).map_err(|e| e.to_string())?,
        ));
    }

    let track_grad = coeus_autograd::is_grad_enabled();
    let hidden_flat =
        ensure_compact_contiguous_device(&hidden.tensor, &backend)?.reshape([total_tokens, d]);
    let anchor_flat = match anchor_hidden {
        Some(a) => Some(ensure_compact_contiguous_device(a, &backend)?.reshape([total_tokens, d])),
        None => None,
    };
    let weights = HybridLossWeights::new(cfg, &backend)?;
    let chunk = cfg.chunk_tokens.max(1);
    let mut grad_tensors: Vec<Tensor<T, B>> = Vec::new();
    let mut total_loss_dev: Option<Tensor<T, B>> = None;
    type ChunkScaleCache<U, C> = (usize, Tensor<U, C>, Option<Tensor<U, C>>);
    let mut cached_scale: Option<ChunkScaleCache<T, B>> = None;

    let mut start = 0;
    while start < total_tokens {
        let end = (start + chunk).min(total_tokens);
        let chunk_len = end - start;
        let chunk_mask = &assistant_mask[start..end];
        let chunk_active = chunk_mask.iter().filter(|&&m| m).count();

        if chunk_active == 0 {
            if track_grad {
                grad_tensors
                    .push(Tensor::zeros_on([chunk_len, d], &backend).map_err(|e| e.to_string())?);
            }
            start = end;
            continue;
        }

        let h_slice = hidden_flat.slice(&[(start, end), (0, d)]);
        let h_var = Var::new(h_slice, track_grad).map_err(|e| e.to_string())?;
        let chunk_logits = model.project_lm_head(&h_var).map_err(|e| e.to_string())?;

        let anchor_logits = if let Some(ref af) = anchor_flat {
            let _g = no_grad_guard();
            let a_slice = af.slice(&[(start, end), (0, d)]);
            let a_var = Var::new(a_slice, false).map_err(|e| e.to_string())?;
            Some(
                model
                    .project_lm_head(&a_var)
                    .map_err(|e| e.to_string())?
                    .tensor,
            )
        } else {
            None
        };

        let teacher_sup = match teacher_topk {
            Some((ids, lps, k)) => TeacherSupervision::SparseTopK {
                ids: &ids[start * k..end * k],
                logprobs: &lps[start * k..end * k],
                k,
            },
            None => TeacherSupervision::None,
        };

        let chunk_loss = hybrid_distill_loss_with_weights(
            &chunk_logits,
            &targets[start..end],
            chunk_mask,
            teacher_sup,
            anchor_logits.as_ref(),
            cfg,
            &weights,
            &backend,
        )?;
        let (chunk_weight_t, seed_opt) = match cached_scale {
            Some((active, ref cw, ref seed)) if active == chunk_active => {
                (cw.clone(), seed.clone())
            }
            _ => {
                let chunk_weight = <f64 as FloatElement>::from_count(chunk_active)
                    / <f64 as FloatElement>::from_count(total_active);
                let cw =
                    Tensor::full_on([1], <T as FloatElement>::from_f64(chunk_weight), &backend)
                        .map_err(|e| e.to_string())?;
                // Apply `loss_scale` (1 / valid_micro_batches) here so BOTH `lm_head`
                // (including tied `embed_tokens`) AND `hidden_grad` share identical scaling.
                let seed = if track_grad {
                    Some(
                        Tensor::full_on(
                            [1],
                            <T as FloatElement>::from_f64(chunk_weight * loss_scale),
                            &backend,
                        )
                        .map_err(|e| e.to_string())?,
                    )
                } else {
                    None
                };
                cached_scale = Some((chunk_active, cw.clone(), seed.clone()));
                (cw, seed)
            }
        };
        let weighted_chunk = coeus_ops::mul(&chunk_loss.tensor, &chunk_weight_t, &backend)
            .map_err(|e| e.to_string())?;
        total_loss_dev = Some(match total_loss_dev {
            Some(acc) => {
                coeus_ops::add(&acc, &weighted_chunk, &backend).map_err(|e| e.to_string())?
            }
            None => weighted_chunk,
        });

        if let Some(seed) = seed_opt {
            chunk_loss
                .backward_with_seed(seed)
                .map_err(|e| e.to_string())?;

            let h_grad = h_var.grad().ok_or("chunk hidden missing gradient")?;
            grad_tensors.push(h_grad.clone());
        }

        start = end;
    }

    let total_loss_f64 = if let Some(ref loss_dev) = total_loss_dev {
        let mut scalar = [T::ZERO; 1];
        backend
            .copy_to_host(loss_dev.storage(), &mut scalar)
            .map_err(|e| e.to_string())?;
        <T as NumericElement>::to_f64(scalar[0])
    } else {
        0.0
    };

    let grad_tensor = if track_grad {
        let refs: Vec<&Tensor<T, B>> = grad_tensors.iter().collect();
        let catted = coeus_ops::cat_on_device(&refs, 0).map_err(|e| e.to_string())?;
        ensure_compact_contiguous_device(&catted, &backend)?.reshape(shape)
    } else {
        Tensor::zeros_on(shape, &backend).map_err(|e| e.to_string())?
    };
    Ok((total_loss_f64, grad_tensor))
}
