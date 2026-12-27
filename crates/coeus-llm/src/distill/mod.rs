//! Hybrid knowledge-distillation losses, chunked LM-head projection, offline
//! top-K teacher logit cache, sequence packing, and training loop.

/// From-scratch GRPO verifiable-reward RL trainer over `LoopedCausalLm`.
pub mod grpo;
/// Intermediate hidden-state distillation (alignment, projectors, cosine/normalized-MSE loss).
pub mod hidden;
/// 4-axis teacher-oracle router distillation, retention evaluation, and warmup.
pub mod router_oracle;
/// Temperature and divergence annealing schedules.
pub mod schedule;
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
use coeus_nn::{Module, RMSNorm};
use coeus_tensor::Tensor;

pub use grpo::{
    compute_group_advantages, schulman_kl_scalar, score_grpo_completion, GrpoConfig, GrpoPrompt,
    GrpoRollout, GrpoStepMetrics, GrpoTrainer, GrpoVerifierKind,
};
pub use hidden::{
    compute_hidden_distill_loss, HiddenDistillKind, HiddenDistillProjectors, LayerAlignment,
};
pub use router_oracle::{
    compute_router_oracle_loss, energy_oracle_distribution, evaluate_retention_vs_teacher,
    run_router_oracle_warmup, RetentionEvalMetrics, RouterOracleConfig, RouterOracleStepMetrics,
};
pub use schedule::{DivergenceSchedule, TemperatureSchedule};
pub use teacher_cache::{
    extract_teacher_topk_logits, extract_teacher_topk_logits_chunked,
    extract_teacher_topk_logits_chunked_with_lskd, TeacherExampleRecord, TeacherShardReader,
    TeacherShardWriter,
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
    /// Enable Logit-Standardized Knowledge Distillation (LSKD): z-score each row
    /// `(z - mean) / sqrt(var + logit_std_eps)` before temperature softmax in KD loss.
    pub logit_standardize: bool,
    /// Numerical stability epsilon added to per-row logit variance during LSKD.
    pub logit_std_eps: f64,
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
            logit_standardize: false,
            logit_std_eps: 1e-6,
        }
    }
}

/// Per-row z-score standardize `[N, V]` logits `(z - mean) / sqrt(var + eps)`
/// using device-resident autograd ops (identical on CPU and Metal).
///
/// # Errors
///
/// Returns an error string if `logits` is not rank-2, `eps` is invalid, or backend ops fail.
/// Zero-mean, unit-RMS row standardization for Logit Standardization in Knowledge
/// Distillation (LSKD), reusing a caller-supplied unit-weight `RMSNorm`.
fn standardize_logits_rows_with_norm<T, B>(
    logits: &Var<T, B>,
    unit_norm: &RMSNorm<T, B>,
) -> Result<Var<T, B>, String>
where
    T: coeus_ops::AttentionScalar + FloatElement + coeus_cpu::RealScalar,
    B: coeus_ops::BackendOps<T> + Default,
{
    let mean = coeus_autograd::mean_axis(logits, 1).map_err(|e| e.to_string())?;
    let centered = coeus_autograd::sub(logits, &mean).map_err(|e| e.to_string())?;
    unit_norm.forward(&centered).map_err(|e| e.to_string())
}

/// Zero-mean, unit-RMS row standardization for Logit Standardization in Knowledge
/// Distillation (LSKD).
///
/// # Errors
///
/// Returns an error string if `logits` is not rank-2, `eps` is invalid, or backend ops fail.
pub fn standardize_logits_rows<T, B>(logits: &Var<T, B>, eps: f64) -> Result<Var<T, B>, String>
where
    T: coeus_ops::AttentionScalar + FloatElement + coeus_cpu::RealScalar,
    B: coeus_ops::BackendOps<T> + Default,
{
    let shape = logits.tensor.shape();
    if shape.len() != 2 {
        return Err(format!(
            "standardize_logits_rows expects rank-2 [N, V] logits, got shape {shape:?}"
        ));
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err(format!("logit_std_eps must be finite and > 0, got {eps}"));
    }
    let v = shape[1];
    let backend = B::default();
    let unit_weight = Var::new(
        Tensor::ones_on([v], &backend).map_err(|e| e.to_string())?,
        false,
    )
    .map_err(|e| e.to_string())?;
    let unit_norm = RMSNorm::<T, B>::from_parts(unit_weight, eps).map_err(|e| e.to_string())?;
    standardize_logits_rows_with_norm(logits, &unit_norm)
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
        let s_kd = if cfg.logit_standardize {
            standardize_logits_rows(student_logits, cfg.logit_std_eps)?
        } else {
            student_logits.clone()
        };
        let kd_opt = match teacher {
            TeacherSupervision::None => None,
            TeacherSupervision::Dense(t_logits) => {
                let t_eff = if cfg.logit_standardize {
                    let _g = no_grad_guard();
                    let tv = Var::new(t_logits.clone(), false).map_err(|e| e.to_string())?;
                    standardize_logits_rows(&tv, cfg.logit_std_eps)?.tensor
                } else {
                    t_logits.clone()
                };
                Some(
                    distillation_kl_loss_dense(
                        &s_kd,
                        &t_eff,
                        cfg.temperature,
                        cfg.divergence,
                        Some(assistant_mask),
                    )
                    .map_err(|e| e.to_string())?,
                )
            }
            TeacherSupervision::SparseTopK { ids, logprobs, k } => Some(
                distillation_kl_loss_sparse_topk(
                    &s_kd,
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
        + coeus_nn::SdpAttentionDispatch<T>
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

    // Pre-gather only active assistant token rows (`[M, D]`) so masked prompt
    // tokens never execute wasteful `[prompt, V]` LM-head matmuls.
    let active_indices: Vec<u32> = assistant_mask
        .iter()
        .enumerate()
        .filter_map(|(i, &m)| m.then_some(i))
        .map(|i| u32::try_from(i).map_err(|_| format!("token index {i} overflows u32")))
        .collect::<Result<_, _>>()?;
    let active_idx_tensor = Tensor::from_slice_on([total_active], &active_indices, &backend)
        .map_err(|e| e.to_string())?;
    // `active_indices` are host-validated strictly in `0..total_tokens`.
    let hidden_active =
        coeus_ops::embedding_on_device_unchecked(&hidden_flat, &active_idx_tensor, &backend)
            .map_err(|e| e.to_string())?;
    let anchor_active = if cfg.anchor_kl_weight > 0.0 {
        match anchor_hidden {
            Some(a) => {
                if a.shape() != shape {
                    return Err(format!(
                        "anchor_hidden shape {:?} mismatches hidden shape {shape:?}",
                        a.shape()
                    ));
                }
                let af = ensure_compact_contiguous_device(a, &backend)?.reshape([total_tokens, d]);
                Some(
                    coeus_ops::embedding_on_device_unchecked(&af, &active_idx_tensor, &backend)
                        .map_err(|e| e.to_string())?,
                )
            }
            None => None,
        }
    } else {
        None
    };

    let active_targets: Vec<usize> = active_indices
        .iter()
        .map(|&idx| targets[idx as usize])
        .collect();
    let active_teacher: Option<(Vec<u32>, Vec<T>, usize)> = teacher_topk.map(|(ids, lps, k)| {
        let mut a_ids = Vec::with_capacity(total_active * k);
        let mut a_lps = Vec::with_capacity(total_active * k);
        for &idx in &active_indices {
            let row = idx as usize;
            a_ids.extend_from_slice(&ids[row * k..(row + 1) * k]);
            a_lps.extend_from_slice(&lps[row * k..(row + 1) * k]);
        }
        (a_ids, a_lps, k)
    });

    let chunk = cfg.chunk_tokens.max(1);
    let all_true_mask = vec![true; chunk.min(total_active)];
    let mut grad_tensors: Vec<Tensor<T, B>> = Vec::new();
    let mut total_loss_dev: Option<Tensor<T, B>> = None;

    // Hoist scalar device tensors outside the chunk loop (full chunk & optional
    // tail chunk) to avoid per-chunk `Tensor::full_on` uploads and batch flushes.
    let full_chunk_len = chunk.min(total_active);
    let full_chunk_weight = <f64 as FloatElement>::from_count(full_chunk_len)
        / <f64 as FloatElement>::from_count(total_active);
    let tail_chunk_len = total_active % chunk;
    let tail_chunk_weight = if tail_chunk_len > 0 && tail_chunk_len != full_chunk_len {
        Some(
            <f64 as FloatElement>::from_count(tail_chunk_len)
                / <f64 as FloatElement>::from_count(total_active),
        )
    } else {
        None
    };
    let make_scalar_opt = |enabled: bool, v: f64| -> Result<Option<Tensor<T, B>>, String> {
        if enabled {
            Ok(Some(
                Tensor::full_on([1], <T as FloatElement>::from_f64(v), &backend)
                    .map_err(|e| e.to_string())?,
            ))
        } else {
            Ok(None)
        }
    };
    let ce_w_full = make_scalar_opt(cfg.ce_weight > 0.0, cfg.ce_weight * full_chunk_weight)?;
    let ce_seed_full = make_scalar_opt(
        track_grad && cfg.ce_weight > 0.0,
        cfg.ce_weight * full_chunk_weight * loss_scale,
    )?;
    let kd_w_full = make_scalar_opt(
        cfg.kd_weight > 0.0 && active_teacher.is_some(),
        cfg.kd_weight * full_chunk_weight,
    )?;
    let kd_seed_full = make_scalar_opt(
        track_grad && cfg.kd_weight > 0.0 && active_teacher.is_some(),
        cfg.kd_weight * full_chunk_weight * loss_scale,
    )?;
    let anc_w_full = make_scalar_opt(
        cfg.anchor_kl_weight > 0.0 && anchor_active.is_some(),
        cfg.anchor_kl_weight * full_chunk_weight,
    )?;
    let anc_seed_full = make_scalar_opt(
        track_grad && cfg.anchor_kl_weight > 0.0 && anchor_active.is_some(),
        cfg.anchor_kl_weight * full_chunk_weight * loss_scale,
    )?;
    let ce_w_tail = match tail_chunk_weight {
        Some(tw) => make_scalar_opt(cfg.ce_weight > 0.0, cfg.ce_weight * tw)?,
        None => None,
    };
    let ce_seed_tail = match tail_chunk_weight {
        Some(tw) => make_scalar_opt(
            track_grad && cfg.ce_weight > 0.0,
            cfg.ce_weight * tw * loss_scale,
        )?,
        None => None,
    };
    let kd_w_tail = match tail_chunk_weight {
        Some(tw) => make_scalar_opt(
            cfg.kd_weight > 0.0 && active_teacher.is_some(),
            cfg.kd_weight * tw,
        )?,
        None => None,
    };
    let kd_seed_tail = match tail_chunk_weight {
        Some(tw) => make_scalar_opt(
            track_grad && cfg.kd_weight > 0.0 && active_teacher.is_some(),
            cfg.kd_weight * tw * loss_scale,
        )?,
        None => None,
    };
    let anc_w_tail = match tail_chunk_weight {
        Some(tw) => make_scalar_opt(
            cfg.anchor_kl_weight > 0.0 && anchor_active.is_some(),
            cfg.anchor_kl_weight * tw,
        )?,
        None => None,
    };
    let anc_seed_tail = match tail_chunk_weight {
        Some(tw) => make_scalar_opt(
            track_grad && cfg.anchor_kl_weight > 0.0 && anchor_active.is_some(),
            cfg.anchor_kl_weight * tw * loss_scale,
        )?,
        None => None,
    };
    // Hoist LSKD unit-weight RMSNorm outside the chunk loop.
    let lskd_norm: Option<RMSNorm<T, B>> =
        if cfg.kd_weight > 0.0 && cfg.logit_standardize && active_teacher.is_some() {
            if !cfg.logit_std_eps.is_finite() || cfg.logit_std_eps <= 0.0 {
                return Err(format!(
                    "logit_std_eps must be finite and > 0, got {}",
                    cfg.logit_std_eps
                ));
            }
            let unit_weight = Var::new(
                Tensor::ones_on([model.config.vocab_size], &backend).map_err(|e| e.to_string())?,
                false,
            )
            .map_err(|e| e.to_string())?;
            Some(
                RMSNorm::<T, B>::from_parts(unit_weight, cfg.logit_std_eps)
                    .map_err(|e| e.to_string())?,
            )
        } else {
            None
        };

    let mut add_loss_dev = |term: &Tensor<T, B>, w_t: &Tensor<T, B>| -> Result<(), String> {
        let scaled = coeus_ops::mul(term, w_t, &backend).map_err(|e| e.to_string())?;
        total_loss_dev = Some(match total_loss_dev.take() {
            Some(acc) => coeus_ops::add(&acc, &scaled, &backend).map_err(|e| e.to_string())?,
            None => scaled,
        });
        Ok(())
    };

    let mut start = 0;
    while start < total_active {
        let end = (start + chunk).min(total_active);
        let chunk_len = end - start;
        let is_tail = chunk_len != full_chunk_len;
        let chunk_mask = &all_true_mask[..chunk_len];

        let h_slice = hidden_active.slice(&[(start, end), (0, d)]);
        let h_var = Var::new(h_slice, track_grad).map_err(|e| e.to_string())?;
        let chunk_logits = model.project_lm_head(&h_var).map_err(|e| e.to_string())?;
        let logits_val = chunk_logits.tensor.clone();
        let mut d_logits: Option<Tensor<T, B>> = None;

        // Sequential loss-gradient accumulation: each term computes its gradient
        // w.r.t. logits and drops its autograd graph before the next term runs.
        if cfg.ce_weight > 0.0 {
            let z_ce = Var::new(logits_val.clone(), track_grad).map_err(|e| e.to_string())?;
            let ce = masked_cross_entropy_loss(&z_ce, &active_targets[start..end], IGNORE_INDEX)
                .map_err(|e| e.to_string())?;
            let w_t = if is_tail {
                ce_w_tail.as_ref()
            } else {
                ce_w_full.as_ref()
            }
            .ok_or("missing hoisted CE weight tensor")?;
            add_loss_dev(&ce.tensor, w_t)?;
            if track_grad {
                let seed = if is_tail {
                    ce_seed_tail.as_ref()
                } else {
                    ce_seed_full.as_ref()
                }
                .ok_or("missing hoisted CE seed tensor")?
                .clone();
                ce.backward_with_seed(seed).map_err(|e| e.to_string())?;
                let g = z_ce.grad().ok_or("CE loss missing logit gradient")?;
                d_logits = Some(match d_logits {
                    Some(acc) => coeus_ops::add(&acc, &g, &backend).map_err(|e| e.to_string())?,
                    None => g,
                });
            }
        }

        if cfg.kd_weight > 0.0 {
            if let Some((ref ids, ref lps, k)) = active_teacher {
                let z_kd = Var::new(logits_val.clone(), track_grad).map_err(|e| e.to_string())?;
                let z_kd_eff = if let Some(ref unit_norm) = lskd_norm {
                    standardize_logits_rows_with_norm(&z_kd, unit_norm)?
                } else {
                    z_kd.clone()
                };
                let kd = distillation_kl_loss_sparse_topk(
                    &z_kd_eff,
                    &ids[start * k..end * k],
                    &lps[start * k..end * k],
                    k,
                    cfg.temperature,
                    cfg.divergence,
                    Some(chunk_mask),
                )
                .map_err(|e| e.to_string())?;
                let w_t = if is_tail {
                    kd_w_tail.as_ref()
                } else {
                    kd_w_full.as_ref()
                }
                .ok_or("missing hoisted KD weight tensor")?;
                add_loss_dev(&kd.tensor, w_t)?;
                if track_grad {
                    let seed = if is_tail {
                        kd_seed_tail.as_ref()
                    } else {
                        kd_seed_full.as_ref()
                    }
                    .ok_or("missing hoisted KD seed tensor")?
                    .clone();
                    kd.backward_with_seed(seed).map_err(|e| e.to_string())?;
                    let g = z_kd.grad().ok_or("KD loss missing logit gradient")?;
                    d_logits = Some(match d_logits {
                        Some(acc) => {
                            coeus_ops::add(&acc, &g, &backend).map_err(|e| e.to_string())?
                        }
                        None => g,
                    });
                }
            }
        }

        // Only project anchor_hidden AFTER CE and KD graphs have been dropped.
        if cfg.anchor_kl_weight > 0.0 {
            if let Some(ref af) = anchor_active {
                let anchor_logits = {
                    let _g = no_grad_guard();
                    let a_slice = af.slice(&[(start, end), (0, d)]);
                    let a_var = Var::new(a_slice, false).map_err(|e| e.to_string())?;
                    model
                        .project_lm_head(&a_var)
                        .map_err(|e| e.to_string())?
                        .tensor
                };
                let z_anc = Var::new(logits_val.clone(), track_grad).map_err(|e| e.to_string())?;
                let anc = distillation_kl_loss_dense(
                    &z_anc,
                    &anchor_logits,
                    1.0,
                    DivergenceKind::ForwardKl,
                    Some(chunk_mask),
                )
                .map_err(|e| e.to_string())?;
                let w_t = if is_tail {
                    anc_w_tail.as_ref()
                } else {
                    anc_w_full.as_ref()
                }
                .ok_or("missing hoisted Anchor-KL weight tensor")?;
                add_loss_dev(&anc.tensor, w_t)?;
                if track_grad {
                    let seed = if is_tail {
                        anc_seed_tail.as_ref()
                    } else {
                        anc_seed_full.as_ref()
                    }
                    .ok_or("missing hoisted Anchor-KL seed tensor")?
                    .clone();
                    anc.backward_with_seed(seed).map_err(|e| e.to_string())?;
                    let g = z_anc
                        .grad()
                        .ok_or("Anchor-KL loss missing logit gradient")?;
                    d_logits = Some(match d_logits {
                        Some(acc) => {
                            coeus_ops::add(&acc, &g, &backend).map_err(|e| e.to_string())?
                        }
                        None => g,
                    });
                }
            }
        }
        drop(logits_val);

        if track_grad {
            if let Some(d_seed) = d_logits {
                chunk_logits
                    .backward_with_seed(d_seed)
                    .map_err(|e| e.to_string())?;
                let h_grad = h_var.grad().ok_or("chunk hidden missing gradient")?;
                grad_tensors.push(h_grad);
            } else {
                grad_tensors
                    .push(Tensor::zeros_on([chunk_len, d], &backend).map_err(|e| e.to_string())?);
            }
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
        let active_grad = if grad_tensors.len() == 1 {
            grad_tensors.pop().ok_or("missing active gradient chunk")?
        } else {
            let refs: Vec<&Tensor<T, B>> = grad_tensors.iter().collect();
            coeus_ops::cat_on_device(&refs, 0).map_err(|e| e.to_string())?
        };
        let scattered = coeus_ops::embedding_backward_on_device(
            &active_grad,
            &active_idx_tensor,
            total_tokens,
            None,
            &backend,
        )
        .map_err(|e| e.to_string())?;
        ensure_compact_contiguous_device(&scattered, &backend)?.reshape(shape)
    } else {
        Tensor::zeros_on(shape, &backend).map_err(|e| e.to_string())?
    };
    Ok((total_loss_f64, grad_tensor))
}
