//! 4-axis teacher-oracle router distillation, frozen-backbone retention evaluation
//! (`KL(teacher || student)` and student NLL), and router-only warmup with linear
//! soft-to-sparse annealing.

use crate::looped::LoopedCausalLm;
use crate::model::CausalLm;
use crate::LoopedDistillSample;
use coeus_autograd::{
    distillation_kl_loss_sparse_topk, masked_cross_entropy_loss, no_grad_guard, DivergenceKind,
    Var,
};
use coeus_core::{FloatElement, NumericElement};
use coeus_optim::{AdamW, AdamWParamGroup, Optimizer};
use coeus_tensor::Tensor;

/// Configuration for 4-axis router oracle distillation & warmup.
#[derive(Debug, Clone)]
pub struct RouterOracleConfig {
    /// Weight on the combined 4-axis router oracle loss (`0.0` disables).
    pub oracle_weight: f64,
    /// Number of frozen-backbone router-only warmup steps (`0` skips warmup).
    pub warmup_steps: usize,
    /// Enable linear `soft_to_sparse_alpha` annealing (`0.0 -> 1.0`) during warmup.
    pub soft_to_sparse: bool,
    /// Learning rate for router-only warmup steps.
    pub warmup_lr: f64,
    /// Weight on teacher-logit forward KL during warmup (`1.0` default).
    pub kd_weight: f64,
    /// Softmax temperature `T` for teacher-logit KL during warmup.
    pub temperature: f64,
    /// Maximum L2 gradient norm clipping threshold during warmup.
    pub max_grad_norm: f64,
}

impl Default for RouterOracleConfig {
    fn default() -> Self {
        Self {
            oracle_weight: 0.25,
            warmup_steps: 0,
            soft_to_sparse: false,
            warmup_lr: 2e-3,
            kd_weight: 1.0,
            temperature: 1.0,
            max_grad_norm: 1.0,
        }
    }
}

/// Metrics returned by [`evaluate_retention_vs_teacher`].
#[derive(Debug, Clone, Copy, Default)]
pub struct RetentionEvalMetrics {
    /// Mean token-level `KL(p_teacher || p_student)` over calibration tokens.
    pub mean_kl: f64,
    /// Mean student next-token cross-entropy NLL over calibration tokens.
    pub mean_nll: f64,
    /// Number of calibration token positions evaluated.
    pub tokens: usize,
}

/// Telemetry emitted during one router warmup step.
#[derive(Debug, Clone, Copy, Default)]
pub struct RouterOracleStepMetrics {
    /// Total warmup objective (`kd + oracle`).
    pub total_loss: f64,
    /// Teacher-logit forward KL (or CE fallback) component.
    pub kd_loss: f64,
    /// 4-axis oracle aux/stability loss component.
    pub oracle_loss: f64,
    /// Active `soft_to_sparse_alpha` used on this step.
    pub soft_alpha: f64,
    /// L2 gradient norm across trainable router parameters.
    pub grad_norm: f64,
}

#[inline]
fn scalar_var<B>(v: f64, backend: &B) -> Result<Var<f32, B>, String>
where
    B: coeus_ops::BackendOps<f32> + Default,
{
    Var::new(
        Tensor::full_on([1], v as f32, backend).map_err(|e| e.to_string())?,
        false,
    )
    .map_err(|e| e.to_string())
}

#[inline]
fn scalar_value<B>(v: &Var<f32, B>) -> Result<f64, String>
where
    B: coeus_ops::BackendOps<f32> + Default,
{
    Ok(v.tensor
        .to_vec()
        .map_err(|e| e.to_string())?
        .first()
        .map_or(0.0, |&x| f64::from(x)))
}

fn add_opt_loss<B>(acc: &mut Option<Var<f32, B>>, term: Var<f32, B>) -> Result<(), String>
where
    B: coeus_ops::BackendOps<f32> + Default,
{
    *acc = Some(match acc.take() {
        Some(prev) => coeus_autograd::add(&prev, &term).map_err(|e| e.to_string())?,
        None => term,
    });
    Ok(())
}

/// Compute differentiable KL-to-target alignment between live slot probabilities `[T, S]`
/// and a detached oracle target distribution `[T, S]` (`KL(target || probs)`).
///
/// # Errors
///
/// Returns an error string on shape mismatch or backend failure.
pub fn compute_router_oracle_loss<B>(
    live_probs: &Var<f32, B>,
    oracle_target: &[f32],
) -> Result<Var<f32, B>, String>
where
    B: coeus_ops::BackendOps<f32> + Default,
{
    let shape = live_probs.tensor.shape();
    if oracle_target.len() != live_probs.tensor.numel() {
        return Err(format!(
            "compute_router_oracle_loss length mismatch: probs={} target={}",
            live_probs.tensor.numel(),
            oracle_target.len()
        ));
    }
    let backend = B::default();
    let tgt_t = Tensor::from_slice_on(shape, oracle_target, &backend).map_err(|e| e.to_string())?;
    let tgt_v = Var::new(tgt_t, false).map_err(|e| e.to_string())?;
    let eps = scalar_var(1e-6, &backend)?;
    let safe_p = coeus_autograd::add(live_probs, &eps).map_err(|e| e.to_string())?;
    let ln_p = coeus_autograd::log(&safe_p).map_err(|e| e.to_string())?;
    let safe_t = coeus_autograd::add(&tgt_v, &eps).map_err(|e| e.to_string())?;
    let ln_t = coeus_autograd::log(&safe_t).map_err(|e| e.to_string())?;
    let diff = coeus_autograd::sub(&ln_t, &ln_p).map_err(|e| e.to_string())?;
    let term = coeus_autograd::mul(&tgt_v, &diff).map_err(|e| e.to_string())?;
    coeus_autograd::mean(&term).map_err(|e| e.to_string())
}

/// Build a detached uniform/energy-weighted oracle target `[num_slots]` from per-slot
/// activation energies `energies`, sharpened by temperature `temp > 0`.
#[must_use]
pub fn energy_oracle_distribution(energies: &[f64], temp: f64) -> Vec<f32> {
    if energies.is_empty() {
        return Vec::new();
    }
    let inv_t = 1.0 / temp.max(1e-3);
    let max_e = energies.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = energies
        .iter()
        .map(|&e| ((e - max_e) * inv_t).clamp(-40.0, 0.0).exp())
        .collect();
    let sum: f64 = exps.iter().sum();
    if sum <= 0.0 || !sum.is_finite() {
        return vec![1.0 / (energies.len() as f32); energies.len()];
    }
    exps.into_iter().map(|v| (v / sum) as f32).collect()
}

/// Evaluate mean token `KL(p_teacher || p_student)` and student next-token NLL
/// on `token_seqs` (strictly under `no_grad_guard()`), chunking LM-head projections
/// to stay within Metal's 1D dispatch and 128 MiB binding limits.
///
/// # Errors
///
/// Returns an error string if forward passes fail or shapes mismatch.
pub fn evaluate_retention_vs_teacher<B>(
    teacher: &CausalLm<f32, B>,
    student: &LoopedCausalLm<f32, B>,
    token_seqs: &[Vec<usize>],
) -> Result<RetentionEvalMetrics, String>
where
    B: coeus_nn::SdpAttentionDispatch<f32>
        + coeus_ops::AttentionOps<f32>
        + coeus_ops::RotateHalfOps<f32>
        + coeus_ops::RandomInitOps<f32>
        + coeus_ops::CatOps<f32>
        + coeus_ops::EmbeddingOps<f32>
        + coeus_ops::BatchControlOps
        + Default
        + 'static,
{
    let _ng = no_grad_guard();
    let backend = B::default();
    let vocab = teacher.config.vocab_size;
    let t_dim = teacher.config.hidden_size;
    let s_dim = student.config.base.hidden_size;
    let chunk_toks = (8_388_608 / vocab.max(1)).clamp(1, 32);

    let mut sum_kl = 0.0_f64;
    let mut sum_nll = 0.0_f64;
    let mut total_tok = 0usize;

    for seq in token_seqs {
        if seq.len() < 2 {
            continue;
        }
        let inputs = &seq[..seq.len() - 1];
        let targets = &seq[1..];
        let n = inputs.len();
        let ids_u32: Vec<u32> = inputs
            .iter()
            .map(|&id| u32::try_from(id).map_err(|_| format!("token id {id} overflows u32")))
            .collect::<Result<_, _>>()?;
        let inp_t = Tensor::from_slice_on([1, n], &ids_u32, &backend).map_err(|e| e.to_string())?;
        let (t_hid_v, _) = teacher
            .forward_hidden_with_taps_u32(&inp_t, 0, &[])
            .map_err(|e| e.to_string())?;
        let t_hid_flat = t_hid_v
            .tensor
            .to_contiguous_on(&backend)
            .map_err(|e| e.to_string())?
            .reshape([n, t_dim]);

        let s_aux = student.forward_with_hidden_taps_and_aux(inputs, 1, 0, None)?;
        let s_hid_flat = s_aux
            .hidden
            .tensor
            .to_contiguous_on(&backend)
            .map_err(|e| e.to_string())?
            .reshape([n, s_dim]);

        let mut c0 = 0usize;
        while c0 < n {
            let c1 = (c0 + chunk_toks).min(n);
            let t_h_chunk = Var::new(t_hid_flat.slice(&[(c0, c1), (0, t_dim)]), false)
                .map_err(|e| e.to_string())?;
            let t_logits_v = teacher
                .project_lm_head(&t_h_chunk)
                .map_err(|e| e.to_string())?;
            let t_logits = t_logits_v
                .tensor
                .host_cow_on(&backend)
                .map_err(|e| e.to_string())?;

            let s_h_chunk = Var::new(s_hid_flat.slice(&[(c0, c1), (0, s_dim)]), false)
                .map_err(|e| e.to_string())?;
            let s_logits_v = student
                .project_lm_head(&s_h_chunk)
                .map_err(|e| e.to_string())?;
            let s_logits = s_logits_v
                .tensor
                .host_cow_on(&backend)
                .map_err(|e| e.to_string())?;

            for local in 0..(c1 - c0) {
                let tgt = targets[c0 + local];
                if tgt >= vocab {
                    continue;
                }
                let base = local * vocab;
                let tr = &t_logits[base..base + vocab];
                let sr = &s_logits[base..base + vocab];
                let t_max = tr.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let s_max = sr.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let t_sum: f64 = tr.iter().map(|&v| f64::from(v - t_max).exp()).sum();
                let s_sum: f64 = sr.iter().map(|&v| f64::from(v - s_max).exp()).sum();
                let t_lse = f64::from(t_max) + t_sum.ln();
                let s_lse = f64::from(s_max) + s_sum.ln();
                let mut kl = 0.0_f64;
                for v in 0..vocab {
                    let lt = f64::from(tr[v]) - t_lse;
                    let ls = f64::from(sr[v]) - s_lse;
                    let pt = lt.exp();
                    kl += pt * (lt - ls);
                }
                let nll = -(f64::from(sr[tgt]) - s_lse);
                if kl.is_finite() && nll.is_finite() {
                    sum_kl += kl.max(0.0);
                    sum_nll += nll;
                    total_tok += 1;
                }
            }
            c0 = c1;
        }
    }
    let denom = total_tok.max(1) as f64;
    Ok(RetentionEvalMetrics {
        mean_kl: sum_kl / denom,
        mean_nll: sum_nll / denom,
        tokens: total_tok,
    })
}

/// Run frozen-backbone router-only warmup over `samples` using chunked teacher top-K
/// logit KL plus 4-axis router oracle/aux/stability loss and linear
/// `soft_to_sparse_alpha` annealing (`0.0 -> 1.0`).
///
/// Updates model weights in place via `AdamW::step_external`, updates DeepSeek-V3
/// load-balance biases outside autograd, restores `soft_to_sparse_alpha = 1.0`, and
/// unfreezes transformer blocks afterward (unless `keep_backbone_frozen == true`).
///
/// # Errors
///
/// Returns an error string on forward/backward/optimizer failure.
#[allow(clippy::too_many_lines)]
pub fn run_router_oracle_warmup<B>(
    model: &mut LoopedCausalLm<f32, B>,
    samples: &[LoopedDistillSample],
    cfg: &RouterOracleConfig,
    keep_backbone_frozen: bool,
) -> Result<Vec<RouterOracleStepMetrics>, String>
where
    B: coeus_nn::SdpAttentionDispatch<f32>
        + coeus_ops::AttentionOps<f32>
        + coeus_ops::RotateHalfOps<f32>
        + coeus_ops::RandomInitOps<f32>
        + coeus_ops::OptimizerOps<f32>
        + coeus_ops::CatOps<f32>
        + coeus_ops::EmbeddingOps<f32>
        + coeus_ops::BatchControlOps
        + Default
        + 'static,
{
    if cfg.warmup_steps == 0 || samples.is_empty() {
        return Ok(Vec::new());
    }
    model.freeze_for_router_warmup()?;
    let params = model.trainable_named_parameters();
    if params.is_empty() {
        if !keep_backbone_frozen {
            model.unfreeze_transformer_blocks()?;
        }
        return Ok(Vec::new());
    }
    let backend = B::default();
    let param_count = params.len();
    let mut opt = AdamW::from_groups(
        vec![AdamWParamGroup {
            params,
            lr: cfg.warmup_lr as f32,
            weight_decay: 0.0,
        }],
        0.9,
        0.95,
        1e-8,
    )
    .map_err(|e| e.to_string())?;
    let placeholder = Tensor::zeros_on([1], &backend).map_err(|e| e.to_string())?;
    for p in &mut opt.params {
        p.var.tensor = placeholder.clone();
    }

    let vocab = model.config.base.vocab_size;
    let chunk_toks = (8_388_608 / vocab.max(1)).clamp(1, 32);
    let temp = cfg.temperature.max(1e-3);
    let steps = cfg.warmup_steps;
    let mut history = Vec::with_capacity(steps);

    for step in 0..steps {
        let alpha = if cfg.soft_to_sparse {
            if steps <= 1 {
                1.0
            } else {
                (step as f64) / ((steps - 1) as f64)
            }
        } else {
            1.0
        };
        model.set_soft_to_sparse_alpha(alpha);
        let sample = &samples[step % samples.len()];
        let seq = sample.input_ids.len();
        if seq == 0 || sample.target_ids.len() != seq || sample.assistant_mask.len() != seq {
            return Err("RouterOracle warmup sample length mismatch or empty sequence".to_owned());
        }
        opt.zero_grad().map_err(|e| e.to_string())?;

        let masked_targets: Vec<usize> = sample
            .target_ids
            .iter()
            .zip(sample.assistant_mask.iter())
            .map(|(&t, &m)| if m { t } else { usize::MAX })
            .collect();
        let total_active = sample.assistant_mask.iter().filter(|&&m| m).count();

        let mut inner_err: Option<String> = None;
        let batch_res = backend.with_batch(|_| {
            let step_res: Result<_, String> = (|| {
                let aux = model.forward_with_hidden_taps_and_aux(&sample.input_ids, 1, 0, None)?;
                let d_model = aux.hidden.tensor.shape()[2];
                let mut kd_var: Option<Var<f32, B>> = None;

                if total_active > 0 && cfg.kd_weight > 0.0 {
                    let active_f64 = <f64 as FloatElement>::from_count(total_active);
                    let mut c0 = 0usize;
                    while c0 < seq {
                        let c1 = (c0 + chunk_toks).min(seq);
                        let chunk_mask = &sample.assistant_mask[c0..c1];
                        let chunk_active = chunk_mask.iter().filter(|&&m| m).count();
                        if chunk_active == 0 {
                            c0 = c1;
                            continue;
                        }
                        let clen = c1 - c0;
                        let frac = <f64 as FloatElement>::from_count(chunk_active) / active_f64;
                        let h_chunk =
                            coeus_autograd::slice(&aux.hidden, &[(0, 1), (c0, c1), (0, d_model)])
                                .map_err(|e| e.to_string())?;
                        let h_2d = coeus_autograd::reshape(&h_chunk, [clen, d_model])
                            .map_err(|e| e.to_string())?;
                        let logits_chunk =
                            model.project_lm_head(&h_2d).map_err(|e| e.to_string())?;

                        let raw = if let (Some(ref t_ids), Some(ref t_lps)) =
                            (&sample.teacher_top_ids, &sample.teacher_top_logprobs)
                        {
                            if sample.top_k > 0 {
                                let k = sample.top_k;
                                distillation_kl_loss_sparse_topk(
                                    &logits_chunk,
                                    &t_ids[c0 * k..c1 * k],
                                    &t_lps[c0 * k..c1 * k],
                                    k,
                                    temp,
                                    DivergenceKind::ForwardKl,
                                    Some(chunk_mask),
                                )
                                .map_err(|e| e.to_string())?
                            } else {
                                masked_cross_entropy_loss(
                                    &logits_chunk,
                                    &masked_targets[c0..c1],
                                    usize::MAX,
                                )
                                .map_err(|e| e.to_string())?
                            }
                        } else {
                            masked_cross_entropy_loss(
                                &logits_chunk,
                                &masked_targets[c0..c1],
                                usize::MAX,
                            )
                            .map_err(|e| e.to_string())?
                        };
                        let w = scalar_var(cfg.kd_weight * frac, &backend)?;
                        let scaled =
                            coeus_autograd::mul(&raw, &w).map_err(|e| e.to_string())?;
                        add_opt_loss(&mut kd_var, scaled)?;
                        c0 = c1;
                    }
                }

                let mut oracle_var: Option<Var<f32, B>> = None;
                if cfg.oracle_weight > 0.0 {
                    let mut aux_sum: Option<Var<f32, B>> = None;
                    for term in [
                        aux.mol_budget_loss,
                        aux.mod_aux_loss,
                        aux.moh_aux_loss,
                        aux.moe_aux_loss,
                        aux.router_z_loss,
                    ] {
                        add_opt_loss(&mut aux_sum, term)?;
                    }
                    if let Some(s) = aux_sum {
                        let ow = scalar_var(cfg.oracle_weight, &backend)?;
                        let scaled =
                            coeus_autograd::mul(&s, &ow).map_err(|e| e.to_string())?;
                        oracle_var = Some(scaled);
                    }
                }

                let kd_v = match kd_var {
                    Some(ref v) => scalar_value(v)?,
                    None => 0.0,
                };
                let oracle_v = match oracle_var {
                    Some(ref v) => scalar_value(v)?,
                    None => 0.0,
                };
                let mut total_var: Option<Var<f32, B>> = None;
                if let Some(kv) = kd_var {
                    add_opt_loss(&mut total_var, kv)?;
                }
                if let Some(ov) = oracle_var {
                    add_opt_loss(&mut total_var, ov)?;
                }
                let loss_var = total_var.ok_or_else(|| "no warmup loss terms active".to_owned())?;
                let total_v = scalar_value(&loss_var)?;
                loss_var.backward().map_err(|e| e.to_string())?;
                Ok((
                    total_v,
                    kd_v,
                    oracle_v,
                    aux.moh_slot_loads,
                    aux.moe_slot_loads,
                ))
            })();
            match step_res {
                Ok(v) => Ok(Some(v)),
                Err(e) => {
                    inner_err = Some(e);
                    Ok(None)
                }
            }
        });
        let (total_val, kd_val, oracle_val, moh_loads, moe_loads) = match (inner_err, batch_res) {
            (Some(err), _) => return Err(err),
            (None, Err(e)) => return Err(e.to_string()),
            (None, Ok(Some(v))) => v,
            (None, Ok(None)) => {
                return Err("router warmup batch returned no result".to_owned());
            }
        };

        let grad_norm_t = opt
            .clip_grad_norm(cfg.max_grad_norm as f32)
            .map_err(|e| e.to_string())?;
        let gnorm = f32::to_f64(grad_norm_t);
        if gnorm.is_finite() {
            let mut live_vars = model.trainable_vars_mut();
            if live_vars.len() != param_count {
                return Err(format!(
                    "router warmup trainable param mismatch: model={}, opt={param_count}",
                    live_vars.len()
                ));
            }
            opt.step_external(&mut live_vars)
                .map_err(|e| e.to_string())?;
        }
        model.update_load_balance_biases(&moh_loads, &moe_loads);
        history.push(RouterOracleStepMetrics {
            total_loss: total_val,
            kd_loss: kd_val,
            oracle_loss: oracle_val,
            soft_alpha: alpha,
            grad_norm: gnorm,
        });
    }

    model.set_soft_to_sparse_alpha(1.0);
    if !keep_backbone_frozen {
        model.unfreeze_transformer_blocks()?;
    }
    Ok(history)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::CausalLmConfig;
    use crate::looped::{LoopInitStrategy, LoopedConfig};
    use coeus_core::MoiraiBackend;
    use coeus_nn::{MixtureOfHeadsConfig, MoeConfig, MoeUpcycleStrategy};

    #[test]
    fn energy_oracle_distribution_normalizes_and_sharpens() {
        let uniform = energy_oracle_distribution(&[1.0, 1.0, 1.0, 1.0], 1.0);
        assert_eq!(uniform.len(), 4);
        let sum: f32 = uniform.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
        assert!((uniform[0] - 0.25).abs() < 1e-5);

        let sharp = energy_oracle_distribution(&[0.0, 2.0, 0.0], 0.5);
        assert!(sharp[1] > 0.9);
        assert!((sharp.iter().sum::<f32>() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn compute_router_oracle_loss_zero_at_match_and_backprops() {
        let backend = MoiraiBackend::default();
        let probs = Var::new(
            Tensor::from_slice_on([1, 4], &[0.1_f32, 0.4, 0.2, 0.3], &backend)
                .expect("probs tensor"),
            true,
        )
        .expect("probs var");
        let loss_same =
            compute_router_oracle_loss(&probs, &[0.1, 0.4, 0.2, 0.3]).expect("same kl");
        let v_same = loss_same.tensor.to_vec().expect("to_vec")[0];
        assert!(v_same.abs() < 1e-5, "expected ~0 KL, got {v_same}");

        let loss_diff =
            compute_router_oracle_loss(&probs, &[0.7, 0.1, 0.1, 0.1]).expect("diff kl");
        let v_diff = loss_diff.tensor.to_vec().expect("to_vec")[0];
        assert!(v_diff > 0.1, "expected positive KL, got {v_diff}");
        loss_diff.backward().expect("backward");
        let g = probs.grad().expect("grad").to_vec().expect("g vec");
        assert!(g[0] < 0.0, "expected negative grad on under-weighted slot 0, got {g:?}");
    }

    #[test]
    fn retention_eval_and_router_warmup_keep_backbone_frozen() {
        let mut base = CausalLmConfig::tiny_scratch(259);
        base.num_hidden_layers = 4;
        base.num_attention_heads = 4;
        base.num_key_value_heads = 2;
        base.head_dim = 16;
        base.hidden_size = 64;
        base.intermediate_size = 128;
        let teacher = CausalLm::<f32, MoiraiBackend>::new(base.clone(), 11).expect("teacher");
        let mut moe = MoeConfig::with_shared_expert(2, 1, 64, 64);
        moe.router.mlp_hidden = Some(16);
        moe.router.use_bias = true;
        let looped_cfg = LoopedConfig {
            base,
            prelude_layers: 1,
            core_blocks: 1,
            num_loops: 2,
            coda_layers: 1,
            shared_kv_across_loops: true,
            use_prelude_injection: true,
            log_length_scale_alpha: 0.1,
            rope_table_cap: 256,
            mol: crate::looped::MolConfig {
                target_avg_loops: 1.5,
                ..crate::looped::MolConfig::default()
            },
            mod_cfg: crate::looped::ModConfig::default(),
            moh: Some(MixtureOfHeadsConfig::kv_grouped(2, 1, 1)),
            moe: Some(moe),
            moe_upcycle: MoeUpcycleStrategy::ClusteredSplit,
        };
        let mut student = LoopedCausalLm::<f32, MoiraiBackend>::from_causal_lm(
            &teacher,
            looped_cfg,
            LoopInitStrategy::StridedFirst,
            0,
            7,
        )
        .expect("student");
        let seq = vec![1usize, 5, 12, 3, 9, 2, 7];
        let pre = evaluate_retention_vs_teacher(&teacher, &student, &[seq.clone()])
            .expect("pre retention");
        assert!(pre.tokens == seq.len() - 1);
        assert!(pre.mean_kl.is_finite() && pre.mean_nll.is_finite());

        // Snapshot backbone weight before warmup.
        let bb_before = student.prelude[0]
            .self_attn
            .q_proj
            .weight
            .tensor
            .to_vec()
            .expect("q before");

        let sample = LoopedDistillSample {
            input_ids: seq[..seq.len() - 1].to_vec(),
            target_ids: seq[1..].to_vec(),
            assistant_mask: vec![true; seq.len() - 1],
            teacher_top_ids: None,
            teacher_top_logprobs: None,
            top_k: 0,
            anchor_top_ids: None,
            anchor_top_logprobs: None,
            anchor_top_k: 0,
        };
        let cfg = RouterOracleConfig {
            warmup_steps: 3,
            soft_to_sparse: true,
            oracle_weight: 0.1,
            warmup_lr: 5e-3,
            ..RouterOracleConfig::default()
        };
        let hist = run_router_oracle_warmup(&mut student, &[sample], &cfg, true).expect("warmup");
        assert_eq!(hist.len(), 3);
        assert!((hist[0].soft_alpha - 0.0).abs() < 1e-6);
        assert!((hist[2].soft_alpha - 1.0).abs() < 1e-6);
        assert!(hist.iter().all(|m| m.total_loss.is_finite()));

        let bb_after = student.prelude[0]
            .self_attn
            .q_proj
            .weight
            .tensor
            .to_vec()
            .expect("q after");
        assert_eq!(bb_before, bb_after, "backbone must remain strictly frozen during warmup");
    }

    #[test]
    fn causal_mod_predictor_bce_and_sparse_decode_skip() {
        let mut base = CausalLmConfig::tiny_scratch(259);
        base.num_hidden_layers = 4;
        base.num_attention_heads = 4;
        base.num_key_value_heads = 2;
        base.head_dim = 16;
        base.hidden_size = 64;
        base.intermediate_size = 128;
        let teacher = CausalLm::<f32, MoiraiBackend>::new(base.clone(), 13).expect("teacher");
        let looped_cfg = LoopedConfig {
            base,
            prelude_layers: 1,
            core_blocks: 1,
            num_loops: 2,
            coda_layers: 1,
            shared_kv_across_loops: true,
            use_prelude_injection: true,
            log_length_scale_alpha: 0.1,
            rope_table_cap: 256,
            mol: crate::looped::MolConfig {
                target_avg_loops: 1.5,
                ..crate::looped::MolConfig::default()
            },
            mod_cfg: crate::looped::ModConfig {
                enabled: true,
                capacity_ratio: 0.5,
                min_seq_len: 4,
                aux_loss_weight: 0.02,
                decode_threshold: 0.99,
                causal_predictor_weight: 0.25,
                sparse_decode: true,
            },
            moh: None,
            moe: None,
            moe_upcycle: MoeUpcycleStrategy::SplitWidth,
        };
        let mut student = LoopedCausalLm::<f32, MoiraiBackend>::from_causal_lm(
            &teacher,
            looped_cfg,
            LoopInitStrategy::StridedFirst,
            0,
            7,
        )
        .expect("student");
        // Verify causal MoD predictor BCE loss is finite and produces gradients on mod_routers.
        let aux = student
            .forward_with_hidden_taps_and_aux(&[1, 2, 3, 4, 5, 6, 7, 8], 1, 0, None)
            .expect("prefill mod");
        let bce_val = aux.mod_aux_loss.tensor.to_vec().expect("mod aux")[0];
        assert!(bce_val.is_finite() && bce_val > 0.0, "expected finite positive mod aux, got {bce_val}");
        aux.mod_aux_loss.backward().expect("mod aux backward");
        let g = student.mod_routers[0]
            .weight
            .grad()
            .expect("mod router grad")
            .to_vec()
            .expect("grad vec");
        assert!(g.iter().any(|&v| v.abs() > 0.0), "expected non-zero grad on mod_router");

        // Force router bias strongly negative so decode_threshold=0.99 skips loop >= 1.
        let backend = MoiraiBackend::default();
        student.mod_routers[0].bias = Some(
            Var::new(Tensor::full_on([1], -10.0_f32, &backend).expect("neg bias"), false)
                .expect("bias var"),
        );
        let g_cfg = crate::generate::GenerationConfig {
            max_new_tokens: 2,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            repetition_penalty: 1.0,
            min_p: 0.0,
            stop_token_ids: Vec::new(),
            seed: 1,
        };
        let gen = student
            .generate_with_metrics(&[1, 2, 3, 4], &g_cfg, 64)
            .expect("generate with sparse mod");
        assert!(
            gen.mod_tokens_skipped_pct > 0.0,
            "expected sparse_decode to skip tokens, got {}",
            gen.mod_tokens_skipped_pct
        );
    }
}
