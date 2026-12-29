//! Teacher-KL + 4-axis aux/stability router warmup, frozen-backbone retention
//! evaluation (`KL(teacher || student)` and student NLL), linear soft-to-sparse
//! annealing, and standalone per-token oracle KL helper [`compute_router_oracle_loss`].

use crate::looped::LoopedCausalLm;
use crate::model::CausalLm;
use crate::LoopedDistillSample;
use coeus_autograd::{
    distillation_kl_loss_sparse_topk, masked_cross_entropy_loss, no_grad_guard, DivergenceKind, Var,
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
    /// Enable `soft_to_sparse_alpha` annealing during warmup (linear `0.0 -> 1.0`
    /// over the first 75% of steps, then holding `1.0` for the final 25%).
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
    /// Teacher-logit forward KL (or CE fallback when `teacher_top_ids` is absent).
    pub kd_loss: f64,
    /// `true` when `kd_loss` fell back to masked cross-entropy.
    pub used_ce_fallback: bool,
    /// Combined 4-axis aux/stability loss component.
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
    let per_tok = coeus_autograd::sum_axis(&term, shape.len() - 1).map_err(|e| e.to_string())?;
    coeus_autograd::mean(&per_tok).map_err(|e| e.to_string())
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
    if student.config.base.vocab_size != vocab {
        return Err(format!(
            "evaluate_retention_vs_teacher vocab mismatch: teacher={vocab} student={}",
            student.config.base.vocab_size
        ));
    }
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
/// logit KL plus 4-axis router oracle/aux/stability loss and soft-to-sparse
/// annealing (linear `0.0 -> 1.0` over the first 75% of steps, then holding `1.0`
/// for the final 25% of steps).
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
    let prior_routed_grad: Vec<Vec<bool>> = model
        .prelude
        .iter()
        .chain(model.core.iter())
        .chain(model.coda.iter())
        .map(|blk| {
            blk.moe
                .as_ref()
                .map(|m| {
                    m.routed_experts
                        .iter()
                        .map(|e| e.gate_proj.weight.grad.is_some())
                        .collect()
                })
                .unwrap_or_default()
        })
        .collect();
    let restore_routed_grad = |m: &mut LoopedCausalLm<f32, B>| -> Result<(), String> {
        for (blk, flags) in m
            .prelude
            .iter_mut()
            .chain(m.core.iter_mut())
            .chain(m.coda.iter_mut())
            .zip(prior_routed_grad.iter())
        {
            if let Some(ref mut moe) = blk.moe {
                for (exp, &was_req) in moe.routed_experts.iter_mut().zip(flags.iter()) {
                    if !was_req {
                        exp.set_requires_grad(false)?;
                    }
                }
            }
        }
        Ok(())
    };
    model.freeze_for_router_warmup()?;
    let params = model.trainable_named_parameters();
    if params.is_empty() {
        model.restore_after_router_warmup(keep_backbone_frozen)?;
        if keep_backbone_frozen {
            restore_routed_grad(model)?;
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

    let loop_res: Result<(), String> = (|| {
        for step in 0..steps {
            let alpha = if cfg.soft_to_sparse {
                if steps <= 1 {
                    1.0
                } else {
                    let ramp_steps = ((steps * 3) / 4).max(1);
                    ((step as f64) / (ramp_steps as f64)).min(1.0)
                }
            } else {
                1.0
            };
            model.set_soft_to_sparse_alpha(alpha);
            let sample = &samples[step % samples.len()];
            let seq = sample.input_ids.len();
            if seq == 0 || sample.target_ids.len() != seq || sample.assistant_mask.len() != seq {
                return Err(
                    "RouterOracle warmup sample length mismatch or empty sequence".to_owned(),
                );
            }
            if cfg.kd_weight > 0.0 {
                match (&sample.teacher_top_ids, &sample.teacher_top_logprobs) {
                    (Some(ids), Some(lps)) if sample.top_k > 0 => {
                        if sample.top_k > vocab {
                            return Err(format!(
                                "sparse teacher top_k ({}) exceeds vocab_size ({vocab})",
                                sample.top_k
                            ));
                        }
                        let expected = seq
                            .checked_mul(sample.top_k)
                            .ok_or_else(|| "seq * top_k overflows usize".to_owned())?;
                        if ids.len() != expected || lps.len() != expected {
                            return Err(format!(
                                "sparse teacher top-K length mismatch: expected {expected} (seq={seq}, top_k={}), got ids={} logprobs={}",
                                sample.top_k,
                                ids.len(),
                                lps.len()
                            ));
                        }
                    }
                    (Some(ids), Some(lps)) if !ids.is_empty() || !lps.is_empty() => {
                        return Err(
                            "sparse teacher top_k must be > 0 when teacher_top_ids/logprobs are non-empty"
                                .to_owned(),
                        );
                    }
                    (Some(_), None) | (None, Some(_)) => {
                        return Err(
                            "sparse teacher_top_ids and teacher_top_logprobs must both be Some or both None"
                                .to_owned(),
                        );
                    }
                    _ => {}
                }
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
            let used_ce_fallback = sample.teacher_top_ids.is_none()
                || sample.teacher_top_logprobs.is_none()
                || sample.top_k == 0;
            let batch_res = backend.with_batch(|_| {
                let step_res: Result<_, String> = (|| {
                    let aux =
                        model.forward_with_hidden_taps_and_aux(&sample.input_ids, 1, 0, None)?;
                    let d_model = aux.hidden.tensor.shape()[2];
                    let mut kd_var: Option<Var<f32, B>> = None;

                    if cfg.kd_weight > 0.0 && (!used_ce_fallback || total_active > 0) {
                        let denom = if used_ce_fallback { total_active } else { seq };
                        let denom_f64 = <f64 as FloatElement>::from_count(denom);
                        let mut c0 = 0usize;
                        while c0 < seq {
                            let c1 = (c0 + chunk_toks).min(seq);
                            let chunk_mask = &sample.assistant_mask[c0..c1];
                            let chunk_active = if used_ce_fallback {
                                chunk_mask.iter().filter(|&&m| m).count()
                            } else {
                                c1 - c0
                            };
                            if chunk_active == 0 {
                                c0 = c1;
                                continue;
                            }
                            let clen = c1 - c0;
                            let frac = <f64 as FloatElement>::from_count(chunk_active) / denom_f64;
                            let h_chunk = coeus_autograd::slice(
                                &aux.hidden,
                                &[(0, 1), (c0, c1), (0, d_model)],
                            )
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
                                    // Full-sequence teacher-KL supervises both prompt/prefill and
                                    // assistant positions for MoH/MoE/MoL/MoD routing.
                                    distillation_kl_loss_sparse_topk(
                                        &logits_chunk,
                                        &t_ids[c0 * k..c1 * k],
                                        &t_lps[c0 * k..c1 * k],
                                        k,
                                        temp,
                                        DivergenceKind::ForwardKl,
                                        None,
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
                            let scaled = coeus_autograd::mul(&s, &ow).map_err(|e| e.to_string())?;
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
                    let loss_var =
                        total_var.ok_or_else(|| "no warmup loss terms active".to_owned())?;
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
            let (total_val, kd_val, oracle_val, moh_loads, moe_loads) = match (inner_err, batch_res)
            {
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
                used_ce_fallback,
                oracle_loss: oracle_val,
                soft_alpha: alpha,
                grad_norm: gnorm,
            });
        }
        Ok(())
    })();

    model.set_soft_to_sparse_alpha(1.0);
    model.restore_after_router_warmup(keep_backbone_frozen)?;
    if keep_backbone_frozen {
        restore_routed_grad(model)?;
    }
    loop_res?;
    Ok(history)
}

#[cfg(test)]
#[path = "router_oracle_tests.rs"]
mod tests;
