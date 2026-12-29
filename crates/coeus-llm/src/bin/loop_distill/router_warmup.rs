use super::args::LoopDistillArgs;
use crate::write_line;
use coeus_llm::distill::{
    evaluate_retention_vs_teacher, run_router_oracle_warmup, RouterOracleConfig,
};
use coeus_llm::{CausalLm, LoopedCausalLm, LoopedDistillSample};

pub(crate) type PreparedSample<B> = (
    LoopedDistillSample,
    Option<Vec<coeus_tensor::Tensor<f32, B>>>,
);

pub(crate) fn maybe_eval_retention<B>(
    args: &LoopDistillArgs,
    teacher_opt: Option<&CausalLm<f32, B>>,
    model: &LoopedCausalLm<f32, B>,
    prepared: &[PreparedSample<B>],
    non_reinforced_seqs: &[Vec<usize>],
    label: &str,
    prev_kl: Option<(f64, Option<f64>)>,
) -> Result<Option<(f64, Option<f64>)>, String>
where
    B: coeus_ops::BackendOps<f32>
        + coeus_nn::SdpAttentionDispatch<f32>
        + coeus_ops::AttentionOps<f32>
        + coeus_ops::RotateHalfOps<f32>
        + coeus_ops::RandomInitOps<f32>
        + coeus_ops::CatOps<f32>
        + coeus_ops::EmbeddingOps<f32>
        + coeus_ops::BatchControlOps
        + Default
        + 'static,
{
    if !args.retention_eval {
        return Ok(None);
    }
    let Some(teacher) = teacher_opt else {
        return Ok(None);
    };
    let cal_seqs: Vec<Vec<usize>> = prepared
        .iter()
        .take(4)
        .map(|(s, _)| {
            let mut seq = s.input_ids.clone();
            if seq.len() > 128 {
                seq.truncate(128);
            }
            seq
        })
        .collect();
    let m = evaluate_retention_vs_teacher(teacher, model, &cal_seqs)?;
    if let Some((p_dom, _)) = prev_kl {
        write_line(&format!(
            "{label} retention (in-domain): KL={:.5} (delta={:+.5}) NLL={:.5} tokens={}",
            m.mean_kl,
            m.mean_kl - p_dom,
            m.mean_nll,
            m.tokens
        ))
        .map_err(|e| e.to_string())?;
    } else {
        write_line(&format!(
            "{label} retention (in-domain): KL={:.5} NLL={:.5} tokens={}",
            m.mean_kl, m.mean_nll, m.tokens
        ))
        .map_err(|e| e.to_string())?;
    }
    let nr_kl = if non_reinforced_seqs.is_empty() {
        None
    } else {
        let nr = evaluate_retention_vs_teacher(teacher, model, non_reinforced_seqs)?;
        if let Some((_, Some(p_nr))) = prev_kl {
            write_line(&format!(
                "{label} retention (non-reinforced): KL={:.5} (delta={:+.5}) NLL={:.5} tokens={}",
                nr.mean_kl,
                nr.mean_kl - p_nr,
                nr.mean_nll,
                nr.tokens
            ))
            .map_err(|e| e.to_string())?;
        } else {
            write_line(&format!(
                "{label} retention (non-reinforced): KL={:.5} NLL={:.5} tokens={}",
                nr.mean_kl, nr.mean_nll, nr.tokens
            ))
            .map_err(|e| e.to_string())?;
        }
        Some(nr.mean_kl)
    };
    Ok(Some((m.mean_kl, nr_kl)))
}

pub(crate) fn resolve_router_warmup_lr(args: &LoopDistillArgs) -> f64 {
    args.router_warmup_lr
        .unwrap_or_else(|| (args.lr * 40.0).clamp(5e-4, 2e-3))
}

pub(crate) fn maybe_run_router_warmup<B>(
    args: &LoopDistillArgs,
    model: &mut LoopedCausalLm<f32, B>,
    prepared: &[PreparedSample<B>],
) -> Result<(), String>
where
    B: coeus_ops::BackendOps<f32>
        + coeus_nn::SdpAttentionDispatch<f32>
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
    if args.router_warmup_steps == 0 || prepared.is_empty() {
        return Ok(());
    }
    let samples: Vec<LoopedDistillSample> = prepared.iter().map(|(s, _)| s.clone()).collect();
    let default_kd = if args.scratch { 0.0 } else { 1.0 };
    let warmup_kd = match args.kd_weight {
        Some(w) if w > 0.0 => w,
        _ => default_kd,
    };
    let wcfg = RouterOracleConfig {
        oracle_weight: args.router_oracle_weight,
        warmup_steps: args.router_warmup_steps,
        soft_to_sparse: args.soft_to_sparse,
        warmup_lr: resolve_router_warmup_lr(args),
        kd_weight: warmup_kd.max(0.0),
        temperature: 2.0,
        max_grad_norm: 1.0,
    };
    write_line(&format!(
        "--- Stage 0: Router Warmup (steps={}, kd_w={:.2}, aux_w={:.3}, soft_to_sparse={}, lr={:.1e}) ---",
        wcfg.warmup_steps, wcfg.kd_weight, wcfg.oracle_weight, wcfg.soft_to_sparse, wcfg.warmup_lr
    ))
    .map_err(|e| e.to_string())?;
    let hist = run_router_oracle_warmup(
        model,
        &samples,
        &wcfg,
        args.freeze_backbone || args.freeze_routed_experts,
    )?;
    for (i, m) in hist.iter().enumerate() {
        let step = i + 1;
        if step == 1 || step == hist.len() || step.is_multiple_of(4) {
            let tag = if m.used_ce_fallback { "ce" } else { "kd" };
            write_line(&format!(
                "  rwarmup {:>3}: loss={:.4} {tag}={:.4} aux={:.4} alpha={:.2} gnorm={:.3}",
                step, m.total_loss, m.kd_loss, m.oracle_loss, m.soft_alpha, m.grad_norm
            ))
            .map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}
