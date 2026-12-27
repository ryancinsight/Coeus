use super::args::LoopDistillArgs;
use crate::write_line;
use coeus_llm::distill::{
    evaluate_retention_vs_teacher, run_router_oracle_warmup, RouterOracleConfig,
};
use coeus_llm::{CausalLm, LoopedCausalLm, LoopedDistillSample};

pub(crate) fn maybe_run_retention_and_router_warmup<B>(
    args: &LoopDistillArgs,
    teacher_opt: Option<&CausalLm<f32, B>>,
    model: &mut LoopedCausalLm<f32, B>,
    prepared: &[(LoopedDistillSample, Option<Vec<coeus_tensor::Tensor<f32, B>>>)],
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

    let pre_kl = if args.retention_eval {
        if let Some(teacher) = teacher_opt {
            let m = evaluate_retention_vs_teacher(teacher, model, &cal_seqs)?;
            write_line(&format!(
                "Pre-warmup retention: KL={:.5} NLL={:.5} tokens={}",
                m.mean_kl, m.mean_nll, m.tokens
            ))
            .map_err(|e| e.to_string())?;
            Some(m.mean_kl)
        } else {
            None
        }
    } else {
        None
    };

    if args.router_warmup_steps > 0 && !prepared.is_empty() {
        let samples: Vec<LoopedDistillSample> = prepared.iter().map(|(s, _)| s.clone()).collect();
        let wcfg = RouterOracleConfig {
            oracle_weight: args.router_oracle_weight,
            warmup_steps: args.router_warmup_steps,
            soft_to_sparse: args.soft_to_sparse,
            warmup_lr: args.lr.max(1e-3),
            kd_weight: args.kd_weight.unwrap_or(1.0).max(0.0),
            temperature: 2.0,
            max_grad_norm: 1.0,
        };
        write_line(&format!(
            "--- Stage 0: Router-Oracle Warmup (steps={}, oracle_w={:.3}, soft_to_sparse={}, lr={:.1e}) ---",
            wcfg.warmup_steps, wcfg.oracle_weight, wcfg.soft_to_sparse, wcfg.warmup_lr
        ))
        .map_err(|e| e.to_string())?;
        let hist = run_router_oracle_warmup(model, &samples, &wcfg, args.freeze_backbone)?;
        for (i, m) in hist.iter().enumerate() {
            let step = i + 1;
            if step == 1 || step == hist.len() || step.is_multiple_of(4) {
                write_line(&format!(
                    "  rwarmup {:>3}: loss={:.4} kd={:.4} oracle={:.4} alpha={:.2} gnorm={:.3}",
                    step, m.total_loss, m.kd_loss, m.oracle_loss, m.soft_alpha, m.grad_norm
                ))
                .map_err(|e| e.to_string())?;
            }
        }
    }

    if args.retention_eval && args.router_warmup_steps > 0 {
        if let Some(teacher) = teacher_opt {
            let m = evaluate_retention_vs_teacher(teacher, model, &cal_seqs)?;
            let delta = pre_kl.map_or(0.0, |p| m.mean_kl - p);
            write_line(&format!(
                "Post-warmup retention: KL={:.5} (delta={:+.5}) NLL={:.5} tokens={}",
                m.mean_kl, delta, m.mean_nll, m.tokens
            ))
            .map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}
