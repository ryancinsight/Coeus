use super::args::LoopDistillArgs;
use super::eval::loop_distill_grpo_prompts;
use crate::{prepare_generate_inputs, write_line};
use coeus_llm::distill::{GrpoConfig, GrpoPrompt, GrpoTrainer, GrpoVerifierKind};
use coeus_llm::pipeline::LoadedTokenizer;
use coeus_llm::{ChatTemplate, LoopedCausalLm};

type GrpoStageBundle<Bk> = (
    Option<LoopedCausalLm<f32, Bk>>,
    Vec<(GrpoPrompt, Vec<usize>)>,
    Vec<usize>,
);

pub(crate) fn run_loop_distill_grpo_stage<B>(
    args: &LoopDistillArgs,
    model: &mut LoopedCausalLm<f32, B>,
    tokenizer: &LoadedTokenizer,
    resolved_template: ChatTemplate,
    default_stop_ids: &[usize],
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
    if args.grpo_steps == 0 {
        return Ok(());
    }
    let grpo_cfg = GrpoConfig {
        group_size: args.group_size,
        kl_beta: 0.04,
        clip_eps: 0.2,
        max_new_tokens: if args.scratch { 12 } else { 96 },
        temperature: 0.8,
        mol_budget_weight: 0.02,
        loop_efficiency_bonus: 0.15,
        lr: args.lr * 0.25,
        grad_clip: 1.0,
        top_k_cap: 32,
    };
    let mut grpo = GrpoTrainer::new(model, grpo_cfg, 123)?;
    let (ref_model_opt, prompts, stop_ids): GrpoStageBundle<B> = if args.scratch {
        let gp = GrpoPrompt {
            id: "ultrasound_acoustic_impedance".to_owned(),
            prompt: args.prompt.clone(),
            domain: "ultrasound".to_owned(),
            verifier: GrpoVerifierKind::BalancedThink,
        };
        let (p_ids, _gcfg) =
            prepare_generate_inputs(tokenizer, &gp.prompt, 12, 0.8, 1.0, resolved_template);
        (None, vec![(gp, p_ids)], Vec::new())
    } else {
        let ps = loop_distill_grpo_prompts()
            .into_iter()
            .map(|gp| {
                let (p_ids, _gcfg) =
                    prepare_generate_inputs(tokenizer, &gp.prompt, 96, 0.8, 1.0, resolved_template);
                (gp, p_ids)
            })
            .collect();
        (Some(model.clone()), ps, default_stop_ids.to_vec())
    };
    write_line(&format!(
        "--- Stage 2: GRPO ({} non-leaked prompts, ref={}) ---",
        prompts.len(),
        ref_model_opt.is_some()
    ))
    .map_err(|e| e.to_string())?;
    for step_idx in 0..args.grpo_steps {
        let (prompt, p_ids) = &prompts[step_idx % prompts.len()];
        let (m, _rollouts) = grpo.train_step_with_prompt_ids(
            model,
            ref_model_opt.as_ref(),
            tokenizer,
            prompt,
            p_ids,
            &stop_ids,
        )?;
        write_line(&format!(
            "  grpo {:>3} [{}]: reward={:.3} (max={:.3}) pass={:.2} kl={:.4} loops={:.2} loss={:.4} gnorm={:.3}",
            m.step,
            prompt.id,
            m.mean_reward,
            m.max_reward,
            m.pass_rate,
            m.mean_kl,
            m.mean_loops,
            m.policy_loss,
            m.grad_norm
        ))
        .map_err(|e| e.to_string())?;
    }
    Ok(())
}
