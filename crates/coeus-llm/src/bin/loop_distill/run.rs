use super::args::LoopDistillArgs;
use super::config::{build_moe_config, build_moh_config};
#[cfg(feature = "metal")]
use super::eval::run_looped_quant_eval_and_bench;
use super::eval::{loop_distill_domain_corpus, run_looped_eval_answers};
use super::grpo::run_loop_distill_grpo_stage;
use super::teacher::extract_teacher_taps_and_topk;
use crate::{prepare_generate_inputs, scratch_demo_turns, write_line};
use coeus_autograd::DivergenceKind;
use coeus_llm::continual::ReplayBuffer;
use coeus_llm::distill::{HiddenDistillProjectors, HybridDistillationConfig};
use coeus_llm::pipeline::{load_tokenizer, LoadedTokenizer};
use coeus_llm::{
    ByteTokenizer, CausalLm, CausalLmConfig, ChatTurn, LoopedCausalLm, LoopedConfig,
    LoopedDistillSample, LoopedDistillTrainer, ModConfig, MolConfig, Tokenizer,
};

/// Determine whether step `local` (of `remaining`) runs a block-bidirectional NAR step.
///
/// For even `corpus_len`, flips AR/NAR phase every epoch so every record receives
/// both AR and NAR updates over `2 * corpus_len` steps.
pub(crate) fn is_nar_distill_step(
    local: usize,
    remaining: usize,
    corpus_len: usize,
    nar_mask_prob: f32,
) -> bool {
    if nar_mask_prob <= 0.0 {
        return false;
    }
    if remaining == 1 {
        return true;
    }
    let n = corpus_len.max(1);
    if n.is_multiple_of(2) {
        let epoch = local / n;
        (local + epoch) % 2 == 1
    } else {
        local % 2 == 1
    }
}

/// Build an inference-matched block-diffusion training sample with clean slot-0
/// anchors, 35% fully masked / 35% prefix-revealed / 30% i.i.d. random masks, and
/// boundary loss cleanup when `blk_end - 1` is masked ahead of another block.
pub(crate) fn build_block_diffusion_sample(
    sample: &LoopedDistillSample,
    global_step: usize,
    block_k: usize,
    nar_mask_prob: f32,
    mask_id: usize,
) -> (LoopedDistillSample, Option<(usize, usize)>) {
    let k = block_k.max(2);
    let mut masked = sample.clone();
    let asst_start = (1..masked.input_ids.len())
        .find(|&idx| masked.assistant_mask.get(idx - 1).copied().unwrap_or(false));
    let last_asst_idx = sample.assistant_mask.iter().rposition(|&m| m);
    if let Some(start) = asst_start {
        let mut h = (global_step as u64)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(0xBF58_476D_1CE4_E5B9);
        let mut next_u = || -> f32 {
            h ^= h >> 30;
            h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            ((h >> 40) as f32) / ((1_u64 << 24) as f32)
        };
        let mut blk_start = start;
        while blk_start < masked.input_ids.len() {
            let blk_end = (blk_start + k).min(masked.input_ids.len());
            let blk_len = blk_end - blk_start;
            let u = next_u();
            if u < 0.35 {
                // Step-0 fully masked block: [C, M, M, ..., M].
                for idx in (blk_start + 1)..blk_end {
                    if masked.assistant_mask.get(idx - 1).copied().unwrap_or(false) {
                        masked.input_ids[idx] = mask_id;
                    }
                }
            } else if u < 0.70 {
                // Prefix-revealed refinement state: [C, ..., C, M, ..., M].
                let max_r = blk_len.max(1);
                let reveal = 1 + ((next_u() * (max_r as f32)) as usize).min(max_r - 1);
                for idx in (blk_start + reveal)..blk_end {
                    if masked.assistant_mask.get(idx - 1).copied().unwrap_or(false) {
                        masked.input_ids[idx] = mask_id;
                    }
                }
            } else {
                // Out-of-order confidence locking state: i.i.d. uniform in [nar_mask_prob, 1.0].
                let p_blk = nar_mask_prob + next_u() * (1.0 - nar_mask_prob);
                for idx in (blk_start + 1)..blk_end {
                    if masked.assistant_mask.get(idx - 1).copied().unwrap_or(false)
                        && next_u() < p_blk
                    {
                        masked.input_ids[idx] = mask_id;
                    }
                }
            }
            // EOS anti-leakage: if the EOS token sits in a non-anchor intra-block slot,
            // mask it so bidirectional attention cannot shortcut `<|im_end|>`.
            if let Some(eos_pos) = last_asst_idx {
                let eos_input = eos_pos.saturating_add(1);
                if eos_input > blk_start && eos_input < blk_end {
                    masked.input_ids[eos_input] = mask_id;
                }
            }
            // Zero intra-block target leakage: query `idx` attends bidirectionally to
            // `idx + 1` inside `[blk_start, blk_end)`, so disable loss whenever `idx + 1`
            // reveals its own target token (`input_ids[idx + 1] != mask_id`).
            if blk_end > blk_start + 1 {
                for idx in blk_start..(blk_end - 1) {
                    if masked.input_ids[idx + 1] != mask_id {
                        if let Some(flag) = masked.assistant_mask.get_mut(idx) {
                            *flag = false;
                        }
                    }
                }
            }
            // At inference `next_anchor` is predicted on the clean causal commit pass,
            // never from a masked trailing slot `blk_end - 1`.
            if blk_end < masked.input_ids.len()
                && blk_end > blk_start
                && masked.input_ids[blk_end - 1] == mask_id
            {
                if let Some(flag) = masked.assistant_mask.get_mut(blk_end - 1) {
                    *flag = false;
                }
            }
            blk_start = blk_end;
        }
        // Leak-free fallback: guarantee at least one active assistant target remains.
        if !masked.assistant_mask.iter().any(|&m| m) {
            if start + 1 < masked.input_ids.len() && sample.assistant_mask.get(start) == Some(&true)
            {
                masked.input_ids[start + 1] = mask_id;
                if let Some(flag) = masked.assistant_mask.get_mut(start) {
                    *flag = true;
                }
            } else if let Some(first_active) = sample.assistant_mask.iter().position(|&m| m) {
                masked.assistant_mask[first_active] = true;
            }
        }
    }
    // Mode-matched KL: never apply causal-clean teacher/anchor top-K distributions to
    // masked bidirectional NAR samples.
    masked.teacher_top_ids = None;
    masked.teacher_top_logprobs = None;
    masked.top_k = 0;
    masked.anchor_top_ids = None;
    masked.anchor_top_logprobs = None;
    masked.anchor_top_k = 0;
    (masked, asst_start.map(|s| (s, k)))
}

#[allow(clippy::too_many_lines)]
pub(crate) fn run_loop_distill_on<B>(
    args: &LoopDistillArgs,
    device_label: &str,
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
    let quant_eval = args.dtype.is_quant();
    let (mut teacher_opt, tokenizer, base_cfg) = if args.scratch {
        let tok = ByteTokenizer;
        let mut cfg = CausalLmConfig::tiny_scratch(tok.vocab_size());
        if quant_eval {
            cfg.intermediate_size = 128;
        }
        cfg.num_hidden_layers = args.prelude + args.core_blocks * 2 + args.coda;
        cfg.max_position_embeddings = 1_048_576;
        let teacher = CausalLm::<f32, B>::new(cfg.clone(), 42)?;
        (Some(teacher), LoadedTokenizer::Byte(tok), cfg)
    } else {
        let dir = args
            .model_dir
            .as_ref()
            .ok_or("missing --model-dir when --scratch is false")?;
        let teacher = CausalLm::<f32, B>::from_safetensors_dir(dir)?;
        let cfg = teacher.config.clone();
        let tok = load_tokenizer(Some(dir))?;
        (Some(teacher), tok, cfg)
    };
    let resolved_template = args
        .template
        .unwrap_or_else(|| tokenizer.suggested_chat_template());

    let moh_cfg = build_moh_config(args, &base_cfg)?;
    let moe_cfg = build_moe_config(args, &base_cfg)?;
    let moh_summary = moh_cfg.as_ref().map_or_else(
        || "off".to_owned(),
        |c| {
            let win = c.routed_window_size.map_or_else(String::new, |w| {
                format!(", win={w}+sink{}", c.routed_sink_tokens)
            });
            let skip = if c.skip_first_layers > 0 || c.skip_last_layers > 0 {
                format!(", skip={}+{}", c.skip_first_layers, c.skip_last_layers)
            } else {
                String::new()
            };
            format!(
                "shared={}+top{} ({}{win}{skip})",
                c.num_shared_heads,
                c.top_k_routed,
                if c.route_by_kv_group { "kv" } else { "head" }
            )
        },
    );
    let moe_summary = moe_cfg.as_ref().map_or_else(
        || "off".to_owned(),
        |c| {
            format!(
                "shared={}({}) + {}x{} top-{} ({:?})",
                c.num_shared_experts,
                c.shared_intermediate_size,
                c.num_routed_experts,
                c.expert_intermediate_size,
                c.top_k_experts,
                args.moe_upcycle
            )
        },
    );

    let looped_cfg = LoopedConfig {
        base: base_cfg,
        prelude_layers: args.prelude,
        core_blocks: args.core_blocks,
        num_loops: args.loops,
        coda_layers: args.coda,
        shared_kv_across_loops: args.shared_kv,
        use_prelude_injection: args.prelude > 0,
        log_length_scale_alpha: 0.1,
        rope_table_cap: 4096,
        mol: MolConfig {
            enabled: args.mol_enabled,
            target_avg_loops: args.mol_target,
            budget_loss_weight: 0.05,
            exit_threshold: args.mol_exit_threshold,
            min_loops: 1,
            sparse_decode: args.sparse_mol,
        },
        mod_cfg: ModConfig {
            enabled: args.mod_capacity < 1.0 || args.sparse_mod,
            capacity_ratio: args.mod_capacity,
            min_seq_len: 8,
            aux_loss_weight: 0.02,
            decode_threshold: args.mod_decode_threshold,
            causal_predictor_weight: 0.1,
            sparse_decode: args.sparse_mod,
        },
        moh: moh_cfg,
        moe: moe_cfg,
        moe_upcycle: args.moe_upcycle,
    };

    let mut model = if let Some(ref teacher) = teacher_opt {
        LoopedCausalLm::<f32, B>::from_causal_lm(teacher, looped_cfg, args.init, args.lora_rank, 7)?
    } else {
        LoopedCausalLm::<f32, B>::new(looped_cfg, args.lora_rank, 7)?
    };
    let effective_freeze_bb = args.freeze_backbone || args.freeze_routed_experts;
    if args.freeze_routed_experts {
        model.freeze_backbone_and_routed_experts()?;
    } else if args.freeze_backbone {
        model.freeze_backbone_preserving_routing()?;
    } else if !args.scratch {
        model.freeze_embeddings()?;
    }
    let preserve_zero_d2h = (args.sparse_mol || args.sparse_mod) && args.lora_rank == 0;
    if preserve_zero_d2h {
        model.freeze_sparse_incompatible_adapters()?;
    }
    let stats = model.memory_stats(teacher_opt.as_ref().map(CausalLm::total_parameters));
    write_line(&format!(
        "=== LoopedCausalLm ({device_label}) [dtype={:?}, batch={}, init={:?}, template={resolved_template:?}] ===\n  unique_blocks={} effective_layers={} | params: {} -> {} ({:.2}x)\n  kv_caches: {} -> {} ({:.2}x) | rope_table={:.2} MiB | mol_exit={:.2} mod_cap={:.2}\n  moh={moh_summary} | moe={moe_summary}",
        args.dtype,
        args.batch_size,
        args.init,
        stats.unique_blocks,
        stats.effective_layers,
        stats.teacher_params,
        stats.looped_params,
        stats.param_compression_ratio,
        stats.teacher_kv_caches,
        stats.unique_kv_caches,
        stats.kv_compression_ratio,
        (stats.rope_table_bytes as f64) / (1024.0 * 1024.0),
        args.mol_exit_threshold,
        args.mod_capacity,
    ))
    .map_err(|e| e.to_string())?;

    let default_gen_max = args.max_new_tokens.unwrap_or(256);
    let (prompt_ids, gen_cfg) = prepare_generate_inputs(
        &tokenizer,
        &args.prompt,
        if args.scratch {
            default_gen_max.min(16)
        } else {
            default_gen_max
        },
        0.0,
        1.0,
        resolved_template,
    );

    let has_training = args.distill_steps > 0 || args.grpo_steps > 0;
    if !quant_eval {
        let pre_gen = model.generate_with_metrics(&prompt_ids, &gen_cfg, 256)?;
        let pre_text = tokenizer.decode(&pre_gen.token_ids);
        write_line(&format!(
            "Pre-distill: tok/s={:.1} avg_loops={:.2} hist={:?} mod_skip={:.1}%\n  output: {:?}",
            pre_gen.tok_per_sec,
            pre_gen.avg_loops_per_token,
            pre_gen.loop_exit_histogram,
            pre_gen.mod_tokens_skipped_pct,
            pre_text
        ))
        .map_err(|e| e.to_string())?;
        if args.eval_answers {
            let _ = run_looped_eval_answers(
                "Pre-distill",
                &model,
                &tokenizer,
                resolved_template,
                args.max_new_tokens,
                args.scratch,
            )?;
        }
    } else if has_training {
        #[cfg(feature = "metal")]
        {
            let scheme = args
                .dtype
                .to_quant_scheme()
                .ok_or_else(|| "expected quantized dtype".to_owned())?;
            run_looped_quant_eval_and_bench(
                "Pre-distill",
                &model,
                scheme,
                &tokenizer,
                &prompt_ids,
                &gen_cfg,
                1,
                args.eval_answers,
                resolved_template,
                args.max_new_tokens,
                args.scratch,
                None,
            )?;
        }
    }

    // Stage 1: Distillation loop with real frozen-teacher hidden taps + top-K KL.
    let eff_kd_w = args
        .kd_weight
        .unwrap_or(if args.scratch { 0.0 } else { 0.5 });
    let eff_hid_w = args
        .hidden_weight
        .unwrap_or(if args.scratch { 0.0 } else { 0.5 });
    let eff_anchor_w = args.anchor_kl.unwrap_or(0.0);
    let eff_ce_w = args
        .ce_weight
        .unwrap_or(if args.scratch { 1.0 } else { 0.5 });
    let extract_kd = eff_kd_w > 0.0 || (!args.scratch && args.router_warmup_steps > 0);
    let need_teacher_targets = extract_kd || eff_hid_w > 0.0 || eff_anchor_w > 0.0;

    type PreparedSample<Bk> = (
        LoopedDistillSample,
        Option<Vec<coeus_tensor::Tensor<f32, Bk>>>,
    );
    let mut prepared: Vec<PreparedSample<B>> = Vec::new();
    let mut teacher_tap_count = 0usize;
    let mut teacher_dim = model.config.base.hidden_size;

    let need_prepared =
        args.distill_steps > 0 || args.router_warmup_steps > 0 || args.retention_eval;
    if need_prepared {
        let turn_sets: Vec<Vec<ChatTurn>> = if args.scratch {
            vec![scratch_demo_turns()]
        } else if let Some(ref replay_path) = args.replay {
            let buf = ReplayBuffer::load_jsonl(replay_path).map_err(|e| e.to_string())?;
            if buf.is_empty() {
                return Err(format!(
                    "replay buffer at {} is empty",
                    replay_path.display()
                ));
            }
            // Cap extracted samples to avoid holding unbounded GPU teacher taps in VRAM.
            // Without hidden taps, allow up to 128 samples for fuller corpus coverage.
            let max_cap = if eff_hid_w > 0.0 { 64 } else { 128 };
            let sample_cap = args
                .distill_steps
                .max(args.router_warmup_steps)
                .max(if args.retention_eval { 4 } else { 0 })
                .min(buf.len())
                .min(max_cap);
            let rcfg = coeus_llm::continual::ReplayConfig {
                new_ratio: 0.0,
                ..coeus_llm::continual::ReplayConfig::default()
            };
            buf.sample_batch(&[], sample_cap, &rcfg)
                .into_iter()
                .map(|r| r.turns)
                .collect()
        } else {
            loop_distill_domain_corpus()
        };

        let tap_layers: Vec<usize> = if let Some(ref teacher) = teacher_opt {
            let t_layers = teacher.layers.len();
            teacher_dim = teacher.config.hidden_size;
            let mid_len = t_layers.saturating_sub(args.prelude + args.coda).max(1);
            let mut tl = Vec::with_capacity(1 + args.loops);
            tl.push(
                args.prelude
                    .saturating_sub(1)
                    .min(t_layers.saturating_sub(1)),
            );
            for r in 0..args.loops {
                let idx = (args.prelude + ((r + 1) * mid_len) / args.loops)
                    .saturating_sub(1)
                    .min(t_layers.saturating_sub(1));
                tl.push(idx);
            }
            tl
        } else {
            Vec::new()
        };
        teacher_tap_count = tap_layers.len();

        let max_seq = 256usize;
        for turns in &turn_sets {
            let enc = resolved_template.encode_conversation(turns, &tokenizer);
            let len = enc.input_ids.len().min(max_seq);
            if len < 2 || !enc.assistant_mask[..len].iter().any(|&m| m) {
                continue;
            }
            let input_ids = enc.input_ids[..len].to_vec();
            let target_ids = enc.target_ids[..len].to_vec();
            let assistant_mask = enc.assistant_mask[..len].to_vec();
            let tt = if need_teacher_targets {
                if let Some(ref teacher) = teacher_opt {
                    Some(extract_teacher_taps_and_topk(
                        teacher,
                        &input_ids,
                        &tap_layers,
                        32,
                        2.0,
                        32,
                        eff_hid_w > 0.0,
                        extract_kd,
                        eff_anchor_w > 0.0,
                    )?)
                } else {
                    None
                }
            } else {
                None
            };
            let (t_taps, t_ids, t_lps, top_k, a_ids, a_lps, a_top_k) = match tt {
                Some(t) => (
                    t.taps,
                    t.kd_ids,
                    t.kd_lps,
                    t.kd_top_k,
                    t.anchor_ids,
                    t.anchor_lps,
                    t.anchor_top_k,
                ),
                None => (None, None, None, 0, None, None, 0),
            };
            prepared.push((
                LoopedDistillSample {
                    input_ids,
                    target_ids,
                    assistant_mask,
                    teacher_top_ids: t_ids,
                    teacher_top_logprobs: t_lps,
                    top_k,
                    anchor_top_ids: a_ids,
                    anchor_top_logprobs: a_lps,
                    anchor_top_k: a_top_k,
                },
                t_taps,
            ));
        }
        if prepared.is_empty() {
            return Err("no usable training conversations found for loop-distill".to_owned());
        }
    }

    let mut non_reinforced_seqs: Vec<Vec<usize>> = Vec::new();
    let mut general_anchor_samples: Vec<LoopedDistillSample> = Vec::new();
    let need_nr_anchors = args.general_anchor_every > 0 && args.distill_steps > 0;
    if need_nr_anchors && teacher_opt.is_none() {
        write_line("WARNING: --general-anchor-every ignored because no teacher model is loaded")
            .map_err(|e| e.to_string())?;
    }
    if args.retention_eval || need_nr_anchors {
        let nr_turns = coeus_llm::continual::non_reinforced_retention_calibration_turns();
        // When anchor-KL interleaving is active, partition `nr_turns` into disjoint
        // even-indexed anchor turns and odd-indexed held-out KL-eval turns so the
        // `retention (non-reinforced)` metric is never trained on.
        for (idx, turns) in nr_turns.iter().enumerate() {
            let enc = resolved_template.encode_conversation(turns, &tokenizer);
            let len = enc.input_ids.len().min(128);
            if len < 2 {
                continue;
            }
            let use_for_anchor = need_nr_anchors && idx.is_multiple_of(2);
            let use_for_eval = args.retention_eval && (!need_nr_anchors || !idx.is_multiple_of(2));
            if use_for_eval {
                non_reinforced_seqs.push(enc.input_ids[..len].to_vec());
            }
            if use_for_anchor {
                if let Some(ref teacher) = teacher_opt {
                    let input_ids = enc.input_ids[..len].to_vec();
                    let target_ids = enc.target_ids[..len].to_vec();
                    let tt = extract_teacher_taps_and_topk(
                        teacher,
                        &input_ids,
                        &[],
                        32,
                        2.0,
                        32,
                        false,
                        false,
                        true,
                    )?;
                    if tt.anchor_top_k > 0 {
                        general_anchor_samples.push(LoopedDistillSample {
                            input_ids,
                            target_ids,
                            assistant_mask: vec![true; len],
                            teacher_top_ids: None,
                            teacher_top_logprobs: None,
                            top_k: 0,
                            anchor_top_ids: tt.anchor_ids,
                            anchor_top_logprobs: tt.anchor_lps,
                            anchor_top_k: tt.anchor_top_k,
                        });
                    }
                }
            }
        }
        if need_nr_anchors {
            write_line(&format!(
                "Non-reinforced calibration split: {} anchor-interleaving turns, {} disjoint held-out KL-eval turns",
                general_anchor_samples.len(),
                non_reinforced_seqs.len()
            ))
            .map_err(|e| e.to_string())?;
        }
    }

    // Evaluate pre-warmup retention while teacher is live; if `!retention_eval`,
    // reclaim teacher GPU memory (~2.4 GiB for Qwen3-0.6B f32) BEFORE warmup.
    let pre_kl = super::router_warmup::maybe_eval_retention(
        args,
        teacher_opt.as_ref(),
        &model,
        &prepared,
        &non_reinforced_seqs,
        "Pre-warmup",
        None,
    )?;
    if !args.retention_eval {
        teacher_opt = None;
        super::router_warmup::maybe_run_router_warmup(args, &mut model, &prepared)?;
    } else {
        super::router_warmup::maybe_run_router_warmup(args, &mut model, &prepared)?;
        if args.router_warmup_steps > 0 {
            let _ = super::router_warmup::maybe_eval_retention(
                args,
                teacher_opt.as_ref(),
                &model,
                &prepared,
                &non_reinforced_seqs,
                "Post-warmup",
                pre_kl,
            )?;
        }
        // Opt-in `--retention-eval` keeps `teacher_opt` (~2.4 GiB f32 for Qwen3-0.6B)
        // alive across Stage 1 so `Post-distill retention` can be measured before freeing
        // teacher GPU memory ahead of Stage 2 GRPO and quantized Metal export/eval.
    }
    if args.freeze_routed_experts {
        model.freeze_backbone_and_routed_experts()?;
    }
    if preserve_zero_d2h {
        model.freeze_sparse_incompatible_adapters()?;
    }

    if args.distill_steps > 0 {
        let loss_cfg = HybridDistillationConfig {
            ce_weight: eff_ce_w,
            kd_weight: eff_kd_w,
            anchor_kl_weight: eff_anchor_w,
            temperature: 2.0,
            divergence: DivergenceKind::ForwardKl,
            ..HybridDistillationConfig::default()
        };
        let student_hidden = model.config.base.hidden_size;
        let make_projs = |hid_w: f64| -> Result<Option<HiddenDistillProjectors<f32, B>>, String> {
            if hid_w > 0.0 && need_teacher_targets && teacher_tap_count > 0 {
                Ok(Some(HiddenDistillProjectors::new(
                    teacher_tap_count,
                    student_hidden,
                    teacher_dim,
                    42,
                )?))
            } else {
                Ok(None)
            }
        };

        write_line(&format!(
            "--- Stage 1: Distillation ({} samples, ce={:.2}, kd={:.2}, anchor_kl={:.2}, hid={:.2}, freeze_bb={}, freeze_routed={}, gen_anchor_every={}, gen_anchor_w={:.2}, warmup={}, routing_lr_mult={:.2}) ---",
            prepared.len(),
            eff_ce_w,
            eff_kd_w,
            eff_anchor_w,
            eff_hid_w,
            effective_freeze_bb,
            args.freeze_routed_experts,
            args.general_anchor_every,
            args.general_anchor_weight,
            args.adapter_warmup_steps,
            args.routing_lr_mult,
        ))
        .map_err(|e| e.to_string())?;

        let warmup = if effective_freeze_bb {
            0
        } else {
            args.adapter_warmup_steps.min(args.distill_steps)
        };
        let mut carried_projs: Option<HiddenDistillProjectors<f32, B>> = None;
        let mut global_step = 0usize;
        if warmup > 0 {
            model.freeze_core_for_adapter_stage()?;
            // Stage 1a adapter warmup intentionally uses `args.lr * 3.0` with default mult 1.0
            // to avoid compounding `3 * routing_lr_mult`.
            let mut wt = LoopedDistillTrainer::new_with_projectors(
                &model,
                args.lr * 3.0,
                0.0,
                1.0,
                1,
                warmup,
                loss_cfg.clone(),
                eff_hid_w,
                make_projs(eff_hid_w)?,
            )?;
            for _ in 0..warmup {
                let (sample, taps_opt) = &prepared[global_step % prepared.len()];
                let m = wt.train_step(&mut model, sample, None, taps_opt.as_deref(), None)?;
                global_step += 1;
                if global_step == 1 || global_step == warmup || global_step.is_multiple_of(4) {
                    write_line(&format!(
                        "  warmup {:>3}: loss={:.4} mol={:.4} mod={:.4} moh={:.4} moe={:.4} z={:.4} cv={:.3} ent={:.3} avg_loops={:.2} mod_skip={:.1}% gnorm={:.3}",
                        global_step, m.total_loss, m.mol_budget_loss, m.mod_aux_loss, m.moh_aux_loss, m.moe_aux_loss, m.router_z_loss, m.moe_load_cv, m.moe_routing_entropy, m.avg_loops, m.mod_tokens_skipped_pct, m.grad_norm
                    ))
                    .map_err(|e| e.to_string())?;
                }
            }
            carried_projs = wt.projectors.take();
            drop(wt);
            model.unfreeze_transformer_blocks()?;
        }

        let resolved_nar_mask_id = args.nar_mask_token_id.unwrap_or_else(|| {
            model
                .config
                .base
                .resolve_nar_mask_token_id(&gen_cfg.stop_token_ids)
        });
        if let Some(explicit_id) = args.nar_mask_token_id {
            if explicit_id >= model.config.base.vocab_size {
                return Err(format!(
                    "--nar-mask-token-id ({explicit_id}) must be < vocab_size ({})",
                    model.config.base.vocab_size
                ));
            }
            if model.config.base.bos_token_id == Some(explicit_id)
                || gen_cfg.stop_token_ids.contains(&explicit_id)
                || model.config.base.eos_token_ids.contains(&explicit_id)
                || model.config.base.eos_token_id == Some(explicit_id)
            {
                return Err(format!(
                    "--nar-mask-token-id ({explicit_id}) cannot be a BOS/stop/EOS token"
                ));
            }
        }
        let remaining = args.distill_steps.saturating_sub(warmup);
        if args.nar_mask_prob > 0.0 && args.distill_steps > 0 && remaining == 0 {
            return Err(format!(
                "--nar-mask-prob ({}) requires remaining distill steps after adapter warmup (distill_steps={}, warmup={warmup})",
                args.nar_mask_prob, args.distill_steps
            ));
        }
        if remaining > 0 {
            if !effective_freeze_bb && !args.scratch {
                model.freeze_embeddings()?;
            }
            if preserve_zero_d2h {
                model.freeze_sparse_incompatible_adapters()?;
            }
            if args.nar_mask_prob > 0.0 {
                model.enable_nar_mask_embedding(resolved_nar_mask_id)?;
                write_line(&format!(
                    "Enabled trainable nar_mask_embed for dedicated non-EOS mask_id={resolved_nar_mask_id}"
                ))
                .map_err(|e| e.to_string())?;
            }
            let mask_embed_params = model
                .nar_mask_embed
                .as_ref()
                .map_or(0, |(_, v)| v.tensor.numel());
            let total_model_params = stats.looped_params + mask_embed_params;
            let trainable_params: usize = model
                .trainable_named_parameters()
                .iter()
                .map(|p| p.var.tensor.numel())
                .sum();
            let trainable_pct = if total_model_params > 0 {
                100.0 * (trainable_params as f64) / (total_model_params as f64)
            } else {
                0.0
            };
            let num_general_anchors =
                if args.general_anchor_every > 0 && !general_anchor_samples.is_empty() {
                    remaining / args.general_anchor_every
                } else {
                    0
                };
            let total_stage1b_steps = remaining + num_general_anchors;
            write_line(&format!(
                "  Stage 1b trainable={} / {} ({:.1}%), routing_lr_mult={:.2}, general_anchors={num_general_anchors}",
                trainable_params, total_model_params, trainable_pct, args.routing_lr_mult
            ))
            .map_err(|e| e.to_string())?;
            let stage1b_projs = match carried_projs {
                Some(p) => Some(p),
                None => make_projs(eff_hid_w)?,
            };
            let mut trainer = LoopedDistillTrainer::new_with_projectors_and_routing_lr_mult(
                &model,
                args.lr,
                0.0,
                1.0,
                (total_stage1b_steps / 10).max(1),
                total_stage1b_steps,
                loss_cfg,
                eff_hid_w,
                stage1b_projs,
                args.routing_lr_mult,
            )?;
            trainer.set_unlikelihood(args.unlikelihood_weight, args.unlikelihood_window)?;
            let mut anchor_idx = 0usize;
            for local in 0..remaining {
                let (sample, taps_opt) = &prepared[global_step % prepared.len()];
                let m = if is_nar_distill_step(local, remaining, prepared.len(), args.nar_mask_prob)
                {
                    let (masked, block_bidir) = build_block_diffusion_sample(
                        sample,
                        global_step,
                        args.nar_block_size,
                        args.nar_mask_prob,
                        resolved_nar_mask_id,
                    );
                    // Exact block-causal + intra-block bidirectional training; drop unmasked hidden taps.
                    trainer.train_step_with_block_bidirectional(
                        &mut model,
                        &masked,
                        None,
                        None,
                        None,
                        block_bidir,
                    )?
                } else {
                    trainer.train_step(&mut model, sample, None, taps_opt.as_deref(), None)?
                };
                global_step += 1;
                if local == 0 || local + 1 == remaining || global_step.is_multiple_of(4) {
                    write_line(&format!(
                        "  step {:>3}: loss={:.4} mol={:.4} mod={:.4} moh={:.4} moe={:.4} z={:.4} cv={:.3} ent={:.3} avg_loops={:.2} mod_skip={:.1}% gnorm={:.3}",
                        global_step, m.total_loss, m.mol_budget_loss, m.mod_aux_loss, m.moh_aux_loss, m.moe_aux_loss, m.router_z_loss, m.moe_load_cv, m.moe_routing_entropy, m.avg_loops, m.mod_tokens_skipped_pct, m.grad_norm
                    ))
                    .map_err(|e| e.to_string())?;
                }
                if args.general_anchor_every > 0
                    && !general_anchor_samples.is_empty()
                    && (local + 1).is_multiple_of(args.general_anchor_every)
                {
                    let anchor_sample =
                        &general_anchor_samples[anchor_idx % general_anchor_samples.len()];
                    let am = trainer.train_anchor_only_step(
                        &mut model,
                        anchor_sample,
                        args.general_anchor_weight,
                    )?;
                    anchor_idx += 1;
                    if anchor_idx == 1 || anchor_idx.is_multiple_of(8) {
                        write_line(&format!(
                            "  ganchor {:>3}: loss={:.4} gnorm={:.3}",
                            anchor_idx, am.total_loss, am.grad_norm
                        ))
                        .map_err(|e| e.to_string())?;
                    }
                }
            }
        }
    }

    if args.retention_eval && args.distill_steps > 0 {
        let _ = super::router_warmup::maybe_eval_retention(
            args,
            teacher_opt.as_ref(),
            &model,
            &prepared,
            &non_reinforced_seqs,
            "Post-distill",
            pre_kl,
        )?;
    }
    drop(teacher_opt);

    // Stage 2: GRPO verifiable-reward RL.
    run_loop_distill_grpo_stage(
        args,
        &mut model,
        &tokenizer,
        resolved_template,
        &gen_cfg.stop_token_ids,
    )?;

    if quant_eval {
        #[cfg(feature = "metal")]
        {
            let scheme = args
                .dtype
                .to_quant_scheme()
                .ok_or_else(|| "expected quantized dtype".to_owned())?;
            let post_label = if has_training { "Post-distill" } else { "Eval" };
            let nar_spec = match args.nar_mode {
                super::args::NarCliMode::None => None,
                super::args::NarCliMode::Jacobi => Some((
                    coeus_llm::BlockNarConfig {
                        mode: coeus_llm::BlockNarMode::JacobiExact,
                        block_size: args.nar_block_size,
                        confidence_threshold: args.nar_confidence,
                        ..coeus_llm::BlockNarConfig::default()
                    },
                    false,
                )),
                super::args::NarCliMode::BlockDiffusion => Some((
                    coeus_llm::BlockNarConfig {
                        mode: coeus_llm::BlockNarMode::BlockDiffusion,
                        block_size: args.nar_block_size,
                        max_refinement_steps: args.nar_refinement_steps,
                        confidence_threshold: args.nar_confidence,
                        mask_token_id: args
                            .nar_mask_token_id
                            .or_else(|| model.nar_mask_embed.as_ref().map(|(id, _)| *id)),
                        ..coeus_llm::BlockNarConfig::default()
                    },
                    false,
                )),
                super::args::NarCliMode::DiffusionExact => Some((
                    coeus_llm::BlockNarConfig {
                        mode: coeus_llm::BlockNarMode::BlockDiffusion,
                        block_size: args.nar_block_size,
                        max_refinement_steps: args.nar_refinement_steps,
                        confidence_threshold: args.nar_confidence,
                        mask_token_id: args
                            .nar_mask_token_id
                            .or_else(|| model.nar_mask_embed.as_ref().map(|(id, _)| *id)),
                        ..coeus_llm::BlockNarConfig::default()
                    },
                    true,
                )),
            };
            run_looped_quant_eval_and_bench(
                post_label,
                &model,
                scheme,
                &tokenizer,
                &prompt_ids,
                &gen_cfg,
                args.batch_size,
                args.eval_answers,
                resolved_template,
                args.max_new_tokens,
                args.scratch,
                nar_spec,
            )?;
        }
        #[cfg(not(feature = "metal"))]
        {
            return Err("quantized Metal looped evaluation requires `--features metal`".to_owned());
        }
    } else {
        let post_gen = model.generate_with_metrics(&prompt_ids, &gen_cfg, 256)?;
        let post_text = tokenizer.decode(&post_gen.token_ids);
        write_line(&format!(
            "Post-distill: tok/s={:.1} avg_loops={:.2} hist={:?} mod_skip={:.1}%\n  output: {:?}",
            post_gen.tok_per_sec,
            post_gen.avg_loops_per_token,
            post_gen.loop_exit_histogram,
            post_gen.mod_tokens_skipped_pct,
            post_text
        ))
        .map_err(|e| e.to_string())?;

        if args.eval_answers {
            let _ = run_looped_eval_answers(
                "Post-distill",
                &model,
                &tokenizer,
                resolved_template,
                args.max_new_tokens,
                args.scratch,
            )?;
        }
    }

    #[cfg(feature = "metal")]
    if device_label == "metal" {
        if let Ok(bg) = coeus_metal::metal_bind_group_cache_stats() {
            write_line(&format!(
                "Metal BindGroupCacheStats: hits={} misses={} evictions={} entries={}",
                bg.hits, bg.misses, bg.evictions, bg.entries
            ))
            .map_err(|e| e.to_string())?;
        }
        if let Ok(sp) = coeus_metal::metal_storage_pool_stats() {
            write_line(&format!(
                "Metal StoragePoolStats: hits={} misses={} evictions={} pooled_bytes={}",
                sp.hits, sp.misses, sp.evictions, sp.pooled_bytes
            ))
            .map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}
