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
fn compute_router_oracle_loss_exact_per_token_kl_and_backprop() {
    let backend = MoiraiBackend;
    let p = [0.1_f32, 0.4, 0.2, 0.3];
    let t = [0.7_f32, 0.1, 0.1, 0.1];
    let probs = Var::new(
        Tensor::from_slice_on([1, 4], &p, &backend).expect("probs tensor"),
        true,
    )
    .expect("probs var");
    let loss_same = compute_router_oracle_loss(&probs, &p).expect("same kl");
    let v_same = loss_same.tensor.to_vec().expect("to_vec")[0];
    assert!(v_same.abs() < 1e-5, "expected ~0 KL, got {v_same}");

    let loss_diff = compute_router_oracle_loss(&probs, &t).expect("diff kl");
    let v_diff = loss_diff.tensor.to_vec().expect("to_vec")[0];
    let expected_kl: f32 = t
        .iter()
        .zip(p.iter())
        .map(|(&ti, &pi)| ti * ((ti + 1e-6).ln() - (pi + 1e-6).ln()))
        .sum();
    assert!(
        (v_diff - expected_kl).abs() < 1e-4,
        "expected per-token KL {expected_kl}, got {v_diff}"
    );
    loss_diff.backward().expect("backward");
    let g = probs.grad().expect("grad").to_vec().expect("g vec");
    assert!(
        g[0] < 0.0,
        "expected negative grad on under-weighted slot 0, got {g:?}"
    );
}

#[test]
fn retention_eval_and_router_warmup_restore_adapters_and_experts() {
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
        4,
        7,
    )
    .expect("student");
    let seq = vec![1usize, 5, 12, 3, 9, 2, 7];
    let pre = evaluate_retention_vs_teacher(&teacher, &student, std::slice::from_ref(&seq))
        .expect("pre retention");
    assert_eq!(pre.tokens, seq.len() - 1);
    assert!(pre.mean_kl.is_finite() && pre.mean_nll.is_finite());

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
    assert!(hist.iter().all(|m| m.used_ce_fallback));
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
    assert_eq!(
        bb_before, bb_after,
        "backbone must remain strictly frozen during warmup"
    );
    assert!(
        student.loop_adapters[0][0].residual_scale.grad.is_some(),
        "loop_adapters must be restored to requires_grad=true after warmup"
    );
    assert!(
        student.prelude[0].moe.as_ref().expect("moe").routed_experts[0]
            .gate_proj
            .weight
            .grad
            .is_some(),
        "routed_experts must be restored when keep_backbone_frozen=true"
    );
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
    let aux = student
        .forward_with_hidden_taps_and_aux(&[1, 2, 3, 4, 5, 6, 7, 8], 1, 0, None)
        .expect("prefill mod");
    let bce_val = aux.mod_aux_loss.tensor.to_vec().expect("mod aux")[0];
    assert!(bce_val.is_finite() && bce_val > 0.0);
    aux.mod_aux_loss.backward().expect("mod aux backward");
    let g = student.mod_routers[0]
        .weight
        .grad()
        .expect("mod router grad")
        .to_vec()
        .expect("grad vec");
    assert!(g.iter().any(|&v| v.abs() > 0.0));

    let backend = MoiraiBackend;
    student.mod_routers[0].bias = Some(
        Var::new(
            Tensor::full_on([1], -10.0_f32, &backend).expect("neg bias"),
            false,
        )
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
    assert!(gen.mod_tokens_skipped_pct > 0.0);
}

#[test]
fn router_warmup_soft_to_sparse_holds_final_quarter_at_one() {
    let mut base = CausalLmConfig::tiny_scratch(259);
    base.num_hidden_layers = 4;
    base.num_attention_heads = 4;
    base.num_key_value_heads = 2;
    base.head_dim = 16;
    base.hidden_size = 64;
    base.intermediate_size = 128;
    let teacher = CausalLm::<f32, MoiraiBackend>::new(base.clone(), 17).expect("teacher");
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
    let seq = [1usize, 5, 12, 3, 9, 2, 7];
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
        warmup_steps: 8,
        soft_to_sparse: true,
        oracle_weight: 0.1,
        warmup_lr: 1e-3,
        ..RouterOracleConfig::default()
    };
    let hist = run_router_oracle_warmup(&mut student, &[sample], &cfg, true).expect("warmup");
    assert_eq!(hist.len(), 8);
    assert!((hist[0].soft_alpha - 0.0).abs() < 1e-6);
    assert!((hist[6].soft_alpha - 1.0).abs() < 1e-6);
    assert!((hist[7].soft_alpha - 1.0).abs() < 1e-6);
}

#[test]
fn sparse_mod_preserves_loop0_pretrained_parity_on_rezero_init() {
    let mut base = CausalLmConfig::tiny_scratch(259);
    base.num_hidden_layers = 4;
    base.num_attention_heads = 4;
    base.num_key_value_heads = 2;
    base.head_dim = 16;
    base.hidden_size = 64;
    base.intermediate_size = 128;
    let teacher = CausalLm::<f32, MoiraiBackend>::new(base.clone(), 23).expect("teacher");
    let make_cfg = |mod_enabled: bool| LoopedConfig {
        base: base.clone(),
        prelude_layers: 0,
        core_blocks: 2,
        num_loops: 2,
        coda_layers: 0,
        shared_kv_across_loops: true,
        use_prelude_injection: false,
        log_length_scale_alpha: 0.1,
        rope_table_cap: 256,
        mol: crate::looped::MolConfig {
            enabled: false,
            target_avg_loops: 2.0,
            ..crate::looped::MolConfig::default()
        },
        mod_cfg: crate::looped::ModConfig {
            enabled: mod_enabled,
            capacity_ratio: 0.5,
            min_seq_len: 4,
            aux_loss_weight: 0.02,
            decode_threshold: 0.5,
            causal_predictor_weight: 0.1,
            sparse_decode: mod_enabled,
        },
        moh: None,
        moe: None,
        moe_upcycle: MoeUpcycleStrategy::ReZeroShared,
    };
    let baseline = LoopedCausalLm::<f32, MoiraiBackend>::from_causal_lm(
        &teacher,
        make_cfg(false),
        LoopInitStrategy::StridedFirst,
        0,
        7,
    )
    .expect("baseline");
    let sparse_mod = LoopedCausalLm::<f32, MoiraiBackend>::from_causal_lm(
        &teacher,
        make_cfg(true),
        LoopInitStrategy::StridedFirst,
        0,
        7,
    )
    .expect("sparse_mod");
    let ids = [1usize, 2, 3, 4, 5, 6, 7, 8];
    let (base_logits, _) = baseline.forward_logits_and_aux(&ids, 1).expect("base fwd");
    let (mod_logits, aux) = sparse_mod.forward_logits_and_aux(&ids, 1).expect("mod fwd");
    let b_vals = base_logits.tensor.to_vec().expect("base vec");
    let m_vals = mod_logits.tensor.to_vec().expect("mod vec");
    let max_diff = b_vals
        .iter()
        .zip(m_vals.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < 1e-5,
        "SparseMoD step-0 ReZero must preserve Loop-0 pretrained baseline, max_diff={max_diff}"
    );
    assert!(
        aux.mod_tokens_skipped_pct > 0.0,
        "expected Loop-1 MoD to skip tokens, got {}",
        aux.mod_tokens_skipped_pct
    );
    aux.mod_aux_loss.backward().expect("mod aux backward");
    let g = sparse_mod.mod_routers[0]
        .weight
        .grad()
        .expect("mod router grad")
        .to_vec()
        .expect("grad vec");
    assert!(
        g.iter().any(|&v| v.abs() > 0.0),
        "expected non-zero grad on mod_routers[0].weight"
    );
}

#[test]
fn router_warmup_full_sequence_kl_supervises_prompt_tokens() {
    let mut base = CausalLmConfig::tiny_scratch(259);
    base.num_hidden_layers = 4;
    base.num_attention_heads = 4;
    base.num_key_value_heads = 2;
    base.head_dim = 16;
    base.hidden_size = 64;
    base.intermediate_size = 128;
    let teacher = CausalLm::<f32, MoiraiBackend>::new(base.clone(), 29).expect("teacher");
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
        moe: None,
        moe_upcycle: MoeUpcycleStrategy::ReZeroShared,
    };
    let mut student = LoopedCausalLm::<f32, MoiraiBackend>::from_causal_lm(
        &teacher,
        looped_cfg,
        LoopInitStrategy::StridedFirst,
        0,
        7,
    )
    .expect("student");
    let seq = [1usize, 5, 12, 3, 9];
    let n = seq.len() - 1;
    let k = 4usize;
    let mut top_ids = Vec::with_capacity(n * k);
    let mut top_lps = Vec::with_capacity(n * k);
    for pos in 0..n {
        for j in 0..k {
            top_ids.push((pos * 7 + j * 3 + 2) as u32);
            top_lps.push(-0.5 * (j as f32) - 0.1);
        }
        // Normalize logprobs over top-k slots.
        let base_idx = pos * k;
        let m = top_lps[base_idx..base_idx + k]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let lse = m + top_lps[base_idx..base_idx + k]
            .iter()
            .map(|&v| (v - m).exp())
            .sum::<f32>()
            .ln();
        for lp in &mut top_lps[base_idx..base_idx + k] {
            *lp -= lse;
        }
    }
    // Even with ALL assistant_mask entries false, full-sequence teacher-KL must run
    // (NOT fall back to CE and NOT skip kd_var).
    let sample = LoopedDistillSample {
        input_ids: seq[..n].to_vec(),
        target_ids: seq[1..].to_vec(),
        assistant_mask: vec![false; n],
        teacher_top_ids: Some(top_ids),
        teacher_top_logprobs: Some(top_lps),
        top_k: k,
        anchor_top_ids: None,
        anchor_top_logprobs: None,
        anchor_top_k: 0,
    };
    let cfg = RouterOracleConfig {
        warmup_steps: 4,
        soft_to_sparse: true,
        oracle_weight: 0.0,
        kd_weight: 1.0,
        warmup_lr: 5e-3,
        ..RouterOracleConfig::default()
    };
    let hist = run_router_oracle_warmup(&mut student, &[sample], &cfg, true).expect("warmup");
    assert_eq!(hist.len(), 4);
    assert!(hist.iter().all(|m| !m.used_ce_fallback));
    assert!(
        hist.iter().all(|m| m.kd_loss.is_finite() && m.kd_loss > 0.0),
        "expected finite positive full-sequence teacher KL even when assistant_mask is all false: {hist:?}"
    );

    // Malformed top-K metadata must return Err cleanly (never panic) and still restore model state.
    let bad = LoopedDistillSample {
        input_ids: seq[..n].to_vec(),
        target_ids: seq[1..].to_vec(),
        assistant_mask: vec![true; n],
        teacher_top_ids: Some(vec![1, 2]),
        teacher_top_logprobs: Some(vec![-0.5, -0.5]),
        top_k: k,
        anchor_top_ids: None,
        anchor_top_logprobs: None,
        anchor_top_k: 0,
    };
    assert!(run_router_oracle_warmup(&mut student, &[bad], &cfg, true).is_err());
    assert!(
        (student.prelude[0]
            .moh_gate
            .as_ref()
            .expect("moh")
            .router
            .config
            .soft_to_sparse_alpha
            - 1.0)
            .abs()
            < 1e-12,
        "soft_to_sparse_alpha must be restored to 1.0 on early error"
    );
    assert!(
        student.loop_adapters[0][0].residual_scale.grad.is_some(),
        "loop_adapters must be restored even on early error"
    );
}
