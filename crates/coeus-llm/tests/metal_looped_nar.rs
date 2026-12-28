#![cfg(feature = "metal")]
//! End-to-end Metal tests for Cycle 21 Looped Block-Parallel NAR decoding:
//! 1. `BlockNarMode::JacobiExact` matches greedy autoregressive `generate_with_metrics`
//!    **100% token-for-token** on BOTH dense looped (`2+4×3+2`, `q4-q8`) and Full-4D
//!    sparse looped (`MoL+MoD+MoH+MoE`, `q4-q8`, `mol_exit=0.65`, `mod_decode_threshold=0.45`)
//!    with `steady_misses=+0, pool_misses=+0`.
//! 2. `BlockNarMode::BlockDiffusion` matches CPU reference bidirectional logits
//!    (`LoopedCausalLm::forward_logits_block_bidirectional`), terminates cleanly across
//!    multiple blocks, and reports `steady_misses=+0, pool_misses=+0` after warmup.

use coeus_core::MoiraiBackend;
use coeus_llm::{
    BlockNarConfig, BlockNarMode, CausalLmConfig, GenerationConfig, LoopedCausalLm, LoopedConfig,
    LoopedQ4FusedMetalLm, ModConfig, MolConfig, QuantScheme,
};
use coeus_nn::{MixtureOfHeadsConfig, MoeConfig, MoeUpcycleStrategy};

use std::sync::Mutex;

static METAL_TEST_LOCK: Mutex<()> = Mutex::new(());

fn base_tiny_config(vocab: usize) -> CausalLmConfig {
    let mut cfg = CausalLmConfig::tiny_scratch(vocab);
    cfg.hidden_size = 64;
    cfg.intermediate_size = 128;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 16;
    cfg.num_hidden_layers = 4;
    cfg.max_position_embeddings = 128;
    cfg.bos_token_id = Some(0);
    cfg.eos_token_id = Some(vocab - 1);
    cfg.eos_token_ids = vec![vocab - 1];
    cfg.pad_token_id = Some(vocab - 2);
    cfg.tie_word_embeddings = true;
    cfg
}

fn greedy_cfg(max_new_tokens: usize) -> GenerationConfig {
    GenerationConfig {
        max_new_tokens,
        temperature: 0.0,
        top_p: 1.0,
        repetition_penalty: 1.0,
        stop_token_ids: vec![],
        ..GenerationConfig::default()
    }
}

#[test]
fn jacobi_exact_matches_ar_token_for_token_dense_and_4d_sparse() {
    if !coeus_metal::metal_supports_f16().unwrap_or(false) {
        return;
    }
    let _guard = METAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prompt: Vec<usize> = vec![1, 5, 9, 13, 17, 5, 9, 13];
    let gen_cfg = greedy_cfg(20);

    // 1. Dense looped (2+2x3+2 style scaled down: 1+2x3+1), Q4MixedQ8.
    let dense_cfg = LoopedConfig {
        base: base_tiny_config(256),
        prelude_layers: 1,
        core_blocks: 2,
        num_loops: 3,
        coda_layers: 1,
        shared_kv_across_loops: true,
        use_prelude_injection: false,
        log_length_scale_alpha: 0.0,
        rope_table_cap: 128,
        mol: MolConfig {
            enabled: false,
            target_avg_loops: 1.5,
            ..MolConfig::default()
        },
        mod_cfg: ModConfig::default(),
        moh: None,
        moe: None,
        moe_upcycle: MoeUpcycleStrategy::ReZeroShared,
    };
    let dense_cpu = LoopedCausalLm::<f32, MoiraiBackend>::new(dense_cfg, 0, 701).expect("dense");
    let dense_qm = LoopedQ4FusedMetalLm::from_looped_causal_lm_with_scheme(
        &dense_cpu,
        QuantScheme::Q4MixedQ8,
        false,
    )
    .expect("dense q4-q8");
    let ar_dense = dense_qm
        .generate_with_metrics(&prompt, &gen_cfg)
        .expect("ar dense");
    for block_size in [4usize, 8usize] {
        let nar_cfg = BlockNarConfig {
            mode: BlockNarMode::JacobiExact,
            block_size,
            ..BlockNarConfig::default()
        };
        let _ = dense_qm
            .generate_block_nar_with_metrics(&prompt, &gen_cfg, &nar_cfg)
            .expect("warmup dense nar");
        let nar_dense = dense_qm
            .generate_block_nar_with_metrics(&prompt, &gen_cfg, &nar_cfg)
            .expect("dense nar");
        assert_eq!(
            nar_dense.generation.tokens, ar_dense.generation.tokens,
            "JacobiExact (K={block_size}) diverged from AR on dense looped model"
        );
        assert_eq!(nar_dense.telemetry.steady_bind_group_misses, 0);
        assert_eq!(nar_dense.telemetry.decode_storage_pool_misses, 0);
    }

    // 2. Full-4D sparse looped (MoL + MoD + MoH + MoE), Q4MixedQ8, early exit `0.65`.
    let mut moh = MixtureOfHeadsConfig::kv_grouped(2, 1, 1);
    moh.routed_window_size = Some(64);
    let mut moe = MoeConfig::with_shared_expert(4, 2, 128, 64);
    moe.routed_scale_init = 0.0;
    let sparse_cfg = LoopedConfig {
        base: base_tiny_config(256),
        prelude_layers: 1,
        core_blocks: 2,
        num_loops: 3,
        coda_layers: 1,
        shared_kv_across_loops: true,
        use_prelude_injection: false,
        log_length_scale_alpha: 0.0,
        rope_table_cap: 128,
        mol: MolConfig {
            enabled: true,
            target_avg_loops: 1.5,
            budget_loss_weight: 0.05,
            exit_threshold: 0.65,
            min_loops: 1,
            sparse_decode: true,
        },
        mod_cfg: ModConfig {
            enabled: true,
            capacity_ratio: 0.75,
            decode_threshold: 0.45,
            aux_loss_weight: 0.01,
            sparse_decode: true,
            ..ModConfig::default()
        },
        moh: Some(moh),
        moe: Some(moe),
        moe_upcycle: MoeUpcycleStrategy::ReZeroShared,
    };
    let sparse_cpu = LoopedCausalLm::<f32, MoiraiBackend>::new(sparse_cfg, 0, 709).expect("sparse");
    let sparse_qm = LoopedQ4FusedMetalLm::from_looped_causal_lm_with_scheme(
        &sparse_cpu,
        QuantScheme::Q4MixedQ8,
        false,
    )
    .expect("sparse q4-q8");
    let ar_sparse = sparse_qm
        .generate_with_metrics(&prompt, &gen_cfg)
        .expect("ar sparse");
    let nar_cfg = BlockNarConfig {
        mode: BlockNarMode::JacobiExact,
        block_size: 4,
        ..BlockNarConfig::default()
    };
    let _ = sparse_qm
        .generate_block_nar_with_metrics(&prompt, &gen_cfg, &nar_cfg)
        .expect("warmup sparse nar");
    let nar_sparse = sparse_qm
        .generate_block_nar_with_metrics(&prompt, &gen_cfg, &nar_cfg)
        .expect("sparse nar");
    assert_eq!(
        nar_sparse.generation.tokens, ar_sparse.generation.tokens,
        "JacobiExact diverged from AR on Full-4D sparse looped model"
    );
    assert_eq!(nar_sparse.telemetry.steady_bind_group_misses, 0);
    assert_eq!(nar_sparse.telemetry.decode_storage_pool_misses, 0);
}

#[test]
fn block_diffusion_terminates_cleanly_and_matches_cpu_ref() {
    if !coeus_metal::metal_supports_f16().unwrap_or(false) {
        return;
    }
    let _guard = METAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prefix = vec![2usize, 7, 11, 19];
    let block = vec![23usize, 29, 31, 37];
    let cfg = LoopedConfig {
        base: base_tiny_config(256),
        prelude_layers: 1,
        core_blocks: 2,
        num_loops: 2,
        coda_layers: 1,
        shared_kv_across_loops: true,
        use_prelude_injection: false,
        log_length_scale_alpha: 0.0,
        rope_table_cap: 128,
        mol: MolConfig {
            enabled: false,
            target_avg_loops: 1.5,
            ..MolConfig::default()
        },
        mod_cfg: ModConfig::default(),
        moh: None,
        moe: None,
        moe_upcycle: MoeUpcycleStrategy::ReZeroShared,
    };
    let cpu = LoopedCausalLm::<f32, MoiraiBackend>::new(cfg, 0, 733).expect("cpu");
    let ref_bi = cpu
        .forward_logits_block_bidirectional(&prefix, &block)
        .expect("cpu ref bi");
    assert_eq!(ref_bi.len(), block.len() * 256);
    assert!(ref_bi.iter().all(|v| v.is_finite()));

    let qm = LoopedQ4FusedMetalLm::from_looped_causal_lm_with_scheme(
        &cpu,
        QuantScheme::Q8Group64,
        false,
    )
    .expect("q8");
    let got_bi = qm
        .forward_block_bidirectional_logits_f32(&prefix, &block)
        .expect("metal ref bi");
    assert_eq!(got_bi.len(), ref_bi.len());
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&a, &b) in ref_bi.iter().zip(got_bi.iter()) {
        dot += (a as f64) * (b as f64);
        na += (a as f64) * (a as f64);
        nb += (b as f64) * (b as f64);
    }
    let cos = dot / (na.sqrt() * nb.sqrt());
    assert!(
        cos > 0.998,
        "Metal bidirectional block logits must match CPU ref (cos={cos:.6})"
    );
    let nar_cfg = BlockNarConfig {
        mode: BlockNarMode::BlockDiffusion,
        block_size: 4,
        max_refinement_steps: 4,
        confidence_threshold: 0.5,
        mask_token_id: Some(254),
        ngram_max: 2,
    };
    let gen_cfg = greedy_cfg(14);
    let _ = qm
        .generate_block_nar_with_metrics(&prefix, &gen_cfg, &nar_cfg)
        .expect("warmup diff");
    let out = qm
        .generate_block_nar_with_metrics(&prefix, &gen_cfg, &nar_cfg)
        .expect("diff");
    assert_eq!(out.generation.tokens.len(), 14);
    assert!(out.block_steps > 0);
    assert_eq!(out.telemetry.steady_bind_group_misses, 0);
    assert_eq!(out.telemetry.decode_storage_pool_misses, 0);

    // Reject out-of-range mask_token_id instead of silently clamping.
    let bad_mask_cfg = BlockNarConfig {
        mask_token_id: Some(256),
        ..nar_cfg
    };
    assert!(qm
        .generate_block_nar_with_metrics(&prefix, &gen_cfg, &bad_mask_cfg)
        .is_err());

    // Reject oversized prefix + block before growing workspace.
    let big_prefix = vec![1usize; 126];
    assert!(qm
        .forward_block_bidirectional_logits_f32(&big_prefix, &block)
        .is_err());
}

#[test]
fn jacobi_exact_preserves_ar_parity_across_log_length_scale_cap() {
    if !coeus_metal::metal_supports_f16().unwrap_or(false) {
        return;
    }
    let _guard = METAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prompt: Vec<usize> = vec![1, 5, 9, 13, 17, 5, 9, 13];
    let gen_cfg = greedy_cfg(16);
    let cfg = LoopedConfig {
        base: base_tiny_config(256),
        prelude_layers: 1,
        core_blocks: 2,
        num_loops: 2,
        coda_layers: 1,
        shared_kv_across_loops: true,
        use_prelude_injection: false,
        log_length_scale_alpha: 0.25,
        rope_table_cap: 12,
        mol: MolConfig {
            enabled: false,
            target_avg_loops: 1.5,
            ..MolConfig::default()
        },
        mod_cfg: ModConfig::default(),
        moh: None,
        moe: None,
        moe_upcycle: MoeUpcycleStrategy::ReZeroShared,
    };
    let cpu = LoopedCausalLm::<f32, MoiraiBackend>::new(cfg, 0, 751).expect("cpu");
    let qm = LoopedQ4FusedMetalLm::from_looped_causal_lm_with_scheme(
        &cpu,
        QuantScheme::Q4MixedQ8,
        false,
    )
    .expect("q4-q8");
    let ar = qm.generate_with_metrics(&prompt, &gen_cfg).expect("ar");
    let nar_cfg = BlockNarConfig {
        mode: BlockNarMode::JacobiExact,
        block_size: 4,
        ..BlockNarConfig::default()
    };
    let nar = qm
        .generate_block_nar_with_metrics(&prompt, &gen_cfg, &nar_cfg)
        .expect("nar log-scale");
    assert_eq!(nar.generation.tokens, ar.generation.tokens);
}

#[test]
fn block_diffusion_bakes_nar_mask_embed_suppresses_mask_and_rejects_stop_mask() {
    if !coeus_metal::metal_supports_f16().unwrap_or(false) {
        return;
    }
    let _guard = METAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let cfg = LoopedConfig {
        base: base_tiny_config(256),
        prelude_layers: 1,
        core_blocks: 2,
        num_loops: 2,
        coda_layers: 1,
        shared_kv_across_loops: true,
        use_prelude_injection: false,
        log_length_scale_alpha: 0.0,
        rope_table_cap: 128,
        mol: MolConfig {
            enabled: false,
            target_avg_loops: 1.5,
            ..MolConfig::default()
        },
        mod_cfg: ModConfig::default(),
        moh: None,
        moe: None,
        moe_upcycle: MoeUpcycleStrategy::ReZeroShared,
    };
    let mut cpu = LoopedCausalLm::<f32, MoiraiBackend>::new(cfg, 0, 811).expect("cpu");
    let mask_id = cpu.config.base.resolve_nar_mask_token_id(&[]);
    assert_eq!(mask_id, 254);
    cpu.enable_nar_mask_embedding(mask_id)
        .expect("enable nar_mask_embed");
    let prefix = vec![2usize, 7, 11, 19];
    let block = vec![23usize, mask_id, 31, mask_id];
    let ref_bi = cpu
        .forward_logits_block_bidirectional(&prefix, &block)
        .expect("cpu ref bi w/ mask");
    let qm = LoopedQ4FusedMetalLm::from_looped_causal_lm_with_scheme(
        &cpu,
        QuantScheme::Q8Group64,
        false,
    )
    .expect("q8 baked mask");
    let got_bi = qm
        .forward_block_bidirectional_logits_f32(&prefix, &block)
        .expect("metal bi w/ baked mask");
    let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (&a, &b) in ref_bi.iter().zip(got_bi.iter()) {
        dot += (a as f64) * (b as f64);
        na += (a as f64) * (a as f64);
        nb += (b as f64) * (b as f64);
    }
    let cos = dot / (na.sqrt() * nb.sqrt());
    assert!(
        cos > 0.998,
        "baked nar_mask_embed parity mismatch (cos={cos:.6})"
    );

    // Reject EOS/stop token as mask_token_id.
    let gen_cfg = greedy_cfg(12);
    let stop_mask_cfg = BlockNarConfig {
        mode: BlockNarMode::BlockDiffusion,
        block_size: 4,
        mask_token_id: Some(255),
        ..BlockNarConfig::default()
    };
    assert!(qm
        .generate_block_nar_with_metrics(&prefix, &gen_cfg, &stop_mask_cfg)
        .is_err());

    // Never emit `mask_id` during generation.
    let ok_cfg = BlockNarConfig {
        mode: BlockNarMode::BlockDiffusion,
        block_size: 4,
        max_refinement_steps: 2,
        confidence_threshold: 0.75,
        mask_token_id: Some(mask_id),
        ngram_max: 2,
    };
    let out = qm
        .generate_block_nar_with_metrics(&prefix, &gen_cfg, &ok_cfg)
        .expect("diff w/ baked mask");
    assert!(!out.generation.tokens.contains(&mask_id));
}

#[test]
fn block_diffusion_full_4d_sparse_zero_d2h_and_zero_steady_misses() {
    if !coeus_metal::metal_supports_f16().unwrap_or(false) {
        return;
    }
    let _guard = METAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut moh = MixtureOfHeadsConfig::kv_grouped(2, 1, 1);
    moh.routed_window_size = Some(64);
    let mut moe = MoeConfig::with_shared_expert(4, 2, 128, 64);
    moe.routed_scale_init = 0.0;
    let sparse_cfg = LoopedConfig {
        base: base_tiny_config(256),
        prelude_layers: 1,
        core_blocks: 2,
        num_loops: 3,
        coda_layers: 1,
        shared_kv_across_loops: true,
        use_prelude_injection: false,
        log_length_scale_alpha: 0.0,
        rope_table_cap: 128,
        mol: MolConfig {
            enabled: true,
            target_avg_loops: 1.5,
            budget_loss_weight: 0.05,
            exit_threshold: 0.65,
            min_loops: 1,
            sparse_decode: true,
        },
        mod_cfg: ModConfig {
            enabled: true,
            capacity_ratio: 0.75,
            decode_threshold: 0.45,
            aux_loss_weight: 0.01,
            sparse_decode: true,
            ..ModConfig::default()
        },
        moh: Some(moh),
        moe: Some(moe),
        moe_upcycle: MoeUpcycleStrategy::ReZeroShared,
    };
    let cpu = LoopedCausalLm::<f32, MoiraiBackend>::new(sparse_cfg, 0, 823).expect("sparse");
    let qm = LoopedQ4FusedMetalLm::from_looped_causal_lm_with_scheme(
        &cpu,
        QuantScheme::Q4MixedQ8,
        false,
    )
    .expect("sparse q4-q8");
    let prompt = vec![1usize, 5, 9, 13];
    let gen_cfg = greedy_cfg(12);
    let nar_cfg = BlockNarConfig {
        mode: BlockNarMode::BlockDiffusion,
        block_size: 4,
        max_refinement_steps: 2,
        confidence_threshold: 0.75,
        mask_token_id: None,
        ngram_max: 2,
    };
    let _ = qm
        .generate_block_nar_with_metrics(&prompt, &gen_cfg, &nar_cfg)
        .expect("warmup sparse diff");
    let out = qm
        .generate_block_nar_with_metrics(&prompt, &gen_cfg, &nar_cfg)
        .expect("sparse diff");
    assert!(
        !out.generation.tokens.is_empty() && out.generation.tokens.len() <= 12,
        "expected 1..=12 tokens, got {}",
        out.generation.tokens.len()
    );
    let expected_mask_id = qm
        .config
        .base
        .resolve_nar_mask_token_id(&gen_cfg.stop_token_ids);
    assert!(!out.generation.tokens.contains(&expected_mask_id));
    assert!(out.avg_loops_per_step >= 1.0 && out.avg_loops_per_step <= 3.01);
    assert_eq!(out.telemetry.steady_bind_group_misses, 0);
    assert_eq!(out.telemetry.decode_storage_pool_misses, 0);
}

#[test]
fn block_bidirectional_training_updates_nar_mask_embed_with_frozen_embeddings() {
    use coeus_llm::distill::HybridDistillationConfig;
    use coeus_llm::looped::{LoopedDistillSample, LoopedDistillTrainer};

    let cfg = LoopedConfig {
        base: base_tiny_config(256),
        prelude_layers: 1,
        core_blocks: 1,
        num_loops: 2,
        coda_layers: 1,
        shared_kv_across_loops: true,
        use_prelude_injection: false,
        log_length_scale_alpha: 0.0,
        rope_table_cap: 128,
        mol: MolConfig {
            enabled: false,
            target_avg_loops: 1.5,
            ..MolConfig::default()
        },
        mod_cfg: ModConfig::default(),
        moh: None,
        moe: None,
        moe_upcycle: MoeUpcycleStrategy::ReZeroShared,
    };
    let mut model = LoopedCausalLm::<f32, MoiraiBackend>::new(cfg, 0, 829).expect("model");
    model.freeze_embeddings().expect("freeze_embeddings");
    let mask_id = model.config.base.resolve_nar_mask_token_id(&[]);
    model
        .enable_nar_mask_embedding(mask_id)
        .expect("enable nar_mask_embed");
    let emb_before = model.embed_tokens.weight.tensor.to_vec().expect("emb");
    let mask_before = model
        .nar_mask_embed
        .as_ref()
        .expect("mask")
        .1
        .tensor
        .to_vec()
        .expect("mask_vec");

    let mut trainer = LoopedDistillTrainer::new(
        &model,
        1e-2,
        0.0,
        1.0,
        1,
        4,
        HybridDistillationConfig::default(),
        0.0,
    )
    .expect("trainer");
    let sample = LoopedDistillSample {
        input_ids: vec![1, 2, 3, mask_id, mask_id, 6, mask_id, 8],
        target_ids: vec![2, 3, 4, 5, 6, 7, 8, 9],
        assistant_mask: vec![false, false, true, true, true, true, true, true],
        teacher_top_ids: None,
        teacher_top_logprobs: None,
        top_k: 0,
        anchor_top_ids: None,
        anchor_top_logprobs: None,
        anchor_top_k: 0,
    };
    for _ in 0..2 {
        let m = trainer
            .train_step_with_block_bidirectional(
                &mut model,
                &sample,
                None,
                None,
                None,
                Some((3, 4)),
            )
            .expect("bidir train step");
        assert!(m.total_loss.is_finite());
    }
    let emb_after = model.embed_tokens.weight.tensor.to_vec().expect("emb2");
    let mask_after = model
        .nar_mask_embed
        .as_ref()
        .expect("mask2")
        .1
        .tensor
        .to_vec()
        .expect("mask_vec2");
    assert_eq!(emb_before, emb_after, "embed_tokens must remain frozen");
    let delta: f32 = mask_before
        .iter()
        .zip(&mask_after)
        .map(|(&a, &b)| (a - b).abs())
        .sum();
    assert!(delta > 1e-6, "nar_mask_embed must update (delta={delta})");
}

#[test]
fn diffusion_exact_matches_ar_parity_with_baked_mask_4d_sparse_and_log_scale() {
    if !coeus_metal::metal_supports_f16().unwrap_or(false) {
        return;
    }
    let _guard = METAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prompt: Vec<usize> = vec![1, 5, 9, 13, 17, 5, 9, 13];
    let gen_cfg = greedy_cfg(16);

    // 1. Full-4D sparse + baked nar_mask_embed + exact AR parity (K=4, ref_steps=1 and 2).
    let mut moh = MixtureOfHeadsConfig::kv_grouped(2, 1, 1);
    moh.routed_window_size = Some(64);
    let mut moe = MoeConfig::with_shared_expert(4, 2, 128, 64);
    moe.routed_scale_init = 0.0;
    let sparse_cfg = LoopedConfig {
        base: base_tiny_config(256),
        prelude_layers: 1,
        core_blocks: 2,
        num_loops: 3,
        coda_layers: 1,
        shared_kv_across_loops: true,
        use_prelude_injection: false,
        log_length_scale_alpha: 0.0,
        rope_table_cap: 128,
        mol: MolConfig {
            enabled: true,
            target_avg_loops: 1.5,
            budget_loss_weight: 0.05,
            exit_threshold: 0.65,
            min_loops: 1,
            sparse_decode: true,
        },
        mod_cfg: ModConfig {
            enabled: true,
            capacity_ratio: 0.75,
            decode_threshold: 0.45,
            aux_loss_weight: 0.01,
            sparse_decode: true,
            ..ModConfig::default()
        },
        moh: Some(moh),
        moe: Some(moe),
        moe_upcycle: MoeUpcycleStrategy::ReZeroShared,
    };
    let mut sparse_cpu =
        LoopedCausalLm::<f32, MoiraiBackend>::new(sparse_cfg, 0, 907).expect("cpu");
    let mask_id = sparse_cpu.config.base.resolve_nar_mask_token_id(&[]);
    sparse_cpu
        .enable_nar_mask_embedding(mask_id)
        .expect("enable mask");
    let sparse_qm = LoopedQ4FusedMetalLm::from_looped_causal_lm_with_scheme(
        &sparse_cpu,
        QuantScheme::Q4MixedQ8,
        false,
    )
    .expect("q4-q8");
    let ar_sparse = sparse_qm
        .generate_with_metrics(&prompt, &gen_cfg)
        .expect("ar sparse");
    for ref_steps in [1usize, 2usize] {
        let nar_cfg = BlockNarConfig {
            mode: BlockNarMode::BlockDiffusion,
            block_size: 4,
            max_refinement_steps: ref_steps,
            confidence_threshold: 0.75,
            mask_token_id: Some(mask_id),
            ngram_max: 2,
        };
        let _ = sparse_qm
            .generate_block_diffusion_verified_with_metrics(&prompt, &gen_cfg, &nar_cfg)
            .expect("warmup diff-exact");
        let out = sparse_qm
            .generate_block_diffusion_verified_with_metrics(&prompt, &gen_cfg, &nar_cfg)
            .expect("diff-exact");
        assert_eq!(
            out.generation.tokens, ar_sparse.generation.tokens,
            "DiffusionExact (ref_steps={ref_steps}) diverged from AR on Full-4D sparse model"
        );
        assert_eq!(out.telemetry.steady_bind_group_misses, 0);
        assert_eq!(out.telemetry.decode_storage_pool_misses, 0);
    }

    // 2. Log-length attention scaling past `rope_table_cap` drops cleanly to `cur_k = 1`.
    let cap_cfg = LoopedConfig {
        base: base_tiny_config(256),
        prelude_layers: 1,
        core_blocks: 2,
        num_loops: 2,
        coda_layers: 1,
        shared_kv_across_loops: true,
        use_prelude_injection: false,
        log_length_scale_alpha: 0.25,
        rope_table_cap: 12,
        mol: MolConfig {
            enabled: false,
            target_avg_loops: 1.5,
            ..MolConfig::default()
        },
        mod_cfg: ModConfig::default(),
        moh: None,
        moe: None,
        moe_upcycle: MoeUpcycleStrategy::ReZeroShared,
    };
    let cap_cpu = LoopedCausalLm::<f32, MoiraiBackend>::new(cap_cfg, 0, 919).expect("cap cpu");
    let cap_qm = LoopedQ4FusedMetalLm::from_looped_causal_lm_with_scheme(
        &cap_cpu,
        QuantScheme::Q4MixedQ8,
        false,
    )
    .expect("cap q4-q8");
    let ar_cap = cap_qm
        .generate_with_metrics(&prompt, &gen_cfg)
        .expect("ar cap");
    let cap_nar_cfg = BlockNarConfig {
        mode: BlockNarMode::BlockDiffusion,
        block_size: 4,
        max_refinement_steps: 2,
        confidence_threshold: 0.75,
        mask_token_id: None,
        ngram_max: 2,
    };
    let cap_out = cap_qm
        .generate_block_diffusion_verified_with_metrics(&prompt, &gen_cfg, &cap_nar_cfg)
        .expect("diff-exact cap");
    assert_eq!(cap_out.generation.tokens, ar_cap.generation.tokens);
}

#[test]
fn partial_kv_grow_keeps_workspace_valid_and_matches_fresh_decode() {
    if !coeus_metal::metal_supports_f16().unwrap_or(false) {
        return;
    }
    let _guard = METAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut base = base_tiny_config(256);
    base.max_position_embeddings = 1024;
    let cfg = LoopedConfig {
        base,
        prelude_layers: 1,
        core_blocks: 1,
        num_loops: 2,
        coda_layers: 1,
        shared_kv_across_loops: true,
        use_prelude_injection: false,
        log_length_scale_alpha: 0.0,
        rope_table_cap: 128,
        mol: MolConfig {
            enabled: false,
            target_avg_loops: 1.5,
            ..MolConfig::default()
        },
        mod_cfg: ModConfig::default(),
        moh: None,
        moe: None,
        moe_upcycle: MoeUpcycleStrategy::ReZeroShared,
    };
    let cpu = LoopedCausalLm::<f32, MoiraiBackend>::new(cfg, 0, 941).expect("cpu");
    let qm = LoopedQ4FusedMetalLm::from_looped_causal_lm_with_scheme(
        &cpu,
        QuantScheme::Q8Group64,
        false,
    )
    .expect("q8");
    // Short run allocates kv_stride = 512; long run grows KV caches to 1024 in place.
    let short_prompt = vec![1usize, 3, 5, 7];
    let _ = qm
        .generate_with_metrics(&short_prompt, &greedy_cfg(8))
        .expect("short decode");
    let long_prompt: Vec<usize> = (1..=520).map(|i| i % 200 + 1).collect();
    let long_cfg = greedy_cfg(12);
    let grown = qm
        .generate_with_metrics(&long_prompt, &long_cfg)
        .expect("grown KV decode");
    qm.clear_workspace();
    let fresh = qm
        .generate_with_metrics(&long_prompt, &long_cfg)
        .expect("fresh KV decode");
    assert_eq!(
        grown.generation.tokens, fresh.generation.tokens,
        "partial KV grow must match fresh workspace decode"
    );
    assert_eq!(grown.telemetry.decode_storage_pool_misses, 0);
}

#[test]
fn block_bidirectional_moh_metal_matches_cpu_ref() {
    if !coeus_metal::metal_supports_f16().unwrap_or(false) {
        return;
    }
    let _guard = METAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut moh = MixtureOfHeadsConfig::kv_grouped(2, 1, 1);
    moh.routed_window_size = Some(4);
    moh.routed_sink_tokens = 1;
    let cfg = LoopedConfig {
        base: base_tiny_config(256),
        prelude_layers: 1,
        core_blocks: 1,
        num_loops: 2,
        coda_layers: 1,
        shared_kv_across_loops: true,
        use_prelude_injection: false,
        log_length_scale_alpha: 0.0,
        rope_table_cap: 128,
        mol: MolConfig {
            enabled: false,
            target_avg_loops: 1.5,
            ..MolConfig::default()
        },
        mod_cfg: ModConfig::default(),
        moh: Some(moh),
        moe: None,
        moe_upcycle: MoeUpcycleStrategy::ReZeroShared,
    };
    let cpu = LoopedCausalLm::<f32, MoiraiBackend>::new(cfg, 0, 967).expect("cpu moh");
    let prefix = vec![2usize, 7, 11, 19];
    let block = vec![23usize, 29, 31, 37];
    let mut all_ids = prefix.clone();
    all_ids.extend_from_slice(&block);
    let aux = cpu
        .forward_with_block_bidirectional(&all_ids, 1, 0, Some((prefix.len(), block.len())))
        .expect("cpu moh bi");
    let all_logits = cpu
        .project_lm_head(&aux.hidden)
        .expect("cpu moh lm_head")
        .tensor
        .to_vec()
        .expect("cpu moh to_vec");
    let vocab = cpu.config.base.vocab_size;
    let ref_bi = &all_logits[prefix.len() * vocab..];
    let qm = LoopedQ4FusedMetalLm::from_looped_causal_lm_with_scheme(
        &cpu,
        QuantScheme::Q8Group64,
        false,
    )
    .expect("metal moh q8");
    let got_bi = qm
        .forward_block_bidirectional_logits_f32(&prefix, &block)
        .expect("metal moh bi");
    assert_eq!(ref_bi.len(), got_bi.len());
    let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (&a, &b) in ref_bi.iter().zip(got_bi.iter()) {
        dot += (a as f64) * (b as f64);
        na += (a as f64) * (a as f64);
        nb += (b as f64) * (b as f64);
    }
    let cos = dot / (na.sqrt() * nb.sqrt());
    assert!(
        cos > 0.995,
        "MoH bidirectional multi-query Metal logits must match CPU ref (cos={cos:.6})"
    );
}
