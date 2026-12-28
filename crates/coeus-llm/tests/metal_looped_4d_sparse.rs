#![cfg(feature = "metal")]
#![allow(clippy::cast_precision_loss, clippy::unwrap_used, clippy::print_stderr)]

use coeus_autograd::Var;
use coeus_core::MoiraiBackend;
use coeus_llm::{
    CausalLm, CausalLmConfig, GenerationConfig, LoopInitStrategy, LoopedCausalLm, LoopedConfig,
    LoopedQ4FusedMetalLm, ModConfig, ModelFamily, MolConfig, QuantScheme,
};
use coeus_nn::{MixtureOfHeadsConfig, MoeConfig, MoeUpcycleStrategy, RopeScaling, RouterConfig};
use coeus_tensor::Tensor;
use std::sync::Mutex;

static METAL_4D_LOCK: Mutex<()> = Mutex::new(());

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(x.is_finite() && y.is_finite(), "non-finite logit: {x}, {y}");
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-12)
}

fn base_cfg_4d(
    hidden: usize,
    inter: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    layers: usize,
) -> CausalLmConfig {
    CausalLmConfig {
        family: ModelFamily::Qwen3,
        vocab_size: 128,
        hidden_size: hidden,
        intermediate_size: inter,
        num_hidden_layers: layers,
        num_attention_heads: n_q,
        num_key_value_heads: n_kv,
        head_dim,
        max_position_embeddings: 512,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        rope_scaling: RopeScaling::None,
        tie_word_embeddings: true,
        qk_norm: true,
        attention_bias: false,
        bos_token_id: Some(1),
        eos_token_id: None,
        eos_token_ids: vec![],
        pad_token_id: None,
        sliding_window: None,
        num_sink_tokens: 0,
        cache_relative_rope: false,
        kv_sparse_top_k: None,
        gradient_checkpointing: false,
    }
}

fn build_4d_model(
    sparse_mol: bool,
    sparse_mod: bool,
    use_mlp_router: bool,
    mod_bias: f32,
    mol_exit_threshold: f64,
    seed: u64,
) -> LoopedCausalLm<f32, MoiraiBackend> {
    let base = base_cfg_4d(128, 128, 4, 4, 64, 4);
    let mut moh_cfg = MixtureOfHeadsConfig::kv_grouped(4, 1, 1);
    moh_cfg.router = RouterConfig {
        mlp_hidden: use_mlp_router.then_some(16),
        use_bias: use_mlp_router,
        use_norm_feature: use_mlp_router,
        ..RouterConfig::new(3, 1)
    };
    let mut moe_cfg = MoeConfig::with_shared_expert(4, 1, 64, 64);
    moe_cfg.router = RouterConfig {
        mlp_hidden: use_mlp_router.then_some(16),
        use_bias: use_mlp_router,
        use_norm_feature: use_mlp_router,
        ..RouterConfig::new(4, 1)
    };
    let looped_cfg = LoopedConfig {
        base: base.clone(),
        prelude_layers: 1,
        core_blocks: 2,
        num_loops: 3,
        coda_layers: 1,
        shared_kv_across_loops: true,
        use_prelude_injection: false,
        log_length_scale_alpha: 0.05,
        rope_table_cap: 256,
        mol: MolConfig {
            enabled: true,
            target_avg_loops: 2.0,
            budget_loss_weight: 0.05,
            exit_threshold: mol_exit_threshold,
            min_loops: 1,
            sparse_decode: sparse_mol,
        },
        mod_cfg: ModConfig {
            enabled: sparse_mod,
            capacity_ratio: 0.5,
            min_seq_len: 8,
            aux_loss_weight: 0.02,
            decode_threshold: 0.5,
            causal_predictor_weight: 0.1,
            sparse_decode: sparse_mod,
        },
        moh: Some(moh_cfg),
        moe: Some(moe_cfg),
        moe_upcycle: MoeUpcycleStrategy::ClusteredSplit,
    };
    let teacher = CausalLm::<f32, MoiraiBackend>::new(base, seed).unwrap();
    let mut model = LoopedCausalLm::<f32, MoiraiBackend>::from_causal_lm(
        &teacher,
        looped_cfg,
        LoopInitStrategy::StridedFirst,
        0,
        seed + 1,
    )
    .unwrap();
    let backend = MoiraiBackend;
    for mr in &mut model.mod_routers {
        mr.bias = Some(Var::new(Tensor::full_on([1], mod_bias, &backend).unwrap(), false).unwrap());
    }
    // Give deterministic routing margins so Q4 quantization cannot flip an argmax tie.
    for blk in model
        .prelude
        .iter_mut()
        .chain(model.core.iter_mut())
        .chain(model.coda.iter_mut())
    {
        if let Some(ref mut g) = blk.moh_gate {
            g.router.load_balance_bias = vec![1.5, 0.0, 0.0];
        }
        if let Some(ref mut m) = blk.moe {
            m.router.load_balance_bias = vec![1.5, 0.0, 0.0, 0.0];
        }
    }
    model
}

#[test]
fn metal_mlp_router_bias_norm_feature_parity() {
    let _guard = METAL_4D_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !coeus_metal::metal_supports_f16().unwrap_or(false) {
        return;
    }
    let cpu = build_4d_model(false, false, true, 0.0, 1.0, 701);
    let prompt: Vec<usize> = vec![4, 8, 12, 16, 20, 24, 28, 32];
    let vocab = cpu.config.base.vocab_size;
    let (ref_all, _) = cpu.forward_logits_and_aux(&prompt, 1).unwrap();
    let ref_last = &ref_all.tensor.as_slice()[(prompt.len() - 1) * vocab..prompt.len() * vocab];

    for (tag, scheme, min_cos) in [
        ("Q8", QuantScheme::Q8Group64, 0.999),
        ("Q4", QuantScheme::Q4Group64, 0.90),
    ] {
        let qm =
            LoopedQ4FusedMetalLm::from_looped_causal_lm_with_scheme(&cpu, scheme, false).unwrap();
        let got = qm.forward_last_logits_f32(&prompt).unwrap();
        let cos = cosine_sim(ref_last, &got);
        assert!(
            cos > min_cos,
            "MLP router {tag} parity failed: cos={cos:.6} <= {min_cos}"
        );
    }
}

#[test]
fn metal_4d_sparse_mol_mod_zero_d2h_and_zero_steady_misses() {
    let _guard = METAL_4D_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !coeus_metal::metal_supports_f16().unwrap_or(false) {
        return;
    }
    let prompt: Vec<usize> = vec![3, 7, 11, 13, 17, 19, 23, 29];
    let gen_cfg = GenerationConfig {
        max_new_tokens: 10,
        temperature: 0.0,
        repetition_penalty: 1.0,
        stop_token_ids: vec![],
        ..GenerationConfig::default()
    };
    let prompts_b8: Vec<&[usize]> = vec![prompt.as_slice(); 8];

    // Case 1: MoD forces active_count == 0 (bias = -10.0), MoL + MoH + MoE all enabled, Q4 & Q8.
    let skip_all_model = build_4d_model(true, true, true, -10.0, 0.85, 801);
    for (tag, scheme) in [
        ("Q8", QuantScheme::Q8Group64),
        ("Q4", QuantScheme::Q4Group64),
    ] {
        let qm =
            LoopedQ4FusedMetalLm::from_looped_causal_lm_with_scheme(&skip_all_model, scheme, false)
                .unwrap();
        let _ = qm.generate_with_metrics(&prompt, &gen_cfg).unwrap();
        let b1 = qm.generate_with_metrics(&prompt, &gen_cfg).unwrap();
        assert_eq!(b1.generation.tokens.len(), 10);
        assert_eq!(
            b1.telemetry.steady_bind_group_misses, 0,
            "4D skip-all {tag} B=1 must have 0 steady bind-group misses"
        );
        assert_eq!(
            b1.telemetry.decode_storage_pool_misses, 0,
            "4D skip-all {tag} B=1 must have 0 storage-pool misses"
        );

        let _ = qm
            .generate_batched_with_metrics(&prompts_b8, &gen_cfg)
            .unwrap();
        let b8 = qm
            .generate_batched_with_metrics(&prompts_b8, &gen_cfg)
            .unwrap();
        assert_eq!(b8.sequences.len(), 8);
        assert_eq!(
            b8.telemetry.steady_bind_group_misses, 0,
            "4D skip-all {tag} B=8 must have 0 steady bind-group misses"
        );
        assert_eq!(
            b8.telemetry.decode_storage_pool_misses, 0,
            "4D skip-all {tag} B=8 must have 0 storage-pool misses"
        );
        // All identical prompts in B=8 must match B=1 greedily!
        for (i, seq) in b8.sequences.iter().enumerate() {
            assert_eq!(
                seq, &b1.generation.tokens,
                "4D skip-all {tag} B=8 seq[{i}] diverged from B=1"
            );
        }
    }

    // Case 2: SparseMoL-only parity vs host-synced `run_general_pipeline` (`sparse_decode = false`).
    let active_sparse = build_4d_model(true, false, true, 0.0, 0.85, 811);
    let active_host = build_4d_model(false, false, true, 0.0, 0.85, 811);
    let qm_sparse = LoopedQ4FusedMetalLm::from_looped_causal_lm_with_scheme(
        &active_sparse,
        QuantScheme::Q8Group64,
        false,
    )
    .unwrap();
    let qm_host = LoopedQ4FusedMetalLm::from_looped_causal_lm_with_scheme(
        &active_host,
        QuantScheme::Q8Group64,
        false,
    )
    .unwrap();
    let out_sparse = qm_sparse.generate_with_metrics(&prompt, &gen_cfg).unwrap();
    let out_host = qm_host.generate_with_metrics(&prompt, &gen_cfg).unwrap();
    assert_eq!(
        out_sparse.generation.tokens, out_host.generation.tokens,
        "Zero-D2H SparseMoL Q8 tokens must match host-synced MoL exactly"
    );
    // Staggered distinct prompts across B=4 must match individual B=1 runs with 0 steady misses.
    let p_stag = [
        vec![3usize, 7, 11, 13, 17, 19, 23, 29],
        vec![5, 9, 13, 17, 21, 25, 29, 33],
        vec![4, 8, 12, 16, 20, 24, 28, 32],
        vec![6, 10, 14, 18, 22, 26, 30, 34],
    ];
    let p_refs: Vec<&[usize]> = p_stag.iter().map(Vec::as_slice).collect();
    let expected_b1: Vec<Vec<usize>> = p_stag
        .iter()
        .map(|p| {
            qm_sparse
                .generate_with_metrics(p, &gen_cfg)
                .unwrap()
                .generation
                .tokens
        })
        .collect();
    let _ = qm_sparse
        .generate_batched_with_metrics(&p_refs, &gen_cfg)
        .unwrap();
    let b4_stag = qm_sparse
        .generate_batched_with_metrics(&p_refs, &gen_cfg)
        .unwrap();
    assert_eq!(b4_stag.telemetry.steady_bind_group_misses, 0);
    assert_eq!(b4_stag.telemetry.decode_storage_pool_misses, 0);
    for (i, (got, exp)) in b4_stag.sequences.iter().zip(expected_b1.iter()).enumerate() {
        assert_eq!(got, exp, "staggered B=4 seq[{i}] diverged from B=1");
    }

    // Case 3: `mol.exit_threshold == 1.0 && sparse_decode == true` must match unweighted full-depth.
    let full_sparse = build_4d_model(true, false, true, 0.0, 1.0, 821);
    let full_dense = build_4d_model(false, false, true, 0.0, 1.0, 821);
    let qm_fs = LoopedQ4FusedMetalLm::from_looped_causal_lm_with_scheme(
        &full_sparse,
        QuantScheme::Q8Group64,
        false,
    )
    .unwrap();
    let qm_fd = LoopedQ4FusedMetalLm::from_looped_causal_lm_with_scheme(
        &full_dense,
        QuantScheme::Q8Group64,
        false,
    )
    .unwrap();
    assert_eq!(
        qm_fs
            .generate_with_metrics(&prompt, &gen_cfg)
            .unwrap()
            .generation
            .tokens,
        qm_fd
            .generate_with_metrics(&prompt, &gen_cfg)
            .unwrap()
            .generation
            .tokens,
        "exit_threshold=1.0 with sparse_decode=true must match unweighted full-depth"
    );

    // Case 4: Non-unit MoH weights (`top_k = 2, routed_scale = 0.75, shared_scale = 1.25`)
    // + MLP router (`r = 32`) execute on the zero-D2H path (unlocked by hephaestus-wgpu 0.48.1)
    // and match the head-masked pipeline.
    let base_moh = base_cfg_4d(128, 128, 4, 4, 64, 4);
    let mut moh2 = MixtureOfHeadsConfig::kv_grouped(4, 1, 2);
    moh2.routed_weight_scale = 0.75;
    moh2.shared_weight_scale = 1.25;
    moh2.router.mlp_hidden = Some(32);
    moh2.router.use_bias = true;
    moh2.router.norm_topk_prob = false;
    let cfg_moh2 = LoopedConfig {
        base: base_moh,
        prelude_layers: 1,
        core_blocks: 1,
        num_loops: 2,
        coda_layers: 1,
        shared_kv_across_loops: true,
        use_prelude_injection: false,
        log_length_scale_alpha: 0.05,
        rope_table_cap: 256,
        mol: MolConfig {
            enabled: true,
            target_avg_loops: 1.5,
            budget_loss_weight: 0.05,
            exit_threshold: 0.85,
            min_loops: 1,
            sparse_decode: true,
        },
        mod_cfg: ModConfig::default(),
        moh: Some(moh2),
        moe: None,
        moe_upcycle: MoeUpcycleStrategy::ReZeroShared,
    };
    let cpu_moh2 = LoopedCausalLm::<f32, MoiraiBackend>::new(cfg_moh2, 0, 831).unwrap();
    let qm_moh2 = LoopedQ4FusedMetalLm::from_looped_causal_lm_with_scheme(
        &cpu_moh2,
        QuantScheme::Q8Group64,
        false,
    )
    .unwrap();
    let mut cpu_moh2_host = cpu_moh2.clone();
    cpu_moh2_host.config.mol.sparse_decode = false;
    cpu_moh2_host.config.mod_cfg.sparse_decode = false;
    let qm_moh2_host = LoopedQ4FusedMetalLm::from_looped_causal_lm_with_scheme(
        &cpu_moh2_host,
        QuantScheme::Q8Group64,
        false,
    )
    .unwrap();
    let got_moh2 = qm_moh2.generate_with_metrics(&prompt, &gen_cfg).unwrap();
    let host_moh2 = qm_moh2_host
        .generate_with_metrics(&prompt, &gen_cfg)
        .unwrap();
    assert_eq!(got_moh2.generation.tokens.len(), 10);
    assert_eq!(
        got_moh2.telemetry.steady_bind_group_misses, 0,
        "Case 4 zero-D2H path must hit zero steady bind-group misses"
    );
    assert_eq!(
        got_moh2.telemetry.decode_storage_pool_misses, 0,
        "Case 4 zero-D2H path must hit zero decode storage-pool misses"
    );
    assert_eq!(
        got_moh2.generation.tokens, host_moh2.generation.tokens,
        "Non-unit MoH weights + MLP router zero-D2H 4D path must match head-masked pipeline"
    );

    // Case 5: Negative check — linear router with non-zero bias must fail fast at Metal upload.
    let mut bad_bias = build_4d_model(false, false, false, 0.0, 1.0, 841);
    let backend = MoiraiBackend;
    bad_bias.prelude[0]
        .moh_gate
        .as_mut()
        .unwrap()
        .router
        .gate
        .bias = Some(Var::new(Tensor::full_on([3], 0.5_f32, &backend).unwrap(), false).unwrap());
    let err = LoopedQ4FusedMetalLm::from_looped_causal_lm_with_scheme(
        &bad_bias,
        QuantScheme::Q8Group64,
        false,
    )
    .err()
    .expect("linear router with non-zero bias must be rejected");
    assert!(
        err.contains("does not support non-zero bias"),
        "unexpected error: {err}"
    );
}

#[test]
fn metal_q4_mixed_q8_and_zero_d2h_exact_avg_loops() {
    let _guard = METAL_4D_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !coeus_metal::metal_supports_f16().unwrap_or(false) {
        return;
    }
    let mut cpu = build_4d_model(true, false, true, 0.0, 0.5, 953);
    // Positively bias MoL gate 0 so tokens trigger early exit on loop 1.
    let backend = MoiraiBackend;
    if let Some(ref mut bias) = cpu.mol_halting_gates[0].bias {
        bias.tensor = Tensor::full_on([1], 2.0_f32, &backend).unwrap();
    }
    let prompt: Vec<usize> = vec![4, 8, 12, 16, 20, 24, 28, 32];
    let vocab = cpu.config.base.vocab_size;
    let (ref_all, _) = cpu.forward_logits_and_aux(&prompt, 1).unwrap();
    let ref_last = &ref_all.tensor.as_slice()[(prompt.len() - 1) * vocab..prompt.len() * vocab];

    let qm = LoopedQ4FusedMetalLm::from_looped_causal_lm_with_scheme(
        &cpu,
        QuantScheme::Q4MixedQ8,
        false,
    )
    .expect("build Q4MixedQ8 looped Metal model");
    assert_eq!(qm.scheme(), QuantScheme::Q4MixedQ8);
    assert_eq!(qm.scheme().label(), "Q4-Q8");
    let bpw = qm.weight_stats().bits_per_linear_weight;
    assert!(
        bpw > 4.5 && bpw < 8.5,
        "expected Q4MixedQ8 bpw strictly between 4.5 and 8.5, got {bpw:.3}"
    );
    let got_logits = qm.forward_last_logits_f32(&prompt).unwrap();
    let cos = cosine_sim(ref_last, &got_logits);
    assert!(
        cos > 0.90,
        "Q4MixedQ8 parity failed: cos={cos:.6} <= 0.90"
    );

    let gen_cfg = GenerationConfig {
        max_new_tokens: 10,
        temperature: 0.0,
        repetition_penalty: 1.0,
        stop_token_ids: vec![],
        ..GenerationConfig::default()
    };
    let cpu_gen = cpu.generate_with_metrics(&prompt, &gen_cfg, 8).unwrap();
    let b1 = qm.generate_with_metrics(&prompt, &gen_cfg).unwrap();
    assert_eq!(b1.telemetry.steady_bind_group_misses, 0);
    assert_eq!(b1.telemetry.decode_storage_pool_misses, 0);
    assert_eq!(
        b1.loop_exit_histogram.iter().sum::<usize>(),
        b1.telemetry.decode_steps,
        "zero-D2H exit histogram must sum to decode_steps"
    );
    assert!(
        b1.avg_loops_per_token < 3.0,
        "zero-D2H exact avg_loops should reflect early exit (<3.0), got {:.3} (cpu={:.3}, hist={:?})",
        b1.avg_loops_per_token,
        cpu_gen.avg_loops_per_token,
        b1.loop_exit_histogram
    );

    // Batched path must also reset/read back exact counter with zero steady misses.
    let prompts: Vec<&[usize]> = vec![prompt.as_slice(); 4];
    let bat = qm.generate_batched_with_metrics(&prompts, &gen_cfg).unwrap();
    assert_eq!(bat.telemetry.steady_bind_group_misses, 0);
    assert_eq!(bat.telemetry.decode_storage_pool_misses, 0);
    assert!(
        bat.avg_loops_per_step < 3.0,
        "batched zero-D2H exact avg_loops_per_step should reflect early exit (<3.0), got {:.3}",
        bat.avg_loops_per_step
    );
}

#[test]
#[ignore]
fn bench_metal_4d_sparse_mol_mod_throughput() {
    let _guard = METAL_4D_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !coeus_metal::metal_supports_f16().unwrap_or(false) {
        return;
    }
    let prompt: Vec<usize> = vec![3, 7, 11, 13, 17, 19, 23, 29];
    let gen_cfg = GenerationConfig {
        max_new_tokens: 64,
        temperature: 0.0,
        repetition_penalty: 1.0,
        stop_token_ids: vec![],
        ..GenerationConfig::default()
    };

    for (mode_label, sparse_mol, sparse_mod, mod_bias) in [
        ("dense_host_mol", false, false, 0.0),
        ("4d_sparse_mol_only", true, false, 0.0),
        ("4d_sparse_mod_skip_all", true, true, -10.0),
        ("4d_sparse_mod_all_active", true, true, 10.0),
    ] {
        let model = build_4d_model(sparse_mol, sparse_mod, true, mod_bias, 0.85, 901);
        for (qtag, scheme) in [
            ("Q4", QuantScheme::Q4Group64),
            ("Q8", QuantScheme::Q8Group64),
        ] {
            let qm = LoopedQ4FusedMetalLm::from_looped_causal_lm_with_scheme(&model, scheme, false)
                .unwrap();
            let _ = qm.generate_with_metrics(&prompt, &gen_cfg).unwrap();
            let b1 = qm.generate_with_metrics(&prompt, &gen_cfg).unwrap();
            eprintln!(
                "[BENCH] {mode_label} {qtag} B=1: {:.1} tok/s (decode_ms={:.2}, bg_miss={}, sp_miss={})",
                b1.generation.tok_per_sec,
                b1.generation.decode_ms,
                b1.telemetry.steady_bind_group_misses,
                b1.telemetry.decode_storage_pool_misses,
            );
            for b in [4usize, 8] {
                let ps: Vec<&[usize]> = vec![prompt.as_slice(); b];
                let _ = qm.generate_batched_with_metrics(&ps, &gen_cfg).unwrap();
                let out = qm.generate_batched_with_metrics(&ps, &gen_cfg).unwrap();
                eprintln!(
                    "[BENCH] {mode_label} {qtag} B={b}: {:.1} agg tok/s (step_ms={:.3}, bg_miss={}, sp_miss={})",
                    out.aggregate_tok_per_sec,
                    out.step_ms,
                    out.telemetry.steady_bind_group_misses,
                    out.telemetry.decode_storage_pool_misses,
                );
            }
        }
    }
}
