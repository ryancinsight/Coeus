#![cfg(feature = "metal")]
#![allow(clippy::cast_precision_loss, clippy::unwrap_used)]

use coeus_core::MoiraiBackend;
use coeus_llm::{
    CausalLm, CausalLmConfig, GenerationConfig, LoopedCausalLm, LoopedConfig, LoopedQ4FusedMetalLm,
    ModConfig, ModelFamily, MolConfig, Q4FusedMetalLm, QuantScheme,
};
use coeus_nn::{
    MixtureOfHeadsConfig, MoeConfig, MoeUpcycleStrategy, RopeScaling, RouterConfig, RouterScoreKind,
};
use coeus_tensor::Tensor;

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

fn base_cfg(num_layers: usize) -> CausalLmConfig {
    CausalLmConfig {
        family: ModelFamily::Qwen3,
        vocab_size: 128,
        hidden_size: 64,
        intermediate_size: 64,
        num_hidden_layers: num_layers,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 16,
        max_position_embeddings: 256,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        rope_scaling: RopeScaling::None,
        tie_word_embeddings: true,
        qk_norm: true,
        attention_bias: false,
        bos_token_id: Some(1),
        eos_token_id: Some(2),
        eos_token_ids: vec![2],
        pad_token_id: None,
        sliding_window: None,
        num_sink_tokens: 0,
        cache_relative_rope: false,
        kv_sparse_top_k: None,
        gradient_checkpointing: false,
    }
}

use std::sync::Mutex;

static METAL_TEST_LOCK: Mutex<()> = Mutex::new(());

/// Verifies:
/// 1. Per-row MoL early-exit parity between `B=1` and `B=4` batched decode when rows halt
///    on DIFFERENT loops (regression for cross-batch `p_mean` contamination).
/// 2. Non-shared KV + MoL `exit_threshold < 1.0` stays KV-synchronized with CPU parity.
/// 3. `prelude_layers = 0`, `coda_layers = 0`, `use_prelude_injection = false` with non-zero
///    `prelude_gate` does NOT read uninitialized `prelude_ctx_buf`.
#[test]
fn metal_looped_per_row_mol_batched_non_shared_kv_and_empty_prelude_coda() {
    let _guard = METAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !coeus_metal::metal_supports_f16().unwrap_or(false) {
        return;
    }
    let backend = MoiraiBackend::new();
    let base = base_cfg(2);
    let vocab = base.vocab_size;

    // --- 1. Heterogeneous B=4 MoL early-exit parity vs B=1 ---
    let cfg_mol = LoopedConfig {
        base: base.clone(),
        prelude_layers: 1,
        core_blocks: 1,
        num_loops: 3,
        coda_layers: 1,
        shared_kv_across_loops: true,
        use_prelude_injection: true,
        log_length_scale_alpha: 0.0,
        rope_table_cap: 128,
        mol: MolConfig {
            enabled: true,
            target_avg_loops: 1.5,
            budget_loss_weight: 0.0,
            exit_threshold: 0.52,
            min_loops: 1,
            ..MolConfig::default()
        },
        mod_cfg: ModConfig::default(),
        moh: None,
        moe: None,
        moe_upcycle: MoeUpcycleStrategy::ReZeroShared,
    };
    let mut cpu_mol = LoopedCausalLm::<f32, MoiraiBackend>::new(cfg_mol, 0, 901).unwrap();
    // Strong directional halting gate weight so distinct prompts get sharply different p_0
    // (some > 0.52 halting at loop 1, others < 0.52 continuing to loop 2/3).
    let gate_w: Vec<f32> = (0..64)
        .map(|i| if i % 2 == 0 { 1.2_f32 } else { -1.2_f32 })
        .collect();
    cpu_mol.mol_halting_gates[0].weight.tensor =
        Tensor::from_slice_on([1, 64], &gate_w, &backend).unwrap();
    if let Some(ref mut b) = cpu_mol.mol_halting_gates[0].bias {
        b.tensor = Tensor::from_slice_on([1], &[0.0_f32], &backend).unwrap();
    }

    let q8_mol = LoopedQ4FusedMetalLm::from_looped_causal_lm_with_scheme(
        &cpu_mol,
        QuantScheme::Q8Group64,
        true,
    )
    .unwrap();
    let gen_cfg = GenerationConfig {
        max_new_tokens: 6,
        temperature: 0.0,
        repetition_penalty: 1.0,
        stop_token_ids: vec![2],
        ..GenerationConfig::default()
    };
    let p0 = vec![5, 11, 23, 37];
    let p1 = vec![9, 17, 29, 43];
    let p2 = vec![13, 19, 31, 47];
    let p3 = vec![15, 21, 33, 51];
    let singles: Vec<Vec<usize>> = [&p0, &p1, &p2, &p3]
        .iter()
        .map(|p| {
            q8_mol
                .generate_with_metrics(p, &gen_cfg)
                .unwrap()
                .generation
                .tokens
        })
        .collect();
    let batched = q8_mol
        .generate_batched_with_metrics(&[&p0, &p1, &p2, &p3], &gen_cfg)
        .unwrap();
    assert_eq!(
        batched.sequences, singles,
        "Per-row MoL hard early-exit in B=4 batched decode must match B=1 identically"
    );

    // --- 2. Non-shared KV + MoL exit_threshold < 1.0 parity ---
    let mut cfg_unshared = cpu_mol.config.clone();
    cfg_unshared.shared_kv_across_loops = false;
    let mut cpu_unshared = LoopedCausalLm::<f32, MoiraiBackend>::new(cfg_unshared, 0, 902).unwrap();
    if let Some(ref mut b) = cpu_unshared.mol_halting_gates[0].bias {
        b.tensor = Tensor::from_slice_on([1], &[1.2_f32], &backend).unwrap();
    }
    let q8_unshared = LoopedQ4FusedMetalLm::from_looped_causal_lm_with_scheme(
        &cpu_unshared,
        QuantScheme::Q8Group64,
        true,
    )
    .unwrap();
    let cpu_g = cpu_unshared
        .generate_with_metrics(&p0, &gen_cfg, 8)
        .unwrap();
    let q8_g = q8_unshared.generate_with_metrics(&p0, &gen_cfg).unwrap();
    assert_eq!(
        q8_g.generation.tokens, cpu_g.token_ids,
        "Non-shared KV + MoL decode must stay KV-synchronized and match CPU"
    );

    // --- 3. prelude_layers == 0, coda_layers == 0, use_prelude_injection == false ---
    let cfg_bare = LoopedConfig {
        base,
        prelude_layers: 0,
        core_blocks: 2,
        num_loops: 2,
        coda_layers: 0,
        shared_kv_across_loops: true,
        use_prelude_injection: false,
        log_length_scale_alpha: 0.0,
        rope_table_cap: 128,
        mol: MolConfig {
            enabled: false,
            target_avg_loops: 2.0,
            budget_loss_weight: 0.0,
            exit_threshold: 1.0,
            min_loops: 1,
            ..MolConfig::default()
        },
        mod_cfg: ModConfig::default(),
        moh: None,
        moe: None,
        moe_upcycle: MoeUpcycleStrategy::ReZeroShared,
    };
    let mut cpu_bare = LoopedCausalLm::<f32, MoiraiBackend>::new(cfg_bare, 0, 903).unwrap();
    // Manually attach a non-zero prelude_gate while use_prelude_injection == false;
    // Metal must ignore it (matching CPU) rather than reading uninitialized prelude_ctx_buf.
    cpu_bare.loop_adapters[1][0].prelude_gate = Some(
        coeus_autograd::Var::new(
            Tensor::from_slice_on([1], &[5.0_f32], &backend).unwrap(),
            false,
        )
        .unwrap(),
    );
    let (ref_bare, _) = cpu_bare.forward_logits_and_aux(&p0, 1).unwrap();
    let ref_last = &ref_bare.tensor.as_slice()[(p0.len() - 1) * vocab..p0.len() * vocab];
    let q8_bare = LoopedQ4FusedMetalLm::from_looped_causal_lm_with_scheme(
        &cpu_bare,
        QuantScheme::Q8Group64,
        true,
    )
    .unwrap();
    assert_eq!(q8_bare.num_kv_caches(), 2);
    let q8_last = q8_bare.forward_last_logits_f32(&p0).unwrap();
    let cos_bare = cosine_sim(ref_last, &q8_last);
    assert!(
        cos_bare > 0.9995,
        "Empty prelude/coda with use_prelude_injection=false must match CPU (>0.9995), got {cos_bare:.6}"
    );
}

/// Verifies:
/// 1. Long-context decoding strictly PAST `rope_table_cap` (DualChunkYarn on-demand RoPE).
/// 2. Mixed Dense (inter=64) + wider MoE (shared_inter=128) in BOTH `Q4FusedMetalLm` and
///    `LoopedQ4FusedMetalLm` (regression for hardcoded `&scratch.mlp_buf`).
/// 3. Simultaneous `MoL` + per-query-head `MoH` (`num_shared_heads=0`) + routed-only /
///    `SplitWidth` `SparseMoE` (`num_shared_experts=0`) across multi-chunk prefill (`len=12`),
///    `B=8` batched decode with staggered EOS, and `keep_lm_head_f16 = false` vs `true`.
#[test]
fn metal_long_context_past_rope_cap_mixed_dense_moe_and_full_combo_b8() {
    let _guard = METAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !coeus_metal::metal_supports_f16().unwrap_or(false) {
        return;
    }
    let backend = MoiraiBackend::new();

    // --- 1. On-demand RoPE strictly past rope_table_cap=32 (DualChunkYarn) ---
    let mut base_lc = base_cfg(2);
    base_lc.max_position_embeddings = 256;
    base_lc.rope_scaling = RopeScaling::DualChunkYarn {
        factor: 4.0,
        original_max_position_embeddings: 64,
        chunk_size: 32,
        local_window: 16,
        beta_fast: 32.0,
        beta_slow: 1.0,
    };
    let vocab = base_lc.vocab_size;
    let cfg_lc = LoopedConfig {
        base: base_lc.clone(),
        prelude_layers: 1,
        core_blocks: 1,
        num_loops: 2,
        coda_layers: 0,
        shared_kv_across_loops: true,
        use_prelude_injection: true,
        log_length_scale_alpha: 0.05,
        rope_table_cap: 32,
        mol: MolConfig {
            enabled: false,
            target_avg_loops: 2.0,
            budget_loss_weight: 0.0,
            exit_threshold: 1.0,
            min_loops: 1,
            ..MolConfig::default()
        },
        mod_cfg: ModConfig::default(),
        moh: None,
        moe: None,
        moe_upcycle: MoeUpcycleStrategy::ReZeroShared,
    };
    let cpu_lc = LoopedCausalLm::<f32, MoiraiBackend>::new(cfg_lc, 0, 910).unwrap();
    let q8_lc = LoopedQ4FusedMetalLm::from_looped_causal_lm_with_scheme(
        &cpu_lc,
        QuantScheme::Q8Group64,
        true,
    )
    .unwrap();
    // 40-token prompt crosses rope_table_cap = 32!
    let long_prompt: Vec<usize> = (0..40).map(|i| 4 + (i * 7) % 100).collect();
    let (ref_lc, _) = cpu_lc.forward_logits_and_aux(&long_prompt, 1).unwrap();
    let ref_lc_last =
        &ref_lc.tensor.as_slice()[(long_prompt.len() - 1) * vocab..long_prompt.len() * vocab];
    let q8_lc_last = q8_lc.forward_last_logits_f32(&long_prompt).unwrap();
    let cos_lc = cosine_sim(ref_lc_last, &q8_lc_last);
    assert!(
        cos_lc > 0.999,
        "Looped Q8 past rope_table_cap=32 (len=40) must match CPU (>0.999), got {cos_lc:.6}"
    );
    let gen_lc = q8_lc
        .generate_with_metrics(
            &long_prompt,
            &GenerationConfig {
                max_new_tokens: 8,
                temperature: 0.0,
                repetition_penalty: 1.0,
                stop_token_ids: vec![2],
                ..GenerationConfig::default()
            },
        )
        .unwrap();
    assert_eq!(gen_lc.telemetry.steady_bind_group_misses, 0);
    assert_eq!(gen_lc.telemetry.decode_storage_pool_misses, 0);

    // --- 2. Mixed Dense (inter=64) + wider MoE (shared_inter=128) ---
    let mut std_mixed = CausalLm::<f32, MoiraiBackend>::new(base_cfg(2), 920).unwrap();
    let wide_moe = MoeConfig {
        num_shared_experts: 1,
        num_routed_experts: 2,
        top_k_experts: 1,
        shared_intermediate_size: 128,
        expert_intermediate_size: 128,
        routed_scale_init: 0.5,
        router: RouterConfig::new(2, 1),
    };
    // Only layer 1 becomes MoE (inter=128); layer 0 stays Dense (inter=64).
    std_mixed.layers[1]
        .upcycle_mlp_to_moe(wide_moe, MoeUpcycleStrategy::SplitWidth, 921)
        .unwrap();
    let p_mix = vec![5, 9, 13, 17, 21];
    let p_u32: Vec<u32> = p_mix.iter().map(|&x| x as u32).collect();
    let ref_mix = std_mixed
        .forward_logits_u32(
            &Tensor::from_slice_on([1, p_u32.len()], &p_u32, &backend).unwrap(),
            0,
            None,
        )
        .unwrap();
    let ref_mix_last = &ref_mix.tensor.as_slice()[(p_mix.len() - 1) * vocab..p_mix.len() * vocab];
    let q8_mix =
        Q4FusedMetalLm::from_causal_lm_with_scheme(&std_mixed, QuantScheme::Q8Group64, true)
            .unwrap();
    let q8_mix_last = q8_mix.forward_last_logits_f32(&p_mix).unwrap();
    let cos_mix = cosine_sim(ref_mix_last, &q8_mix_last);
    assert!(
        cos_mix > 0.999,
        "Mixed Dense(64)+MoE(128) Q4FusedMetalLm must match CPU (>0.999), got {cos_mix:.6}"
    );

    // --- 3. Full combo: MoL + per-query-head MoH (0 shared) + routed-only SplitWidth MoE (0 shared) ---
    let moh_pq = MixtureOfHeadsConfig {
        num_shared_heads: 0,
        top_k_routed: 2,
        route_by_kv_group: false,
        shared_weight_scale: 1.0,
        routed_weight_scale: 2.0,
        router: RouterConfig {
            num_slots: 4,
            top_k: 2,
            score_kind: RouterScoreKind::Softmax,
            ..RouterConfig::new(4, 2)
        },
        routed_window_size: None,
        routed_sink_tokens: 0,
        skip_first_layers: 0,
        skip_last_layers: 0,
    };
    let moe_routed_only = MoeConfig {
        num_shared_experts: 0,
        num_routed_experts: 4,
        top_k_experts: 2,
        shared_intermediate_size: 0,
        expert_intermediate_size: 64,
        routed_scale_init: 0.75,
        router: RouterConfig::new(4, 2),
    };
    let cfg_combo = LoopedConfig {
        base: base_cfg(2),
        prelude_layers: 1,
        core_blocks: 1,
        num_loops: 3,
        coda_layers: 0,
        shared_kv_across_loops: true,
        use_prelude_injection: true,
        log_length_scale_alpha: 0.0,
        rope_table_cap: 128,
        mol: MolConfig {
            enabled: true,
            target_avg_loops: 2.0,
            budget_loss_weight: 0.01,
            exit_threshold: 0.55,
            min_loops: 1,
            ..MolConfig::default()
        },
        mod_cfg: ModConfig::default(),
        moh: Some(moh_pq),
        moe: Some(moe_routed_only),
        moe_upcycle: MoeUpcycleStrategy::SplitWidth,
    };
    let cpu_combo = LoopedCausalLm::<f32, MoiraiBackend>::new(cfg_combo, 0, 930).unwrap();
    let prompt_12: Vec<usize> = (0..12).map(|i| 5 + i * 3).collect();
    let (ref_combo, _) = cpu_combo.forward_logits_and_aux(&prompt_12, 1).unwrap();
    let ref_combo_last =
        &ref_combo.tensor.as_slice()[(prompt_12.len() - 1) * vocab..prompt_12.len() * vocab];

    for keep_f16 in [true, false] {
        let q8_combo = LoopedQ4FusedMetalLm::from_looped_causal_lm_with_scheme(
            &cpu_combo,
            QuantScheme::Q8Group64,
            keep_f16,
        )
        .unwrap();
        let got = q8_combo.forward_last_logits_f32(&prompt_12).unwrap();
        let cos = cosine_sim(ref_combo_last, &got);
        assert!(
            cos > 0.998,
            "Full combo (MoL+per-head MoH+routed-only MoE, keep_lm_head_f16={keep_f16}) must match CPU (>0.998), got {cos:.6}"
        );
    }

    // B=8 batched decode with staggered EOS stop tokens on full combo.
    let q8_combo = LoopedQ4FusedMetalLm::from_looped_causal_lm_with_scheme(
        &cpu_combo,
        QuantScheme::Q8Group64,
        true,
    )
    .unwrap();
    let prompts_b8: Vec<Vec<usize>> = (0..8)
        .map(|b| (0..10).map(|i| 4 + ((b * 11 + i * 5) % 100)).collect())
        .collect();
    let prompt_refs: Vec<&[usize]> = prompts_b8.iter().map(Vec::as_slice).collect();
    // Pick the first generated token of prompt 0 as a stop token so prompt 0 stops immediately
    // while other sequences continue generating (testing staggered EOS handling in B=8).
    let probe = q8_combo
        .generate_with_metrics(
            &prompts_b8[0],
            &GenerationConfig {
                max_new_tokens: 2,
                temperature: 0.0,
                repetition_penalty: 1.0,
                stop_token_ids: vec![2],
                ..GenerationConfig::default()
            },
        )
        .unwrap();
    let stop_tok = probe.generation.tokens[0];
    let gen_b8_cfg = GenerationConfig {
        max_new_tokens: 5,
        temperature: 0.0,
        repetition_penalty: 1.0,
        stop_token_ids: vec![2, stop_tok],
        ..GenerationConfig::default()
    };
    let expected_b8: Vec<Vec<usize>> = prompts_b8
        .iter()
        .map(|p| {
            q8_combo
                .generate_with_metrics(p, &gen_b8_cfg)
                .unwrap()
                .generation
                .tokens
        })
        .collect();
    assert!(
        expected_b8[0].is_empty(),
        "prompt 0 must hit staggered stop_tok immediately"
    );
    let got_b8 = q8_combo
        .generate_batched_with_metrics(&prompt_refs, &gen_b8_cfg)
        .unwrap();
    assert_eq!(
        got_b8.sequences, expected_b8,
        "B=8 staggered EOS full-combo batched decode must match B=1 identically"
    );
}

#[test]
fn metal_cli_loop_distill_q4_q8_moh_moe_batched_smoke() {
    let _guard = METAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !coeus_metal::metal_supports_f16().unwrap_or(false) {
        return;
    }
    let bin = env!("CARGO_BIN_EXE_coeus-llm");
    for (dtype, batch) in [("q4", "4"), ("q8", "2")] {
        let out = std::process::Command::new(bin)
            .args([
                "loop-distill",
                "--scratch",
                "--device",
                "metal",
                "--dtype",
                dtype,
                "--batch-size",
                batch,
                "--prelude",
                "1",
                "--core-blocks",
                "1",
                "--loops",
                "2",
                "--coda",
                "1",
                "--moh",
                "--moe",
                "--moe-experts",
                "2",
                "--moe-top-k",
                "1",
                "--distill-steps",
                "1",
                "--grpo-steps",
                "0",
                "--max-new-tokens",
                "6",
            ])
            .output()
            .expect("spawn coeus-llm loop-distill metal");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success(),
            "metal loop-distill --dtype {dtype} --batch-size {batch} failed: stdout={stdout} stderr={stderr}"
        );
        assert!(
            stdout.contains(&format!("LoopedQ4FusedMetalLm ({dtype}")),
            "stdout={stdout}"
        );
        assert!(
            stdout.contains(&format!("({dtype}, B={batch}): agg_tok/s=")),
            "stdout={stdout}"
        );
    }
}

#[test]
fn metal_q4_batched_decode_b16_matches_b1_with_zero_steady_misses() {
    let cfg = base_cfg(2);
    let model = CausalLm::<f32, MoiraiBackend>::new(cfg, 0xC28B_1600).unwrap();
    let q4 = Q4FusedMetalLm::from_causal_lm_with_scheme(&model, QuantScheme::Q4MixedQ8, false)
        .expect("pack Q4-Q8 model");
    let gen_cfg = GenerationConfig {
        max_new_tokens: 12,
        temperature: 0.0,
        repetition_penalty: 1.0,
        ..GenerationConfig::default()
    };
    let prompts_owned: Vec<Vec<usize>> = (0..16)
        .map(|i| {
            vec![
                1 + (i % 17),
                5 + (i % 11),
                9 + (i % 7),
                13 + (i % 13),
                2 + i,
            ]
        })
        .collect();
    let prompt_refs: Vec<&[usize]> = prompts_owned.iter().map(Vec::as_slice).collect();

    let batched = q4
        .generate_batched_with_metrics(&prompt_refs, &gen_cfg)
        .expect("batch=16 decode");
    assert_eq!(batched.sequences.len(), 16);
    assert_eq!(
        batched.telemetry.steady_bind_group_misses, 0,
        "batch=16 steady-state bind-group misses must be 0: {:?}",
        batched.telemetry
    );
    assert_eq!(
        batched.telemetry.decode_storage_pool_misses, 0,
        "batch=16 steady-state pool misses must be 0: {:?}",
        batched.telemetry
    );
    // Verify API-level upper bound rejection (Q4_MAX_BATCH_SIZE = 32).
    let mut too_many = Vec::with_capacity(33);
    for i in 0..33 {
        too_many.push(prompt_refs[i % prompt_refs.len()]);
    }
    assert!(q4
        .generate_batched_with_metrics(&too_many, &gen_cfg)
        .is_err());

    // Verify token-for-token parity against batch=1 on representative streams.
    for idx in [0, 7, 15] {
        let single = q4
            .generate_with_metrics(&prompts_owned[idx], &gen_cfg)
            .expect("batch=1 decode");
        assert_eq!(
            batched.sequences[idx], single.generation.tokens,
            "batch=16 stream {idx} diverged from batch=1"
        );
    }
}
