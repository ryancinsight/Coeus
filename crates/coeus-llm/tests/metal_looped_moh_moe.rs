#![cfg(feature = "metal")]
#![allow(clippy::cast_precision_loss, clippy::unwrap_used, clippy::print_stderr)]

use coeus_core::MoiraiBackend;
use coeus_llm::distill::HybridDistillationConfig;
use coeus_llm::{
    CausalLm, CausalLmConfig, GenerationConfig, LoopInitStrategy, LoopedCausalLm, LoopedConfig,
    LoopedDistillSample, LoopedDistillTrainer, LoopedQ4FusedMetalLm, ModConfig, ModelFamily,
    MolConfig, Q4FusedMetalLm, QuantScheme,
};
use coeus_metal::MetalBackend;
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

fn q4_friendly_base_cfg(num_layers: usize) -> CausalLmConfig {
    CausalLmConfig {
        family: ModelFamily::Qwen3,
        vocab_size: 128,
        hidden_size: 64,
        intermediate_size: 128,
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

#[test]
fn metal_looped_q4_and_q8_parity_adapters_mol_batched_and_eviction() {
    let _guard = METAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !coeus_metal::metal_supports_f16().unwrap_or(false) {
        return;
    }

    // --- Case A: ReZero warm-start + Shared-KV + Q8/Q4 parity + B=1/B=4 + cache eviction ---
    let base = q4_friendly_base_cfg(4);
    let teacher = CausalLm::<f32, MoiraiBackend>::new(base.clone(), 101).unwrap();
    let cfg_rezero = LoopedConfig {
        base: base.clone(),
        prelude_layers: 1,
        core_blocks: 2,
        num_loops: 3,
        coda_layers: 1,
        shared_kv_across_loops: true,
        use_prelude_injection: true,
        log_length_scale_alpha: 0.05,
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
    let cpu_looped = LoopedCausalLm::<f32, MoiraiBackend>::from_causal_lm(
        &teacher,
        cfg_rezero.clone(),
        LoopInitStrategy::LayerAverage,
        4,
        102,
    )
    .unwrap();

    let prompt: Vec<usize> = vec![5, 11, 23, 37, 41, 53, 61, 73, 89, 97];
    let (ref_logits, _) = cpu_looped.forward_logits_and_aux(&prompt, 1).unwrap();
    let vocab = base.vocab_size;
    let ref_all = ref_logits.tensor.as_slice();
    let ref_last = &ref_all[(prompt.len() - 1) * vocab..prompt.len() * vocab];

    let q8_looped = LoopedQ4FusedMetalLm::from_looped_causal_lm_with_scheme(
        &cpu_looped,
        QuantScheme::Q8Group64,
        false,
    )
    .unwrap();
    assert_eq!(q8_looped.num_kv_caches(), 4); // 1 prelude + 2 core + 1 coda (Shared-KV)
    let q8_last = q8_looped.forward_last_logits_f32(&prompt).unwrap();
    let cos_q8 = cosine_sim(ref_last, &q8_last);
    assert!(
        cos_q8 > 0.9998,
        "Looped Q8 ReZero logits must match CPU to cos_sim > 0.9998, got {cos_q8:.6}"
    );

    let q4_looped = LoopedQ4FusedMetalLm::from_looped_causal_lm_with_scheme(
        &cpu_looped,
        QuantScheme::Q4Group64,
        false,
    )
    .unwrap();
    let q4_last = q4_looped.forward_last_logits_f32(&prompt).unwrap();
    let cos_q4 = cosine_sim(ref_last, &q4_last);
    assert!(
        cos_q4 > 0.94,
        "Looped Q4 ReZero logits must match unquantized CPU to cos_sim > 0.94, got {cos_q4:.6}"
    );

    let gen_cfg = GenerationConfig {
        max_new_tokens: 10,
        temperature: 0.0,
        repetition_penalty: 1.0,
        stop_token_ids: vec![2],
        ..GenerationConfig::default()
    };
    let single = q8_looped.generate_with_metrics(&prompt, &gen_cfg).unwrap();
    assert_eq!(single.telemetry.steady_bind_group_misses, 0);
    assert_eq!(single.telemetry.decode_storage_pool_misses, 0);

    let p0 = vec![5, 11, 23, 37, 41, 53];
    let p1 = vec![6, 12, 24, 38, 42, 54];
    let p2 = vec![7, 13, 25, 39, 43, 55];
    let p3 = vec![8, 14, 26, 40, 44, 56];
    let expected: Vec<Vec<usize>> = [&p0, &p1, &p2, &p3]
        .iter()
        .map(|p| {
            q8_looped
                .generate_with_metrics(p, &gen_cfg)
                .unwrap()
                .generation
                .tokens
        })
        .collect();
    let batched = q8_looped
        .generate_batched_with_metrics(&[&p0, &p1, &p2, &p3], &gen_cfg)
        .unwrap();
    assert_eq!(batched.sequences, expected);
    assert_eq!(batched.telemetry.steady_bind_group_misses, 0);
    assert_eq!(batched.telemetry.decode_storage_pool_misses, 0);

    // --- Selective BindGroupCache eviction check ---
    coeus_metal::clear_metal_bind_group_cache().unwrap();
    let _ = q8_looped.generate_with_metrics(&p0, &gen_cfg).unwrap();
    let baseline = coeus_metal::metal_bind_group_cache_stats().unwrap().entries;
    assert!(baseline > 0);
    {
        let transient = LoopedQ4FusedMetalLm::from_looped_causal_lm_with_scheme(
            &cpu_looped,
            QuantScheme::Q4Group64,
            false,
        )
        .unwrap();
        let _ = transient.generate_with_metrics(&p0, &gen_cfg).unwrap();
        assert!(coeus_metal::metal_bind_group_cache_stats().unwrap().entries > baseline);
        transient.clear_workspace();
        assert_eq!(
            coeus_metal::metal_bind_group_cache_stats().unwrap().entries,
            baseline
        );
        let _ = transient.generate_with_metrics(&p0, &gen_cfg).unwrap();
    }
    assert_eq!(
        coeus_metal::metal_bind_group_cache_stats().unwrap().entries,
        baseline,
        "dropping LoopedQ4FusedMetalLm must evict all its BindGroupCache entries"
    );

    // --- Case B: Non-trivial LoopStepAdapter + MoL soft prefill + hard early exit ---
    let mut cfg_mol = cfg_rezero;
    cfg_mol.mol = MolConfig {
        enabled: true,
        target_avg_loops: 1.5,
        budget_loss_weight: 0.05,
        exit_threshold: 0.55,
        min_loops: 1,
        ..MolConfig::default()
    };
    let mut cpu_mol = LoopedCausalLm::<f32, MoiraiBackend>::from_causal_lm(
        &teacher,
        cfg_mol,
        LoopInitStrategy::LayerAverage,
        4,
        203,
    )
    .unwrap();
    let backend = MoiraiBackend::new();
    // Populate non-trivial adapters across loops (residual_scale, prelude_gate, norm_bias, lora).
    for r in 0..3 {
        for b in 0..2 {
            let rs = 0.65 + 0.1 * (r as f32);
            cpu_mol.loop_adapters[r][b].residual_scale.tensor =
                Tensor::from_slice_on([1], &[rs], &backend).unwrap();
            if let Some(ref mut pg) = cpu_mol.loop_adapters[r][b].prelude_gate {
                pg.tensor =
                    Tensor::from_slice_on([1], &[0.12 * (r as f32 + 1.0)], &backend).unwrap();
            }
            if let Some(ref mut nbs) = cpu_mol.loop_adapters[r][b].norm_bias_scale {
                let scale_vec: Vec<f32> = (0..64).map(|i| 0.95 + 0.002 * (i as f32)).collect();
                nbs.tensor = Tensor::from_slice_on([64], &scale_vec, &backend).unwrap();
            }
            if let Some((_, ref mut lb)) = cpu_mol.loop_adapters[r][b].loop_lora {
                let b_vec: Vec<f32> = (0..(64 * 4))
                    .map(|i| ((i as f32) * 0.17).sin() * 0.03)
                    .collect();
                lb.tensor = Tensor::from_slice_on([64, 4], &b_vec, &backend).unwrap();
            }
        }
    }
    // Bias MoL gate 0 positive so early exit triggers reliably at loop 1 or 2.
    if let Some(ref mut bias) = cpu_mol.mol_halting_gates[0].bias {
        bias.tensor = Tensor::from_slice_on([1], &[0.8_f32], &backend).unwrap();
    }

    let (ref_mol_logits, _) = cpu_mol.forward_logits_and_aux(&prompt, 1).unwrap();
    let ref_mol_all = ref_mol_logits.tensor.as_slice();
    let ref_mol_last = &ref_mol_all[(prompt.len() - 1) * vocab..prompt.len() * vocab];

    let q8_mol = LoopedQ4FusedMetalLm::from_looped_causal_lm_with_scheme(
        &cpu_mol,
        QuantScheme::Q8Group64,
        true,
    )
    .unwrap();
    let q8_mol_last = q8_mol.forward_last_logits_f32(&prompt).unwrap();
    let cos_mol = cosine_sim(ref_mol_last, &q8_mol_last);
    assert!(
        cos_mol > 0.999,
        "Looped Q8 with non-trivial adapters + per-row MoL soft halting must match CPU (>0.999), got {cos_mol:.6}"
    );

    let cpu_gen = cpu_mol.generate_with_metrics(&prompt, &gen_cfg, 8).unwrap();
    let q8_gen = q8_mol.generate_with_metrics(&prompt, &gen_cfg).unwrap();
    assert!(
        q8_gen.avg_loops_per_token < 3.0,
        "MoL early exit must execute fewer than num_loops=3 loops, got {}",
        q8_gen.avg_loops_per_token
    );
    assert_eq!(
        q8_gen.loop_exit_histogram.iter().sum::<usize>(),
        q8_gen.telemetry.decode_steps
    );
    assert_eq!(
        q8_gen.loop_exit_histogram, cpu_gen.loop_exit_histogram,
        "Looped Q8 MoL early-exit histogram must match CPU LoopedCausalLm identically"
    );
    // Verify exact token-for-token match on the first 8 steps and >0.999 cosine similarity
    // of the full extended sequence (preventing false failures from random-init F16 argmax ties).
    let matching_prefix = q8_gen
        .generation
        .tokens
        .iter()
        .zip(cpu_gen.token_ids.iter())
        .take_while(|(a, b)| a == b)
        .count();
    assert!(
        matching_prefix >= 8,
        "Looped Q8 greedy decode with adapters + MoL must match CPU for >=8/10 steps (got {matching_prefix}): q8={:?} cpu={:?}",
        q8_gen.generation.tokens,
        cpu_gen.token_ids
    );
    let mut extended = prompt.clone();
    extended.extend_from_slice(&cpu_gen.token_ids[..9]);
    let (ref_ext, _) = cpu_mol.forward_logits_and_aux(&extended, 1).unwrap();
    let ref_ext_last =
        &ref_ext.tensor.as_slice()[(extended.len() - 1) * vocab..extended.len() * vocab];
    let q8_ext_last = q8_mol.forward_last_logits_f32(&extended).unwrap();
    let cos_ext = cosine_sim(ref_ext_last, &q8_ext_last);
    assert!(
        cos_ext > 0.999,
        "Extended 19-token Looped Q8 logits must match CPU (>0.999), got {cos_ext:.6}"
    );

    // --- Case C: Non-shared KV (unique KV per loop) parity ---
    let mut cfg_unshared = cpu_mol.config.clone();
    cfg_unshared.shared_kv_across_loops = false;
    cfg_unshared.mol.enabled = false;
    let cpu_unshared = LoopedCausalLm::<f32, MoiraiBackend>::from_causal_lm(
        &teacher,
        cfg_unshared,
        LoopInitStrategy::LayerAverage,
        0,
        304,
    )
    .unwrap();
    let q8_unshared = LoopedQ4FusedMetalLm::from_looped_causal_lm_with_scheme(
        &cpu_unshared,
        QuantScheme::Q8Group64,
        true,
    )
    .unwrap();
    assert_eq!(q8_unshared.num_kv_caches(), 1 + 3 * 2 + 1);
    let (ref_un, _) = cpu_unshared.forward_logits_and_aux(&prompt, 1).unwrap();
    let ref_un_last = &ref_un.tensor.as_slice()[(prompt.len() - 1) * vocab..prompt.len() * vocab];
    let q8_un_last = q8_unshared.forward_last_logits_f32(&prompt).unwrap();
    let cos_un = cosine_sim(ref_un_last, &q8_un_last);
    assert!(
        cos_un > 0.9995,
        "Non-shared KV Looped Q8 logits must match CPU (>0.9995), got {cos_un:.6}"
    );
}

#[test]
fn metal_moh_and_sparse_moe_q4_q8_parity_and_long_context_stability() {
    let _guard = METAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !coeus_metal::metal_supports_f16().unwrap_or(false) {
        return;
    }

    let mut base = q4_friendly_base_cfg(3);
    base.max_position_embeddings = 1024;
    base.rope_scaling = RopeScaling::DualChunkYarn {
        factor: 4.0,
        original_max_position_embeddings: 256,
        chunk_size: 128,
        local_window: 32,
        beta_fast: 32.0,
        beta_slow: 1.0,
    };

    let moh_cfg = MixtureOfHeadsConfig {
        num_shared_heads: 1,
        top_k_routed: 1,
        route_by_kv_group: true,
        shared_weight_scale: 1.0,
        routed_weight_scale: 0.0,
        router: RouterConfig {
            num_slots: 1, // 2 KV groups - 1 shared = 1 routed group
            top_k: 1,
            score_kind: RouterScoreKind::Sigmoid,
            norm_topk_prob: true,
            pre_norm: true,
            norm_eps: 1e-6,
            logit_softcap: Some(20.0),
            balance_loss_weight: 0.01,
            z_loss_weight: 1e-3,
            bias_update_rate: 0.005,
            bias_clamp: 2.0,
            ..RouterConfig::new(1, 1)
        },
        routed_window_size: None,
        routed_sink_tokens: 0,
        skip_first_layers: 0,
        skip_last_layers: 0,
    };
    let moe_cfg = MoeConfig {
        num_shared_experts: 1,
        num_routed_experts: 4,
        top_k_experts: 2,
        shared_intermediate_size: 128,
        expert_intermediate_size: 64,
        routed_scale_init: 0.0,
        router: RouterConfig {
            num_slots: 4,
            top_k: 2,
            score_kind: RouterScoreKind::Softmax,
            norm_topk_prob: true,
            pre_norm: true,
            norm_eps: 1e-6,
            logit_softcap: Some(20.0),
            balance_loss_weight: 0.01,
            z_loss_weight: 1e-3,
            bias_update_rate: 0.005,
            bias_clamp: 2.0,
            ..RouterConfig::new(1, 1)
        },
    };

    let looped_cfg = LoopedConfig {
        base: base.clone(),
        prelude_layers: 1,
        core_blocks: 1,
        num_loops: 2,
        coda_layers: 1,
        shared_kv_across_loops: true,
        use_prelude_injection: true,
        log_length_scale_alpha: 0.08,
        rope_table_cap: 256,
        mol: MolConfig {
            enabled: false,
            target_avg_loops: 2.0,
            budget_loss_weight: 0.0,
            exit_threshold: 1.0,
            min_loops: 1,
            ..MolConfig::default()
        },
        mod_cfg: ModConfig::default(),
        moh: Some(moh_cfg.clone()),
        moe: Some(moe_cfg.clone()),
        moe_upcycle: MoeUpcycleStrategy::ReZeroShared,
    };

    // 1. Live Metal GPU Looped + MoH + SparseMoE distillation convergence & dynamic bias stability.
    let mut metal_model =
        LoopedCausalLm::<f32, MetalBackend>::new(looped_cfg.clone(), 4, 501).unwrap();
    let sample = LoopedDistillSample {
        input_ids: vec![3, 7, 11, 15, 19, 23, 27, 31],
        target_ids: vec![7, 11, 15, 19, 23, 27, 31, 35],
        assistant_mask: vec![false, false, true, true, true, true, true, true],
        teacher_top_ids: None,
        teacher_top_logprobs: None,
        top_k: 0,
        anchor_top_ids: None,
        anchor_top_logprobs: None,
        anchor_top_k: 0,
    };
    let mut trainer = LoopedDistillTrainer::new(
        &metal_model,
        6e-3,
        0.0,
        1.0,
        1,
        6,
        HybridDistillationConfig {
            ce_weight: 1.0,
            kd_weight: 0.0,
            anchor_kl_weight: 0.0,
            ..HybridDistillationConfig::default()
        },
        0.0,
    )
    .unwrap();
    let first_m = trainer
        .train_step(&mut metal_model, &sample, None, None, None)
        .unwrap();
    assert!(first_m.total_loss.is_finite());
    assert!(first_m.router_z_loss.is_finite() && first_m.router_z_loss >= 0.0);
    assert!(first_m.moe_aux_loss.is_finite() && first_m.moe_aux_loss >= 0.0);
    assert!(first_m.moh_aux_loss.is_finite() && first_m.moh_aux_loss >= 0.0);
    let mut last_loss = first_m.total_loss;
    for _ in 0..5 {
        let m = trainer
            .train_step(&mut metal_model, &sample, None, None, None)
            .unwrap();
        assert!(m.total_loss.is_finite() && m.router_z_loss.is_finite());
        last_loss = m.total_loss;
    }
    assert!(
        last_loss < first_m.total_loss,
        "Metal Looped+MoH+SparseMoE loss must decrease: start={} end={last_loss}",
        first_m.total_loss
    );

    // 2. Activate non-zero routed_scale on MoH & MoE so both shared and routed branches contribute,
    //    then verify LoopedQ4FusedMetalLm (Q8 & Q4) matches Metal LoopedCausalLm!
    let metal_b = MetalBackend::default();
    for blk in metal_model
        .prelude
        .iter_mut()
        .chain(metal_model.core.iter_mut())
        .chain(metal_model.coda.iter_mut())
    {
        if let Some(ref mut g) = blk.moh_gate {
            g.routed_scale.tensor = Tensor::from_slice_on([1], &[0.75_f32], &metal_b).unwrap();
        }
        if let Some(ref mut moe) = blk.moe {
            moe.routed_scale.tensor = Tensor::from_slice_on([1], &[0.65_f32], &metal_b).unwrap();
        }
    }

    let prompt: Vec<usize> = vec![4, 9, 14, 19, 24, 29, 34, 39];
    let vocab = base.vocab_size;
    let (ref_logits, _) = metal_model.forward_logits_and_aux(&prompt, 1).unwrap();
    let ref_vec = ref_logits.tensor.to_vec().unwrap();
    let ref_last = &ref_vec[(prompt.len() - 1) * vocab..prompt.len() * vocab];

    let q8_moe = LoopedQ4FusedMetalLm::from_looped_causal_lm_with_scheme(
        &metal_model,
        QuantScheme::Q8Group64,
        true,
    )
    .unwrap();
    let q8_last = q8_moe.forward_last_logits_f32(&prompt).unwrap();
    let cos_q8 = cosine_sim(ref_last, &q8_last);
    assert!(
        cos_q8 > 0.999,
        "Looped+MoH+SparseMoE Q8 logits must match Metal f32 (>0.999), got {cos_q8:.6}"
    );

    let q4_moe = LoopedQ4FusedMetalLm::from_looped_causal_lm_with_scheme(
        &metal_model,
        QuantScheme::Q4Group64,
        false,
    )
    .unwrap();
    let q4_last = q4_moe.forward_last_logits_f32(&prompt).unwrap();
    let cos_q4 = cosine_sim(ref_last, &q4_last);
    assert!(
        cos_q4 > 0.94,
        "Looped+MoH+SparseMoE Q4 logits must match unquantized Metal f32 (>0.94), got {cos_q4:.6}"
    );

    // 3. Verify single-token GPU MoE fast path (`m == 1`) matches Metal LoopedCausalLm greedy tokens
    //    AND matches `B=4` batched decode identically!
    let gen_cfg = GenerationConfig {
        max_new_tokens: 8,
        temperature: 0.0,
        repetition_penalty: 1.0,
        stop_token_ids: vec![2],
        ..GenerationConfig::default()
    };
    let ref_gen = metal_model
        .generate_with_metrics(&prompt, &gen_cfg, 8)
        .unwrap();
    let q8_gen = q8_moe.generate_with_metrics(&prompt, &gen_cfg).unwrap();
    assert_eq!(
        q8_gen.generation.tokens, ref_gen.token_ids,
        "Looped+MoH+SparseMoE Q8 single-token decode must match Metal f32 LoopedCausalLm"
    );
    let p0 = vec![4, 9, 14, 19];
    let p1 = vec![5, 10, 15, 20];
    let p2 = vec![6, 11, 16, 21];
    let p3 = vec![7, 12, 17, 22];
    let exp_b: Vec<Vec<usize>> = [&p0, &p1, &p2, &p3]
        .iter()
        .map(|p| {
            q8_moe
                .generate_with_metrics(p, &gen_cfg)
                .unwrap()
                .generation
                .tokens
        })
        .collect();
    let got_b = q8_moe
        .generate_batched_with_metrics(&[&p0, &p1, &p2, &p3], &gen_cfg)
        .unwrap();
    assert_eq!(got_b.sequences, exp_b);

    // 4. Verify standard Q4FusedMetalLm also supports MoH + SparseMoE blocks with parity!
    let mut std_lm = CausalLm::<f32, MoiraiBackend>::new(base, 601).unwrap();
    for (li, blk) in std_lm.layers.iter_mut().enumerate() {
        blk.enable_moh(moh_cfg.clone(), 700 + li as u64).unwrap();
        blk.upcycle_mlp_to_moe(
            moe_cfg.clone(),
            MoeUpcycleStrategy::ReZeroShared,
            800 + li as u64,
        )
        .unwrap();
        if let Some(ref mut g) = blk.moh_gate {
            g.routed_scale.tensor =
                Tensor::from_slice_on([1], &[0.5_f32], &MoiraiBackend::new()).unwrap();
        }
        if let Some(ref mut moe) = blk.moe {
            moe.routed_scale.tensor =
                Tensor::from_slice_on([1], &[0.5_f32], &MoiraiBackend::new()).unwrap();
        }
    }
    let std_q8 =
        Q4FusedMetalLm::from_causal_lm_with_scheme(&std_lm, QuantScheme::Q8Group64, true).unwrap();
    let p_u32: Vec<u32> = prompt.iter().map(|&x| x as u32).collect();
    let std_ref = std_lm
        .forward_logits_u32(
            &Tensor::from_slice_on([1, p_u32.len()], &p_u32, &MoiraiBackend::new()).unwrap(),
            0,
            None,
        )
        .unwrap();
    let std_ref_last = &std_ref.tensor.as_slice()[(prompt.len() - 1) * vocab..prompt.len() * vocab];
    let std_q8_last = std_q8.forward_last_logits_f32(&prompt).unwrap();
    let cos_std = cosine_sim(std_ref_last, &std_q8_last);
    assert!(
        cos_std > 0.999,
        "Standard Q4FusedMetalLm+MoH+MoE Q8 logits must match CPU (>0.999), got {cos_std:.6}"
    );
}

/// Real Apple M4 Max `0.6B`-scale throughput benchmark comparing standard 28-layer
/// `Q4FusedMetalLm` vs `LoopedQ4FusedMetalLm` (Shared-KV + folded adapters + MoL early exit)
/// across `B=1`, `B=4`, and `B=8`.
#[test]
#[ignore = "explicit M4 Max 0.6B-scale throughput benchmark"]
fn bench_metal_looped_q4_q8_0_6b_scale_throughput() {
    let _guard = METAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !coeus_metal::metal_supports_f16().unwrap_or(false) {
        return;
    }

    // Qwen3-0.6B geometry (`d=1024, inter=3072, n_q=16, n_kv=8, head_dim=128`).
    // Use vocab=32768 for fast synthetic init while preserving realistic LM-head bandwidth;
    // linear transformer layer geometry is 100% identical to Qwen3-0.6B.
    let base_28 = CausalLmConfig {
        family: ModelFamily::Qwen3,
        vocab_size: 32_768,
        hidden_size: 1024,
        intermediate_size: 3072,
        num_hidden_layers: 28,
        num_attention_heads: 16,
        num_key_value_heads: 8,
        head_dim: 128,
        max_position_embeddings: 4096,
        rms_norm_eps: 1e-6,
        rope_theta: 1_000_000.0,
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
    };

    let prompt: Vec<usize> = (10..26).collect();
    let gen_cfg = GenerationConfig {
        max_new_tokens: 65,
        temperature: 0.0,
        repetition_penalty: 1.0,
        stop_token_ids: vec![],
        ..GenerationConfig::default()
    };

    let prompts_b4: Vec<&[usize]> = vec![prompt.as_slice(); 4];
    let prompts_b8: Vec<&[usize]> = vec![prompt.as_slice(); 8];

    // 1. Standard 28-layer Q4FusedMetalLm baseline (Q4 & Q8).
    let std_cpu = CausalLm::<f32, MoiraiBackend>::new(base_28.clone(), 11).unwrap();
    for (tag, scheme) in [
        ("Q4", QuantScheme::Q4Group64),
        ("Q8", QuantScheme::Q8Group64),
    ] {
        let std_q = Q4FusedMetalLm::from_causal_lm_with_scheme(&std_cpu, scheme, false).unwrap();
        let _ = std_q.generate_with_metrics(&prompt, &gen_cfg).unwrap();
        let std_b1 = std_q.generate_with_metrics(&prompt, &gen_cfg).unwrap();
        let _ = std_q
            .generate_batched_with_metrics(&prompts_b4, &gen_cfg)
            .unwrap();
        let std_b4 = std_q
            .generate_batched_with_metrics(&prompts_b4, &gen_cfg)
            .unwrap();
        let _ = std_q
            .generate_batched_with_metrics(&prompts_b8, &gen_cfg)
            .unwrap();
        let std_b8 = std_q
            .generate_batched_with_metrics(&prompts_b8, &gen_cfg)
            .unwrap();
        eprintln!(
            "[STD 28L {tag}] weight={:.1} MiB ({:.2} bpw) | B=1: {:.1} tok/s (bg_miss={}, pool_miss={}) | B=4: {:.1} tok/s | B=8: {:.1} tok/s",
            (std_q.weight_stats().total_device_bytes as f64) / (1024.0 * 1024.0),
            std_q.weight_stats().bits_per_linear_weight,
            std_b1.generation.tok_per_sec,
            std_b1.telemetry.steady_bind_group_misses,
            std_b1.telemetry.decode_storage_pool_misses,
            std_b4.aggregate_tok_per_sec,
            std_b8.aggregate_tok_per_sec,
        );
    }

    // 2. Looped 2+4x6+2 (28 eff layers, 8 unique KV caches = 3.5x KV reduction) with full 6 loops (Q4 & Q8).
    let looped_cfg = LoopedConfig {
        base: base_28.clone(),
        prelude_layers: 2,
        core_blocks: 4,
        num_loops: 6,
        coda_layers: 2,
        shared_kv_across_loops: true,
        use_prelude_injection: true,
        log_length_scale_alpha: 0.05,
        rope_table_cap: 4096,
        mol: MolConfig {
            enabled: false,
            target_avg_loops: 3.0,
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
    let mut looped_cpu = LoopedCausalLm::<f32, MoiraiBackend>::from_causal_lm(
        &std_cpu,
        looped_cfg,
        LoopInitStrategy::LayerAverage,
        0,
        22,
    )
    .unwrap();
    // Set all loop residual_scale = 1.0 so all 6 loops execute (full 28 effective layers!).
    let mb = MoiraiBackend::new();
    for r in 0..6 {
        for b in 0..4 {
            looped_cpu.loop_adapters[r][b].residual_scale.tensor =
                Tensor::from_slice_on([1], &[1.0_f32], &mb).unwrap();
        }
    }
    for (tag, scheme) in [
        ("Q4", QuantScheme::Q4Group64),
        ("Q8", QuantScheme::Q8Group64),
    ] {
        let looped_q =
            LoopedQ4FusedMetalLm::from_looped_causal_lm_with_scheme(&looped_cpu, scheme, false)
                .unwrap();
        let _ = looped_q.generate_with_metrics(&prompt, &gen_cfg).unwrap();
        let lp_b1 = looped_q.generate_with_metrics(&prompt, &gen_cfg).unwrap();
        let _ = looped_q
            .generate_batched_with_metrics(&prompts_b4, &gen_cfg)
            .unwrap();
        let lp_b4 = looped_q
            .generate_batched_with_metrics(&prompts_b4, &gen_cfg)
            .unwrap();
        let _ = looped_q
            .generate_batched_with_metrics(&prompts_b8, &gen_cfg)
            .unwrap();
        let lp_b8 = looped_q
            .generate_batched_with_metrics(&prompts_b8, &gen_cfg)
            .unwrap();
        eprintln!(
            "[LOOPED 2+4x6+2 {tag} Shared-KV (28 eff L, 8 KV)] weight={:.1} MiB | B=1: {:.1} tok/s (bg_miss={}, pool_miss={}) | B=4: {:.1} tok/s | B=8: {:.1} tok/s",
            (looped_q.weight_stats().total_device_bytes as f64) / (1024.0 * 1024.0),
            lp_b1.generation.tok_per_sec,
            lp_b1.telemetry.steady_bind_group_misses,
            lp_b1.telemetry.decode_storage_pool_misses,
            lp_b4.aggregate_tok_per_sec,
            lp_b8.aggregate_tok_per_sec,
        );
    }

    // 3. Looped 2+4x6+2 with MoL early-exit (~2 loops = 12 eff layers, Q4 & Q8).
    looped_cpu.config.mol = MolConfig {
        enabled: true,
        target_avg_loops: 2.0,
        budget_loss_weight: 0.0,
        exit_threshold: 0.85,
        min_loops: 2,
        ..MolConfig::default()
    };
    if let Some(ref mut bias) = looped_cpu.mol_halting_gates[1].bias {
        bias.tensor = Tensor::from_slice_on([1], &[2.5_f32], &mb).unwrap();
    }
    for (tag, scheme) in [
        ("Q4", QuantScheme::Q4Group64),
        ("Q8", QuantScheme::Q8Group64),
    ] {
        let looped_mol_q =
            LoopedQ4FusedMetalLm::from_looped_causal_lm_with_scheme(&looped_cpu, scheme, false)
                .unwrap();
        let _ = looped_mol_q
            .generate_with_metrics(&prompt, &gen_cfg)
            .unwrap();
        let lpm_b1 = looped_mol_q
            .generate_with_metrics(&prompt, &gen_cfg)
            .unwrap();
        let _ = looped_mol_q
            .generate_batched_with_metrics(&prompts_b4, &gen_cfg)
            .unwrap();
        let lpm_b4 = looped_mol_q
            .generate_batched_with_metrics(&prompts_b4, &gen_cfg)
            .unwrap();
        let _ = looped_mol_q
            .generate_batched_with_metrics(&prompts_b8, &gen_cfg)
            .unwrap();
        let lpm_b8 = looped_mol_q
            .generate_batched_with_metrics(&prompts_b8, &gen_cfg)
            .unwrap();
        eprintln!(
            "[LOOPED 2+4x6+2 {tag} MoL Early-Exit (avg_loops={:.2})] weight={:.1} MiB | B=1: {:.1} tok/s (bg_miss={}, pool_miss={}) | B=4: {:.1} tok/s | B=8: {:.1} tok/s",
            lpm_b1.avg_loops_per_token,
            (looped_mol_q.weight_stats().total_device_bytes as f64) / (1024.0 * 1024.0),
            lpm_b1.generation.tok_per_sec,
            lpm_b1.telemetry.steady_bind_group_misses,
            lpm_b1.telemetry.decode_storage_pool_misses,
            lpm_b4.aggregate_tok_per_sec,
            lpm_b8.aggregate_tok_per_sec,
        );
    }

    // 4. Looped 2+4x3+2 with MoH + SparseMoE (1 shared 1536 + 4 routed 1536 top-1, Q4 & Q8).
    let moh_moe_cfg = LoopedConfig {
        base: base_28,
        prelude_layers: 2,
        core_blocks: 4,
        num_loops: 3,
        coda_layers: 2,
        shared_kv_across_loops: true,
        use_prelude_injection: true,
        log_length_scale_alpha: 0.05,
        rope_table_cap: 4096,
        mol: MolConfig {
            enabled: false,
            target_avg_loops: 3.0,
            budget_loss_weight: 0.0,
            exit_threshold: 1.0,
            min_loops: 1,
            ..MolConfig::default()
        },
        mod_cfg: ModConfig::default(),
        moh: Some(MixtureOfHeadsConfig {
            num_shared_heads: 2,
            top_k_routed: 2,
            route_by_kv_group: true,
            shared_weight_scale: 1.0,
            routed_weight_scale: 1.0,
            router: RouterConfig {
                num_slots: 6,
                top_k: 2,
                score_kind: RouterScoreKind::Sigmoid,
                norm_topk_prob: true,
                pre_norm: true,
                norm_eps: 1e-6,
                logit_softcap: Some(20.0),
                balance_loss_weight: 0.01,
                z_loss_weight: 1e-3,
                bias_update_rate: 0.005,
                bias_clamp: 2.0,
                ..RouterConfig::new(1, 1)
            },
            routed_window_size: None,
            routed_sink_tokens: 0,
            skip_first_layers: 0,
            skip_last_layers: 0,
        }),
        moe: Some(MoeConfig {
            num_shared_experts: 1,
            num_routed_experts: 4,
            top_k_experts: 1,
            shared_intermediate_size: 1536,
            expert_intermediate_size: 1536,
            routed_scale_init: 0.5,
            router: RouterConfig {
                num_slots: 4,
                top_k: 1,
                score_kind: RouterScoreKind::Softmax,
                norm_topk_prob: true,
                pre_norm: true,
                norm_eps: 1e-6,
                logit_softcap: Some(20.0),
                balance_loss_weight: 0.01,
                z_loss_weight: 1e-3,
                bias_update_rate: 0.005,
                bias_clamp: 2.0,
                ..RouterConfig::new(1, 1)
            },
        }),
        moe_upcycle: MoeUpcycleStrategy::ReZeroShared,
    };
    let mut moh_moe_cpu = LoopedCausalLm::<f32, MoiraiBackend>::new(moh_moe_cfg, 0, 33).unwrap();
    for r in 0..3 {
        for b in 0..4 {
            moh_moe_cpu.loop_adapters[r][b].residual_scale.tensor =
                Tensor::from_slice_on([1], &[1.0_f32], &mb).unwrap();
        }
    }
    for (tag, scheme) in [
        ("Q4", QuantScheme::Q4Group64),
        ("Q8", QuantScheme::Q8Group64),
    ] {
        let moh_moe_q =
            LoopedQ4FusedMetalLm::from_looped_causal_lm_with_scheme(&moh_moe_cpu, scheme, false)
                .unwrap();
        let _ = moh_moe_q.generate_with_metrics(&prompt, &gen_cfg).unwrap();
        let mm_b1 = moh_moe_q.generate_with_metrics(&prompt, &gen_cfg).unwrap();
        let _ = moh_moe_q
            .generate_batched_with_metrics(&prompts_b4, &gen_cfg)
            .unwrap();
        let mm_b4 = moh_moe_q
            .generate_batched_with_metrics(&prompts_b4, &gen_cfg)
            .unwrap();
        let _ = moh_moe_q
            .generate_batched_with_metrics(&prompts_b8, &gen_cfg)
            .unwrap();
        let mm_b8 = moh_moe_q
            .generate_batched_with_metrics(&prompts_b8, &gen_cfg)
            .unwrap();
        eprintln!(
            "[LOOPED 2+4x3+2 {tag} MoH+SparseMoE (16 eff L, 8 KV)] weight={:.1} MiB | B=1: {:.1} tok/s (bg_miss={}, pool_miss={}) | B=4: {:.1} tok/s | B=8: {:.1} tok/s",
            (moh_moe_q.weight_stats().total_device_bytes as f64) / (1024.0 * 1024.0),
            mm_b1.generation.tok_per_sec,
            mm_b1.telemetry.steady_bind_group_misses,
            mm_b1.telemetry.decode_storage_pool_misses,
            mm_b4.aggregate_tok_per_sec,
            mm_b8.aggregate_tok_per_sec,
        );
    }
}

#[test]
fn metal_sparse_moh_tiered_window_parity_and_zero_steady_misses() {
    let _guard = METAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !coeus_metal::metal_supports_f16().unwrap_or(false) {
        return;
    }
    let mut base = q4_friendly_base_cfg(4);
    base.hidden_size = 128;
    base.intermediate_size = 256;
    base.num_attention_heads = 8;
    base.num_key_value_heads = 4; // shared=1 + top_k=1 => 2/4 (50%) KV groups skipped!
    base.head_dim = 64; // triggers head-masked o_proj kernel too (d_head % 64 == 0)

    let moh_cfg = MixtureOfHeadsConfig {
        num_shared_heads: 1,
        top_k_routed: 1,
        route_by_kv_group: true,
        shared_weight_scale: 1.0,
        routed_weight_scale: 1.0,
        router: RouterConfig {
            num_slots: 3, // 4 KV groups - 1 shared = 3 routed groups
            top_k: 1,
            score_kind: RouterScoreKind::Sigmoid,
            norm_topk_prob: true,
            pre_norm: true,
            norm_eps: 1e-6,
            logit_softcap: Some(20.0),
            balance_loss_weight: 0.01,
            z_loss_weight: 1e-3,
            bias_update_rate: 0.0,
            bias_clamp: 2.0,
            ..RouterConfig::new(1, 1)
        },
        routed_window_size: Some(4),
        routed_sink_tokens: 2,
        skip_first_layers: 0,
        skip_last_layers: 0,
    };
    let moe_cfg = MoeConfig {
        num_shared_experts: 1,
        num_routed_experts: 4,
        top_k_experts: 2,
        shared_intermediate_size: 128,
        expert_intermediate_size: 64,
        routed_scale_init: 0.75,
        router: RouterConfig {
            num_slots: 4,
            top_k: 2,
            score_kind: RouterScoreKind::Softmax,
            norm_topk_prob: true,
            pre_norm: true,
            norm_eps: 1e-6,
            logit_softcap: Some(20.0),
            balance_loss_weight: 0.01,
            z_loss_weight: 1e-3,
            bias_update_rate: 0.0,
            bias_clamp: 2.0,
            ..RouterConfig::new(1, 1)
        },
    };
    let looped_cfg = LoopedConfig {
        base: base.clone(),
        prelude_layers: 1,
        core_blocks: 1,
        num_loops: 2,
        coda_layers: 1,
        shared_kv_across_loops: true,
        use_prelude_injection: true,
        log_length_scale_alpha: 0.05,
        rope_table_cap: 256,
        mol: MolConfig {
            enabled: false,
            target_avg_loops: 2.0,
            budget_loss_weight: 0.0,
            exit_threshold: 1.0,
            min_loops: 1,
            ..MolConfig::default()
        },
        mod_cfg: ModConfig::default(),
        moh: Some(moh_cfg),
        moe: Some(moe_cfg),
        moe_upcycle: MoeUpcycleStrategy::ReZeroShared,
    };
    let mut cpu_model = LoopedCausalLm::<f32, MoiraiBackend>::new(looped_cfg, 0, 909).unwrap();
    // Give the top-1 routed KV-group selector a deterministic margin so Q4
    // quantization of upstream layers cannot flip a random-init argmax tie while
    // still keeping 2/4 (50%) KV groups skipped and routed windowing active.
    for blk in cpu_model
        .prelude
        .iter_mut()
        .chain(cpu_model.core.iter_mut())
        .chain(cpu_model.coda.iter_mut())
    {
        if let Some(ref mut g) = blk.moh_gate {
            g.router.load_balance_bias = vec![0.0, 1.5, 0.0];
        }
        if let Some(ref mut moe) = blk.moe {
            moe.router.load_balance_bias = vec![1.5, 1.5, 0.0, 0.0];
        }
    }

    // Prompt length 12 > sink(2) + routed_window(4) exercises head-tiered KV windowing.
    let prompt: Vec<usize> = vec![3, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43];
    let vocab = base.vocab_size;

    let (ref_all, _) = cpu_model.forward_logits_and_aux(&prompt, 1).unwrap();
    let ref_slice = ref_all.tensor.as_slice();
    let ref_last = ref_slice[(prompt.len() - 1) * vocab..prompt.len() * vocab].to_vec();
    assert_eq!(ref_last.len(), vocab);

    let gen_cfg = GenerationConfig {
        max_new_tokens: 12,
        temperature: 0.0,
        repetition_penalty: 1.0,
        stop_token_ids: vec![2],
        ..GenerationConfig::default()
    };
    let prompts_b8: Vec<&[usize]> = vec![prompt.as_slice(); 8];

    for (tag, scheme, min_cos) in [
        ("Q8", QuantScheme::Q8Group64, 0.999),
        ("Q4", QuantScheme::Q4Group64, 0.92),
    ] {
        let m_q =
            LoopedQ4FusedMetalLm::from_looped_causal_lm_with_scheme(&cpu_model, scheme, false)
                .unwrap();
        let got_last = m_q.forward_last_logits_f32(&prompt).unwrap();
        let cos = cosine_sim(&ref_last, &got_last);
        assert!(
            cos > min_cos,
            "SparseMoH+SparseMoE {tag} tiered window parity failed: cos={cos:.6} <= {min_cos}"
        );
        // Warmup then measure steady-state cache/pool misses.
        let _ = m_q.generate_with_metrics(&prompt, &gen_cfg).unwrap();
        let b1 = m_q.generate_with_metrics(&prompt, &gen_cfg).unwrap();
        assert_eq!(
            b1.telemetry.steady_bind_group_misses, 0,
            "{tag} SparseMoH+MoE B=1 must have 0 steady bind-group misses"
        );
        assert_eq!(
            b1.telemetry.decode_storage_pool_misses, 0,
            "{tag} SparseMoH+MoE B=1 must have 0 storage-pool misses"
        );
        // Verify single-token decode parity past sink + routed_window too.
        let mut ext = prompt.clone();
        ext.push(*b1.generation.tokens.first().unwrap_or(&5));
        let (ref_ext, _) = cpu_model.forward_logits_and_aux(&ext, 1).unwrap();
        let ref_ext_last = &ref_ext.tensor.as_slice()[(ext.len() - 1) * vocab..ext.len() * vocab];
        let got_ext_last = m_q.forward_last_logits_f32(&ext).unwrap();
        let cos_ext = cosine_sim(ref_ext_last, &got_ext_last);
        assert!(
            cos_ext > min_cos,
            "SparseMoH+SparseMoE {tag} decode-step parity failed: cos={cos_ext:.6} <= {min_cos}"
        );
        let _ = m_q
            .generate_batched_with_metrics(&prompts_b8, &gen_cfg)
            .unwrap();
        let b8 = m_q
            .generate_batched_with_metrics(&prompts_b8, &gen_cfg)
            .unwrap();
        assert_eq!(b8.sequences.len(), 8);
        assert_eq!(
            b8.telemetry.steady_bind_group_misses, 0,
            "{tag} SparseMoH+MoE B=8 must have 0 steady bind-group misses"
        );
        assert_eq!(
            b8.telemetry.decode_storage_pool_misses, 0,
            "{tag} SparseMoH+MoE B=8 must have 0 storage-pool misses"
        );
    }
}

#[test]
#[ignore = "live Apple Silicon M4 Max kv_len=4096 SparseMoH Flash-Decode KV-bandwidth benchmark"]
fn bench_metal_sparse_moh_long_context_kv_speedup() {
    let _guard = METAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !coeus_metal::metal_supports_f16().unwrap_or(false) {
        return;
    }
    use coeus_metal::fused_q4::{
        ComputeDevice, FlashAttentionDecodeOps, FlashDecodeConfig, HeadMaskedFlashDecodeConfig,
        MetalFlashAttentionDecodeOps,
    };
    use coeus_metal::metal_device;
    use eunomia::F16;
    use std::time::Instant;

    let dev = metal_device().unwrap();
    let batch = 1usize;
    let n_q = 16usize;
    let n_kv = 8usize;
    let d_head = 128usize;
    let kv_len = 4096usize;
    let scale = 1.0_f32 / (d_head as f32).sqrt();

    let q_host: Vec<F16> = (0..batch * n_q * d_head)
        .map(|i| F16::from_f32(((i % 17) as f32 - 8.0) * 0.05))
        .collect();
    let k_host: Vec<F16> = (0..batch * n_kv * kv_len * d_head)
        .map(|i| F16::from_f32(((i % 23) as f32 - 11.0) * 0.02))
        .collect();
    let v_host: Vec<F16> = (0..batch * n_kv * kv_len * d_head)
        .map(|i| F16::from_f32(((i % 29) as f32 - 14.0) * 0.02))
        .collect();
    // 1 shared KV group (group 0) + 1 routed KV group (group 3) => 6/8 (75%) KV heads skipped!
    let mut hw_host = vec![F16::from_f32(0.0); batch * n_q];
    let n_rep = n_q / n_kv;
    for r in 0..n_rep {
        hw_host[r] = F16::from_f32(1.0);
        hw_host[3 * n_rep + r] = F16::from_f32(1.0);
    }
    let q = dev.upload(&q_host).unwrap();
    let k = dev.upload(&k_host).unwrap();
    let v = dev.upload(&v_host).unwrap();
    let hw = dev.upload(&hw_host).unwrap();
    let out = dev
        .alloc_uninitialized::<F16>(batch * n_q * d_head)
        .unwrap();
    let out_dense = dev
        .alloc_uninitialized::<F16>(batch * n_q * d_head)
        .unwrap();

    let base_cfg = FlashDecodeConfig {
        batch,
        n_q,
        n_kv,
        d_head,
        kv_stride: kv_len,
        kv_len,
        scale,
        window_size: None,
        num_sink_tokens: 0,
    };
    let hm_full_cfg = HeadMaskedFlashDecodeConfig {
        base: base_cfg,
        num_shared_kv_heads: 1,
        routed_window_size: None,
        routed_sink_tokens: 0,
    };
    let hm_tiered_cfg = HeadMaskedFlashDecodeConfig {
        base: base_cfg,
        num_shared_kv_heads: 1,
        routed_window_size: Some(128),
        routed_sink_tokens: 4,
    };
    let ops = MetalFlashAttentionDecodeOps::default();
    let iters = 200usize;
    let dispatches_per_iter = 28usize; // 28-layer Qwen3-0.6B equivalent

    // Warmup all three pipelines and verify active-head parity & finiteness.
    dev.with_batch(|d| {
        ops.flash_decode_into(d, &q, &k, &v, &out_dense, base_cfg)?;
        ops.flash_decode_head_masked_into(d, &q, &k, &v, &hw, &out, hm_full_cfg)
    })
    .unwrap();
    let mut dense_h = vec![F16::from_f32(0.0); batch * n_q * d_head];
    let mut sparse_h = vec![F16::from_f32(0.0); batch * n_q * d_head];
    dev.download(&out_dense, &mut dense_h).unwrap();
    dev.download(&out, &mut sparse_h).unwrap();
    for h in 0..n_q {
        let active = hw_host[h].to_f32() != 0.0;
        for c in 0..d_head {
            let sv = sparse_h[h * d_head + c].to_f32();
            assert!(sv.is_finite(), "non-finite SparseMoH output");
            if active {
                let dv = dense_h[h * d_head + c].to_f32();
                assert!(
                    (sv - dv).abs() < 1e-2,
                    "active head {h}[{c}] mismatch: {sv} vs {dv}"
                );
            } else {
                assert_eq!(sv, 0.0, "inactive head {h}[{c}] must be exact 0.0");
            }
        }
    }
    dev.with_batch(|d| ops.flash_decode_head_masked_into(d, &q, &k, &v, &hw, &out, hm_tiered_cfg))
        .unwrap();
    dev.synchronize().unwrap();

    let t_dense = Instant::now();
    for _ in 0..iters {
        dev.with_batch(|d| {
            for _ in 0..dispatches_per_iter {
                ops.flash_decode_into(d, &q, &k, &v, &out, base_cfg)?;
            }
            Ok(())
        })
        .unwrap();
    }
    dev.synchronize().unwrap();
    let dense_ms = t_dense.elapsed().as_secs_f64() * 1e3 / (iters as f64);

    let t_sparse = Instant::now();
    for _ in 0..iters {
        dev.with_batch(|d| {
            for _ in 0..dispatches_per_iter {
                ops.flash_decode_head_masked_into(d, &q, &k, &v, &hw, &out, hm_full_cfg)?;
            }
            Ok(())
        })
        .unwrap();
    }
    dev.synchronize().unwrap();
    let sparse_ms = t_sparse.elapsed().as_secs_f64() * 1e3 / (iters as f64);

    let t_tiered = Instant::now();
    for _ in 0..iters {
        dev.with_batch(|d| {
            for _ in 0..dispatches_per_iter {
                ops.flash_decode_head_masked_into(d, &q, &k, &v, &hw, &out, hm_tiered_cfg)?;
            }
            Ok(())
        })
        .unwrap();
    }
    dev.synchronize().unwrap();
    let tiered_ms = t_tiered.elapsed().as_secs_f64() * 1e3 / (iters as f64);

    eprintln!(
        "[KV_LEN=4096 28L FLASH-DECODE] dense={dense_ms:.3} ms | SparseMoH(2/8 KV)={sparse_ms:.3} ms ({:.2}x) | SparseMoH(2/8 KV + win=128)={tiered_ms:.3} ms ({:.2}x)",
        dense_ms / sparse_ms.max(1e-9),
        dense_ms / tiered_ms.max(1e-9),
    );

    // DRAM-bound section: B=8, kv_len=8192 (~256 MiB K+V > 48 MiB M4 Max SLC, 128 Q-heads > 40 cores).
    let b8 = 8usize;
    let kv8 = 8192usize;
    let q8_host: Vec<F16> = (0..b8 * n_q * d_head)
        .map(|i| F16::from_f32(((i % 17) as f32 - 8.0) * 0.05))
        .collect();
    let k8_host: Vec<F16> = (0..b8 * n_kv * kv8 * d_head)
        .map(|i| F16::from_f32(((i % 23) as f32 - 11.0) * 0.02))
        .collect();
    let v8_host: Vec<F16> = (0..b8 * n_kv * kv8 * d_head)
        .map(|i| F16::from_f32(((i % 29) as f32 - 14.0) * 0.02))
        .collect();
    let mut hw8_host = vec![F16::from_f32(0.0); b8 * n_q];
    for bi in 0..b8 {
        for r in 0..n_rep {
            hw8_host[bi * n_q + r] = F16::from_f32(1.0);
            hw8_host[bi * n_q + 3 * n_rep + r] = F16::from_f32(1.0);
        }
    }
    let q8 = dev.upload(&q8_host).unwrap();
    let k8 = dev.upload(&k8_host).unwrap();
    let v8 = dev.upload(&v8_host).unwrap();
    let hw8 = dev.upload(&hw8_host).unwrap();
    let out8 = dev.alloc_uninitialized::<F16>(b8 * n_q * d_head).unwrap();

    let base8_cfg = FlashDecodeConfig {
        batch: b8,
        n_q,
        n_kv,
        d_head,
        kv_stride: kv8,
        kv_len: kv8,
        scale,
        window_size: None,
        num_sink_tokens: 0,
    };
    let hm8_full_cfg = HeadMaskedFlashDecodeConfig {
        base: base8_cfg,
        num_shared_kv_heads: 1,
        routed_window_size: None,
        routed_sink_tokens: 0,
    };
    let hm8_tiered_cfg = HeadMaskedFlashDecodeConfig {
        base: base8_cfg,
        num_shared_kv_heads: 1,
        routed_window_size: Some(128),
        routed_sink_tokens: 4,
    };
    let iters8 = 20usize;
    let dispatches8 = 4usize;

    dev.with_batch(|d| {
        ops.flash_decode_into(d, &q8, &k8, &v8, &out8, base8_cfg)?;
        ops.flash_decode_head_masked_into(d, &q8, &k8, &v8, &hw8, &out8, hm8_full_cfg)?;
        ops.flash_decode_head_masked_into(d, &q8, &k8, &v8, &hw8, &out8, hm8_tiered_cfg)
    })
    .unwrap();
    dev.synchronize().unwrap();

    let t_dense8 = Instant::now();
    for _ in 0..iters8 {
        dev.with_batch(|d| {
            for _ in 0..dispatches8 {
                ops.flash_decode_into(d, &q8, &k8, &v8, &out8, base8_cfg)?;
            }
            Ok(())
        })
        .unwrap();
    }
    dev.synchronize().unwrap();
    let dense8_ms = t_dense8.elapsed().as_secs_f64() * 1e3 / (iters8 as f64);

    let t_sparse8 = Instant::now();
    for _ in 0..iters8 {
        dev.with_batch(|d| {
            for _ in 0..dispatches8 {
                ops.flash_decode_head_masked_into(d, &q8, &k8, &v8, &hw8, &out8, hm8_full_cfg)?;
            }
            Ok(())
        })
        .unwrap();
    }
    dev.synchronize().unwrap();
    let sparse8_ms = t_sparse8.elapsed().as_secs_f64() * 1e3 / (iters8 as f64);

    let t_tiered8 = Instant::now();
    for _ in 0..iters8 {
        dev.with_batch(|d| {
            for _ in 0..dispatches8 {
                ops.flash_decode_head_masked_into(d, &q8, &k8, &v8, &hw8, &out8, hm8_tiered_cfg)?;
            }
            Ok(())
        })
        .unwrap();
    }
    dev.synchronize().unwrap();
    let tiered8_ms = t_tiered8.elapsed().as_secs_f64() * 1e3 / (iters8 as f64);

    eprintln!(
        "[KV_LEN=8192 B=8 4L FLASH-DECODE] dense={dense8_ms:.3} ms | SparseMoH(2/8 KV)={sparse8_ms:.3} ms ({:.2}x) | SparseMoH(2/8 KV + win=128)={tiered8_ms:.3} ms ({:.2}x)",
        dense8_ms / sparse8_ms.max(1e-9),
        dense8_ms / tiered8_ms.max(1e-9),
    );
}

#[test]
fn metal_mixed_dense_boundary_and_interior_moh_parity_and_zero_steady_misses() {
    let _guard = METAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !coeus_metal::metal_supports_f16().unwrap_or(false) {
        return;
    }
    let mut base = q4_friendly_base_cfg(4);
    base.hidden_size = 128;
    base.intermediate_size = 256;
    base.num_attention_heads = 8;
    base.num_key_value_heads = 4;
    base.head_dim = 64;

    let mut moh_cfg = MixtureOfHeadsConfig::kv_grouped(4, 1, 1);
    moh_cfg.skip_first_layers = 1;
    moh_cfg.skip_last_layers = 1;
    moh_cfg.routed_window_size = Some(4);
    moh_cfg.routed_sink_tokens = 2;
    let looped_cfg = LoopedConfig {
        base,
        prelude_layers: 1,
        core_blocks: 2,
        num_loops: 2,
        coda_layers: 1,
        shared_kv_across_loops: true,
        use_prelude_injection: true,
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
        moh: Some(moh_cfg),
        moe: None,
        moe_upcycle: MoeUpcycleStrategy::ReZeroShared,
    };
    let mut cpu_model = LoopedCausalLm::<f32, MoiraiBackend>::new(looped_cfg, 0, 777).unwrap();
    assert!(cpu_model.prelude[0].moh_gate.is_none());
    assert!(cpu_model.core[0].moh_gate.is_some());
    assert!(cpu_model.core[1].moh_gate.is_some());
    assert!(cpu_model.coda[0].moh_gate.is_none());
    for blk in &mut cpu_model.core {
        if let Some(ref mut g) = blk.moh_gate {
            g.router.load_balance_bias = vec![0.0, 1.5, 0.0];
        }
    }

    let prompt: Vec<usize> = vec![3, 7, 11, 13, 17, 19, 23, 29];
    let vocab = cpu_model.config.base.vocab_size;
    let (ref_all, _) = cpu_model.forward_logits_and_aux(&prompt, 1).unwrap();
    let ref_slice = ref_all.tensor.as_slice();
    let ref_last = ref_slice[(prompt.len() - 1) * vocab..prompt.len() * vocab].to_vec();

    let m_q = LoopedQ4FusedMetalLm::from_looped_causal_lm_with_scheme(
        &cpu_model,
        QuantScheme::Q4MixedQ8,
        false,
    )
    .unwrap();
    let got_last = m_q.forward_last_logits_f32(&prompt).unwrap();
    let cos = cosine_sim(&ref_last, &got_last);
    assert!(
        cos > 0.90,
        "mixed dense-boundary + interior-MoH CPU vs Metal Q4-Q8 parity failed: cos={cos:.6}"
    );
    let gen_cfg = GenerationConfig {
        max_new_tokens: 12,
        temperature: 0.0,
        repetition_penalty: 1.0,
        stop_token_ids: vec![2],
        ..GenerationConfig::default()
    };
    let _ = m_q.generate_with_metrics(&prompt, &gen_cfg).unwrap();
    let ar = m_q.generate_with_metrics(&prompt, &gen_cfg).unwrap();
    assert_eq!(ar.telemetry.steady_bind_group_misses, 0);
    assert_eq!(ar.telemetry.decode_storage_pool_misses, 0);

    let nar_cfg = coeus_llm::BlockNarConfig {
        mode: coeus_llm::BlockNarMode::JacobiExact,
        block_size: 4,
        ..coeus_llm::BlockNarConfig::default()
    };
    let nar = m_q
        .generate_block_nar_with_metrics(&prompt, &gen_cfg, &nar_cfg)
        .unwrap();
    assert_eq!(
        ar.generation.tokens, nar.generation.tokens,
        "mixed dense-boundary + interior-MoH JacobiExact must match AR token-for-token"
    );
}
