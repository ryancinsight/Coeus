#![expect(
    clippy::unwrap_used,
    reason = "test assertions surface failures immediately by design"
)]

use coeus_autograd::{gradcheck, CausalMask, Var};
use coeus_core::MoiraiBackend;
use coeus_nn::{
    score_blocks_quest_host, score_blocks_quest_stacked_host, BlockSummary, Embedding,
    GroupedQueryAttention, KvCache, KvCachePolicy, Linear, LoraLinear, Module, MultiHeadAttention,
    RMSNorm, RotaryEmbedding, SinkRopeMode, SwiGlu, TransformerDecoderLayer,
};
use coeus_optim::{AdamW, Optimizer};
use coeus_tensor::Tensor;

fn assert_all_params_mutated(before: &[Vec<f32>], after: &[Vec<f32>], label: &str) {
    assert_eq!(before.len(), after.len(), "{label}: param count mismatch");
    for (i, (b, a)) in before.iter().zip(after.iter()).enumerate() {
        let max_diff = b
            .iter()
            .zip(a.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff > 0.0,
            "{label}: parameter[{i}] did NOT change after AdamW step + load_named_parameters"
        );
    }
}

#[test]
fn rmsnorm_rank3_forward_and_gradcheck() {
    let x_t = Tensor::from_slice(
        [2, 2, 4],
        &[
            1.0_f64, 2.0, -1.0, 0.5, 0.2, -0.4, 0.8, 1.5, -0.5, 0.3, 1.1, -0.9, 0.4, 0.6, -0.2, 0.7,
        ],
    )
    .unwrap();
    let x = Var::<f64, MoiraiBackend>::new(x_t.clone(), true).unwrap();
    let norm = RMSNorm::<f64, MoiraiBackend>::new(4, 1e-5).unwrap();
    let out = norm.forward(&x).unwrap();
    assert_eq!(out.tensor.shape(), &[2, 2, 4]);

    gradcheck(&[x_t], |inps| {
        let y = norm.forward(&inps[0]).unwrap();
        coeus_autograd::sum(&y).unwrap()
    })
    .unwrap();

    // f32 instantiation coverage
    let x32_t = Tensor::<f32, MoiraiBackend>::from_slice(
        [2, 2, 4],
        &[
            1.0_f32, 2.0, -1.0, 0.5, 0.2, -0.4, 0.8, 1.5, -0.5, 0.3, 1.1, -0.9, 0.4, 0.6, -0.2, 0.7,
        ],
    )
    .unwrap();
    let norm32 = RMSNorm::<f32, MoiraiBackend>::new(4, 1e-5).unwrap();
    gradcheck(&[x32_t], |inps| {
        let y = norm32.forward(&inps[0]).unwrap();
        coeus_autograd::sum(&y).unwrap()
    })
    .unwrap();
}

#[test]
fn rope_offset_and_positions_match_full_sequence() {
    let rope = RotaryEmbedding::<f32, MoiraiBackend>::new(32, 4, 10_000.0).unwrap();
    let data: Vec<f32> = (0..(6 * 2 * 4))
        .map(|i| ((i as f32) * 0.17).sin())
        .collect();
    let full = Var::new(Tensor::from_slice([1, 6, 2, 4], &data).unwrap(), false).unwrap();
    let full_out = rope.forward(&full).unwrap();
    let full_s = full_out.tensor.as_slice();

    // Offset slice [2..5] must match rows 2..5 of full_out.
    let sub_data = &data[2 * 8..5 * 8];
    let sub = Var::new(Tensor::from_slice([1, 3, 2, 4], sub_data).unwrap(), false).unwrap();
    let off_out = rope.forward_with_offset(&sub, 2).unwrap();
    for (i, (&a, &b)) in off_out
        .tensor
        .as_slice()
        .iter()
        .zip(full_s[2 * 8..5 * 8].iter())
        .enumerate()
    {
        assert!((a - b).abs() < 1e-6, "rope offset[{i}]: {a} vs {b}");
    }

    // Explicit non-contiguous positions [5, 1, 3].
    let mut pos_data = Vec::new();
    for p in [5usize, 1, 3] {
        pos_data.extend_from_slice(&data[p * 8..(p + 1) * 8]);
    }
    let pos_in = Var::new(Tensor::from_slice([1, 3, 2, 4], &pos_data).unwrap(), false).unwrap();
    let pos_out = rope.forward_with_positions(&pos_in, &[5, 1, 3]).unwrap();
    let pos_s = pos_out.tensor.as_slice();
    for (slot, p) in [5usize, 1, 3].into_iter().enumerate() {
        for j in 0..8 {
            let a = pos_s[slot * 8 + j];
            let b = full_s[p * 8 + j];
            assert!(
                (a - b).abs() < 1e-6,
                "rope pos[{slot}->{p},{j}]: {a} vs {b}"
            );
        }
    }
}

#[test]
fn load_named_parameters_updates_all_stateful_modules() {
    // RMSNorm
    {
        let mut m = RMSNorm::<f32, MoiraiBackend>::new(4, 1e-5).unwrap();
        let x = Var::new(
            Tensor::from_slice([2, 4], &[0.1_f32, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]).unwrap(),
            false,
        )
        .unwrap();
        let before: Vec<Vec<f32>> = m
            .parameters()
            .into_iter()
            .map(|p| p.tensor.as_slice().to_vec())
            .collect();
        let mut opt = AdamW::with_defaults(m.named_parameters(), 0.05, 0.0).unwrap();
        let loss = coeus_autograd::sum(&m.forward(&x).unwrap()).unwrap();
        loss.backward().unwrap();
        opt.step().unwrap();
        m.load_named_parameters(&opt.params).unwrap();
        let after: Vec<Vec<f32>> = m
            .parameters()
            .into_iter()
            .map(|p| p.tensor.as_slice().to_vec())
            .collect();
        assert_all_params_mutated(&before, &after, "RMSNorm");
    }

    // Embedding
    {
        let mut m = Embedding::<f32, MoiraiBackend>::new_normal(8, 4, 0.1, 7).unwrap();
        let idx = Tensor::<i32, MoiraiBackend>::from_slice([2], &[1, 3]).unwrap();
        let before: Vec<Vec<f32>> = m
            .parameters()
            .into_iter()
            .map(|p| p.tensor.as_slice().to_vec())
            .collect();
        let mut opt = AdamW::with_defaults(m.named_parameters(), 0.05, 0.0).unwrap();
        let loss = coeus_autograd::sum(&m.forward_indices(&idx).unwrap()).unwrap();
        loss.backward().unwrap();
        opt.step().unwrap();
        m.load_named_parameters(&opt.params).unwrap();
        let after: Vec<Vec<f32>> = m
            .parameters()
            .into_iter()
            .map(|p| p.tensor.as_slice().to_vec())
            .collect();
        assert_all_params_mutated(&before, &after, "Embedding");
    }

    // SwiGlu
    {
        let mut m = SwiGlu::<f32, MoiraiBackend>::new(4, 6, true).unwrap();
        let x = Var::new(
            Tensor::from_slice([2, 4], &[0.3_f32, -0.2, 0.5, 0.1, -0.4, 0.2, 0.6, -0.1]).unwrap(),
            false,
        )
        .unwrap();
        let before: Vec<Vec<f32>> = m
            .parameters()
            .into_iter()
            .map(|p| p.tensor.as_slice().to_vec())
            .collect();
        let mut opt = AdamW::with_defaults(m.named_parameters(), 0.05, 0.01).unwrap();
        let loss = coeus_autograd::sum(&m.forward(&x).unwrap()).unwrap();
        loss.backward().unwrap();
        opt.step().unwrap();
        m.load_named_parameters(&opt.params).unwrap();
        let after: Vec<Vec<f32>> = m
            .parameters()
            .into_iter()
            .map(|p| p.tensor.as_slice().to_vec())
            .collect();
        assert_all_params_mutated(&before, &after, "SwiGlu");
    }

    // MultiHeadAttention
    {
        let mut m = MultiHeadAttention::<f32, MoiraiBackend, 2, CausalMask>::new(4, true).unwrap();
        let x = Var::new(
            Tensor::from_slice(
                [1, 3, 4],
                &[
                    0.1_f32, 0.2, 0.3, 0.4, 0.5, -0.2, 0.1, 0.3, -0.1, 0.4, 0.2, -0.3,
                ],
            )
            .unwrap(),
            false,
        )
        .unwrap();
        let before: Vec<Vec<f32>> = m
            .parameters()
            .into_iter()
            .map(|p| p.tensor.as_slice().to_vec())
            .collect();
        let mut opt = AdamW::with_defaults(m.named_parameters(), 0.05, 0.01).unwrap();
        let loss = coeus_autograd::sum(&m.forward(&x).unwrap()).unwrap();
        loss.backward().unwrap();
        opt.step().unwrap();
        m.load_named_parameters(&opt.params).unwrap();
        let after: Vec<Vec<f32>> = m
            .parameters()
            .into_iter()
            .map(|p| p.tensor.as_slice().to_vec())
            .collect();
        assert_all_params_mutated(&before, &after, "MultiHeadAttention");
    }

    // TransformerDecoderLayer
    {
        let mut m = TransformerDecoderLayer::<f32, MoiraiBackend, 2>::new(4, 8, 0.0).unwrap();
        let tgt = Var::new(
            Tensor::from_slice([1, 2, 4], &[0.1_f32, 0.2, 0.3, 0.4, -0.2, 0.5, 0.1, -0.3]).unwrap(),
            false,
        )
        .unwrap();
        let mem = Var::new(
            Tensor::from_slice([1, 2, 4], &[0.3_f32, -0.1, 0.2, 0.5, 0.4, 0.2, -0.3, 0.1]).unwrap(),
            false,
        )
        .unwrap();
        let before: Vec<Vec<f32>> = m
            .parameters()
            .into_iter()
            .map(|p| p.tensor.as_slice().to_vec())
            .collect();
        let mut opt = AdamW::with_defaults(m.named_parameters(), 0.05, 0.01).unwrap();
        let loss = coeus_autograd::sum(&m.forward_decoder(&tgt, &mem).unwrap()).unwrap();
        loss.backward().unwrap();
        opt.step().unwrap();
        m.load_named_parameters(&opt.params).unwrap();
        let after: Vec<Vec<f32>> = m
            .parameters()
            .into_iter()
            .map(|p| p.tensor.as_slice().to_vec())
            .collect();
        assert_all_params_mutated(&before, &after, "TransformerDecoderLayer");
    }
}

#[test]
fn gqa_kv_cache_matches_full_sequence_forward() {
    let gqa = GroupedQueryAttention::<f32, MoiraiBackend>::new(16, 4, 2, 4, false, true, 1e-6, 11)
        .unwrap();
    let rope = RotaryEmbedding::<f32, MoiraiBackend>::new(32, 4, 10_000.0).unwrap();
    let x_data: Vec<f32> = (0..(5 * 16)).map(|i| ((i as f32) * 0.13).sin()).collect();
    let x_full = Var::new(Tensor::from_slice([1, 5, 16], &x_data).unwrap(), false).unwrap();

    let full_out = gqa
        .forward_with_rope_and_cache(&x_full, &rope, 0, None)
        .unwrap();

    let mut cache = KvCache::<f32, MoiraiBackend>::new();
    let mut cached_rows = Vec::new();
    for pos in 0..5 {
        let step_slice = &x_data[pos * 16..(pos + 1) * 16];
        let x_step = Var::new(Tensor::from_slice([1, 1, 16], step_slice).unwrap(), false).unwrap();
        let out_step = gqa
            .forward_with_rope_and_cache(&x_step, &rope, pos, Some(&mut cache))
            .unwrap();
        cached_rows.extend_from_slice(out_step.tensor.as_slice());
    }

    for (i, (&a, &b)) in cached_rows
        .iter()
        .zip(full_out.tensor.as_slice().iter())
        .enumerate()
    {
        assert!(
            (a - b).abs() < 1e-4,
            "GQA KV-cache mismatch at [{i}]: cached={a}, full={b}"
        );
    }
}

#[test]
fn lora_step0_identity_toggle_and_merge_equivalence() {
    let base = Linear::<f32, MoiraiBackend>::with_seed(8, 6, true, 99).unwrap();
    let x = Var::new(
        Tensor::from_slice(
            [2, 8],
            &(0..16)
                .map(|i| ((i as f32) * 0.21).cos())
                .collect::<Vec<_>>(),
        )
        .unwrap(),
        false,
    )
    .unwrap();
    let ref_out = base.forward(&x).unwrap();

    let mut lora = LoraLinear::from_linear(base, 4, 8.0, 0.0, 123).unwrap();
    // At step 0, B = 0 -> exact identity with base.
    let init_out = lora.forward(&x).unwrap();
    for (&a, &b) in init_out
        .tensor
        .as_slice()
        .iter()
        .zip(ref_out.tensor.as_slice().iter())
    {
        assert!((a - b).abs() < 1e-6);
    }

    // Train adapter for 1 step so B != 0.
    let mut opt = AdamW::with_defaults(lora.named_parameters(), 0.05, 0.0).unwrap();
    let loss = coeus_autograd::sum(&lora.forward(&x).unwrap()).unwrap();
    loss.backward().unwrap();
    opt.step().unwrap();
    lora.load_named_parameters(&opt.params).unwrap();

    let adapted_out = lora.forward(&x).unwrap();
    let max_delta = adapted_out
        .tensor
        .as_slice()
        .iter()
        .zip(ref_out.tensor.as_slice().iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_delta > 1e-3, "LoRA update should change output");

    // Toggling adapter off restores exact frozen reference output.
    lora.set_enabled(false);
    let disabled_out = lora.forward(&x).unwrap();
    for (&a, &b) in disabled_out
        .tensor
        .as_slice()
        .iter()
        .zip(ref_out.tensor.as_slice().iter())
    {
        assert!((a - b).abs() < 1e-6);
    }

    // Merging into base matches unmerged adapted output.
    lora.set_enabled(true);
    lora.merge_into_base().unwrap();
    let merged_out = lora.forward(&x).unwrap();
    for (&a, &b) in merged_out
        .tensor
        .as_slice()
        .iter()
        .zip(adapted_out.tensor.as_slice().iter())
    {
        assert!((a - b).abs() < 1e-5);
    }
}

#[test]
fn rope_llama3_scaling_and_validation_and_rank3_guard() {
    use coeus_nn::RopeScaling;
    let rope = RotaryEmbedding::<f32, MoiraiBackend>::with_scaling(
        32,
        4,
        500_000.0,
        RopeScaling::Llama3 {
            factor: 8.0,
            low_freq_factor: 1.0,
            high_freq_factor: 4.0,
            original_max_position_embeddings: 8192,
        },
    )
    .unwrap();
    let rank2 = Var::new(Tensor::<f32, MoiraiBackend>::zeros([2, 4]).unwrap(), false).unwrap();
    assert!(rope.forward_with_offset(&rank2, 0).is_err());
    assert!(RotaryEmbedding::<f32, MoiraiBackend>::with_scaling(
        16,
        3,
        10_000.0,
        RopeScaling::None,
    )
    .is_err());
    assert!(RotaryEmbedding::<f32, MoiraiBackend>::with_scaling(
        16,
        4,
        10_000.0,
        RopeScaling::Linear { factor: f64::NAN },
    )
    .is_err());
}

#[test]
fn gqa_rejects_mismatched_cache_and_offset_and_supports_chunked_prefill() {
    let mut gqa =
        GroupedQueryAttention::<f32, MoiraiBackend>::new(16, 4, 2, 4, false, true, 1e-6, 19)
            .unwrap();
    let rope = RotaryEmbedding::<f32, MoiraiBackend>::new(32, 4, 10_000.0).unwrap();
    let x_data: Vec<f32> = (0..(6 * 16)).map(|i| ((i as f32) * 0.11).cos()).collect();
    let x_full = Var::new(Tensor::from_slice([1, 6, 16], &x_data).unwrap(), false).unwrap();
    let full_out = gqa
        .forward_with_rope_and_cache(&x_full, &rope, 0, None)
        .unwrap();

    // Chunked prefill: first 3 tokens, then next 3 tokens with offset=3.
    let mut cache = KvCache::new();
    let x1 = Var::new(
        Tensor::from_slice([1, 3, 16], &x_data[..48]).unwrap(),
        false,
    )
    .unwrap();
    let x2 = Var::new(
        Tensor::from_slice([1, 3, 16], &x_data[48..]).unwrap(),
        false,
    )
    .unwrap();
    let _ = gqa
        .forward_with_rope_and_cache(&x1, &rope, 0, Some(&mut cache))
        .unwrap();
    let out2 = gqa
        .forward_with_rope_and_cache(&x2, &rope, 3, Some(&mut cache))
        .unwrap();
    for (i, (&a, &b)) in out2
        .tensor
        .as_slice()
        .iter()
        .zip(full_out.tensor.as_slice()[48..].iter())
        .enumerate()
    {
        assert!((a - b).abs() < 1e-4, "chunked prefill[{i}]: {a} vs {b}");
    }

    // Mismatched offset returns Err instead of silently masking wrong keys.
    assert!(gqa
        .forward_with_rope_and_cache(&x2, &rope, 2, None)
        .is_err());

    // KvCache shape mismatch returns Err instead of panicking.
    let bad = Tensor::<f32, MoiraiBackend>::zeros([2, 2, 1, 4]).unwrap();
    assert!(cache.append(&bad, &bad).is_err());

    // load_named_parameters roundtrips cleanly.
    let named = gqa.named_parameters();
    gqa.load_named_parameters(&named).unwrap();
}

#[test]
fn lora_disabled_while_merged_matches_unadapted_base() {
    let base = Linear::<f32, MoiraiBackend>::with_seed(4, 3, false, 7).unwrap();
    let x = Var::new(
        Tensor::from_slice([2, 4], &[0.5_f32, -0.3, 0.2, 0.8, -0.1, 0.4, 0.6, -0.2]).unwrap(),
        false,
    )
    .unwrap();
    let base_out = base.forward(&x).unwrap();
    let mut lora = LoraLinear::from_linear(base, 2, 4.0, 0.0, 9).unwrap();
    lora.lora_b = Var::new(
        Tensor::from_slice([3, 2], &[0.2_f32, -0.1, 0.3, 0.4, -0.2, 0.5]).unwrap(),
        true,
    )
    .unwrap();
    let adapted_out = lora.forward(&x).unwrap();
    lora.merge_into_base().unwrap();
    let merged_out = lora.forward(&x).unwrap();
    for (&a, &m) in adapted_out
        .tensor
        .as_slice()
        .iter()
        .zip(merged_out.tensor.as_slice().iter())
    {
        assert!((a - m).abs() < 1e-5);
    }
    lora.set_enabled(false);
    let disabled_merged_out = lora.forward(&x).unwrap();
    for (&b, &d) in base_out
        .tensor
        .as_slice()
        .iter()
        .zip(disabled_merged_out.tensor.as_slice().iter())
    {
        assert!((b - d).abs() < 1e-5, "disabled merged mismatch: {b} vs {d}");
    }
}

#[test]
fn dora_step0_identity_detached_denom_gradcheck_and_merge_unmerge_roundtrip() {
    let mut base = Linear::<f64, MoiraiBackend>::with_seed(4, 3, true, 17).unwrap();
    base.bias = Some(
        Var::new(
            Tensor::from_slice([3], &[0.3_f64, -0.5, 0.7]).unwrap(),
            false,
        )
        .unwrap(),
    );
    let orig_weight = base.weight.tensor.as_slice().to_vec();
    let x = Var::new(
        Tensor::from_slice([2, 4], &[0.4_f64, -0.2, 0.6, 0.1, -0.3, 0.5, -0.7, 0.2]).unwrap(),
        false,
    )
    .unwrap();
    let ref_out = base.forward(&x).unwrap();

    let mut dora = LoraLinear::from_linear_with_dora(base, 2, 4.0, 0.0, true, 31).unwrap();
    assert_eq!(dora.parameters().len(), 3);
    let names: Vec<String> = dora
        .named_parameters()
        .into_iter()
        .map(|p| p.name)
        .collect();
    assert_eq!(
        names,
        vec!["lora_a.weight", "lora_b.weight", "lora_magnitude"]
    );

    // Step 0 identity (B = 0, m = sqrt(||W_0||_row^2 + eps)), bias NOT scaled.
    let init_out = dora.forward(&x).unwrap();
    for (i, (&a, &b)) in init_out
        .tensor
        .as_slice()
        .iter()
        .zip(ref_out.tensor.as_slice().iter())
        .enumerate()
    {
        assert!((a - b).abs() < 1e-12, "dora step0[{i}]: {a} vs {b}");
    }

    // Perturb B and m so both directional and magnitude paths are active.
    let b_init = Tensor::from_slice([3, 2], &[0.15_f64, -0.1, 0.2, 0.05, -0.12, 0.18]).unwrap();
    let m_init: Vec<f64> = dora
        .lora_magnitude
        .as_ref()
        .unwrap()
        .tensor
        .as_slice()
        .iter()
        .enumerate()
        .map(|(i, &v)| v * (0.9 + 0.1 * (i as f64)))
        .collect();
    dora.lora_b = Var::new(b_init, true).unwrap();
    dora.lora_magnitude = Some(Var::new(Tensor::from_slice([3], &m_init).unwrap(), true).unwrap());

    // Exact analytic check against explicit detached-denominator formula.
    let adapted_out = dora.forward(&x).unwrap();
    let w0 = &orig_weight;
    let a_vals = dora.lora_a.tensor.as_slice().to_vec();
    let b_vals = dora.lora_b.tensor.as_slice().to_vec();
    let scale = 4.0 / 2.0;
    let mut w_plus = [0.0_f64; 3 * 4];
    let mut denoms = [0.0_f64; 3];
    for r in 0..3 {
        let mut nsq = 0.0_f64;
        for c in 0..4 {
            let mut ba = 0.0_f64;
            for k in 0..2 {
                ba += b_vals[r * 2 + k] * a_vals[k * 4 + c];
            }
            let val = w0[r * 4 + c] + scale * ba;
            w_plus[r * 4 + c] = val;
            nsq += val * val;
        }
        denoms[r] = (nsq + 1e-12).sqrt();
    }
    let bias_vals = [0.3_f64, -0.5, 0.7];
    let x_vals = x.tensor.as_slice();
    for row in 0..2 {
        for r in 0..3 {
            let mut dot = 0.0_f64;
            for c in 0..4 {
                dot += x_vals[row * 4 + c] * w_plus[r * 4 + c];
            }
            let expected = (m_init[r] / denoms[r]) * dot + bias_vals[r];
            let actual = adapted_out.tensor.as_slice()[row * 3 + r];
            assert!(
                (actual - expected).abs() < 1e-10,
                "dora forward[{row},{r}]: {actual} vs {expected}"
            );
        }
    }

    // Verify finite-difference gradient check for lora_magnitude and detached-denom lora_b.
    let weights_out = [0.4_f64, -0.2, 0.7, -0.5, 0.1, 0.3];
    let w_out_var = Var::new(Tensor::from_slice([2, 3], &weights_out).unwrap(), false).unwrap();
    let loss =
        coeus_autograd::sum(&coeus_autograd::mul(&adapted_out, &w_out_var).unwrap()).unwrap();
    loss.backward().unwrap();
    let grad_m = dora
        .lora_magnitude
        .as_ref()
        .unwrap()
        .grad()
        .unwrap()
        .as_slice()
        .to_vec();
    let grad_b = dora.lora_b.grad().unwrap().as_slice().to_vec();

    let eps = 1e-6_f64;
    for i in 0..3 {
        let mut mp = m_init.clone();
        let mut mm = m_init.clone();
        mp[i] += eps;
        mm[i] -= eps;
        let eval = |m_vec: &[f64]| {
            let mut s = 0.0_f64;
            for row in 0..2 {
                for r in 0..3 {
                    let mut dot = 0.0_f64;
                    for c in 0..4 {
                        dot += x_vals[row * 4 + c] * w_plus[r * 4 + c];
                    }
                    let y = (m_vec[r] / denoms[r]) * dot + bias_vals[r];
                    s += y * weights_out[row * 3 + r];
                }
            }
            s
        };
        let fd = (eval(&mp) - eval(&mm)) / (2.0 * eps);
        assert!(
            (grad_m[i] - fd).abs() < 1e-6,
            "dora grad_m[{i}]: analytic={} fd={fd}",
            grad_m[i]
        );
    }
    // Check lora_b gradient matches detached-denominator finite difference.
    for r in 0..3 {
        for k in 0..2 {
            let idx = r * 2 + k;
            let eval_b = |delta: f64| {
                let mut s = 0.0_f64;
                for row in 0..2 {
                    let mut dot = 0.0_f64;
                    for c in 0..4 {
                        let w_val = w_plus[r * 4 + c] + scale * delta * a_vals[k * 4 + c];
                        dot += x_vals[row * 4 + c] * w_val;
                    }
                    let y = (m_init[r] / denoms[r]) * dot + bias_vals[r];
                    s += y * weights_out[row * 3 + r];
                }
                s
            };
            let fd = (eval_b(eps) - eval_b(-eps)) / (2.0 * eps);
            assert!(
                (grad_b[idx] - fd).abs() < 1e-6,
                "dora grad_b[{idx}]: analytic={} fd={fd}",
                grad_b[idx]
            );
        }
    }

    // Merge / disabled-while-merged / unmerge exact roundtrip.
    dora.merge_into_base().unwrap();
    let merged_out = dora.forward(&x).unwrap();
    for (i, (&a, &m)) in adapted_out
        .tensor
        .as_slice()
        .iter()
        .zip(merged_out.tensor.as_slice().iter())
        .enumerate()
    {
        assert!((a - m).abs() < 1e-10, "dora merged[{i}]: {a} vs {m}");
    }
    dora.set_enabled(false);
    let disabled_merged = dora.forward(&x).unwrap();
    for (i, (&b, &d)) in ref_out
        .tensor
        .as_slice()
        .iter()
        .zip(disabled_merged.tensor.as_slice().iter())
        .enumerate()
    {
        assert!(
            (b - d).abs() < 1e-10,
            "dora disabled merged[{i}]: {b} vs {d}"
        );
    }
    dora.set_enabled(true);
    dora.unmerge_from_base().unwrap();
    for (i, (&o, &u)) in orig_weight
        .iter()
        .zip(dora.base.weight.tensor.as_slice().iter())
        .enumerate()
    {
        assert!((o - u).abs() < 1e-10, "dora unmerged[{i}]: {o} vs {u}");
    }

    // Zero-magnitude row triggers backup zero-guard fallback cleanly.
    let mut m_zero = m_init;
    m_zero[1] = 0.0;
    dora.lora_magnitude = Some(Var::new(Tensor::from_slice([3], &m_zero).unwrap(), true).unwrap());
    dora.merge_into_base().unwrap();
    dora.set_enabled(false);
    let disabled_zero = dora.forward(&x).unwrap();
    for (&b, &d) in ref_out
        .tensor
        .as_slice()
        .iter()
        .zip(disabled_zero.tensor.as_slice().iter())
    {
        assert!(d.is_finite());
        assert!((b - d).abs() < 1e-10);
    }
    dora.set_enabled(true);
    dora.unmerge_from_base().unwrap();
    for (&o, &u) in orig_weight
        .iter()
        .zip(dora.base.weight.tensor.as_slice().iter())
    {
        assert!((o - u).abs() < 1e-12);
    }
}

#[test]
fn gqa_chunked_kv_cache_matches_full_forward_past_multiple_blocks() {
    let seq = 150usize;
    let d_model = 16usize;
    let gqa =
        GroupedQueryAttention::<f32, MoiraiBackend>::new(d_model, 4, 2, 4, false, true, 1e-6, 42)
            .unwrap();
    let rope = RotaryEmbedding::<f32, MoiraiBackend>::new(256, 4, 10_000.0).unwrap();
    let x_data: Vec<f32> = (0..(seq * d_model))
        .map(|i| ((i as f32) * 0.07).sin())
        .collect();
    let x_full = Var::new(
        Tensor::from_slice([1, seq, d_model], &x_data).unwrap(),
        false,
    )
    .unwrap();
    let full_out = gqa
        .forward_with_rope_and_cache(&x_full, &rope, 0, None)
        .unwrap();
    let full_s = full_out.tensor.as_slice();

    // Prefill 10 tokens, then decode 140 single tokens crossing 64 and 128 boundaries.
    let mut cache = KvCache::new();
    let prefill = 10usize;
    let x_pre = Var::new(
        Tensor::from_slice([1, prefill, d_model], &x_data[..prefill * d_model]).unwrap(),
        false,
    )
    .unwrap();
    let pre_out = gqa
        .forward_with_rope_and_cache(&x_pre, &rope, 0, Some(&mut cache))
        .unwrap();
    assert_eq!(cache.seq_len(), prefill);
    for (i, (&a, &b)) in pre_out
        .tensor
        .as_slice()
        .iter()
        .zip(full_s[..prefill * d_model].iter())
        .enumerate()
    {
        assert!((a - b).abs() < 1e-4, "prefill[{i}]: {a} vs {b}");
    }

    for pos in prefill..seq {
        let tok = Var::new(
            Tensor::from_slice([1, 1, d_model], &x_data[pos * d_model..(pos + 1) * d_model])
                .unwrap(),
            false,
        )
        .unwrap();
        let step_out = gqa
            .forward_with_rope_and_cache(&tok, &rope, pos, Some(&mut cache))
            .unwrap();
        assert_eq!(cache.seq_len(), pos + 1);
        for d in 0..d_model {
            let a = step_out.tensor.as_slice()[d];
            let b = full_s[pos * d_model + d];
            assert!(
                (a - b).abs() < 1e-4,
                "chunked KvCache mismatch at pos={pos} d={d}: {a} vs {b}"
            );
        }
    }
    cache.reset();
    assert_eq!(cache.seq_len(), 0);
}

#[test]
fn rope_u32_device_positions_matches_full_sequence() {
    let rope = RotaryEmbedding::<f32, MoiraiBackend>::new(32, 4, 10_000.0).unwrap();
    let data: Vec<f32> = (0..(6 * 2 * 4))
        .map(|i| ((i as f32) * 0.13).cos())
        .collect();
    let full = Var::new(Tensor::from_slice([1, 6, 2, 4], &data).unwrap(), false).unwrap();
    let full_out = rope.forward(&full).unwrap();
    let full_s = full_out.tensor.as_slice();

    let positions = [5u32, 0, 3, 2];
    let mut pos_data = Vec::new();
    for p in positions {
        let pu = p as usize;
        pos_data.extend_from_slice(&data[pu * 8..(pu + 1) * 8]);
    }
    let pos_in = Var::new(Tensor::from_slice([1, 4, 2, 4], &pos_data).unwrap(), false).unwrap();
    let pos_t = Tensor::from_slice([4], &positions).unwrap();
    let out = rope
        .forward_with_positions_u32_device(&pos_in, &pos_t)
        .unwrap();
    let out_s = out.tensor.as_slice();
    for (slot, p) in positions.into_iter().enumerate() {
        let pu = p as usize;
        for j in 0..8 {
            let a = out_s[slot * 8 + j];
            let b = full_s[pu * 8 + j];
            assert!(
                (a - b).abs() < 1e-6,
                "rope u32 device[{slot}->{pu},{j}]: {a} vs {b}"
            );
        }
    }
    assert!(rope
        .forward_with_positions(&pos_in, &[32, 0, 1, 2])
        .is_err());
}

#[test]
fn gqa_invalid_position_offset_does_not_mutate_kv_cache() {
    let gqa = GroupedQueryAttention::<f32, MoiraiBackend>::new(16, 4, 2, 4, false, true, 1e-6, 7)
        .unwrap();
    let rope = RotaryEmbedding::<f32, MoiraiBackend>::new(32, 4, 10_000.0).unwrap();
    let mut cache = KvCache::new();
    let x2 = Var::new(Tensor::zeros([1, 2, 16]).unwrap(), false).unwrap();
    let _ = gqa
        .forward_with_rope_and_cache(&x2, &rope, 0, Some(&mut cache))
        .unwrap();
    assert_eq!(cache.seq_len(), 2);

    // Wrong offset on single-token decode must fail WITHOUT appending to cache.
    let x1 = Var::new(Tensor::zeros([1, 1, 16]).unwrap(), false).unwrap();
    assert!(gqa
        .forward_with_rope_and_cache(&x1, &rope, 5, Some(&mut cache))
        .is_err());
    assert_eq!(cache.seq_len(), 2);

    // Wrong offset on chunked prefill must fail WITHOUT appending to cache.
    assert!(gqa
        .forward_with_rope_and_cache(&x2, &rope, 0, Some(&mut cache))
        .is_err());
    assert_eq!(cache.seq_len(), 2);
}

#[test]
fn kv_cache_all_sealed_blocks_selected_stacked_scores_and_reset() {
    let cpu = MoiraiBackend::new();
    let full = KvCache::<f32, MoiraiBackend>::new();
    assert!(full.all_sealed_blocks_selected());

    let swa = KvCache::<f32, MoiraiBackend>::with_policy(KvCachePolicy::SlidingWindow {
        window_size: 128,
        num_sink_tokens: 4,
        rope_mode: SinkRopeMode::Absolute,
    });
    assert!(swa.all_sealed_blocks_selected());

    let mut sparse = KvCache::<f32, MoiraiBackend>::with_policy(KvCachePolicy::BlockSparse {
        top_k_blocks: 1,
        num_sink_blocks: 1,
        num_recent_blocks: 1,
    });
    assert!(sparse.all_sealed_blocks_selected());

    let batch = 1usize;
    let n_kv = 2usize;
    let n_rep = 2usize;
    let d_head = 4usize;
    let total = 4 * 64 + 10;
    let k_data: Vec<f32> = (0..(batch * n_kv * total * d_head))
        .map(|i| ((i as f32) * 0.05).sin())
        .collect();
    let v_data: Vec<f32> = (0..(batch * n_kv * total * d_head))
        .map(|i| ((i as f32) * 0.07).cos())
        .collect();
    let k_t = Tensor::from_slice_on([batch, n_kv, total, d_head], &k_data, &cpu).unwrap();
    let v_t = Tensor::from_slice_on([batch, n_kv, total, d_head], &v_data, &cpu).unwrap();
    sparse.append_into_tiers(&k_t, &v_t).unwrap();
    assert_eq!(sparse.num_sealed_blocks(), 4);
    assert!(!sparse.all_sealed_blocks_selected());
    assert_eq!(sparse.seq_len(), total);
    assert_eq!(
        sparse.k.as_ref().unwrap().shape(),
        &[batch, n_kv, 4 * 64, d_head]
    );
    assert_eq!(
        sparse.v.as_ref().unwrap().shape(),
        &[batch, n_kv, 4 * 64, d_head]
    );

    // Verify stacked Quest scoring matches unstacked `score_blocks_quest_host` exactly.
    let q_data: Vec<f32> = (0..(batch * n_kv * n_rep * d_head))
        .map(|i| ((i as f32) * 0.19).sin())
        .collect();
    let q_group = Tensor::from_slice_on([batch * n_kv, n_rep, d_head], &q_data, &cpu).unwrap();
    let (selected, scores_stacked) = sparse
        .select_sparse_blocks(&q_group, batch, n_kv, n_rep, d_head, &cpu)
        .unwrap();
    assert_eq!(selected.len(), 3);
    assert_eq!(selected[0], 0);
    assert_eq!(selected[2], 3);

    // Build standalone summaries over the 4 blocks and compare.
    let mut owned_sums = Vec::new();
    for b in 0..4usize {
        let blk = k_t.slice(&[(0, batch), (0, n_kv), (b * 64, (b + 1) * 64), (0, d_head)]);
        let blk_c = blk.to_contiguous_on(&cpu).unwrap();
        owned_sums.push(BlockSummary::from_keys(&blk_c, &cpu).unwrap());
    }
    let refs: Vec<&BlockSummary<f32, MoiraiBackend>> = owned_sums.iter().collect();
    let scores_ref =
        score_blocks_quest_host(&q_group, &refs, batch, n_kv, n_rep, d_head, &cpu).unwrap();
    for (i, (&a, &b)) in scores_stacked.iter().zip(scores_ref.iter()).enumerate() {
        assert!((a - b).abs() < 1e-6, "quest stacked[{i}]: {a} vs {b}");
    }

    // Wrong stacked summary length returns ShapeMismatch.
    let bad = Tensor::from_slice_on(
        [batch, n_kv, 2, d_head],
        &vec![0.0_f32; batch * n_kv * 2 * d_head],
        &cpu,
    )
    .unwrap();
    assert!(score_blocks_quest_stacked_host(
        &q_group, &bad, &bad, 4, batch, n_kv, n_rep, d_head, &cpu
    )
    .is_err());

    sparse.reset();
    assert_eq!(sparse.seq_len(), 0);
    assert_eq!(sparse.total_seen(), 0);
    assert_eq!(sparse.num_sealed_blocks(), 0);
    assert!(sparse.k.is_none());
    assert!(sparse.v.is_none());
}

#[test]
fn kv_cache_sliding_window_absolute_syncs_committed_tier() {
    let d_model = 16usize;
    let gqa =
        GroupedQueryAttention::<f32, MoiraiBackend>::new(d_model, 4, 2, 4, false, true, 1e-6, 99)
            .unwrap();
    let rope = RotaryEmbedding::<f32, MoiraiBackend>::new(256, 4, 10_000.0).unwrap();

    for &(window_size, num_sink_tokens, total_len) in &[
        (128usize, 4usize, 200usize),
        (24, 4, 40),
        (64, 0, 129),
        (0, 4, 12),
    ] {
        let x_data: Vec<f32> = (0..(total_len * d_model))
            .map(|i| ((i as f32) * 0.03 + 0.1).sin())
            .collect();
        let mut cache = KvCache::with_policy(KvCachePolicy::SlidingWindow {
            window_size,
            num_sink_tokens,
            rope_mode: SinkRopeMode::Absolute,
        });
        let prefill = total_len - 3;
        let x_pre = Var::new(
            Tensor::from_slice([1, prefill, d_model], &x_data[..prefill * d_model]).unwrap(),
            false,
        )
        .unwrap();
        let _ = gqa
            .forward_with_rope_and_cache(&x_pre, &rope, 0, Some(&mut cache))
            .unwrap();
        for pos in prefill..total_len {
            let tok = Var::new(
                Tensor::from_slice([1, 1, d_model], &x_data[pos * d_model..(pos + 1) * d_model])
                    .unwrap(),
                false,
            )
            .unwrap();
            let out = gqa
                .forward_with_rope_and_cache(&tok, &rope, pos, Some(&mut cache))
                .unwrap();
            assert!(out.tensor.as_slice().iter().all(|v| v.is_finite()));
        }
        cache.reset();
        assert_eq!(cache.seq_len(), 0);
        assert!(cache.k.is_none());
        assert!(cache.v.is_none());
    }
}

#[test]
fn kv_cache_multi_append_sink_full_prefill_quest_guards_and_empty_selection() {
    let cpu = MoiraiBackend::new();

    // 1. Multi-append sink fill spanning num_sink_tokens (2 + 3 with sink=4).
    let mut swa = KvCache::<f32, MoiraiBackend>::with_policy(KvCachePolicy::SlidingWindow {
        window_size: 128,
        num_sink_tokens: 4,
        rope_mode: SinkRopeMode::Absolute,
    });
    let a2 = Tensor::zeros_on([1, 2, 2, 4], &cpu).unwrap();
    let a3 = Tensor::zeros_on([1, 2, 3, 4], &cpu).unwrap();
    swa.append_into_tiers(&a2, &a2).unwrap();
    assert_eq!(swa.k.as_ref().unwrap().shape()[2], 2);
    assert_eq!(swa.seq_len(), 2);
    swa.append_into_tiers(&a3, &a3).unwrap();
    assert_eq!(swa.k.as_ref().unwrap().shape()[2], 4);
    assert_eq!(swa.seq_len(), 5);
    assert_eq!(swa.total_seen(), 5);

    // 2. Full multi-block prefill (seq_q = 150 -> 2 sealed blocks = 128, tail = 22).
    let mut full = KvCache::<f32, MoiraiBackend>::new();
    let k150 = Tensor::zeros_on([1, 2, 150, 4], &cpu).unwrap();
    full.append_into_tiers(&k150, &k150).unwrap();
    assert_eq!(full.num_sealed_blocks(), 2);
    assert_eq!(full.k.as_ref().unwrap().shape()[2], 128);
    assert_eq!(full.seq_len(), 150);

    // 3. score_blocks_quest_stacked_host zero-dim return & non-contiguous rejection.
    let q_zero = Tensor::<f32, _>::zeros_on([0, 2, 4], &cpu).unwrap();
    let k_zero = Tensor::<f32, _>::zeros_on([0, 2, 4], &cpu).unwrap();
    let z_scores =
        score_blocks_quest_stacked_host(&q_zero, &k_zero, &k_zero, 2, 0, 1, 2, 4, &cpu).unwrap();
    assert_eq!(z_scores, vec![0.0_f64; 2]);

    let q_nc = Tensor::from_slice_on([2, 4], &[1.0_f32; 8], &cpu)
        .unwrap()
        .permute(&[1, 0]);
    let k_c = Tensor::zeros_on([1, 1, 2, 4], &cpu).unwrap();
    assert!(
        score_blocks_quest_stacked_host(&q_nc, &k_c, &k_c, 2, 1, 1, 2, 4, &cpu).is_err(),
        "non-contiguous q_group must be rejected without panicking"
    );

    // 4. BlockSparse with selected.is_empty() (top_k=0, sink=0, recent=0):
    //    succeeds when tail is Some, fails cleanly when tail is None.
    let d_model = 16usize;
    let gqa =
        GroupedQueryAttention::<f32, MoiraiBackend>::new(d_model, 4, 2, 4, false, true, 1e-6, 77)
            .unwrap();
    let rope = RotaryEmbedding::<f32, MoiraiBackend>::new(256, 4, 10_000.0).unwrap();
    let policy = KvCachePolicy::BlockSparse {
        top_k_blocks: 0,
        num_sink_blocks: 0,
        num_recent_blocks: 0,
    };
    let mut sp_tail = KvCache::with_policy(policy);
    let xp = Var::new(Tensor::zeros([1, 64, d_model]).unwrap(), false).unwrap();
    let _ = gqa
        .forward_with_rope_and_cache(&xp, &rope, 0, Some(&mut sp_tail))
        .unwrap();
    let x1 = Var::new(Tensor::zeros([1, 1, d_model]).unwrap(), false).unwrap();
    let out_tail = gqa
        .forward_with_rope_and_cache(&x1, &rope, 64, Some(&mut sp_tail))
        .unwrap();
    assert!(out_tail.tensor.as_slice().iter().all(|v| v.is_finite()));

    let mut sp_empty = KvCache::with_policy(policy);
    let xp63 = Var::new(Tensor::zeros([1, 63, d_model]).unwrap(), false).unwrap();
    let _ = gqa
        .forward_with_rope_and_cache(&xp63, &rope, 0, Some(&mut sp_empty))
        .unwrap();
    // Token 63 seals block 0 and leaves tail = None -> selected is empty and tail is empty.
    assert!(gqa
        .forward_with_rope_and_cache(&x1, &rope, 63, Some(&mut sp_empty))
        .is_err());
}

#[test]
fn gqa_fresh_prefill_150_matches_no_cache_across_policies() {
    let d_model = 16usize;
    let gqa =
        GroupedQueryAttention::<f32, MoiraiBackend>::new(d_model, 4, 2, 4, false, true, 1e-6, 91)
            .unwrap();
    let rope = RotaryEmbedding::<f32, MoiraiBackend>::new(256, 4, 10_000.0).unwrap();

    for &seq_q in &[40usize, 128, 150] {
        let x_data: Vec<f32> = (0..(2 * seq_q * d_model))
            .map(|i| (((i * 13 + 5) % 37) as f32 - 18.0) * 0.03)
            .collect();
        let x_pre = Var::new(
            Tensor::from_slice([2, seq_q, d_model], &x_data).unwrap(),
            false,
        )
        .unwrap();

        // Uncached causal prefill reference.
        let y_ref = gqa
            .forward_with_rope_and_cache(&x_pre, &rope, 0, None)
            .unwrap();

        for &(label, policy) in &[
            ("full", KvCachePolicy::Full),
            (
                "sparse",
                KvCachePolicy::BlockSparse {
                    top_k_blocks: 1,
                    num_sink_blocks: 0,
                    num_recent_blocks: 1,
                },
            ),
            (
                "swa_abs_w128_s4",
                KvCachePolicy::SlidingWindow {
                    window_size: 128,
                    num_sink_tokens: 4,
                    rope_mode: SinkRopeMode::Absolute,
                },
            ),
        ] {
            let mut cache = KvCache::with_policy(policy);
            let y_pre = gqa
                .forward_with_rope_and_cache(&x_pre, &rope, 0, Some(&mut cache))
                .unwrap();
            assert_eq!(cache.total_seen(), seq_q, "{label}_s{seq_q} total_seen");
            if seq_q == 128
                && matches!(
                    policy,
                    KvCachePolicy::Full | KvCachePolicy::BlockSparse { .. }
                )
            {
                let vk = cache
                    .v
                    .as_ref()
                    .expect("sealed v must be present for seq_q=128");
                assert!(
                    vk.is_contiguous() && vk.layout().offset() == 0,
                    "{label}_s{seq_q} cache.v must be contiguous zero-offset after exact-multiple seal"
                );
            }
            for (i, (&a, &b)) in y_pre
                .tensor
                .as_slice()
                .iter()
                .zip(y_ref.tensor.as_slice().iter())
                .enumerate()
            {
                assert!(
                    (a - b).abs() < 1e-5,
                    "{label}_s{seq_q} prefill[{i}]: {a} vs {b}"
                );
            }
        }
    }
}

#[test]
fn kv_cache_clone_mid_tail_diverges_across_seal_64_and_multi_token_tail_append_parity() {
    let cpu = MoiraiBackend::new();
    let batch = 1usize;
    let d_model = 16usize;
    let n_heads = 4usize;
    let n_kv = 2usize;
    let d_head = 4usize;
    let empty_kv = Tensor::<f32, MoiraiBackend>::zeros_on([batch, n_kv, 0, d_head], &cpu).unwrap();
    let gqa = GroupedQueryAttention::<f32, MoiraiBackend>::new(
        d_model, n_heads, n_kv, d_head, false, true, 1e-6, 123,
    )
    .unwrap();
    let rope = RotaryEmbedding::<f32, MoiraiBackend>::new(256, d_head, 10_000.0).unwrap();
    let _ng = coeus_autograd::no_grad_guard();

    // 1. KvCache::clone() mid-tail (`tail_len = 17`), then decode DIFFERENT tokens on
    //    both the original and clone past the 64-token seal boundary (`63 -> 64 -> 65`).
    let total = 70usize;
    let prefix_data: Vec<f32> = (0..(17 * d_model))
        .map(|i| ((i as f32) * 0.037).sin() * 0.25)
        .collect();
    let branch_a: Vec<f32> = (0..((total - 17) * d_model))
        .map(|i| ((i as f32) * 0.051 + 0.3).cos() * 0.25)
        .collect();
    let branch_b: Vec<f32> = (0..((total - 17) * d_model))
        .map(|i| ((i as f32) * 0.089 - 1.1).sin() * 0.3)
        .collect();

    for &(label, policy) in &[
        ("full", KvCachePolicy::Full),
        (
            "sparse",
            KvCachePolicy::BlockSparse {
                top_k_blocks: 1,
                num_sink_blocks: 0,
                num_recent_blocks: 1,
            },
        ),
        (
            "swa_128",
            KvCachePolicy::SlidingWindow {
                window_size: 128,
                num_sink_tokens: 4,
                rope_mode: SinkRopeMode::Absolute,
            },
        ),
    ] {
        let mut cache_a = KvCache::with_policy(policy);
        for t in 0..17 {
            let xt = Var::new(
                Tensor::from_slice_on(
                    [batch, 1, d_model],
                    &prefix_data[t * d_model..(t + 1) * d_model],
                    &cpu,
                )
                .unwrap(),
                false,
            )
            .unwrap();
            let _ = gqa
                .forward_with_rope_and_cache(&xt, &rope, t, Some(&mut cache_a))
                .unwrap();
        }
        let mut cache_b = cache_a.clone();
        let (mat_a0, _) = cache_a.clone().append(&empty_kv, &empty_kv).unwrap();
        let (mat_b0, _) = cache_b.clone().append(&empty_kv, &empty_kv).unwrap();
        assert_eq!(mat_a0.as_slice(), mat_b0.as_slice());

        let mut full_a = prefix_data.clone();
        full_a.extend_from_slice(&branch_a);
        let mut full_b = prefix_data.clone();
        full_b.extend_from_slice(&branch_b);
        let ref_a = gqa
            .forward_with_rope_and_cache(
                &Var::new(
                    Tensor::from_slice_on([batch, total, d_model], &full_a, &cpu).unwrap(),
                    false,
                )
                .unwrap(),
                &rope,
                0,
                None,
            )
            .unwrap();
        let ref_b = gqa
            .forward_with_rope_and_cache(
                &Var::new(
                    Tensor::from_slice_on([batch, total, d_model], &full_b, &cpu).unwrap(),
                    false,
                )
                .unwrap(),
                &rope,
                0,
                None,
            )
            .unwrap();

        for step in 17..total {
            let off = (step - 17) * d_model;
            let xa = Var::new(
                Tensor::from_slice_on([batch, 1, d_model], &branch_a[off..off + d_model], &cpu)
                    .unwrap(),
                false,
            )
            .unwrap();
            let xb = Var::new(
                Tensor::from_slice_on([batch, 1, d_model], &branch_b[off..off + d_model], &cpu)
                    .unwrap(),
                false,
            )
            .unwrap();
            let ya = gqa
                .forward_with_rope_and_cache(&xa, &rope, step, Some(&mut cache_a))
                .unwrap();
            let yb = gqa
                .forward_with_rope_and_cache(&xb, &rope, step, Some(&mut cache_b))
                .unwrap();
            if matches!(step, 62 | 63 | 64 | 65 | 69) {
                let ra = &ref_a.tensor.as_slice()[step * d_model..(step + 1) * d_model];
                let rb = &ref_b.tensor.as_slice()[step * d_model..(step + 1) * d_model];
                for (i, (&g, &w)) in ya.tensor.as_slice().iter().zip(ra.iter()).enumerate() {
                    assert!(
                        (g - w).abs() < 1e-4,
                        "{label} branch_a step={step}[{i}]: {g} vs {w}"
                    );
                }
                for (i, (&g, &w)) in yb.tensor.as_slice().iter().zip(rb.iter()).enumerate() {
                    assert!(
                        (g - w).abs() < 1e-4,
                        "{label} branch_b step={step}[{i}]: {g} vs {w}"
                    );
                }
            }
        }
        let (ma, _) = cache_a.clone().append(&empty_kv, &empty_kv).unwrap();
        let (mb, _) = cache_b.clone().append(&empty_kv, &empty_kv).unwrap();
        assert_ne!(
            ma.as_slice(),
            mb.as_slice(),
            "{label}: cloned caches must remain isolated"
        );
    }

    // 2. Multi-token chunk (`seq_q > 1`) appended onto a partially filled fixed-capacity tail:
    //    (a) tail=10 + seq_q=5 -> 15
    //    (b) tail=50 + seq_q=20 -> seal 64 + tail=6
    //    (c) tail=50 + seq_q=14 -> seal 64 + tail=0, followed by seq_q=1
    for &(init_tail, chunk_len) in &[(10usize, 5usize), (50, 20), (50, 14)] {
        let tot = init_tail + chunk_len + 1;
        let x_all_data: Vec<f32> = (0..(tot * d_model))
            .map(|i| ((i as f32) * 0.043).sin() * 0.25)
            .collect();
        let x_all = Tensor::from_slice_on([batch, tot, d_model], &x_all_data, &cpu).unwrap();
        let y_ref = gqa
            .forward_with_rope_and_cache(&Var::new(x_all.clone(), false).unwrap(), &rope, 0, None)
            .unwrap();

        for &(label, policy) in &[
            ("full", KvCachePolicy::Full),
            (
                "sparse",
                KvCachePolicy::BlockSparse {
                    top_k_blocks: 1,
                    num_sink_blocks: 0,
                    num_recent_blocks: 1,
                },
            ),
            (
                "swa_128",
                KvCachePolicy::SlidingWindow {
                    window_size: 128,
                    num_sink_tokens: 4,
                    rope_mode: SinkRopeMode::Absolute,
                },
            ),
        ] {
            let mut cache = KvCache::with_policy(policy);
            for t in 0..init_tail {
                let xt = Var::new(
                    x_all
                        .slice(&[(0, batch), (t, t + 1), (0, d_model)])
                        .to_contiguous_on(&cpu)
                        .unwrap(),
                    false,
                )
                .unwrap();
                let _ = gqa
                    .forward_with_rope_and_cache(&xt, &rope, t, Some(&mut cache))
                    .unwrap();
            }
            let x_chunk = Var::new(
                x_all
                    .slice(&[(0, batch), (init_tail, init_tail + chunk_len), (0, d_model)])
                    .to_contiguous_on(&cpu)
                    .unwrap(),
                false,
            )
            .unwrap();
            let y_chunk = gqa
                .forward_with_rope_and_cache(&x_chunk, &rope, init_tail, Some(&mut cache))
                .unwrap();
            let ref_chunk =
                &y_ref.tensor.as_slice()[init_tail * d_model..(init_tail + chunk_len) * d_model];
            for (i, (&g, &w)) in y_chunk
                .tensor
                .as_slice()
                .iter()
                .zip(ref_chunk.iter())
                .enumerate()
            {
                assert!(
                    (g - w).abs() < 1e-4,
                    "{label} init={init_tail} chunk={chunk_len}[{i}]: {g} vs {w}"
                );
            }
            assert_eq!(cache.total_seen(), init_tail + chunk_len);
            let (mat_k, mat_v) = cache.clone().append(&empty_kv, &empty_kv).unwrap();
            assert_eq!(mat_k.shape()[2], init_tail + chunk_len);
            assert_eq!(mat_v.shape()[2], init_tail + chunk_len);

            // Follow-up single-token decode after chunked append/seal.
            let pos = init_tail + chunk_len;
            let x_last = Var::new(
                x_all
                    .slice(&[(0, batch), (pos, pos + 1), (0, d_model)])
                    .to_contiguous_on(&cpu)
                    .unwrap(),
                false,
            )
            .unwrap();
            let y_last = gqa
                .forward_with_rope_and_cache(&x_last, &rope, pos, Some(&mut cache))
                .unwrap();
            let ref_last = &y_ref.tensor.as_slice()[pos * d_model..(pos + 1) * d_model];
            for (i, (&g, &w)) in y_last
                .tensor
                .as_slice()
                .iter()
                .zip(ref_last.iter())
                .enumerate()
            {
                assert!(
                    (g - w).abs() < 1e-4,
                    "{label} init={init_tail} chunk={chunk_len} follow[{i}]: {g} vs {w}"
                );
            }
        }
    }
}

#[test]
fn kv_cache_sliding_window_32_vs_64_vs_128_eviction_boundary_decode_and_materialize() {
    let cpu = MoiraiBackend::new();
    let batch = 1usize;
    let d_model = 16usize;
    let n_heads = 4usize;
    let n_kv = 2usize;
    let d_head = 4usize;
    let empty_kv = Tensor::<f32, MoiraiBackend>::zeros_on([batch, n_kv, 0, d_head], &cpu).unwrap();
    let gqa = GroupedQueryAttention::<f32, MoiraiBackend>::new(
        d_model, n_heads, n_kv, d_head, false, true, 1e-6, 321,
    )
    .unwrap();
    let rope = RotaryEmbedding::<f32, MoiraiBackend>::new(512, d_head, 10_000.0).unwrap();
    let _ng = coeus_autograd::no_grad_guard();

    for &(window_size, num_sink_tokens, total) in &[
        (32usize, 0usize, 75usize),
        (32, 4, 75),
        (64, 0, 140),
        (64, 4, 140),
        (128, 0, 210),
        (128, 4, 210),
    ] {
        let x_data: Vec<f32> = (0..(total * d_model))
            .map(|i| ((i as f32) * 0.027).sin() * 0.25)
            .collect();
        let x_all = Tensor::from_slice_on([batch, total, d_model], &x_data, &cpu).unwrap();

        let mut cache_dec = KvCache::with_policy(KvCachePolicy::SlidingWindow {
            window_size,
            num_sink_tokens,
            rope_mode: SinkRopeMode::Absolute,
        });
        let mut cache_bulk = KvCache::with_policy(KvCachePolicy::SlidingWindow {
            window_size,
            num_sink_tokens,
            rope_mode: SinkRopeMode::Absolute,
        });

        for t in 0..total {
            let xt = Var::new(
                x_all
                    .slice(&[(0, batch), (t, t + 1), (0, d_model)])
                    .to_contiguous_on(&cpu)
                    .unwrap(),
                false,
            )
            .unwrap();
            let out = gqa
                .forward_with_rope_and_cache(&xt, &rope, t, Some(&mut cache_dec))
                .unwrap();
            assert!(out.tensor.as_slice().iter().all(|v| v.is_finite()));
            if window_size < 64 {
                assert_eq!(cache_dec.num_sealed_blocks(), 0);
                assert!(cache_dec.seq_len() <= num_sink_tokens + window_size);
            } else {
                assert!(cache_dec.seq_len() <= num_sink_tokens + window_size + 64);
            }
        }
        let _ = gqa
            .forward_with_rope_and_cache(
                &Var::new(x_all, false).unwrap(),
                &rope,
                0,
                Some(&mut cache_bulk),
            )
            .unwrap();
        let (mk_dec, mv_dec) = cache_dec.append(&empty_kv, &empty_kv).unwrap();
        let (mk_bulk, mv_bulk) = cache_bulk.append(&empty_kv, &empty_kv).unwrap();
        assert_eq!(
            mk_dec.shape(),
            mk_bulk.shape(),
            "w={window_size},s={num_sink_tokens}"
        );
        for (i, (&a, &b)) in mk_dec
            .as_slice()
            .iter()
            .zip(mk_bulk.as_slice().iter())
            .enumerate()
        {
            assert!(
                (a - b).abs() < 1e-5,
                "w={window_size},s={num_sink_tokens} K[{i}]: {a} vs {b}"
            );
        }
        for (i, (&a, &b)) in mv_dec
            .as_slice()
            .iter()
            .zip(mv_bulk.as_slice().iter())
            .enumerate()
        {
            assert!(
                (a - b).abs() < 1e-5,
                "w={window_size},s={num_sink_tokens} V[{i}]: {a} vs {b}"
            );
        }
    }
}
