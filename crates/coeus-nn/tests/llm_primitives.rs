#![expect(
    clippy::unwrap_used,
    reason = "test assertions surface failures immediately by design"
)]

use coeus_autograd::{gradcheck, CausalMask, Var};
use coeus_core::MoiraiBackend;
use coeus_nn::{
    Embedding, GroupedQueryAttention, KvCache, Linear, LoraLinear, Module, MultiHeadAttention,
    RMSNorm, RotaryEmbedding, SwiGlu, TransformerDecoderLayer,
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
