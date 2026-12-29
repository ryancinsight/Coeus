use super::*;
use crate::attention::gqa::{GroupedQueryAttention, KvCache};
use crate::positional::{RopeScaling, RotaryEmbedding};
use coeus_autograd::no_grad_guard;
use coeus_core::MoiraiBackend;

#[test]
fn moh_forward_backward_and_sparse_shared_kv_decode_match_dense() {
    let backend = MoiraiBackend::new();
    let gqa = GroupedQueryAttention::<f32, MoiraiBackend>::new(32, 8, 4, 8, false, true, 1e-6, 11)
        .expect("gqa");
    let cfg = MixtureOfHeadsConfig::kv_grouped(4, 1, 1);
    let moh = MixtureOfHeadsAttention::from_gqa(gqa, cfg, 23).expect("moh");
    let rope =
        RotaryEmbedding::<f32, MoiraiBackend>::with_scaling(64, 8, 10_000.0, RopeScaling::None)
            .expect("rope");

    let x_vals: Vec<f32> = (0..5 * 32)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.08)
        .collect();
    let x = Var::new(
        Tensor::from_slice_on([1, 5, 32], &x_vals, &backend).expect("x"),
        true,
    )
    .expect("x var");
    let out = moh
        .forward_with_rope_and_cache(&x, &rope, 0, None, None, 1.0)
        .expect("moh forward");
    assert_eq!(out.output.tensor.shape(), &[1, 5, 32]);
    assert!((out.active_head_ratio - 0.5).abs() < 1e-9);
    assert!(out.output.tensor.as_slice().iter().all(|v| v.is_finite()));

    let m = coeus_autograd::mean(&out.output).expect("mean");
    let loss = coeus_autograd::add(&m, &out.z_loss).expect("add z");
    let loss = coeus_autograd::add(&loss, &out.balance_loss).expect("add b");
    loss.backward().expect("backward");
    let gw = moh
        .head_gate
        .router
        .gate
        .weight
        .grad()
        .expect("router grad");
    assert!(gw.as_slice().iter().all(|v| v.is_finite()));
    assert!(gw.as_slice().iter().any(|v| v.abs() > 1e-9));

    let _ng = no_grad_guard();
    let mut cache = KvCache::new();
    let x_pre = Var::new(
        Tensor::from_slice_on([1, 4, 32], &x_vals[..4 * 32], &backend).expect("x_pre"),
        false,
    )
    .expect("v");
    let _ = moh
        .forward_with_rope_and_cache(&x_pre, &rope, 0, Some(&mut cache), None, 1.0)
        .expect("prefill");
    let x_tok = Var::new(
        Tensor::from_slice_on([1, 1, 32], &x_vals[4 * 32..5 * 32], &backend).expect("x_tok"),
        false,
    )
    .expect("v");
    let _ = moh
        .forward_with_rope_and_cache(&x_tok, &rope, 4, Some(&mut cache), None, 1.0)
        .expect("tok0");

    let sparse = moh
        .forward_with_rope_shared_kv(&x_tok, &rope, 4, None, &cache, None, 1.0)
        .expect("sparse shared kv");
    let dec = moh.head_gate.compute_head_weights(&x_tok).expect("dec");
    let dense = moh
        .attn
        .forward_with_rope_shared_kv_batch_row_and_head_weights(
            &x_tok,
            &rope,
            4,
            None,
            &cache,
            None,
            1.0,
            Some(&dec.head_weights),
        )
        .expect("dense shared kv");

    let s_vec = sparse.output.tensor.to_vec().expect("s");
    let d_vec = dense.tensor.to_vec().expect("d");
    let max_diff = s_vec
        .iter()
        .zip(d_vec.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < 1e-5,
        "sparse MoH KV-skipping decode must match dense head-weighted decode, max_diff={max_diff}"
    );
}

#[test]
fn moh_per_query_head_zero_shared_and_swa_policy_parity() {
    use crate::attention::sparse::{KvCachePolicy, SinkRopeMode};

    let backend = MoiraiBackend::new();
    let gqa = GroupedQueryAttention::<f32, MoiraiBackend>::new(32, 8, 4, 8, false, true, 1e-6, 41)
        .expect("gqa");
    // Per-query-head routing with zero shared heads.
    let cfg = MixtureOfHeadsConfig::per_query_head(8, 0, 3);
    let moh = MixtureOfHeadsAttention::from_gqa(gqa, cfg, 53).expect("moh");
    let rope =
        RotaryEmbedding::<f32, MoiraiBackend>::with_scaling(64, 8, 10_000.0, RopeScaling::None)
            .expect("rope");

    let _ng = no_grad_guard();
    // SlidingWindow with lazy eviction (window=4, sink=1, seq=10 -> retained > 5).
    let mut swa_cache = KvCache::with_policy(KvCachePolicy::SlidingWindow {
        window_size: 4,
        num_sink_tokens: 1,
        rope_mode: SinkRopeMode::Absolute,
    });
    let x_pre_vals: Vec<f32> = (0..9 * 32)
        .map(|i| ((i % 19) as f32 - 9.0) * 0.07)
        .collect();
    let x_pre = Var::new(
        Tensor::from_slice_on([1, 9, 32], &x_pre_vals, &backend).expect("x_pre"),
        false,
    )
    .expect("v");
    let _ = moh
        .forward_with_rope_and_cache(&x_pre, &rope, 0, Some(&mut swa_cache), None, 1.0)
        .expect("prefill");
    let x_tok_vals: Vec<f32> = (0..32).map(|i| ((i % 11) as f32 - 5.0) * 0.09).collect();
    let x_tok = Var::new(
        Tensor::from_slice_on([1, 1, 32], &x_tok_vals, &backend).expect("x_tok"),
        false,
    )
    .expect("v");
    let _ = moh
        .forward_with_rope_and_cache(&x_tok, &rope, 9, Some(&mut swa_cache), None, 1.0)
        .expect("tok");

    let moh_swa = moh
        .forward_with_rope_shared_kv(&x_tok, &rope, 9, None, &swa_cache, None, 1.0)
        .expect("moh swa shared kv");
    let dec = moh.head_gate.compute_head_weights(&x_tok).expect("dec");
    let ref_swa = moh
        .attn
        .forward_with_rope_shared_kv_batch_row_and_head_weights(
            &x_tok,
            &rope,
            9,
            None,
            &swa_cache,
            None,
            1.0,
            Some(&dec.head_weights),
        )
        .expect("ref swa shared kv");

    let a = moh_swa.output.tensor.to_vec().expect("a");
    let b = ref_swa.tensor.to_vec().expect("b");
    let max_diff = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < 1e-5,
        "MoH Shared-KV must respect SlidingWindow masking instead of bypassing via Full fast path, max_diff={max_diff}"
    );
}

#[test]
fn moh_soft_to_sparse_alpha_zero_preserves_exact_dense_head_weights() {
    let backend = MoiraiBackend::new();
    let mut cfg = MixtureOfHeadsConfig::kv_grouped(4, 1, 1);
    cfg.router.use_bias = true;
    cfg.router.soft_to_sparse_alpha = 0.0;
    let mut gate = MohHeadGate::<f32, MoiraiBackend>::new(16, 8, 4, cfg, 7).expect("gate");
    gate.router.gate.weight =
        Var::new(Tensor::zeros_on([3, 16], &backend).expect("w"), true).expect("w var");
    gate.router.gate.bias =
        Some(Var::new(Tensor::zeros_on([3], &backend).expect("b"), true).expect("b var"));

    let x_vals: Vec<f32> = (0..16).map(|i| (i as f32 - 7.5) * 0.1).collect();
    let x = Var::new(
        Tensor::from_slice_on([1, 1, 16], &x_vals, &backend).expect("x"),
        false,
    )
    .expect("x var");

    let dec0 = gate.compute_head_weights(&x).expect("alpha=0");
    let hw0 = dec0.head_weights.tensor.to_vec().expect("hw0");
    assert_eq!(hw0.len(), 8);
    for (h, &v) in hw0.iter().enumerate() {
        assert!(
            (v - 1.0).abs() < 1e-5,
            "alpha=0.0 head {h} weight expected 1.0, got {v}"
        );
        assert!(
            (dec0.single_token_head_weights[h] - 1.0).abs() < 1e-5,
            "alpha=0.0 single-token head {h} weight expected 1.0, got {}",
            dec0.single_token_head_weights[h]
        );
    }

    gate.router.set_soft_to_sparse_alpha(0.5);
    let dec_half = gate.compute_head_weights(&x).expect("alpha=0.5");
    let hw_half = dec_half.head_weights.tensor.to_vec().expect("hw_half");
    // Shared group 0 stays 1.0; routed slots have total weight 0.5*1 + 0.5*3 = 2.0
    // -> top-1 = (0.5*1 + 0.5/3)*2 = 4/3, unselected = (0.5/3)*2 = 1/3.
    let expected = [
        1.0_f32,
        1.0,
        4.0 / 3.0,
        4.0 / 3.0,
        1.0 / 3.0,
        1.0 / 3.0,
        1.0 / 3.0,
        1.0 / 3.0,
    ];
    for (h, (&got, &exp)) in hw_half.iter().zip(expected.iter()).enumerate() {
        assert!(
            (got - exp).abs() < 1e-5,
            "alpha=0.5 head {h} expected {exp}, got {got}"
        );
        assert!(
            (dec_half.single_token_head_weights[h] - f64::from(exp)).abs() < 1e-5,
            "alpha=0.5 single-token head {h} expected {exp}, got {}",
            dec_half.single_token_head_weights[h]
        );
    }

    gate.router.set_soft_to_sparse_alpha(1.0);
    let dec1 = gate.compute_head_weights(&x).expect("alpha=1.0");
    let hw1 = dec1.head_weights.tensor.to_vec().expect("hw1");
    let exp1 = [1.0_f32, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0];
    for (h, (&got, &exp)) in hw1.iter().zip(exp1.iter()).enumerate() {
        assert!(
            (got - exp).abs() < 1e-5,
            "alpha=1.0 head {h} expected {exp}, got {got}"
        );
        assert!(
            (dec1.single_token_head_weights[h] - f64::from(exp)).abs() < 1e-5,
            "alpha=1.0 single-token head {h} expected {exp}, got {}",
            dec1.single_token_head_weights[h]
        );
    }

    // Per-query-head with shared_slots=0 at alpha=0.0 preserves exact 1.0 per head.
    let mut pq_cfg = MixtureOfHeadsConfig::per_query_head(4, 0, 1);
    pq_cfg.router.use_bias = true;
    pq_cfg.router.soft_to_sparse_alpha = 0.0;
    let mut pq_gate = MohHeadGate::<f32, MoiraiBackend>::new(16, 4, 2, pq_cfg, 13).expect("pq");
    pq_gate.router.gate.weight =
        Var::new(Tensor::zeros_on([4, 16], &backend).expect("w"), true).expect("w var");
    pq_gate.router.gate.bias =
        Some(Var::new(Tensor::zeros_on([4], &backend).expect("b"), true).expect("b var"));
    let dec_pq = pq_gate.compute_head_weights(&x).expect("pq alpha=0");
    let hw_pq = dec_pq.head_weights.tensor.to_vec().expect("hw_pq");
    for (h, &v) in hw_pq.iter().enumerate() {
        assert!(
            (v - 1.0).abs() < 1e-5,
            "per-head shared=0 alpha=0 head {h} expected 1.0, got {v}"
        );
        assert!(
            (dec_pq.single_token_head_weights[h] - 1.0).abs() < 1e-5,
            "per-head shared=0 alpha=0 single-token head {h} expected 1.0, got {}",
            dec_pq.single_token_head_weights[h]
        );
    }

    // Sigmoid score_kind must NOT apply Softmax R/K soft_scale.
    let mut sig_cfg = MixtureOfHeadsConfig::kv_grouped(4, 1, 1);
    sig_cfg.router.score_kind = RouterScoreKind::Sigmoid;
    sig_cfg.router.use_bias = true;
    sig_cfg.router.soft_to_sparse_alpha = 0.0;
    let mut sig_gate = MohHeadGate::<f32, MoiraiBackend>::new(16, 8, 4, sig_cfg, 19).expect("sig");
    sig_gate.router.gate.weight =
        Var::new(Tensor::zeros_on([3, 16], &backend).expect("w"), true).expect("w var");
    sig_gate.router.gate.bias =
        Some(Var::new(Tensor::zeros_on([3], &backend).expect("b"), true).expect("b var"));
    let dec_sig = sig_gate.compute_head_weights(&x).expect("sig alpha=0");
    let hw_sig = dec_sig.head_weights.tensor.to_vec().expect("hw_sig");
    // Shared group 0 = 1.0; routed slots = sigmoid(0) * routed_scale(1.0) = 0.5 (NOT 1.5).
    for (h, &v) in hw_sig.iter().enumerate().take(8).skip(2) {
        assert!(
            (v - 0.5).abs() < 1e-5,
            "sigmoid alpha=0 head {h} expected 0.5, got {v}"
        );
        assert!(
            (dec_sig.single_token_head_weights[h] - 0.5).abs() < 1e-5,
            "sigmoid alpha=0 single-token head {h} expected 0.5, got {}",
            dec_sig.single_token_head_weights[h]
        );
    }

    // ReZero routed_scale=0.0 keeps routed heads strictly zero at alpha=0.0.
    let mut rz_cfg = MixtureOfHeadsConfig::kv_grouped(4, 1, 1);
    rz_cfg.routed_weight_scale = 0.0;
    rz_cfg.router.soft_to_sparse_alpha = 0.0;
    let rz_gate = MohHeadGate::<f32, MoiraiBackend>::new(16, 8, 4, rz_cfg, 23).expect("rz");
    let dec_rz = rz_gate.compute_head_weights(&x).expect("rz alpha=0");
    let hw_rz = dec_rz.head_weights.tensor.to_vec().expect("hw_rz");
    for (h, &v) in hw_rz.iter().enumerate().take(8).skip(2) {
        assert!(
            v.abs() < 1e-6 && dec_rz.single_token_head_weights[h].abs() < 1e-6,
            "routed_scale=0.0 head {h} must stay 0.0"
        );
    }
}

#[test]
fn moh_gqa_geometry_init_preserves_well_conditioned_head_weights() {
    let backend = MoiraiBackend::new();
    let d_model = 128usize;
    let n_heads = 16usize;
    let n_kv_heads = 8usize;
    let d_head = 16usize;
    let gqa = GroupedQueryAttention::<f32, MoiraiBackend>::new(
        d_model, n_heads, n_kv_heads, d_head, false, true, 1e-6, 31,
    )
    .expect("gqa");
    let x_vals: Vec<f32> = (0..d_model)
        .map(|i| (((i * 37 + 13) % 97) as f32 - 48.0) * 0.05)
        .collect();
    let x = Var::new(
        Tensor::from_slice_on([1, 1, d_model], &x_vals, &backend).expect("x"),
        false,
    )
    .expect("x var");

    for mlp_hidden in [None, Some(64)] {
        let mut cfg = MixtureOfHeadsConfig::kv_grouped(n_kv_heads, 4, 3);
        cfg.router.use_bias = true;
        cfg.router.mlp_hidden = mlp_hidden;
        cfg.router.soft_to_sparse_alpha = 0.0;
        let gate = MohHeadGate::<f32, MoiraiBackend>::from_gqa_weights(
            &gqa.q_proj,
            &gqa.o_proj,
            d_model,
            n_heads,
            n_kv_heads,
            cfg,
            71,
        )
        .expect("from_gqa_weights");
        let dec = gate.compute_head_weights(&x).expect("compute_head_weights");
        let hw = dec.head_weights.tensor.to_vec().expect("hw");
        assert_eq!(hw.len(), n_heads);
        let routed = &hw[8..16];
        let min_w = routed.iter().copied().fold(f32::INFINITY, f32::min);
        let max_w = routed.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(
            min_w > 0.0 && max_w.is_finite(),
            "mlp_hidden={mlp_hidden:?}: non-positive or non-finite routed weight min={min_w} max={max_w}"
        );
        let ratio = max_w / min_w;
        assert!(
            ratio < 1.5,
            "mlp_hidden={mlp_hidden:?}: step-0 MoH routed weight ratio {ratio:.4} >= 1.5 (min={min_w:.4}, max={max_w:.4}, routed={routed:?})"
        );
    }
}
