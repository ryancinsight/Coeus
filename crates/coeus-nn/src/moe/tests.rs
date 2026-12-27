use super::*;
use crate::linear::Linear;
use coeus_autograd::{no_grad_guard, Var};
use coeus_core::MoiraiBackend;
use coeus_tensor::Tensor;

#[test]
fn sparse_moe_train_and_inference_parity_and_grads() {
    let backend = MoiraiBackend::new();
    let cfg = MoeConfig::with_shared_expert(4, 2, 24, 16);
    let moe = SparseMoe::<f32, MoiraiBackend>::new(16, cfg, 99).expect("moe");
    let stats = moe.memory_stats();
    assert!(stats.active_param_ratio < 0.75, "stats={stats:?}");

    let x_vals: Vec<f32> = (0..2 * 4 * 16)
        .map(|i| ((i % 11) as f32 - 5.0) * 0.1)
        .collect();
    let x = Var::new(
        Tensor::from_slice_on([2, 4, 16], &x_vals, &backend).expect("x"),
        true,
    )
    .expect("var");
    let train_out = moe.forward_with_aux(&x).expect("train forward");
    assert_eq!(train_out.output.tensor.shape(), &[2, 4, 16]);
    assert!(train_out
        .output
        .tensor
        .as_slice()
        .iter()
        .all(|v| v.is_finite()));

    let m = coeus_autograd::mean(&train_out.output).expect("mean");
    let loss = coeus_autograd::add(&m, &train_out.z_loss).expect("add z");
    let loss = coeus_autograd::add(&loss, &train_out.balance_loss).expect("add b");
    loss.backward().expect("backward");
    let gw = moe.router.gate.weight.grad().expect("router grad");
    assert!(gw.as_slice().iter().all(|v| v.is_finite()));
    assert!(gw.as_slice().iter().any(|v| v.abs() > 1e-9));

    let _ng = no_grad_guard();
    let x_ng = Var::new(
        Tensor::from_slice_on([2, 4, 16], &x_vals, &backend).expect("x_ng"),
        false,
    )
    .expect("var");
    let inf_out = moe.forward_with_aux(&x_ng).expect("inf forward");
    let max_diff = train_out
        .output
        .tensor
        .as_slice()
        .iter()
        .zip(inf_out.output.tensor.as_slice().iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < 1e-5,
        "sparse MoE inference must match autograd dispatch, max_diff={max_diff}"
    );
}

#[test]
fn rezero_upcycle_matches_dense_swiglu_at_step_zero() {
    let backend = MoiraiBackend::new();
    let gate = Linear::<f32, MoiraiBackend>::with_seed(16, 32, false, 1).expect("g");
    let up = Linear::<f32, MoiraiBackend>::with_seed(16, 32, false, 2).expect("u");
    let down = Linear::<f32, MoiraiBackend>::with_seed(32, 16, false, 3).expect("d");
    let dense = SwiGluExpert::from_parts(gate.clone(), up.clone(), down.clone());

    let cfg = MoeConfig::with_shared_expert(4, 2, 32, 16);
    let moe =
        SparseMoe::from_dense_swiglu(&gate, &up, &down, cfg, MoeUpcycleStrategy::ReZeroShared, 7)
            .expect("upcycle");

    let x_vals: Vec<f32> = (0..5 * 16).map(|i| ((i % 7) as f32 - 3.0) * 0.2).collect();
    let x = Var::new(
        Tensor::from_slice_on([1, 5, 16], &x_vals, &backend).expect("x"),
        false,
    )
    .expect("v");
    let dense_y = dense.forward(&x).expect("dense");
    let moe_y = moe.forward_with_aux(&x).expect("moe");
    let max_diff = dense_y
        .tensor
        .as_slice()
        .iter()
        .zip(moe_y.output.tensor.as_slice().iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < 1e-6,
        "ReZeroShared MoE upcycle must match dense SwiGLU at step 0, max_diff={max_diff}"
    );
}

#[test]
fn routed_only_moe_and_multi_shared_rezero_edge_cases() {
    let backend = MoiraiBackend::new();
    // 1. Routed-only MoE (num_shared_experts == 0): autograd vs no_grad parity & grads.
    let cfg = MoeConfig {
        num_shared_experts: 0,
        num_routed_experts: 4,
        top_k_experts: 2,
        shared_intermediate_size: 0,
        expert_intermediate_size: 16,
        routed_scale_init: 1.0,
        router: crate::routing::RouterConfig::new(4, 2),
    };
    let moe = SparseMoe::<f32, MoiraiBackend>::new(16, cfg, 77).expect("routed-only moe");
    let x_vals: Vec<f32> = (0..6 * 16).map(|i| ((i % 9) as f32 - 4.0) * 0.15).collect();
    let x = Var::new(
        Tensor::from_slice_on([2, 3, 16], &x_vals, &backend).expect("x"),
        true,
    )
    .expect("v");
    let train_out = moe.forward_with_aux(&x).expect("train");
    let loss = coeus_autograd::mean(&train_out.output).expect("mean");
    loss.backward().expect("backward");
    assert!(moe
        .router
        .gate
        .weight
        .grad()
        .expect("grad")
        .as_slice()
        .iter()
        .all(|v| v.is_finite()));

    let _ng = no_grad_guard();
    let x_ng = Var::new(
        Tensor::from_slice_on([2, 3, 16], &x_vals, &backend).expect("x_ng"),
        false,
    )
    .expect("v");
    let inf_out = moe.forward_with_aux(&x_ng).expect("inf");
    let diff = train_out
        .output
        .tensor
        .as_slice()
        .iter()
        .zip(inf_out.output.tensor.as_slice().iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(diff < 1e-5, "routed-only MoE train/inf diff={diff}");

    // 2. ReZeroShared with num_shared_experts == 2 still preserves exact step-0 dense parity.
    let gate = Linear::<f32, MoiraiBackend>::with_seed(16, 32, false, 10).expect("g");
    let up = Linear::<f32, MoiraiBackend>::with_seed(16, 32, false, 11).expect("u");
    let down = Linear::<f32, MoiraiBackend>::with_seed(32, 16, false, 12).expect("d");
    let dense = SwiGluExpert::from_parts(gate.clone(), up.clone(), down.clone());
    let mut cfg2 = MoeConfig::with_shared_expert(4, 2, 32, 16);
    cfg2.num_shared_experts = 2;
    let moe2 =
        SparseMoe::from_dense_swiglu(&gate, &up, &down, cfg2, MoeUpcycleStrategy::ReZeroShared, 9)
            .expect("upcycle 2 shared");
    let y_dense = dense.forward(&x_ng).expect("dense");
    let y_moe2 = moe2.forward_with_aux(&x_ng).expect("moe2");
    let diff2 = y_dense
        .tensor
        .as_slice()
        .iter()
        .zip(y_moe2.output.tensor.as_slice().iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        diff2 < 1e-6,
        "ReZeroShared with 2 shared experts must preserve step-0 parity, diff={diff2}"
    );
}

#[test]
fn clustered_split_upcycle_and_moh_gqa_geometry_init() {
    let backend = MoiraiBackend::new();
    let d_model = 16usize;
    let src_inter = 32usize;
    let gate = Linear::<f32, MoiraiBackend>::with_seed(d_model, src_inter, false, 21).expect("g");
    let up = Linear::<f32, MoiraiBackend>::with_seed(d_model, src_inter, false, 22).expect("u");
    let down = Linear::<f32, MoiraiBackend>::with_seed(src_inter, d_model, false, 23).expect("d");

    let mut cfg = MoeConfig::with_shared_expert(4, 1, 8, 6);
    cfg.router.mlp_hidden = Some(4);
    cfg.router.use_bias = true;
    let moe = SparseMoe::from_dense_swiglu(
        &gate,
        &up,
        &down,
        cfg,
        MoeUpcycleStrategy::ClusteredSplit,
        5,
    )
    .expect("clustered upcycle");
    let x_vals: Vec<f32> = (0..6 * d_model)
        .map(|i| ((i % 9) as f32 - 4.0) * 0.15)
        .collect();
    let x = Var::new(
        Tensor::from_slice_on([2, 3, d_model], &x_vals, &backend).expect("x"),
        true,
    )
    .expect("v");
    let out = moe.forward_with_aux(&x).expect("clustered forward");
    assert_eq!(out.output.tensor.shape(), &[2, 3, d_model]);
    assert!(out.output.tensor.as_slice().iter().all(|v| v.is_finite()));
    let loss = coeus_autograd::mean(&out.output).expect("mean");
    loss.backward().expect("backward");
    assert!(moe.router.gate.weight.grad().is_some());

    // Verify MohHeadGate::from_gqa_weights produces finite weights & energy bias.
    let q_proj = Linear::<f32, MoiraiBackend>::with_seed(d_model, 16, false, 31).expect("q");
    let o_proj = Linear::<f32, MoiraiBackend>::with_seed(16, d_model, false, 32).expect("o");
    let mut moh_cfg = crate::attention::moh::MixtureOfHeadsConfig::kv_grouped(4, 1, 1);
    moh_cfg.router.use_bias = true;
    let moh = crate::attention::moh::MohHeadGate::from_gqa_weights(
        &q_proj, &o_proj, d_model, 4, 4, moh_cfg, 13,
    )
    .expect("moh gqa init");
    assert!(moh.router.gate.bias.is_some());
    let dec = moh.compute_head_weights(&x).expect("moh route");
    assert!(dec
        .head_weights
        .tensor
        .as_slice()
        .iter()
        .all(|v| v.is_finite()));
}
