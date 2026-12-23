#![expect(
    clippy::unwrap_used,
    reason = "test assertions surface failures immediately by design"
)]

use coeus_autograd::{
    checkpoint, checkpoint_with_params, distillation_kl_loss_dense,
    distillation_kl_loss_sparse_topk, gradcheck, masked_cross_entropy_loss, DivergenceKind, Var,
};
use coeus_core::MoiraiBackend;
use coeus_tensor::Tensor;

fn assert_close_f64(actual: &[f64], expected: &[f64], tol: f64, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - e).abs() <= tol,
            "{label}[{i}]: actual={a}, expected={e}, diff={}, tol={tol}",
            (a - e).abs()
        );
    }
}

#[test]
fn checkpoint_matches_uncheckpointed_input_and_param_grads_f64() {
    let x_data = [0.5_f64, -1.2, 0.3, 0.8, -0.4, 1.1];
    let w_data = [0.2_f64, -0.5, 0.7, 0.1, 0.4, -0.3];

    // Uncheckpointed reference.
    let x_ref =
        Var::<f64, MoiraiBackend>::new(Tensor::from_slice([2, 3], &x_data).unwrap(), true).unwrap();
    let w_ref =
        Var::<f64, MoiraiBackend>::new(Tensor::from_slice([3, 2], &w_data).unwrap(), true).unwrap();
    let y_ref = coeus_autograd::relu(&coeus_autograd::matmul(&x_ref, &w_ref).unwrap()).unwrap();
    let loss_ref = coeus_autograd::sum(&y_ref).unwrap();
    loss_ref.backward().unwrap();

    // Checkpointed.
    let x_ck =
        Var::<f64, MoiraiBackend>::new(Tensor::from_slice([2, 3], &x_data).unwrap(), true).unwrap();
    let w_ck =
        Var::<f64, MoiraiBackend>::new(Tensor::from_slice([3, 2], &w_data).unwrap(), true).unwrap();
    let w_captured = w_ck.clone();
    let y_ck = checkpoint(std::slice::from_ref(&x_ck), move |inputs| {
        let mm = coeus_autograd::matmul(&inputs[0], &w_captured)?;
        coeus_autograd::relu(&mm)
    })
    .unwrap();
    let loss_ck = coeus_autograd::sum(&y_ck).unwrap();
    loss_ck.backward().unwrap();

    assert_close_f64(
        y_ck.tensor.as_slice(),
        y_ref.tensor.as_slice(),
        1e-12,
        "checkpoint_forward",
    );
    assert_close_f64(
        x_ck.grad().unwrap().as_slice(),
        x_ref.grad().unwrap().as_slice(),
        1e-12,
        "checkpoint_input_grad",
    );
    assert_close_f64(
        w_ck.grad().unwrap().as_slice(),
        w_ref.grad().unwrap().as_slice(),
        1e-12,
        "checkpoint_param_grad",
    );
}

#[test]
fn checkpoint_with_params_propagates_with_frozen_input() {
    let x = Var::<f32, MoiraiBackend>::new(
        Tensor::from_slice([2, 2], &[1.0_f32, 2.0, 3.0, 4.0]).unwrap(),
        false,
    )
    .unwrap();
    let w = Var::<f32, MoiraiBackend>::new(
        Tensor::from_slice([2, 2], &[0.5_f32, -0.5, 0.25, 0.75]).unwrap(),
        true,
    )
    .unwrap();
    let w_cap = w.clone();
    let y = checkpoint_with_params(&[x], true, move |inputs| {
        coeus_autograd::matmul(&inputs[0], &w_cap)
    })
    .unwrap();
    let loss = coeus_autograd::sum(&y).unwrap();
    loss.backward().unwrap();
    let g = w.grad().unwrap();
    assert_eq!(g.as_slice(), &[4.0, 4.0, 6.0, 6.0]);
}

#[test]
fn masked_cross_entropy_zeroes_ignored_rows_and_passes_gradcheck() {
    let logits_data = [
        0.5_f64, -0.3, 1.2, 0.1, // active, target = 2
        2.0, -1.0, 0.4, 0.7, // ignored
        -0.8, 0.9, 0.2, -0.1, // active, target = 1
    ];
    let targets = [2usize, usize::MAX, 1usize];
    let x_t = Tensor::<f64, MoiraiBackend>::from_slice([3, 4], &logits_data).unwrap();
    let x = Var::new(x_t.clone(), true).unwrap();
    let loss = masked_cross_entropy_loss(&x, &targets, usize::MAX).unwrap();
    loss.backward().unwrap();
    let grad = x.grad().unwrap();
    // Row 1 is ignored -> exact zero gradient.
    assert_eq!(&grad.as_slice()[4..8], &[0.0, 0.0, 0.0, 0.0]);

    gradcheck(&[x_t], |inps| {
        masked_cross_entropy_loss(&inps[0], &targets, usize::MAX).unwrap()
    })
    .unwrap();
}

#[test]
fn dense_distillation_divergences_pass_gradcheck() {
    let s_data = [0.2_f64, -0.5, 1.1, 0.3, -0.7, 0.4, 0.9, -0.2];
    let t_data = [0.8_f64, -0.1, 0.2, -0.4, 0.3, 1.0, -0.5, 0.6];
    let s_t = Tensor::<f64, MoiraiBackend>::from_slice([2, 4], &s_data).unwrap();
    let t = Tensor::<f64, MoiraiBackend>::from_slice([2, 4], &t_data).unwrap();
    let mask = [true, true];

    for div in [
        DivergenceKind::ForwardKl,
        DivergenceKind::ReverseKl,
        DivergenceKind::GeneralizedJsd { beta: 0.3 },
    ] {
        gradcheck(std::slice::from_ref(&s_t), |inps| {
            distillation_kl_loss_dense(&inps[0], &t, 2.0, div, Some(&mask)).unwrap()
        })
        .unwrap();
    }
}

#[test]
fn sparse_topk_distillation_divergences_pass_gradcheck() {
    let s_data = [
        0.3_f64, -0.2, 0.9, 0.1, -0.5, // row 0
        -0.4, 0.7, 0.2, -0.8, 0.5, // row 1
    ];
    let s_t = Tensor::<f64, MoiraiBackend>::from_slice([2, 5], &s_data).unwrap();
    // Top-2 teacher IDs per row with normalized log-probs summing < 1 (leaving residual tail mass).
    let top_ids = [2u32, 0, 1, 4];
    let top_lps = [0.55_f64.ln(), 0.25_f64.ln(), 0.50_f64.ln(), 0.30_f64.ln()];
    let mask = [true, false];

    for div in [
        DivergenceKind::ForwardKl,
        DivergenceKind::ReverseKl,
        DivergenceKind::GeneralizedJsd { beta: 0.5 },
    ] {
        gradcheck(std::slice::from_ref(&s_t), |inps| {
            distillation_kl_loss_sparse_topk(&inps[0], &top_ids, &top_lps, 2, 1.5, div, Some(&mask))
                .unwrap()
        })
        .unwrap();
    }
}

#[test]
fn sparse_topk_duplicate_ids_and_masked_rows_exact_zero_grad() {
    let s_data = [
        0.4_f64, -0.2, 0.8, 0.1, -0.3, // active row 0
        -0.5, 0.9, -0.1, 0.6, 0.2, // masked row 1
    ];
    let s_t = Tensor::<f64, MoiraiBackend>::from_slice([2, 5], &s_data).unwrap();
    let s = Var::new(s_t.clone(), true).unwrap();
    // Duplicate token id 2 in row 0 must merge probabilities without double-counting.
    let top_ids = [2u32, 2, 1, 4];
    let top_lps = [0.30_f64.ln(), 0.25_f64.ln(), 0.40_f64.ln(), 0.20_f64.ln()];
    let mask = [true, false];

    let loss = distillation_kl_loss_sparse_topk(
        &s,
        &top_ids,
        &top_lps,
        2,
        1.5,
        DivergenceKind::ForwardKl,
        Some(&mask),
    )
    .unwrap();
    loss.backward().unwrap();
    let grad = s.grad().unwrap();
    assert_eq!(&grad.as_slice()[5..10], &[0.0, 0.0, 0.0, 0.0, 0.0]);

    gradcheck(&[s_t], |inps| {
        distillation_kl_loss_sparse_topk(
            &inps[0],
            &top_ids,
            &top_lps,
            2,
            1.5,
            DivergenceKind::ForwardKl,
            Some(&mask),
        )
        .unwrap()
    })
    .unwrap();
}

#[test]
fn distill_losses_pass_gradcheck_f32() {
    let targets = [2usize, usize::MAX, 1usize];
    let x_t = Tensor::<f32, MoiraiBackend>::from_slice(
        [3, 4],
        &[
            0.5_f32, -0.3, 1.2, 0.1, 2.0, -1.0, 0.4, 0.7, -0.8, 0.9, 0.2, -0.1,
        ],
    )
    .unwrap();
    gradcheck(&[x_t], |inps| {
        masked_cross_entropy_loss(&inps[0], &targets, usize::MAX).unwrap()
    })
    .unwrap();

    let s_t = Tensor::<f32, MoiraiBackend>::from_slice(
        [2, 4],
        &[0.2_f32, -0.5, 1.1, 0.3, -0.7, 0.4, 0.9, -0.2],
    )
    .unwrap();
    let t = Tensor::<f32, MoiraiBackend>::from_slice(
        [2, 4],
        &[0.8_f32, -0.1, 0.2, -0.4, 0.3, 1.0, -0.5, 0.6],
    )
    .unwrap();
    let mask = [true, true];
    for div in [
        DivergenceKind::ForwardKl,
        DivergenceKind::ReverseKl,
        DivergenceKind::GeneralizedJsd { beta: 0.5 },
    ] {
        gradcheck(std::slice::from_ref(&s_t), |inps| {
            distillation_kl_loss_dense(&inps[0], &t, 2.0, div, Some(&mask)).unwrap()
        })
        .unwrap();
    }

    let top_ids = [2u32, 0, 1, 3];
    let top_lps = [0.55_f32.ln(), 0.25_f32.ln(), 0.50_f32.ln(), 0.30_f32.ln()];
    for div in [
        DivergenceKind::ForwardKl,
        DivergenceKind::ReverseKl,
        DivergenceKind::GeneralizedJsd { beta: 0.5 },
    ] {
        gradcheck(std::slice::from_ref(&s_t), |inps| {
            distillation_kl_loss_sparse_topk(&inps[0], &top_ids, &top_lps, 2, 1.5, div, Some(&mask))
                .unwrap()
        })
        .unwrap();
    }
}

#[test]
fn sparse_topk_forward_kl_preserves_gradient_on_confident_wrong_prediction() {
    // Student puts massive logit on class 0 while teacher wants class 1 (p=0.95).
    // Old formula clamped q_c at 1e-12 and crushed grad to ~-9e-10.
    let s_t = Tensor::<f64, MoiraiBackend>::from_slice([1, 3], &[50.0_f64, -50.0, 0.0]).unwrap();
    let s = Var::new(s_t, true).unwrap();
    let top_ids = [1u32];
    let top_lps = [0.95_f64.ln()];
    let loss = distillation_kl_loss_sparse_topk(
        &s,
        &top_ids,
        &top_lps,
        1,
        1.0,
        DivergenceKind::ForwardKl,
        None,
    )
    .unwrap();
    loss.backward().unwrap();
    let g = s.grad().unwrap();
    assert!(
        (g.as_slice()[1] - (-0.95)).abs() < 1e-10,
        "got {}",
        g.as_slice()[1]
    );
    // Class 0 holds ~100% of the tail probability mass (p_tail = 0.05), so q_0 - p_tail = 0.95.
    assert!(
        (g.as_slice()[0] - 0.95).abs() < 1e-10,
        "got {}",
        g.as_slice()[0]
    );
    assert!(loss.tensor.as_slice()[0].is_finite());
}

#[test]
fn dense_reverse_kl_handles_neg_inf_teacher_logits_without_nan() {
    let s_t =
        Tensor::<f64, MoiraiBackend>::from_slice([1, 3], &[100.0_f64, -1000.0, -1000.0]).unwrap();
    let t = Tensor::<f64, MoiraiBackend>::from_slice([1, 3], &[0.0_f64, f64::NEG_INFINITY, 0.0])
        .unwrap();
    let s = Var::new(s_t, true).unwrap();
    let loss = distillation_kl_loss_dense(&s, &t, 1.0, DivergenceKind::ReverseKl, None).unwrap();
    loss.backward().unwrap();
    assert!(loss.tensor.as_slice()[0].is_finite());
    assert!(s.grad().unwrap().as_slice().iter().all(|v| v.is_finite()));
}

#[test]
fn sparse_topk_rejects_nan_and_positive_logprobs() {
    let s = Var::new(
        Tensor::<f64, MoiraiBackend>::from_slice([1, 3], &[0.1_f64, 0.2, 0.3]).unwrap(),
        true,
    )
    .unwrap();
    assert!(distillation_kl_loss_sparse_topk(
        &s,
        &[0],
        &[f64::NAN],
        1,
        1.0,
        DivergenceKind::ForwardKl,
        None,
    )
    .is_err());
    assert!(distillation_kl_loss_sparse_topk(
        &s,
        &[0],
        &[0.5],
        1,
        1.0,
        DivergenceKind::ForwardKl,
        None,
    )
    .is_err());
}

#[test]
fn checkpoint_recomputes_even_inside_no_grad_guard_and_accumulates_leaf_return() {
    let x = Var::<f64, MoiraiBackend>::new(Tensor::from_slice([2], &[1.0_f64, 2.0]).unwrap(), true)
        .unwrap();
    let w = Var::<f64, MoiraiBackend>::new(Tensor::from_slice([2], &[3.0_f64, 4.0]).unwrap(), true)
        .unwrap();
    let w_cap = w.clone();
    let y = checkpoint(std::slice::from_ref(&x), move |inps| {
        coeus_autograd::mul(&inps[0], &w_cap)
    })
    .unwrap();
    let loss = coeus_autograd::sum(&y).unwrap();
    {
        let _ng = coeus_autograd::no_grad_guard();
        loss.backward().unwrap();
    }
    assert_close_f64(x.grad().unwrap().as_slice(), &[3.0, 4.0], 1e-12, "ck_ng_x");
    assert_close_f64(w.grad().unwrap().as_slice(), &[1.0, 2.0], 1e-12, "ck_ng_w");

    // Returning a captured leaf directly must accumulate, not overwrite prior grad.
    let p = Var::<f64, MoiraiBackend>::new(Tensor::from_slice([2], &[1.0_f64, 2.0]).unwrap(), true)
        .unwrap();
    p.set_grad(Tensor::from_slice([2], &[10.0_f64, 20.0]).unwrap());
    let p_cap = p.clone();
    let y2 = checkpoint_with_params(&[], true, move |_| Ok(p_cap.clone())).unwrap();
    let loss2 = coeus_autograd::sum(&y2).unwrap();
    loss2.backward().unwrap();
    assert_close_f64(
        p.grad().unwrap().as_slice(),
        &[11.0, 21.0],
        1e-12,
        "ck_leaf",
    );
}

#[test]
fn device_path_masked_ce_matches_cpu_with_partial_mask_and_upstream_scale() {
    use coeus_autograd::ops::nn::loss::distill::masked_cross_entropy_loss_device;

    let logits_t = Tensor::<f64, MoiraiBackend>::from_slice(
        [4, 5],
        &[
            0.5, -0.3, 1.2, 0.1, -0.7, // active, target = 2
            2.0, -1.0, 0.4, 0.7, 0.2, // masked
            -0.8, 0.9, 0.2, -0.1, 1.3, // active, target = 4
            0.1, 0.2, 0.3, 0.4, 0.5, // masked
        ],
    )
    .unwrap();
    let targets = [2usize, usize::MAX, 4, usize::MAX];
    let seed = Tensor::<f64, MoiraiBackend>::from_slice([1], &[2.5_f64]).unwrap();

    // All-active and partial-mask parity.
    for t_case in [&targets[..], &[2, 0, 4, 1][..]] {
        let x_cpu = Var::new(logits_t.clone(), true).unwrap();
        let l_cpu = masked_cross_entropy_loss(&x_cpu, t_case, usize::MAX).unwrap();
        l_cpu.backward_with_seed(seed.clone()).unwrap();

        let x_dev = Var::new(logits_t.clone(), true).unwrap();
        let l_dev = masked_cross_entropy_loss_device(&x_dev, t_case, usize::MAX).unwrap();
        l_dev.backward_with_seed(seed.clone()).unwrap();

        assert_close_f64(
            l_dev.tensor.as_slice(),
            l_cpu.tensor.as_slice(),
            1e-6,
            "ce_dev_loss",
        );
        assert_close_f64(
            x_dev.grad().unwrap().as_slice(),
            x_cpu.grad().unwrap().as_slice(),
            1e-6,
            "ce_dev_grad",
        );
    }

    // Sliced non-zero-offset view must materialize compactly without error.
    let s_view = logits_t.slice(&[(1, 3), (0, 5)]);
    let v_cpu = Var::new(s_view.clone(), true).unwrap();
    let v_dev = Var::new(s_view, true).unwrap();
    let l_c = masked_cross_entropy_loss(&v_cpu, &[0, 4], usize::MAX).unwrap();
    let l_d = masked_cross_entropy_loss_device(&v_dev, &[0, 4], usize::MAX).unwrap();
    l_c.backward().unwrap();
    l_d.backward().unwrap();
    assert_close_f64(
        l_d.tensor.as_slice(),
        l_c.tensor.as_slice(),
        1e-6,
        "ce_slice_loss",
    );
    assert_close_f64(
        v_dev.grad().unwrap().as_slice(),
        v_cpu.grad().unwrap().as_slice(),
        1e-6,
        "ce_slice_grad",
    );
}

#[test]
fn device_path_dense_kl_matches_cpu_all_divergences_and_neg_inf() {
    use coeus_autograd::ops::nn::loss::distill::distillation_kl_loss_dense_device;

    let s_t = Tensor::<f64, MoiraiBackend>::from_slice(
        [3, 4],
        &[
            0.2, -0.5, 1.1, 0.3, // active with finite teacher
            -0.7, 0.4, 0.9, -0.2, // masked with ALL -inf teacher
            1.5, -2.0, 0.1, 0.7, // active with partial -inf teacher
        ],
    )
    .unwrap();
    let t_t = Tensor::<f64, MoiraiBackend>::from_slice(
        [3, 4],
        &[
            0.8,
            -0.1,
            0.2,
            -0.4, // finite
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY, // masked all -inf
            0.3,
            f64::NEG_INFINITY,
            -0.5,
            0.6, // partial -inf
        ],
    )
    .unwrap();
    let mask = [true, false, true];
    let seed = Tensor::<f64, MoiraiBackend>::from_slice([1], &[1.7_f64]).unwrap();

    for div in [
        DivergenceKind::ForwardKl,
        DivergenceKind::ReverseKl,
        DivergenceKind::GeneralizedJsd { beta: 0.35 },
    ] {
        let x_cpu = Var::new(s_t.clone(), true).unwrap();
        let l_cpu = distillation_kl_loss_dense(&x_cpu, &t_t, 2.0, div, Some(&mask)).unwrap();
        l_cpu.backward_with_seed(seed.clone()).unwrap();

        let x_dev = Var::new(s_t.clone(), true).unwrap();
        let l_dev = distillation_kl_loss_dense_device(&x_dev, &t_t, 2.0, div, Some(&mask)).unwrap();
        l_dev.backward_with_seed(seed.clone()).unwrap();

        let label = format!("dense_{div:?}");
        assert_close_f64(
            l_dev.tensor.as_slice(),
            l_cpu.tensor.as_slice(),
            1e-5,
            &label,
        );
        assert_close_f64(
            x_dev.grad().unwrap().as_slice(),
            x_cpu.grad().unwrap().as_slice(),
            1e-5,
            &label,
        );
        // Masked row (all -inf teacher) must have exact zero grad.
        assert_eq!(&x_dev.grad().unwrap().as_slice()[4..8], &[0.0; 4]);
    }
}

#[test]
fn device_path_sparse_topk_matches_cpu_all_divergences_dups_k_eq_v_and_confident_wrong() {
    use coeus_autograd::ops::nn::loss::distill::distillation_kl_loss_sparse_topk_device;

    let s_t = Tensor::<f64, MoiraiBackend>::from_slice(
        [3, 5],
        &[
            0.3, -0.2, 0.9, 0.1, -0.5, // active, duplicate id 2
            -0.4, 0.7, 0.2, -0.8, 0.5, // masked
            0.6, -0.1, 0.4, -0.3, 0.8, // active, residual tail + -inf lp
        ],
    )
    .unwrap();
    let top_ids = [
        2u32, 2, 0, // dup id 2
        1, 3, 4, // masked
        4, 1, 2, // active with -inf lp
    ];
    let top_lps = [
        0.30_f64.ln(),
        0.25_f64.ln(),
        0.20_f64.ln(),
        0.40_f64.ln(),
        0.30_f64.ln(),
        0.10_f64.ln(),
        0.50_f64.ln(),
        f64::NEG_INFINITY,
        0.25_f64.ln(),
    ];
    let mask = [true, false, true];
    let seed = Tensor::<f64, MoiraiBackend>::from_slice([1], &[0.8_f64]).unwrap();

    for div in [
        DivergenceKind::ForwardKl,
        DivergenceKind::ReverseKl,
        DivergenceKind::GeneralizedJsd { beta: 0.4 },
    ] {
        let x_cpu = Var::new(s_t.clone(), true).unwrap();
        let l_cpu =
            distillation_kl_loss_sparse_topk(&x_cpu, &top_ids, &top_lps, 3, 1.5, div, Some(&mask))
                .unwrap();
        l_cpu.backward_with_seed(seed.clone()).unwrap();

        let x_dev = Var::new(s_t.clone(), true).unwrap();
        let l_dev = distillation_kl_loss_sparse_topk_device(
            &x_dev,
            &top_ids,
            &top_lps,
            3,
            1.5,
            div,
            Some(&mask),
        )
        .unwrap();
        l_dev.backward_with_seed(seed.clone()).unwrap();

        let label = format!("sparse_dup_{div:?}");
        assert_close_f64(
            l_dev.tensor.as_slice(),
            l_cpu.tensor.as_slice(),
            1e-5,
            &label,
        );
        assert_close_f64(
            x_dev.grad().unwrap().as_slice(),
            x_cpu.grad().unwrap().as_slice(),
            1e-5,
            &label,
        );
        assert_eq!(&x_dev.grad().unwrap().as_slice()[5..10], &[0.0; 5]);
    }

    // k == V (no tail bucket) across all 3 divergences.
    let s_kv = Tensor::<f64, MoiraiBackend>::from_slice([2, 3], &[0.4, -0.2, 0.9, -0.5, 0.7, 0.1])
        .unwrap();
    let ids_kv = [0u32, 1, 2, 2, 0, 1];
    let lps_kv = [
        0.2_f64.ln(),
        0.5_f64.ln(),
        0.3_f64.ln(),
        0.6_f64.ln(),
        0.1_f64.ln(),
        0.3_f64.ln(),
    ];
    for div in [
        DivergenceKind::ForwardKl,
        DivergenceKind::ReverseKl,
        DivergenceKind::GeneralizedJsd { beta: 0.6 },
    ] {
        let x_cpu = Var::new(s_kv.clone(), true).unwrap();
        let l_cpu =
            distillation_kl_loss_sparse_topk(&x_cpu, &ids_kv, &lps_kv, 3, 2.0, div, None).unwrap();
        l_cpu.backward().unwrap();

        let x_dev = Var::new(s_kv.clone(), true).unwrap();
        let l_dev =
            distillation_kl_loss_sparse_topk_device(&x_dev, &ids_kv, &lps_kv, 3, 2.0, div, None)
                .unwrap();
        l_dev.backward().unwrap();

        let label = format!("sparse_kv_{div:?}");
        assert_close_f64(
            l_dev.tensor.as_slice(),
            l_cpu.tensor.as_slice(),
            1e-5,
            &label,
        );
        assert_close_f64(
            x_dev.grad().unwrap().as_slice(),
            x_cpu.grad().unwrap().as_slice(),
            1e-5,
            &label,
        );
    }

    // Confident-wrong prediction preserves full non-dividing Forward KL gradient.
    let s_cw = Tensor::<f64, MoiraiBackend>::from_slice([1, 3], &[50.0_f64, -50.0, 0.0]).unwrap();
    let x_cw = Var::new(s_cw, true).unwrap();
    let l_cw = distillation_kl_loss_sparse_topk_device(
        &x_cw,
        &[1u32],
        &[0.95_f64.ln()],
        1,
        1.0,
        DivergenceKind::ForwardKl,
        None,
    )
    .unwrap();
    l_cw.backward().unwrap();
    assert!(l_cw.tensor.as_slice()[0].is_finite());
    assert_close_f64(
        x_cw.grad().unwrap().as_slice(),
        &[0.95, -0.95, 0.0],
        1e-6,
        "sparse_cw_dev",
    );
}

#[test]
fn device_path_forward_kl_neg_inf_student_yields_pos_inf_and_preserves_other_divergences() {
    use coeus_autograd::ops::nn::loss::distill::{
        distillation_kl_loss_dense_device, distillation_kl_loss_sparse_topk_device, kl_eps_for_test,
    };

    // student = [[0.0, -inf]], teacher = [[0.0, 0.0]] -> p = [0.5, 0.5], q = [1.0, 0.0].
    let s_t =
        Tensor::<f64, MoiraiBackend>::from_slice([1, 2], &[0.0_f64, f64::NEG_INFINITY]).unwrap();
    let t_t = Tensor::<f64, MoiraiBackend>::from_slice([1, 2], &[0.0_f64, 0.0]).unwrap();
    let ids = [0u32, 1];
    let lps = [0.5_f64.ln(), 0.5_f64.ln()];

    // Dense & sparse ForwardKl must yield +inf (not negative!).
    let s_d = Var::new(s_t.clone(), false).unwrap();
    let l_dense_fwd =
        distillation_kl_loss_dense_device(&s_d, &t_t, 1.0, DivergenceKind::ForwardKl, None)
            .unwrap();
    assert_eq!(l_dense_fwd.tensor.as_slice()[0], f64::INFINITY);

    let l_sparse_fwd = distillation_kl_loss_sparse_topk_device(
        &s_d,
        &ids,
        &lps,
        2,
        1.0,
        DivergenceKind::ForwardKl,
        None,
    )
    .unwrap();
    assert_eq!(l_sparse_fwd.tensor.as_slice()[0], f64::INFINITY);

    // Masked row with p > 0 and log_q == -inf must NOT poison active row.
    let s_masked =
        Tensor::<f64, MoiraiBackend>::from_slice([2, 2], &[0.0_f64, 0.0, 0.0, f64::NEG_INFINITY])
            .unwrap();
    let t_masked =
        Tensor::<f64, MoiraiBackend>::from_slice([2, 2], &[0.0_f64, 0.0, 0.0, 0.0]).unwrap();
    let l_masked = distillation_kl_loss_dense_device(
        &Var::new(s_masked, false).unwrap(),
        &t_masked,
        1.0,
        DivergenceKind::ForwardKl,
        Some(&[true, false]),
    )
    .unwrap();
    assert!(l_masked.tensor.as_slice()[0].is_finite());
    assert!(l_masked.tensor.as_slice()[0].abs() < 1e-6);

    // ReverseKl & GeneralizedJsd remain finite and match host path.
    for div in [
        DivergenceKind::ReverseKl,
        DivergenceKind::GeneralizedJsd { beta: 0.5 },
    ] {
        let s_cpu = Var::new(s_t.clone(), true).unwrap();
        let lc = distillation_kl_loss_dense(&s_cpu, &t_t, 1.0, div, None).unwrap();
        lc.backward().unwrap();

        let s_dev = Var::new(s_t.clone(), true).unwrap();
        let ld = distillation_kl_loss_dense_device(&s_dev, &t_t, 1.0, div, None).unwrap();
        ld.backward().unwrap();
        assert!(ld.tensor.as_slice()[0].is_finite());
        assert_close_f64(
            ld.tensor.as_slice(),
            lc.tensor.as_slice(),
            1e-5,
            "dense_neginf_s",
        );
        assert_close_f64(
            s_dev.grad().unwrap().as_slice(),
            s_cpu.grad().unwrap().as_slice(),
            1e-5,
            "dense_neginf_s_grad",
        );

        let sp_cpu = Var::new(s_t.clone(), true).unwrap();
        let lsc = distillation_kl_loss_sparse_topk(&sp_cpu, &ids, &lps, 2, 1.0, div, None).unwrap();
        lsc.backward().unwrap();

        let sp_dev = Var::new(s_t.clone(), true).unwrap();
        let lsd = distillation_kl_loss_sparse_topk_device(&sp_dev, &ids, &lps, 2, 1.0, div, None)
            .unwrap();
        lsd.backward().unwrap();
        assert!(lsd.tensor.as_slice()[0].is_finite());
        assert_close_f64(
            lsd.tensor.as_slice(),
            lsc.tensor.as_slice(),
            1e-5,
            "sparse_neginf_s",
        );
        assert_close_f64(
            sp_dev.grad().unwrap().as_slice(),
            sp_cpu.grad().unwrap().as_slice(),
            1e-5,
            "sparse_neginf_s_grad",
        );
    }

    // Precision-aware epsilon avoids f16 underflow to zero.
    assert_eq!(kl_eps_for_test::<eunomia::F16>(), 1e-4);
    assert_eq!(kl_eps_for_test::<f32>(), 1e-12);
    assert_eq!(kl_eps_for_test::<f64>(), 1e-12);

    // 0-D scalar shape preservation for where_cond & clamp_tensor.
    let backend = MoiraiBackend::new();
    let z = Tensor::<f32, MoiraiBackend>::from_slice([], &[2.5_f32]).unwrap();
    let lo = Tensor::<f32, MoiraiBackend>::from_slice([], &[0.0_f32]).unwrap();
    let hi = Tensor::<f32, MoiraiBackend>::from_slice([], &[1.0_f32]).unwrap();
    let cond = Tensor::<f32, MoiraiBackend>::from_slice([], &[1.0_f32]).unwrap();
    let clamped = coeus_ops::clamp_tensor(&z, 0.0_f32, 1.0_f32, &backend).unwrap();
    let selected = coeus_ops::where_cond(&cond, &hi, &lo, &backend).unwrap();
    assert_eq!(clamped.shape(), &[] as &[usize]);
    assert_eq!(clamped.as_slice(), &[1.0]);
    assert_eq!(selected.shape(), &[] as &[usize]);
    assert_eq!(selected.as_slice(), &[1.0]);
}
