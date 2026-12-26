use super::*;
use coeus_core::MoiraiBackend;
use coeus_tensor::Tensor;

#[test]
fn router_config_rejects_invalid_values() {
    assert!(RouterConfig::new(0, 1).validate().is_err());
    assert!(RouterConfig::new(4, 0).validate().is_err());
    assert!(RouterConfig::new(4, 5).validate().is_err());
    let mut bad_cap = RouterConfig::new(4, 2);
    bad_cap.logit_softcap = Some(-1.0);
    assert!(bad_cap.validate().is_err());
    let mut bad_z = RouterConfig::new(4, 2);
    bad_z.z_loss_weight = f64::NAN;
    assert!(bad_z.validate().is_err());
}

#[test]
fn sparse_router_softcap_z_loss_and_grads_are_finite() {
    let backend = MoiraiBackend::new();
    let cfg = RouterConfig::new(4, 2);
    let router = SparseRouter::<f32, MoiraiBackend>::new(16, cfg, 42).expect("router init");
    let x_vals: Vec<f32> = (0..2 * 6 * 16)
        .map(|i| ((i % 13) as f32 - 6.0) * 100.0)
        .collect();
    let x = Var::new(
        Tensor::from_slice_on([2, 6, 16], &x_vals, &backend).expect("x"),
        true,
    )
    .expect("var");
    let dec = router.route(&x).expect("route");
    assert_eq!(dec.weights.tensor.shape(), &[2, 6, 4]);
    assert!(dec.metrics.max_abs_logit <= 10.0 + 1e-4);
    assert!(dec.metrics.z_loss_value.is_finite() && dec.metrics.z_loss_value >= 0.0);
    assert!(dec.metrics.balance_loss_value.is_finite() && dec.metrics.balance_loss_value > 0.0);
    let w = dec.weights.tensor.to_vec().expect("w");
    for t in 0..12 {
        let row = &w[t * 4..(t + 1) * 4];
        let s: f32 = row.iter().sum();
        assert!((s - 1.0).abs() < 1e-4, "row {t} sum={s}");
        let nz = row.iter().filter(|&&v| v > 0.0).count();
        assert_eq!(nz, 2, "expected exactly top_k=2 active slots");
    }
    let w_sum = coeus_autograd::mean(&dec.weights).expect("mean");
    let loss = coeus_autograd::add(&w_sum, &dec.z_loss).expect("add1");
    let loss = coeus_autograd::add(&loss, &dec.balance_loss).expect("add2");
    loss.backward().expect("backward");
    let gw = router.gate.weight.grad().expect("gate grad");
    assert!(gw.as_slice().iter().all(|v| v.is_finite()));
    assert!(gw.as_slice().iter().any(|v| v.abs() > 1e-9));
}

#[test]
fn dynamic_bias_balancing_reduces_load_cv() {
    let mut cfg = RouterConfig::new(4, 1);
    cfg.bias_update_rate = 0.005;
    cfg.balance_loss_weight = 0.0;
    let mut router = SparseRouter::<f32, MoiraiBackend>::new(8, cfg, 7).expect("router");
    // Skewed probabilities initially routing all 32 tokens to slot 0, with
    // realistic per-token variation across all slots.
    let mut probs = Vec::with_capacity(32 * 4);
    for t in 0..32 {
        let phase = (t as f64) / 32.0;
        let s0 = 0.45 + 0.06 * (phase * std::f64::consts::TAU).sin();
        let s1 = 0.22 + 0.08 * phase;
        let s2 = 0.18 + 0.08 * (1.0 - phase);
        let s3 = 0.12 + 0.06 * (phase * 12.56).cos();
        let norm = s0 + s1 + s2 + s3;
        probs.extend_from_slice(&[s0 / norm, s1 / norm, s2 / norm, s3 / norm]);
    }
    let (_, _, loads0, cv0, _) =
        select_top_k_slots_host(&probs, &router.load_balance_bias, 32, 4, 1, true);
    assert!(cv0 > 1.0, "initial skewed CV should be large, got {cv0}");
    let mut cur_loads = loads0;
    let mut final_cv = cv0;
    for _ in 0..200 {
        router.update_load_balance_bias(&cur_loads);
        let (_, _, loads, cv, _) =
            select_top_k_slots_host(&probs, &router.load_balance_bias, 32, 4, 1, true);
        cur_loads = loads;
        final_cv = cv;
    }
    assert!(
        final_cv < 0.20,
        "dynamic bias balancing must converge to near-uniform load CV: before={cv0:.4}, final={final_cv:.4}, loads={cur_loads:?}"
    );
}
