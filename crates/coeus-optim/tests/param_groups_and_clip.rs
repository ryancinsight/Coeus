#![expect(
    clippy::unwrap_used,
    reason = "test assertions surface failures immediately by design"
)]

use coeus_autograd::{Parameter, Var};
use coeus_core::MoiraiBackend;
use coeus_optim::{clip_grad_norm, AdamW, AdamWParamGroup, Optimizer};
use coeus_tensor::Tensor;

#[test]
fn adamw_param_groups_respect_zero_weight_decay() {
    let w_decay =
        Var::<f32, MoiraiBackend>::new(Tensor::from_slice([2], &[2.0_f32, -2.0]).unwrap(), true)
            .unwrap();
    let w_nodecay =
        Var::<f32, MoiraiBackend>::new(Tensor::from_slice([2], &[2.0_f32, -2.0]).unwrap(), true)
            .unwrap();
    w_decay.set_grad(Tensor::zeros([2]).unwrap());
    w_nodecay.set_grad(Tensor::zeros([2]).unwrap());

    let mut opt = AdamW::from_groups(
        vec![
            AdamWParamGroup {
                params: vec![Parameter::new(w_decay.clone(), "weight")],
                lr: 0.1,
                weight_decay: 0.5,
            },
            AdamWParamGroup {
                params: vec![Parameter::new(w_nodecay.clone(), "norm.weight")],
                lr: 0.1,
                weight_decay: 0.0,
            },
        ],
        0.9,
        0.999,
        1e-8,
    )
    .unwrap();
    opt.step().unwrap();

    // Zero gradient -> only weight decay moves parameters.
    assert!(opt.params[0].var.tensor.as_slice()[0].abs() < 2.0);
    assert_eq!(opt.params[1].var.tensor.as_slice(), &[2.0, -2.0]);
}

#[test]
fn adamw_state_dict_roundtrip_and_generic_clip() {
    let p = Var::<f32, MoiraiBackend>::new(Tensor::from_slice([2], &[1.0_f32, 2.0]).unwrap(), true)
        .unwrap();
    p.set_grad(Tensor::from_slice([2], &[3.0_f32, 4.0]).unwrap());
    let norm = clip_grad_norm(std::slice::from_ref(&p), 2.5_f32).unwrap();
    assert!((norm - 5.0).abs() < 1e-5);
    assert!((p.grad().unwrap().as_slice()[0] - 1.5).abs() < 1e-5);

    let mut opt = AdamW::with_defaults(vec![Parameter::new(p, "w")], 0.01, 0.01).unwrap();
    opt.step().unwrap();
    let saved = opt.state_dict().unwrap();

    let p2 =
        Var::<f32, MoiraiBackend>::new(Tensor::from_slice([2], &[1.0_f32, 2.0]).unwrap(), true)
            .unwrap();
    let mut opt2 = AdamW::with_defaults(vec![Parameter::new(p2, "w")], 0.01, 0.01).unwrap();
    opt2.load_state_dict(&saved).unwrap();
    assert_eq!(opt2.t, 1);
    assert_eq!(opt2.m[0].as_slice(), opt.m[0].as_slice());
    assert_eq!(opt2.v[0].as_slice(), opt.v[0].as_slice());
}

#[test]
fn adamw_set_lr_preserves_ratios_through_zero() {
    let p1 =
        Var::<f32, MoiraiBackend>::new(Tensor::from_slice([1], &[1.0_f32]).unwrap(), true).unwrap();
    let p2 =
        Var::<f32, MoiraiBackend>::new(Tensor::from_slice([1], &[1.0_f32]).unwrap(), true).unwrap();
    let p3 =
        Var::<f32, MoiraiBackend>::new(Tensor::from_slice([1], &[1.0_f32]).unwrap(), true).unwrap();
    let mut opt = AdamW::from_groups(
        vec![
            AdamWParamGroup {
                params: vec![Parameter::new(p1, "g1")],
                lr: 0.1,
                weight_decay: 0.0,
            },
            AdamWParamGroup {
                params: vec![Parameter::new(p2, "g2")],
                lr: 0.05,
                weight_decay: 0.0,
            },
            AdamWParamGroup {
                params: vec![Parameter::new(p3, "frozen")],
                lr: 0.0,
                weight_decay: 0.0,
            },
        ],
        0.9,
        0.999,
        1e-8,
    )
    .unwrap();
    opt.set_lr(0.0);
    assert_eq!(opt.param_lrs, vec![0.0, 0.0, 0.0]);
    opt.set_lr(0.2);
    assert!((opt.param_lrs[0] - 0.2).abs() < 1e-6);
    assert!((opt.param_lrs[1] - 0.1).abs() < 1e-6);
    assert_eq!(opt.param_lrs[2], 0.0);
}

#[test]
fn clip_grad_norm_handles_large_values_and_negative_max_norm() {
    // Values > 1e20 overflow naive v*v in f32!
    let p = Var::<f32, MoiraiBackend>::new(Tensor::from_slice([2], &[1.0_f32, 1.0]).unwrap(), true)
        .unwrap();
    p.set_grad(Tensor::from_slice([2], &[3.0e25_f32, 4.0e25_f32]).unwrap());
    let norm = clip_grad_norm(std::slice::from_ref(&p), 5.0_f32).unwrap();
    assert!((norm - 5.0e25_f32).abs() / 5.0e25_f32 < 1e-5, "norm={norm}");
    let g = p.grad().unwrap();
    assert!(
        (g.as_slice()[0] - 3.0).abs() < 1e-4,
        "g0={}",
        g.as_slice()[0]
    );
    assert!(
        (g.as_slice()[1] - 4.0).abs() < 1e-4,
        "g1={}",
        g.as_slice()[1]
    );

    // Negative max_norm must never turn zero gradients into NaN.
    let z = Var::<f32, MoiraiBackend>::new(Tensor::from_slice([2], &[1.0_f32, 2.0]).unwrap(), true)
        .unwrap();
    z.set_grad(Tensor::zeros([2]).unwrap());
    let zn = clip_grad_norm(std::slice::from_ref(&z), -1.0_f32).unwrap();
    assert_eq!(zn, 0.0);
    assert_eq!(z.grad().unwrap().as_slice(), &[0.0, 0.0]);
}

#[test]
fn adamw_state_dict_rejects_duplicate_and_non_integer_step() {
    let p1 =
        Var::<f32, MoiraiBackend>::new(Tensor::from_slice([1], &[1.0_f32]).unwrap(), true).unwrap();
    let p2 =
        Var::<f32, MoiraiBackend>::new(Tensor::from_slice([1], &[2.0_f32]).unwrap(), true).unwrap();
    let opt_dup = AdamW::with_defaults(
        vec![Parameter::new(p1.clone(), "w"), Parameter::new(p2, "w")],
        0.01,
        0.0,
    )
    .unwrap();
    assert!(opt_dup.state_dict().is_err());

    let mut opt = AdamW::with_defaults(vec![Parameter::new(p1, "w")], 0.01, 0.0).unwrap();
    let mut bad = opt.state_dict().unwrap();
    bad.insert(
        "optimizer.step",
        Tensor::from_slice([1], &[1.5_f32]).unwrap(),
    );
    assert!(opt.load_state_dict(&bad).is_err());
}

#[test]
fn clip_grad_norm_batched_path_handles_strided_tiny_overflow_nan_inf_and_zero() {
    use coeus_tensor::Transpose;

    let make_strided = |vals: &[f32]| -> Tensor<f32, MoiraiBackend> {
        let base = Tensor::<f32, MoiraiBackend>::from_slice([2, vals.len() / 2], vals).unwrap();
        base.transpose()
    };

    // Normal multi-param strided batch (hits single-sync batched sum-of-squares).
    let p1 = Var::new(
        Tensor::<f32, MoiraiBackend>::from_slice([2, 2], &[1.0; 4]).unwrap(),
        true,
    )
    .unwrap();
    let p2 = Var::new(
        Tensor::<f32, MoiraiBackend>::from_slice([2, 2], &[1.0; 4]).unwrap(),
        true,
    )
    .unwrap();
    p1.set_grad(make_strided(&[3.0, 0.0, 0.0, 0.0]));
    p2.set_grad(make_strided(&[0.0, 4.0, 0.0, 0.0]));
    let norm = clip_grad_norm(&[p1.clone(), p2.clone()], 2.5_f32).unwrap();
    assert!((norm - 5.0).abs() < 1e-5, "norm={norm}");

    // All-zero (hits L1 = 0 early exit).
    p1.set_grad(make_strided(&[0.0; 4]));
    p2.set_grad(make_strided(&[0.0; 4]));
    assert_eq!(
        clip_grad_norm(&[p1.clone(), p2.clone()], 1.0_f32).unwrap(),
        0.0
    );

    // Overflow (hits dnrm2 fallback).
    p1.set_grad(make_strided(&[3.0e25, 0.0, 0.0, 0.0]));
    p2.set_grad(make_strided(&[4.0e25, 1.0, 0.0, 0.0]));
    let big = clip_grad_norm(&[p1.clone(), p2.clone()], 1.0_f32).unwrap();
    assert!(
        big.is_finite() && (big - 5.0e25_f32).abs() / 5.0e25_f32 < 1e-4,
        "big={big}"
    );

    // Tiny subnormal-square (hits L1 != 0 -> dnrm2 fallback).
    p1.set_grad(make_strided(&[3.0e-22, 0.0, 0.0, 0.0]));
    p2.set_grad(make_strided(&[4.0e-22, 0.0, 0.0, 0.0]));
    let tiny = clip_grad_norm(&[p1.clone(), p2.clone()], 1.0_f32).unwrap();
    assert!(
        (tiny - 5.0e-22_f32).abs() / 5.0e-22_f32 < 1e-4,
        "tiny={tiny}"
    );

    // Pure +Inf.
    p1.set_grad(make_strided(&[f32::INFINITY, 1.0, 0.0, 0.0]));
    p2.set_grad(make_strided(&[1.0, 2.0, 0.0, 0.0]));
    assert!(clip_grad_norm(&[p1.clone(), p2.clone()], 1.0_f32)
        .unwrap()
        .is_infinite());

    // NaN propagation across params.
    p1.set_grad(make_strided(&[1.0, 2.0, 3.0, 4.0]));
    p2.set_grad(make_strided(&[f32::NAN, 0.0, 0.0, 0.0]));
    assert!(clip_grad_norm(&[p1, p2], 1.0_f32).unwrap().is_nan());
}

#[test]
fn adamw_step_external_matches_step_and_validates_inputs() {
    let make_group_opt = |w1: &Var<f32, MoiraiBackend>, w2: &Var<f32, MoiraiBackend>| {
        AdamW::from_groups(
            vec![
                AdamWParamGroup {
                    params: vec![Parameter::new(w1.clone(), "w1")],
                    lr: 0.05,
                    weight_decay: 0.1,
                },
                AdamWParamGroup {
                    params: vec![Parameter::new(w2.clone(), "w2")],
                    lr: 0.02,
                    weight_decay: 0.0,
                },
            ],
            0.9,
            0.999,
            1e-8,
        )
        .unwrap()
    };

    let ref_w1 = Var::<f32, MoiraiBackend>::new(
        Tensor::from_slice([2, 2], &[1.0, -2.0, 3.0, -0.5]).unwrap(),
        true,
    )
    .unwrap();
    let ref_w2 =
        Var::<f32, MoiraiBackend>::new(Tensor::from_slice([2], &[0.25, -1.5]).unwrap(), true)
            .unwrap();
    let mut ref_opt = make_group_opt(&ref_w1, &ref_w2);

    let mut ext_w1 = Var::<f32, MoiraiBackend>::new(
        Tensor::from_slice([2, 2], &[1.0, -2.0, 3.0, -0.5]).unwrap(),
        true,
    )
    .unwrap();
    let mut ext_w2 =
        Var::<f32, MoiraiBackend>::new(Tensor::from_slice([2], &[0.25, -1.5]).unwrap(), true)
            .unwrap();
    let mut ext_opt = make_group_opt(&ext_w1, &ext_w2);
    // Drop duplicate Parameter handles so `ext_w1` / `ext_w2` are uniquely owned.
    ext_opt.params.clear();

    // Validation rejects wrong count and mismatched shape without advancing `t`.
    assert!(ext_opt.step_external(&mut [&mut ext_w1]).is_err());
    let mut bad_shape =
        Var::<f32, MoiraiBackend>::new(Tensor::from_slice([3], &[1.0, 2.0, 3.0]).unwrap(), true)
            .unwrap();
    assert!(ext_opt
        .step_external(&mut [&mut ext_w1, &mut bad_shape])
        .is_err());
    assert_eq!(ext_opt.t, 0);

    for (g1, g2) in [
        ([0.5_f32, -0.25, 1.0, -0.75], [0.2_f32, -0.4]),
        ([-0.3, 0.8, -0.1, 0.4], [-0.5, 0.1]),
    ] {
        ref_w1.set_grad(Tensor::from_slice([2, 2], &g1).unwrap());
        ref_w2.set_grad(Tensor::from_slice([2], &g2).unwrap());
        ext_w1.set_grad(Tensor::from_slice([2, 2], &g1).unwrap());
        ext_w2.set_grad(Tensor::from_slice([2], &g2).unwrap());

        ref_opt.step().unwrap();
        ext_opt
            .step_external(&mut [&mut ext_w1, &mut ext_w2])
            .unwrap();
    }

    assert_eq!(ext_opt.t, ref_opt.t);
    assert_eq!(
        ext_w1.tensor.as_slice(),
        ref_opt.params[0].var.tensor.as_slice()
    );
    assert_eq!(
        ext_w2.tensor.as_slice(),
        ref_opt.params[1].var.tensor.as_slice()
    );
    assert_eq!(ext_opt.m[0].as_slice(), ref_opt.m[0].as_slice());
    assert_eq!(ext_opt.v[0].as_slice(), ref_opt.v[0].as_slice());
    assert_eq!(ext_opt.m[1].as_slice(), ref_opt.m[1].as_slice());
    assert_eq!(ext_opt.v[1].as_slice(), ref_opt.v[1].as_slice());
}
