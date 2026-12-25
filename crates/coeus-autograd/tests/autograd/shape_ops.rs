use coeus_autograd::Var;
use coeus_core::MoiraiBackend;
use coeus_tensor::Tensor;

fn assert_close(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label} length mismatch");
    for (index, (&got, &want)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (got - want).abs() <= 1e-5,
            "{label}[{index}] = {got}, expected {want}"
        );
    }
}

#[test]
fn test_pad_autograd() {
    let backend = MoiraiBackend::new();
    let x_val = Tensor::from_slice_on(vec![2, 2], &[1.0f32, 2.0f32, 3.0f32, 4.0f32], &backend)
        .expect("invariant: test backend operation succeeds");
    let x = Var::new(x_val, true).expect("invariant: test backend operation succeeds");

    let y = coeus_autograd::pad(&x, &[(1, 1), (1, 1)], 0.0f32)
        .expect("invariant: test operation succeeds");
    assert_eq!(y.tensor.shape(), &[4, 4]);

    let y_slice = y.tensor.as_slice();
    assert_eq!(y_slice[5], 1.0);
    assert_eq!(y_slice[6], 2.0);
    assert_eq!(y_slice[9], 3.0);
    assert_eq!(y_slice[10], 4.0);

    let grad_out =
        Tensor::ones_on(vec![4, 4], &backend).expect("invariant: test backend operation succeeds");
    y.backward_with_seed(grad_out)
        .expect("invariant: valid autograd fixture completes backward");

    let gx = x.grad().unwrap();
    let gx_slice = gx.as_slice();
    assert_eq!(gx_slice, &[1.0, 1.0, 1.0, 1.0]);
}

#[test]
fn test_squeeze_unsqueeze_autograd() {
    let backend = MoiraiBackend::new();

    // Test Unsqueeze: [2, 3] -> [2, 1, 3]
    let x_val = Tensor::from_slice_on(vec![2, 3], &[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &backend)
        .expect("invariant: test backend operation succeeds");
    let x = Var::new(x_val, true).expect("invariant: test backend operation succeeds");

    let y = coeus_autograd::unsqueeze(&x, 1).expect("invariant: test operation succeeds");
    assert_eq!(y.tensor.shape(), &[2, 1, 3]);

    let grad_out = Tensor::from_slice_on(
        vec![2, 1, 3],
        &[10.0f32, 20.0, 30.0, 40.0, 50.0, 60.0],
        &backend,
    )
    .expect("invariant: test backend operation succeeds");
    y.backward_with_seed(grad_out)
        .expect("invariant: valid autograd fixture completes backward");

    let gx = x.grad().unwrap();
    assert_eq!(gx.shape(), &[2, 3]);
    assert_eq!(gx.as_slice(), &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0]);

    // Test Squeeze (specific axis): [2, 1, 3] -> [2, 3]
    let x2_val = Tensor::from_slice_on(vec![2, 1, 3], &[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &backend)
        .expect("invariant: test backend operation succeeds");
    let x2 = Var::new(x2_val, true).expect("invariant: test backend operation succeeds");

    let y2 = coeus_autograd::squeeze(&x2, Some(1)).expect("invariant: test operation succeeds");
    assert_eq!(y2.tensor.shape(), &[2, 3]);

    let grad_out2 = Tensor::from_slice_on(
        vec![2, 3],
        &[10.0f32, 20.0, 30.0, 40.0, 50.0, 60.0],
        &backend,
    )
    .expect("invariant: test backend operation succeeds");
    y2.backward_with_seed(grad_out2)
        .expect("invariant: valid autograd fixture completes backward");

    let gx2 = x2.grad().unwrap();
    assert_eq!(gx2.shape(), &[2, 1, 3]);
    assert_eq!(gx2.as_slice(), &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0]);

    // Test Squeeze (all axes): [1, 2, 1, 3] -> [2, 3]
    let x3_val = Tensor::from_slice_on(
        vec![1, 2, 1, 3],
        &[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0],
        &backend,
    )
    .expect("invariant: test backend operation succeeds");
    let x3 = Var::new(x3_val, true).expect("invariant: test backend operation succeeds");

    let y3 = coeus_autograd::squeeze(&x3, None).expect("invariant: test operation succeeds");
    assert_eq!(y3.tensor.shape(), &[2, 3]);

    let grad_out3 = Tensor::from_slice_on(
        vec![2, 3],
        &[10.0f32, 20.0, 30.0, 40.0, 50.0, 60.0],
        &backend,
    )
    .expect("invariant: test backend operation succeeds");
    y3.backward_with_seed(grad_out3)
        .expect("invariant: valid autograd fixture completes backward");

    let gx3 = x3.grad().unwrap();
    assert_eq!(gx3.shape(), &[1, 2, 1, 3]);
    assert_eq!(gx3.as_slice(), &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0]);
}

#[test]
fn structural_gradients_preserve_untouched_parent_regions() {
    let backend = MoiraiBackend::new();

    let sliced_input = Var::new(
        Tensor::from_slice_on([4], &[1.0_f32, 2.0, 3.0, 4.0], &backend)
            .expect("invariant: test backend operation succeeds"),
        true,
    )
    .expect("invariant: test backend operation succeeds");
    let sliced = coeus_autograd::slice(&sliced_input, &[(1, 3)])
        .expect("invariant: test operation succeeds");
    coeus_autograd::sum(&sliced)
        .expect("invariant: test operation succeeds")
        .backward()
        .expect("slice backward");
    assert_eq!(
        sliced_input
            .grad()
            .expect("slice input gradient")
            .as_slice(),
        &[0.0, 1.0, 1.0, 0.0]
    );

    let split_input = Var::new(
        Tensor::from_slice_on([4], &[1.0_f32, 2.0, 3.0, 4.0], &backend)
            .expect("invariant: test backend operation succeeds"),
        true,
    )
    .expect("invariant: test backend operation succeeds");
    let chunks =
        coeus_autograd::split(&split_input, 2, 0).expect("invariant: test operation succeeds");
    coeus_autograd::sum(&chunks[1])
        .expect("invariant: test operation succeeds")
        .backward()
        .expect("split backward");
    assert_eq!(
        split_input.grad().expect("split input gradient").as_slice(),
        &[0.0, 0.0, 1.0, 1.0]
    );

    let left = Var::new(
        Tensor::from_slice_on([2], &[1.0_f32, 2.0], &backend)
            .expect("invariant: test backend operation succeeds"),
        true,
    )
    .expect("invariant: test backend operation succeeds");
    let right = Var::new(
        Tensor::from_slice_on([2], &[3.0_f32, 4.0], &backend)
            .expect("invariant: test backend operation succeeds"),
        true,
    )
    .expect("invariant: test backend operation succeeds");
    let concatenated =
        coeus_autograd::cat(&[&left, &right], 0).expect("invariant: test operation succeeds");
    concatenated
        .backward_with_seed(
            Tensor::from_slice_on([4], &[10.0_f32, 20.0, 30.0, 40.0], &backend)
                .expect("invariant: test backend operation succeeds"),
        )
        .expect("cat backward");
    assert_eq!(
        left.grad().expect("left gradient").as_slice(),
        &[10.0, 20.0]
    );
    assert_eq!(
        right.grad().expect("right gradient").as_slice(),
        &[30.0, 40.0]
    );
}

/// Verify contiguous() backward is identity — gradient flows through unchanged.
#[test]
fn test_contiguous_backward_is_identity() {
    let backend = MoiraiBackend::new();
    let data = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let x = Var::new(
        Tensor::from_slice_on(vec![2, 3], &data, &backend)
            .expect("invariant: test backend operation succeeds"),
        true,
    )
    .expect("invariant: test backend operation succeeds");
    // Permute to create a non-contiguous view, then force contiguous.
    let y = coeus_autograd::contiguous(
        &coeus_autograd::permute(&x, &[1, 0]).expect("invariant: test operation succeeds"),
    )
    .expect("invariant: test operation succeeds");
    assert_eq!(y.tensor.shape(), &[3, 2]);
    // sum(contiguous(permute(x))).backward() — grad should be all-ones (same as sum backward).
    coeus_autograd::sum(&y)
        .expect("invariant: test operation succeeds")
        .backward()
        .expect("invariant: valid autograd fixture completes backward");
    let gx = x.grad().unwrap();
    assert_eq!(gx.shape(), &[2, 3]);
    // Every element contributed once to the sum, so all grads = 1.
    for &v in gx.as_slice() {
        assert!(
            (v - 1.0).abs() < 1e-6,
            "contiguous bwd grad should be 1.0, got {v}"
        );
    }
}

#[test]
fn test_einsum3_matmul_chain_backward() {
    let backend = MoiraiBackend::new();
    let a = Var::new(
        Tensor::from_slice_on(vec![2, 2], &[1.0f32, 2.0, 3.0, 4.0], &backend)
            .expect("invariant: test backend operation succeeds"),
        true,
    )
    .expect("invariant: test backend operation succeeds");
    let b = Var::new(
        Tensor::from_slice_on(vec![2, 2], &[5.0f32, 6.0, 7.0, 8.0], &backend)
            .expect("invariant: test backend operation succeeds"),
        true,
    )
    .expect("invariant: test backend operation succeeds");
    let c = Var::new(
        Tensor::from_slice_on(vec![2, 2], &[9.0f32, 10.0, 11.0, 12.0], &backend)
            .expect("invariant: test backend operation succeeds"),
        true,
    )
    .expect("invariant: test backend operation succeeds");

    let y =
        coeus_autograd::einsum3("ij,jk,kl->il", &a, &b, &c).expect("valid einsum3 test subscript");
    assert_eq!(y.tensor.shape(), &[2, 2]);
    assert_eq!(y.tensor.as_slice(), &[413.0, 454.0, 937.0, 1030.0]);

    coeus_autograd::sum(&y)
        .expect("invariant: test operation succeeds")
        .backward()
        .expect("invariant: valid autograd fixture completes backward");

    assert_close(
        a.grad().unwrap().as_slice(),
        &[233.0, 317.0, 233.0, 317.0],
        "dA",
    );
    assert_close(
        b.grad().unwrap().as_slice(),
        &[76.0, 92.0, 114.0, 138.0],
        "dB",
    );
    assert_close(
        c.grad().unwrap().as_slice(),
        &[62.0, 62.0, 72.0, 72.0],
        "dC",
    );
}

#[test]
fn einsum_rejects_invalid_contracts_without_panicking() {
    use coeus_autograd::EinsumError;
    use coeus_core::BackendError;

    let backend = MoiraiBackend::new();
    let fixture = |shape: &[usize]| {
        let values = vec![1.0_f32; shape.iter().product()];
        Var::new(
            Tensor::from_slice_on(shape, &values, &backend)
                .expect("invariant: test backend operation succeeds"),
            false,
        )
        .expect("invariant: test backend operation succeeds")
    };
    let matrix = fixture(&[2, 3]);
    let compatible = fixture(&[3, 2]);
    let vector = fixture(&[3]);
    let incompatible = fixture(&[4, 2]);

    assert!(matches!(
        coeus_autograd::einsum("ij,jk->ik->x", &[&matrix, &compatible]),
        Err(EinsumError::MalformedSubscript { .. })
    ));
    assert!(matches!(
        coeus_autograd::einsum("ij,jk->ik", &[&matrix]),
        Err(EinsumError::OperandCountMismatch {
            specified: 2,
            provided: 1,
            ..
        })
    ));
    assert!(matches!(
        coeus_autograd::einsum("ij,jk->ik", &[&vector, &compatible]),
        Err(EinsumError::RankMismatch {
            operand: 0,
            expected: 2,
            actual: 1,
            ..
        })
    ));
    assert!(matches!(
        coeus_autograd::einsum("ij,jk->ik", &[&matrix, &incompatible]),
        Err(EinsumError::ShapeMismatch { .. })
    ));

    let fallback_error = coeus_autograd::einsum("ij,ji->", &[&matrix, &compatible])
        .err()
        .expect("invariant: unsupported fallback contraction returns an error");
    let EinsumError::Backend { source } = fallback_error else {
        panic!("invariant: fallback failures preserve their provider error");
    };
    assert!(matches!(
        source.as_ref().downcast_ref::<BackendError>(),
        Some(BackendError::EinsumUnsupportedPattern {
            operand_count: 2,
            ..
        })
    ));
}

#[test]
fn test_einsum_rejects_empty_subscript_without_panic() {
    use coeus_autograd::EinsumError;

    // "->" parses to empty labels, which are malformed: the subscript
    // check must decline before the last-two-dims swap could underflow
    // `n - 2`, not panic.
    let backend = MoiraiBackend::new();
    let a = Var::new(
        Tensor::from_slice_on(vec![2, 2], &[1.0f32, 2.0, 3.0, 4.0], &backend)
            .expect("invariant: test backend operation succeeds"),
        true,
    )
    .expect("invariant: test backend operation succeeds");
    assert!(matches!(
        coeus_autograd::einsum("->", &[&a]),
        Err(EinsumError::MalformedSubscript { .. })
    ));
}

#[test]
fn test_einsum_rejects_unsupported_arity() {
    use coeus_autograd::EinsumError;

    // Three parts with three Vars passes the count and rank checks but no
    // two-operand branch applies (three-operand contraction is `einsum3`'s
    // entry).
    let backend = MoiraiBackend::new();
    let mk = |v: f32| {
        Var::new(
            Tensor::from_slice_on(vec![2, 2], &[v, v, v, v], &backend)
                .expect("invariant: test backend operation succeeds"),
            true,
        )
        .expect("invariant: test backend operation succeeds")
    };
    let (a, b, c) = (mk(1.0), mk(2.0), mk(3.0));
    assert!(matches!(
        coeus_autograd::einsum("ij,jk,kl->il", &[&a, &b, &c]),
        Err(EinsumError::UnsupportedPattern {
            operand_count: 3,
            ..
        })
    ));
}

#[test]
fn test_einsum_dot_rejects_length_mismatch() {
    use coeus_autograd::EinsumError;

    // Same label, different extents: the contracted-dimension check must
    // report the mismatch instead of letting `mul` broadcast or fail.
    let backend = MoiraiBackend::new();
    let a = Var::new(
        Tensor::from_slice_on(vec![4], &[1.0f32, 2.0, 3.0, 4.0], &backend)
            .expect("invariant: test backend operation succeeds"),
        true,
    )
    .expect("invariant: test backend operation succeeds");
    let b = Var::new(
        Tensor::from_slice_on(vec![3], &[1.0f32, 0.0, 1.0], &backend)
            .expect("invariant: test backend operation succeeds"),
        true,
    )
    .expect("invariant: test backend operation succeeds");
    let Err(EinsumError::ShapeMismatch { left, right, .. }) =
        coeus_autograd::einsum("i,i->", &[&a, &b])
    else {
        panic!("invariant: length mismatch reports ShapeMismatch");
    };
    assert_eq!(left, [4]);
    assert_eq!(right, [3]);
}

#[test]
fn slice_node_backward_handles_shared_grad_out_aliasing_and_zero_grad_overlap() {
    let backend = MoiraiBackend::new();

    // 1. Overlapping multi-consumer slices over ReshapeNode where one slice receives
    //    explicit zero gradient, another stays unseeded (Lazy), and another receives non-zero.
    let x = Var::new(
        Tensor::from_slice_on([6], &[1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0], &backend)
            .expect("invariant: test tensor"),
        true,
    )
    .expect("invariant: test var");
    let r = coeus_autograd::reshape(&x, [2, 3]).expect("reshape");
    let s_lazy = coeus_autograd::slice(&r, &[(0, 2), (0, 2)]).expect("lazy slice");
    let s_zero = coeus_autograd::slice(&r, &[(0, 2), (0, 2)]).expect("zero slice");
    let s_active = coeus_autograd::slice(&r, &[(0, 2), (1, 3)]).expect("active slice");

    let zero_scale = Var::new(
        Tensor::zeros_on([2, 2], &backend).expect("zero_scale"),
        false,
    )
    .expect("zero var");
    let two_scale = Var::new(
        Tensor::from_slice_on([2, 2], &[2.0_f32, 3.0, 4.0, 5.0], &backend).expect("two_scale"),
        false,
    )
    .expect("two var");

    let zero_term = coeus_autograd::mul(&s_zero, &zero_scale).expect("mul zero");
    let active_term = coeus_autograd::mul(&s_active, &two_scale).expect("mul active");
    let loss = coeus_autograd::sum(&coeus_autograd::add(&zero_term, &active_term).expect("add"))
        .expect("sum");
    loss.backward().expect("backward");

    assert!(s_lazy.grad.as_ref().expect("lazy grad").is_lazy());
    assert_eq!(
        x.grad().expect("x grad").as_slice(),
        &[0.0, 2.0, 3.0, 0.0, 4.0, 5.0]
    );

    // 2. Direct SliceNode::backward when `grad_out` is shared (`strong_count > 1`)
    //    AND when `grad_out` shares backing storage with `parent_grad`.
    let shared_parent = Var::new(
        Tensor::from_slice_on([2, 3], &[1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0], &backend)
            .expect("parent"),
        true,
    )
    .expect("parent var");
    let seed_parent =
        Tensor::from_slice_on([2, 3], &[10.0_f32, 20.0, 30.0, 40.0, 50.0, 60.0], &backend)
            .expect("seed_parent");
    shared_parent.set_grad(seed_parent.clone());

    // Keep an extra clone of grad_out (strong_count > 1) and alias parent_grad storage.
    let grad_out_alias = seed_parent.slice(&[(0, 2), (1, 3)]);
    let grad_out_keep = grad_out_alias.clone();
    let sliced_var = coeus_autograd::slice(&shared_parent, &[(0, 2), (1, 3)]).expect("slice");
    sliced_var
        .creator
        .as_ref()
        .expect("slice creator")
        .backward(&grad_out_alias, std::slice::from_ref(&shared_parent.grad))
        .expect("aliased SliceNode::backward");
    assert_eq!(
        shared_parent
            .grad()
            .expect("updated parent grad")
            .as_slice(),
        &[10.0, 40.0, 60.0, 40.0, 100.0, 120.0]
    );
    assert_eq!(
        grad_out_keep.to_contiguous_on(&backend).unwrap().as_slice(),
        &[20.0, 30.0, 50.0, 60.0]
    );
}
