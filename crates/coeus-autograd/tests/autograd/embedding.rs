use coeus_autograd::{embedding, Var};
use coeus_core::MoiraiBackend;
use coeus_tensor::Tensor;

#[test]
fn test_embedding_autograd() {
    let backend = MoiraiBackend::new();

    // Weight matrix of shape [3, 2]
    let w_data = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let w_tensor = Tensor::from_slice_on(vec![3, 2], &w_data, &backend)
        .expect("invariant: test backend operation succeeds");
    let weight = Var::new(w_tensor, true).expect("invariant: test backend operation succeeds");

    // Indices of shape [2, 2]
    let idx_data = vec![0i32, 2, 1, 0];
    let indices = Tensor::from_slice_on(vec![2, 2], &idx_data, &backend)
        .expect("invariant: test backend operation succeeds");

    let y = embedding(&weight, &indices).expect("invariant: test operation succeeds");
    assert_eq!(y.tensor.shape(), &[2, 2, 2]);
    let y_slice = y.tensor.as_slice();
    assert_eq!(y_slice, &[1.0, 2.0, 5.0, 6.0, 3.0, 4.0, 1.0, 2.0]);

    let grad_out_data = vec![1.0f32, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0];
    let grad_out = Tensor::from_slice_on(vec![2, 2, 2], &grad_out_data, &backend)
        .expect("invariant: test backend operation succeeds");
    y.backward_with_seed(grad_out)
        .expect("invariant: valid autograd fixture completes backward");

    let gw = weight.grad().unwrap();
    let gw_slice = gw.as_slice();
    assert_eq!(gw_slice, &[5.0, 5.0, 3.0, 3.0, 2.0, 2.0]);
}

#[test]
fn embedding_device_padding_idx_duplicates_and_oob_rejection() {
    use coeus_autograd::{embedding_device, embedding_with_padding_idx};

    let backend = MoiraiBackend::new();
    let weight_t = Tensor::from_slice_on(
        [4, 3],
        &[
            1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ],
        &backend,
    )
    .expect("weight");
    let w_ref = Var::new(weight_t.clone(), true).expect("w_ref");
    let w_dev = Var::new(weight_t, true).expect("w_dev");

    let idx_u32 = Tensor::from_slice_on([2, 3], &[2_u32, 0, 2, 3, 2, 0], &backend).expect("idx");
    let out_ref =
        embedding_with_padding_idx(&w_ref, &idx_u32, Some(0)).expect("embedding_with_padding_idx");
    let out_dev = embedding_device(&w_dev, &idx_u32, Some(0)).expect("embedding_device");
    assert_eq!(out_dev.tensor.as_slice(), out_ref.tensor.as_slice());

    let seed = Tensor::from_slice_on(
        [2, 3, 3],
        &(1..=18).map(|v| v as f32 * 0.5).collect::<Vec<_>>(),
        &backend,
    )
    .expect("seed");
    out_ref.backward_with_seed(seed.clone()).expect("bwd ref");
    out_dev.backward_with_seed(seed).expect("bwd dev");
    assert_eq!(
        w_dev.grad().expect("dev grad").as_slice(),
        w_ref.grad().expect("ref grad").as_slice()
    );
    // Row 0 is padding_idx -> zero gradient; Row 1 untouched -> zero gradient.
    assert_eq!(&w_dev.grad().unwrap().as_slice()[0..6], &[0.0; 6]);

    // OOB token index in forward returns Err cleanly.
    let bad_idx = Tensor::from_slice_on([2], &[1_u32, 4], &backend).expect("bad_idx");
    assert!(embedding_device(&w_dev, &bad_idx, Some(0)).is_err());
    // OOB padding_idx returns Err cleanly.
    let ok_idx = Tensor::from_slice_on([2], &[1_u32, 2], &backend).expect("ok_idx");
    assert!(embedding_device(&w_dev, &ok_idx, Some(4)).is_err());
}
