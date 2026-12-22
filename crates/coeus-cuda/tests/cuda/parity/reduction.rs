use super::*;

#[test]
fn test_cuda_parity_sum_axis0() {
    let Some((s, c)) = backends() else {
        return;
    };
    let data = (0..12).map(|x| x as f32).collect::<Vec<_>>();
    let x =
        Tensor::from_slice(vec![3, 4], &data).expect("invariant: test backend operation succeeds");
    let cpu = coeus_ops::sum_axis(&x, 0, &s).expect("valid CPU sum axis");
    let gpu = to_cpu(
        &coeus_ops::sum_axis(&to_gpu(&x, &s, &c), 0, &c).expect("valid CUDA sum axis"),
        &c,
        &s,
    );
    assert_parity_tol("sum_axis0", cpu.as_slice(), gpu.as_slice(), CUDA_TOL);
}

#[test]
fn test_cuda_parity_sum_axis1() {
    let Some((s, c)) = backends() else {
        return;
    };
    let data = (0..12).map(|x| x as f32).collect::<Vec<_>>();
    let x =
        Tensor::from_slice(vec![3, 4], &data).expect("invariant: test backend operation succeeds");
    let cpu = coeus_ops::sum_axis(&x, 1, &s).expect("valid CPU sum axis");
    let gpu = to_cpu(
        &coeus_ops::sum_axis(&to_gpu(&x, &s, &c), 1, &c).expect("valid CUDA sum axis"),
        &c,
        &s,
    );
    assert_parity_tol("sum_axis1", cpu.as_slice(), gpu.as_slice(), CUDA_TOL);
}

#[test]
fn test_cuda_parity_mean_axis() {
    let Some((s, c)) = backends() else {
        return;
    };
    let data = (0..12).map(|x| x as f32 * 0.5).collect::<Vec<_>>();
    let x =
        Tensor::from_slice(vec![3, 4], &data).expect("invariant: test backend operation succeeds");
    let cpu = coeus_ops::mean_axis(&x, 1, &s).expect("valid CPU mean axis");
    let gpu = to_cpu(
        &coeus_ops::mean_axis(&to_gpu(&x, &s, &c), 1, &c).expect("valid CUDA mean axis"),
        &c,
        &s,
    );
    assert_parity_tol("mean_axis1", cpu.as_slice(), gpu.as_slice(), CUDA_TOL);
}

#[test]
fn test_cuda_parity_max_axis() {
    let Some((s, c)) = backends() else {
        return;
    };
    let data = vec![
        3.0f32, 1.0, 4.0, 1.5, 2.0, 8.0, 2.0, 0.5, 7.0, 3.0, 5.0, 9.0,
    ];
    let x =
        Tensor::from_slice(vec![3, 4], &data).expect("invariant: test backend operation succeeds");
    let cpu = coeus_ops::max_axis(&x, 1, &s).expect("valid CPU max axis");
    let gpu = to_cpu(
        &coeus_ops::max_axis(&to_gpu(&x, &s, &c), 1, &c).expect("valid CUDA max axis"),
        &c,
        &s,
    );
    assert_parity_tol("max_axis1", cpu.as_slice(), gpu.as_slice(), CUDA_TOL);
}

#[test]
fn test_cuda_parity_min_axis() {
    let Some((s, c)) = backends() else {
        return;
    };
    let data = vec![
        3.0f32, 1.0, 4.0, 1.5, 2.0, 8.0, 0.2, 0.5, 7.0, 3.0, 5.0, -1.0,
    ];
    let x =
        Tensor::from_slice(vec![3, 4], &data).expect("invariant: test backend operation succeeds");
    let cpu = coeus_ops::min_axis(&x, 0, &s).expect("valid CPU min axis");
    let gpu = to_cpu(
        &coeus_ops::min_axis(&to_gpu(&x, &s, &c), 0, &c).expect("valid CUDA min axis"),
        &c,
        &s,
    );
    assert_parity_tol("min_axis0", cpu.as_slice(), gpu.as_slice(), CUDA_TOL);
}

#[test]
fn test_cuda_parity_prod_axis() {
    let Some((s, c)) = backends() else {
        return;
    };
    let data = vec![1.0f32, -2.0, 3.0, 4.0, 0.5, 6.0];
    let x =
        Tensor::from_slice(vec![2, 3], &data).expect("invariant: test backend operation succeeds");
    let cpu = coeus_ops::prod_axis(&x, 1, &s).expect("valid CPU product axis");
    let gpu = to_cpu(
        &coeus_ops::prod_axis(&to_gpu(&x, &s, &c), 1, &c).expect("valid CUDA product axis"),
        &c,
        &s,
    );
    assert_parity_tol("prod_axis1", cpu.as_slice(), gpu.as_slice(), CUDA_TOL);
}

#[test]
fn test_cuda_parity_rank_one_sum() {
    let Some((s, c)) = backends() else {
        return;
    };
    let input = Tensor::from_slice(vec![4], &[1.0f32, 2.0, 3.0, 4.0])
        .expect("invariant: test backend operation succeeds");
    let cpu = coeus_ops::sum_axis(&input, 0, &s).expect("valid CPU rank-one sum");
    let gpu = to_cpu(
        &coeus_ops::sum_axis(&to_gpu(&input, &s, &c), 0, &c).expect("valid CUDA rank-one sum"),
        &c,
        &s,
    );

    assert_eq!(gpu.shape(), &[1]);
    assert_parity_tol("rank-one-sum", cpu.as_slice(), gpu.as_slice(), CUDA_TOL);
}

#[test]
fn test_cuda_parity_rank_one_scan() {
    let Some((s, c)) = backends() else {
        return;
    };
    let input = Tensor::from_slice(vec![4], &[1.0f32, 2.0, 3.0, 4.0])
        .expect("invariant: test backend operation succeeds");
    let cpu = coeus_ops::cumsum(&input, 0).expect("invariant: test operation succeeds");
    let gpu = to_cpu(
        &coeus_ops::cumsum(&to_gpu(&input, &s, &c), 0).expect("invariant: test operation succeeds"),
        &c,
        &s,
    );

    assert_eq!(gpu.shape(), &[4]);
    assert_parity_tol("rank-one-scan", cpu.as_slice(), gpu.as_slice(), CUDA_TOL);
}

#[test]
fn test_cuda_rank_three_reduction_parity_and_noncontiguous_rejection() {
    let Some((s, c)) = backends() else {
        return;
    };
    let data = (0..12).map(|x| x as f32 * 0.25 - 1.0).collect::<Vec<_>>();
    let input = Tensor::from_slice(vec![2, 3, 2], &data)
        .expect("invariant: test backend operation succeeds");
    let gpu_input = to_gpu(&input, &s, &c);

    let cpu = coeus_ops::sum_axis(&input, 1, &s).expect("valid CPU rank-three sum axis");
    let gpu = to_cpu(
        &coeus_ops::sum_axis(&gpu_input, 1, &c).expect("valid CUDA rank-three sum axis"),
        &c,
        &s,
    );
    assert_eq!(gpu.shape(), &[2, 1, 2]);
    assert_parity_tol(
        "rank-three-sum-axis1",
        cpu.as_slice(),
        gpu.as_slice(),
        CUDA_TOL,
    );

    let noncontig = gpu_input.permute(&[1, 0, 2]);
    let error = match coeus_ops::sum_axis(&noncontig, 1, &c) {
        Ok(_) => panic!("non-contiguous rank-three CUDA reduction unexpectedly succeeded"),
        Err(error) => error,
    };

    assert!(
        error.to_string().contains("contiguous"),
        "expected contiguous layout error for non-contiguous rank-3 sum_axis, got: {error}"
    );
}

#[test]
fn test_cuda_parity_cumulative_scans() {
    let Some((s, c)) = backends() else {
        return;
    };
    let data = (1..=6).map(|value| value as f32).collect::<Vec<_>>();
    let x =
        Tensor::from_slice(vec![2, 3], &data).expect("invariant: test backend operation succeeds");
    let gpu_input = to_gpu(&x, &s, &c);

    let cpu_prefix = coeus_ops::cumsum(&x, 1).expect("invariant: test operation succeeds");
    let gpu_prefix = to_cpu(
        &coeus_ops::cumsum(&gpu_input, 1).expect("invariant: test operation succeeds"),
        &c,
        &s,
    );
    assert_parity_tol(
        "cumsum-axis1",
        cpu_prefix.as_slice(),
        gpu_prefix.as_slice(),
        CUDA_TOL,
    );

    let cpu_suffix = coeus_ops::suffix_sum(&x, 0).expect("invariant: test operation succeeds");
    let gpu_suffix = to_cpu(
        &coeus_ops::suffix_sum(&gpu_input, 0).expect("invariant: test operation succeeds"),
        &c,
        &s,
    );
    assert_parity_tol(
        "suffix-sum-axis0",
        cpu_suffix.as_slice(),
        gpu_suffix.as_slice(),
        CUDA_TOL,
    );

    let cpu_prefix_product =
        coeus_ops::cumprod(&x, 1, &s).expect("invariant: test operation succeeds");
    let gpu_prefix_product = to_cpu(
        &coeus_ops::cumprod(&gpu_input, 1, &c).expect("invariant: test operation succeeds"),
        &c,
        &s,
    );
    assert_parity_tol(
        "cumprod-axis1",
        cpu_prefix_product.as_slice(),
        gpu_prefix_product.as_slice(),
        CUDA_TOL,
    );

    let cpu_suffix_product =
        coeus_ops::suffix_prod(&x, 0, &s).expect("invariant: test operation succeeds");
    let gpu_suffix_product = to_cpu(
        &coeus_ops::suffix_prod(&gpu_input, 0, &c).expect("invariant: test operation succeeds"),
        &c,
        &s,
    );
    assert_parity_tol(
        "suffix-prod-axis0",
        cpu_suffix_product.as_slice(),
        gpu_suffix_product.as_slice(),
        CUDA_TOL,
    );
}

// Matmul.
