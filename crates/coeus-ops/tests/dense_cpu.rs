use coeus_core::{BackendError, CpuAddressableStorageMut, MoiraiBackend, SequentialBackend};
use coeus_ops::{
    cumprod, cumsum, matmul, matmul_accumulate, mean_axis, suffix_prod, suffix_sum, sum_axis,
    BackendOps,
};
use coeus_tensor::Tensor;
use tracing::info_span;

fn on_cpu_backends(check: impl FnOnce(SequentialBackend, MoiraiBackend)) {
    let subscriber = tracing_subscriber::fmt()
        .with_test_writer()
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
        .finish();
    tracing::subscriber::with_default(subscriber, || {
        check(SequentialBackend::new(), MoiraiBackend::new());
    });
}

fn check_strided_matmul<B>(backend: &B)
where
    B: BackendOps<f64, Error = BackendError> + Default,
    B::DeviceBuffer<f64>: CpuAddressableStorageMut<f64>,
{
    let (a, b, mut out) = info_span!("arrange").in_scope(|| {
        let a = Tensor::from_slice_on(
            [2, 3, 2],
            &[1., 4., 2., 5., 3., 6., 7., -3., 8., -2., 9., -1.],
            backend,
        )
        .expect("left")
        .t_nd();
        let b = Tensor::from_slice_on([2, 3], &[1., 2., -1., 3., 0., 4.], backend)
            .expect("right")
            .t();
        let out = Tensor::from_slice_on(
            [2, 2, 2],
            &[100., 10., 200., 20., 300., 30., 400., 40.],
            backend,
        )
        .expect("destination")
        .t_nd();
        (a, b, out)
    });
    let (result, accumulated) = info_span!("act").in_scope(|| {
        let product = matmul(&a, &b, backend).expect("strided batch product");
        matmul_accumulate(&a, &b, &mut out, backend).expect("strided accumulation");
        (product, out.to_vec_on(backend).expect("logical output"))
    });
    info_span!("assert").in_scope(|| {
        assert_eq!(result.shape(), &[2, 2, 2]);
        assert_eq!(result.as_slice(), &[2., 15., 8., 36., 14., 57., -6., -13.]);
        assert_eq!(accumulated, &[102., 215., 18., 56., 314., 457., 24., 27.]);
    });
}

#[test]
fn batched_matmul_honors_operand_and_destination_strides() {
    on_cpu_backends(|seq, moirai| {
        check_strided_matmul(&seq);
        check_strided_matmul(&moirai);
    });
}

fn check_batch_axes<B>(backend: &B)
where
    B: BackendOps<f64, Error = BackendError> + Default,
    B::DeviceBuffer<f64>: CpuAddressableStorageMut<f64>,
{
    let (a, empty, b) = info_span!("arrange").in_scope(|| {
        let a = Tensor::from_slice_on(
            [3, 2, 1, 2],
            &[1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.],
            backend,
        )
        .expect("left")
        .permute(&[1, 0, 2, 3]);
        let empty = Tensor::from_slice_on([0, 1, 2], &[], backend).expect("empty batch");
        let b = Tensor::from_slice_on([2, 1], &[2., -1.], backend).expect("right");
        (a, empty, b)
    });
    let (c, empty_c) = info_span!("act").in_scope(|| {
        (
            matmul(&a, &b, backend).expect("permuted batch"),
            matmul(&empty, &b, backend).expect("empty batch"),
        )
    });
    info_span!("assert").in_scope(|| {
        assert_eq!(c.shape(), &[2, 3, 1, 1]);
        assert_eq!(c.as_slice(), &[0., 4., 8., 2., 6., 10.]);
        assert_eq!(empty_c.shape(), &[0, 1, 1]);
        assert!(empty_c.as_slice().is_empty());
    });
}

#[test]
fn flattened_batch_walk_preserves_permuted_and_empty_axes() {
    on_cpu_backends(|seq, moirai| {
        check_batch_axes(&seq);
        check_batch_axes(&moirai);
    });
}

fn check_reductions<B>(backend: &B)
where
    B: BackendOps<f64, Error = BackendError> + Default,
    B::DeviceBuffer<f64>: CpuAddressableStorageMut<f64>,
{
    let (a, empty, tie) = info_span!("arrange").in_scope(|| {
        let a = Tensor::from_slice_on(
            [3, 4],
            &[99., 1., 2., 3., 99., -2., 4., 1., 99., 3., -1., 2.],
            backend,
        )
        .expect("matrix")
        .t()
        .slice(&[(1, 4), (0, 3)]);
        let empty = Tensor::from_slice_on([2, 0, 3], &[], backend).expect("empty axis");
        let tie = Tensor::from_slice_on([3], &[2.0f64.powi(53), 1., -2.0f64.powi(53)], backend)
            .expect("midpoint");
        (a, empty, tie)
    });
    let (sum, mean, scans, empty_sum, empty_scan, rejected, tie_sum, tie_scan) = info_span!("act")
        .in_scope(|| {
            (
                sum_axis(&a, 0, backend).expect("sum"),
                mean_axis(&a, 0, backend).expect("mean"),
                [
                    cumsum(&a, 0).expect("prefix sum"),
                    suffix_sum(&a, 0).expect("suffix sum"),
                    cumprod(&a, 0, backend).expect("prefix product"),
                    suffix_prod(&a, 0, backend).expect("suffix product"),
                ],
                sum_axis(&empty, 1, backend).expect("empty identity"),
                cumsum(&empty, 1).expect("empty scan"),
                sum_axis(&a, 2, backend),
                sum_axis(&tie, 0, backend).expect("midpoint reduction"),
                cumsum(&tie, 0).expect("midpoint scan"),
            )
        });
    info_span!("assert").in_scope(|| {
        assert_eq!(sum.shape(), &[1, 3]);
        assert_eq!(sum.as_slice(), &[6., 3., 4.]);
        assert_eq!(mean.as_slice(), &[2., 1., 4. / 3.]);
        let expected = [
            [1., -2., 3., 3., 2., 2., 6., 3., 4.],
            [6., 3., 4., 5., 5., 1., 3., 1., 2.],
            [1., -2., 3., 2., -8., -3., 6., -8., -6.],
            [6., -8., -6., 6., 4., -2., 3., 1., 2.],
        ];
        for (scan, expected) in scans.iter().zip(expected) {
            assert_eq!(scan.shape(), &[3, 3]);
            assert_eq!(scan.as_slice(), &expected);
        }
        assert_eq!(empty_sum.shape(), &[2, 1, 3]);
        assert_eq!(empty_sum.as_slice(), &[0.; 6]);
        assert_eq!(empty_scan.shape(), &[2, 0, 3]);
        assert!(empty_scan.as_slice().is_empty());
        assert!(matches!(
            rejected,
            Err(BackendError::AxisOutOfRange {
                operation: "sum_axis",
                axis: 2,
                rank: 2
            })
        ));
        // The scan adds in axis order: the first rounded sum lands at
        // the even endpoint and the final subtraction is exact.
        let midpoint = 2.0f64.powi(53);
        assert_eq!(
            tie_scan
                .as_slice()
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            [midpoint.to_bits(), midpoint.to_bits(), 0.0f64.to_bits()]
        );
        // The contiguous reduction may group lanes differently. Summing
        // either large value with 1 first, or canceling the large pair
        // first, produces exactly 0 or 1 under ties-to-even.
        assert!([0.0f64.to_bits(), 1.0f64.to_bits()].contains(&tie_sum.as_slice()[0].to_bits()));
    });
}

#[test]
fn axis_reductions_and_scans_match_numeric_contracts_on_both_backends() {
    on_cpu_backends(|seq, moirai| {
        check_reductions(&seq);
        check_reductions(&moirai);
    });
}

fn check_rank_and_alias<B>(backend: &B)
where
    B: BackendOps<f64, Error = BackendError> + Default,
    B::DeviceBuffer<f64>: CpuAddressableStorageMut<f64>,
{
    let (a, b, mut out, rank_six, rank_seven, empty_a, empty_b) =
        info_span!("arrange").in_scope(|| {
            let a = Tensor::from_slice_on([2, 1, 1], &[2., 3.], backend).expect("lhs");
            let b = Tensor::from_slice_on([1, 1], &[4.], backend).expect("rhs");
            let out = Tensor::from_slice_on([2, 1, 1], &[8., 9.], backend)
                .expect("destination")
                .slice(&[(0, 1), (0, 1), (0, 1)])
                .broadcast([2, 1, 1]);
            let rank_six =
                Tensor::from_slice_on([1, 1, 1, 2, 1, 3], &[1., 4., 2., -2., 3., 8.], backend)
                    .expect("largest supported rank");
            let rank_seven = Tensor::from_slice_on([1, 1, 1, 1, 1, 1, 1], &[-1.], backend)
                .expect("unsupported reduction rank");
            let empty_a = Tensor::from_slice_on([2, 0], &[], backend).expect("zero contraction");
            let empty_b = Tensor::from_slice_on([0, 3], &[], backend).expect("zero contraction");
            (a, b, out, rank_six, rank_seven, empty_a, empty_b)
        });
    let (aliased, high_sum, unsupported, empty_product) = info_span!("act").in_scope(|| {
        (
            matmul_accumulate(&a, &b, &mut out, backend),
            sum_axis(&rank_six, 3, backend).expect("rank six reduction"),
            sum_axis(&rank_seven, 6, backend),
            matmul(&empty_a, &empty_b, backend).expect("empty contraction"),
        )
    });
    info_span!("assert").in_scope(|| {
        assert!(matches!(aliased, Err(BackendError::AliasedLayout { operation: "matmul_accumulate" })));
        assert_eq!(out.to_vec_on(backend).expect("unchanged aliased view"), &[8., 8.]);
        assert_eq!(high_sum.shape(), &[1, 1, 1, 1, 1, 3]);
        assert_eq!(high_sum.as_slice(), &[-1., 7., 10.]);
        assert!(matches!(unsupported, Err(BackendError::Storage { operation: "reduction", reason }) if reason.contains("rank 1..=6")));
        assert_eq!(empty_product.shape(), &[2, 3]);
        assert_eq!(empty_product.as_slice(), &[0.; 6]);
    });
}

#[test]
fn dense_cpu_rank_boundaries_and_aliased_output_are_explicit() {
    on_cpu_backends(|seq, moirai| {
        check_rank_and_alias(&seq);
        check_rank_and_alias(&moirai);
    });
}
