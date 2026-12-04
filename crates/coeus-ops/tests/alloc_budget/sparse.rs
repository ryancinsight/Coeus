use coeus_core::SequentialBackend;
use coeus_ops::dense_to_csr;
use coeus_tensor::Tensor;
use tracing::{info, info_span};

use super::{allocations_during, oracle_guard};

#[test]
fn dense_to_csr_allocates_only_result_buffers() {
    let subscriber = tracing_subscriber::fmt()
        .with_test_writer()
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
        .finish();
    tracing::subscriber::with_default(subscriber, || {
        let _guard = oracle_guard();
        let backend = SequentialBackend::new();
        for [rows, cols] in [[8, 16], [64, 64]] {
            let nnz = rows * cols / 4;
            let input = info_span!("arrange", rows, cols).in_scope(|| {
                let values: Vec<f64> = (0..rows * cols)
                    .map(|i| if i % 4 == 1 { i as f64 } else { 0.0 })
                    .collect();
                Tensor::from_slice_on([cols, rows], &values, &backend)
                    .expect("dense input")
                    .t()
            });
            let convert = || dense_to_csr(&input, &backend).expect("CSR");
            let result_only = || {
                (
                    Tensor::<i64, _>::zeros_on([rows + 1], &backend).expect("row offsets"),
                    Tensor::<f64, _>::zeros_on([nnz], &backend).expect("values"),
                    Tensor::<i64, _>::zeros_on([nnz], &backend).expect("columns"),
                )
            };
            let (csr, conversion_calls, result_calls) =
                info_span!("act", rows, cols).in_scope(|| {
                    drop(convert());
                    drop(result_only());
                    (
                        convert(),
                        allocations_during(convert),
                        allocations_during(result_only),
                    )
                });
            info_span!("assert", rows, cols).in_scope(|| {
                assert_eq!(csr.nnz(), nnz);
                assert_eq!(csr.row_offsets().as_slice()[rows], nnz as i64);
                info!(conversion_calls, result_calls);
                assert_eq!(conversion_calls, result_calls, "conversion heap scratch");
            });
        }
    });
}

#[test]
fn wide_sparse_product_and_adjoint_have_no_per_task_scratch() {
    let subscriber = tracing_subscriber::fmt()
        .with_test_writer()
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
        .finish();
    tracing::subscriber::with_default(subscriber, || {
        let _guard = oracle_guard();
        let backend = SequentialBackend::new();
        let (a, rhs, seed) = info_span!("arrange").in_scope(|| {
            let a = coeus_sparse::CsrTensor::new(
                [3, 1025].into(),
                Tensor::from_slice_on([3], &[2.0f64, -1.0, 4.0], &backend).expect("values"),
                Tensor::from_slice_on([3], &[0i64, 1024, 1024], &backend).expect("columns"),
                Tensor::from_slice_on([4], &[0i64, 2, 2, 3], &backend).expect("offsets"),
            );
            let rhs = Tensor::full_on([1025, 257], 3.0, &backend).expect("RHS");
            let seed = Tensor::full_on([3, 257], 5.0, &backend).expect("seed");
            (a, rhs, seed)
        });
        let product = || coeus_ops::spmm(&a, &rhs, &backend).expect("product");
        let adjoint = || {
            coeus_ops::spmm_backward_dense(
                a.values(),
                a.col_indices(),
                a.row_offsets(),
                a.shape(),
                &seed,
                &backend,
            )
            .expect("adjoint")
        };
        let (product_counts, adjoint_counts, values, gradient) = info_span!("act").in_scope(|| {
            (
                output_budget(product, [3, 257], &backend),
                output_budget(adjoint, [1025, 257], &backend),
                product(),
                adjoint(),
            )
        });
        info_span!("assert").in_scope(|| {
            let row = |value: f64| std::iter::repeat_n(value, 257);
            let expected = row(3.0)
                .chain(row(0.0))
                .chain(row(12.0))
                .collect::<Vec<_>>();
            assert_eq!(values.as_slice(), expected);
            assert_eq!(&gradient.as_slice()[..257], &[10.0; 257]);
            assert!(gradient.as_slice()[257..1024 * 257]
                .iter()
                .all(|&v| v == 0.0));
            assert_eq!(&gradient.as_slice()[1024 * 257..], &[15.0; 257]);
            info!(?product_counts, ?adjoint_counts);
            assert_eq!(product_counts.0, product_counts.1);
            assert_eq!(adjoint_counts.0, adjoint_counts.1);
        });
    });
}

fn output_budget(
    run: impl Fn() -> Tensor<f64, SequentialBackend>,
    shape: [usize; 2],
    backend: &SequentialBackend,
) -> (usize, usize) {
    let result_only = || Tensor::<f64, _>::zeros_on(shape, backend).expect("result");
    drop(run());
    drop(result_only());
    (allocations_during(run), allocations_during(result_only))
}
