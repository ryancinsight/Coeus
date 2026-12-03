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
