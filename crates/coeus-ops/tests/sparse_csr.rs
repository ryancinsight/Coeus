use coeus_core::{BackendError, SequentialBackend, Shape};
use coeus_ops::{coo_to_csr, coo_to_dense, csr_to_dense, dense_to_csr, spmv};
use coeus_sparse::{CooTensor, CsrTensor};
use coeus_tensor::Tensor;
use tracing::info_span;

type CpuTensor<T> = Tensor<T, SequentialBackend>;

fn trace(test: impl FnOnce()) {
    let subscriber = tracing_subscriber::fmt()
        .with_test_writer()
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
        .finish();
    tracing::subscriber::with_default(subscriber, test);
}

#[test]
fn csr_densification_accumulates_duplicates_in_storage_order() {
    trace(|| {
        let (coo, backend) = info_span!("arrange").in_scope(|| {
            let midpoint = 2.0f64.powi(53);
            let indices = CpuTensor::from_slice([2, 5], &[2i64, 0, 0, 2, 0, 0, 1, 1, 0, 1])
                .expect("COO coordinates");
            let values = CpuTensor::from_slice([5], &[4.0, midpoint, 1.0, -1.0, -midpoint])
                .expect("COO values");
            (
                CooTensor::new(Shape::from([4, 3]), indices, values),
                SequentialBackend::new(),
            )
        });
        let (csr, dense_coo, dense_csr, product) = info_span!("act").in_scope(|| {
            let csr = coo_to_csr(&coo, &backend).expect("COO to CSR");
            let dense_coo = coo_to_dense(&coo, &backend).expect("dense COO");
            let dense_csr = csr_to_dense(&csr, &backend).expect("dense CSR");
            let x = CpuTensor::from_slice([3], &[2.0, 1.0, -3.0]).expect("vector");
            let product = spmv(&csr, &x, &backend).expect("SpMV");
            (csr, dense_coo, dense_csr, product)
        });
        info_span!("assert").in_scope(|| {
            assert_eq!(csr.row_offsets().as_slice(), &[0, 3, 3, 5, 5]);
            assert_eq!(csr.col_indices().as_slice(), &[1, 1, 1, 0, 0]);
            let dense = &[0., 0., 0., 0., 0., 0., 3., 0., 0., 0., 0., 0.];
            assert_eq!(dense_coo.as_slice(), dense);
            assert_eq!(dense_csr.as_slice(), dense);
            assert_eq!(product.as_slice(), &[0., 0., 6., 0.]);
        });
    });
}

#[test]
fn dense_csr_preserves_logical_order_for_sliced_transposes() {
    trace(|| {
        let (dense, backend) = info_span!("arrange").in_scope(|| {
            let dense = CpuTensor::from_slice(
                [3, 6],
                &[
                    99., 0., 0., 4., 0., 99., 99., 2., 0., -3., 0., 99., 99., 0., 0., 5., 0., 99.,
                ],
            )
            .expect("dense tensor")
            .t()
            .slice(&[(1, 5), (0, 3)]);
            (dense, SequentialBackend::new())
        });
        let (csr, restored) = info_span!("act").in_scope(|| {
            let csr = dense_to_csr(&dense, &backend).expect("direct CSR");
            let restored = csr_to_dense(&csr, &backend).expect("restored dense");
            (csr, restored)
        });
        info_span!("assert").in_scope(|| {
            assert_eq!(csr.shape().as_ref(), &[4, 3]);
            assert_eq!(csr.values().as_slice(), &[2., 4., -3., 5.]);
            assert_eq!(csr.col_indices().as_slice(), &[1, 0, 1, 2]);
            assert_eq!(csr.row_offsets().as_slice(), &[0, 1, 1, 4, 4]);
            assert_eq!(
                restored.as_slice(),
                &[0., 2., 0., 0., 0., 0., 4., -3., 5., 0., 0., 0.]
            );
        });
    });
}

#[test]
fn dense_csr_emits_all_row_offsets_for_empty_and_broadcast_views() {
    trace(|| {
        let (empty, broadcast, backend) = info_span!("arrange").in_scope(|| {
            (
                CpuTensor::<f64>::from_slice([3, 0], &[]).expect("empty tensor"),
                CpuTensor::from_slice([2, 1], &[0.0, -7.0])
                    .expect("tensor")
                    .broadcast([2, 3]),
                SequentialBackend::new(),
            )
        });
        let (empty, broadcast) = info_span!("act").in_scope(|| {
            (
                dense_to_csr(&empty, &backend).expect("empty CSR"),
                dense_to_csr(&broadcast, &backend).expect("broadcast CSR"),
            )
        });
        info_span!("assert").in_scope(|| {
            assert_eq!(empty.row_offsets().as_slice(), &[0, 0, 0, 0]);
            assert!(empty.values().as_slice().is_empty());
            assert_eq!(broadcast.row_offsets().as_slice(), &[0, 0, 3]);
            assert_eq!(broadcast.col_indices().as_slice(), &[0, 1, 2]);
            assert_eq!(broadcast.values().as_slice(), &[-7.0; 3]);
        });
    });
}

#[test]
fn csr_densification_keeps_typed_column_errors() {
    trace(|| {
        let (csr, backend) = info_span!("arrange").in_scope(|| {
            let values = CpuTensor::from_slice([1], &[5.0]).expect("values");
            let columns = CpuTensor::from_slice([1], &[3i64]).expect("columns");
            let rows = CpuTensor::from_slice([2], &[0i64, 1]).expect("row offsets");
            (
                CsrTensor::new(Shape::from([1, 3]), values, columns, rows),
                SequentialBackend::new(),
            )
        });
        let result = info_span!("act").in_scope(|| csr_to_dense(&csr, &backend));
        info_span!("assert").in_scope(|| {
            assert!(matches!(
                result,
                Err(BackendError::IndexOutOfRange {
                    operation: "CSR to dense conversion",
                    position: 0,
                    index: 3,
                    bound: 3,
                })
            ));
        });
    });
}
