use coeus_core::{BackendError, SequentialBackend, Shape};
use coeus_ops::{spmm, spmm_backward_dense, spmm_backward_values};
use coeus_sparse::CsrTensor;
use coeus_tensor::Tensor;
use tracing::info_span;

type Cpu<T> = Tensor<T, SequentialBackend>;

fn trace(run: impl FnOnce()) {
    let subscriber = tracing_subscriber::fmt()
        .with_test_writer()
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
        .finish();
    tracing::subscriber::with_default(subscriber, run);
}

#[test]
fn values_adjoint_rejects_wrong_contracting_extent() {
    trace(|| {
        let (columns, offsets, rhs, gradient) = info_span!("arrange").in_scope(|| {
            (
                Cpu::from_slice([1], &[0i64]).expect("column zero"),
                Cpu::from_slice([2], &[0i64, 1]).expect("one row"),
                Cpu::from_slice([1, 2], &[4.0, 5.0]).expect("wrong RHS row count"),
                Cpu::from_slice([1, 2], &[2.0, 3.0]).expect("seed"),
            )
        });
        let result = info_span!("act").in_scope(|| {
            spmm_backward_values(
                &columns,
                &offsets,
                &[1, 2],
                &rhs,
                &gradient,
                &SequentialBackend::new(),
            )
        });
        info_span!("assert").in_scope(|| {
            let Err(BackendError::ShapeMismatch {
                operation,
                lhs,
                rhs,
            }) = result
            else {
                panic!("the sparse width requires two RHS rows");
            };
            assert_eq!(operation, "sparse-dense values backward");
            assert_eq!(lhs, [1, 2]);
            assert_eq!(rhs, [2, 2]);
        });
    });
}

fn transposed_view(width: usize, sample: impl Fn(usize, usize) -> f64) -> Cpu<f64> {
    let mut physical = vec![99.0; 3];
    for col in 0..width {
        physical.extend((0..3).map(|row| sample(row, col)));
    }
    Cpu::from_slice([width + 1, 3], &physical)
        .expect("matrix")
        .t()
        .slice(&[(0, 3), (1, width + 1)])
}

#[test]
fn products_and_adjoints_on_offset_transposes_match_exact_dense_formulas() {
    trace(|| {
        let width = 35;
        let b = |row, col| {
            let j = col as f64;
            [j - 9.0, 3.0 - j, 2.0 * j + 1.0][row]
        };
        let seed = |row, col| {
            let j = col as f64;
            [j - 2.0, 3.0 - j, 1.0 + j][row]
        };
        let (a, rhs, gradient) = info_span!("arrange").in_scope(|| {
            let a = CsrTensor::new(
                Shape::from([3, 3]),
                Cpu::from_slice([4], &[2.0, -1.0, 4.0, 3.0]).expect("values"),
                Cpu::from_slice([4], &[1i64, 1, 0, 2]).expect("columns"),
                Cpu::from_slice([4], &[0i64, 3, 3, 4]).expect("offsets"),
            );
            (a, transposed_view(width, b), transposed_view(width, seed))
        });
        let (product, dv, db) = info_span!("act").in_scope(|| {
            let backend = SequentialBackend::new();
            (
                spmm(&a, &rhs, &backend).expect("strided product"),
                spmm_backward_values(
                    a.col_indices(),
                    a.row_offsets(),
                    a.shape(),
                    &rhs,
                    &gradient,
                    &backend,
                )
                .expect("strided values gradient"),
                spmm_backward_dense(
                    a.values(),
                    a.col_indices(),
                    a.row_offsets(),
                    a.shape(),
                    &gradient,
                    &backend,
                )
                .expect("strided dense gradient"),
            )
        });
        info_span!("assert").in_scope(|| {
            let dense_row_product = |row, j| [4.0 * b(0, j) + b(1, j), 0.0, 3.0 * b(2, j)][row];
            let dense_row_gradient = |row, j| [4.0 * seed(0, j), seed(0, j), 3.0 * seed(2, j)][row];
            assert_eq!(product.shape(), &[3, width]);
            assert_eq!(product.as_slice(), logical(width, dense_row_product));
            assert_eq!(db.shape(), &[3, width]);
            assert_eq!(db.as_slice(), logical(width, dense_row_gradient));
            let value_dot = |row, col| (0..width).map(|j| seed(row, j) * b(col, j)).sum::<f64>();
            assert_eq!(
                dv.as_slice(),
                &[
                    value_dot(0, 1),
                    value_dot(0, 1),
                    value_dot(0, 0),
                    value_dot(2, 2)
                ]
            );
        });
    });
}

fn logical(width: usize, formula: impl Fn(usize, usize) -> f64) -> Vec<f64> {
    let mut result = Vec::with_capacity(3 * width);
    for row in 0..3 {
        result.extend((0..width).map(|col| formula(row, col)));
    }
    result
}

#[test]
fn moirai_dense_adjoint_keeps_wide_tiles_disjoint() {
    trace(|| {
        use coeus_core::MoiraiBackend;
        let width = 131_079;
        let (values, columns, offsets, seed, backend) = info_span!("arrange").in_scope(|| {
            let backend = MoiraiBackend::new();
            let values = Tensor::from_slice_on([2], &[-2.0f64, 3.0], &backend).expect("values");
            let columns = Tensor::from_slice_on([2], &[0i64, 1], &backend).expect("columns");
            let offsets = Tensor::from_slice_on([2], &[0i64, 2], &backend).expect("offsets");
            let input: Vec<_> = (0..width).map(|i| (i % 13) as f64 - 6.0).collect();
            let seed = Tensor::from_slice_on([1, width], &input, &backend).expect("seed");
            (values, columns, offsets, seed, backend)
        });
        let result = info_span!("act").in_scope(|| {
            spmm_backward_dense(&values, &columns, &offsets, &[1, 2], &seed, &backend)
                .expect("wide adjoint")
        });
        info_span!("assert").in_scope(|| {
            assert_eq!(result.shape(), &[2, width]);
            for (row, scale) in result.as_slice().chunks_exact(width).zip([-2.0, 3.0]) {
                for (index, &actual) in row.iter().enumerate() {
                    assert_eq!(actual, scale * ((index % 13) as f64 - 6.0));
                }
            }
        });
    });
}

#[test]
fn zero_width_keeps_stored_value_gradient_slots() {
    trace(|| {
        let (a, b, seed) = info_span!("arrange").in_scope(|| {
            (
                CsrTensor::new(
                    [2, 3].into(),
                    Cpu::from_slice([1], &[-5.0f64]).expect("value"),
                    Cpu::from_slice([1], &[2i64]).expect("column"),
                    Cpu::from_slice([3], &[0i64, 1, 1]).expect("row offsets"),
                ),
                Cpu::from_slice([3, 0], &[]).expect("empty dense operand"),
                Cpu::from_slice([2, 0], &[]).expect("empty seed"),
            )
        });
        let (c, dv, db) = info_span!("act").in_scope(|| {
            let backend = SequentialBackend::new();
            (
                spmm(&a, &b, &backend).expect("product"),
                spmm_backward_values(
                    a.col_indices(),
                    a.row_offsets(),
                    a.shape(),
                    &b,
                    &seed,
                    &backend,
                )
                .expect("stored-value gradient"),
                spmm_backward_dense(
                    a.values(),
                    a.col_indices(),
                    a.row_offsets(),
                    a.shape(),
                    &seed,
                    &backend,
                )
                .expect("dense gradient"),
            )
        });
        info_span!("assert").in_scope(|| {
            assert_eq!(c.shape(), &[2, 0]);
            assert_eq!(db.shape(), &[3, 0]);
            assert!(c.as_slice().is_empty());
            assert!(db.as_slice().is_empty());
            assert_eq!(dv.as_slice(), &[0.0]);
        });
    });
}
