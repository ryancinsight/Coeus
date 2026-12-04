use coeus_autograd::{sparse_matmul, sparse_matmul_coo, Var};
use coeus_core::{SequentialBackend, Shape};
use coeus_tensor::Tensor;
use tracing::info_span;

type Cpu<T> = Tensor<T, SequentialBackend>;

#[test]
fn both_sparse_formats_track_duplicate_value_slots_and_strided_dense_gradients() {
    let subscriber = tracing_subscriber::fmt()
        .with_test_writer()
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
        .finish();
    tracing::subscriber::with_default(subscriber, || {
        for coo in [false, true] {
            let (values, rhs, seed, coordinates, columns, offsets) = info_span!("arrange", coo)
                .in_scope(|| {
                    let entries = if coo {
                        [3., 2., 4., -1.]
                    } else {
                        [4., 2., -1., 3.]
                    };
                    let values = Var::new(Cpu::from_slice([4], &entries).expect("entries"), true)
                        .expect("tracked values");
                    let rhs = Cpu::from_slice([2, 3], &[1., 3., 7., 2., 5., 11.])
                        .expect("RHS")
                        .t();
                    let rhs = Var::new(rhs, true).expect("tracked RHS");
                    let seed = Cpu::from_slice([2, 3], &[2., 7., 3., -1., 9., 4.])
                        .expect("seed")
                        .t();
                    let coordinates = Cpu::from_slice([2, 4], &[2i64, 0, 0, 0, 2, 1, 0, 1])
                        .expect("COO coordinates");
                    let columns = Cpu::from_slice([4], &[0i64, 1, 1, 2]).expect("CSR columns");
                    let offsets = Cpu::from_slice([4], &[0i64, 3, 3, 4]).expect("CSR offsets");
                    (values, rhs, seed, coordinates, columns, offsets)
                });
            let output = info_span!("act", coo).in_scope(|| {
                let shape = Shape::from([3, 3]);
                let output = if coo {
                    sparse_matmul_coo(&values, &coordinates, shape, &rhs).expect("COO product")
                } else {
                    sparse_matmul(&values, &columns, &offsets, shape, &rhs).expect("CSR product")
                };
                output.backward_with_seed(seed).expect("sparse backward");
                output
            });
            info_span!("assert", coo).in_scope(|| {
                assert_eq!(output.tensor.shape(), &[3, 2]);
                assert_eq!(output.tensor.as_slice(), &[7., 13., 0., 0., 21., 33.]);
                let expected = if coo {
                    [65., 1., 0., 1.]
                } else {
                    [0., 1., 1., 65.]
                };
                assert_eq!(values.grad().expect("value gradient").as_slice(), &expected);
                assert_eq!(
                    rhs.grad().expect("dense gradient").as_slice(),
                    &[8., -4., 2., -1., 9., 12.]
                );
            });
        }
    });
}
