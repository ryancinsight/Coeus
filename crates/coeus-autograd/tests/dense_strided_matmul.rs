use coeus_autograd::{matmul, Var};
use coeus_core::{CpuAddressableStorageMut, MoiraiBackend, SequentialBackend};
use coeus_ops::BackendOps;
use coeus_tensor::Tensor;
use tracing::info_span;

fn exercise<B>(backend: &B)
where
    B: BackendOps<f64> + Default,
    B::DeviceBuffer<f64>: CpuAddressableStorageMut<f64>,
{
    for shared_rhs in [false, true] {
        let (a, b, seed) = info_span!("arrange", shared_rhs).in_scope(|| {
            // Both operands and the seed are genuine transposed views.
            let a = Tensor::from_slice_on([2, 2, 2], &[2., 1., 3., -2., -1., 2., 4., -3.], backend)
                .expect("left operand")
                .t_nd();
            let b = if shared_rhs {
                Tensor::from_slice_on([2, 2], &[3., 5., -2., 7.], backend)
                    .expect("shared RHS")
                    .t()
            } else {
                Tensor::from_slice_on([2, 2, 2], &[3., 5., -2., 7., 3., 5., -2., 7.], backend)
                    .expect("batched RHS")
                    .t_nd()
            };
            let seed =
                Tensor::from_slice_on([2, 2, 2], &[1., 2., -2., 3., 4., -1., 3., 2.], backend)
                    .expect("seed")
                    .t_nd();
            (
                Var::new(a, true).expect("tracked A"),
                Var::new(b, true).expect("tracked B"),
                seed,
            )
        });
        let result = info_span!("act", shared_rhs).in_scope(|| {
            let result = matmul(&a, &b).expect("tracked product");
            result.backward_with_seed(seed).expect("backward");
            result
        });
        info_span!("assert", shared_rhs).in_scope(|| {
            assert_eq!(result.tensor.shape(), &[2, 2, 2]);
            assert_eq!(
                result.tensor.as_slice(),
                &[21., 17., -7., -16., 17., 30., -9., -25.]
            );
            assert_eq!(
                a.grad().expect("A gradient").as_slice(),
                &[7., -9., 0., 31., 6., 41., -7., 9.]
            );
            let b_gradient = b.grad().expect("B gradient");
            if shared_rhs {
                assert_eq!(b_gradient.as_slice(), &[-2., 0., 18., -6.]);
            } else {
                assert_eq!(
                    b_gradient.as_slice(),
                    &[4., -1., -1., -12., -6., 1., 19., 6.]
                );
            }
        });
    }
}

#[test]
fn tracked_matmul_reads_transposes_and_preserves_both_gradients() {
    let subscriber = tracing_subscriber::fmt()
        .with_test_writer()
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
        .finish();
    tracing::subscriber::with_default(subscriber, || {
        exercise(&SequentialBackend::new());
        exercise(&MoiraiBackend::new());
    });
}
