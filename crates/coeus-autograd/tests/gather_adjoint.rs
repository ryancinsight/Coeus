use coeus_autograd::{gather, Var};
use coeus_core::SequentialBackend;
use coeus_tensor::Tensor;
use tracing::info_span;

#[test]
fn tracked_gather_accumulates_a_strided_seed_at_repeated_indices() {
    let subscriber = tracing_subscriber::fmt()
        .with_test_writer()
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
        .finish();
    tracing::subscriber::with_default(subscriber, || {
        let (input, indices, seed) = info_span!("arrange").in_scope(|| {
            let tensor = |shape: [usize; 2], values: &[f64]| {
                Tensor::<f64, SequentialBackend>::from_slice(shape, values).expect("CPU tensor")
            };
            let input = tensor([3, 2], &[1., 4., -2., 5., 3., 7.]).t();
            let indices = tensor([1, 3], &[2., 0., 2.]).broadcast([2, 3]);
            let seed = tensor([3, 2], &[3., -1., 2., 5., -4., 7.]).t();
            (
                Var::new(input, true).expect("tracked input"),
                Var::new(indices, false).expect("constant indices"),
                seed,
            )
        });
        let output = info_span!("act").in_scope(|| {
            let output = gather(&input, 1, &indices).expect("tracked gather");
            output.backward_with_seed(seed).expect("backward");
            output
        });
        info_span!("assert").in_scope(|| {
            assert_eq!(output.tensor.as_slice(), &[3., 1., 3., 7., 4., 7.]);
            let grad = input.grad().expect("input gradient");
            assert_eq!(grad.shape(), &[2, 3]);
            assert_eq!(grad.as_slice(), &[2., 0., -1., 5., 0., 6.]);
            assert!(indices.grad().is_none());
        });
    });
}
