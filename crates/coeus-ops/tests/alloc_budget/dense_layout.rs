use coeus_core::SequentialBackend;
use coeus_tensor::Tensor;
use tracing::info_span;

use super::{allocations_during, oracle_guard};

#[test]
fn dense_rank_three_transpose_uses_inline_metadata() {
    let subscriber = tracing_subscriber::fmt()
        .with_test_writer()
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
        .finish();
    tracing::subscriber::with_default(subscriber, || {
        let _guard = oracle_guard();
        let input = info_span!("arrange").in_scope(|| {
            Tensor::<f64, SequentialBackend>::from_slice(
                [2, 3, 2],
                &[1., 4., 2., 5., 3., 6., 7., 10., 8., 11., 9., 12.],
            )
            .expect("rank-three input")
        });
        let (view, requests) = info_span!("act").in_scope(|| {
            drop(input.t_nd());
            (input.t_nd(), allocations_during(|| input.t_nd()))
        });
        info_span!("assert").in_scope(|| {
            assert_eq!(view.shape(), &[2, 2, 3]);
            assert_eq!(view.strides(), &[6, 1, 2]);
            assert_eq!(view.get(&[1, 1, 2]), 12.);
            assert_eq!(requests, 0, "rank-three metadata fits inline");
        });
    });
}

#[test]
fn materializing_transpose_reuses_owned_layout_vector() {
    let subscriber = tracing_subscriber::fmt()
        .with_test_writer()
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
        .finish();
    tracing::subscriber::with_default(subscriber, || {
        let _guard = oracle_guard();
        let backend = SequentialBackend::new();
        let view = info_span!("arrange").in_scope(|| {
            Tensor::from_slice_on(
                [3, 2, 3],
                &[
                    99., 99., 99., 99., 99., 99., 1.0f64, 4., 2., 5., 3., 6., 7., 10., 8., 11., 9.,
                    12.,
                ],
                &backend,
            )
            .expect("input")
            .slice(&[(1, 3), (0, 2), (0, 3)])
            .t_nd()
        });
        let materialize = || view.to_vec_on(&backend).expect("logical values");
        let (values, requests) = info_span!("act").in_scope(|| {
            drop(materialize());
            (materialize(), allocations_during(materialize))
        });
        info_span!("assert").in_scope(|| {
            assert_eq!(values, &[1., 5., 4., 3., 2., 6., 7., 11., 10., 9., 8., 12.]);
            assert_eq!(requests, 1, "the logical vector is the only allocation");
        });
    });
}
