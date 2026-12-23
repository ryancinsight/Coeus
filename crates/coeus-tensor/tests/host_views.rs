//! Value and ownership contracts of the shared tensor host view.

use coeus_core::{BackendError, Layout, MoiraiBackend, SequentialBackend, Shape, Strides};
use coeus_tensor::Tensor;
use std::borrow::Cow;
use tracing::info_span;

fn trace(test: impl FnOnce()) {
    let subscriber = tracing_subscriber::fmt()
        .with_test_writer()
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
        .finish();
    tracing::subscriber::with_default(subscriber, test);
}

#[test]
fn owned_host_values_accept_scalar_empty_and_rank_seven() {
    trace(|| {
        let (scalar, empty, view) = info_span!("arrange").in_scope(|| {
            let scalar = Tensor::<i32, SequentialBackend>::from_slice(Shape::from([]), &[23])
                .expect("rank-zero tensor");
            let matrix =
                Tensor::<i32, SequentialBackend>::from_slice([2, 3], &[41, 5, -7, 43, 11, -13])
                    .expect("parent matrix");
            let empty = matrix.slice(&[(2, 2), (2, 3)]);
            let mut view = matrix.slice(&[(0, 2), (1, 3)]);
            for _ in 0..5 {
                view = view.unsqueeze(0);
            }
            (scalar, empty, view)
        });
        let actual =
            info_span!("act").in_scope(|| (scalar.to_vec(), empty.host_cow(), view.host_cow()));
        info_span!("assert").in_scope(|| {
            assert_eq!(scalar.shape(), &[] as &[usize]);
            assert_eq!(actual.0.expect("scalar logical values"), [23]);
            assert!(matches!(actual.1.expect("empty view"), Cow::Borrowed([])));
            assert_eq!(view.ndim(), 7);
            assert!(matches!(actual.2.expect("rank-seven logical values"), Cow::Owned(values) if values == [5, -7, 11, -13]));
        });
    });
}

#[test]
fn contiguous_view_borrows_offset_and_rejects_an_invalid_span() {
    trace(|| {
        let (parent, mut view) = info_span!("arrange").in_scope(|| {
            let parent = Tensor::<i32, MoiraiBackend>::from_slice([4], &[31, -7, 11, 43])
                .expect("backing storage");
            let view = parent.slice(&[(1, 3)]);
            (parent, view)
        });
        let borrowed = info_span!("act").in_scope(|| {
            let host = view.host_cow().expect("offset view");
            (
                host.as_ptr(),
                host.to_vec(),
                matches!(host, Cow::Borrowed(_)),
            )
        });
        let rejected = info_span!("act").in_scope(|| {
            *view.storage_and_layout_mut().1 =
                Layout::from_shape_strides(Shape::from([2]), Strides::from_slice(&[1]), 4);
            view.host_cow()
        });
        info_span!("assert").in_scope(|| {
            assert_eq!(
                borrowed,
                (parent.as_slice()[1..].as_ptr(), vec![-7, 11], true)
            );
            assert!(matches!(rejected, Err(BackendError::Storage { .. })));
        });
    });
}
