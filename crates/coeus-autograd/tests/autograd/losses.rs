use coeus_autograd::{huber_loss, no_grad_guard, Var};
use coeus_core::SequentialBackend;
use coeus_tensor::Tensor;
use tracing::info_span;

#[test]
fn huber_loss_differentiates_a_tracked_target_with_untracked_prediction() {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let (pred, target) = info_span!("arrange").in_scope(|| {
        let leaf = |values: &[f64], tracked| {
            let tensor =
                Tensor::<_, SequentialBackend>::from_slice([3], values).expect("CPU tensor");
            Var::new(tensor, tracked).expect("Huber leaf")
        };
        (leaf(&[0.5, 1.0, 5.0], false), leaf(&[0.0, 4.0, 2.0], true))
    });
    let (detached, loss) = info_span!("act").in_scope(|| {
        let detached = {
            let _guard = no_grad_guard();
            huber_loss(&pred, &target, 1.5).expect("inference loss")
        };
        let loss = huber_loss(&pred, &target, 1.5).expect("target-only loss");
        loss.backward().expect("scalar Huber backward");
        (detached, loss)
    });
    info_span!("assert").in_scope(|| {
        assert_eq!(loss.tensor.as_slice(), &[55.0 / 24.0]);
        assert_eq!(detached.tensor.as_slice(), loss.tensor.as_slice());
        assert!(detached.creator.is_none() && detached.grad.is_none());
        assert!(pred.grad().is_none());
        let grad = target.grad().expect("tracked target gradient");
        assert_eq!(grad.shape(), &[3]);
        // z = [1/2, -3, 3]. The mean gives -clamp(z, -3/2, 3/2) / 3.
        assert_eq!(
            grad.as_slice(),
            &[-1.0 / 6.0, 0.5, -0.5],
            "target-only Huber gradient (creator present = {})",
            loss.creator.is_some()
        );
        assert!(loss.creator.is_some() && loss.grad.is_some());
    });
}

#[test]
fn huber_loss_preserves_multidimensional_gradient_shape_and_values() {
    let input = Var::new(
        Tensor::<f64, SequentialBackend>::from_slice([2, 2], &[0.0_f64, 0.0, 3.0, -3.0])
            .expect("invariant: test backend operation succeeds"),
        true,
    )
    .expect("invariant: test backend operation succeeds");
    let target = Var::new(
        Tensor::<f64, SequentialBackend>::from_slice([2, 2], &[0.0_f64, 1.0, 0.0, 0.0])
            .expect("invariant: test backend operation succeeds"),
        false,
    )
    .expect("invariant: test backend operation succeeds");

    let loss = huber_loss(&input, &target, 1.0)
        .expect("invariant: matching non-empty shapes and positive finite delta");
    assert_eq!(loss.tensor.as_slice(), &[1.375]);
    loss.backward()
        .expect("invariant: scalar Huber loss has a valid backward seed");

    let gradient = input
        .grad()
        .expect("tracked Huber-loss input receives a gradient");
    assert_eq!(gradient.shape(), &[2, 2]);
    assert_eq!(gradient.as_slice(), &[0.0, -0.25, 0.25, -0.25]);
}

#[test]
fn huber_loss_rejects_shape_mismatch() {
    let input = Var::new(
        Tensor::<f64, SequentialBackend>::from_slice([2], &[0.0, 1.0])
            .expect("invariant: test backend operation succeeds"),
        true,
    )
    .expect("invariant: test backend operation succeeds");
    let target = Var::new(
        Tensor::<f64, SequentialBackend>::from_slice([1, 2], &[0.0, 1.0])
            .expect("invariant: test backend operation succeeds"),
        false,
    )
    .expect("invariant: test backend operation succeeds");

    let error = match huber_loss(&input, &target, 1.0) {
        Ok(_) => panic!("different shapes must not enter Huber-loss indexing"),
        Err(error) => error,
    };
    assert!(matches!(
        error,
        coeus_core::BackendError::ShapeMismatch {
            operation: "huber_loss",
            lhs,
            rhs
        } if lhs == [2] && rhs == [1, 2]
    ));
}
