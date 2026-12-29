use coeus_autograd::{binary_cross_entropy, kl_divergence, no_grad_guard, Var};
use coeus_core::SequentialBackend;
use coeus_tensor::Tensor;
use tracing::info_span;

type Leaf = Var<f64, SequentialBackend>;

fn leaf<const D: usize>(shape: [usize; D], values: &[f64], tracked: bool) -> Leaf {
    Var::new(
        Tensor::from_slice(shape, values).expect("CPU tensor"),
        tracked,
    )
    .expect("loss leaf")
}

fn check_target(loss: &Leaf, target: &Leaf, expected: &[f64]) {
    let grad = target.grad().expect("tracked target");
    assert_eq!(grad.shape(), target.tensor.shape());
    assert_eq!(grad.numel(), expected.len());
    for (&actual, &reference) in grad.as_slice().iter().zip(expected) {
        // The log arguments are dyadic. Allow one ulp per log (magnitudes
        // below 4), subtraction and addition, also covering the log-ratio
        // reference. Scaling by a power of two is exact.
        assert!(
            (actual - reference).abs() <= 8.0 * f64::EPSILON,
            "target gradient {actual}, expected {reference}, creator = {}",
            loss.creator.is_some()
        );
    }
    assert!(loss.creator.is_some() && loss.grad.is_some());
}

#[test]
fn binary_cross_entropy_differentiates_targets_at_clamped_probabilities() {
    let _trace = crate::autograd::trace();
    let (pred, target) = info_span!("arrange").in_scope(|| {
        (
            leaf([2, 2], &[0.0, 0.25, 0.75, 1.0], false),
            leaf([2, 2], &[0.0, 0.75, 0.25, 1.0], true),
        )
    });
    let (detached, loss) = info_span!("act").in_scope(|| {
        let detached = {
            let _guard = no_grad_guard();
            binary_cross_entropy(&pred, &target, 0.125).expect("inference BCE")
        };
        let loss = binary_cross_entropy(&pred, &target, 0.125).expect("target-only BCE");
        loss.backward().expect("scalar BCE backward");
        (detached, loss)
    });
    info_span!("assert").in_scope(|| {
        assert!(pred.grad().is_none());
        assert_eq!(detached.tensor.as_slice(), loss.tensor.as_slice());
        assert!(detached.creator.is_none() && detached.grad.is_none());
        // The target coefficient is log((1-q)/q)/4 for the *clamped* q.
        let a = 7.0_f64.ln() / 4.0;
        let b = 3.0_f64.ln() / 4.0;
        check_target(&loss, &target, &[a, b, -b, -a]);
    });
}

#[test]
fn binary_cross_entropy_sums_broadcast_target_contributions() {
    let _trace = crate::autograd::trace();
    let (pred, target) = info_span!("arrange").in_scope(|| {
        (
            leaf([2, 2], &[0.25, 0.5, 0.5, 0.75], true),
            leaf([2, 1], &[0.25, 0.75], true),
        )
    });
    let loss = info_span!("act").in_scope(|| {
        let loss = binary_cross_entropy(&pred, &target, 0.125).expect("broadcast BCE");
        loss.backward_with_seed(Tensor::from_slice([1], &[-2.0]).expect("seed"))
            .expect("seeded BCE backward");
        loss
    });
    info_span!("assert").in_scope(|| {
        // Each row contributes one nonzero log-odds term and one log(1).
        let a = 3.0_f64.ln() / 2.0;
        check_target(&loss, &target, &[-a, a]);
        assert_eq!(
            pred.grad().expect("prediction").as_slice(),
            &[0.0, -0.5, 0.5, 0.0]
        );
    });
}

#[test]
fn kl_divergence_differentiates_target_probabilities() {
    let _trace = crate::autograd::trace();
    for tracked in [false, true] {
        let (input, target) = info_span!("arrange", tracked).in_scope(|| {
            let log_q = [0.5, 0.25, 0.125, 0.125].map(f64::ln);
            (
                leaf([2, 2], &log_q, tracked),
                leaf([2, 2], &[0.125, 0.25, 0.5, 0.125], true),
            )
        });
        let (detached, loss) = info_span!("act").in_scope(|| {
            let detached = {
                let _guard = no_grad_guard();
                kl_divergence(&input, &target).expect("inference KL")
            };
            let loss = kl_divergence(&input, &target).expect("KL loss");
            loss.backward_with_seed(Tensor::from_slice([1], &[-2.0]).expect("seed"))
                .expect("seeded KL backward");
            (detached, loss)
        });
        info_span!("assert").in_scope(|| {
            assert_eq!(detached.tensor.as_slice(), loss.tensor.as_slice());
            assert!(detached.creator.is_none() && detached.grad.is_none());
            // -2/4 times (1 + log(P/Q)), with ratios 1/4, 1, 4, 1.
            let a = 4.0_f64.ln() / 2.0;
            check_target(&loss, &target, &[a - 0.5, -0.5, -a - 0.5, -0.5]);
            if tracked {
                assert_eq!(
                    input.grad().expect("log Q").as_slice(),
                    &[0.0625, 0.125, 0.25, 0.0625]
                );
            } else {
                assert!(input.grad().is_none());
            }
        });
    }
}

#[test]
fn kl_divergence_has_an_unbounded_right_derivative_at_zero_mass() {
    let _trace = crate::autograd::trace();
    let (input, target) = info_span!("arrange").in_scope(|| {
        (
            leaf([2], &[0.5_f64.ln(); 2], false),
            leaf([2], &[0.0, 1.0], true),
        )
    });
    let (loss, zero_grad) = info_span!("act").in_scope(|| {
        let loss = kl_divergence(&input, &target).expect("zero mass KL");
        loss.backward_with_seed(Tensor::from_slice([1], &[0.0]).expect("zero seed"))
            .expect("zero times KL is constant");
        let zero_grad = target.grad().expect("target").as_slice().to_vec();
        loss.backward().expect("KL backward");
        (loss, zero_grad)
    });
    info_span!("assert").in_scope(|| {
        // At P = 0 the value is zero but the difference quotient is
        // (log(h) - log(Q))/2 as h decreases to zero.
        assert_eq!(loss.tensor.as_slice(), &[0.5 * 2.0_f64.ln()]);
        assert_eq!(zero_grad, &[0.0, 0.0]);
        let grad = target.grad().expect("target");
        assert_eq!(grad.as_slice()[0], f64::NEG_INFINITY);
        assert_eq!(grad.as_slice()[1], 0.5 * (1.0 + 2.0_f64.ln()));
    });
}
