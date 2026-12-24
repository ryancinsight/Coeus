//! `AdaptiveStochasticGradientDescent` on exact and noisy gradients.

use coeus_core::{FloatElement, NumericElement};

use super::fixtures::{assert_near, ItkQuadratic, NoisyBowl, Rosenbrock, ScaledBowl};
use super::{config_error, observed, stopped_at};
use crate::minimize::normal::NormalVariates;
use crate::minimize::{
    AdaptiveStochasticGradientDescent, ConfigError, Minimizer, MinimizerError, NoObserver,
    StopReason,
};
use crate::ObjectiveScalar;

fn of<T: ObjectiveScalar>(value: f64) -> T {
    <T as FloatElement>::from_f64(value)
}

/// Klein et al.'s unit gain `γ(t) = 1/(20 + t + 1)` on the elastix sigmoid,
/// sized for these unit-magnitude fixtures (elastix's `SP_a = 400` assumes
/// image-registration magnitudes).
fn unit_gain<T: ObjectiveScalar>() -> AdaptiveStochasticGradientDescent<T> {
    AdaptiveStochasticGradientDescent {
        step_gain: T::ONE,
        gain_decay: T::ONE,
        ..AdaptiveStochasticGradientDescent::default()
    }
}

fn exact_gradients<T: ObjectiveScalar>() {
    // Aligned successive gradients hold the clock at zero, so on an exact
    // gradient the gain stays γ(0) = a/(A + 1) and the descent is linear.
    let optimizer = unit_gain::<T>();
    let (report, events) = observed(&optimizer, &ItkQuadratic, &[of(100.0), of(-100.0)]);
    assert_near(&report.parameters, &[2.0, -2.0], 1e-3);
    assert_eq!(report.stop_reason, StopReason::IterationLimit);
    assert_eq!((report.iterations, events), (500, 500));

    let rosenbrock = AdaptiveStochasticGradientDescent::<T> {
        step_gain: of(0.04),
        max_iterations: 20_000,
        ..unit_gain()
    };
    let report = rosenbrock
        .minimize(&Rosenbrock, &[of(-1.2), T::ONE], &mut NoObserver)
        .expect("solvable");
    assert_near(&report.parameters, &[1.0, 1.0], 1e-3);

    // Curvature 2·10⁴ against 2: unscaled, γ(0) ≈ 0.048 would diverge on the
    // stiff axis; scales equal to the weights equalize the two.
    let bowl = ScaledBowl {
        weights: vec![1e4, 1.0],
        centre: vec![0.05, -40.0],
    };
    let scaled = AdaptiveStochasticGradientDescent {
        scales: Some(vec![of(1e4), T::ONE]),
        ..unit_gain()
    };
    let report = scaled
        .minimize(&bowl, &[T::ZERO, T::ZERO], &mut NoObserver)
        .expect("solvable");
    assert_near(&report.parameters, &[0.05, -40.0], 1e-3);
}

#[test]
fn converges_on_exact_gradients() {
    exact_gradients::<f32>();
    exact_gradients::<f64>();
}

fn noisy_gradients<T: ObjectiveScalar>() {
    let noisy = || NoisyBowl {
        bowl: ScaledBowl {
            weights: vec![1.0, 4.0],
            centre: vec![3.0, -1.0],
        },
        noise: 2.0,
        deviates: std::cell::RefCell::new(NormalVariates::new(7)),
    };
    let adaptive = AdaptiveStochasticGradientDescent::<T> {
        step_gain: of(2.0),
        max_iterations: 2_000,
        ..unit_gain()
    };
    let report = adaptive
        .minimize(&noisy(), &[T::ZERO, T::ZERO], &mut NoObserver)
        .expect("solvable");
    // Opposed noisy gradients advance the clock, so the gain decays well
    // below γ(0) = 2/21 and averages the noise out.
    assert!(NumericElement::to_f64(report.step) < 0.02);
    assert_near(&report.parameters, &[3.0, -1.0], 0.2);

    let constant = AdaptiveStochasticGradientDescent {
        constant_step: true,
        ..adaptive
    };
    let report = constant
        .minimize(&noisy(), &[T::ZERO, T::ZERO], &mut NoObserver)
        .expect("solvable");
    assert!((NumericElement::to_f64(report.step) - 2.0 / 21.0).abs() < 1e-6);
}

#[test]
fn decays_its_gain_on_noisy_gradients() {
    noisy_gradients::<f32>();
    noisy_gradients::<f64>();
}

fn stop_reasons<T: ObjectiveScalar>() {
    let base = unit_gain::<T>();
    let report = stopped_at(&base, &ItkQuadratic, &[of(100.0), of(-100.0)], 4);
    assert_eq!(report.stop_reason, StopReason::ObserverStopped);
    assert_eq!(report.iterations, 4);

    let none = AdaptiveStochasticGradientDescent {
        max_iterations: 0,
        ..base
    };
    let report = observed(&none, &ItkQuadratic, &[of(100.0), of(-100.0)]).0;
    assert_eq!((report.iterations, report.evaluations), (0, 1));
}

#[test]
fn reports_each_stop_reason() {
    stop_reasons::<f32>();
    stop_reasons::<f64>();
}

fn validation<T: ObjectiveScalar>() {
    let start = [T::ZERO, T::ZERO];
    let base = AdaptiveStochasticGradientDescent::<T>::default();
    for (optimizer, field) in [
        (
            AdaptiveStochasticGradientDescent {
                sigmoid_min: of(0.1),
                ..base.clone()
            },
            "sigmoid_min",
        ),
        (
            AdaptiveStochasticGradientDescent {
                step_gain: T::ZERO,
                ..base.clone()
            },
            "step_gain",
        ),
        (
            AdaptiveStochasticGradientDescent {
                gain_offset: of(-1.0),
                ..base.clone()
            },
            "gain_offset",
        ),
    ] {
        match config_error(&optimizer, &ItkQuadratic, &start) {
            MinimizerError::Config(
                ConfigError::OutOfRange { field: named, .. }
                | ConfigError::NotPositive { field: named, .. }
                | ConfigError::Negative { field: named, .. },
            ) => assert_eq!(named, field),
            other => panic!("expected a config error for {field}, got {other:?}"),
        }
    }
}

#[test]
fn rejects_invalid_configuration() {
    validation::<f32>();
    validation::<f64>();
}
