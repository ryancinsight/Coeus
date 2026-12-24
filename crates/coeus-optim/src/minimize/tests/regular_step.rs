//! `RegularStepGradientDescent` against ITK's test and analytical oracles.

use coeus_core::{FloatElement, NumericElement};

use super::fixtures::{assert_near, ItkQuadratic, Rosenbrock, Runaway, ScaledBowl, Scripted};
use super::{config_error, observed, stopped_at};
use crate::minimize::{
    ConfigError, Minimizer, MinimizerError, NoObserver, RegularStepGradientDescent,
    ReversalProduct, StopReason,
};
use crate::ObjectiveScalar;

fn of<T: ObjectiveScalar>(value: f64) -> T {
    <T as FloatElement>::from_f64(value)
}

/// ITK `itkRegularStepGradientDescentOptimizerv4Test.cxx`: learning rate 100,
/// relaxation 0.5, minimum step and gradient tolerance `10⁻⁶`, 900
/// iterations, unit scales, from `(100, −100)`; accepted within 0.01 of
/// `(2, −2)`.
fn itk_quadratic<T: ObjectiveScalar>() {
    let optimizer = RegularStepGradientDescent::<T> {
        learning_rate: of(100.0),
        relaxation_factor: of(0.5),
        minimum_step_length: of(1e-6),
        gradient_magnitude_tolerance: of(1e-6),
        max_iterations: 900,
        scales: Some(vec![T::ONE; 2]),
        ..RegularStepGradientDescent::default()
    };
    let (report, events) = observed(&optimizer, &ItkQuadratic, &[of(100.0), of(-100.0)]);
    assert_near(&report.parameters, &[2.0, -2.0], 1e-2);
    assert!(
        report.stop_reason.is_converged(),
        "{:?}",
        report.stop_reason
    );
    // A stop inside the step is decided after the observer saw the iterate.
    assert_eq!(events, report.iterations + 1);
}

#[test]
fn reproduces_the_itk_quadratic_case() {
    itk_quadratic::<f32>();
    itk_quadratic::<f64>();
}

fn rosenbrock<T: ObjectiveScalar>() {
    let optimizer = RegularStepGradientDescent::<T> {
        learning_rate: of(0.5),
        relaxation_factor: of(0.8),
        minimum_step_length: of(1e-7),
        gradient_magnitude_tolerance: of(1e-7),
        max_iterations: 20_000,
        ..RegularStepGradientDescent::default()
    };
    let report = optimizer
        .minimize(&Rosenbrock, &[of(-1.2), T::ONE], &mut NoObserver)
        .expect("solvable");
    assert_near(&report.parameters, &[1.0, 1.0], 2e-2);
}

#[test]
fn descends_the_rosenbrock_valley() {
    rosenbrock::<f32>();
    rosenbrock::<f64>();
}

fn scaled_bowl<T: ObjectiveScalar>() {
    // Curvature 1 against 10⁴: unit scales leave the stiff axis to dominate the
    // normalized step; scales matching the curvature equalize the axes.
    let bowl = ScaledBowl {
        weights: vec![1.0, 1e4],
        centre: vec![30.0, 0.25],
    };
    let optimizer = RegularStepGradientDescent::<T> {
        learning_rate: of(10.0),
        minimum_step_length: of(1e-6),
        gradient_magnitude_tolerance: of(1e-8),
        max_iterations: 2_000,
        scales: Some(vec![T::ONE, of(1e4)]),
        ..RegularStepGradientDescent::default()
    };
    let report = optimizer
        .minimize(&bowl, &[T::ZERO, T::ZERO], &mut NoObserver)
        .expect("solvable");
    assert_near(&report.parameters, &[30.0, 0.25], 1e-3);
    assert!(
        report.stop_reason.is_converged(),
        "{:?}",
        report.stop_reason
    );
}

#[test]
fn per_parameter_scales_reach_an_anisotropic_minimum() {
    scaled_bowl::<f32>();
    scaled_bowl::<f64>();
}

fn stop_reasons<T: ObjectiveScalar>() {
    let base = RegularStepGradientDescent::<T>::default();

    let zero = RegularStepGradientDescent {
        max_iterations: 0,
        ..base.clone()
    };
    let (report, events) = observed(&zero, &ItkQuadratic, &[of(100.0), of(-100.0)]);
    assert_eq!(report.stop_reason, StopReason::IterationLimit);
    assert_eq!((report.iterations, events), (0, 0));
    assert_near(&report.parameters, &[100.0, -100.0], 0.0);

    let capped = RegularStepGradientDescent {
        max_iterations: 3,
        ..base.clone()
    };
    let (report, events) = observed(&capped, &Runaway, &[T::ZERO]);
    assert_eq!(report.stop_reason, StopReason::IterationLimit);
    assert!(!report.stop_reason.is_converged());
    assert_eq!((report.iterations, events), (3, 3));
    assert_near(&report.parameters, &[3.0], 1e-6);

    let at_minimum = observed(&base, &ItkQuadratic, &[of(2.0), of(-2.0)]).0;
    assert_eq!(
        at_minimum.stop_reason,
        StopReason::GradientMagnitudeTolerance
    );
    assert_eq!(at_minimum.iterations, 0);

    // Unit steps across a minimum two units wide: each reversal halves the
    // step until it falls under the 0.3 floor.
    let coarse = RegularStepGradientDescent {
        minimum_step_length: of(0.3),
        ..base.clone()
    };
    let report = observed(&coarse, &ItkQuadratic, &[of(5.0), of(-5.0)]).0;
    assert_eq!(report.stop_reason, StopReason::StepTooSmall);
    assert!(NumericElement::to_f64(report.step) < 0.3);

    let report = stopped_at(&base, &ItkQuadratic, &[of(100.0), of(-100.0)], 5);
    assert_eq!(report.stop_reason, StopReason::ObserverStopped);
    assert_eq!(report.iterations, 5);
}

#[test]
fn reports_each_stop_reason() {
    stop_reasons::<f32>();
    stop_reasons::<f64>();
}

/// The step length after two iterations whose raw gradients are `(6, 1)`
/// then `(1, −1)` under scales `(1, ½)`: `Σ gᵢg′ᵢ/sᵢ² = 6 − 4 > 0` but
/// `Σ gᵢg′ᵢ/sᵢ³ = 6 − 8 < 0`, so only ITK v4's product sees a reversal.
fn step_after_reversal<T: ObjectiveScalar>(
    reversal_product: ReversalProduct,
    scales: [f64; 2],
) -> f64 {
    let script = Scripted {
        gradients: vec![vec![6.0, 1.0], vec![1.0, -1.0]],
        calls: std::cell::Cell::new(0),
    };
    let optimizer = RegularStepGradientDescent::<T> {
        max_iterations: 2,
        scales: Some(scales.map(of).to_vec()),
        reversal_product,
        ..RegularStepGradientDescent::default()
    };
    let report = optimizer
        .minimize(&script, &[T::ZERO, T::ZERO], &mut NoObserver)
        .expect("solvable");
    NumericElement::to_f64(report.step)
}

fn reversal_products<T: ObjectiveScalar>() {
    assert_eq!(
        RegularStepGradientDescent::<T>::default().reversal_product,
        ReversalProduct::ItkV4
    );
    assert_eq!(
        step_after_reversal::<T>(ReversalProduct::ItkV4, [1.0, 0.5]),
        0.5
    );
    assert_eq!(
        step_after_reversal::<T>(ReversalProduct::ItkV3, [1.0, 0.5]),
        1.0
    );
    // Equal scales: 6 − 1 > 0 under either product.
    for product in [ReversalProduct::ItkV4, ReversalProduct::ItkV3] {
        assert_eq!(step_after_reversal::<T>(product, [2.0, 2.0]), 1.0);
    }
}

#[test]
fn detects_reversals_with_itk_v4_scaling_by_default() {
    reversal_products::<f32>();
    reversal_products::<f64>();
}

fn best_parameters<T: ObjectiveScalar>() {
    // Large unrelaxed steps overshoot; the best iterate beats the last one.
    let optimizer = RegularStepGradientDescent::<T> {
        learning_rate: of(3.0),
        relaxation_factor: of(0.99),
        max_iterations: 4,
        return_best_parameters: true,
        ..RegularStepGradientDescent::default()
    };
    let last = RegularStepGradientDescent {
        return_best_parameters: false,
        ..optimizer.clone()
    };
    let start = [of(1.0), of(-1.0)];
    let best = optimizer
        .minimize(&ItkQuadratic, &start, &mut NoObserver)
        .expect("solvable");
    let plain = last
        .minimize(&ItkQuadratic, &start, &mut NoObserver)
        .expect("solvable");
    assert!(
        best.value < plain.value,
        "the overshooting run's best iterate must beat its last"
    );
}

#[test]
fn returns_the_best_iterate_on_request() {
    best_parameters::<f32>();
    best_parameters::<f64>();
}

fn validation<T: ObjectiveScalar>() {
    let start = [T::ZERO, T::ZERO];
    let base = RegularStepGradientDescent::<T>::default();
    let cases = [
        (
            RegularStepGradientDescent {
                relaxation_factor: T::ONE,
                ..base.clone()
            },
            "relaxation_factor",
        ),
        (
            RegularStepGradientDescent {
                learning_rate: T::ZERO,
                ..base.clone()
            },
            "learning_rate",
        ),
        (
            RegularStepGradientDescent {
                gradient_magnitude_tolerance: of(-1.0),
                ..base.clone()
            },
            "gradient_magnitude_tolerance",
        ),
    ];
    for (optimizer, field) in cases {
        let error = config_error(&optimizer, &ItkQuadratic, &start);
        let named = match error {
            MinimizerError::Config(
                ConfigError::OutOfRange { field, .. }
                | ConfigError::NotPositive { field, .. }
                | ConfigError::Negative { field, .. },
            ) => field,
            other => panic!("expected a config error for {field}, got {other:?}"),
        };
        assert_eq!(named, field);
    }

    let short_scales = RegularStepGradientDescent {
        scales: Some(vec![T::ONE]),
        ..base.clone()
    };
    assert!(matches!(
        config_error(&short_scales, &ItkQuadratic, &start),
        MinimizerError::Config(ConfigError::LengthMismatch {
            field: "scales",
            expected: 2,
            actual: 1
        })
    ));
    let negative_scale = RegularStepGradientDescent {
        scales: Some(vec![T::ONE, of(-2.0)]),
        ..base.clone()
    };
    assert!(matches!(
        config_error(&negative_scale, &ItkQuadratic, &start),
        MinimizerError::Config(ConfigError::InvalidScale { index: 1, .. })
    ));
    assert!(matches!(
        config_error(&base, &ItkQuadratic, &[T::ZERO]),
        MinimizerError::ParameterCount {
            expected: 2,
            actual: 1
        }
    ));
}

#[test]
fn rejects_invalid_configuration() {
    validation::<f32>();
    validation::<f64>();
}
