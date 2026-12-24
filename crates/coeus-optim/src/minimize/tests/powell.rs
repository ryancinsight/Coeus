//! `Powell` and its bracket-and-Brent line search.

use coeus_core::{FloatElement, NumericElement};

use super::fixtures::{assert_near, Fenced, ItkQuadratic, Rosenbrock, ScaledBowl};
use super::{config_error, observed, stopped_at};
use crate::minimize::line::{bracket_minimum, brent};
use crate::minimize::{ConfigError, Minimizer, MinimizerError, NoObserver, Powell, StopReason};
use crate::ObjectiveScalar;

fn of<T: ObjectiveScalar>(value: f64) -> T {
    <T as FloatElement>::from_f64(value)
}

/// ITK `itkPowellOptimizerv4Test.cxx` with its CMake arguments: step length
/// 10, step tolerance 0.01, value tolerance 0.1, 100 iterations and 100 line
/// iterations from `(100, −100)`; accepted within 0.01 of `(2, −2)`.
fn itk_quadratic<T: ObjectiveScalar>() {
    let optimizer = Powell::<T> {
        step_length: of(10.0),
        step_tolerance: of(0.01),
        value_tolerance: of(0.1),
        max_iterations: 100,
        max_line_iterations: 100,
        scales: None,
    };
    let (report, events) = observed(&optimizer, &ItkQuadratic, &[of(100.0), of(-100.0)]);
    assert_near(&report.parameters, &[2.0, -2.0], 1e-2);
    assert_eq!(report.stop_reason, StopReason::ValueTolerance);
    assert_eq!(events, report.iterations);
}

#[test]
fn reproduces_the_itk_quadratic_case() {
    itk_quadratic::<f32>();
    itk_quadratic::<f64>();
}

fn analytic_minima<T: ObjectiveScalar>() {
    let tight = Powell::<T> {
        step_tolerance: of(1e-8),
        value_tolerance: of(1e-12),
        ..Powell::default()
    };
    let report = tight
        .minimize(&Rosenbrock, &[of(-1.2), T::ONE], &mut NoObserver)
        .expect("solvable");
    assert_near(&report.parameters, &[1.0, 1.0], 1e-2);

    // A rotation in radians against a translation in millimetres: scales
    // make one scaled unit a comparable move on either axis.
    let bowl = ScaledBowl {
        weights: vec![1e4, 1.0],
        centre: vec![0.05, -40.0],
    };
    let scaled = Powell {
        scales: Some(vec![of(100.0), T::ONE]),
        ..tight.clone()
    };
    let report = scaled
        .minimize(&bowl, &[T::ZERO, T::ZERO], &mut NoObserver)
        .expect("solvable");
    assert_near(&report.parameters, &[0.05, -40.0], 1e-3);

    // The domain fence ranks every point past 2 worst, so the line search
    // settles on the fence.
    let report = tight
        .minimize(&Fenced, &[T::ZERO], &mut NoObserver)
        .expect("solvable");
    assert_near(&report.parameters, &[2.0], 1e-3);
}

#[test]
fn reaches_analytic_and_fenced_minima() {
    analytic_minima::<f32>();
    analytic_minima::<f64>();
}

fn stop_reasons<T: ObjectiveScalar>() {
    let single = Powell::<T> {
        max_iterations: 1,
        value_tolerance: T::ZERO,
        ..Powell::default()
    };
    let (report, events) = observed(&single, &Rosenbrock, &[of(-1.2), T::ONE]);
    assert_eq!(report.stop_reason, StopReason::IterationLimit);
    assert_eq!((report.iterations, events), (1, 1));

    let none = Powell::<T> {
        max_iterations: 0,
        ..Powell::default()
    };
    let report = observed(&none, &Rosenbrock, &[of(-1.2), T::ONE]).0;
    assert_eq!((report.iterations, report.evaluations), (0, 1));
    assert!((NumericElement::to_f64(report.value) - 24.2).abs() < 1e-4);

    let report = stopped_at(&Powell::<T>::default(), &Rosenbrock, &[of(-1.2), T::ONE], 2);
    assert_eq!(report.stop_reason, StopReason::ObserverStopped);
    assert_eq!(report.iterations, 3);
}

#[test]
fn reports_each_stop_reason() {
    stop_reasons::<f32>();
    stop_reasons::<f64>();
}

fn validation<T: ObjectiveScalar>() {
    let start = [T::ZERO, T::ZERO];
    for (optimizer, field) in [
        (
            Powell::<T> {
                step_length: T::ZERO,
                ..Powell::default()
            },
            "step_length",
        ),
        (
            Powell::<T> {
                value_tolerance: of(-1.0),
                ..Powell::default()
            },
            "value_tolerance",
        ),
    ] {
        match config_error(&optimizer, &ItkQuadratic, &start) {
            MinimizerError::Config(
                ConfigError::NotPositive { field: named, .. }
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

fn brent_line<T: ObjectiveScalar>() {
    // cosh(x − 1.7) has its minimum 1 at 1.7; the bracket starts from 0 with
    // a step of 0.1 and must grow before Brent refines it.
    let mut line = |x: T| {
        let shifted = NumericElement::to_f64(x) - 1.7;
        Ok(of(shifted.cosh()))
    };
    let bracket = bracket_minimum(of(1.7_f64.cosh()), of(0.1), &mut line).expect("finite");
    assert!(bracket.middle_value <= of(1.7_f64.cosh()));
    let (x, value) = brent(bracket, of(1e-6), 100, &mut line).expect("finite");
    assert!((NumericElement::to_f64(x) - 1.7).abs() < 1e-3);
    assert!((NumericElement::to_f64(value) - 1.0).abs() < 1e-6);
}

#[test]
fn bracket_and_brent_find_a_line_minimum() {
    brent_line::<f32>();
    brent_line::<f64>();
}
