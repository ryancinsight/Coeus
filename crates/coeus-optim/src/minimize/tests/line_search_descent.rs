//! `GradientDescentLineSearch`, its golden-section search and its
//! convergence window.

use coeus_core::{FloatElement, NumericElement};

use super::fixtures::{assert_near, ItkQuadratic, Rosenbrock, Runaway};
use super::{config_error, observed, stopped_at};
use crate::minimize::line::golden_section;
use crate::minimize::window::ConvergenceWindow;
use crate::minimize::{
    ConfigError, GradientDescentLineSearch, Minimizer, MinimizerError, NoObserver, StopReason,
};
use crate::ObjectiveScalar;

fn of<T: ObjectiveScalar>(value: f64) -> T {
    <T as FloatElement>::from_f64(value)
}

/// ITK `itkGradientDescentLineSearchOptimizerv4Test.cxx`: learning rate 0.1,
/// 50 iterations from `(100, −100)` with ITK's default search, then again with
/// scales 0.5, epsilon `10⁻⁴`, limits `[−10, 10]` and 100 line-search
/// iterations; both accepted within 0.01 of `(2, −2)`. (ITK's second run
/// inherits the first run's final learning rate; this one restarts at 0.1.)
fn itk_quadratic<T: ObjectiveScalar>() {
    let start = [of(100.0), of(-100.0)];
    let first = GradientDescentLineSearch::<T> {
        learning_rate: of(0.1),
        max_iterations: 50,
        ..GradientDescentLineSearch::default()
    };
    let (report, events) = observed(&first, &ItkQuadratic, &start);
    assert_near(&report.parameters, &[2.0, -2.0], 1e-2);
    assert!(events <= 50);

    let second = GradientDescentLineSearch {
        scales: Some(vec![of(0.5); 2]),
        epsilon: of(1e-4),
        lower_limit: of(-10.0),
        upper_limit: of(10.0),
        max_line_search_iterations: 100,
        ..first
    };
    let report = observed(&second, &ItkQuadratic, &start).0;
    assert_near(&report.parameters, &[2.0, -2.0], 1e-2);
}

#[test]
fn reproduces_the_itk_quadratic_cases() {
    itk_quadratic::<f32>();
    itk_quadratic::<f64>();
}

fn rosenbrock<T: ObjectiveScalar>() {
    let optimizer = GradientDescentLineSearch::<T> {
        learning_rate: of(1e-3),
        upper_limit: of(10.0),
        epsilon: of(1e-6),
        max_line_search_iterations: 60,
        max_iterations: 4_000,
        convergence_window_size: 0,
        ..GradientDescentLineSearch::default()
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

fn stop_reasons<T: ObjectiveScalar>() {
    let base = GradientDescentLineSearch::<T>::default();
    let capped = GradientDescentLineSearch {
        max_iterations: 4,
        convergence_window_size: 0,
        ..base.clone()
    };
    let (report, events) = observed(&capped, &Runaway, &[T::ZERO]);
    assert_eq!(report.stop_reason, StopReason::IterationLimit);
    assert_eq!((report.iterations, events), (4, 4));

    // At the minimum the line search keeps the iterate in place, the profile
    // is flat, and the window fires as soon as it is full.
    let windowed = GradientDescentLineSearch {
        convergence_window_size: 5,
        ..base.clone()
    };
    let (report, events) = observed(&windowed, &ItkQuadratic, &[of(2.0), of(-2.0)]);
    assert_eq!(report.stop_reason, StopReason::ConvergenceWindow);
    assert_eq!((report.iterations, events), (4, 4));

    let report = stopped_at(&base, &ItkQuadratic, &[of(100.0), of(-100.0)], 3);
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
    let base = GradientDescentLineSearch::<T>::default();
    for (optimizer, field) in [
        (
            GradientDescentLineSearch {
                upper_limit: T::ONE,
                ..base.clone()
            },
            "upper_limit",
        ),
        (
            GradientDescentLineSearch {
                lower_limit: of(1.5),
                ..base.clone()
            },
            "lower_limit",
        ),
        (
            GradientDescentLineSearch {
                convergence_window_size: 1,
                ..base.clone()
            },
            "convergence_window_size",
        ),
        (
            GradientDescentLineSearch {
                epsilon: T::ZERO,
                ..base.clone()
            },
            "epsilon",
        ),
    ] {
        match config_error(&optimizer, &ItkQuadratic, &start) {
            MinimizerError::Config(
                ConfigError::OutOfRange { field: named, .. }
                | ConfigError::NotPositive { field: named, .. },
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

fn golden<T: ObjectiveScalar>() {
    // (x − 3)² on [0, 10]: the final interval's midpoint is the minimum to the
    // relative width epsilon asks for.
    let mut line = |x: T| Ok((x - of(3.0)) * (x - of(3.0)));
    let found = golden_section([T::ZERO, of(5.0), of(10.0)], None, of(1e-4), 200, &mut line)
        .expect("finite");
    assert!((NumericElement::to_f64(found) - 3.0).abs() < 1e-3);

    // A rejected region (+∞ beyond 2) narrows the interval toward the fence.
    let mut fenced = |x: T| {
        Ok(if x > of(2.0) {
            crate::minimize::evaluate::infinity()
        } else {
            (x - of(3.0)) * (x - of(3.0))
        })
    };
    let found = golden_section(
        [T::ZERO, of(1.0), of(10.0)],
        None,
        of(1e-5),
        200,
        &mut fenced,
    )
    .expect("finite");
    assert!((NumericElement::to_f64(found) - 2.0).abs() < 1e-3);

    // ITK counts a probe before testing `iterations > maximum`, so a cap of
    // 3 takes 4 probes, plus one evaluation of the unknown middle.
    for (middle_value, calls) in [(None, 5), (Some(of(4.0)), 4)] {
        let mut count = 0;
        let mut counting = |x: T| {
            count += 1;
            Ok((x - of(3.0)) * (x - of(3.0)))
        };
        golden_section(
            [T::ZERO, of(5.0), of(10.0)],
            middle_value,
            T::ZERO,
            3,
            &mut counting,
        )
        .expect("finite");
        assert_eq!(count, calls);
    }
}

#[test]
fn golden_section_finds_interior_and_fenced_minima() {
    golden::<f32>();
    golden::<f64>();
}

#[test]
fn convergence_window_reads_the_profile_slope() {
    let profile = |values: &[f64]| {
        let mut window = ConvergenceWindow::<f64>::new(values.len());
        for value in &values[..values.len() - 1] {
            window.push(*value);
        }
        assert!(
            window.convergence_value().is_none(),
            "the window is not full"
        );
        window.push(values[values.len() - 1]);
        window.convergence_value().expect("full")
    };
    assert!(profile(&[10.0, 8.0, 6.0, 4.0, 2.0]) > 0.0);
    assert!(profile(&[2.0, 4.0, 6.0, 8.0, 10.0]) < 0.0);
    assert!(profile(&[5.0; 6]).abs() < 1e-12);
}
