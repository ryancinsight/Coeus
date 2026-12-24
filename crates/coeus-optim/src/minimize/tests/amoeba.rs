//! `Amoeba` against ITK's tests and analytical oracles.

use coeus_core::{FloatElement, NumericElement};

use super::fixtures::{assert_near, Fenced, ItkQuadratic, Rosenbrock, ScaledBowl, TwoParabolas};
use super::{config_error, observed, stopped_at};
use crate::minimize::{
    Amoeba, Coefficients, ConfigError, Minimizer, MinimizerError, NoObserver, SimplexRule,
    StopReason,
};
use crate::ObjectiveScalar;

fn of<T: ObjectiveScalar>(value: f64) -> T {
    <T as FloatElement>::from_f64(value)
}

/// ITK `itkAmoebaOptimizerv4Test.cxx`, test 1: automatic simplex, parameter
/// tolerance 0.01 and function tolerance 0.001 from `(100, −100)`, 10
/// evaluations, then 100 more from where that stopped; accepted within 0.01
/// of `(2, −2)` with a final value within 0.01 of −9.99998. Under both rules.
fn itk_quadratic<T: ObjectiveScalar>(rule: SimplexRule) {
    let first = Amoeba::<T> {
        parameters_convergence_tolerance: of(0.01),
        function_convergence_tolerance: of(0.001),
        max_evaluations: 10,
        rule,
        ..Amoeba::default()
    };
    let (report, events) = observed(&first, &ItkQuadratic, &[of(100.0), of(-100.0)]);
    assert_eq!(report.stop_reason, StopReason::IterationLimit);
    assert_eq!(events, report.iterations);
    let resumed = Amoeba {
        max_evaluations: 100,
        ..first
    };
    let (report, events) = observed(&resumed, &ItkQuadratic, &report.parameters);
    assert_near(&report.parameters, &[2.0, -2.0], 1e-2);
    assert!((NumericElement::to_f64(report.value) + 9.99998).abs() < 1e-2);
    assert_eq!(report.stop_reason, StopReason::SimplexTolerance);
    assert_eq!(events, report.iterations);
}

/// ITK `itkAmoebaOptimizerv4Test.cxx`, test 2: the two-parabola metric from
/// −100 with simplex delta 10, 100 iterations and the same tolerances; a
/// plain run stops in the local minimum −2 and a run with restarts reaches
/// the global minimum 2, both within 0.01. Under both rules.
fn itk_two_parabolas<T: ObjectiveScalar>(rule: SimplexRule) {
    let optimizer = Amoeba::<T> {
        initial_simplex_delta: Some(vec![of(10.0)]),
        parameters_convergence_tolerance: of(0.01),
        function_convergence_tolerance: of(0.001),
        max_evaluations: 100,
        rule,
        ..Amoeba::default()
    };
    let report = optimizer
        .minimize(&TwoParabolas, &[of(-100.0)], &mut NoObserver)
        .expect("solvable");
    assert_near(&report.parameters, &[-2.0], 1e-2);
    for seed in 1..=5 {
        let restarted = Amoeba {
            restarts: true,
            seed,
            ..optimizer.clone()
        };
        let report = restarted
            .minimize(&TwoParabolas, &[of(-100.0)], &mut NoObserver)
            .expect("solvable");
        assert_near(&report.parameters, &[2.0], 1e-2);
        assert_eq!(report.stop_reason, StopReason::SimplexTolerance);
    }
}

#[test]
fn reproduces_the_itk_cases() {
    for rule in [SimplexRule::Lagarias, SimplexRule::Vnl] {
        itk_quadratic::<f32>(rule);
        itk_quadratic::<f64>(rule);
        itk_two_parabolas::<f32>(rule);
        itk_two_parabolas::<f64>(rule);
    }
}

fn analytic_minima<T: ObjectiveScalar>() {
    let tight = Amoeba::<T> {
        parameters_convergence_tolerance: of(1e-6),
        function_convergence_tolerance: of(1e-10),
        max_evaluations: 4_000,
        ..Amoeba::default()
    };
    let report = tight
        .minimize(&Rosenbrock, &[of(-1.2), T::ONE], &mut NoObserver)
        .expect("solvable");
    assert_near(&report.parameters, &[1.0, 1.0], 1e-3);

    // A rotation in radians against a translation in millimetres: with the
    // scales, one scaled unit is a comparable move on either axis.
    let bowl = ScaledBowl {
        weights: vec![1e4, 1.0],
        centre: vec![0.05, -40.0],
    };
    let scaled = Amoeba {
        initial_simplex_delta: Some(vec![T::ONE, T::ONE]),
        scales: Some(vec![of(100.0), T::ONE]),
        ..tight.clone()
    };
    let report = scaled
        .minimize(&bowl, &[T::ZERO, T::ZERO], &mut NoObserver)
        .expect("solvable");
    assert_near(&report.parameters, &[0.05, -40.0], 1e-3);

    // The domain fence ranks every point past 2 worst.
    let report = Amoeba {
        initial_simplex_delta: Some(vec![T::ONE]),
        ..tight.clone()
    }
    .minimize(&Fenced, &[T::ZERO], &mut NoObserver)
    .expect("solvable");
    assert_near(&report.parameters, &[2.0], 1e-3);

    // Eight dimensions with Gao–Han coefficients.
    let centre: Vec<f64> = (1..=8).map(|j| f64::from(j) * 0.5).collect();
    let wide = ScaledBowl {
        weights: (1..=8).map(f64::from).collect(),
        centre: centre.clone(),
    };
    let adaptive = Amoeba {
        coefficients: Coefficients::adaptive(8),
        initial_simplex_delta: Some(vec![T::ONE; 8]),
        max_evaluations: 40_000,
        ..tight
    };
    let report = adaptive
        .minimize(&wide, &[T::ZERO; 8], &mut NoObserver)
        .expect("solvable");
    assert_near(&report.parameters, &centre, 1e-2);
}

#[test]
fn reaches_analytic_scaled_fenced_and_wide_minima() {
    analytic_minima::<f32>();
    analytic_minima::<f64>();
}

fn stop_reasons<T: ObjectiveScalar>() {
    // vnl's budget: steps run while they have spent fewer than 6
    // evaluations; the 3 initial vertices are free and the last step (at
    // most a reflection, a contraction and 2 shrink points) may overrun.
    let capped = Amoeba::<T> {
        max_evaluations: 6,
        ..Amoeba::default()
    };
    let (report, events) = observed(&capped, &Rosenbrock, &[of(-1.2), T::ONE]);
    assert_eq!(report.stop_reason, StopReason::IterationLimit);
    assert_eq!(events, report.iterations);
    assert!((3 + 6..3 + 6 + 4).contains(&report.evaluations));

    let report = stopped_at(&capped, &Rosenbrock, &[of(-1.2), T::ONE], 1);
    assert_eq!(report.stop_reason, StopReason::ObserverStopped);
    assert_eq!(report.iterations, 2);
}

#[test]
fn reports_each_stop_reason() {
    stop_reasons::<f32>();
    stop_reasons::<f64>();
}

fn validation<T: ObjectiveScalar>() {
    let start = [T::ZERO, T::ZERO];
    let base = Amoeba::<T>::default();
    let mut shrink = base.clone();
    shrink.coefficients.shrink = T::ONE;
    let mut expansion = base.clone();
    expansion.coefficients.expansion = T::ONE;
    let tolerance = Amoeba {
        function_convergence_tolerance: of(-0.001),
        ..base.clone()
    };
    for (optimizer, field) in [
        (shrink, "shrink"),
        (expansion, "expansion"),
        (tolerance, "function_convergence_tolerance"),
    ] {
        match config_error(&optimizer, &ItkQuadratic, &start) {
            MinimizerError::Config(
                ConfigError::OutOfRange { field: named, .. }
                | ConfigError::Negative { field: named, .. },
            ) => assert_eq!(named, field),
            other => panic!("expected a config error for {field}, got {other:?}"),
        }
    }
    let short_delta = Amoeba {
        initial_simplex_delta: Some(vec![T::ONE]),
        ..base
    };
    assert!(matches!(
        config_error(&short_delta, &ItkQuadratic, &start),
        MinimizerError::Config(ConfigError::LengthMismatch {
            field: "initial_simplex_delta",
            ..
        })
    ));
}

#[test]
fn rejects_invalid_configuration() {
    validation::<f32>();
    validation::<f64>();
}
