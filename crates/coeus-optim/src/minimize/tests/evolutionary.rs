//! `OnePlusOneEvolutionary` against ITK's test, determinism and stop reasons.

use coeus_core::{FloatElement, NumericElement};

use super::fixtures::{assert_near, ItkQuadratic, Rosenbrock, ScaledBowl};
use super::{config_error, observed, stopped_at};
use crate::minimize::{
    ConfigError, Minimizer, MinimizerError, NoObserver, OnePlusOneEvolutionary, StopReason,
};
use crate::ObjectiveScalar;

fn of<T: ObjectiveScalar>(value: f64) -> T {
    <T as FloatElement>::from_f64(value)
}

/// ITK `itkOnePlusOneEvolutionaryOptimizerv4Test.cxx`: growth 1.05, shrink
/// `1.05^(−1/4)`, initial radius 1.01, epsilon 0.1, 8000 generations from
/// `(100, −100)`, accepted within 0.01 of `(2, −2)` for ITK's generator. Where
/// an epsilon-0.1 run stops is a property of the deviate sequence: across
/// seeds this generator lands within 0.05 at ITK's settings, and within 0.01
/// once epsilon is tightened to `10⁻³`.
fn itk_quadratic<T: ObjectiveScalar>() {
    let itk = OnePlusOneEvolutionary::<T> {
        initial_radius: of(1.01),
        growth_factor: of(1.05),
        shrink_factor: of(1.05_f64.powf(-0.25)),
        epsilon: of(0.1),
        max_iterations: 8_000,
        ..OnePlusOneEvolutionary::default()
    };
    for seed in 1..=5 {
        let start = [of(100.0), of(-100.0)];
        let run = OnePlusOneEvolutionary {
            seed,
            ..itk.clone()
        };
        let (report, events) = observed(&run, &ItkQuadratic, &start);
        assert_eq!(report.stop_reason, StopReason::SearchRadiusTolerance);
        assert_eq!(events, report.iterations);
        assert_near(&report.parameters, &[2.0, -2.0], 5e-2);

        let tight = OnePlusOneEvolutionary {
            epsilon: of(1e-3),
            ..run
        };
        let report = observed(&tight, &ItkQuadratic, &start).0;
        assert_near(&report.parameters, &[2.0, -2.0], 1e-2);
    }
}

#[test]
fn reproduces_the_itk_quadratic_case() {
    itk_quadratic::<f32>();
    itk_quadratic::<f64>();
}

fn analytic_minima<T: ObjectiveScalar>() {
    let optimizer = OnePlusOneEvolutionary::<T> {
        initial_radius: of(0.5),
        epsilon: of(1e-5),
        max_iterations: 30_000,
        ..OnePlusOneEvolutionary::default()
    };
    let report = optimizer
        .minimize(&Rosenbrock, &[of(-1.2), T::ONE], &mut NoObserver)
        .expect("solvable");
    assert_near(&report.parameters, &[1.0, 1.0], 1e-3);

    let bowl = ScaledBowl {
        weights: vec![1e4, 1.0],
        centre: vec![0.05, -40.0],
    };
    let scaled = OnePlusOneEvolutionary {
        initial_radius: of(5.0),
        scales: Some(vec![of(100.0), T::ONE]),
        ..optimizer
    };
    let report = scaled
        .minimize(&bowl, &[T::ZERO, T::ZERO], &mut NoObserver)
        .expect("solvable");
    assert_near(&report.parameters, &[0.05, -40.0], 1e-3);
}

#[test]
fn reaches_rosenbrock_and_scaled_minima() {
    analytic_minima::<f32>();
    analytic_minima::<f64>();
}

fn determinism<T: ObjectiveScalar>() {
    let optimizer = OnePlusOneEvolutionary::<T> {
        max_iterations: 300,
        seed: 0x5eed,
        ..OnePlusOneEvolutionary::default()
    };
    let start = [of(-1.2), T::ONE];
    let run = || {
        optimizer
            .minimize(&Rosenbrock, &start, &mut NoObserver)
            .expect("solvable")
    };
    let (first, second) = (run(), run());
    let bits = |report: &crate::minimize::MinimizerReport<T>| {
        report
            .parameters
            .iter()
            .map(|p| NumericElement::to_f64(*p).to_bits())
            .collect::<Vec<_>>()
    };
    assert_eq!(bits(&first), bits(&second), "one seed, one run");
    assert_eq!(first.evaluations, second.evaluations);

    let other = OnePlusOneEvolutionary {
        seed: 0x5eee,
        ..optimizer.clone()
    }
    .minimize(&Rosenbrock, &start, &mut NoObserver)
    .expect("solvable");
    assert_ne!(bits(&first), bits(&other), "another seed, another run");
}

#[test]
fn a_fixed_seed_reproduces_the_run() {
    determinism::<f32>();
    determinism::<f64>();
}

fn stop_reasons<T: ObjectiveScalar>() {
    let capped = OnePlusOneEvolutionary::<T> {
        max_iterations: 7,
        ..OnePlusOneEvolutionary::default()
    };
    let (report, events) = observed(&capped, &ItkQuadratic, &[of(100.0), of(-100.0)]);
    assert_eq!(report.stop_reason, StopReason::IterationLimit);
    assert_eq!((report.iterations, events, report.evaluations), (7, 7, 8));

    let report = stopped_at(&capped, &ItkQuadratic, &[of(100.0), of(-100.0)], 2);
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
    let base = OnePlusOneEvolutionary::<T>::default();
    for (optimizer, field) in [
        (
            OnePlusOneEvolutionary {
                growth_factor: T::ONE,
                ..base.clone()
            },
            "growth_factor",
        ),
        (
            OnePlusOneEvolutionary {
                shrink_factor: of(1.2),
                ..base.clone()
            },
            "shrink_factor",
        ),
        (
            OnePlusOneEvolutionary {
                initial_radius: of(-1.0),
                ..base.clone()
            },
            "initial_radius",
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
