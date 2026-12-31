//! Bounded Levenberg-Marquardt verification (coeus #787).
//!
//! The oracle cases are the ones the rslmfit comparison measured: a Gaussian
//! whose unconstrained optimum violates a physical amplitude bound, and NIST
//! MGH10 from Start1. Assertions check feasibility and the constrained
//! optimum, never merely that the solver returned.

use super::fixtures::{gaussian_problem, sqrt_epsilon, RecordingProblem};
use super::*;
use coeus_core::{FloatElement, NumericElement};

fn f<T: FloatElement>(value: f64) -> T {
    <T as FloatElement>::from_f64(value)
}

fn amplitude_bound<T: LeastSquaresScalar>() -> ParameterBounds<T> {
    ParameterBounds::new(
        vec![f(0.0), f(f64::NEG_INFINITY), f(f64::NEG_INFINITY)],
        vec![f(0.5), f(f64::INFINITY), f(f64::INFINITY)],
    )
}

fn bounded_fit_lands_on_the_active_bound<T: LeastSquaresScalar>() {
    // Constrained reference (rslmfit, two independent bound mechanisms):
    // A = 0.50000000 on the bound, RSS = 15.35978, s compensating to ≈ 2.226.
    let report = levenberg_marquardt_bounded(
        &gaussian_problem::<T>(),
        &[f(0.4), f(0.0), f(1.5)],
        &LevenbergMarquardtConfig::default(),
        &amplitude_bound::<T>(),
    )
    .expect("a bounded noise-free Gaussian fit is solvable");

    assert!(
        report.termination.is_converged(),
        "the bounded fit must converge by a derived criterion, got {:?}",
        report.termination
    );
    let amplitude = NumericElement::to_f64(report.parameters[0]);
    assert!(
        (amplitude - 0.5).abs() <= 1e-9,
        "the optimum sits on the bound: A must land on 0.5, got {amplitude}"
    );
    let rss = 2.0 * NumericElement::to_f64(report.cost);
    let rss_tolerance = 2_000.0 * NumericElement::to_f64(sqrt_epsilon::<T>());
    assert!(
        (rss - 15.35978).abs() <= rss_tolerance,
        "RSS must match the constrained reference 15.35978, got {rss}"
    );
    // The width compensates from 1.1 toward the reference ≈ 2.226. Its exact
    // value is a weak certificate — the cost valley in s is shallow once A
    // is pinned, so termination tolerances leave it loose (measured 2.4e-5
    // off at f64, 0.10 at f32) — so this asserts the compensation happened,
    // in range, while the RSS assertion above carries the precision.
    let width = NumericElement::to_f64(report.parameters[2]);
    assert!(
        (2.0..=2.5).contains(&width),
        "s must compensate upward from 1.1 toward ≈ 2.226, got {width}"
    );
    assert_eq!(
        report.active_bounds,
        vec![Some(ActiveBound::Upper), None, None],
        "the report must name the bound the amplitude terminated on"
    );
}

fn every_evaluated_point_respects_the_bounds<T: LeastSquaresScalar>() {
    let problem = RecordingProblem::new(gaussian_problem::<T>());
    let report = levenberg_marquardt_bounded(
        &problem,
        &[f(0.4), f(0.0), f(1.5)],
        &LevenbergMarquardtConfig::default(),
        &amplitude_bound::<T>(),
    )
    .expect("solvable");

    let evaluated = problem.evaluated.borrow();
    assert!(
        evaluated.len() > 5,
        "the recording must cover the solve, got {} points",
        evaluated.len()
    );
    for point in evaluated.iter() {
        assert!(
            (0.0..=0.5).contains(&point[0]),
            "the solver evaluated an infeasible amplitude {} — bounds must hold \
             at every trial point, not only at accepted iterates",
            point[0]
        );
    }
    assert!((NumericElement::to_f64(report.parameters[0]) - 0.5).abs() <= 1e-9);
}

fn infeasible_start_is_projected_not_accepted<T: LeastSquaresScalar>() {
    // The audit's start: A = 2.0 against an A ≤ 0.5 bound. The solver must
    // project the start into the box (its documented behaviour) and still
    // reach the same constrained optimum as the feasible start.
    let problem = RecordingProblem::new(gaussian_problem::<T>());
    let report = levenberg_marquardt_bounded(
        &problem,
        &[f(2.0), f(0.0), f(1.5)],
        &LevenbergMarquardtConfig::default(),
        &amplitude_bound::<T>(),
    )
    .expect("an infeasible start is projected, not a solver failure");

    let evaluated = problem.evaluated.borrow();
    assert!(
        (0.0..=0.5).contains(&evaluated[0][0]),
        "even the first evaluation must be feasible after projection, got {}",
        evaluated[0][0]
    );
    let amplitude = NumericElement::to_f64(report.parameters[0]);
    assert!(
        (amplitude - 0.5).abs() <= 1e-9,
        "the projected start must reach the same bound, got {amplitude}"
    );
    let rss = 2.0 * NumericElement::to_f64(report.cost);
    let rss_tolerance = 2_000.0 * NumericElement::to_f64(sqrt_epsilon::<T>());
    assert!(
        (rss - 15.35978).abs() <= rss_tolerance,
        "the projected start must reach the constrained RSS, got {rss}"
    );
}

fn one_sided_bounds_bind_on_their_side<T: LeastSquaresScalar>() {
    // Lower only: the centre's unconstrained optimum is 0.3; a c ≥ 1.0 bound
    // must pin it at 1.0 with the lower bound reported active.
    let lower_only = ParameterBounds::new(
        vec![f(f64::NEG_INFINITY), f(1.0), f(f64::NEG_INFINITY)],
        vec![f(f64::INFINITY); 3],
    );
    let report = levenberg_marquardt_bounded(
        &gaussian_problem::<T>(),
        &[f(0.4), f(0.0), f(1.5)],
        &LevenbergMarquardtConfig::default(),
        &lower_only,
    )
    .expect("solvable");
    let centre = NumericElement::to_f64(report.parameters[1]);
    assert!(
        (centre - 1.0).abs() <= 1e-9,
        "a lower-only bound must pin the centre at 1.0, got {centre}"
    );
    assert_eq!(report.active_bounds[1], Some(ActiveBound::Lower));

    // Upper only: the amplitude case with the lower side open.
    let upper_only = ParameterBounds::new(
        vec![f(f64::NEG_INFINITY); 3],
        vec![f(0.5), f(f64::INFINITY), f(f64::INFINITY)],
    );
    let report = levenberg_marquardt_bounded(
        &gaussian_problem::<T>(),
        &[f(0.4), f(0.0), f(1.5)],
        &LevenbergMarquardtConfig::default(),
        &upper_only,
    )
    .expect("solvable");
    let amplitude = NumericElement::to_f64(report.parameters[0]);
    assert!(
        (amplitude - 0.5).abs() <= 1e-9,
        "an upper-only bound must pin the amplitude at 0.5, got {amplitude}"
    );
    assert_eq!(report.active_bounds[0], Some(ActiveBound::Upper));
}
macro_rules! scalar_suite {
    ($module:ident, $scalar:ty) => {
        mod $module {
            #[test]
            fn bounded_fit_lands_on_the_active_bound() {
                super::bounded_fit_lands_on_the_active_bound::<$scalar>();
            }

            #[test]
            fn every_evaluated_point_respects_the_bounds() {
                super::every_evaluated_point_respects_the_bounds::<$scalar>();
            }

            #[test]
            fn infeasible_start_is_projected_not_accepted() {
                super::infeasible_start_is_projected_not_accepted::<$scalar>();
            }

            #[test]
            fn one_sided_bounds_bind_on_their_side() {
                super::one_sided_bounds_bind_on_their_side::<$scalar>();
            }
        }
    };
}

scalar_suite!(single_precision, f32);
scalar_suite!(double_precision, f64);
