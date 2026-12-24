//! L-BFGS verification against analytical oracles.
//!
//! Every case has a known closed-form answer or a published minimum, so the
//! assertions check the recovered parameters rather than that the solver
//! merely returned. Tolerances derive from the working scalar's epsilon and
//! the problem's conditioning, never from what the implementation happens to
//! hit.

mod fixtures;

use self::fixtures::{
    sqrt_epsilon, DomainLimitedObjective, QuadraticProblem, RosenbrockObjective, RunawayObjective,
};
use super::*;
use crate::ObjectiveScalar;
use coeus_core::{FloatElement, NumericElement};

fn quadratic_converges_to_target<T: ObjectiveScalar>() {
    let target = [3.0, -2.0, 1.5].map(<T as FloatElement>::from_f64).to_vec();
    let problem = QuadraticProblem {
        target: target.clone(),
    };

    let report = lbfgs(
        &problem,
        &[T::ZERO, T::ZERO, T::ZERO],
        &LbfgsConfig::default(),
    )
    .expect("a separable quadratic is solvable");

    let tolerance = sqrt_epsilon::<T>() * <T as FloatElement>::from_f64(100.0);
    for (actual, expected) in report.parameters.iter().zip(target.iter()) {
        assert!(
            (*actual - *expected).abs_val() < tolerance,
            "quadratic must recover {expected:?}, got {actual:?}",
        );
    }
    assert!(
        report.termination.is_converged(),
        "a quadratic must converge by a derived criterion, got {:?}",
        report.termination
    );
}

fn rosenbrock_reaches_its_published_minimum<T: ObjectiveScalar>() {
    let report = lbfgs(
        &RosenbrockObjective,
        &[<T as FloatElement>::from_f64(-1.2), T::ONE],
        &LbfgsConfig::default(),
    )
    .expect("Rosenbrock is solvable from the standard start");

    let tolerance = sqrt_epsilon::<T>() * <T as FloatElement>::from_f64(100.0);
    assert!(
        (report.parameters[0] - T::ONE).abs_val() < tolerance
            && (report.parameters[1] - T::ONE).abs_val() < tolerance,
        "must reach the published minimum (1, 1), got ({}, {})",
        NumericElement::to_f64(report.parameters[0]),
        NumericElement::to_f64(report.parameters[1])
    );
}

fn domain_rejection_does_not_abort_the_solve<T: ObjectiveScalar>() {
    // Starting near zero with a steep gradient drives the first trial steps
    // negative, where the model is undefined. The line search must shrink past
    // them and recover rather than propagate the domain error.
    let report = lbfgs(
        &DomainLimitedObjective,
        &[<T as FloatElement>::from_f64(0.01)],
        &LbfgsConfig::default(),
    )
    .expect("a domain rejection is a rejected step, not a solver failure");

    let tolerance = sqrt_epsilon::<T>() * <T as FloatElement>::from_f64(1000.0);
    assert!(
        (report.parameters[0] - <T as FloatElement>::from_f64(4.0)).abs_val() < tolerance,
        "sqrt(p) = 2 has the solution p = 4, got {}",
        NumericElement::to_f64(report.parameters[0])
    );
}

fn gradient_criterion_reports_stationarity<T: ObjectiveScalar>() {
    // Started at the solution, the very first gradient test must fire, before
    // any step is taken.
    let target = [<T as FloatElement>::from_f64(3.0)];
    let problem = QuadraticProblem {
        target: target.to_vec(),
    };

    let report = lbfgs(&problem, &target, &LbfgsConfig::default()).expect("solvable");

    assert_eq!(
        report.termination,
        LbfgsTermination::GradientTolerance,
        "starting at the minimum must terminate on the gradient criterion"
    );
    assert_eq!(
        report.iterations, 0,
        "no step is needed when the start is already stationary"
    );
}

fn iteration_limit_is_reported_as_unconverged<T: ObjectiveScalar>() {
    // The exponential never reaches stationarity, so any finite budget must
    // report the cap rather than a convergence criterion.
    let config = LbfgsConfig::<T> {
        max_iterations: 3,
        ..LbfgsConfig::default()
    };
    let report = lbfgs(&RunawayObjective, &[T::ZERO], &config).expect("solvable");

    assert_eq!(report.termination, LbfgsTermination::IterationLimit);
    assert!(
        !report.termination.is_converged(),
        "an exhausted budget must not be reported as convergence"
    );
}

fn parameter_count_mismatch_is_rejected<T: ObjectiveScalar>() {
    let problem = QuadraticProblem {
        target: [<T as FloatElement>::from_f64(1.0)].to_vec(),
    };

    let error = lbfgs(&problem, &[T::ZERO, T::ZERO], &LbfgsConfig::default())
        .expect_err("a two-element start cannot initialize one parameter");

    assert!(matches!(
        error,
        LbfgsError::ParameterCount {
            expected: 1,
            actual: 2
        }
    ));
}

/// Instantiate every generic body across the shipped scalar types.
///
/// A solver verified at one concrete type is unverified for the rest; `f32` in
/// particular exercises the epsilon-derived tolerances at a precision where a
/// hardcoded bound would silently pass or fail.
macro_rules! scalar_suite {
    ($module:ident, $scalar:ty) => {
        mod $module {
            #[test]
            fn quadratic_converges_to_target() {
                super::quadratic_converges_to_target::<$scalar>();
            }

            #[test]
            fn rosenbrock_reaches_its_published_minimum() {
                super::rosenbrock_reaches_its_published_minimum::<$scalar>();
            }

            #[test]
            fn domain_rejection_does_not_abort_the_solve() {
                super::domain_rejection_does_not_abort_the_solve::<$scalar>();
            }

            #[test]
            fn gradient_criterion_reports_stationarity() {
                super::gradient_criterion_reports_stationarity::<$scalar>();
            }

            #[test]
            fn iteration_limit_is_reported_as_unconverged() {
                super::iteration_limit_is_reported_as_unconverged::<$scalar>();
            }

            #[test]
            fn parameter_count_mismatch_is_rejected() {
                super::parameter_count_mismatch_is_rejected::<$scalar>();
            }
        }
    };
}

scalar_suite!(single_precision, f32);
scalar_suite!(double_precision, f64);
