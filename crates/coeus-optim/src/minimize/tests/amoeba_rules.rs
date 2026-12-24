//! `Amoeba`'s two step rules and `vnl_amoeba`'s tolerance test, traced by
//! hand on one-dimensional simplices `{1, 2}` whose reflection is 0.

use std::ops::ControlFlow;

use coeus_core::{FloatElement, NumericElement};

use super::fixtures::{Analytic, ScaledBowl, TwoParabolas};
use super::stopped_at;
use crate::minimize::{Amoeba, IterationEvent, Minimizer, SimplexRule};
use crate::{ObjectiveError, ObjectiveScalar};

fn of<T: ObjectiveScalar>(value: f64) -> T {
    <T as FloatElement>::from_f64(value)
}

/// `(x − centre)²` from the simplex `{1, 2}`, never converging.
fn one_step<T: ObjectiveScalar>(rule: SimplexRule, centre: f64) -> (f64, usize) {
    let parabola = ScaledBowl {
        weights: vec![1.0],
        centre: vec![centre],
    };
    let optimizer = Amoeba::<T> {
        initial_simplex_delta: Some(vec![T::ONE]),
        parameters_convergence_tolerance: T::ZERO,
        function_convergence_tolerance: T::ZERO,
        rule,
        ..Amoeba::default()
    };
    let report = stopped_at(&optimizer, &parabola, &[T::ONE], 0);
    (
        NumericElement::to_f64(report.parameters[0]),
        report.evaluations,
    )
}

fn steps<T: ObjectiveScalar>() {
    use SimplexRule::{Lagarias, Vnl};
    // Centre 0.7: f(1) = 0.09 ≤ f(r = 0) = 0.49 < f(2) = 1.69. Lagarias
    // contracts outside to 0.5 (f = 0.04 ≤ f(r)); so does vnl, toward the
    // better of r and the worst vertex. An inside contraction would give 1.5.
    for rule in [Lagarias, Vnl] {
        assert_eq!(one_step::<T>(rule, 0.7), (0.5, 4));
    }
    // Centre 1.1: f(r = 0) = 1.21 ≥ f(2) = 0.81. Lagarias accepts the
    // inside contraction 1.5 (f = 0.16 < f(2)) in 4 evaluations; vnl keeps a
    // contraction only below the best value f(1) = 0.01, so it shrinks
    // instead, spending a fifth.
    assert_eq!(one_step::<T>(Lagarias, 1.1), (1.0, 4));
    assert_eq!(one_step::<T>(Vnl, 1.1), (1.0, 5));
    // Centre −0.25: f(r = 0) = 0.0625 beats f(1) = 1.5625, and the expansion
    // −1 (f = 0.5625) beats f(1) but not f(r): Lagarias keeps the reflection,
    // vnl the expansion.
    assert_eq!(one_step::<T>(Lagarias, -0.25), (0.0, 4));
    assert_eq!(one_step::<T>(Vnl, -0.25), (-1.0, 4));
}

#[test]
fn each_rule_contracts_expands_and_shrinks_as_published() {
    steps::<f32>();
    steps::<f64>();
}

/// `(x − 3)² + 4(y + 1)² + xy`, on which the two simplex sizes part.
struct Skewed;

impl Analytic for Skewed {
    fn count(&self) -> usize {
        2
    }

    fn evaluate(&self, p: &[f64], gradient: &mut [f64]) -> Result<f64, ObjectiveError> {
        let (x, y) = (p[0], p[1]);
        gradient[0] = 2.0 * (x - 3.0) + y;
        gradient[1] = 8.0 * (y + 1.0) + x;
        Ok((x - 3.0) * (x - 3.0) + 4.0 * (y + 1.0) * (y + 1.0) + x * y)
    }
}

fn tolerances<T: ObjectiveScalar>() {
    // vnl's tests are strict: a simplex exactly one tolerance wide steps on.
    let parabola = ScaledBowl {
        weights: vec![1.0],
        centre: vec![0.0],
    };
    let edge = Amoeba::<T> {
        initial_simplex_delta: Some(vec![T::ONE]),
        parameters_convergence_tolerance: T::ONE,
        function_convergence_tolerance: of(1e9),
        ..Amoeba::default()
    };
    let report = edge
        .minimize(&parabola, &[T::ZERO], &mut crate::minimize::NoObserver)
        .expect("solvable");
    assert!(report.iterations > 0);

    // vnl's diameter is the widest gap between vertices adjacent in value
    // order. Traced by hand from (0, 0) with unit offsets: after step 4 the
    // simplex is (3, −1.5), (2.25, −1), (3.25, −1), 0.75 between neighbours
    // but 1 from the best; after step 5, (3, −1.5), (3.25, −1), (4, −1.5),
    // the reverse.
    let mut sizes = Vec::new();
    let mut observer = |event: &IterationEvent<'_, T>| {
        sizes.push(NumericElement::to_f64(event.step));
        ControlFlow::Continue(())
    };
    let traced = Amoeba::<T> {
        initial_simplex_delta: Some(vec![T::ONE, T::ONE]),
        parameters_convergence_tolerance: T::ZERO,
        function_convergence_tolerance: T::ZERO,
        max_evaluations: 100,
        ..Amoeba::default()
    };
    traced
        .minimize(&Skewed, &[T::ZERO, T::ZERO], &mut observer)
        .expect("solvable");
    assert_eq!(sizes.get(4..6), Some(&[0.75, 1.0][..]));
}

#[test]
fn tolerances_follow_vnl_amoeba() {
    tolerances::<f32>();
    tolerances::<f64>();
}

fn restart_budget<T: ObjectiveScalar>() {
    // ITK charges every evaluation so far, plus one re-evaluation of each
    // run's result, against the budget before it restarts: with exactly one
    // evaluation to spare after a converged first run, it does not restart.
    let plain = Amoeba::<T> {
        initial_simplex_delta: Some(vec![of(10.0)]),
        parameters_convergence_tolerance: of(0.01),
        function_convergence_tolerance: of(0.001),
        ..Amoeba::default()
    };
    let first = plain
        .minimize(
            &TwoParabolas,
            &[of(-100.0)],
            &mut crate::minimize::NoObserver,
        )
        .expect("solvable");
    let tight = Amoeba {
        restarts: true,
        max_evaluations: first.evaluations + 1,
        ..plain
    };
    let report = tight
        .minimize(
            &TwoParabolas,
            &[of(-100.0)],
            &mut crate::minimize::NoObserver,
        )
        .expect("solvable");
    assert_eq!(report.evaluations, first.evaluations);
    let roomy = Amoeba {
        max_evaluations: first.evaluations + 2,
        ..tight
    };
    let report = roomy
        .minimize(
            &TwoParabolas,
            &[of(-100.0)],
            &mut crate::minimize::NoObserver,
        )
        .expect("solvable");
    assert!(report.evaluations > first.evaluations);
}

#[test]
fn restarts_share_itks_evaluation_budget() {
    restart_budget::<f32>();
    restart_budget::<f64>();
}
