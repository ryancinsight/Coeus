//! `Amoeba` under `vnl_amoeba`'s tolerance test and ITK's evaluation
//! budget, traced by hand.

use std::ops::ControlFlow;

use coeus_core::{FloatElement, NumericElement};

use super::fixtures::{Analytic, ScaledBowl, TwoParabolas};
use crate::minimize::{Amoeba, IterationEvent, Minimizer};
use crate::{ObjectiveError, ObjectiveScalar};

fn of<T: ObjectiveScalar>(value: f64) -> T {
    <T as FloatElement>::from_f64(value)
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
