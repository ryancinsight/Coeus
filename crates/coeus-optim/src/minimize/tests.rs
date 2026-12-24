//! Minimizer-family verification against analytical oracles and ITK's own
//! `Optimizersv4` tests.
//!
//! Where an ITK test pins an outcome — a start, a configuration and an
//! accepted error around the known minimum — the case here reproduces that
//! configuration and that acceptance bound, and names the ITK file. No ITK
//! iteration count is asserted: ITK's tests print their counts rather than
//! pin them. Every generic case runs at `f32` and `f64`.

mod adaptive;
mod adaptive_clock;
mod amoeba;
mod amoeba_rules;
mod estimation;
mod evolutionary;
mod fixtures;
mod line_search_descent;
mod powell;
mod regular_step;

use std::ops::ControlFlow;

use super::{IterationEvent, Minimizer, MinimizerError, MinimizerReport};
use crate::{Objective, ObjectiveScalar};

/// Run `minimizer` while recording every iteration index the observer sees,
/// and check the indices are `0, 1, 2, …` with no gap or repeat.
fn observed<T, P, M>(minimizer: &M, problem: &P, start: &[T]) -> (MinimizerReport<T>, usize)
where
    T: ObjectiveScalar,
    P: Objective<T>,
    M: Minimizer<T, P>,
{
    let mut seen = Vec::new();
    let mut observer = |event: &IterationEvent<'_, T>| {
        assert_eq!(event.parameters.len(), start.len());
        seen.push(event.iteration);
        ControlFlow::Continue(())
    };
    let report = minimizer
        .minimize(problem, start, &mut observer)
        .expect("the case is solvable");
    for (expected, actual) in seen.iter().enumerate() {
        assert_eq!(*actual, expected, "observer indices must be consecutive");
    }
    (report, seen.len())
}

/// Stop at iteration `stop_at` from the observer and return the report.
fn stopped_at<T, P, M>(
    minimizer: &M,
    problem: &P,
    start: &[T],
    stop_at: usize,
) -> MinimizerReport<T>
where
    T: ObjectiveScalar,
    P: Objective<T>,
    M: Minimizer<T, P>,
{
    let mut observer = |event: &IterationEvent<'_, T>| {
        if event.iteration == stop_at {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    };
    minimizer
        .minimize(problem, start, &mut observer)
        .expect("the case is solvable")
}

/// The configuration error a run reports, for the validation cases.
fn config_error<T, P, M>(minimizer: &M, problem: &P, start: &[T]) -> MinimizerError
where
    T: ObjectiveScalar,
    P: Objective<T>,
    M: Minimizer<T, P>,
{
    minimizer
        .minimize(problem, start, &mut super::NoObserver)
        .expect_err("the configuration is invalid")
}
