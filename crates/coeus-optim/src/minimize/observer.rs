//! Per-iteration observation and the shared minimizer contract.

use std::ops::ControlFlow;

use super::report::{MinimizerError, MinimizerReport};
use crate::objective::{Objective, ObjectiveScalar};

/// What an observer sees once per iteration — the counterpart of ITK's
/// `IterationEvent`.
#[derive(Clone, Copy, Debug)]
pub struct IterationEvent<'a, T> {
    /// Zero-based iteration index.
    pub iteration: usize,
    /// The objective value the optimizer currently holds.
    pub value: T,
    /// The parameters the optimizer currently holds.
    pub parameters: &'a [T],
    /// The optimizer's step measure, as each optimizer documents it.
    pub step: T,
}

/// A per-iteration callback.
///
/// Returning [`ControlFlow::Break`] stops the run after the current
/// iteration, reported as
/// [`StopReason::ObserverStopped`](super::StopReason::ObserverStopped) — the
/// counterpart of calling ITK's `StopOptimization()` from an observer. Any
/// `FnMut(&IterationEvent<T>) -> ControlFlow<()>` closure is an observer.
pub trait Observer<T> {
    /// Observe one iteration.
    fn observe(&mut self, event: &IterationEvent<'_, T>) -> ControlFlow<()>;
}

impl<T, F> Observer<T> for F
where
    F: FnMut(&IterationEvent<'_, T>) -> ControlFlow<()>,
{
    fn observe(&mut self, event: &IterationEvent<'_, T>) -> ControlFlow<()> {
        self(event)
    }
}

/// The observer that watches nothing and never stops the run.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoObserver;

impl<T> Observer<T> for NoObserver {
    fn observe(&mut self, _event: &IterationEvent<'_, T>) -> ControlFlow<()> {
        ControlFlow::Continue(())
    }
}

/// An optimizer over a parameter vector: the one surface the family shares.
///
/// Each optimizer's configuration type is its minimizer, so a caller composes
/// a run from a problem, a configured optimizer and an observer, and swaps the
/// optimizer without touching the rest. Gradient methods require
/// `P: SmoothObjective<T>`; derivative-free methods accept any `P:
/// Objective<T>`, smooth problems included.
pub trait Minimizer<T: ObjectiveScalar, P: Objective<T> + ?Sized> {
    /// Minimize `problem` from `initial`, reporting each iteration to
    /// `observer`.
    ///
    /// # Errors
    ///
    /// [`MinimizerError`] for an invalid configuration, a parameter-count
    /// mismatch, an unrecoverable evaluation failure, or a non-finite value.
    fn minimize<O: Observer<T>>(
        &self,
        problem: &P,
        initial: &[T],
        observer: &mut O,
    ) -> Result<MinimizerReport<T>, MinimizerError>;
}
