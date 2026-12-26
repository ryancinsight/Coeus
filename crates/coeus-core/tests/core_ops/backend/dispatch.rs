//! Real backend completion on callback panic, including parallel admission.

use coeus_core::{Backend, MoiraiBackend, SequentialBackend};
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};
use tracing_subscriber::fmt::format::FmtSpan;

struct Invocation<'a> {
    active: &'a AtomicUsize,
    finished: &'a AtomicUsize,
}

impl Drop for Invocation<'_> {
    fn drop(&mut self) {
        self.finished.fetch_add(1, Ordering::SeqCst);
        self.active.fetch_sub(1, Ordering::SeqCst);
    }
}

fn panic_completion<B: Backend>(backend: B, expected_panic: &str) {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .without_time()
            .with_test_writer()
            .with_span_events(FmtSpan::FULL)
            .finish(),
    );
    let _case =
        tracing::info_span!("backend_unwind", backend = std::any::type_name::<B>()).entered();
    let (visits, active, finished) = {
        let _phase = tracing::info_span!("arrange").entered();
        // 32_769 crosses the actual MoiraiBackend threshold of 32_768,
        // retaining the real scheduler/admission path.
        (
            Arc::new((0..32_769).map(|_| AtomicUsize::new(0)).collect::<Vec<_>>()),
            Arc::new(AtomicUsize::new(0)),
            Arc::new(AtomicUsize::new(0)),
        )
    };
    let panic = {
        let _phase = tracing::info_span!("act").entered();
        let worker_visits = Arc::clone(&visits);
        let worker_active = Arc::clone(&active);
        let worker_finished = Arc::clone(&finished);
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            backend.parallel_for(0, visits.len(), move |row| {
                worker_active.fetch_add(1, Ordering::SeqCst);
                let _invocation = Invocation {
                    active: &worker_active,
                    finished: &worker_finished,
                };
                worker_visits[row].fetch_add(1, Ordering::SeqCst);
                assert_ne!(row, 3, "callback unwind witness");
            });
        }))
    };
    let _phase = tracing::info_span!("assert").entered();
    let payload = panic.expect_err("real callback panic must propagate");
    let message = payload
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| payload.downcast_ref::<&'static str>().copied())
        .unwrap_or("");
    assert!(
        message.contains(expected_panic),
        "unexpected panic payload: {message} (expected substring {expected_panic:?})"
    );
    assert_eq!(
        active.load(Ordering::SeqCst),
        0,
        "no admitted callback escapes unwind"
    );
    let admitted: usize = visits
        .iter()
        .map(|count| count.load(Ordering::SeqCst))
        .sum();
    assert!(visits.iter().all(|count| count.load(Ordering::SeqCst) <= 1));
    assert_eq!(visits[3].load(Ordering::SeqCst), 1);
    assert_eq!(finished.load(Ordering::SeqCst), admitted);
}

#[test]
fn sequential_callbacks_complete_before_unwind_returns() {
    panic_completion(SequentialBackend::new(), "callback unwind witness");
}

#[test]
fn moirai_callbacks_complete_before_unwind_returns() {
    // `moirai-executor` 0.12.1 catches callback panics inside
    // `for_each_indexed`, drains all admitted workers, and surfaces
    // `ExecutorError::SpawnFailed(TaskError::Panicked)` via `expect`.
    panic_completion(MoiraiBackend::new(), "SpawnFailed(Panicked)");
}
