//! Keep this test alone in its process so the first backend query is observable.
use coeus_core::{ComputeBackend, MoiraiBackend, SequentialBackend};
use mnemosyne::counting::{measure, CountingAllocator};
use tracing::info_span;

#[global_allocator]
static ALLOCATOR: CountingAllocator<mnemosyne::Mnemosyne> =
    CountingAllocator::new(mnemosyne::Mnemosyne);

#[test]
fn first_backend_query_reuses_the_runtime_topology_snapshot() {
    let _guard = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let expected =
        info_span!("arrange").in_scope(|| moirai::ExecutorConfig::default().worker_threads);
    let (width, cost) =
        info_span!("act").in_scope(|| measure(|| MoiraiBackend::new().num_threads()));
    let _assert = info_span!("assert").entered();
    assert!(expected > 0);
    assert_eq!(width, expected);
    assert_eq!(SequentialBackend::new().num_threads(), 1);
    assert_eq!(size_of::<MoiraiBackend>(), 0);
    assert_eq!(cost.allocations, 0, "{cost:?}");
    assert_eq!(cost.reallocations, 0, "{cost:?}");
}
