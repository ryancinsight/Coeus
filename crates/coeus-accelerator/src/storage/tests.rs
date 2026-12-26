pub(crate) mod fixtures;

use super::*;
use crate::backend::HephaestusProvider;
use fixtures::*;
use hephaestus_core::HephaestusError;
use std::cell::Cell;

#[test]
fn backend_routes_allocation_by_initialization_contract() {
    use coeus_core::ComputeBackend;

    let backend = crate::backend::HephaestusBackend::<TestProvider>::new();
    // SAFETY: the test fills every element before any safe read.
    let mut scratch =
        unsafe { backend.allocate::<u32>(4) }.expect("invariant: test backend allocation succeeds");
    assert_eq!(
        scratch.buffer.initialization,
        TestInitialization::Uninitialized
    );
    assert!(coeus_core::Storage::try_as_slice(&scratch).is_none());
    backend
        .fill(&mut scratch, 17)
        .expect("invariant: test backend fill succeeds");
    let mut values = [0; 4];
    backend
        .copy_to_host(&scratch, &mut values)
        .expect("invariant: test backend transfer succeeds");
    assert_eq!(values, [17; 4]);

    let zeroed = backend
        .allocate_zeroed::<u32>(4)
        .expect("invariant: test backend allocation succeeds");
    assert_eq!(zeroed.buffer.initialization, TestInitialization::Zeroed);
    let mut values = [u32::MAX; 4];
    backend
        .copy_to_host(&zeroed, &mut values)
        .expect("invariant: test backend transfer succeeds");
    assert_eq!(values, [0; 4]);
}

#[test]
fn backend_storage_operations_report_device_acquisition_failure() {
    use coeus_core::ComputeBackend;

    let Err(error) = HephaestusStorage::<UnavailableProvider, u32>::new(4) else {
        panic!("fallible storage construction must preserve provider acquisition failure");
    };
    assert!(matches!(
        error,
        HephaestusError::DeviceUnavailable { message }
            if message == "injected unavailable test device"
    ));

    let backend = crate::backend::HephaestusBackend::<UnavailableProvider>::new();
    assert_device_unavailable(
        expect_backend_failure(
            // SAFETY: only the returned error is inspected; an unexpected
            // uninitialized buffer is dropped without being read.
            unsafe { backend.allocate::<u32>(4) },
            "unavailable provider must reject allocation",
        ),
        "allocate",
    );
    assert_device_unavailable(
        expect_backend_failure(
            backend.allocate_zeroed::<u32>(4),
            "unavailable provider must reject zeroed allocation",
        ),
        "allocate_zeroed",
    );

    let buffer = TestProvider::try_device()
        .expect("invariant: test device acquisition succeeds")
        .alloc_zeroed_with_hint(4, PlacementHint::Tier(MemoryTier::Device))
        .expect("invariant: test buffer allocation succeeds");
    // SAFETY: the provider allocated the buffer with zeroed initialization.
    let mut storage = unsafe { HephaestusStorage::<UnavailableProvider, u32>::from_buffer(buffer) };

    assert_device_unavailable(
        expect_backend_failure(
            backend.fill_zero(&mut storage),
            "unavailable provider must reject zero fill",
        ),
        "copy_to_device",
    );
    assert_device_unavailable(
        expect_backend_failure(
            backend.fill(&mut storage, 7),
            "unavailable provider must reject fill",
        ),
        "copy_to_device",
    );
    assert_device_unavailable(
        expect_backend_failure(
            backend.copy_to_device(&[1, 2, 3, 4], &mut storage),
            "unavailable provider must reject upload",
        ),
        "copy_to_device",
    );
    let mut retained = [u32::MAX; 4];
    TestProvider::try_device()
        .expect("invariant: test device acquisition succeeds")
        .download(storage.buffer(), &mut retained)
        .expect("invariant: test device can inspect rejected writes");
    assert_eq!(retained, [0; 4]);

    let mut host = [u32::MAX; 4];
    assert_device_unavailable(
        expect_backend_failure(
            backend.copy_to_host(&storage, &mut host),
            "unavailable provider must reject download",
        ),
        "copy_to_host",
    );
    assert_eq!(host, [u32::MAX; 4]);
}

#[test]
fn make_unique_copies_device_data_without_host_download() {
    DOWNLOADS.with(|count| count.set(0));
    DEVICE_COPIES.with(|count| count.set(0));

    let device = TestProvider::try_device().expect("invariant: test device acquisition succeeds");
    let mut storage = HephaestusStorage::<TestProvider, u32>::new(4)
        .expect("invariant: test provider allocation succeeds");
    device
        .write_buffer(storage.buffer.as_ref(), &[1, 2, 3, 4])
        .expect("write test storage");
    let shared = storage.clone();
    let downloads_before = DOWNLOADS.with(Cell::get);
    let version = storage.generation().current();

    StorageMut::make_unique(&mut storage).expect("COW detachment succeeds");

    assert_eq!(DOWNLOADS.with(Cell::get), downloads_before);
    assert_eq!(DEVICE_COPIES.with(Cell::get), 1);
    assert_eq!(shared.generation().current(), version + 1);
    assert_eq!(storage.generation().current(), version + 1);
    assert!(!std::ptr::eq(storage.generation(), shared.generation()));
    storage.make_unique().expect("unique grant");
    assert_eq!(storage.generation().current(), version + 2);
    assert_eq!(shared.generation().current(), version + 1);
    assert_eq!(DEVICE_COPIES.with(Cell::get), 1);

    let mut detached = [0; 4];
    let mut retained = [0; 4];
    device
        .download(storage.buffer.as_ref(), &mut detached)
        .expect("read detached storage");
    device
        .download(shared.buffer.as_ref(), &mut retained)
        .expect("read retained storage");
    assert_eq!(detached, [1, 2, 3, 4]);
    assert_eq!(retained, [1, 2, 3, 4]);
    assert_eq!(storage.buffer.tier(), MemoryTier::Device);
    assert_eq!(shared.buffer.tier(), MemoryTier::Device);
}

#[test]
fn make_unique_reports_provider_allocation_failure() {
    let device = TestProvider::try_device().expect("invariant: test device acquisition succeeds");
    let mut storage = HephaestusStorage::<TestProvider, u32>::new(4)
        .expect("invariant: test provider allocation succeeds");
    device
        .write_buffer(storage.buffer(), &[2, 3, 5, 7])
        .expect("invariant: initial test data write succeeds");
    let shared = storage.clone();
    let allocation_before = storage.allocation_id();
    let version = storage.generation().current();
    FAIL_UNINITIALIZED_ALLOCATIONS.with(|failure| failure.set(1));

    let error = StorageMut::make_unique(&mut storage)
        .expect_err("injected COW allocation failure must remain observable");
    assert!(matches!(
        error,
        HephaestusBackendError::Device {
            operation: "storage uniqueness allocation",
            source: HephaestusError::AllocationFailed { message }
        } if message == "injected COW allocation failure"
    ));
    assert_eq!(storage.allocation_id(), allocation_before);
    assert_eq!(storage.generation().current(), version);
    assert_eq!(shared.allocation_id(), allocation_before);

    let mut retained = [0; 4];
    device
        .download(storage.buffer(), &mut retained)
        .expect("invariant: original allocation remains readable");
    assert_eq!(retained, [2, 3, 5, 7]);
}

#[test]
fn make_unique_reports_device_acquisition_failure_without_replacing_storage() {
    let buffer = TestProvider::try_device()
        .expect("invariant: test device acquisition succeeds")
        .alloc_zeroed_with_hint(4, PlacementHint::Tier(MemoryTier::Device))
        .expect("invariant: test buffer allocation succeeds");
    TestProvider::try_device()
        .expect("invariant: test device acquisition succeeds")
        .write_buffer(&buffer, &[13, 17, 19, 23])
        .expect("invariant: initial test data write succeeds");
    // SAFETY: the provider initialized all four elements before adoption.
    let mut storage = unsafe { HephaestusStorage::<UnavailableProvider, u32>::from_buffer(buffer) };
    let shared = storage.clone();
    let allocation_before = storage.allocation_id();
    let version = storage.generation().current();

    let error = StorageMut::make_unique(&mut storage)
        .expect_err("unavailable provider must reject COW detachment");
    assert_device_unavailable(error, "storage uniqueness device acquisition");
    assert_eq!(storage.allocation_id(), allocation_before);
    assert_eq!(storage.generation().current(), version);
    assert_eq!(shared.allocation_id(), allocation_before);

    let mut retained = [0; 4];
    TestProvider::try_device()
        .expect("invariant: test device acquisition succeeds")
        .download(storage.buffer(), &mut retained)
        .expect("invariant: source allocation remains readable");
    assert_eq!(retained, [13, 17, 19, 23]);
}

#[test]
fn make_unique_reports_provider_copy_failure_without_replacing_storage() {
    let device = TestProvider::try_device().expect("invariant: test device acquisition succeeds");
    let mut storage = HephaestusStorage::<TestProvider, u32>::new(4)
        .expect("invariant: test provider allocation succeeds");
    device
        .write_buffer(storage.buffer.as_ref(), &[3, 5, 7, 11])
        .expect("invariant: test buffer write succeeds");
    let retained = storage.clone();
    let allocation_before = storage.allocation_id();
    let version = storage.generation().current();
    FAIL_DEVICE_COPIES.with(|failure| failure.set(1));

    let error = StorageMut::make_unique(&mut storage)
        .expect_err("injected COW copy failure must remain observable");
    assert!(matches!(
        error,
        HephaestusBackendError::Device {
            operation: "storage uniqueness copy",
            source: HephaestusError::DispatchFailed { message }
        } if message == "injected device copy failure"
    ));
    assert_eq!(storage.allocation_id(), allocation_before);
    assert_eq!(storage.generation().current(), version);
    assert_eq!(retained.allocation_id(), allocation_before);

    let mut actual = [0; 4];
    device
        .download(storage.buffer(), &mut actual)
        .expect("invariant: retained allocation remains readable");
    assert_eq!(actual, [3, 5, 7, 11]);
}

#[derive(Clone, Copy, Default)]
struct PooledTestProvider;

// SAFETY: `TestDevice` uses `Arc<Mutex<_>>` buffers with no thread-affine state.
unsafe impl HephaestusProvider for PooledTestProvider {
    type Device = TestDevice;
    type Error = crate::error::HephaestusBackendError;

    const NAME: &'static str = "pooled-test";
    const POOL_BUFFERS: bool = true;

    fn try_device() -> hephaestus_core::Result<&'static Self::Device> {
        TestProvider::try_device()
    }
}

#[test]
fn buffer_pool_retains_56_layer_buffers_tracks_stats_and_evicts_past_64() {
    drain_buffer_pool_for::<PooledTestProvider>();
    let before = buffer_pool_stats();

    let device =
        PooledTestProvider::try_device().expect("invariant: test device acquisition succeeds");
    // Allocate 56 same-shape buffers (e.g. 2 per layer across 28 Qwen3 layers) and drop them.
    let mut bufs = Vec::with_capacity(56);
    for _ in 0..56 {
        let b =
            alloc_pooled_uninitialized::<PooledTestProvider, u32>(device, 1024, MemoryTier::Device)
                .expect("invariant: pooled allocation succeeds");
        bufs.push(PooledBuffer::<PooledTestProvider, u32>::new(b));
    }
    drop(bufs);

    let after_drop = buffer_pool_stats();
    assert!(
        after_drop.misses >= before.misses + 56,
        "expected >=56 misses, got {} -> {}",
        before.misses,
        after_drop.misses
    );
    assert!(
        after_drop.peak_bytes >= 56 * 1024 * 4,
        "expected peak_bytes >= {} bytes, got {}",
        56 * 1024 * 4,
        after_drop.peak_bytes
    );

    // Re-allocating all 56 buffers must hit the pool cleanly without evicting at depth 56 < 64.
    let mut reused = Vec::with_capacity(56);
    for _ in 0..56 {
        let b =
            alloc_pooled_uninitialized::<PooledTestProvider, u32>(device, 1024, MemoryTier::Device)
                .expect("invariant: pooled reuse succeeds");
        reused.push(PooledBuffer::<PooledTestProvider, u32>::new(b));
    }
    let after_reuse = buffer_pool_stats();
    assert!(
        after_reuse.hits >= after_drop.hits + 56,
        "expected 56 hits on second pass, got {} -> {}",
        after_drop.hits,
        after_reuse.hits
    );
    drop(reused);

    // Pushing 70 buffers of a unique length must evict at least 6 entries (MAX_BUCKET_DEPTH = 64).
    let evict_before = buffer_pool_stats().evictions;
    let mut overflow = Vec::with_capacity(70);
    for _ in 0..70 {
        let b =
            alloc_pooled_uninitialized::<PooledTestProvider, u32>(device, 1025, MemoryTier::Device)
                .expect("invariant: overflow allocation succeeds");
        overflow.push(PooledBuffer::<PooledTestProvider, u32>::new(b));
    }
    drop(overflow);
    let evict_after = buffer_pool_stats().evictions;
    assert!(
        evict_after >= evict_before + 6,
        "expected >=6 evictions past MAX_BUCKET_DEPTH=64, got {evict_before} -> {evict_after}"
    );

    drain_buffer_pool_for::<PooledTestProvider>();
}
