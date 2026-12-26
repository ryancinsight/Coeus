// ── Moirai backend ──
// Zero-sized type dispatching work to the Moirai work-stealing engine.

use crate::backend::{Backend, ComputeBackend};
use crate::dtype::Scalar;
use crate::storage::CpuStorage;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

/// Cached hardware-parallelism snapshot.
///
/// Themis topology detection and `std::thread::available_parallelism()`
/// both execute platform queries. Hot-path callers — the conv1d/conv2d/conv3d
/// `Backend` kernels — invoke `num_threads()` per kernel call to decide
/// between the parallel row-partition and the sequential short-circuit.
/// Cache the result once with a relaxed-atomic snapshot so subsequent
/// reads are lock-free and syscall-free.
///
/// # Invariant
/// Topology is process-stable for Coeus backend dispatch purposes. A single
/// snapshot therefore remains correct for the process lifetime; the relaxed
/// load returns the value observed on the first call.
static AVAILABLE_PARALLELISM: OnceLock<AtomicUsize> = OnceLock::new();

#[inline]
fn cached_parallelism() -> usize {
    let cell = AVAILABLE_PARALLELISM.get_or_init(|| {
        let n = themis::CpuTopology::detect()
            .map(|topology| topology.logical_processors())
            .or_else(|| std::thread::available_parallelism().ok().map(usize::from))
            .unwrap_or(1);
        AtomicUsize::new(n.max(1))
    });
    // Relaxed is sufficient — the cache is immutable after the first
    // store (atomicity is structural, not ordering-driven), and we never
    // need to synchronise-through this load.
    cell.load(Ordering::Relaxed)
}

/// Moirai work-stealing backend.
///
/// # ZST
/// This is a zero-sized type — it carries no state and is
/// freely copyable. All state lives in the global Moirai runtime.
///
/// # Examples
///
/// ```
/// use coeus_core::{ComputeBackend, MoiraiBackend};
///
/// let backend = MoiraiBackend::new();
/// assert_eq!(backend.name(), "moirai");
/// assert!(backend.num_threads() >= 1);
/// ```
#[derive(Debug, Clone, Copy, Default)]
pub struct MoiraiBackend;

impl MoiraiBackend {
    /// Create a new handle (ZST, no allocation).
    ///
    /// # Examples
    ///
    /// ```
    /// use coeus_core::{ComputeBackend, MoiraiBackend};
    ///
    /// let backend = MoiraiBackend::new();
    /// assert_eq!(backend.name(), "moirai");
    /// ```
    #[inline]
    pub const fn new() -> Self {
        Self
    }
}

// SAFETY: CPU storage tracks initialization, refuses reads while uninitialized,
// and the fill/copy methods fully write before reporting success.
unsafe impl ComputeBackend for MoiraiBackend {
    type Error = crate::backend::BackendError;
    type DeviceBuffer<T: Scalar> = CpuStorage<T>;
    type KernelDescriptor = ();
    type DispatchFuture<T: Scalar> = std::future::Ready<T>;

    #[inline]
    fn name(&self) -> &'static str {
        "moirai"
    }

    /// Cached topology-parallelism snapshot (lock-free, query-free).
    #[inline]
    fn num_threads(&self) -> usize {
        cached_parallelism()
    }

    #[inline]
    unsafe fn allocate<T: Scalar>(&self, len: usize) -> Result<Self::DeviceBuffer<T>, Self::Error> {
        CpuStorage::allocate_uninitialized(len)
    }

    #[inline]
    fn allocate_zeroed<T: Scalar>(&self, len: usize) -> Result<Self::DeviceBuffer<T>, Self::Error> {
        CpuStorage::filled(len, T::ZERO)
    }

    #[inline]
    fn fill<T: Scalar>(&self, dst: &mut Self::DeviceBuffer<T>, val: T) -> Result<(), Self::Error> {
        dst.fill_cow(val)
    }

    #[inline]
    fn copy_to_device<T: Scalar>(
        &self,
        src: &[T],
        dst: &mut Self::DeviceBuffer<T>,
    ) -> Result<(), Self::Error> {
        dst.copy_from_slice_cow(src)
    }

    #[inline]
    fn copy_to_host<T: Scalar>(
        &self,
        src: &Self::DeviceBuffer<T>,
        dst: &mut [T],
    ) -> Result<(), Self::Error> {
        use crate::storage::CpuAddressableStorage;
        let source_len = src.as_slice().len();
        if source_len != dst.len() {
            return Err(crate::backend::BackendError::BufferLengthMismatch {
                operation: "copy_to_host",
                source_len,
                destination_len: dst.len(),
            });
        }
        dst.copy_from_slice(src.as_slice());
        Ok(())
    }
}

// SAFETY: `for_each_index_with` calls the closure exactly once for each
// offset in `0..len` and joins every task before returning, so `f` runs
// exactly once for each index in `[start, end)` and for no other index. Its
// scoped data-parallel implementation catches callback panics, drains admitted
// work, then propagates the failure; no callback survives unwind. The real
// threshold-crossing panic regression lives in tests/core_ops/backend/dispatch.rs.
unsafe impl Backend for MoiraiBackend {
    #[inline]
    fn parallel_for<F>(&self, start: usize, end: usize, f: F)
    where
        F: Fn(usize) + Send + Sync + 'static,
    {
        let len = end.saturating_sub(start);
        if len == 0 {
            return;
        }
        // Dispatch through moirai's data-parallel surface.
        //
        // `AdaptiveWithThreshold<PARALLEL_THRESHOLD>` routes sequential for
        // small workloads (below threshold) and parallel above it.  The
        // threshold is tuned higher than moirai's default `Adaptive`
        // threshold (1024) because Coeus tensor kernels are short vectorized
        // memory-bandwidth-bound loops; the pool dispatch/join overhead
        // dominates when element counts are below a few thousand.
        //
        // Evidence: the optimizer SEQUENTIAL_THRESHOLD was measured at 65 536
        // for SGD/Adam steps (memory-only ops), and `parallel_for` benchmarks
        // at `len = 4096` showed a ~9.7 us dispatch cliff (`10.71 ms` vs
        // `1.03 ms` serial) when dispatching light kernels at `4_096`. Raising
        // the threshold to `32_768` keeps small/medium tensor ops sequential
        // while still parallelizing large elementwise workloads.
        //
        // (The umbrella `for_each_indexed` uses BlockingTask, which targets
        // I/O-bound work, not compute — we therefore always use `SyncTask`
        // via the `AdaptiveWithThreshold` policy path.)
        const PARALLEL_THRESHOLD: usize = 32_768;
        moirai::for_each_index_with::<moirai::AdaptiveWithThreshold<PARALLEL_THRESHOLD>, _>(
            len,
            move |i| {
                f(start + i);
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::MoiraiBackend;
    use crate::backend::Backend;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    #[test]
    fn parallel_for_visits_every_index_across_threshold() {
        let backend = MoiraiBackend::new();
        for len in [0_usize, 1, 4_096, 32_768, 32_769] {
            let counts: Arc<Vec<AtomicUsize>> =
                Arc::new((0..len).map(|_| AtomicUsize::new(0)).collect());
            let counts_ref = Arc::clone(&counts);
            let offset = 7usize;
            backend.parallel_for(offset, offset + len, move |idx| {
                counts_ref[idx - offset].fetch_add(1, Ordering::Relaxed);
            });
            assert!(
                counts.iter().all(|c| c.load(Ordering::Relaxed) == 1),
                "every index in [0, {len}) must execute exactly once"
            );
        }
    }
}
