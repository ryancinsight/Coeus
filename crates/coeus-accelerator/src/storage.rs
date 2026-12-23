use crate::backend::HephaestusProvider;
use crate::error::HephaestusBackendError;
use coeus_core::{Scalar, Storage, StorageMut};
use hephaestus_core::{ComputeDevice, DeviceBuffer, HephaestusError};
use std::any::{Any, TypeId};
use std::collections::{HashMap, VecDeque};
use std::marker::PhantomData;
use std::ops::Deref;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use themis::{MemoryTier, PlacementHint};

const DEFAULT_POOL_MAX_BYTES: usize = 256 * 1024 * 1024; // 256 MiB
const MAX_POOL_ENTRY_BYTES: usize = 64 * 1024 * 1024; // 64 MiB
const MAX_BUCKET_DEPTH: usize = 16;

fn pool_max_bytes() -> usize {
    static MAX_BYTES: OnceLock<usize> = OnceLock::new();
    *MAX_BYTES.get_or_init(|| {
        std::env::var("COEUS_GPU_POOL_MAX_BYTES")
            .ok()
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_POOL_MAX_BYTES)
    })
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct PoolKey {
    provider: TypeId,
    scalar: TypeId,
    tier: MemoryTier,
    len: usize,
}

struct PoolEntry {
    seq: u64,
    bytes: usize,
    buffer: Box<dyn Any + Send + Sync>,
}

struct BufferPool {
    buckets: HashMap<PoolKey, VecDeque<PoolEntry>>,
    fifo: VecDeque<(u64, PoolKey)>,
    total_bytes: usize,
    live_count: usize,
    next_seq: u64,
}

impl BufferPool {
    fn new() -> Self {
        Self {
            buckets: HashMap::new(),
            fifo: VecDeque::new(),
            total_bytes: 0,
            live_count: 0,
            next_seq: 0,
        }
    }

    fn try_pop<P, T>(
        &mut self,
        len: usize,
        tier: MemoryTier,
    ) -> Option<<P::Device as ComputeDevice>::Buffer<T>>
    where
        P: HephaestusProvider,
        T: eunomia::Pod,
    {
        let key = PoolKey {
            provider: TypeId::of::<P>(),
            scalar: TypeId::of::<T>(),
            tier,
            len,
        };
        let bucket = self.buckets.get_mut(&key)?;
        // LIFO reuse keeps the hottest freed buffer active while `fifo`
        // tracks the oldest front entry in each bucket for eviction.
        let entry = bucket.pop_back()?;
        self.total_bytes = self.total_bytes.saturating_sub(entry.bytes);
        self.live_count = self.live_count.saturating_sub(1);
        if bucket.is_empty() {
            self.buckets.remove(&key);
        }
        if self.fifo.len() > self.live_count.saturating_mul(4).saturating_add(256) {
            self.compact_fifo();
        }
        entry
            .buffer
            .downcast::<SendSyncBuffer<<P::Device as ComputeDevice>::Buffer<T>>>()
            .ok()
            .map(|boxed| boxed.0)
    }

    fn push<P, T>(
        &mut self,
        buffer: <P::Device as ComputeDevice>::Buffer<T>,
        evicted: &mut Vec<Box<dyn Any + Send + Sync>>,
    ) where
        P: HephaestusProvider,
        T: eunomia::Pod,
    {
        let len = buffer.len();
        let Some(bytes) = len.checked_mul(std::mem::size_of::<T>()) else {
            return;
        };
        let max_bytes = pool_max_bytes();
        if bytes == 0 || bytes > MAX_POOL_ENTRY_BYTES || bytes > max_bytes {
            return;
        }
        let key = PoolKey {
            provider: TypeId::of::<P>(),
            scalar: TypeId::of::<T>(),
            tier: buffer.tier(),
            len,
        };
        if let Some(bucket) = self.buckets.get_mut(&key) {
            while bucket.len() >= MAX_BUCKET_DEPTH {
                if let Some(old) = bucket.pop_front() {
                    self.total_bytes = self.total_bytes.saturating_sub(old.bytes);
                    self.live_count = self.live_count.saturating_sub(1);
                    evicted.push(old.buffer);
                }
            }
        }
        while self.total_bytes.saturating_add(bytes) > max_bytes {
            let Some((seq, evict_key)) = self.fifo.pop_front() else {
                break;
            };
            let should_evict = self
                .buckets
                .get(&evict_key)
                .and_then(VecDeque::front)
                .is_some_and(|front| front.seq == seq);
            if should_evict {
                if let Some(bucket) = self.buckets.get_mut(&evict_key) {
                    if let Some(old) = bucket.pop_front() {
                        self.total_bytes = self.total_bytes.saturating_sub(old.bytes);
                        self.live_count = self.live_count.saturating_sub(1);
                        evicted.push(old.buffer);
                    }
                    if bucket.is_empty() {
                        self.buckets.remove(&evict_key);
                    }
                }
            }
        }
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        self.fifo.push_back((seq, key));
        self.buckets.entry(key).or_default().push_back(PoolEntry {
            seq,
            bytes,
            buffer: Box::new(SendSyncBuffer(buffer)),
        });
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        self.live_count = self.live_count.saturating_add(1);
        if self.fifo.len() > self.live_count.saturating_mul(4).saturating_add(256) {
            self.compact_fifo();
        }
    }

    fn compact_fifo(&mut self) {
        let mut live: Vec<(u64, PoolKey)> = Vec::with_capacity(self.live_count);
        for (&key, bucket) in &self.buckets {
            for entry in bucket {
                live.push((entry.seq, key));
            }
        }
        live.sort_unstable_by_key(|(seq, _)| *seq);
        self.fifo = live.into_iter().collect();
    }

    fn drain_all(&mut self, evicted: &mut Vec<Box<dyn Any + Send + Sync>>) {
        for (_, mut bucket) in self.buckets.drain() {
            while let Some(entry) = bucket.pop_front() {
                evicted.push(entry.buffer);
            }
        }
        self.fifo.clear();
        self.total_bytes = 0;
        self.live_count = 0;
    }

    fn drain_provider(&mut self, provider: TypeId, evicted: &mut Vec<Box<dyn Any + Send + Sync>>) {
        let keys_to_remove: Vec<PoolKey> = self
            .buckets
            .keys()
            .copied()
            .filter(|key| key.provider == provider)
            .collect();
        for key in keys_to_remove {
            if let Some(mut bucket) = self.buckets.remove(&key) {
                while let Some(entry) = bucket.pop_front() {
                    self.total_bytes = self.total_bytes.saturating_sub(entry.bytes);
                    self.live_count = self.live_count.saturating_sub(1);
                    evicted.push(entry.buffer);
                }
            }
        }
        self.fifo.retain(|(_, key)| key.provider != provider);
    }
}

/// Private wrapper for storing provider device buffers in the global pool.
///
/// Constructed exclusively inside [`BufferPool::push`] for `P: HephaestusProvider`
/// buffers, whose trait safety contract guarantees cross-thread transfer and
/// synchronized sharing safety.
struct SendSyncBuffer<B>(B);

// SAFETY: `SendSyncBuffer` is only constructed inside `BufferPool::push<P, T>`
// for `P: HephaestusProvider` buffers, which are required to be safe to move
// between threads.
unsafe impl<B> Send for SendSyncBuffer<B> {}
// SAFETY: `SendSyncBuffer` is only constructed inside `BufferPool::push<P, T>`
// for `P: HephaestusProvider` buffers and is only accessed while holding the
// global pool mutex.
unsafe impl<B> Sync for SendSyncBuffer<B> {}

fn buffer_pool() -> &'static Mutex<BufferPool> {
    static POOL: OnceLock<Mutex<BufferPool>> = OnceLock::new();
    POOL.get_or_init(|| Mutex::new(BufferPool::new()))
}

/// Release all cached buffers held in the global GPU buffer pool.
pub fn drain_buffer_pool() {
    let mut evicted = Vec::new();
    {
        let mut pool = buffer_pool().lock().unwrap_or_else(PoisonError::into_inner);
        pool.drain_all(&mut evicted);
    }
    drop(evicted);
}

/// Release all cached buffers associated with provider `P` from the global
/// GPU buffer pool.
pub fn drain_buffer_pool_for<P: HephaestusProvider>() {
    let mut evicted = Vec::new();
    {
        let mut pool = buffer_pool().lock().unwrap_or_else(PoisonError::into_inner);
        pool.drain_provider(TypeId::of::<P>(), &mut evicted);
    }
    drop(evicted);
}

fn try_pop_buffer<P, T>(
    len: usize,
    tier: MemoryTier,
) -> Option<<P::Device as ComputeDevice>::Buffer<T>>
where
    P: HephaestusProvider,
    T: eunomia::Pod,
{
    let mut pool = buffer_pool().lock().unwrap_or_else(PoisonError::into_inner);
    pool.try_pop::<P, T>(len, tier)
}

fn return_buffer_to_pool<P, T>(buffer: <P::Device as ComputeDevice>::Buffer<T>)
where
    P: HephaestusProvider,
    T: eunomia::Pod,
{
    let mut evicted = Vec::new();
    {
        let mut pool = buffer_pool().lock().unwrap_or_else(PoisonError::into_inner);
        pool.push::<P, T>(buffer, &mut evicted);
    }
    drop(evicted);
}

/// Allocate an uninitialized provider buffer, reusing a pooled exact-length
/// buffer when `P::POOL_BUFFERS` is enabled and draining the pool on OOM.
pub(crate) fn alloc_pooled_uninitialized<P, T>(
    device: &P::Device,
    len: usize,
    tier: MemoryTier,
) -> hephaestus_core::Result<<P::Device as ComputeDevice>::Buffer<T>>
where
    P: HephaestusProvider,
    T: eunomia::Pod,
{
    if P::POOL_BUFFERS && len > 0 {
        if let Some(pooled) = try_pop_buffer::<P, T>(len, tier) {
            return Ok(pooled);
        }
    }
    match device.alloc_uninitialized_with_hint(len, PlacementHint::Tier(tier)) {
        Ok(buf) => Ok(buf),
        Err(HephaestusError::AllocationFailed { .. }) if P::POOL_BUFFERS => {
            drain_buffer_pool_for::<P>();
            device.alloc_uninitialized_with_hint(len, PlacementHint::Tier(tier))
        }
        Err(err) => Err(err),
    }
}

/// Allocate a zero-initialized provider buffer, reusing and GPU-clearing a
/// pooled exact-length buffer when `P::POOL_BUFFERS` and `P::fill_zero_buffer`
/// are available, and draining the pool on OOM.
pub(crate) fn alloc_pooled_zeroed<P, T>(
    device: &P::Device,
    len: usize,
    tier: MemoryTier,
) -> hephaestus_core::Result<<P::Device as ComputeDevice>::Buffer<T>>
where
    P: HephaestusProvider,
    T: Scalar,
{
    if P::POOL_BUFFERS && len > 0 {
        if let Some(mut pooled) = try_pop_buffer::<P, T>(len, tier) {
            if let Some(res) = P::fill_zero_buffer::<T>(device, &mut pooled) {
                res?;
                return Ok(pooled);
            }
            return_buffer_to_pool::<P, T>(pooled);
        }
    }
    match device.alloc_zeroed_with_hint(len, PlacementHint::Tier(tier)) {
        Ok(buf) => Ok(buf),
        Err(HephaestusError::AllocationFailed { .. }) if P::POOL_BUFFERS => {
            drain_buffer_pool_for::<P>();
            device.alloc_zeroed_with_hint(len, PlacementHint::Tier(tier))
        }
        Err(err) => Err(err),
    }
}

/// Reference-counted wrapper returning its device buffer to the bounded pool
/// when the final handle is dropped and `P::POOL_BUFFERS` is enabled.
pub(crate) struct PooledBuffer<P, T>
where
    P: HephaestusProvider,
    T: eunomia::Pod,
{
    buffer: Option<<P::Device as ComputeDevice>::Buffer<T>>,
    marker: PhantomData<P>,
}

impl<P, T> PooledBuffer<P, T>
where
    P: HephaestusProvider,
    T: eunomia::Pod,
{
    #[inline]
    fn new(buffer: <P::Device as ComputeDevice>::Buffer<T>) -> Self {
        Self {
            buffer: Some(buffer),
            marker: PhantomData,
        }
    }

    #[inline]
    fn inner(&self) -> &<P::Device as ComputeDevice>::Buffer<T> {
        self.buffer
            .as_ref()
            .expect("invariant: pooled buffer is live until Drop")
    }

    #[inline]
    fn inner_mut(&mut self) -> &mut <P::Device as ComputeDevice>::Buffer<T> {
        self.buffer
            .as_mut()
            .expect("invariant: pooled buffer is live until Drop")
    }
}

impl<P, T> Deref for PooledBuffer<P, T>
where
    P: HephaestusProvider,
    T: eunomia::Pod,
{
    type Target = <P::Device as ComputeDevice>::Buffer<T>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.inner()
    }
}

impl<P, T> Drop for PooledBuffer<P, T>
where
    P: HephaestusProvider,
    T: eunomia::Pod,
{
    fn drop(&mut self) {
        if let Some(buffer) = self.buffer.take() {
            if P::POOL_BUFFERS && buffer.len() > 0 {
                return_buffer_to_pool::<P, T>(buffer);
            }
        }
    }
}

/// Identity of a live provider allocation for reuse diagnostics.
///
/// Addresses can be reused after deallocation; retain the compared storage
/// owners while comparing their identities.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AllocationId(*const ());

/// Reference-counted Coeus storage backed by one Hephaestus device buffer.
pub struct HephaestusStorage<P, T>
where
    P: HephaestusProvider,
    T: eunomia::Pod,
{
    buffer: Arc<PooledBuffer<P, T>>,
    marker: PhantomData<P>,
}

impl<P, T> Clone for HephaestusStorage<P, T>
where
    P: HephaestusProvider,
    T: eunomia::Pod,
{
    fn clone(&self) -> Self {
        Self {
            buffer: Arc::clone(&self.buffer),
            marker: PhantomData,
        }
    }
}

impl<P, T> HephaestusStorage<P, T>
where
    P: HephaestusProvider,
    T: Scalar,
{
    /// Adopt an initialized provider buffer without copying its contents.
    ///
    /// # Safety
    /// Every element must be initialized before any safe operation reads the
    /// returned storage.
    #[must_use]
    pub unsafe fn from_buffer(buffer: <P::Device as ComputeDevice>::Buffer<T>) -> Self {
        Self {
            buffer: Arc::new(PooledBuffer::new(buffer)),
            marker: PhantomData,
        }
    }

    /// Allocate zeroed storage while preserving provider failures.
    ///
    /// # Errors
    ///
    /// Returns the provider's device-acquisition or allocation failure.
    pub fn new(len: usize) -> Result<Self, HephaestusError> {
        let device = P::try_device()?;
        let buffer = alloc_pooled_zeroed::<P, T>(device, len, MemoryTier::Device)?;
        // SAFETY: the provider's zeroed allocation (or on-device clear) initializes every element.
        Ok(unsafe { Self::from_buffer(buffer) })
    }

    /// Allocate uninitialized storage while preserving provider failures.
    ///
    /// # Safety
    /// The caller must initialize every element before any safe operation
    /// reads this storage.
    pub(crate) unsafe fn uninitialized(len: usize) -> Result<Self, HephaestusError> {
        let device = P::try_device()?;
        let buffer = alloc_pooled_uninitialized::<P, T>(device, len, MemoryTier::Device)?;
        // SAFETY: this method forwards its initialization obligation to the
        // caller and does not read the allocation.
        Ok(unsafe { Self::from_buffer(buffer) })
    }

    /// Identify the allocation without exposing its reference-counted owner.
    #[must_use]
    pub fn allocation_id(&self) -> AllocationId {
        AllocationId(Arc::as_ptr(&self.buffer).cast())
    }

    /// Borrow the typed Hephaestus buffer for provider dispatch.
    #[must_use]
    pub fn buffer(&self) -> &<P::Device as ComputeDevice>::Buffer<T> {
        self.buffer.inner()
    }

    /// Mutably borrow the underlying buffer when this handle has unique
    /// ownership.
    pub(crate) fn with_buffer_mut<R>(
        &mut self,
        f: impl FnOnce(&mut <P::Device as ComputeDevice>::Buffer<T>) -> R,
    ) -> R {
        let inner =
            Arc::get_mut(&mut self.buffer).expect("invariant: caller called make_unique first");
        f(inner.inner_mut())
    }
}

impl<P, T> coeus_core::storage::private::Sealed for HephaestusStorage<P, T>
where
    P: HephaestusProvider,
    T: eunomia::Pod,
{
}

// SAFETY: `HephaestusProvider` requires its device buffers to be safe to move
// between threads while the provider owns the device synchronization contract.
unsafe impl<P, T> Send for HephaestusStorage<P, T>
where
    P: HephaestusProvider,
    T: eunomia::Pod + Send,
{
}

// SAFETY: `HephaestusProvider` requires shared buffer handles to be safe to
// retain behind an Arc; mutable access remains mediated by `StorageMut`.
unsafe impl<P, T> Sync for HephaestusStorage<P, T>
where
    P: HephaestusProvider,
    T: eunomia::Pod + Sync,
{
}

impl<P, T> Storage<T> for HephaestusStorage<P, T>
where
    P: HephaestusProvider,
    T: Scalar,
{
    fn len(&self) -> usize {
        self.buffer().len()
    }

    fn try_as_slice(&self) -> Option<&[T]> {
        None
    }
}

impl<P, T> StorageMut<T> for HephaestusStorage<P, T>
where
    P: HephaestusProvider,
    T: Scalar,
{
    type Error = P::Error;

    fn try_as_mut_slice(&mut self) -> Result<Option<&mut [T]>, Self::Error> {
        Ok(None)
    }

    fn make_unique(&mut self) -> Result<(), Self::Error> {
        if Arc::strong_count(&self.buffer) <= 1 {
            return Ok(());
        }
        // COW detachment is a storage operation, so preserve the provider's
        // allocation tier and keep the full payload on-device. The device
        // copy overwrites every element before the detached buffer is exposed,
        // so the replacement does not require a redundant initialization pass.
        let device = P::try_device().map_err(|source| {
            P::Error::from(HephaestusBackendError::device(
                "storage uniqueness device acquisition",
                source,
            ))
        })?;
        let replacement =
            alloc_pooled_uninitialized::<P, T>(device, self.buffer().len(), self.buffer().tier())
                .map_err(|source| {
                P::Error::from(HephaestusBackendError::device(
                    "storage uniqueness allocation",
                    source,
                ))
            })?;
        device
            .copy_buffer(self.buffer(), &replacement)
            .map_err(|source| {
                P::Error::from(HephaestusBackendError::device(
                    "storage uniqueness copy",
                    source,
                ))
            })?;
        self.buffer = Arc::new(PooledBuffer::new(replacement));
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests;
