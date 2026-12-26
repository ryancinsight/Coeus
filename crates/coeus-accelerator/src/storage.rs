use crate::backend::HephaestusProvider;
use crate::error::HephaestusBackendError;
use coeus_core::{Scalar, Storage, StorageMut};
use hephaestus_core::{ComputeDevice, DeviceBuffer, HephaestusError};
use std::any::{Any, TypeId};
use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, VecDeque};
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;
use std::ops::Deref;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use themis::{MemoryTier, PlacementHint};

const DEFAULT_POOL_MAX_BYTES: usize = 256 * 1024 * 1024; // 256 MiB
const MAX_POOL_ENTRY_BYTES: usize = 64 * 1024 * 1024; // 64 MiB
const MAX_BUCKET_DEPTH: usize = 64;
const NUM_SHARDS: usize = 8;

/// Snapshot of global GPU buffer pool counters and occupancy metrics.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct BufferPoolStats {
    /// Number of allocations satisfied from a pooled buffer.
    pub hits: u64,
    /// Number of allocations that missed the pool and allocated from the device.
    pub misses: u64,
    /// Number of buffers evicted due to bucket-depth or total-byte caps.
    pub evictions: u64,
    /// Number of times the pool was drained to recover from an OOM allocation error.
    pub oom_drains: u64,
    /// Current bytes retained across all pool shards.
    pub pooled_bytes: usize,
    /// High-water mark of pooled bytes observed since stats reset or process start.
    pub peak_bytes: usize,
}

static POOL_HITS: AtomicU64 = AtomicU64::new(0);
static POOL_MISSES: AtomicU64 = AtomicU64::new(0);
static POOL_EVICTIONS: AtomicU64 = AtomicU64::new(0);
static POOL_OOM_DRAINS: AtomicU64 = AtomicU64::new(0);
static POOL_BYTES: AtomicUsize = AtomicUsize::new(0);
static POOL_PEAK_BYTES: AtomicUsize = AtomicUsize::new(0);

/// Return a snapshot of the global GPU buffer pool statistics.
#[must_use]
pub fn buffer_pool_stats() -> BufferPoolStats {
    BufferPoolStats {
        hits: POOL_HITS.load(Ordering::Relaxed),
        misses: POOL_MISSES.load(Ordering::Relaxed),
        evictions: POOL_EVICTIONS.load(Ordering::Relaxed),
        oom_drains: POOL_OOM_DRAINS.load(Ordering::Relaxed),
        pooled_bytes: POOL_BYTES.load(Ordering::Relaxed),
        peak_bytes: POOL_PEAK_BYTES.load(Ordering::Relaxed),
    }
}

/// Reset cumulative GPU buffer pool counters, keeping live `pooled_bytes` and
/// resetting `peak_bytes` to the current live `pooled_bytes`.
pub fn reset_buffer_pool_stats() {
    POOL_HITS.store(0, Ordering::Relaxed);
    POOL_MISSES.store(0, Ordering::Relaxed);
    POOL_EVICTIONS.store(0, Ordering::Relaxed);
    POOL_OOM_DRAINS.store(0, Ordering::Relaxed);
    let current = POOL_BYTES.load(Ordering::Relaxed);
    POOL_PEAK_BYTES.store(current, Ordering::Relaxed);
}

#[inline]
fn try_reserve_pool_bytes(bytes: usize, max_bytes: usize) -> bool {
    let mut cur = POOL_BYTES.load(Ordering::Relaxed);
    loop {
        let next = cur.saturating_add(bytes);
        if next > max_bytes {
            return false;
        }
        match POOL_BYTES.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => {
                POOL_PEAK_BYTES.fetch_max(next, Ordering::Relaxed);
                return true;
            }
            Err(observed) => cur = observed,
        }
    }
}

#[inline]
fn record_pool_bytes_sub(bytes: usize) {
    let _ = POOL_BYTES.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
        Some(cur.saturating_sub(bytes))
    });
}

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

#[inline]
fn shard_index_for(key: PoolKey) -> usize {
    let mut hasher = DefaultHasher::new();
    key.hash(&mut hasher);
    (hasher.finish() as usize) % NUM_SHARDS
}

struct TypedEntry<B> {
    seq: u64,
    bytes: usize,
    buffer: B,
}

/// Type-erased bucket storing homogeneous `TypedEntry<B>` values contiguously
/// in a `VecDeque`, eliminating per-drop `Box<dyn Any>` heap allocations.
struct TypedBucket<B>(VecDeque<TypedEntry<B>>);

trait AnyBucket: Send + Sync {
    fn as_any_mut(&mut self) -> &mut dyn Any;
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool;
    fn front_seq(&self) -> Option<u64>;
    fn for_each_seq(&self, key: PoolKey, out: &mut Vec<(u64, PoolKey)>);
    fn evict_front(&mut self) -> Option<(usize, Box<dyn Any + Send + Sync>)>;
    fn drain_into(&mut self, evicted: &mut Vec<Box<dyn Any + Send + Sync>>) -> (usize, usize);
}

impl<B: Send + Sync + 'static> AnyBucket for TypedBucket<B> {
    #[inline]
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    #[inline]
    fn len(&self) -> usize {
        self.0.len()
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    #[inline]
    fn front_seq(&self) -> Option<u64> {
        self.0.front().map(|entry| entry.seq)
    }

    fn for_each_seq(&self, key: PoolKey, out: &mut Vec<(u64, PoolKey)>) {
        for entry in &self.0 {
            out.push((entry.seq, key));
        }
    }

    fn evict_front(&mut self) -> Option<(usize, Box<dyn Any + Send + Sync>)> {
        let entry = self.0.pop_front()?;
        Some((entry.bytes, Box::new(entry.buffer)))
    }

    fn drain_into(&mut self, evicted: &mut Vec<Box<dyn Any + Send + Sync>>) -> (usize, usize) {
        let mut freed_bytes = 0usize;
        let mut freed_count = 0usize;
        while let Some(entry) = self.0.pop_front() {
            freed_bytes = freed_bytes.saturating_add(entry.bytes);
            freed_count = freed_count.saturating_add(1);
            evicted.push(Box::new(entry.buffer));
        }
        (freed_bytes, freed_count)
    }
}

struct PoolShard {
    buckets: HashMap<PoolKey, Box<dyn AnyBucket>>,
    fifo: VecDeque<(u64, PoolKey)>,
    total_bytes: usize,
    live_count: usize,
    next_seq: u64,
}

impl PoolShard {
    fn new() -> Self {
        Self {
            buckets: HashMap::new(),
            fifo: VecDeque::new(),
            total_bytes: 0,
            live_count: 0,
            next_seq: 0,
        }
    }

    fn try_pop<P, T>(&mut self, key: PoolKey) -> Option<<P::Device as ComputeDevice>::Buffer<T>>
    where
        P: HephaestusProvider,
        T: eunomia::Pod,
    {
        let bucket = self.buckets.get_mut(&key)?;
        let typed = bucket
            .as_any_mut()
            .downcast_mut::<TypedBucket<SendSyncBuffer<<P::Device as ComputeDevice>::Buffer<T>>>>(
            )?;
        // LIFO reuse keeps the hottest freed buffer active while `fifo`
        // tracks the oldest front entry in each bucket for eviction.
        let entry = typed.0.pop_back()?;
        self.total_bytes = self.total_bytes.saturating_sub(entry.bytes);
        self.live_count = self.live_count.saturating_sub(1);
        record_pool_bytes_sub(entry.bytes);
        if typed.0.is_empty() {
            self.buckets.remove(&key);
        }
        if self.fifo.len() > self.live_count.saturating_mul(4).saturating_add(256) {
            self.compact_fifo();
        }
        Some(entry.buffer.0)
    }

    fn evict_one_oldest(&mut self, evicted: &mut Vec<Box<dyn Any + Send + Sync>>) -> Option<usize> {
        while let Some((seq, evict_key)) = self.fifo.pop_front() {
            let should_evict = self
                .buckets
                .get(&evict_key)
                .and_then(|bucket| bucket.front_seq())
                .is_some_and(|front| front == seq);
            if should_evict {
                if let Some(bucket) = self.buckets.get_mut(&evict_key) {
                    if let Some((freed_bytes, boxed)) = bucket.evict_front() {
                        self.total_bytes = self.total_bytes.saturating_sub(freed_bytes);
                        self.live_count = self.live_count.saturating_sub(1);
                        record_pool_bytes_sub(freed_bytes);
                        POOL_EVICTIONS.fetch_add(1, Ordering::Relaxed);
                        evicted.push(boxed);
                        if bucket.is_empty() {
                            self.buckets.remove(&evict_key);
                        }
                        return Some(freed_bytes);
                    }
                    if bucket.is_empty() {
                        self.buckets.remove(&evict_key);
                    }
                }
            }
        }
        None
    }

    fn push<P, T>(
        &mut self,
        key: PoolKey,
        bytes: usize,
        max_bytes: usize,
        buffer: <P::Device as ComputeDevice>::Buffer<T>,
        evicted: &mut Vec<Box<dyn Any + Send + Sync>>,
    ) -> bool
    where
        P: HephaestusProvider,
        T: eunomia::Pod,
    {
        if let Some(bucket) = self.buckets.get_mut(&key) {
            while bucket.len() >= MAX_BUCKET_DEPTH {
                if let Some((freed_bytes, boxed)) = bucket.evict_front() {
                    self.total_bytes = self.total_bytes.saturating_sub(freed_bytes);
                    self.live_count = self.live_count.saturating_sub(1);
                    record_pool_bytes_sub(freed_bytes);
                    POOL_EVICTIONS.fetch_add(1, Ordering::Relaxed);
                    evicted.push(boxed);
                } else {
                    break;
                }
            }
        }
        while !try_reserve_pool_bytes(bytes, max_bytes) {
            if self.evict_one_oldest(evicted).is_none() {
                return false;
            }
        }
        let bucket = self.buckets.entry(key).or_insert_with(|| {
            Box::new(TypedBucket::<
                SendSyncBuffer<<P::Device as ComputeDevice>::Buffer<T>>,
            >(VecDeque::new()))
        });
        let Some(typed) = bucket
            .as_any_mut()
            .downcast_mut::<TypedBucket<SendSyncBuffer<<P::Device as ComputeDevice>::Buffer<T>>>>()
        else {
            record_pool_bytes_sub(bytes);
            return false;
        };
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        self.fifo.push_back((seq, key));
        typed.0.push_back(TypedEntry {
            seq,
            bytes,
            buffer: SendSyncBuffer(buffer),
        });
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        self.live_count = self.live_count.saturating_add(1);
        if self.fifo.len() > self.live_count.saturating_mul(4).saturating_add(256) {
            self.compact_fifo();
        }
        true
    }

    fn compact_fifo(&mut self) {
        let mut live: Vec<(u64, PoolKey)> = Vec::with_capacity(self.live_count);
        for (&key, bucket) in &self.buckets {
            bucket.for_each_seq(key, &mut live);
        }
        live.sort_unstable_by_key(|(seq, _)| *seq);
        self.fifo = live.into_iter().collect();
    }

    fn drain_all(&mut self, evicted: &mut Vec<Box<dyn Any + Send + Sync>>) {
        for (_, mut bucket) in self.buckets.drain() {
            let (freed_bytes, _) = bucket.drain_into(evicted);
            record_pool_bytes_sub(freed_bytes);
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
                let (freed_bytes, freed_count) = bucket.drain_into(evicted);
                self.total_bytes = self.total_bytes.saturating_sub(freed_bytes);
                self.live_count = self.live_count.saturating_sub(freed_count);
                record_pool_bytes_sub(freed_bytes);
            }
        }
        self.fifo.retain(|(_, key)| key.provider != provider);
    }
}

/// Private wrapper for storing provider device buffers in the global pool.
///
/// Constructed exclusively inside [`PoolShard::push`] for `P: HephaestusProvider`
/// buffers, whose trait safety contract guarantees cross-thread transfer and
/// synchronized sharing safety.
struct SendSyncBuffer<B>(B);

// SAFETY: `SendSyncBuffer` is only constructed inside `PoolShard::push<P, T>`
// for `P: HephaestusProvider` buffers, which are required to be safe to move
// between threads.
unsafe impl<B> Send for SendSyncBuffer<B> {}
// SAFETY: `SendSyncBuffer` is only constructed inside `PoolShard::push<P, T>`
// for `P: HephaestusProvider` buffers and is only accessed while holding the
// owning shard mutex.
unsafe impl<B> Sync for SendSyncBuffer<B> {}

fn buffer_pool_shards() -> &'static [Mutex<PoolShard>; NUM_SHARDS] {
    static SHARDS: OnceLock<[Mutex<PoolShard>; NUM_SHARDS]> = OnceLock::new();
    SHARDS.get_or_init(|| std::array::from_fn(|_| Mutex::new(PoolShard::new())))
}

/// Release all cached buffers held in the global GPU buffer pool.
pub fn drain_buffer_pool() {
    let mut evicted = Vec::new();
    for shard in buffer_pool_shards() {
        let mut pool = shard.lock().unwrap_or_else(PoisonError::into_inner);
        pool.drain_all(&mut evicted);
    }
    drop(evicted);
}

/// Release all cached buffers associated with provider `P` from the global
/// GPU buffer pool.
pub fn drain_buffer_pool_for<P: HephaestusProvider>() {
    let provider = TypeId::of::<P>();
    let mut evicted = Vec::new();
    for shard in buffer_pool_shards() {
        let mut pool = shard.lock().unwrap_or_else(PoisonError::into_inner);
        pool.drain_provider(provider, &mut evicted);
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
    let key = PoolKey {
        provider: TypeId::of::<P>(),
        scalar: TypeId::of::<T>(),
        tier,
        len,
    };
    let shard = &buffer_pool_shards()[shard_index_for(key)];
    let mut pool = shard.lock().unwrap_or_else(PoisonError::into_inner);
    let hit = pool.try_pop::<P, T>(key);
    if hit.is_some() {
        POOL_HITS.fetch_add(1, Ordering::Relaxed);
    } else {
        POOL_MISSES.fetch_add(1, Ordering::Relaxed);
    }
    hit
}

fn return_buffer_to_pool<P, T>(buffer: <P::Device as ComputeDevice>::Buffer<T>)
where
    P: HephaestusProvider,
    T: eunomia::Pod,
{
    let len = buffer.len();
    let Some(bytes) = len.checked_mul(std::mem::size_of::<T>()) else {
        return;
    };
    let max_bytes = pool_max_bytes();
    if bytes == 0 || bytes > MAX_POOL_ENTRY_BYTES || bytes > max_bytes {
        // Unpoolable buffer size: drop directly without counting as a cap eviction.
        return;
    }
    let key = PoolKey {
        provider: TypeId::of::<P>(),
        scalar: TypeId::of::<T>(),
        tier: buffer.tier(),
        len,
    };
    let target_idx = shard_index_for(key);
    let shards = buffer_pool_shards();
    let mut evicted = Vec::new();
    // If the global cap is currently saturated by other shards, opportunistically
    // evict from them with `try_lock` (never blocking or creating lock cycles).
    if POOL_BYTES.load(Ordering::Relaxed).saturating_add(bytes) > max_bytes {
        for (idx, shard) in shards.iter().enumerate() {
            if idx == target_idx {
                continue;
            }
            if let Ok(mut other) = shard.try_lock() {
                while POOL_BYTES.load(Ordering::Relaxed).saturating_add(bytes) > max_bytes {
                    if other.evict_one_oldest(&mut evicted).is_none() {
                        break;
                    }
                }
            }
            if POOL_BYTES.load(Ordering::Relaxed).saturating_add(bytes) <= max_bytes {
                break;
            }
        }
    }
    let pushed = {
        let mut pool = shards[target_idx]
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        pool.push::<P, T>(key, bytes, max_bytes, buffer, &mut evicted)
    };
    if !pushed {
        POOL_EVICTIONS.fetch_add(1, Ordering::Relaxed);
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
    if P::USES_SLAB_POOL && len > 0 && tier == MemoryTier::Device {
        if let Some(res) = P::alloc_slab_uninitialized::<T>(device, len) {
            let buf = match res {
                Ok(buf) => buf,
                Err(HephaestusError::AllocationFailed { .. }) => {
                    POOL_OOM_DRAINS.fetch_add(1, Ordering::Relaxed);
                    P::drain_slab_pool(device);
                    P::alloc_slab_uninitialized::<T>(device, len).unwrap_or_else(|| {
                        device.alloc_uninitialized_with_hint(len, PlacementHint::Tier(tier))
                    })?
                }
                Err(err) => return Err(err),
            };
            debug_assert_eq!(buf.len(), len);
            return Ok(buf);
        }
    }
    if P::POOL_BUFFERS && !P::USES_SLAB_POOL && len > 0 {
        if let Some(pooled) = try_pop_buffer::<P, T>(len, tier) {
            return Ok(pooled);
        }
    }
    match device.alloc_uninitialized_with_hint(len, PlacementHint::Tier(tier)) {
        Ok(buf) => Ok(buf),
        Err(HephaestusError::AllocationFailed { .. }) if P::USES_SLAB_POOL => {
            POOL_OOM_DRAINS.fetch_add(1, Ordering::Relaxed);
            P::drain_slab_pool(device);
            device.alloc_uninitialized_with_hint(len, PlacementHint::Tier(tier))
        }
        Err(HephaestusError::AllocationFailed { .. }) if P::POOL_BUFFERS => {
            POOL_OOM_DRAINS.fetch_add(1, Ordering::Relaxed);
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
    if P::USES_SLAB_POOL && P::SUPPORTS_FILL_ZERO && len > 0 && tier == MemoryTier::Device {
        if let Some(res) = P::alloc_slab_uninitialized::<T>(device, len) {
            let mut buf = match res {
                Ok(buf) => buf,
                Err(HephaestusError::AllocationFailed { .. }) => {
                    POOL_OOM_DRAINS.fetch_add(1, Ordering::Relaxed);
                    P::drain_slab_pool(device);
                    P::alloc_slab_uninitialized::<T>(device, len).unwrap_or_else(|| {
                        device.alloc_uninitialized_with_hint(len, PlacementHint::Tier(tier))
                    })?
                }
                Err(err) => return Err(err),
            };
            debug_assert_eq!(buf.len(), len);
            if let Some(clear_res) = P::fill_zero_buffer::<T>(device, &mut buf) {
                clear_res?;
                return Ok(buf);
            }
            P::recycle_slab_buffer::<T>(device, buf);
        }
    }
    if P::POOL_BUFFERS && !P::USES_SLAB_POOL && P::SUPPORTS_FILL_ZERO && len > 0 {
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
        Err(HephaestusError::AllocationFailed { .. }) if P::USES_SLAB_POOL => {
            POOL_OOM_DRAINS.fetch_add(1, Ordering::Relaxed);
            P::drain_slab_pool(device);
            device.alloc_zeroed_with_hint(len, PlacementHint::Tier(tier))
        }
        Err(HephaestusError::AllocationFailed { .. }) if P::POOL_BUFFERS => {
            POOL_OOM_DRAINS.fetch_add(1, Ordering::Relaxed);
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
    generation: coeus_core::storage::StorageGeneration,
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
            generation: coeus_core::storage::StorageGeneration::default(),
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
            if buffer.len() == 0 {
                return;
            }
            if P::USES_SLAB_POOL && buffer.tier() == MemoryTier::Device {
                if let Ok(device) = P::try_device() {
                    P::recycle_slab_buffer::<T>(device, buffer);
                    return;
                }
            }
            if P::POOL_BUFFERS && !P::USES_SLAB_POOL {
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

    /// Return whether this storage handle exclusively owns its backing buffer.
    #[must_use]
    pub fn is_unique(&self) -> bool {
        Arc::strong_count(&self.buffer) <= 1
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
    fn generation(&self) -> &coeus_core::storage::StorageGeneration {
        &self.buffer.generation
    }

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
            self.buffer.generation.advance();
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
        let mut detached = PooledBuffer::new(replacement);
        detached.generation = self.buffer.generation.fork();
        self.buffer = Arc::new(detached);
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests;
