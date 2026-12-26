/// Private module for sealing storage traits to prevent external implementations,
/// guaranteeing memory safety and monomorphization invariants.
#[doc(hidden)]
pub mod private {
    /// Sealed trait to prevent downstream user implementation.
    pub trait Sealed {}
}

/// Mutation clock embedded in the shared allocation record. Its address
/// identifies a live allocation even for empty buffers and pooled devices.
/// This tracks write access only. COW still supplies exclusivity for data.
#[derive(Default)]
pub struct StorageGeneration(std::sync::atomic::AtomicUsize);

impl StorageGeneration {
    /// Read the generation without touching tensor data.
    #[inline]
    pub fn current(&self) -> usize {
        self.0.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Invalidate snapshots before granting write access. A checked increment
    /// prevents a stale snapshot becoming valid again after wraparound.
    #[inline]
    pub fn advance(&self) -> usize {
        use std::sync::atomic::Ordering;
        self.0
            .try_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_add(1))
            .expect("storage generation exhausted")
            + 1
    }

    /// Invalidate the source and carry its generation into a freshly computed
    /// replacement. This handles compact assignments without copying the old
    /// storage first. The replacement can already have its own write history.
    #[inline]
    pub fn replaced_by(&self, replacement: &Self) {
        replacement
            .0
            .fetch_max(self.advance(), std::sync::atomic::Ordering::AcqRel);
    }

    /// After a successful COW copy, invalidate the old snapshots and start
    /// the new, independent allocation at the same generation.
    #[inline]
    pub fn fork(&self) -> Self {
        Self(std::sync::atomic::AtomicUsize::new(self.advance()))
    }
}

/// Immutable storage access.
///
/// # Examples
///
/// ```
/// use coeus_core::{CpuStorage, Storage};
///
/// let s = CpuStorage::<f32>::from_slice(&[1.0, 2.0, 3.0])?;
/// assert_eq!(s.len(), 3);
/// assert!(!s.is_empty());
/// # Ok::<(), coeus_core::BackendError>(())
/// ```
pub trait Storage<T>: private::Sealed + Clone + Send + Sync + 'static {
    /// Clock shared by all handles to this allocation. Mutable access must
    /// advance it, including on the old allocation when a write detaches.
    fn generation(&self) -> &StorageGeneration;

    /// Number of elements stored.
    fn len(&self) -> usize;

    /// True if storage is empty.
    #[inline]
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrow data as a host CPU slice if addressable.
    fn try_as_slice(&self) -> Option<&[T]>;
}

/// Mutable storage access.
pub trait StorageMut<T>: Storage<T> {
    /// Error returned when copy-on-write cannot allocate or copy the storage.
    type Error: std::error::Error + Send + Sync + 'static;

    /// Mutably borrow data as a host CPU slice if addressable.
    ///
    /// A shared allocation may detach before returning the slice.
    ///
    /// # Errors
    ///
    /// Returns the storage error if detachment allocation or copying fails.
    fn try_as_mut_slice(&mut self) -> Result<Option<&mut [T]>, Self::Error>;

    /// Make the storage allocation unique, triggering Copy-On-Write if shared.
    ///
    /// # Errors
    ///
    /// Returns the storage error if detachment allocation or copying fails.
    fn make_unique(&mut self) -> Result<(), Self::Error>;
}

/// Sub-trait for storages that are readable in CPU host memory.
pub trait CpuAddressableStorage<T>: Storage<T> {
    /// Borrow data as a contiguous slice.
    fn as_slice(&self) -> &[T];
}

/// Sub-trait for storages that are mutable in CPU host memory.
///
/// # COW semantics
/// Implementors MUST perform copy-on-write if the underlying
/// allocation is shared.
pub trait CpuAddressableStorageMut<T>: StorageMut<T> + CpuAddressableStorage<T> {
    /// Mutably borrow data as a contiguous slice.
    ///
    /// Triggers COW if buffer is shared.
    ///
    /// # Errors
    /// Returns the storage error if copy-on-write allocation or copying fails.
    fn as_mut_slice(&mut self) -> Result<&mut [T], Self::Error>;
}
