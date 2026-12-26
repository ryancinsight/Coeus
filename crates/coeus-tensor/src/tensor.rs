// ── Tensor ──
// Core N-dimensional tensor type.

use std::marker::PhantomData;

use coeus_core::{
    BackendError, ComputeBackend, CpuAddressableStorage, CpuAddressableStorageMut, Layout,
    MoiraiBackend, Scalar, Shape, Storage, StorageMut, Strides,
};
use thiserror::Error;

mod host;

#[path = "tensor_storage.rs"]
mod tensor_storage;

/// Failure while transferring a tensor between different backends.
#[derive(Debug, Error)]
pub enum TensorTransferError<SourceError, DestinationError>
where
    SourceError: std::error::Error + 'static,
    DestinationError: std::error::Error + 'static,
{
    /// The source backend could not copy its storage to the host.
    #[error("source backend transfer failed")]
    Source(#[source] SourceError),
    /// The destination backend could not allocate or populate storage.
    #[error("destination backend transfer failed")]
    Destination(#[source] DestinationError),
}

/// Generic N-dimensional tensor.
///
/// # Type parameters
/// - `T`: scalar element type (f32, f64, etc.)
/// - `B`: execution backend (default: `MoiraiBackend`)
///
/// # COW semantics
/// Clones and views are zero-copy snapshots. A write through either handle
/// detaches the writer and leaves existing reads valid, including borrowed
/// CPU slices. Use [`Self::shares_storage_with`] to detect divergence and
/// [`Self::storage_version`] to detect write access since a save. A mutable
/// grant counts even if unused. Nested grants may advance more than once.
/// Replacing a whole tensor is rebinding, outside the storage write contract.
///
/// # Examples
///
/// Create a 2×3 tensor from a flat slice and inspect its shape:
///
/// ```
/// use coeus_tensor::Tensor;
///
/// let t: Tensor<f32> = Tensor::from_slice([2, 3], &[1., 2., 3., 4., 5., 6.])
///     .expect("example tensor allocation succeeds");
/// assert_eq!(t.shape(), &[2, 3]);
/// assert_eq!(t.numel(), 6);
/// assert_eq!(t.as_slice(), &[1., 2., 3., 4., 5., 6.]);
/// ```
///
/// Zero-copy views share storage:
///
/// ```
/// use coeus_tensor::Tensor;
///
/// let t: Tensor<f32> = Tensor::from_slice([2, 3], &[1., 2., 3., 4., 5., 6.])
///     .expect("example tensor allocation succeeds");
/// let row = t.slice(&[(0, 1), (0, 3)]); // first row
/// assert_eq!(row.shape(), &[1, 3]);
/// assert_eq!(row.as_slice(), &[1., 2., 3.]);
/// ```
pub struct Tensor<T: Scalar, B: ComputeBackend = MoiraiBackend> {
    pub(crate) saved_version: usize,
    pub(crate) storage: B::DeviceBuffer<T>,
    pub(crate) layout: Layout,
    pub(crate) _backend: PhantomData<B>,
}

impl<T: Scalar, B: ComputeBackend> Clone for Tensor<T, B> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            saved_version: self.storage_version(),
            storage: self.storage.clone(),
            layout: self.layout.clone(),
            _backend: PhantomData,
        }
    }
}

// ── Basic accessors ──

impl<T: Scalar, B: ComputeBackend> Tensor<T, B> {
    #[inline]
    fn checked_numel(shape: &[usize], operation: &'static str) -> Result<usize, B::Error> {
        shape.iter().try_fold(1usize, |product, &dimension| {
            product.checked_mul(dimension).ok_or_else(|| {
                BackendError::Overflow {
                    operation,
                    reason: "shape element count exceeds usize",
                }
                .into()
            })
        })
    }

    /// Number of dimensions.
    ///
    /// # Examples
    ///
    /// ```
    /// use coeus_tensor::Tensor;
    /// use coeus_core::SequentialBackend;
    ///
    /// let t = Tensor::<f32, SequentialBackend>::from_slice(vec![2, 3, 4], &[0.0; 24])
    ///     .expect("example tensor allocation succeeds");
    /// assert_eq!(t.ndim(), 3);
    /// ```
    #[inline]
    pub fn ndim(&self) -> usize {
        self.layout.ndim()
    }

    /// Total number of elements.
    ///
    /// # Examples
    ///
    /// ```
    /// use coeus_tensor::Tensor;
    /// use coeus_core::SequentialBackend;
    ///
    /// let t = Tensor::<f32, SequentialBackend>::from_slice(vec![2, 3, 4], &[0.0; 24])
    ///     .expect("example tensor allocation succeeds");
    /// assert_eq!(t.numel(), 24);
    /// ```
    #[inline]
    pub fn numel(&self) -> usize {
        self.layout.numel()
    }

    /// Shape as slice.
    ///
    /// # Examples
    ///
    /// ```
    /// use coeus_tensor::Tensor;
    /// use coeus_core::SequentialBackend;
    ///
    /// let t = Tensor::<f32, SequentialBackend>::from_slice(vec![2, 3], &[0.0; 6])
    ///     .expect("example tensor allocation succeeds");
    /// assert_eq!(t.shape(), &[2, 3]);
    /// ```
    #[inline]
    pub fn shape(&self) -> &[usize] {
        self.layout.shape()
    }

    /// Clone shape.
    #[inline]
    pub fn shape_cloned(&self) -> Shape {
        self.layout.shape_cloned()
    }

    /// Strides as slice.
    #[inline]
    pub fn strides(&self) -> &[usize] {
        self.layout.strides()
    }

    /// Clone strides.
    #[inline]
    pub fn strides_cloned(&self) -> Strides {
        self.layout.strides_cloned()
    }

    /// Reference to layout.
    #[inline]
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Generation of the current allocation. Compare for equality within
    /// one allocation only. After a fork both sides advance independently.
    #[inline]
    pub fn storage_version(&self) -> usize {
        self.storage.generation().current()
    }

    /// Whether both live handles reference the same allocation, independent
    /// of their layouts. This does not imply overlapping logical elements.
    #[inline]
    pub fn shares_storage_with(&self, other: &Self) -> bool {
        std::ptr::eq(self.storage.generation(), other.storage.generation())
    }

    /// Check a snapshot captured by cloning or constructing a view. Clone
    /// again to establish a fresh baseline for a subsequent forward pass.
    ///
    /// # Errors
    /// Returns [`BackendError::VersionMismatch`] on intervening write access.
    #[inline]
    pub fn validate_snapshot(&self, operation: &'static str) -> Result<(), B::Error> {
        let current = self.storage_version();
        if current != self.saved_version {
            return Err(BackendError::VersionMismatch {
                operation,
                saved: self.saved_version,
                current,
            }
            .into());
        }
        Ok(())
    }

    /// Reference to storage.
    #[inline]
    pub fn storage(&self) -> &B::DeviceBuffer<T> {
        &self.storage
    }

    /// Mutable reference to storage.
    ///
    /// # Errors
    ///
    /// Returns the backend storage error if copy-on-write detachment fails.
    #[inline]
    pub fn storage_mut(&mut self) -> Result<&mut B::DeviceBuffer<T>, B::Error> {
        self.storage.make_unique()?;
        Ok(&mut self.storage)
    }

    /// Mutable reference to storage and reference to layout.
    ///
    /// # Errors
    ///
    /// Returns the backend storage error if copy-on-write detachment fails.
    #[inline]
    pub fn storage_mut_and_layout(
        &mut self,
    ) -> Result<(&mut B::DeviceBuffer<T>, &Layout), B::Error> {
        self.storage.make_unique()?;
        Ok((&mut self.storage, &self.layout))
    }

    /// Mutable references to storage and layout without eagerly making the
    /// storage unique.
    ///
    /// Backend operations that mutate the existing allocation must preserve
    /// copy-on-write through [`StorageMut::make_unique`]. Operations that
    /// replace the allocation can instead read the shared storage and install
    /// a compact result without first copying the source allocation.
    #[inline]
    pub fn storage_and_layout_mut(&mut self) -> (&mut B::DeviceBuffer<T>, &mut Layout) {
        // The backend may replace storage without calling make_unique.
        self.storage.generation().advance();
        (&mut self.storage, &mut self.layout)
    }

    /// True if the layout is row-major contiguous.
    #[inline]
    pub fn is_contiguous(&self) -> bool {
        self.layout.is_contiguous()
    }
}

impl<T: Scalar, B: ComputeBackend> Tensor<T, B>
where
    B::DeviceBuffer<T>: CpuAddressableStorage<T>,
{
    /// Borrow data as contiguous slice.
    ///
    /// # Panics
    /// If the tensor is not contiguous.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        assert!(self.is_contiguous(), "as_slice requires contiguous tensor");
        let start = self.layout.offset();
        let len = self.numel();
        &self.storage.as_slice()[start..start + len]
    }

    /// Get element at logical index.
    #[inline]
    pub fn get(&self, index: &[usize]) -> T
    where
        T: Copy,
    {
        let off = self.layout.physical_index(index);
        self.storage.as_slice()[off]
    }
}

// ── Mutation & Scalar-bound operations ──

impl<T: Scalar, B: ComputeBackend> Tensor<T, B>
where
    B::DeviceBuffer<T>: CpuAddressableStorageMut<T>,
{
    /// Mutably borrow data as contiguous slice.
    ///
    /// Invalidates saved snapshots and detaches this writer if shared.
    ///
    /// # Errors
    /// Returns the backend storage error if copy-on-write allocation or copying fails.
    ///
    /// # Panics
    /// If the tensor is not contiguous.
    #[inline]
    pub fn as_mut_slice(&mut self) -> Result<&mut [T], B::Error> {
        assert!(
            self.is_contiguous(),
            "as_mut_slice requires contiguous tensor"
        );
        let start = self.layout.offset();
        let len = self.numel();
        let storage = self.storage.as_mut_slice()?;
        Ok(&mut storage[start..start + len])
    }

    /// Set one logical element. Saved snapshots are invalidated before writing.
    /// Other views keep their original values.
    ///
    /// # Errors
    /// Returns the backend storage error if copy-on-write allocation or copying fails.
    #[inline]
    pub fn set(&mut self, index: &[usize], val: T) -> Result<(), B::Error> {
        let off = self.layout.physical_index(index);
        self.storage.as_mut_slice()?[off] = val;
        Ok(())
    }
}

impl<T: Scalar, B: ComputeBackend + Default> Tensor<T, B> {
    /// Expose logical row-major host values on `B::default()`.
    #[inline]
    pub fn host_cow(&self) -> Result<std::borrow::Cow<'_, [T]>, B::Error> {
        self.host_cow_on(&B::default())
    }

    /// Materialize logical tensor values in row-major order on the host.
    #[inline]
    pub fn to_vec(&self) -> Result<Vec<T>, B::Error> {
        self.to_vec_on(&B::default())
    }

    /// Make this tensor contiguous in-place on the given backend.
    #[inline]
    pub fn make_contiguous_on(&mut self, backend: &B) -> Result<(), B::Error> {
        if self.is_contiguous() {
            return Ok(());
        }
        let compact = self.to_contiguous_on(backend)?;
        self.storage
            .generation()
            .replaced_by(compact.storage.generation());
        *self = compact;
        Ok(())
    }

    /// Contiguous snapshot (shares an already contiguous zero-offset allocation) on the given backend.
    #[inline]
    pub fn to_contiguous_on(&self, backend: &B) -> Result<Self, B::Error> {
        if self.is_contiguous() && self.layout.offset() == 0 {
            return Ok(self.clone());
        }
        let values = self.to_vec_on(backend)?;
        Self::from_slice_on(self.shape_cloned(), &values, backend)
    }

    /// Make this tensor contiguous in-place.
    #[inline]
    pub fn make_contiguous(&mut self) -> Result<(), B::Error> {
        self.make_contiguous_on(&B::default())
    }

    /// Contiguous snapshot (shares an already contiguous zero-offset allocation).
    #[inline]
    pub fn to_contiguous(&self) -> Result<Self, B::Error> {
        self.to_contiguous_on(&B::default())
    }
}

impl<T: Scalar, B: ComputeBackend + Default> Tensor<T, B> {
    /// Create a new tensor filled with zeros.
    #[inline]
    pub fn zeros<S: Into<Shape>>(shape: S) -> Result<Self, B::Error> {
        Self::zeros_on(shape, &B::default())
    }

    /// Create a new tensor filled with ones.
    #[inline]
    pub fn ones<S: Into<Shape>>(shape: S) -> Result<Self, B::Error> {
        Self::ones_on(shape, &B::default())
    }

    /// Create a new tensor filled with a constant value.
    #[inline]
    pub fn full<S: Into<Shape>>(shape: S, value: T) -> Result<Self, B::Error> {
        Self::full_on(shape, value, &B::default())
    }

    /// Create from a slice of data and a shape.
    ///
    /// # Errors
    /// Returns a storage error when the shape does not match `data` or the
    /// backend cannot allocate or copy the values.
    #[inline]
    pub fn from_slice<S: Into<Shape>>(shape: S, data: &[T]) -> Result<Self, B::Error> {
        Self::from_slice_on(shape, data, &B::default())
    }

    /// Create a 1-D tensor from a vector.
    #[inline]
    pub fn from_vec(data: Vec<T>) -> Result<Self, B::Error> {
        let n = data.len();
        Self::from_slice([n], &data)
    }

    /// Copy tensor memory to a new backend.
    pub fn to_backend<NewB: ComputeBackend + Default>(
        &self,
        backend: &NewB,
    ) -> Result<Tensor<T, NewB>, TensorTransferError<B::Error, NewB::Error>> {
        self.to_backend_on(&B::default(), backend)
    }
}
