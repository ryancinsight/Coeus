//! Generic backend selector and provider seam over one Hephaestus device.
//!
//! This module owns the [`HephaestusProvider`] device-acquisition trait and the
//! [`HephaestusBackend`] type with its [`ComputeBackend`] implementation.
//! Operation dispatch lives in the per-operation modules; they are generic over
//! the provider selected here.

use crate::{error::HephaestusBackendError, storage::HephaestusStorage};
use coeus_core::{BackendError, ComputeBackend, Scalar, StorageMut};
use hephaestus_core::{ComputeDevice, DeviceBuffer};
use std::future::Ready;

/// Common provider identity and device acquisition seam.
///
/// # Safety
///
/// An implementation must ensure that every typed buffer exposed by its
/// [`hephaestus_core::ComputeDevice`] remains safe to retain behind an
/// `Arc` and to move between Coeus worker threads. Provider kernels must also
/// synchronize access according to their device API's contract.
pub unsafe trait HephaestusProvider: Send + Sync + Clone + Copy + Default + 'static {
    /// Concrete Hephaestus device type selected by this provider.
    type Device: ComputeDevice + Send + Sync + 'static;

    /// Coeus error type used by this provider's storage and dispatch boundary.
    type Error: std::error::Error
        + From<coeus_core::BackendError>
        + From<HephaestusBackendError>
        + Send
        + Sync
        + 'static;

    /// Stable backend name used by Coeus diagnostics.
    const NAME: &'static str;

    /// Whether allocations for this provider participate in the bounded
    /// exact-length device buffer pool.
    ///
    /// Defaults to `false` so synthetic test providers remain deterministic.
    const POOL_BUFFERS: bool = false;

    /// Whether [`Self::fill_zero_buffer`] clears pooled buffers directly on the
    /// device without host transfer.
    ///
    /// When `false`, [`alloc_pooled_zeroed`](crate::storage::alloc_pooled_zeroed)
    /// skips popping from the pool to avoid wasted pop/re-push churn and inflated
    /// hit metrics.
    const SUPPORTS_FILL_ZERO: bool = false;

    /// Whether this provider manages variable-length allocations via its own
    /// size-class slab pool ([`Self::alloc_slab_uninitialized`] and
    /// [`Self::recycle_slab_buffer`]), bypassing Coeus's exact-length pool to
    /// avoid double-pooling.
    ///
    /// # Safety Contract
    ///
    /// Providers setting this to `true` must ensure slab allocations report
    /// exact logical `buf.len() == len` on [`themis::MemoryTier::Device`] and
    /// only accept uniquely owned, unaliased handles back into the slab pool.
    const USES_SLAB_POOL: bool = false;

    /// Allocate an uninitialized buffer from the provider's slab pool when
    /// [`Self::USES_SLAB_POOL`] is `true`.
    ///
    /// Returning `None` falls back to standard device allocation.
    ///
    /// # Safety Contract
    ///
    /// On `Ok(buf)`, `buf.len()` must equal `len` and `buf.tier()` must be
    /// [`themis::MemoryTier::Device`].
    #[inline]
    fn alloc_slab_uninitialized<T: eunomia::Pod>(
        _device: &Self::Device,
        _len: usize,
    ) -> Option<hephaestus_core::Result<<Self::Device as ComputeDevice>::Buffer<T>>> {
        None
    }

    /// Return a uniquely owned buffer to the provider's slab pool when
    /// [`Self::USES_SLAB_POOL`] is `true`.
    ///
    /// # Safety Contract
    ///
    /// Callers must pass only uniquely owned, unaliased device buffers that are
    /// no longer referenced or queued for future mutation. Implementations must
    /// ignore foreign handles and duplicate recycles rather than corrupting
    /// pool state.
    #[inline]
    fn recycle_slab_buffer<T: eunomia::Pod>(
        _device: &Self::Device,
        _buffer: <Self::Device as ComputeDevice>::Buffer<T>,
    ) {
    }

    /// Drain all idle buffers held in the provider's slab pool (used during OOM
    /// recovery).
    #[inline]
    fn drain_slab_pool(_device: &Self::Device) {}

    /// Clear `buffer` to zero bytes directly on the provider device when
    /// supported.
    ///
    /// Returning `None` falls back to uploading a zeroed host slice via
    /// [`ComputeBackend::copy_to_device`].
    #[inline]
    fn fill_zero_buffer<T: Scalar>(
        _device: &Self::Device,
        _buffer: &mut <Self::Device as ComputeDevice>::Buffer<T>,
    ) -> Option<hephaestus_core::Result<()>> {
        None
    }

    /// Execute `f` inside a deferred command-encoder batching scope on `device`
    /// when supported by the provider.
    ///
    /// Defaults to calling `f(device)` immediately.
    #[inline]
    fn with_batch<R>(
        device: &Self::Device,
        f: impl FnOnce(&Self::Device) -> Result<R, Self::Error>,
    ) -> Result<R, Self::Error> {
        f(device)
    }

    /// Flush any pending deferred command-encoder batch on `device` without
    /// closing active batch scopes.
    ///
    /// # Errors
    ///
    /// Returns any backend submission or validation error raised by the flush.
    #[inline]
    fn flush_batch(_device: &Self::Device) -> hephaestus_core::Result<()> {
        Ok(())
    }

    /// Acquire the provider device, reporting acquisition failures.
    ///
    /// There is no infallible accessor: every caller propagates the typed
    /// acquisition failure (ADR 0079).
    ///
    /// # Errors
    ///
    /// Returns the provider's typed acquisition failure.
    fn try_device() -> hephaestus_core::Result<&'static Self::Device>;
}

/// Generic Coeus backend implementation over one Hephaestus provider.
#[derive(Debug)]
pub struct HephaestusBackend<P>(std::marker::PhantomData<P>);

impl<P> Copy for HephaestusBackend<P> {}

impl<P> Clone for HephaestusBackend<P> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<P> Default for HephaestusBackend<P> {
    fn default() -> Self {
        Self::new()
    }
}

impl<P> HephaestusBackend<P> {
    /// Construct the zero-sized generic backend selector.
    #[must_use]
    pub const fn new() -> Self {
        Self(std::marker::PhantomData)
    }
}

// SAFETY: provider storage never exposes host slices, and successful fill and
// transfer operations initialize their complete destination buffers.
unsafe impl<P> ComputeBackend for HephaestusBackend<P>
where
    P: HephaestusProvider,
{
    type Error = P::Error;
    type DeviceBuffer<T: Scalar> = HephaestusStorage<P, T>;
    type KernelDescriptor = ();
    type DispatchFuture<T: Scalar> = Ready<T>;

    fn name(&self) -> &'static str {
        P::NAME
    }

    fn num_threads(&self) -> usize {
        1
    }

    unsafe fn allocate<T: Scalar>(&self, len: usize) -> Result<Self::DeviceBuffer<T>, Self::Error> {
        // SAFETY: the caller of this unsafe backend method must initialize the
        // returned buffer before any read.
        unsafe { HephaestusStorage::uninitialized(len) }
            .map_err(|source| P::Error::from(HephaestusBackendError::device("allocate", source)))
    }

    fn allocate_zeroed<T: Scalar>(&self, len: usize) -> Result<Self::DeviceBuffer<T>, Self::Error> {
        HephaestusStorage::new(len).map_err(|source| {
            P::Error::from(HephaestusBackendError::device("allocate_zeroed", source))
        })
    }

    fn fill_zero<T: Scalar>(&self, dst: &mut Self::DeviceBuffer<T>) -> Result<(), Self::Error> {
        if dst.buffer().is_empty() {
            return Ok(());
        }
        if let Ok(device) = P::try_device() {
            dst.make_unique()?;
            if let Some(res) = dst.with_buffer_mut(|buf| P::fill_zero_buffer(device, buf)) {
                res.map_err(|source| {
                    P::Error::from(HephaestusBackendError::device("fill_zero", source))
                })?;
                return Ok(());
            }
        }
        let values = vec![T::ZERO; dst.buffer().len()];
        self.copy_to_device(&values, dst)
    }

    fn fill<T: Scalar>(&self, dst: &mut Self::DeviceBuffer<T>, val: T) -> Result<(), Self::Error> {
        let values = vec![val; dst.buffer().len()];
        self.copy_to_device(&values, dst)
    }

    fn copy_to_device<T: Scalar>(
        &self,
        src: &[T],
        dst: &mut Self::DeviceBuffer<T>,
    ) -> Result<(), Self::Error> {
        if src.len() != dst.buffer().len() {
            return Err(BackendError::BufferLengthMismatch {
                operation: "copy_to_device",
                source_len: src.len(),
                destination_len: dst.buffer().len(),
            }
            .into());
        }
        let device = P::try_device().map_err(|source| {
            P::Error::from(HephaestusBackendError::device("copy_to_device", source))
        })?;
        dst.make_unique()?;
        device.write_buffer(dst.buffer(), src).map_err(|source| {
            P::Error::from(HephaestusBackendError::device("copy_to_device", source))
        })
    }

    fn copy_to_host<T: Scalar>(
        &self,
        src: &Self::DeviceBuffer<T>,
        dst: &mut [T],
    ) -> Result<(), Self::Error> {
        if src.buffer().len() != dst.len() {
            return Err(BackendError::BufferLengthMismatch {
                operation: "copy_to_host",
                source_len: src.buffer().len(),
                destination_len: dst.len(),
            }
            .into());
        }
        P::try_device()
            .map_err(|source| {
                P::Error::from(HephaestusBackendError::device("copy_to_host", source))
            })?
            .download(src.buffer(), dst)
            .map_err(|source| {
                P::Error::from(HephaestusBackendError::device("copy_to_host", source))
            })
    }
}

impl<P> coeus_ops::BatchControlOps for HephaestusBackend<P>
where
    P: HephaestusProvider,
{
    fn with_batch<R>(
        &self,
        f: impl FnOnce(&Self) -> Result<R, Self::Error>,
    ) -> Result<R, Self::Error> {
        let device = P::try_device().map_err(|source| {
            P::Error::from(HephaestusBackendError::device("with_batch", source))
        })?;
        P::with_batch(device, |_| f(self))
    }

    fn flush_batch(&self) -> Result<(), Self::Error> {
        let device = P::try_device().map_err(|source| {
            P::Error::from(HephaestusBackendError::device("flush_batch", source))
        })?;
        P::flush_batch(device)
            .map_err(|source| P::Error::from(HephaestusBackendError::device("flush_batch", source)))
    }
}
