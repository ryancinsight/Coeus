// ── GradBuffer — zero-overhead gradient accumulation cell ──
//
// Replaces `Arc<Mutex<Tensor<T,B>>>` in every backward node.
//
// # Safety Invariant
//
// `GradBuffer` exposes non-synchronized mutable access to its inner
// `Tensor`.  Coeus' current execution paths uphold that contract by ensuring:
//
//   1. The backward pass (`backward_with_seed`) is a sequential reverse
//      topological traversal, so no two nodes mutate a gradient concurrently.
//   2. Optimizer steps and distributed gradient synchronization run after
//      backward has completed and mutate each parameter gradient serially.
//   3. Public gradient reads clone the tensor value instead of returning a
//      shared alias to the accumulator.
//
// If a future parallel backward path is added, this type must be replaced
// with a type-level borrow token or a proper synchronization primitive.

use coeus_core::{ComputeBackend, Scalar, Shape};
use coeus_tensor::Tensor;
use std::cell::UnsafeCell;

enum GradState<T: Scalar, B: ComputeBackend + Default> {
    /// Unallocated gradient placeholder created for non-leaf intermediates
    /// during forward; materialized lazily on first incoming backward gradient.
    Lazy(Shape),
    /// Materialized gradient tensor holding accumulated gradients.
    Ready(Tensor<T, B>),
    /// Released after its owning non-leaf node completed backward propagation,
    /// retaining `Shape` so retries / multi-backward safely re-materialize.
    Released(Shape),
}

/// Zero-overhead gradient accumulation cell.
///
/// Wraps a lazy/materialized/released `Tensor<T, B>` state in an `UnsafeCell`
/// so that the backward pass can defer intermediate gradient allocations until
/// first write, avoid mutex overhead, and release non-leaf buffers immediately
/// after each node finishes backward propagation.
///
/// See module-level documentation for the single-threaded-backward safety
/// invariant.
pub struct GradBuffer<T: Scalar, B: ComputeBackend + Default>(UnsafeCell<GradState<T, B>>);

// SAFETY: Coeus mutates GradBuffer through serialized backward, optimizer, and
// distributed-gradient phases. The UnsafeCell content is not accessed
// concurrently by the current Coeus execution paths.
unsafe impl<T: Scalar + Send, B: ComputeBackend + Default + Send> Send for GradBuffer<T, B> {}
unsafe impl<T: Scalar + Send, B: ComputeBackend + Default + Send + Sync> Sync for GradBuffer<T, B> {}

impl<T: Scalar, B: ComputeBackend + Default> GradBuffer<T, B> {
    /// Create a new materialized gradient buffer from an initial tensor.
    #[inline]
    pub fn new(tensor: Tensor<T, B>) -> Self {
        GradBuffer(UnsafeCell::new(GradState::Ready(tensor)))
    }

    /// Create an unallocated lazy gradient buffer for a non-leaf intermediate.
    #[inline]
    pub fn lazy(shape: Shape) -> Self {
        GradBuffer(UnsafeCell::new(GradState::Lazy(shape)))
    }

    /// Whether this buffer has not yet allocated a backing tensor.
    #[inline]
    pub fn is_lazy(&self) -> bool {
        // SAFETY: upheld by the serialized gradient-access invariant.
        matches!(unsafe { &*self.0.get() }, GradState::Lazy(_))
    }

    /// Whether this buffer currently holds a live materialized tensor.
    #[inline]
    pub fn is_allocated(&self) -> bool {
        // SAFETY: upheld by the serialized gradient-access invariant.
        matches!(unsafe { &*self.0.get() }, GradState::Ready(_))
    }

    /// Replace the inner state with a materialized gradient tensor.
    #[inline]
    pub fn set(&self, tensor: Tensor<T, B>) {
        // SAFETY: upheld by the serialized gradient-access invariant.
        unsafe {
            *self.0.get() = GradState::Ready(tensor);
        }
    }

    /// Immediately release any materialized gradient tensor held by this cell,
    /// retaining its shape so a subsequent backward pass safely re-allocates.
    #[inline]
    pub fn release(&self) {
        // SAFETY: upheld by the serialized gradient-access invariant.
        let state = unsafe { &mut *self.0.get() };
        match state {
            GradState::Ready(tensor) => {
                let shape = tensor.shape_cloned();
                *state = GradState::Released(shape);
            }
            GradState::Lazy(_) | GradState::Released(_) => {}
        }
    }

    /// Materialize a zeroed tensor if this buffer is currently
    /// [`GradState::Lazy`] or [`GradState::Released`].
    ///
    /// # Errors
    ///
    /// Returns the backend allocation error if zeroed storage allocation fails.
    #[inline]
    pub fn ensure_allocated(&self, backend: &B) -> Result<(), B::Error> {
        // SAFETY: upheld by the serialized gradient-access invariant.
        let state = unsafe { &mut *self.0.get() };
        match state {
            GradState::Lazy(shape) | GradState::Released(shape) => {
                let zeros = Tensor::zeros_on(shape.clone(), backend)?;
                *state = GradState::Ready(zeros);
            }
            GradState::Ready(_) => {}
        }
        Ok(())
    }

    /// Assign `grad` directly on the first incoming write to a lazy/released
    /// buffer (skipping zero-fill and `add_assign`), or accumulate in place when
    /// a materialized gradient is already present.
    ///
    /// # Errors
    ///
    /// Returns the backend error when in-place accumulation fails.
    #[inline]
    pub fn accumulate_or_set(&self, grad: Tensor<T, B>, backend: &B) -> Result<(), B::Error>
    where
        B: coeus_ops::ElementwiseOps<T>,
    {
        // SAFETY: upheld by the serialized gradient-access invariant.
        let state = unsafe { &mut *self.0.get() };
        match state {
            GradState::Ready(existing) => coeus_ops::add_assign(existing, &grad, backend),
            GradState::Lazy(_) | GradState::Released(_) => {
                *state = GradState::Ready(grad);
                Ok(())
            }
        }
    }

    /// Borrow the inner gradient tensor if currently materialized.
    #[inline]
    pub fn try_read(&self) -> Option<&Tensor<T, B>> {
        // SAFETY: upheld by the serialized gradient-access invariant.
        match unsafe { &*self.0.get() } {
            GradState::Ready(tensor) => Some(tensor),
            GradState::Lazy(_) | GradState::Released(_) => None,
        }
    }

    /// Mutably borrow the inner gradient tensor if currently materialized.
    #[inline]
    #[expect(clippy::mut_from_ref, reason = "ratchet ATLAS-COEUS-LINT-RATCHET-097")]
    pub fn try_write(&self) -> Option<&mut Tensor<T, B>> {
        // SAFETY: upheld by the serialized gradient-access invariant.
        match unsafe { &mut *self.0.get() } {
            GradState::Ready(tensor) => Some(tensor),
            GradState::Lazy(_) | GradState::Released(_) => None,
        }
    }

    /// Get a shared reference to the inner gradient tensor.
    ///
    /// # Panics
    ///
    /// Panics if the buffer is unallocated (`Lazy`) or has been released.
    ///
    /// # Safety
    /// No concurrent mutable access may exist when this is called.
    #[inline]
    pub fn read(&self) -> &Tensor<T, B> {
        self.try_read()
            .expect("invariant: GradBuffer::read requires a materialized gradient")
    }

    /// Get a mutable reference to the inner gradient tensor.
    ///
    /// # Panics
    ///
    /// Panics if the buffer is unallocated (`Lazy`) or has been released.
    ///
    /// # Safety
    /// No other reference to the inner tensor may exist when this is called.
    /// This is interior mutability through `UnsafeCell` — the `mut_from_ref`
    /// lint is suppressed because this is the canonical interior-mutability
    /// pattern: the `UnsafeCell` explicitly grants permission for this.
    #[inline]
    pub fn write(&self) -> &mut Tensor<T, B> {
        self.try_write()
            .expect("invariant: GradBuffer::write requires a materialized gradient")
    }

    /// Clone the current gradient tensor value if materialized or lazy.
    ///
    /// Reading a `Lazy` intermediate before backward returns a zero tensor at
    /// the recorded shape without prematurely allocating during forward; a
    /// `Released` intermediate returns `None`.
    #[inline]
    pub fn try_clone_tensor(&self) -> Option<Tensor<T, B>> {
        // SAFETY: upheld by the serialized gradient-access invariant.
        match unsafe { &*self.0.get() } {
            GradState::Ready(tensor) => Some(tensor.clone()),
            GradState::Lazy(shape) => Tensor::zeros_on(shape.clone(), &B::default()).ok(),
            GradState::Released(_) => None,
        }
    }

    /// Clone the current gradient tensor value (used for reading in `Var::grad`).
    #[inline]
    pub fn clone_tensor(&self) -> Tensor<T, B> {
        self.read().clone()
    }
}
