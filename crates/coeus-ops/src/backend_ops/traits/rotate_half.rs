use coeus_core::{ComputeBackend, Layout, Scalar};

/// Backend-selected half-vector rotation used by rotary embeddings.
pub trait RotateHalfOps<T: Scalar>: ComputeBackend {
    /// Allocate and initialize storage for `[-x₂, x₁]` along the final axis.
    ///
    /// # Errors
    ///
    /// Returns a typed backend failure for an invalid rank, odd final extent,
    /// allocation failure, layout failure, or provider dispatch failure.
    fn rotate_half_storage(
        &self,
        input: &Self::DeviceBuffer<T>,
        layout: &Layout,
    ) -> Result<Self::DeviceBuffer<T>, Self::Error>;

    /// Whether [`Self::try_rope_storage`] is backed by a fused kernel on this
    /// backend (used by attention to skip pre-RoPE layout compaction when unfused).
    fn supports_fused_rope(&self) -> bool {
        false
    }

    /// Optional fused NeoX half-rotated RoPE over compact zero-offset
    /// `[batch, heads, seq_len, head_dim]` input and `[>= pos_offset + seq_len, head_dim / 2]`
    /// `cos`/`sin` tables.
    ///
    /// Returning `None` directs callers to use the standard unfused composition.
    #[allow(clippy::too_many_arguments)]
    fn try_rope_storage(
        &self,
        _x: &Self::DeviceBuffer<T>,
        _cos: &Self::DeviceBuffer<T>,
        _sin: &Self::DeviceBuffer<T>,
        _batch: usize,
        _heads: usize,
        _seq_len: usize,
        _head_dim: usize,
        _pos_offset: usize,
    ) -> Option<Result<Self::DeviceBuffer<T>, Self::Error>> {
        None
    }
}
