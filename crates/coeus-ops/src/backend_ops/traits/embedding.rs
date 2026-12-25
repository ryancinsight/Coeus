use coeus_core::{ComputeBackend, Scalar};

/// Device-resident embedding lookup and scatter-add backward capability.
///
/// Optional sub-trait implemented by CPU backends and GPU providers backed by
/// `hephaestus_core::EmbeddingOps` so token lookups never copy the `[V, D]`
/// embedding table across the host/device boundary.
pub trait EmbeddingOps<T: Scalar>: ComputeBackend {
    /// Gather `output[i] = table[indices[i]]` for `i in 0..num_indices`.
    ///
    /// Both `table` (`[num_embeddings, embedding_dim]`) and `indices`
    /// (`[num_indices]`) are contiguous device buffers.
    ///
    /// # Errors
    ///
    /// Returns a typed backend error if any index is `>= num_embeddings`, buffer
    /// lengths disagree, or backend dispatch fails.
    fn embedding_gather_storage(
        &self,
        table: &Self::DeviceBuffer<T>,
        num_embeddings: usize,
        embedding_dim: usize,
        indices: &Self::DeviceBuffer<u32>,
        num_indices: usize,
    ) -> Result<Self::DeviceBuffer<T>, Self::Error>;

    /// Gather `output[i] = table[indices[i]]` for `i in 0..num_indices` without
    /// device-to-host out-of-range index readback.
    ///
    /// Callers must guarantee every index in `indices` is `< num_embeddings`.
    /// The default implementation delegates to [`Self::embedding_gather_storage`].
    ///
    /// # Errors
    ///
    /// Returns a typed backend error if buffer lengths disagree or dispatch fails.
    fn embedding_gather_unchecked_storage(
        &self,
        table: &Self::DeviceBuffer<T>,
        num_embeddings: usize,
        embedding_dim: usize,
        indices: &Self::DeviceBuffer<u32>,
        num_indices: usize,
    ) -> Result<Self::DeviceBuffer<T>, Self::Error> {
        self.embedding_gather_storage(table, num_embeddings, embedding_dim, indices, num_indices)
    }

    /// Scatter-add `grad_output` (`[num_indices, embedding_dim]`) into a fresh
    /// zero-initialized `[num_embeddings, embedding_dim]` gradient buffer,
    /// zeroing `padding_idx` when provided.
    ///
    /// # Errors
    ///
    /// Returns a typed backend error if `padding_idx >= num_embeddings`, any
    /// index is `>= num_embeddings`, buffer lengths disagree, or dispatch fails.
    fn embedding_scatter_add_storage(
        &self,
        num_embeddings: usize,
        embedding_dim: usize,
        indices: &Self::DeviceBuffer<u32>,
        num_indices: usize,
        grad_output: &Self::DeviceBuffer<T>,
        padding_idx: Option<usize>,
    ) -> Result<Self::DeviceBuffer<T>, Self::Error>;

    /// Scatter-add `grad_output` (`[num_indices, embedding_dim]`) into a fresh
    /// zero-initialized `[num_embeddings, embedding_dim]` gradient buffer
    /// without device-to-host out-of-range index readback, zeroing
    /// `padding_idx` when provided.
    ///
    /// Callers must guarantee every index in `indices` is `< num_embeddings`
    /// and `padding_idx < num_embeddings` when `Some`.
    /// The default implementation delegates to [`Self::embedding_scatter_add_storage`].
    ///
    /// # Errors
    ///
    /// Returns a typed backend error if `padding_idx >= num_embeddings`, buffer
    /// lengths disagree, or dispatch fails.
    fn embedding_scatter_add_unchecked_storage(
        &self,
        num_embeddings: usize,
        embedding_dim: usize,
        indices: &Self::DeviceBuffer<u32>,
        num_indices: usize,
        grad_output: &Self::DeviceBuffer<T>,
        padding_idx: Option<usize>,
    ) -> Result<Self::DeviceBuffer<T>, Self::Error> {
        self.embedding_scatter_add_storage(
            num_embeddings,
            embedding_dim,
            indices,
            num_indices,
            grad_output,
            padding_idx,
        )
    }
}
