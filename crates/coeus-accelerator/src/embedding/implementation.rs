use super::{
    embedding_gather, embedding_gather_unchecked, embedding_scatter_add,
    embedding_scatter_add_unchecked, EmbeddingProvider,
};
use crate::{HephaestusBackend, HephaestusBackendError, HephaestusStorage};
use coeus_core::Scalar;

impl<P, T> coeus_ops::EmbeddingOps<T> for HephaestusBackend<P>
where
    P: EmbeddingProvider<T>,
    T: Scalar,
{
    fn embedding_gather_storage(
        &self,
        table: &Self::DeviceBuffer<T>,
        num_embeddings: usize,
        embedding_dim: usize,
        indices: &Self::DeviceBuffer<u32>,
        num_indices: usize,
    ) -> Result<Self::DeviceBuffer<T>, Self::Error> {
        embedding_gather::<P, T>(
            table.buffer(),
            num_embeddings,
            embedding_dim,
            indices.buffer(),
            num_indices,
        )
        .map(|buffer| {
            // SAFETY: `gather_into` initializes all `num_indices * embedding_dim`
            // output elements (or allocates zeroed length 0).
            unsafe { HephaestusStorage::from_buffer(buffer) }
        })
        .map_err(|source| {
            P::Error::from(HephaestusBackendError::device("embedding_gather", source))
        })
    }

    fn embedding_gather_unchecked_storage(
        &self,
        table: &Self::DeviceBuffer<T>,
        num_embeddings: usize,
        embedding_dim: usize,
        indices: &Self::DeviceBuffer<u32>,
        num_indices: usize,
    ) -> Result<Self::DeviceBuffer<T>, Self::Error> {
        embedding_gather_unchecked::<P, T>(
            table.buffer(),
            num_embeddings,
            embedding_dim,
            indices.buffer(),
            num_indices,
        )
        .map(|buffer| {
            // SAFETY: `gather_into_unchecked` initializes all
            // `num_indices * embedding_dim` output elements (or allocates
            // zeroed length 0).
            unsafe { HephaestusStorage::from_buffer(buffer) }
        })
        .map_err(|source| {
            P::Error::from(HephaestusBackendError::device(
                "embedding_gather_unchecked",
                source,
            ))
        })
    }

    fn embedding_scatter_add_storage(
        &self,
        num_embeddings: usize,
        embedding_dim: usize,
        indices: &Self::DeviceBuffer<u32>,
        num_indices: usize,
        grad_output: &Self::DeviceBuffer<T>,
        padding_idx: Option<usize>,
    ) -> Result<Self::DeviceBuffer<T>, Self::Error> {
        embedding_scatter_add::<P, T>(
            num_embeddings,
            embedding_dim,
            indices.buffer(),
            num_indices,
            grad_output.buffer(),
            padding_idx,
        )
        .map(|buffer| {
            // SAFETY: `embedding_scatter_add` allocates a zeroed buffer before
            // dispatching `scatter_add_into_with_padding`.
            unsafe { HephaestusStorage::from_buffer(buffer) }
        })
        .map_err(|source| {
            P::Error::from(HephaestusBackendError::device(
                "embedding_scatter_add",
                source,
            ))
        })
    }

    fn embedding_scatter_add_unchecked_storage(
        &self,
        num_embeddings: usize,
        embedding_dim: usize,
        indices: &Self::DeviceBuffer<u32>,
        num_indices: usize,
        grad_output: &Self::DeviceBuffer<T>,
        padding_idx: Option<usize>,
    ) -> Result<Self::DeviceBuffer<T>, Self::Error> {
        embedding_scatter_add_unchecked::<P, T>(
            num_embeddings,
            embedding_dim,
            indices.buffer(),
            num_indices,
            grad_output.buffer(),
            padding_idx,
        )
        .map(|buffer| {
            // SAFETY: `embedding_scatter_add_unchecked` allocates a zeroed buffer
            // before dispatching `scatter_add_into_unchecked`.
            unsafe { HephaestusStorage::from_buffer(buffer) }
        })
        .map_err(|source| {
            P::Error::from(HephaestusBackendError::device(
                "embedding_scatter_add_unchecked",
                source,
            ))
        })
    }
}
