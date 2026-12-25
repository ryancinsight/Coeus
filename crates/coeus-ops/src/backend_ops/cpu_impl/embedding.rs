use crate::{CpuBackend, EmbeddingOps};
use coeus_core::{BackendError, CpuAddressableStorage, CpuAddressableStorageMut, Scalar};

impl<T, B> EmbeddingOps<T> for B
where
    T: Scalar,
    B: CpuBackend,
    B::DeviceBuffer<T>: CpuAddressableStorage<T> + CpuAddressableStorageMut<T>,
    B::DeviceBuffer<u32>: CpuAddressableStorage<u32>,
{
    fn embedding_gather_storage(
        &self,
        table: &Self::DeviceBuffer<T>,
        num_embeddings: usize,
        embedding_dim: usize,
        indices: &Self::DeviceBuffer<u32>,
        num_indices: usize,
    ) -> Result<Self::DeviceBuffer<T>, Self::Error> {
        let table_len =
            num_embeddings
                .checked_mul(embedding_dim)
                .ok_or_else(|| BackendError::Storage {
                    operation: "embedding_gather_storage",
                    reason: "num_embeddings * embedding_dim overflows usize".to_owned(),
                })?;
        let out_len =
            num_indices
                .checked_mul(embedding_dim)
                .ok_or_else(|| BackendError::Storage {
                    operation: "embedding_gather_storage",
                    reason: "num_indices * embedding_dim overflows usize".to_owned(),
                })?;
        let t_slice = table.as_slice();
        let i_slice = indices.as_slice();
        if t_slice.len() < table_len {
            return Err(BackendError::ShapeMismatch {
                operation: "embedding_gather_storage",
                lhs: vec![t_slice.len()],
                rhs: vec![table_len],
            });
        }
        if i_slice.len() < num_indices {
            return Err(BackendError::ShapeMismatch {
                operation: "embedding_gather_storage",
                lhs: vec![i_slice.len()],
                rhs: vec![num_indices],
            });
        }
        let mut out = self.allocate_zeroed(out_len)?;
        let out_slice = out.as_mut_slice()?;
        for (pos, &raw_idx) in i_slice[..num_indices].iter().enumerate() {
            let idx = raw_idx as usize;
            if idx >= num_embeddings {
                return Err(BackendError::IndexOutOfRange {
                    operation: "embedding_gather_storage",
                    position: pos,
                    index: idx,
                    bound: num_embeddings,
                });
            }
            let src_start = idx * embedding_dim;
            let dst_start = pos * embedding_dim;
            out_slice[dst_start..dst_start + embedding_dim]
                .copy_from_slice(&t_slice[src_start..src_start + embedding_dim]);
        }
        Ok(out)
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
        scatter_add_cpu_impl(
            self,
            num_embeddings,
            embedding_dim,
            indices,
            num_indices,
            grad_output,
            padding_idx,
            false,
        )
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
        scatter_add_cpu_impl(
            self,
            num_embeddings,
            embedding_dim,
            indices,
            num_indices,
            grad_output,
            padding_idx,
            true,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn scatter_add_cpu_impl<T, B>(
    backend: &B,
    num_embeddings: usize,
    embedding_dim: usize,
    indices: &B::DeviceBuffer<u32>,
    num_indices: usize,
    grad_output: &B::DeviceBuffer<T>,
    padding_idx: Option<usize>,
    unchecked: bool,
) -> Result<B::DeviceBuffer<T>, B::Error>
where
    T: Scalar,
    B: CpuBackend,
    B::DeviceBuffer<T>: CpuAddressableStorage<T> + CpuAddressableStorageMut<T>,
    B::DeviceBuffer<u32>: CpuAddressableStorage<u32>,
{
    let op = if unchecked {
        "embedding_scatter_add_unchecked_storage"
    } else {
        "embedding_scatter_add_storage"
    };
    if let Some(pad) = padding_idx {
        if pad >= num_embeddings {
            return Err(BackendError::IndexOutOfRange {
                operation: op,
                position: 0,
                index: pad,
                bound: num_embeddings,
            });
        }
    }
    let gw_len =
        num_embeddings
            .checked_mul(embedding_dim)
            .ok_or_else(|| BackendError::Storage {
                operation: op,
                reason: "num_embeddings * embedding_dim overflows usize".to_owned(),
            })?;
    let go_len = num_indices
        .checked_mul(embedding_dim)
        .ok_or_else(|| BackendError::Storage {
            operation: op,
            reason: "num_indices * embedding_dim overflows usize".to_owned(),
        })?;
    let i_slice = indices.as_slice();
    let go_slice = grad_output.as_slice();
    if i_slice.len() < num_indices {
        return Err(BackendError::ShapeMismatch {
            operation: op,
            lhs: vec![i_slice.len()],
            rhs: vec![num_indices],
        });
    }
    if go_slice.len() < go_len {
        return Err(BackendError::ShapeMismatch {
            operation: op,
            lhs: vec![go_slice.len()],
            rhs: vec![go_len],
        });
    }
    let mut grad_weight = backend.allocate_zeroed(gw_len)?;
    let gw_slice = grad_weight.as_mut_slice()?;
    for (pos, &raw_idx) in i_slice[..num_indices].iter().enumerate() {
        let idx = raw_idx as usize;
        if idx >= num_embeddings {
            if unchecked {
                continue;
            }
            return Err(BackendError::IndexOutOfRange {
                operation: op,
                position: pos,
                index: idx,
                bound: num_embeddings,
            });
        }
        if padding_idx == Some(idx) {
            continue;
        }
        let src_start = pos * embedding_dim;
        let dst_start = idx * embedding_dim;
        for d in 0..embedding_dim {
            gw_slice[dst_start + d] += go_slice[src_start + d];
        }
    }
    Ok(grad_weight)
}
