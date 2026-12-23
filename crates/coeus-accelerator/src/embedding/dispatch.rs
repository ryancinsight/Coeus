use super::EmbeddingProvider;
use crate::HephaestusProvider;
use coeus_core::Scalar;
use hephaestus_core::{ComputeDevice, DeviceBuffer, EmbeddingOps, HephaestusError};

type Buffer<P, T> = <<P as HephaestusProvider>::Device as ComputeDevice>::Buffer<T>;

/// Execute device-resident embedding gather via `hephaestus_core::EmbeddingOps`.
///
/// # Errors
///
/// Returns a typed Hephaestus error on allocation, shape/bounds, or dispatch failure.
pub fn embedding_gather<P, T>(
    table: &Buffer<P, T>,
    num_embeddings: usize,
    embedding_dim: usize,
    indices: &Buffer<P, u32>,
    num_indices: usize,
) -> hephaestus_core::Result<Buffer<P, T>>
where
    P: EmbeddingProvider<T>,
    T: Scalar,
{
    let table_len = num_embeddings.checked_mul(embedding_dim).ok_or_else(|| {
        HephaestusError::InvalidConfiguration {
            message: "embedding gather table length overflows usize".to_owned(),
        }
    })?;
    let out_len = num_indices.checked_mul(embedding_dim).ok_or_else(|| {
        HephaestusError::InvalidConfiguration {
            message: "embedding gather output length overflows usize".to_owned(),
        }
    })?;
    if table.len() != table_len {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "embedding gather table length {} does not match num_embeddings * embedding_dim ({table_len})",
                table.len()
            ),
        });
    }
    if indices.len() != num_indices {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "embedding gather indices length {} does not match num_indices ({num_indices})",
                indices.len()
            ),
        });
    }
    let device = P::try_device()?;
    if num_indices == 0 {
        return device.alloc_zeroed::<T>(0);
    }
    // Always dispatch when `num_indices > 0` (even if `embedding_dim == 0`) so
    // the device kernel still validates index bounds consistently with CPU.
    let output = device.alloc_uninitialized::<T>(out_len)?;
    let ops = P::Operations::default();
    ops.gather_into(
        device,
        table,
        num_embeddings,
        embedding_dim,
        indices,
        &output,
    )?;
    Ok(output)
}

/// Execute device-resident embedding scatter-add backward via
/// `hephaestus_core::EmbeddingOps`, optionally zeroing `padding_idx` on device.
///
/// # Errors
///
/// Returns a typed Hephaestus error on allocation, shape/bounds, or dispatch failure.
pub fn embedding_scatter_add<P, T>(
    num_embeddings: usize,
    embedding_dim: usize,
    indices: &Buffer<P, u32>,
    num_indices: usize,
    grad_output: &Buffer<P, T>,
    padding_idx: Option<usize>,
) -> hephaestus_core::Result<Buffer<P, T>>
where
    P: EmbeddingProvider<T>,
    T: Scalar,
{
    if let Some(pad) = padding_idx {
        if pad >= num_embeddings {
            return Err(HephaestusError::InvalidConfiguration {
                message: format!(
                    "embedding padding_idx {pad} out of bounds for num_embeddings {num_embeddings}"
                ),
            });
        }
    }
    let gw_len = num_embeddings.checked_mul(embedding_dim).ok_or_else(|| {
        HephaestusError::InvalidConfiguration {
            message: "embedding scatter_add output length overflows usize".to_owned(),
        }
    })?;
    let go_len = num_indices.checked_mul(embedding_dim).ok_or_else(|| {
        HephaestusError::InvalidConfiguration {
            message: "embedding scatter_add grad_output length overflows usize".to_owned(),
        }
    })?;
    if indices.len() != num_indices {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "embedding scatter_add indices length {} does not match num_indices ({num_indices})",
                indices.len()
            ),
        });
    }
    if grad_output.len() != go_len {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "embedding scatter_add grad_output length {} does not match num_indices * embedding_dim ({go_len})",
                grad_output.len()
            ),
        });
    }
    let device = P::try_device()?;
    let grad_weight = device.alloc_zeroed::<T>(gw_len)?;
    if num_indices == 0 {
        return Ok(grad_weight);
    }
    // Always dispatch when `num_indices > 0` (even if `num_embeddings == 0` or
    // `embedding_dim == 0`) so Pass 1 rejects out-of-range indices on empty tables.
    let ops = P::Operations::default();
    ops.scatter_add_into(
        device,
        &grad_weight,
        num_embeddings,
        embedding_dim,
        indices,
        grad_output,
    )?;
    if let Some(pad) = padding_idx {
        if embedding_dim > 0 {
            // Note: `write_sub_buffer` requires 4-byte `COPY_BUFFER_ALIGNMENT`;
            // sub-4-byte scalar types (`f16`/`u16`/`i8`) will require a GPU row-zero kernel.
            let zeros = vec![T::ZERO; embedding_dim];
            let offset = pad.checked_mul(embedding_dim).ok_or_else(|| {
                HephaestusError::InvalidConfiguration {
                    message: "embedding padding row offset overflows usize".to_owned(),
                }
            })?;
            device.write_sub_buffer(&grad_weight, offset, &zeros)?;
        }
    }
    Ok(grad_weight)
}
