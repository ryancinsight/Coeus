//! Provider-owned fused LLM kernels (`RmsNormOps`, `RotaryEmbeddingOps`,
//! `SwiGluOps`) and on-device rank-2 greedy argmax (`ArgReduceOps`).

use crate::{storage, HephaestusProvider};
use coeus_core::Scalar;
use hephaestus_core::{
    ArgReduceOps, ComputeDevice, DeviceBuffer, HephaestusError, RmsNormOps, RotaryEmbeddingOps,
    StridedView, SwiGluOps,
};
use leto::Layout as LetoLayout;
use themis::MemoryTier;

type DeviceBuf<P, T> = <<P as HephaestusProvider>::Device as ComputeDevice>::Buffer<T>;

/// Provider-owned fused RMS normalization kernel marker.
pub trait RmsNormProvider<T: Scalar>: HephaestusProvider {
    /// Monomorphized Hephaestus [`RmsNormOps`] marker selected by this provider.
    type Operations: RmsNormOps<Self::Device, T> + Default;
}

/// Provider-owned fused NeoX half-rotated RoPE kernel marker.
pub trait RotaryEmbeddingProvider<T: Scalar>: HephaestusProvider {
    /// Monomorphized Hephaestus [`RotaryEmbeddingOps`] marker selected by this provider.
    type Operations: RotaryEmbeddingOps<Self::Device, T> + Default;
}

/// Provider-owned fused SwiGLU kernel marker.
pub trait SwiGluProvider<T: Scalar>: HephaestusProvider {
    /// Monomorphized Hephaestus [`SwiGluOps`] marker selected by this provider.
    type Operations: SwiGluOps<Self::Device, T> + Default;
}

/// Provider-owned rank-2 argmax/argmin kernel marker.
pub trait ArgReduceProvider<T: Scalar + PartialOrd>: HephaestusProvider {
    /// Monomorphized Hephaestus [`ArgReduceOps`] marker selected by this provider.
    type Operations: ArgReduceOps<Self::Device, T> + Default;
}

/// Dispatch fused RMS normalization over compact zero-offset buffers,
/// allocating the output from the provider's device buffer pool.
///
/// # Errors
///
/// Returns a typed Hephaestus error on shape mismatch, overflow, invalid `eps`,
/// allocation failure, or dispatch failure.
pub fn rms_norm<P, T>(
    x: &DeviceBuf<P, T>,
    weight: &DeviceBuf<P, T>,
    rows: usize,
    hidden: usize,
    eps: f32,
) -> hephaestus_core::Result<DeviceBuf<P, T>>
where
    P: RmsNormProvider<T>,
    T: Scalar,
{
    let expected =
        rows.checked_mul(hidden)
            .ok_or_else(|| HephaestusError::InvalidConfiguration {
                message: "rms_norm rows * hidden overflows usize".to_owned(),
            })?;
    if x.len() != expected || weight.len() != hidden {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "rms_norm buffer length mismatch: rows={rows}, hidden={hidden}, x={}, weight={}",
                x.len(),
                weight.len()
            ),
        });
    }
    let device = P::try_device()?;
    if expected == 0 {
        return storage::alloc_pooled_zeroed::<P, T>(device, 0, MemoryTier::Device);
    }
    let out = storage::alloc_pooled_uninitialized::<P, T>(device, expected, MemoryTier::Device)?;
    P::Operations::default().rms_norm_into(device, x, weight, &out, rows, hidden, eps)?;
    Ok(out)
}

/// Dispatch fused NeoX half-rotated RoPE over compact zero-offset
/// `[batch, heads, seq_len, head_dim]` input and half-width `[>= pos_offset + seq_len, head_dim / 2]`
/// `cos`/`sin` tables, allocating the output from the provider's buffer pool.
///
/// # Errors
///
/// Returns a typed Hephaestus error on odd `head_dim`, shape mismatch, overflow,
/// allocation failure, or dispatch failure.
#[allow(clippy::too_many_arguments)]
pub fn rope<P, T>(
    x: &DeviceBuf<P, T>,
    cos: &DeviceBuf<P, T>,
    sin: &DeviceBuf<P, T>,
    batch: usize,
    heads: usize,
    seq_len: usize,
    head_dim: usize,
    pos_offset: usize,
) -> hephaestus_core::Result<DeviceBuf<P, T>>
where
    P: RotaryEmbeddingProvider<T>,
    T: Scalar,
{
    let expected = batch
        .checked_mul(heads)
        .and_then(|v| v.checked_mul(seq_len))
        .and_then(|v| v.checked_mul(head_dim))
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "rope dimensions overflow usize".to_owned(),
        })?;
    if x.len() != expected {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "rope input buffer length {} does not match {expected}",
                x.len()
            ),
        });
    }
    let device = P::try_device()?;
    if expected == 0 {
        return storage::alloc_pooled_zeroed::<P, T>(device, 0, MemoryTier::Device);
    }
    let out = storage::alloc_pooled_uninitialized::<P, T>(device, expected, MemoryTier::Device)?;
    P::Operations::default().rope_into(
        device, x, cos, sin, &out, batch, heads, seq_len, head_dim, pos_offset,
    )?;
    Ok(out)
}

/// Dispatch fused SwiGLU (`silu(gate) * up`) over compact zero-offset buffers,
/// allocating the output from the provider's device buffer pool.
///
/// # Errors
///
/// Returns a typed Hephaestus error on length mismatch, allocation failure, or
/// dispatch failure.
pub fn swiglu<P, T>(
    gate: &DeviceBuf<P, T>,
    up: &DeviceBuf<P, T>,
    len: usize,
) -> hephaestus_core::Result<DeviceBuf<P, T>>
where
    P: SwiGluProvider<T>,
    T: Scalar,
{
    if gate.len() != len || up.len() != len {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "swiglu buffer length mismatch: len={len}, gate={}, up={}",
                gate.len(),
                up.len()
            ),
        });
    }
    let device = P::try_device()?;
    if len == 0 {
        return storage::alloc_pooled_zeroed::<P, T>(device, 0, MemoryTier::Device);
    }
    let out = storage::alloc_pooled_uninitialized::<P, T>(device, len, MemoryTier::Device)?;
    P::Operations::default().swiglu_into(device, gate, up, &out, len)?;
    Ok(out)
}

/// Dispatch rank-2 on-device argmax along the last axis (`axis = 1`), returning
/// a compact `u32` buffer of length `rows` (ties break to lowest index).
///
/// # Errors
///
/// Returns a typed Hephaestus error on empty axis, length mismatch, overflow,
/// allocation failure, or dispatch failure.
pub fn argmax_last_dim_u32<P, T>(
    input: &DeviceBuf<P, T>,
    rows: usize,
    cols: usize,
) -> hephaestus_core::Result<DeviceBuf<P, u32>>
where
    P: ArgReduceProvider<T>,
    T: Scalar + PartialOrd,
{
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "argmax rows * cols overflows usize".to_owned(),
        })?;
    if input.len() != expected {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "argmax input buffer length {} does not match {expected}",
                input.len()
            ),
        });
    }
    let device = P::try_device()?;
    if rows == 0 {
        return storage::alloc_pooled_zeroed::<P, u32>(device, 0, MemoryTier::Device);
    }
    let out = storage::alloc_pooled_uninitialized::<P, u32>(device, rows, MemoryTier::Device)?;
    let in_layout = LetoLayout::c_contiguous([rows, cols]).map_err(|err| {
        HephaestusError::InvalidConfiguration {
            message: format!("invalid argmax input layout: {err}"),
        }
    })?;
    let out_layout = LetoLayout::c_contiguous([rows, 1]).map_err(|err| {
        HephaestusError::InvalidConfiguration {
            message: format!("invalid argmax output layout: {err}"),
        }
    })?;
    P::Operations::default().argmax_axis_into(
        device,
        StridedView::new(input, &in_layout),
        1,
        StridedView::new(&out, &out_layout),
    )?;
    Ok(out)
}
