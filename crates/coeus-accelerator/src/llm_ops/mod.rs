//! Provider-owned fused LLM kernels (`RmsNormOps`, `RotaryEmbeddingOps`,
//! `SwiGluOps`, `FlashAttentionDecodeOps`, `LinearAttentionOps`) and on-device
//! rank-2 greedy argmax (`ArgReduceOps`).

use crate::{storage, HephaestusProvider};
use coeus_core::Scalar;
use hephaestus_core::{
    validate_arg_reduce_shape, validate_flash_decode_config,
    validate_flash_decode_multi_query_config, validate_flash_decode_paged_config,
    validate_flash_decode_paged_two_tier_config, validate_flash_decode_two_tier_config,
    validate_q4_gate_up_swiglu_shapes, validate_q4_matmul_shapes,
    validate_q8_gate_up_swiglu_shapes, validate_q8_matmul_shapes, validate_quest_select_config,
    validate_rms_norm_residual_shape, validate_rms_norm_shape, validate_rope_shape,
    validate_swiglu_shape, validate_unit_lower_tri_shape, ArgReduceOps, ComputeDevice,
    DeviceBuffer, FlashAttentionDecodeOps, FlashDecodeConfig, HephaestusError, LinearAttentionOps,
    QuantizedMatmulOps, QuestSelectConfig, RmsNormOps, RotaryEmbeddingOps, StridedView, SwiGluOps,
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

/// Provider-owned fused single-token Split-K flash attention decode kernel marker.
pub trait FlashDecodeProvider<T: Scalar>: HephaestusProvider {
    /// Monomorphized Hephaestus [`FlashAttentionDecodeOps`] marker selected by this provider.
    type Operations: FlashAttentionDecodeOps<Self::Device, T> + Default;
}

/// Provider-owned fused linear-attention kernel marker.
pub trait LinearAttentionProvider<T: Scalar>: HephaestusProvider {
    /// Monomorphized Hephaestus [`LinearAttentionOps`] marker selected by this provider.
    type Operations: LinearAttentionOps<Self::Device, T> + Default;
}

/// Provider-owned `Q4Group64` quantized matmul and fused gate+up SwiGLU kernel marker.
pub trait QuantizedMatmulProvider<T: Scalar>: HephaestusProvider {
    /// Monomorphized Hephaestus [`QuantizedMatmulOps`] marker selected by this provider.
    type Operations: QuantizedMatmulOps<Self::Device, T> + Default;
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
    validate_rms_norm_shape(x.len(), weight.len(), expected, rows, hidden, eps)?;
    let device = P::try_device()?;
    if expected == 0 {
        return storage::alloc_pooled_zeroed::<P, T>(device, 0, MemoryTier::Device);
    }
    let out = storage::alloc_pooled_uninitialized::<P, T>(device, expected, MemoryTier::Device)?;
    P::Operations::default().rms_norm_into(device, x, weight, &out, rows, hidden, eps)?;
    Ok(out)
}

/// Dispatch fused RMS normalization over a contiguous `[rows, hidden]` slice
/// beginning at element offset `x_offset` inside `x`, allocating the output
/// from the provider's device buffer pool.
///
/// # Errors
///
/// Returns a typed Hephaestus error on out-of-bounds offset, shape mismatch,
/// overflow, invalid `eps`, allocation failure, or dispatch failure.
pub fn rms_norm_offset<P, T>(
    x: &DeviceBuf<P, T>,
    x_offset: usize,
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
                message: "rms_norm_offset rows * hidden overflows usize".to_owned(),
            })?;
    let end =
        x_offset
            .checked_add(expected)
            .ok_or_else(|| HephaestusError::InvalidConfiguration {
                message: "rms_norm_offset x_offset + rows * hidden overflows usize".to_owned(),
            })?;
    if end > x.len() {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "rms_norm_offset slice [{x_offset}..{end}) exceeds buffer length {}",
                x.len()
            ),
        });
    }
    validate_rms_norm_shape(expected, weight.len(), expected, rows, hidden, eps)?;
    let device = P::try_device()?;
    if expected == 0 {
        return storage::alloc_pooled_zeroed::<P, T>(device, 0, MemoryTier::Device);
    }
    let out = storage::alloc_pooled_uninitialized::<P, T>(device, expected, MemoryTier::Device)?;
    P::Operations::default()
        .rms_norm_offset_into(device, x, x_offset, weight, &out, rows, hidden, eps)?;
    Ok(out)
}

/// Dispatch fused single-token Split-K flash attention decode over compact
/// zero-offset `q`, `k`, and `v` buffers, allocating the output from the
/// provider's device buffer pool.
///
/// # Errors
///
/// Returns a typed Hephaestus error on shape mismatch, overflow, allocation
/// failure, or dispatch failure.
pub fn flash_decode<P, T>(
    q: &DeviceBuf<P, T>,
    k: &DeviceBuf<P, T>,
    v: &DeviceBuf<P, T>,
    cfg: FlashDecodeConfig,
) -> hephaestus_core::Result<DeviceBuf<P, T>>
where
    P: FlashDecodeProvider<T>,
    T: Scalar,
{
    let q_len = cfg
        .batch
        .checked_mul(cfg.n_q)
        .and_then(|val| val.checked_mul(cfg.d_head))
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "flash_decode q dimensions overflow usize".to_owned(),
        })?;
    validate_flash_decode_config(q.len(), k.len(), v.len(), q_len, cfg)?;
    let device = P::try_device()?;
    if q_len == 0 {
        return storage::alloc_pooled_zeroed::<P, T>(device, 0, MemoryTier::Device);
    }
    let out = storage::alloc_pooled_uninitialized::<P, T>(device, q_len, MemoryTier::Device)?;
    P::Operations::default().flash_decode_into(device, q, k, v, &out, cfg)?;
    Ok(out)
}

/// Dispatch fused paged/block-sparse single-token Split-K flash attention
/// decode over uniform-size KV blocks and selected `u32` block indices,
/// allocating the output from the provider's device buffer pool.
///
/// # Preconditions
///
/// Every physical block ID stored in `block_indices` must be strictly less than
/// `cfg.kv_stride / block_size` (out-of-range block IDs are not inspected on
/// the host to avoid device-to-host synchronization).
///
/// # Errors
///
/// Returns a typed Hephaestus error on shape mismatch, overflow, allocation
/// failure, or dispatch failure.
#[allow(clippy::too_many_arguments)]
pub fn flash_decode_paged<P, T>(
    q: &DeviceBuf<P, T>,
    k_blocks: &DeviceBuf<P, T>,
    v_blocks: &DeviceBuf<P, T>,
    block_indices: &DeviceBuf<P, u32>,
    cfg: FlashDecodeConfig,
    blocks_per_head: usize,
    block_size: usize,
    total_valid_tokens: usize,
) -> hephaestus_core::Result<DeviceBuf<P, T>>
where
    P: FlashDecodeProvider<T>,
    T: Scalar,
{
    let q_len = cfg
        .batch
        .checked_mul(cfg.n_q)
        .and_then(|val| val.checked_mul(cfg.d_head))
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "flash_decode_paged q dimensions overflow usize".to_owned(),
        })?;
    validate_flash_decode_paged_config(
        q.len(),
        k_blocks.len(),
        v_blocks.len(),
        block_indices.len(),
        q_len,
        cfg,
        blocks_per_head,
        block_size,
        total_valid_tokens,
    )?;
    let device = P::try_device()?;
    if q_len == 0 {
        return storage::alloc_pooled_zeroed::<P, T>(device, 0, MemoryTier::Device);
    }
    let out = storage::alloc_pooled_uninitialized::<P, T>(device, q_len, MemoryTier::Device)?;
    P::Operations::default().flash_decode_paged_into(
        device,
        q,
        k_blocks,
        v_blocks,
        block_indices,
        &out,
        cfg,
        blocks_per_head,
        block_size,
        total_valid_tokens,
    )?;
    Ok(out)
}

/// Dispatch fused two-tier single-token Split-K flash attention decode over
/// compact zero-offset Tier 1 (`k1`, `v1`, layout `[B, n_kv, kv_stride, d_head]`
/// with valid prefix `[0..kv_len)`, supporting padded `kv_len <= kv_stride`)
/// followed by contiguous Tier 2 (`k2`, `v2`, layout `[B, n_kv, kv2_stride, d_head]`,
/// valid prefix `kv2_len`), allocating the output from the provider's device
/// buffer pool.
///
/// `cfg.window_size` and `cfg.num_sink_tokens` are evaluated over the unified
/// logical timeline `[0..cfg.kv_len + kv2_len)`.
///
/// # Errors
///
/// Returns a typed Hephaestus error on shape mismatch, overflow, allocation
/// failure, or dispatch failure.
#[allow(clippy::too_many_arguments)]
pub fn flash_decode_two_tier<P, T>(
    q: &DeviceBuf<P, T>,
    k1: &DeviceBuf<P, T>,
    v1: &DeviceBuf<P, T>,
    k2: &DeviceBuf<P, T>,
    v2: &DeviceBuf<P, T>,
    cfg: FlashDecodeConfig,
    kv2_stride: usize,
    kv2_len: usize,
) -> hephaestus_core::Result<DeviceBuf<P, T>>
where
    P: FlashDecodeProvider<T>,
    T: Scalar,
{
    let q_len = cfg
        .batch
        .checked_mul(cfg.n_q)
        .and_then(|val| val.checked_mul(cfg.d_head))
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "flash_decode_two_tier q dimensions overflow usize".to_owned(),
        })?;
    validate_flash_decode_two_tier_config(
        q.len(),
        k1.len(),
        v1.len(),
        k2.len(),
        v2.len(),
        q_len,
        cfg,
        kv2_stride,
        kv2_len,
    )?;
    let device = P::try_device()?;
    if q_len == 0 {
        return storage::alloc_pooled_zeroed::<P, T>(device, 0, MemoryTier::Device);
    }
    let out = storage::alloc_pooled_uninitialized::<P, T>(device, q_len, MemoryTier::Device)?;
    P::Operations::default()
        .flash_decode_two_tier_into(device, q, k1, v1, k2, v2, &out, cfg, kv2_stride, kv2_len)?;
    Ok(out)
}

/// Dispatch fused paged-plus-tail single-token Split-K flash attention decode
/// over uniform-size Tier 1 KV blocks (`k_blocks`, `v_blocks`, `block_indices`)
/// followed by a contiguous Tier 2 tail (`k_tail`, `v_tail`), allocating the
/// output from the provider's device buffer pool.
///
/// `cfg.kv_len` is ignored in favor of `total_paged_tokens`, and
/// `cfg.window_size` / `cfg.num_sink_tokens` are evaluated over the unified
/// logical timeline `[0..total_paged_tokens + tail_len)`.
///
/// # Preconditions
///
/// Every physical block ID stored in `block_indices` must be strictly less than
/// `cfg.kv_stride / block_size` (out-of-range block IDs are not inspected on
/// the host to avoid device-to-host synchronization).
///
/// # Errors
///
/// Returns a typed Hephaestus error on shape mismatch, overflow, allocation
/// failure, or dispatch failure.
#[allow(clippy::too_many_arguments)]
pub fn flash_decode_paged_two_tier<P, T>(
    q: &DeviceBuf<P, T>,
    k_blocks: &DeviceBuf<P, T>,
    v_blocks: &DeviceBuf<P, T>,
    block_indices: &DeviceBuf<P, u32>,
    k_tail: &DeviceBuf<P, T>,
    v_tail: &DeviceBuf<P, T>,
    cfg: FlashDecodeConfig,
    blocks_per_head: usize,
    block_size: usize,
    total_paged_tokens: usize,
    tail_stride: usize,
    tail_len: usize,
) -> hephaestus_core::Result<DeviceBuf<P, T>>
where
    P: FlashDecodeProvider<T>,
    T: Scalar,
{
    let q_len = cfg
        .batch
        .checked_mul(cfg.n_q)
        .and_then(|val| val.checked_mul(cfg.d_head))
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "flash_decode_paged_two_tier q dimensions overflow usize".to_owned(),
        })?;
    validate_flash_decode_paged_two_tier_config(
        q.len(),
        k_blocks.len(),
        v_blocks.len(),
        block_indices.len(),
        k_tail.len(),
        v_tail.len(),
        q_len,
        cfg,
        blocks_per_head,
        block_size,
        total_paged_tokens,
        tail_stride,
        tail_len,
    )?;
    let device = P::try_device()?;
    if q_len == 0 {
        return storage::alloc_pooled_zeroed::<P, T>(device, 0, MemoryTier::Device);
    }
    let out = storage::alloc_pooled_uninitialized::<P, T>(device, q_len, MemoryTier::Device)?;
    P::Operations::default().flash_decode_paged_two_tier_into(
        device,
        q,
        k_blocks,
        v_blocks,
        block_indices,
        k_tail,
        v_tail,
        &out,
        cfg,
        blocks_per_head,
        block_size,
        total_paged_tokens,
        tail_stride,
        tail_len,
    )?;
    Ok(out)
}

/// Dispatch zero-D2H GPU Quest sparse KV-block selection over compact
/// zero-offset `q`, `k_min`, and `k_max` buffers, returning a device-resident
/// `u32` block-index table of length
/// `cfg.batch * cfg.n_kv * cfg.blocks_per_head()`.
///
/// # Errors
///
/// Returns a typed Hephaestus error on shape mismatch, overflow, allocation
/// failure, or dispatch failure.
pub fn quest_select_blocks<P, T>(
    q: &DeviceBuf<P, T>,
    k_min: &DeviceBuf<P, T>,
    k_max: &DeviceBuf<P, T>,
    cfg: QuestSelectConfig,
) -> hephaestus_core::Result<DeviceBuf<P, u32>>
where
    P: FlashDecodeProvider<T>,
    T: Scalar,
{
    let out_len = cfg
        .batch
        .checked_mul(cfg.n_kv)
        .and_then(|val| val.checked_mul(cfg.blocks_per_head()))
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "quest_select_blocks output dimensions overflow usize".to_owned(),
        })?;
    validate_quest_select_config(q.len(), k_min.len(), k_max.len(), out_len, cfg)?;
    let device = P::try_device()?;
    if out_len == 0 || cfg.batch == 0 || cfg.n_q == 0 || cfg.n_kv == 0 || cfg.d_head == 0 {
        return storage::alloc_pooled_zeroed::<P, u32>(device, out_len, MemoryTier::Device);
    }
    let out = storage::alloc_pooled_uninitialized::<P, u32>(device, out_len, MemoryTier::Device)?;
    P::Operations::default().quest_select_blocks_into(device, q, k_min, k_max, &out, cfg)?;
    Ok(out)
}

/// Dispatch zero-D2H GPU Quest sparse KV-block selection over compact
/// zero-offset `q`, `k_min`, and `k_max` buffers, writing directly into the
/// caller-owned `out_indices` buffer of length
/// `cfg.batch * cfg.n_kv * cfg.blocks_per_head()`.
///
/// # Errors
///
/// Returns a typed Hephaestus error on shape mismatch, overflow, or dispatch
/// failure.
pub fn quest_select_blocks_into<P, T>(
    q: &DeviceBuf<P, T>,
    k_min: &DeviceBuf<P, T>,
    k_max: &DeviceBuf<P, T>,
    out_indices: &DeviceBuf<P, u32>,
    cfg: QuestSelectConfig,
) -> hephaestus_core::Result<()>
where
    P: FlashDecodeProvider<T>,
    T: Scalar,
{
    let out_len = cfg
        .batch
        .checked_mul(cfg.n_kv)
        .and_then(|val| val.checked_mul(cfg.blocks_per_head()))
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "quest_select_blocks_into output dimensions overflow usize".to_owned(),
        })?;
    validate_quest_select_config(q.len(), k_min.len(), k_max.len(), out_indices.len(), cfg)?;
    if out_indices.len() != out_len {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "quest_select_blocks_into out_indices length mismatch: expected {out_len}, got {}",
                out_indices.len()
            ),
        });
    }
    let device = P::try_device()?;
    if out_len == 0 {
        return Ok(());
    }
    P::Operations::default().quest_select_blocks_into(device, q, k_min, k_max, out_indices, cfg)
}

/// Dispatch fused GPU unit-lower-triangular inversion
/// `(I + strict_lower(a))^{-1}` over a compact zero-offset `[batch, n, n]`
/// buffer (`n <= 64`), allocating the output from the provider's device buffer
/// pool.
///
/// Validates `n <= 64`, dimension overflow, and buffer length before returning
/// a zeroed empty buffer when `batch == 0 || n == 0`.
///
/// # Errors
///
/// Returns a typed Hephaestus error when `n > 64`, `batch * n * n` overflows
/// `usize`, `a.len()` mismatches `batch * n * n`, allocation fails, or
/// dispatch fails.
pub fn invert_unit_lower_tri<P, T>(
    a: &DeviceBuf<P, T>,
    batch: usize,
    n: usize,
) -> hephaestus_core::Result<DeviceBuf<P, T>>
where
    P: LinearAttentionProvider<T>,
    T: Scalar,
{
    let expected = n
        .checked_mul(n)
        .and_then(|nn| batch.checked_mul(nn))
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "invert_unit_lower_tri batch * n * n overflows usize".to_owned(),
        })?;
    validate_unit_lower_tri_shape(a.len(), expected, batch, n)?;
    let device = P::try_device()?;
    if expected == 0 {
        return storage::alloc_pooled_zeroed::<P, T>(device, 0, MemoryTier::Device);
    }
    let out = storage::alloc_pooled_uninitialized::<P, T>(device, expected, MemoryTier::Device)?;
    P::Operations::default().invert_unit_lower_tri_into(device, a, &out, batch, n)?;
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
    let _total_pairs = validate_rope_shape(
        x.len(),
        cos.len(),
        sin.len(),
        expected,
        batch,
        heads,
        seq_len,
        head_dim,
        pos_offset,
    )?;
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
    validate_swiglu_shape(gate.len(), up.len(), len, len)?;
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
    let _ = validate_arg_reduce_shape(1, [rows, cols], [rows, 1])?;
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
    let device = P::try_device()?;
    if rows == 0 {
        return storage::alloc_pooled_zeroed::<P, u32>(device, 0, MemoryTier::Device);
    }
    let out = storage::alloc_pooled_uninitialized::<P, u32>(device, rows, MemoryTier::Device)?;
    P::Operations::default().argmax_axis_into(
        device,
        StridedView::new(input, &in_layout),
        1,
        StridedView::new(&out, &out_layout),
    )?;
    Ok(out)
}

/// Dispatch fused residual add + RMS normalization (`sum = x + residual`,
/// `norm = rms_norm(sum, weight, eps)`), allocating both compact output buffers
/// from the provider's device buffer pool.
///
/// # Errors
///
/// Returns a typed Hephaestus error on shape mismatch, overflow, invalid `eps`,
/// allocation failure, or dispatch failure.
#[allow(clippy::type_complexity)]
pub fn rms_norm_residual<P, T>(
    x: &DeviceBuf<P, T>,
    residual: &DeviceBuf<P, T>,
    weight: &DeviceBuf<P, T>,
    rows: usize,
    hidden: usize,
    eps: f32,
) -> hephaestus_core::Result<(DeviceBuf<P, T>, DeviceBuf<P, T>)>
where
    P: RmsNormProvider<T>,
    T: Scalar,
{
    let expected =
        rows.checked_mul(hidden)
            .ok_or_else(|| HephaestusError::InvalidConfiguration {
                message: "rms_norm_residual rows * hidden overflows usize".to_owned(),
            })?;
    validate_rms_norm_residual_shape(
        x.len(),
        residual.len(),
        weight.len(),
        expected,
        expected,
        rows,
        hidden,
        eps,
    )?;
    let device = P::try_device()?;
    if expected == 0 {
        let sum = storage::alloc_pooled_zeroed::<P, T>(device, 0, MemoryTier::Device)?;
        let norm = storage::alloc_pooled_zeroed::<P, T>(device, 0, MemoryTier::Device)?;
        return Ok((sum, norm));
    }
    let out_sum =
        storage::alloc_pooled_uninitialized::<P, T>(device, expected, MemoryTier::Device)?;
    let out_norm =
        storage::alloc_pooled_uninitialized::<P, T>(device, expected, MemoryTier::Device)?;
    P::Operations::default().rms_norm_residual_into(
        device, x, residual, weight, &out_sum, &out_norm, rows, hidden, eps,
    )?;
    Ok((out_sum, out_norm))
}

/// Dispatch fused multi-query causal flash-decode attention over compact
/// zero-offset `q` (`[B, n_q, seq_q, d_head]`, `1 <= seq_q <= 8`) and `k`, `v`
/// (`[B, n_kv, kv_stride, d_head]`), allocating the output from the provider's
/// device buffer pool.
///
/// # Errors
///
/// Returns a typed Hephaestus error on shape mismatch, `seq_q > 8`, overflow,
/// allocation failure, or dispatch failure.
pub fn flash_decode_multi_query<P, T>(
    q: &DeviceBuf<P, T>,
    k: &DeviceBuf<P, T>,
    v: &DeviceBuf<P, T>,
    cfg: FlashDecodeConfig,
    seq_q: usize,
) -> hephaestus_core::Result<DeviceBuf<P, T>>
where
    P: FlashDecodeProvider<T>,
    T: Scalar,
{
    let q_len = cfg
        .batch
        .checked_mul(cfg.n_q)
        .and_then(|val| val.checked_mul(seq_q))
        .and_then(|val| val.checked_mul(cfg.d_head))
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "flash_decode_multi_query q dimensions overflow usize".to_owned(),
        })?;
    validate_flash_decode_multi_query_config(q.len(), k.len(), v.len(), q_len, cfg, seq_q)?;
    let device = P::try_device()?;
    if q_len == 0 {
        return storage::alloc_pooled_zeroed::<P, T>(device, 0, MemoryTier::Device);
    }
    let out = storage::alloc_pooled_uninitialized::<P, T>(device, q_len, MemoryTier::Device)?;
    P::Operations::default().flash_decode_multi_query_into(device, q, k, v, &out, cfg, seq_q)?;
    Ok(out)
}

/// Dispatch affine 4-bit group-64 (`Q4Group64`) quantized matrix
/// multiplication `out[m, n] = a[m, k] @ dequant(q_weights, scales_biases)^T`,
/// allocating the output from the provider's device buffer pool.
///
/// # Errors
///
/// Returns a typed Hephaestus error when `k % 64 != 0`, shapes mismatch,
/// allocation fails, or dispatch fails.
pub fn q4_matmul<P, T>(
    a: &DeviceBuf<P, T>,
    q_weights: &DeviceBuf<P, u32>,
    scales_biases: &DeviceBuf<P, u32>,
    m: usize,
    n: usize,
    k: usize,
) -> hephaestus_core::Result<DeviceBuf<P, T>>
where
    P: QuantizedMatmulProvider<T>,
    T: Scalar,
{
    let expected_out = m
        .checked_mul(n)
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "q4_matmul m * n overflows usize".to_owned(),
        })?;
    validate_q4_matmul_shapes(
        a.len(),
        q_weights.len(),
        scales_biases.len(),
        expected_out,
        m,
        n,
        k,
    )?;
    let device = P::try_device()?;
    if expected_out == 0 {
        return storage::alloc_pooled_zeroed::<P, T>(device, 0, MemoryTier::Device);
    }
    let out =
        storage::alloc_pooled_uninitialized::<P, T>(device, expected_out, MemoryTier::Device)?;
    P::Operations::default().q4_matmul_into(device, a, q_weights, scales_biases, &out, m, n, k)?;
    Ok(out)
}

/// Dispatch fused `Q4Group64` gate+up SwiGLU projection
/// `out[m, n] = silu(a @ gate^T) * (a @ up^T)`, allocating the output from the
/// provider's device buffer pool.
///
/// # Errors
///
/// Returns a typed Hephaestus error when `k % 64 != 0`, shapes mismatch,
/// allocation fails, or dispatch fails.
#[allow(clippy::too_many_arguments)]
pub fn q4_gate_up_swiglu<P, T>(
    a: &DeviceBuf<P, T>,
    gate_q: &DeviceBuf<P, u32>,
    gate_sb: &DeviceBuf<P, u32>,
    up_q: &DeviceBuf<P, u32>,
    up_sb: &DeviceBuf<P, u32>,
    m: usize,
    n: usize,
    k: usize,
) -> hephaestus_core::Result<DeviceBuf<P, T>>
where
    P: QuantizedMatmulProvider<T>,
    T: Scalar,
{
    let expected_out = m
        .checked_mul(n)
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "q4_gate_up_swiglu m * n overflows usize".to_owned(),
        })?;
    validate_q4_gate_up_swiglu_shapes(
        a.len(),
        gate_q.len(),
        gate_sb.len(),
        up_q.len(),
        up_sb.len(),
        expected_out,
        m,
        n,
        k,
    )?;
    let device = P::try_device()?;
    if expected_out == 0 {
        return storage::alloc_pooled_zeroed::<P, T>(device, 0, MemoryTier::Device);
    }
    let out =
        storage::alloc_pooled_uninitialized::<P, T>(device, expected_out, MemoryTier::Device)?;
    P::Operations::default()
        .q4_gate_up_swiglu_into(device, a, gate_q, gate_sb, up_q, up_sb, &out, m, n, k)?;
    Ok(out)
}

/// Dispatch affine 8-bit group-64 (`Q8Group64`) quantized matrix
/// multiplication `out[m, n] = a[m, k] @ dequant(q_weights, scales_biases)^T`,
/// allocating the output from the provider's device buffer pool.
///
/// # Errors
///
/// Returns a typed Hephaestus error when `k % 64 != 0`, shapes mismatch,
/// allocation fails, or dispatch fails.
pub fn q8_matmul<P, T>(
    a: &DeviceBuf<P, T>,
    q_weights: &DeviceBuf<P, u32>,
    scales_biases: &DeviceBuf<P, u32>,
    m: usize,
    n: usize,
    k: usize,
) -> hephaestus_core::Result<DeviceBuf<P, T>>
where
    P: QuantizedMatmulProvider<T>,
    T: Scalar,
{
    let expected_out = m
        .checked_mul(n)
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "q8_matmul m * n overflows usize".to_owned(),
        })?;
    validate_q8_matmul_shapes(
        a.len(),
        q_weights.len(),
        scales_biases.len(),
        expected_out,
        m,
        n,
        k,
    )?;
    let device = P::try_device()?;
    if expected_out == 0 {
        return storage::alloc_pooled_zeroed::<P, T>(device, 0, MemoryTier::Device);
    }
    let out =
        storage::alloc_pooled_uninitialized::<P, T>(device, expected_out, MemoryTier::Device)?;
    P::Operations::default().q8_matmul_into(device, a, q_weights, scales_biases, &out, m, n, k)?;
    Ok(out)
}

/// Dispatch fused `Q8Group64` gate+up SwiGLU projection
/// `out[m, n] = silu(a @ gate^T) * (a @ up^T)`, allocating the output from the
/// provider's device buffer pool.
///
/// # Errors
///
/// Returns a typed Hephaestus error when `k % 64 != 0`, shapes mismatch,
/// allocation fails, or dispatch fails.
#[allow(clippy::too_many_arguments)]
pub fn q8_gate_up_swiglu<P, T>(
    a: &DeviceBuf<P, T>,
    gate_q: &DeviceBuf<P, u32>,
    gate_sb: &DeviceBuf<P, u32>,
    up_q: &DeviceBuf<P, u32>,
    up_sb: &DeviceBuf<P, u32>,
    m: usize,
    n: usize,
    k: usize,
) -> hephaestus_core::Result<DeviceBuf<P, T>>
where
    P: QuantizedMatmulProvider<T>,
    T: Scalar,
{
    let expected_out = m
        .checked_mul(n)
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "q8_gate_up_swiglu m * n overflows usize".to_owned(),
        })?;
    validate_q8_gate_up_swiglu_shapes(
        a.len(),
        gate_q.len(),
        gate_sb.len(),
        up_q.len(),
        up_sb.len(),
        expected_out,
        m,
        n,
        k,
    )?;
    let device = P::try_device()?;
    if expected_out == 0 {
        return storage::alloc_pooled_zeroed::<P, T>(device, 0, MemoryTier::Device);
    }
    let out =
        storage::alloc_pooled_uninitialized::<P, T>(device, expected_out, MemoryTier::Device)?;
    P::Operations::default()
        .q8_gate_up_swiglu_into(device, a, gate_q, gate_sb, up_q, up_sb, &out, m, n, k)?;
    Ok(out)
}
