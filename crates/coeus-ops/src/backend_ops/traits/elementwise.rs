//! Element-wise binary and unary operation sub-trait.
//!
//! [`ElementwiseOps`] is the interface-segregated sub-trait for all
//! element-wise kernel dispatch.  It is a super-trait of [`crate::backend_ops::BackendOps`];
//! backends implement this trait directly and receive `BackendOps` via the
//! blanket impl.

use coeus_core::{ComputeBackend, Float, Layout, Scalar, Storage, StorageMut};

use super::super::ops::{BinaryOp, UnaryOp};

/// Backend-neutral parameters for fused single-token Split-K flash attention decode.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlashDecodeParams {
    /// Batch size.
    pub batch: usize,
    /// Number of query attention heads.
    pub n_q: usize,
    /// Number of key/value attention heads.
    pub n_kv: usize,
    /// Per-head embedding dimension.
    pub d_head: usize,
    /// Physical sequence stride of the K/V buffers (in tokens).
    pub kv_stride: usize,
    /// Number of active/logical key/value tokens to attend over.
    pub kv_len: usize,
    /// Attention score scale factor (`1 / sqrt(d_head)`).
    pub scale: f32,
    /// Optional sliding-window size (recent tokens retained after sinks).
    pub window_size: Option<usize>,
    /// Number of leading sink tokens pinned when `window_size` is set.
    pub num_sink_tokens: usize,
}

/// Backend-neutral parameters for GPU Quest sparse KV-block selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuestSelectParams {
    /// Batch size `B`.
    pub batch: usize,
    /// Number of query heads `n_q` (must be a positive multiple of `n_kv`).
    pub n_q: usize,
    /// Number of key/value heads `n_kv`.
    pub n_kv: usize,
    /// Per-head embedding dimension `d_head` (`<= 256`).
    pub d_head: usize,
    /// Total number of logical KV blocks per `(batch, kv_head)`.
    pub num_blocks: usize,
    /// Maximum number of non-pinned middle blocks to select.
    pub top_k_blocks: usize,
    /// Number of leading sink blocks always retained.
    pub num_sink_blocks: usize,
    /// Number of trailing recent blocks always retained.
    pub num_recent_blocks: usize,
    /// When `true`, select blocks independently for each `(batch, kv_head)`.
    /// When `false`, sum per-KV-head block scores across all `batch * n_kv`
    /// heads and replicate the winning sorted block indices to every row.
    pub per_kv_head: bool,
}

impl QuestSelectParams {
    /// Total number of block indices written per `(batch, kv_head)` row:
    /// `sink_end + top_k_blocks.min(recent_start - sink_end) + (num_blocks - recent_start)`.
    #[must_use]
    pub fn blocks_per_head(&self) -> usize {
        let sink_end = self.num_sink_blocks.min(self.num_blocks);
        let recent_start = self
            .num_blocks
            .saturating_sub(self.num_recent_blocks)
            .max(sink_end);
        let middle_avail = recent_start - sink_end;
        sink_end + self.top_k_blocks.min(middle_avail) + (self.num_blocks - recent_start)
    }
}

/// Element-wise binary and unary operations.
///
/// This sub-trait is one of the concerns that compose
/// [`BackendOps`].  Backends implement `ElementwiseOps` directly; the
/// blanket impl provides `BackendOps` automatically.
///
/// # Safety
///
/// On `Ok(())`, `elementwise_binary` and `elementwise_unary` must write every
/// logical element described by the destination layout without reading its
/// previous contents. They may return an error after partial writes; callers
/// must discard an uninitialized destination on error.
///
/// [`BackendOps`]: super::super::BackendOps
pub unsafe trait ElementwiseOps<T: Scalar>: ComputeBackend {
    /// Element-wise binary operations.
    fn elementwise_binary(
        &self,
        op: BinaryOp,
        a: &Self::DeviceBuffer<T>,
        a_layout: &Layout,
        b: &Self::DeviceBuffer<T>,
        b_layout: &Layout,
        c: &mut Self::DeviceBuffer<T>,
        c_layout: &Layout,
    ) -> Result<(), Self::Error>;

    /// Apply a binary operation to `a` and `b`, replacing `a` with the result.
    ///
    /// The default uses a distinct output allocation because accelerator APIs
    /// may prohibit binding one buffer for simultaneous read and write. CPU
    /// backends override this with provider-owned in-place traversal.
    fn elementwise_binary_assign(
        &self,
        op: BinaryOp,
        a: &mut Self::DeviceBuffer<T>,
        a_layout: &mut Layout,
        b: &Self::DeviceBuffer<T>,
        b_layout: &Layout,
    ) -> Result<(), Self::Error> {
        let output_layout = Layout::new(a_layout.shape_cloned());
        // SAFETY: `ElementwiseOps::elementwise_binary` writes every logical
        // element of `output_layout` without reading prior contents, and any
        // error discards `output` before returning.
        let mut output = unsafe { self.allocate(output_layout.numel())? };
        self.elementwise_binary(op, a, a_layout, b, b_layout, &mut output, &output_layout)?;
        a.generation().replaced_by(output.generation());
        *a = output;
        *a_layout = output_layout;
        Ok(())
    }

    /// Update one layout inside `destination` while preserving all elements
    /// outside that layout.
    ///
    /// Calls `destination.make_unique()?` once (no copy when uniquely owned),
    /// dispatches [`Self::try_binary_update_inplace`] when supported by the
    /// provider, and falls back to distinct-buffer [`Self::elementwise_binary`]
    /// when in-place RMW is unavailable.
    fn elementwise_binary_update(
        &self,
        op: BinaryOp,
        destination: &mut Self::DeviceBuffer<T>,
        destination_layout: &Layout,
        rhs: &Self::DeviceBuffer<T>,
        rhs_layout: &Layout,
    ) -> Result<(), Self::Error> {
        destination.make_unique()?;
        if let Some(res) =
            self.try_binary_update_inplace(op, destination, destination_layout, rhs, rhs_layout)
        {
            return res;
        }
        if destination_layout.is_contiguous()
            && destination_layout.offset() == 0
            && destination.len() == destination_layout.numel()
        {
            // SAFETY: Every element of `destination` is covered by the compact
            // offset-0 layout; `elementwise_binary` writes every element of
            // `out` without reading prior contents, and any error drops `out`
            // leaving `destination` untouched.
            let mut out = unsafe { self.allocate(destination_layout.numel())? };
            self.elementwise_binary(
                op,
                destination,
                destination_layout,
                rhs,
                rhs_layout,
                &mut out,
                destination_layout,
            )?;
            destination.generation().replaced_by(out.generation());
            *destination = out;
            return Ok(());
        }
        let source = destination.clone();
        let mut candidate = source.clone();
        candidate.make_unique()?;
        self.elementwise_binary(
            op,
            &source,
            destination_layout,
            rhs,
            rhs_layout,
            &mut candidate,
            destination_layout,
        )?;
        *destination = candidate;
        Ok(())
    }

    /// Optional non-aliasing in-place strided binary RMW:
    /// `destination[idx] = op(destination[idx], rhs[idx])` over
    /// `destination_layout`, preserving all elements outside `destination_layout`.
    ///
    /// Callers must ensure `destination` is uniquely owned (`make_unique()`)
    /// before invoking this method. Returning `None` directs
    /// [`Self::elementwise_binary_update`] to its safe allocation fallback.
    fn try_binary_update_inplace(
        &self,
        _op: BinaryOp,
        _destination: &mut Self::DeviceBuffer<T>,
        _destination_layout: &Layout,
        _rhs: &Self::DeviceBuffer<T>,
        _rhs_layout: &Layout,
    ) -> Option<Result<(), Self::Error>> {
        None
    }

    /// Copy every logical element of `(src, src_layout)` into `(dst, dst_layout)`,
    /// preserving all elements of `dst` outside `dst_layout`.
    ///
    /// Callers receive COW detachment via `dst.make_unique()?`. Backends should
    /// override this with device-native strided copy (`copy_strided_into` on
    /// GPU or strided memcpy on CPU).
    fn copy_into_strided_storage(
        &self,
        src: &Self::DeviceBuffer<T>,
        src_layout: &Layout,
        dst: &mut Self::DeviceBuffer<T>,
        dst_layout: &Layout,
    ) -> Result<(), Self::Error> {
        dst.make_unique()?;
        let zero = self.allocate_zeroed(1)?;
        let zero_layout = Layout::new([1].into());
        self.elementwise_binary(
            BinaryOp::Add,
            src,
            src_layout,
            &zero,
            &zero_layout,
            dst,
            dst_layout,
        )
    }

    /// Element-wise unary operations.
    fn elementwise_unary(
        &self,
        op: UnaryOp,
        a: &Self::DeviceBuffer<T>,
        a_layout: &Layout,
        c: &mut Self::DeviceBuffer<T>,
        c_layout: &Layout,
    ) -> Result<(), Self::Error>;

    /// Apply a unary operation to `input`, replacing it with the result.
    ///
    /// A distinct output avoids simultaneous shared and mutable references and
    /// accelerator read/write binding conflicts. The compact output allocation
    /// is fully initialized by [`Self::elementwise_unary`] before installation.
    fn elementwise_unary_assign(
        &self,
        op: UnaryOp,
        input: &mut Self::DeviceBuffer<T>,
        input_layout: &mut Layout,
    ) -> Result<(), Self::Error> {
        let output_layout = Layout::new(input_layout.shape_cloned());
        // SAFETY: `ElementwiseOps::elementwise_unary` writes every logical
        // element of `output_layout` without reading prior contents, and any
        // error discards `output` before returning.
        let mut output = unsafe { self.allocate(output_layout.numel())? };
        self.elementwise_unary(op, input, input_layout, &mut output, &output_layout)?;
        input.generation().replaced_by(output.generation());
        *input = output;
        *input_layout = output_layout;
        Ok(())
    }

    /// Optional fused RMS normalization over compact zero-offset `[rows, hidden]`
    /// `x` and `[hidden]` `weight`, computing in `f32` internally on GPU backends.
    ///
    /// Returning `None` directs callers to use the standard unfused composition.
    fn try_rms_norm_storage(
        &self,
        _x: &Self::DeviceBuffer<T>,
        _weight: &Self::DeviceBuffer<T>,
        _rows: usize,
        _hidden: usize,
        _eps: f32,
    ) -> Option<Result<Self::DeviceBuffer<T>, Self::Error>> {
        None
    }

    /// Optional fused RMS normalization over a contiguous `[rows, hidden]` slice
    /// beginning at element offset `x_offset` inside `x`, with compact zero-offset
    /// `[hidden]` `weight`, computing in `f32` internally on GPU backends.
    ///
    /// Returning `None` directs callers to use the standard unfused composition.
    fn try_rms_norm_offset_storage(
        &self,
        _x: &Self::DeviceBuffer<T>,
        _x_offset: usize,
        _weight: &Self::DeviceBuffer<T>,
        _rows: usize,
        _hidden: usize,
        _eps: f32,
    ) -> Option<Result<Self::DeviceBuffer<T>, Self::Error>> {
        None
    }

    /// Optional fused SwiGLU (`silu(gate) * up`) over compact zero-offset buffers
    /// of length `len`, computing in `f32` internally on GPU backends.
    ///
    /// Returning `None` directs callers to use the standard unfused composition.
    fn try_swiglu_storage(
        &self,
        _gate: &Self::DeviceBuffer<T>,
        _up: &Self::DeviceBuffer<T>,
        _len: usize,
    ) -> Option<Result<Self::DeviceBuffer<T>, Self::Error>> {
        None
    }

    /// Optional fused single-token Split-K flash attention decode over compact
    /// zero-offset `q`, `k`, and `v` buffers.
    ///
    /// Returning `None` directs callers to use the standard unfused composition.
    fn try_flash_decode_storage(
        &self,
        _q: &Self::DeviceBuffer<T>,
        _k: &Self::DeviceBuffer<T>,
        _v: &Self::DeviceBuffer<T>,
        _params: FlashDecodeParams,
    ) -> Option<Result<Self::DeviceBuffer<T>, Self::Error>> {
        None
    }

    /// Optional fused paged/block-sparse single-token Split-K flash attention
    /// decode over stacked uniform-size KV blocks and selected `u32` block indices.
    ///
    /// Callers must ensure every physical block ID in `block_indices` is
    /// strictly less than `params.kv_stride / block_size` (indices are not
    /// downloaded for host-side bounds checks).
    ///
    /// Returning `None` directs callers to use the standard unfused composition.
    fn try_flash_decode_paged_storage(
        &self,
        _q: &Self::DeviceBuffer<T>,
        _k_blocks: &Self::DeviceBuffer<T>,
        _v_blocks: &Self::DeviceBuffer<T>,
        _block_indices: &Self::DeviceBuffer<u32>,
        _params: FlashDecodeParams,
        _blocks_per_head: usize,
        _block_size: usize,
        _total_valid_tokens: usize,
    ) -> Option<Result<Self::DeviceBuffer<T>, Self::Error>> {
        None
    }

    /// Optional fused two-tier single-token Split-K flash attention decode over
    /// compact zero-offset Tier 1 (`k1`, `v1`, layout `[B, n_kv, kv_stride, d_head]`
    /// with valid prefix `[0..kv_len)`, supporting padded `kv_len <= kv_stride`)
    /// followed by contiguous Tier 2 (`k2`, `v2`, layout `[B, n_kv, kv2_stride, d_head]`,
    /// valid prefix `kv2_len`).
    ///
    /// `params.window_size` and `params.num_sink_tokens` are evaluated over the
    /// unified logical timeline `[0..params.kv_len + kv2_len)`.
    ///
    /// Returning `None` directs callers to use the standard unfused composition.
    #[allow(clippy::too_many_arguments)]
    fn try_flash_decode_two_tier_storage(
        &self,
        _q: &Self::DeviceBuffer<T>,
        _k1: &Self::DeviceBuffer<T>,
        _v1: &Self::DeviceBuffer<T>,
        _k2: &Self::DeviceBuffer<T>,
        _v2: &Self::DeviceBuffer<T>,
        _params: FlashDecodeParams,
        _kv2_stride: usize,
        _kv2_len: usize,
    ) -> Option<Result<Self::DeviceBuffer<T>, Self::Error>> {
        None
    }

    /// Optional fused paged-plus-tail single-token Split-K flash attention
    /// decode over stacked uniform-size Tier 1 KV blocks (`k_blocks`, `v_blocks`,
    /// `block_indices`) followed by a contiguous Tier 2 tail (`k_tail`, `v_tail`,
    /// layout `[B, n_kv, tail_stride, d_head]`, valid prefix `tail_len`).
    ///
    /// `params.kv_len` is ignored in favor of `total_paged_tokens`, and
    /// `params.window_size` / `params.num_sink_tokens` are evaluated over the
    /// unified logical timeline `[0..total_paged_tokens + tail_len)`.
    ///
    /// # Preconditions
    ///
    /// Callers must ensure every physical block ID in `block_indices` is
    /// strictly less than `params.kv_stride / block_size` (indices are not
    /// downloaded for host-side bounds checks).
    ///
    /// Returning `None` directs callers to use the standard unfused composition.
    #[allow(clippy::too_many_arguments)]
    fn try_flash_decode_paged_two_tier_storage(
        &self,
        _q: &Self::DeviceBuffer<T>,
        _k_blocks: &Self::DeviceBuffer<T>,
        _v_blocks: &Self::DeviceBuffer<T>,
        _block_indices: &Self::DeviceBuffer<u32>,
        _k_tail: &Self::DeviceBuffer<T>,
        _v_tail: &Self::DeviceBuffer<T>,
        _params: FlashDecodeParams,
        _blocks_per_head: usize,
        _block_size: usize,
        _total_paged_tokens: usize,
        _tail_stride: usize,
        _tail_len: usize,
    ) -> Option<Result<Self::DeviceBuffer<T>, Self::Error>> {
        None
    }

    /// Optional zero-D2H GPU Quest sparse KV-block selection returning a
    /// device-resident `u32` block-index table of length
    /// `params.batch * params.n_kv * params.blocks_per_head()`.
    ///
    /// Returning `None` directs callers to fall back to host-side selection.
    fn try_quest_select_blocks_storage(
        &self,
        _q: &Self::DeviceBuffer<T>,
        _k_min: &Self::DeviceBuffer<T>,
        _k_max: &Self::DeviceBuffer<T>,
        _params: QuestSelectParams,
    ) -> Option<Result<Self::DeviceBuffer<u32>, Self::Error>> {
        None
    }

    /// Optional zero-D2H GPU Quest sparse KV-block selection writing directly
    /// into a caller-owned `u32` buffer `out_indices` of length
    /// `params.batch * params.n_kv * params.blocks_per_head()`.
    ///
    /// Returning `None` directs callers to fall back to
    /// [`Self::try_quest_select_blocks_storage`] or host-side selection.
    fn try_quest_select_blocks_into_storage(
        &self,
        _q: &Self::DeviceBuffer<T>,
        _k_min: &Self::DeviceBuffer<T>,
        _k_max: &Self::DeviceBuffer<T>,
        _out_indices: &mut Self::DeviceBuffer<u32>,
        _params: QuestSelectParams,
    ) -> Option<Result<(), Self::Error>> {
        None
    }

    /// Optional fused GPU unit-lower-triangular inversion
    /// `(I + strict_lower(a))^{-1}` over a compact zero-offset `[batch, n, n]`
    /// buffer (`n <= 64`).
    ///
    /// Diagonal and strict-upper entries of `a` are ignored (treated as `1.0`
    /// and `0.0` respectively). Returning `None` directs callers to fall back
    /// to the unfused block recursion. When `Some`, implementations validate
    /// `n <= 64`, checked `batch * n * n`, and exact `a.len() == batch * n * n`
    /// before returning a zeroed empty buffer when `batch == 0 || n == 0`.
    fn try_invert_unit_lower_tri_storage(
        &self,
        _a: &Self::DeviceBuffer<T>,
        _batch: usize,
        _n: usize,
    ) -> Option<Result<Self::DeviceBuffer<T>, Self::Error>> {
        None
    }

    /// Optional fused residual addition + RMS normalization over compact
    /// zero-offset `[rows, hidden]` inputs `x`, `residual`, and `[hidden]`
    /// `weight`, returning `(sum, norm)` where `sum = x + residual` and
    /// `norm = rms_norm(sum, weight, eps)`.
    ///
    /// Returning `None` directs callers to use the standard unfused composition.
    #[allow(clippy::type_complexity)]
    fn try_rms_norm_residual_storage(
        &self,
        _x: &Self::DeviceBuffer<T>,
        _residual: &Self::DeviceBuffer<T>,
        _weight: &Self::DeviceBuffer<T>,
        _rows: usize,
        _hidden: usize,
        _eps: f32,
    ) -> Option<Result<(Self::DeviceBuffer<T>, Self::DeviceBuffer<T>), Self::Error>> {
        None
    }

    /// Optional fused multi-query causal Split-K flash attention decode over
    /// compact zero-offset `q` (`[B, n_q, seq_q, d_head]`, `1 <= seq_q <= 8`)
    /// and `k`, `v` (`[B, n_kv, kv_stride, d_head]`).
    ///
    /// Returning `None` directs callers to use the standard unfused composition.
    fn try_flash_decode_multi_query_storage(
        &self,
        _q: &Self::DeviceBuffer<T>,
        _k: &Self::DeviceBuffer<T>,
        _v: &Self::DeviceBuffer<T>,
        _params: FlashDecodeParams,
        _seq_q: usize,
    ) -> Option<Result<Self::DeviceBuffer<T>, Self::Error>> {
        None
    }

    /// Optional affine 4-bit group-64 (`Q4Group64`) quantized matrix
    /// multiplication `out[m, n] = a[m, k] @ dequant(q_weights, scales_biases)^T`.
    ///
    /// Returning `None` directs callers to fall back to dense execution.
    #[allow(clippy::too_many_arguments)]
    fn try_q4_matmul_storage(
        &self,
        _a: &Self::DeviceBuffer<T>,
        _q_weights: &Self::DeviceBuffer<u32>,
        _scales_biases: &Self::DeviceBuffer<u32>,
        _m: usize,
        _n: usize,
        _k: usize,
    ) -> Option<Result<Self::DeviceBuffer<T>, Self::Error>> {
        None
    }

    /// Optional fused `Q4Group64` gate+up SwiGLU projection
    /// `out[m, n] = silu(a @ gate^T) * (a @ up^T)`.
    ///
    /// Returning `None` directs callers to fall back to unfused execution.
    #[allow(clippy::too_many_arguments)]
    fn try_q4_gate_up_swiglu_storage(
        &self,
        _a: &Self::DeviceBuffer<T>,
        _gate_q: &Self::DeviceBuffer<u32>,
        _gate_sb: &Self::DeviceBuffer<u32>,
        _up_q: &Self::DeviceBuffer<u32>,
        _up_sb: &Self::DeviceBuffer<u32>,
        _m: usize,
        _n: usize,
        _k: usize,
    ) -> Option<Result<Self::DeviceBuffer<T>, Self::Error>> {
        None
    }

    /// Optional affine 8-bit group-64 (`Q8Group64`) quantized matrix
    /// multiplication `out[m, n] = a[m, k] @ dequant(q_weights, scales_biases)^T`.
    ///
    /// Returning `None` directs callers to fall back to dense execution.
    #[allow(clippy::too_many_arguments)]
    fn try_q8_matmul_storage(
        &self,
        _a: &Self::DeviceBuffer<T>,
        _q_weights: &Self::DeviceBuffer<u32>,
        _scales_biases: &Self::DeviceBuffer<u32>,
        _m: usize,
        _n: usize,
        _k: usize,
    ) -> Option<Result<Self::DeviceBuffer<T>, Self::Error>> {
        None
    }

    /// Optional fused `Q8Group64` gate+up SwiGLU projection
    /// `out[m, n] = silu(a @ gate^T) * (a @ up^T)` sharing the activation load.
    ///
    /// Returning `None` directs callers to fall back to unfused execution.
    #[allow(clippy::too_many_arguments)]
    fn try_q8_gate_up_swiglu_storage(
        &self,
        _a: &Self::DeviceBuffer<T>,
        _gate_q: &Self::DeviceBuffer<u32>,
        _gate_sb: &Self::DeviceBuffer<u32>,
        _up_q: &Self::DeviceBuffer<u32>,
        _up_sb: &Self::DeviceBuffer<u32>,
        _m: usize,
        _n: usize,
        _k: usize,
    ) -> Option<Result<Self::DeviceBuffer<T>, Self::Error>> {
        None
    }
}

/// Provider-owned scalar exponentiation.
///
/// # Safety
///
/// On `Ok(())`, `elementwise_pow_scalar` must write every logical output
/// element described by `output_layout` without reading its previous
/// contents. It may return an error after partial writes; callers must discard
/// an uninitialized destination on error.
pub unsafe trait ScalarPowerOps<T: Float>: ComputeBackend {
    /// Compute `output = input.powf(exponent)` over the input layout.
    fn elementwise_pow_scalar(
        &self,
        input: &Self::DeviceBuffer<T>,
        input_layout: &Layout,
        exponent: T,
        output: &mut Self::DeviceBuffer<T>,
        output_layout: &Layout,
    ) -> Result<(), Self::Error>;
}

#[cfg(test)]
mod tests {
    use super::QuestSelectParams;

    #[test]
    fn quest_select_params_blocks_per_head_edge_cases() {
        let base = QuestSelectParams {
            batch: 1,
            n_q: 4,
            n_kv: 2,
            d_head: 16,
            num_blocks: 0,
            top_k_blocks: 2,
            num_sink_blocks: 1,
            num_recent_blocks: 1,
            per_kv_head: false,
        };
        assert_eq!(base.blocks_per_head(), 0);
        assert_eq!(
            QuestSelectParams {
                num_blocks: 4,
                num_sink_blocks: 10,
                num_recent_blocks: 1,
                top_k_blocks: 2,
                ..base
            }
            .blocks_per_head(),
            4
        );
        assert_eq!(
            QuestSelectParams {
                num_blocks: 4,
                num_sink_blocks: 1,
                num_recent_blocks: 10,
                top_k_blocks: 2,
                ..base
            }
            .blocks_per_head(),
            4
        );
        assert_eq!(
            QuestSelectParams {
                num_blocks: 4,
                num_sink_blocks: usize::MAX,
                num_recent_blocks: usize::MAX,
                top_k_blocks: usize::MAX,
                ..base
            }
            .blocks_per_head(),
            4
        );
        assert_eq!(
            QuestSelectParams {
                num_blocks: 8,
                num_sink_blocks: 1,
                num_recent_blocks: 2,
                top_k_blocks: 100,
                ..base
            }
            .blocks_per_head(),
            8
        );
        assert_eq!(
            QuestSelectParams {
                num_blocks: 8,
                num_sink_blocks: 1,
                num_recent_blocks: 2,
                top_k_blocks: 2,
                ..base
            }
            .blocks_per_head(),
            5
        );
    }
}
