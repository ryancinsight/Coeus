pub(crate) use super::kernels_lm_head::{
    download_step_output, download_step_output_into, execute_lm_head_into,
};
pub(crate) use super::kernels_routing::{encode_moe_ffn_sparse_into, encode_moh_router_into};
use super::weights::{MetalMohGate, Q4Layer, QuantizedFfn, QuantizedSwiGlu};
use super::workspace::{hephaestus_core_err, LogitMode, Q4StepScratch};
use super::QuantKernel;
use crate::config::CausalLmConfig;
use coeus_metal::fused_q4::{
    ElementwiseOps, FlashAttentionDecodeOps, FlashDecodeConfig, HeadMaskedFlashDecodeConfig,
    HephaestusError, Layout, MetalBuffer, MetalDevice, MetalElementwiseOps,
    MetalFlashAttentionDecodeOps, MetalRmsNormOps, MetalRotaryEmbeddingOps,
    QkNormRopeKvWriteConfig, RmsNormOps, RotaryEmbeddingOps, StridedView,
};
use eunomia::F16;

/// Precomputed lightweight host layouts for one `(batch, seq_len)` step.
pub(crate) struct StepLayouts {
    pub(crate) m: usize,
    pub(crate) batch: usize,
    pub(crate) seq_len: usize,
    pub(crate) d: usize,
    pub(crate) n_q: usize,
    pub(crate) n_kv: usize,
    pub(crate) d_head: usize,
    pub(crate) q_dim: usize,
    pub(crate) qkv_dim: usize,
    pub(crate) vocab: usize,
    pub(crate) eps: f32,
    pub(crate) scale: f32,
    pub(crate) attn_transpose: Option<(Layout<4>, Layout<4>)>,
    pub(crate) q_to_heads_first: Option<(Layout<4>, Layout<4>)>,
    pub(crate) last_row: Option<(Layout<2>, Layout<2>)>,
    pub(crate) last_logits: Layout<2>,
    pub(crate) last_argmax: Layout<2>,
    pub(crate) all_logits: Layout<2>,
    pub(crate) all_argmax: Layout<2>,
    pub(crate) head_in_batch: Layout<2>,
    pub(crate) head_in_all: Layout<2>,
    pub(crate) head_w_t: Layout<2>,
    pub(crate) md_2d: Layout<2>,
}

impl StepLayouts {
    pub(crate) fn new(
        cfg: &CausalLmConfig,
        batch: usize,
        seq_len: usize,
        scale_multiplier: f64,
        mode: &LogitMode,
    ) -> Result<Self, String> {
        let m = batch * seq_len;
        let d = cfg.hidden_size;
        let n_q = cfg.num_attention_heads;
        let n_kv = cfg.num_key_value_heads;
        let d_head = cfg.head_dim;
        let q_dim = n_q * d_head;
        let kv_dim = n_kv * d_head;
        let qkv_dim = q_dim + 2 * kv_dim;
        let vocab = cfg.vocab_size;
        let eps = cfg.rms_norm_eps as f32;
        let mult = if scale_multiplier.is_finite() && scale_multiplier > 0.0 {
            scale_multiplier as f32
        } else {
            1.0
        };
        let scale = (1.0_f32 / (d_head as f32).sqrt()) * mult;

        let attn_transpose = if seq_len > 1 {
            let src = Layout::try_new(
                [batch, seq_len, n_q, d_head],
                [
                    (n_q * seq_len * d_head) as isize,
                    d_head as isize,
                    (seq_len * d_head) as isize,
                    1,
                ],
                0,
            )
            .map_err(|e| e.to_string())?;
            let dst =
                Layout::c_contiguous([batch, seq_len, n_q, d_head]).map_err(|e| e.to_string())?;
            Some((src, dst))
        } else {
            None
        };

        let q_to_heads_first = if seq_len > 1 {
            // `[batch, seq_len, n_q, d_head]` -> `[batch, n_q, seq_len, d_head]`
            let src = Layout::try_new(
                [batch, n_q, seq_len, d_head],
                [
                    (seq_len * n_q * d_head) as isize,
                    d_head as isize,
                    (n_q * d_head) as isize,
                    1,
                ],
                0,
            )
            .map_err(|e| e.to_string())?;
            let dst =
                Layout::c_contiguous([batch, n_q, seq_len, d_head]).map_err(|e| e.to_string())?;
            Some((src, dst))
        } else {
            None
        };

        let last_row = if seq_len > 1 && matches!(mode, LogitMode::LastTokenOnly { .. }) {
            let src = Layout::try_new([batch, d], [(seq_len * d) as isize, 1], (seq_len - 1) * d)
                .map_err(|e| e.to_string())?;
            let dst = Layout::c_contiguous([batch, d]).map_err(|e| e.to_string())?;
            Some((src, dst))
        } else {
            None
        };

        Ok(Self {
            m,
            batch,
            seq_len,
            d,
            n_q,
            n_kv,
            d_head,
            q_dim,
            qkv_dim,
            vocab,
            eps,
            scale,
            attn_transpose,
            q_to_heads_first,
            last_row,
            last_logits: Layout::c_contiguous([batch, vocab]).map_err(|e| e.to_string())?,
            last_argmax: Layout::c_contiguous([batch, 1]).map_err(|e| e.to_string())?,
            all_logits: Layout::c_contiguous([m, vocab]).map_err(|e| e.to_string())?,
            all_argmax: Layout::c_contiguous([m, 1]).map_err(|e| e.to_string())?,
            head_in_batch: Layout::c_contiguous([batch, d]).map_err(|e| e.to_string())?,
            head_in_all: Layout::c_contiguous([m, d]).map_err(|e| e.to_string())?,
            head_w_t: Layout::try_new([d, vocab], [1, d as isize], 0).map_err(|e| e.to_string())?,
            md_2d: Layout::c_contiguous([m, d]).map_err(|e| e.to_string())?,
        })
    }
}

/// Execute quantized attention up through `flash_decode*` and optional `attn_transpose`,
/// leaving the attention output in `scratch.attn_merged_buf` (`seq_len > 1`) or
/// `scratch.attn_raw_buf` (`seq_len == 1`).
///
/// Returns the optional `(moh_gate, moh_weights_buf)` pair for callers that run `o_proj`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_layer_attention_pre_o_into<'a, K: QuantKernel>(
    dev: &MetalDevice,
    cfg: &CausalLmConfig,
    layer: &'a Q4Layer,
    cos_half: &MetalBuffer<F16>,
    sin_half: &MetalBuffer<F16>,
    k_cache: &MetalBuffer<F16>,
    v_cache: &MetalBuffer<F16>,
    scratch: &'a Q4StepScratch,
    l: &StepLayouts,
    pos_offset: usize,
    kv_stride: usize,
    kv_write_offset: usize,
    kv_len_after: usize,
    shared_kv_readonly: bool,
    bidirectional_block: bool,
) -> Result<Option<(&'a MetalMohGate, &'a MetalBuffer<F16>)>, HephaestusError> {
    let moh_buf = if let Some(ref moh) = layer.moh {
        let mbuf = scratch
            .moh_weights_buf
            .as_ref()
            .ok_or_else(|| hephaestus_core_err("missing moh_weights_buf"))?;
        encode_moh_router_into(dev, moh, &scratch.normed_buf, mbuf, l.m, l.d)?;
        Some((moh, mbuf))
    } else {
        None
    };

    if shared_kv_readonly {
        let q_mat = layer.q_only.as_ref().ok_or_else(|| {
            hephaestus_core_err("missing q_only matrix for read-only Shared-KV loop")
        })?;
        if let Some((_, mbuf)) = moh_buf.filter(|(moh, _)| moh.prefer_head_masked_proj(l.m)) {
            K::matmul_head_masked_into(
                dev,
                &scratch.normed_buf,
                &q_mat.q,
                &q_mat.sb,
                mbuf,
                &scratch.q_rot_buf,
                l.m,
                l.q_dim,
                l.d,
                l.n_q,
                l.d_head,
                true,
            )?;
        } else {
            K::matmul_into(
                dev,
                &scratch.normed_buf,
                &q_mat.q,
                &q_mat.sb,
                &scratch.q_rot_buf,
                l.m,
                l.q_dim,
                l.d,
            )?;
        }
        if l.seq_len == 1 {
            let q_norm_w = if cfg.qk_norm {
                &layer.q_norm
            } else {
                &layer.in_norm
            };
            MetalRotaryEmbeddingOps::default().q_norm_rope_into(
                dev,
                &scratch.q_rot_buf,
                q_norm_w,
                cos_half,
                sin_half,
                &scratch.q_rot_buf,
                l.batch,
                l.n_q,
                1,
                l.d_head,
                pos_offset,
                l.eps,
                cfg.qk_norm,
            )?;
        } else {
            if cfg.qk_norm {
                MetalRmsNormOps::default().rms_norm_into(
                    dev,
                    &scratch.q_rot_buf,
                    &layer.q_norm,
                    &scratch.q_rot_buf,
                    l.m * l.n_q,
                    l.d_head,
                    l.eps,
                )?;
            }
            let (Some((ref src_l, ref dst_l)), Some(ref tmp)) =
                (&l.q_to_heads_first, &scratch.attn_merged_buf)
            else {
                return Err(hephaestus_core_err(
                    "missing transpose buffer for seq_len > 1 Shared-KV",
                ));
            };
            MetalElementwiseOps::default().copy_strided_into::<4>(
                dev,
                StridedView::new(&scratch.q_rot_buf, src_l),
                StridedView::new(tmp, dst_l),
            )?;
            MetalRotaryEmbeddingOps::default().rope_into(
                dev,
                tmp,
                cos_half,
                sin_half,
                &scratch.q_rot_buf,
                l.batch,
                l.n_q,
                l.seq_len,
                l.d_head,
                pos_offset,
            )?;
        }
    } else {
        K::matmul_into(
            dev,
            &scratch.normed_buf,
            &layer.qkv.q,
            &layer.qkv.sb,
            &scratch.qkv_buf,
            l.m,
            l.qkv_dim,
            l.d,
        )?;
        MetalRotaryEmbeddingOps::default().qk_norm_rope_kv_write_into(
            dev,
            &scratch.qkv_buf,
            &layer.q_norm,
            &layer.k_norm,
            cos_half,
            sin_half,
            &scratch.q_rot_buf,
            k_cache,
            v_cache,
            QkNormRopeKvWriteConfig {
                batch: l.batch,
                seq_len: l.seq_len,
                n_q: l.n_q,
                n_kv: l.n_kv,
                d_head: l.d_head,
                pos_offset,
                kv_stride,
                kv_write_offset,
                eps: l.eps,
                apply_qk_norm: cfg.qk_norm,
            },
        )?;
    }

    let fd_cfg = FlashDecodeConfig {
        batch: l.batch,
        n_q: l.n_q,
        n_kv: l.n_kv,
        d_head: l.d_head,
        kv_stride,
        kv_len: kv_len_after,
        scale: l.scale,
        window_size: cfg.sliding_window,
        num_sink_tokens: cfg.num_sink_tokens,
    };
    if let Some((moh, mbuf)) = moh_buf {
        let hm_cfg = HeadMaskedFlashDecodeConfig {
            base: fd_cfg,
            num_shared_kv_heads: moh.num_shared_kv_heads(),
            routed_window_size: moh.config.routed_window_size,
            routed_sink_tokens: moh.config.routed_sink_tokens,
        };
        if l.seq_len == 1 {
            MetalFlashAttentionDecodeOps::default().flash_decode_head_masked_into(
                dev,
                &scratch.q_rot_buf,
                k_cache,
                v_cache,
                mbuf,
                &scratch.attn_raw_buf,
                hm_cfg,
            )?;
        } else if bidirectional_block {
            MetalFlashAttentionDecodeOps::default()
                .flash_decode_multi_query_head_masked_bidirectional_into(
                    dev,
                    &scratch.q_rot_buf,
                    k_cache,
                    v_cache,
                    mbuf,
                    &scratch.attn_raw_buf,
                    hm_cfg,
                    l.seq_len,
                )?;
            if let (Some((ref src_l, ref dst_l)), Some(ref merged)) =
                (&l.attn_transpose, &scratch.attn_merged_buf)
            {
                MetalElementwiseOps::default().copy_strided_into::<4>(
                    dev,
                    StridedView::new(&scratch.attn_raw_buf, src_l),
                    StridedView::new(merged, dst_l),
                )?;
            }
        } else {
            MetalFlashAttentionDecodeOps::default().flash_decode_multi_query_head_masked_into(
                dev,
                &scratch.q_rot_buf,
                k_cache,
                v_cache,
                mbuf,
                &scratch.attn_raw_buf,
                hm_cfg,
                l.seq_len,
            )?;
            if let (Some((ref src_l, ref dst_l)), Some(ref merged)) =
                (&l.attn_transpose, &scratch.attn_merged_buf)
            {
                MetalElementwiseOps::default().copy_strided_into::<4>(
                    dev,
                    StridedView::new(&scratch.attn_raw_buf, src_l),
                    StridedView::new(merged, dst_l),
                )?;
            }
        }
    } else if l.seq_len == 1 {
        MetalFlashAttentionDecodeOps::default().flash_decode_into(
            dev,
            &scratch.q_rot_buf,
            k_cache,
            v_cache,
            &scratch.attn_raw_buf,
            fd_cfg,
        )?;
    } else if bidirectional_block {
        MetalFlashAttentionDecodeOps::default().flash_decode_multi_query_bidirectional_into(
            dev,
            &scratch.q_rot_buf,
            k_cache,
            v_cache,
            &scratch.attn_raw_buf,
            fd_cfg,
            l.seq_len,
        )?;
        if let (Some((ref src_l, ref dst_l)), Some(ref merged)) =
            (&l.attn_transpose, &scratch.attn_merged_buf)
        {
            MetalElementwiseOps::default().copy_strided_into::<4>(
                dev,
                StridedView::new(&scratch.attn_raw_buf, src_l),
                StridedView::new(merged, dst_l),
            )?;
        }
    } else {
        MetalFlashAttentionDecodeOps::default().flash_decode_multi_query_into(
            dev,
            &scratch.q_rot_buf,
            k_cache,
            v_cache,
            &scratch.attn_raw_buf,
            fd_cfg,
            l.seq_len,
        )?;
        if let (Some((ref src_l, ref dst_l)), Some(ref merged)) =
            (&l.attn_transpose, &scratch.attn_merged_buf)
        {
            MetalElementwiseOps::default().copy_strided_into::<4>(
                dev,
                StridedView::new(&scratch.attn_raw_buf, src_l),
                StridedView::new(merged, dst_l),
            )?;
        }
    }

    Ok(moh_buf)
}

/// Execute quantized attention (either standard KV-write or read-only Shared-KV
/// `q_only` path) + Flash-Decode (or zero-KV-bandwidth head-masked SparseMoH
/// Flash-Decode) + `o_proj` (head-masked when `d_head` is a multiple of 64).
///
/// Leaves the attention output delta `[m, d]` in `scratch.proj_buf`.
/// When `layer.moh.is_some()`, executes 100% on GPU inside the active batch.
#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_layer_attention_into<K: QuantKernel>(
    dev: &MetalDevice,
    cfg: &CausalLmConfig,
    layer: &Q4Layer,
    cos_half: &MetalBuffer<F16>,
    sin_half: &MetalBuffer<F16>,
    k_cache: &MetalBuffer<F16>,
    v_cache: &MetalBuffer<F16>,
    scratch: &Q4StepScratch,
    l: &StepLayouts,
    pos_offset: usize,
    kv_stride: usize,
    kv_write_offset: usize,
    kv_len_after: usize,
    shared_kv_readonly: bool,
    bidirectional_block: bool,
) -> Result<(), HephaestusError> {
    let moh_buf = execute_layer_attention_pre_o_into::<K>(
        dev,
        cfg,
        layer,
        cos_half,
        sin_half,
        k_cache,
        v_cache,
        scratch,
        l,
        pos_offset,
        kv_stride,
        kv_write_offset,
        kv_len_after,
        shared_kv_readonly,
        bidirectional_block,
    )?;

    let attn_for_o = match (&scratch.attn_merged_buf, l.seq_len > 1) {
        (Some(ref merged), true) => merged,
        _ => &scratch.attn_raw_buf,
    };

    if let Some((moh, mbuf)) = moh_buf {
        if l.d_head.is_multiple_of(64) && moh.prefer_head_masked_proj(l.m) {
            return K::residual_matmul_head_masked_into(
                dev,
                attn_for_o,
                &layer.o.q,
                &layer.o.sb,
                mbuf,
                &scratch.proj_buf,
                l.m,
                l.d,
                l.q_dim,
                l.n_q,
                l.d_head,
                false,
            );
        }
    }
    K::residual_matmul_into(
        dev,
        attn_for_o,
        &layer.o.q,
        &layer.o.sb,
        &scratch.proj_buf,
        l.m,
        l.d,
        l.q_dim,
    )
}

/// Execute one quantized SwiGLU expert `down(silu(gate(a)) * up(a))` into `out`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_quantized_swiglu_into<K: QuantKernel>(
    dev: &MetalDevice,
    swiglu: &QuantizedSwiGlu,
    a: &MetalBuffer<F16>,
    mlp_buf: &MetalBuffer<F16>,
    out: &MetalBuffer<F16>,
    m: usize,
    d: usize,
) -> Result<(), HephaestusError> {
    K::gate_up_swiglu_into(
        dev,
        a,
        &swiglu.gate.q,
        &swiglu.gate.sb,
        &swiglu.up.q,
        &swiglu.up.sb,
        mlp_buf,
        m,
        swiglu.inter,
        d,
    )?;
    K::residual_matmul_into(
        dev,
        mlp_buf,
        &swiglu.down.q,
        &swiglu.down.sb,
        out,
        m,
        d,
        swiglu.inter,
    )
}

/// Helper to execute one layer (dense, MoH, SparseMoE, or MoH+SparseMoE) inside
/// an active `dev.with_batch` closure with **zero host synchronization**.
///
/// Assumes `scratch.normed_buf` already holds `rms_norm(h_buf, layer.in_norm)`,
/// and leaves `h_buf += attn_out + ffn_out` and `normed_buf = rms_norm(h_buf, next_norm)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_layer_fused_into<K: QuantKernel>(
    dev: &MetalDevice,
    cfg: &CausalLmConfig,
    layer: &Q4Layer,
    next_norm: &MetalBuffer<F16>,
    cos_half: &MetalBuffer<F16>,
    sin_half: &MetalBuffer<F16>,
    k_cache: &MetalBuffer<F16>,
    v_cache: &MetalBuffer<F16>,
    scratch: &Q4StepScratch,
    l: &StepLayouts,
    pos_offset: usize,
    kv_stride: usize,
    kv_write_offset: usize,
    kv_len_after: usize,
    shared_kv_readonly: bool,
    bidirectional_block: bool,
) -> Result<(), HephaestusError> {
    execute_layer_attention_into::<K>(
        dev,
        cfg,
        layer,
        cos_half,
        sin_half,
        k_cache,
        v_cache,
        scratch,
        l,
        pos_offset,
        kv_stride,
        kv_write_offset,
        kv_len_after,
        shared_kv_readonly,
        bidirectional_block,
    )?;
    MetalRmsNormOps::default().rms_norm_residual_into(
        dev,
        &scratch.h_buf,
        &scratch.proj_buf,
        &layer.post_norm,
        &scratch.h_buf,
        &scratch.normed_buf,
        l.m,
        l.d,
        l.eps,
    )?;
    match &layer.ffn {
        QuantizedFfn::Dense(swiglu) => {
            let mlp_buf = scratch.mlp_buf_for(swiglu.inter)?;
            execute_quantized_swiglu_into::<K>(
                dev,
                swiglu,
                &scratch.normed_buf,
                mlp_buf,
                &scratch.proj_buf,
                l.m,
                l.d,
            )?;
        }
        QuantizedFfn::Moe(moe) => {
            encode_moe_ffn_sparse_into::<K>(dev, moe, scratch, l)?;
        }
    }
    MetalRmsNormOps::default().rms_norm_residual_into(
        dev,
        &scratch.h_buf,
        &scratch.proj_buf,
        next_norm,
        &scratch.h_buf,
        &scratch.normed_buf,
        l.m,
        l.d,
        l.eps,
    )
}
