pub(crate) use super::kernels_routing::{eval_moh_weights_f16, execute_moe_ffn_sparse};
use super::weights::{LmHeadStorage, Q4Layer, QuantizedFfn, QuantizedSwiGlu};
use super::workspace::{hephaestus_core_err, LogitMode, Q4StepScratch, Q4Workspace};
use super::QuantKernel;
use crate::config::CausalLmConfig;
use coeus_metal::fused_q4::{
    ArgReduceOps, ComputeDevice, DenseProductOps, ElementwiseOps, FlashAttentionDecodeOps,
    FlashDecodeConfig, HephaestusError, Layout, MetalArgReduceOps, MetalBuffer,
    MetalDenseProductOps, MetalDevice, MetalElementwiseOps, MetalFlashAttentionDecodeOps,
    MetalRmsNormOps, MetalRotaryEmbeddingOps, MulOp, QkNormRopeKvWriteConfig, RmsNormOps,
    RotaryEmbeddingOps, StridedView,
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
            let dst = Layout::c_contiguous([batch, seq_len, n_q, d_head])
                .map_err(|e| e.to_string())?;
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
            let dst = Layout::c_contiguous([batch, n_q, seq_len, d_head])
                .map_err(|e| e.to_string())?;
            Some((src, dst))
        } else {
            None
        };

        let last_row = if seq_len > 1 && matches!(mode, LogitMode::LastTokenOnly { .. }) {
            let src =
                Layout::try_new([batch, d], [(seq_len * d) as isize, 1], (seq_len - 1) * d)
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
            head_w_t: Layout::try_new([d, vocab], [1, d as isize], 0)
                .map_err(|e| e.to_string())?,
            md_2d: Layout::c_contiguous([m, d]).map_err(|e| e.to_string())?,
        })
    }
}

/// Execute quantized attention (either standard KV-write or read-only Shared-KV
/// `q_only` path) + Flash-Decode + optional pre-uploaded MoH head scaling + `o_proj`.
///
/// Leaves the attention output delta `[m, d]` in `scratch.proj_buf`.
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
    apply_moh_weights_from_buf: bool,
) -> Result<(), HephaestusError> {
    if shared_kv_readonly {
        let q_mat = layer.q_only.as_ref().ok_or_else(|| {
            hephaestus_core_err("missing q_only matrix for read-only Shared-KV loop")
        })?;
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
        if l.seq_len == 1 {
            MetalRotaryEmbeddingOps::default().rope_into(
                dev,
                &scratch.q_rot_buf,
                cos_half,
                sin_half,
                &scratch.q_rot_buf,
                l.batch,
                l.n_q,
                1,
                l.d_head,
                pos_offset,
            )?;
        } else {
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
    if l.seq_len == 1 {
        MetalFlashAttentionDecodeOps::default().flash_decode_into(
            dev,
            &scratch.q_rot_buf,
            k_cache,
            v_cache,
            &scratch.attn_raw_buf,
            fd_cfg,
        )?;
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

    let attn_for_o = match (&scratch.attn_merged_buf, l.seq_len > 1) {
        (Some(ref merged), true) => merged,
        _ => &scratch.attn_raw_buf,
    };

    if apply_moh_weights_from_buf {
        let moh_buf = scratch
            .moh_weights_buf
            .as_ref()
            .ok_or_else(|| hephaestus_core_err("missing moh_weights_buf"))?;
        let attn_3d = Layout::c_contiguous([l.m, l.n_q, l.d_head])
            .map_err(|e| hephaestus_core_err(&e.to_string()))?;
        let w_3d = Layout::try_new([l.m, l.n_q, 1], [l.n_q as isize, 1, 0], 0)
            .map_err(|e| hephaestus_core_err(&e.to_string()))?;
        MetalElementwiseOps::default().binary_update_inplace_into::<MulOp, 3>(
            dev,
            StridedView::new(attn_for_o, &attn_3d),
            StridedView::new(moh_buf, &w_3d),
        )?;
    }

    K::matmul_into(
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
    K::matmul_into(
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

/// Dispatch final LM head + optional on-device greedy argmax inside `dev.with_batch`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_lm_head_into<K: QuantKernel>(
    dev: &MetalDevice,
    embed_tokens: &MetalBuffer<F16>,
    lm_head: &LmHeadStorage,
    scratch: &Q4StepScratch,
    last_normed_buf: &MetalBuffer<F16>,
    last_logits_buf: &MetalBuffer<F16>,
    last_argmax_buf: &MetalBuffer<u32>,
    l: &StepLayouts,
    mode: &LogitMode,
) -> Result<(), HephaestusError> {
    match *mode {
        LogitMode::None => Ok(()),
        LogitMode::LastTokenOnly { greedy } => {
            let head_in = if let Some((ref src_l, ref dst_l)) = l.last_row {
                MetalElementwiseOps::default().copy_strided_into::<2>(
                    dev,
                    StridedView::new(&scratch.normed_buf, src_l),
                    StridedView::new(last_normed_buf, dst_l),
                )?;
                last_normed_buf
            } else {
                &scratch.normed_buf
            };
            match lm_head {
                LmHeadStorage::Quantized(qm) => {
                    K::matmul_into(
                        dev,
                        head_in,
                        &qm.q,
                        &qm.sb,
                        last_logits_buf,
                        l.batch,
                        l.vocab,
                        l.d,
                    )?;
                }
                LmHeadStorage::F16Tied => {
                    MetalDenseProductOps::default().matmul_into(
                        dev,
                        StridedView::new(head_in, &l.head_in_batch),
                        StridedView::new(embed_tokens, &l.head_w_t),
                        StridedView::new(last_logits_buf, &l.last_logits),
                    )?;
                }
                LmHeadStorage::F16Separate(ref head_w) => {
                    MetalDenseProductOps::default().matmul_into(
                        dev,
                        StridedView::new(head_in, &l.head_in_batch),
                        StridedView::new(head_w, &l.head_w_t),
                        StridedView::new(last_logits_buf, &l.last_logits),
                    )?;
                }
            }
            if greedy {
                MetalArgReduceOps::default().argmax_axis_into(
                    dev,
                    StridedView::new(last_logits_buf, &l.last_logits),
                    1,
                    StridedView::new(last_argmax_buf, &l.last_argmax),
                )?;
            }
            Ok(())
        }
        LogitMode::AllTokensGreedy => {
            let lbuf = scratch
                .logits_buf
                .as_ref()
                .ok_or_else(|| hephaestus_core_err("missing logits_buf for AllTokensGreedy"))?;
            let abuf = scratch
                .argmax_buf
                .as_ref()
                .ok_or_else(|| hephaestus_core_err("missing argmax_buf for AllTokensGreedy"))?;
            match lm_head {
                LmHeadStorage::Quantized(qm) => {
                    K::matmul_into(
                        dev,
                        &scratch.normed_buf,
                        &qm.q,
                        &qm.sb,
                        lbuf,
                        l.m,
                        l.vocab,
                        l.d,
                    )?;
                }
                LmHeadStorage::F16Tied => {
                    MetalDenseProductOps::default().matmul_into(
                        dev,
                        StridedView::new(&scratch.normed_buf, &l.head_in_all),
                        StridedView::new(embed_tokens, &l.head_w_t),
                        StridedView::new(lbuf, &l.all_logits),
                    )?;
                }
                LmHeadStorage::F16Separate(ref head_w) => {
                    MetalDenseProductOps::default().matmul_into(
                        dev,
                        StridedView::new(&scratch.normed_buf, &l.head_in_all),
                        StridedView::new(head_w, &l.head_w_t),
                        StridedView::new(lbuf, &l.all_logits),
                    )?;
                }
            }
            MetalArgReduceOps::default().argmax_axis_into(
                dev,
                StridedView::new(lbuf, &l.all_logits),
                1,
                StridedView::new(abuf, &l.all_argmax),
            )
        }
    }
}

/// Download logits or argmax output matching `mode` after `execute_lm_head_into`.
pub(crate) fn download_step_output(
    device: &MetalDevice,
    ws: &Q4Workspace,
    seq_len: usize,
    m: usize,
    vocab: usize,
    mode: &LogitMode,
) -> Result<super::workspace::StepOutput, String> {
    use super::workspace::StepOutput;
    match *mode {
        LogitMode::None => Ok(StepOutput::None),
        LogitMode::LastTokenOnly { greedy: true } => {
            let mut out = vec![0_u32; ws.batch];
            device
                .download(&ws.last_argmax_buf, &mut out)
                .map_err(|e| e.to_string())?;
            Ok(StepOutput::Argmax(out))
        }
        LogitMode::LastTokenOnly { greedy: false } => {
            let mut out = vec![F16::from_f32(0.0); ws.batch * vocab];
            device
                .download(&ws.last_logits_buf, &mut out)
                .map_err(|e| e.to_string())?;
            Ok(StepOutput::Logits(out))
        }
        LogitMode::AllTokensGreedy => {
            let abuf = ws.scratch_by_seq[seq_len]
                .as_ref()
                .and_then(|s| s.argmax_buf.as_ref())
                .ok_or_else(|| "missing argmax_buf after AllTokensGreedy".to_owned())?;
            let mut out = vec![0_u32; m];
            device.download(abuf, &mut out).map_err(|e| e.to_string())?;
            Ok(StepOutput::Argmax(out))
        }
    }
}

/// Helper to execute one dense layer inside an active `dev.with_batch` closure.
///
/// Assumes `scratch.normed_buf` already holds `rms_norm(h_buf, layer.in_norm)`,
/// and leaves `h_buf += attn_out + mlp_out` and `normed_buf = rms_norm(h_buf, next_norm)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_dense_layer_fused_into<K: QuantKernel>(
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
) -> Result<(), HephaestusError> {
    let QuantizedFfn::Dense(ref swiglu) = layer.ffn else {
        return Err(hephaestus_core_err(
            "execute_dense_layer_fused_into called on MoE layer",
        ));
    };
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
        false,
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
    execute_quantized_swiglu_into::<K>(
        dev,
        swiglu,
        &scratch.normed_buf,
        &scratch.mlp_buf,
        &scratch.proj_buf,
        l.m,
        l.d,
    )?;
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
