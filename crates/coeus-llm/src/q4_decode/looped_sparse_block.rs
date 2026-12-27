//! Compacted active-row core block & sparse MoE execution helpers for the
//! zero-D2H GPU 4D decode pipeline ([`super::looped_sparse_mol_mod`]).

use super::kernels::{encode_moh_router_into, StepLayouts};
use super::kernels_routing::encode_moe_router_into;
use super::looped::LoopedQ4FusedMetalLm;
use super::weights::{MetalMoeFfn, Q4Layer, QuantizedFfn};
use super::workspace::{hephaestus_core_err, Q4StepScratch};
use super::QuantKernel;
use coeus_metal::fused_q4::{
    AddOp, ElementwiseOps, FlashDecodeConfig, HeadMaskedFlashDecodeConfig, HephaestusError,
    MetalBuffer, MetalDevice, MetalElementwiseOps, MetalRmsNormOps, MetalRotaryEmbeddingOps,
    MetalRowIndexedDecodeOps, MulOp, RmsNormOps, RotaryEmbeddingOps, RowIndexedDecodeOps,
    StridedView,
};
use eunomia::F16;

impl LoopedQ4FusedMetalLm {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_compacted_core_block<K: QuantKernel>(
        dev: &MetalDevice,
        cfg: &crate::config::CausalLmConfig,
        layer: &Q4Layer,
        cos_half: &MetalBuffer<F16>,
        sin_half: &MetalBuffer<F16>,
        k_cache: &MetalBuffer<F16>,
        v_cache: &MetalBuffer<F16>,
        scratch: &Q4StepScratch,
        l: &StepLayouts,
        pos_offset: usize,
        kv_stride: usize,
        kv_len_after: usize,
        row_ids: &MetalBuffer<u32>,
        active_count: &MetalBuffer<u32>,
        residual_scale: f32,
    ) -> Result<(), HephaestusError> {
        let sd = scratch
            .sparse_depth
            .as_ref()
            .ok_or_else(|| hephaestus_core_err("missing sparse_depth scratch"))?;
        let max_rows = l.batch;

        MetalRmsNormOps::default().rms_norm_into(
            dev,
            &sd.compact_h_buf,
            &layer.in_norm,
            &scratch.normed_buf,
            max_rows,
            l.d,
            l.eps,
        )?;
        let q_mat = layer.q_only.as_ref().ok_or_else(|| {
            hephaestus_core_err("missing q_only matrix for compacted Shared-KV loop")
        })?;
        let moh_buf = if let Some(ref moh) = layer.moh {
            let mbuf = scratch
                .moh_weights_buf
                .as_ref()
                .ok_or_else(|| hephaestus_core_err("missing moh_weights_buf"))?;
            encode_moh_router_into(dev, moh, &scratch.normed_buf, mbuf, max_rows, l.d)?;
            Some((moh, mbuf))
        } else {
            None
        };
        if let Some((_, mbuf)) = moh_buf {
            MetalRowIndexedDecodeOps::default().quant_matmul_head_masked_active_rows_into(
                dev,
                &scratch.normed_buf,
                &q_mat.q,
                &q_mat.sb,
                mbuf,
                active_count,
                &scratch.q_rot_buf,
                max_rows,
                l.q_dim,
                l.d,
                l.n_q,
                l.d_head,
                true,
                K::IS_Q8,
            )?;
        } else {
            MetalRowIndexedDecodeOps::default().quant_matmul_active_rows_into(
                dev,
                &scratch.normed_buf,
                &q_mat.q,
                &q_mat.sb,
                active_count,
                &scratch.q_rot_buf,
                max_rows,
                l.q_dim,
                l.d,
                K::IS_Q8,
            )?;
        }
        if cfg.qk_norm {
            MetalRmsNormOps::default().rms_norm_into(
                dev,
                &scratch.q_rot_buf,
                &layer.q_norm,
                &scratch.q_rot_buf,
                max_rows * l.n_q,
                l.d_head,
                l.eps,
            )?;
        }
        MetalRotaryEmbeddingOps::default().rope_into(
            dev,
            &scratch.q_rot_buf,
            cos_half,
            sin_half,
            &scratch.q_rot_buf,
            max_rows,
            l.n_q,
            1,
            l.d_head,
            pos_offset,
        )?;
        let (hw_buf, num_shared_kv, r_win, r_sink, head_masked) = match moh_buf {
            Some((moh, mbuf)) => (
                mbuf,
                moh.num_shared_kv_heads(),
                moh.config.routed_window_size,
                moh.config.routed_sink_tokens,
                true,
            ),
            None => (&sd.dummy_hw_buf, l.n_kv, None, 0, false),
        };
        let hm_cfg = HeadMaskedFlashDecodeConfig {
            base: FlashDecodeConfig {
                batch: max_rows,
                n_q: l.n_q,
                n_kv: l.n_kv,
                d_head: l.d_head,
                kv_stride,
                kv_len: kv_len_after,
                scale: l.scale,
                window_size: cfg.sliding_window,
                num_sink_tokens: cfg.num_sink_tokens,
            },
            num_shared_kv_heads: num_shared_kv,
            routed_window_size: r_win,
            routed_sink_tokens: r_sink,
        };
        MetalRowIndexedDecodeOps::default().flash_decode_row_indexed_into(
            dev,
            &scratch.q_rot_buf,
            k_cache,
            v_cache,
            hw_buf,
            row_ids,
            active_count,
            &scratch.attn_raw_buf,
            max_rows,
            hm_cfg,
            head_masked,
        )?;
        if let Some((_, mbuf)) = moh_buf {
            if l.d_head.is_multiple_of(64) {
                MetalRowIndexedDecodeOps::default().quant_matmul_head_masked_active_rows_into(
                    dev,
                    &scratch.attn_raw_buf,
                    &layer.o.q,
                    &layer.o.sb,
                    mbuf,
                    active_count,
                    &sd.compact_delta_buf,
                    max_rows,
                    l.d,
                    l.q_dim,
                    l.n_q,
                    l.d_head,
                    false,
                    K::IS_Q8,
                )?;
            } else {
                MetalRowIndexedDecodeOps::default().quant_matmul_active_rows_into(
                    dev,
                    &scratch.attn_raw_buf,
                    &layer.o.q,
                    &layer.o.sb,
                    active_count,
                    &sd.compact_delta_buf,
                    max_rows,
                    l.d,
                    l.q_dim,
                    K::IS_Q8,
                )?;
            }
        } else {
            MetalRowIndexedDecodeOps::default().quant_matmul_active_rows_into(
                dev,
                &scratch.attn_raw_buf,
                &layer.o.q,
                &layer.o.sb,
                active_count,
                &sd.compact_delta_buf,
                max_rows,
                l.d,
                l.q_dim,
                K::IS_Q8,
            )?;
        }
        MetalRmsNormOps::default().rms_norm_residual_into(
            dev,
            &sd.compact_h_buf,
            &sd.compact_delta_buf,
            &layer.post_norm,
            &sd.compact_h_buf,
            &scratch.normed_buf,
            max_rows,
            l.d,
            l.eps,
        )?;
        match &layer.ffn {
            QuantizedFfn::Dense(swiglu) => {
                let mlp_buf = scratch.mlp_buf_for(swiglu.inter)?;
                MetalRowIndexedDecodeOps::default().quant_gate_up_swiglu_active_rows_into(
                    dev,
                    &scratch.normed_buf,
                    &swiglu.gate.q,
                    &swiglu.gate.sb,
                    &swiglu.up.q,
                    &swiglu.up.sb,
                    active_count,
                    mlp_buf,
                    max_rows,
                    swiglu.inter,
                    l.d,
                    K::IS_Q8,
                )?;
                MetalRowIndexedDecodeOps::default().quant_matmul_active_rows_into(
                    dev,
                    mlp_buf,
                    &swiglu.down.q,
                    &swiglu.down.sb,
                    active_count,
                    &scratch.proj_buf,
                    max_rows,
                    l.d,
                    swiglu.inter,
                    K::IS_Q8,
                )?;
            }
            QuantizedFfn::Moe(moe) => {
                Self::encode_compacted_moe_into::<K>(dev, moe, scratch, l, active_count)?;
            }
        }
        MetalElementwiseOps::default().binary_update_inplace_into::<AddOp, 2>(
            dev,
            StridedView::new(&sd.compact_delta_buf, &l.md_2d),
            StridedView::new(&scratch.proj_buf, &l.md_2d),
        )?;
        if (residual_scale - 1.0).abs() >= 1e-6 {
            MetalElementwiseOps::default().scalar_into::<MulOp, 2>(
                dev,
                StridedView::new(&sd.compact_delta_buf, &l.md_2d),
                F16::from_f32(residual_scale),
                StridedView::new(&scratch.proj_buf, &l.md_2d),
            )?;
            MetalElementwiseOps::default().copy_strided_into::<2>(
                dev,
                StridedView::new(&scratch.proj_buf, &l.md_2d),
                StridedView::new(&sd.compact_delta_buf, &l.md_2d),
            )?;
        }
        Ok(())
    }

    fn encode_compacted_moe_into<K: QuantKernel>(
        dev: &MetalDevice,
        moe: &MetalMoeFfn,
        scratch: &Q4StepScratch,
        l: &StepLayouts,
        active_count: &MetalBuffer<u32>,
    ) -> Result<(), HephaestusError> {
        let max_rows = l.batch;
        let mut has_shared = false;
        for se in &moe.shared_experts {
            let mlp_buf = scratch.mlp_buf_for(se.inter)?;
            let out_buf = if !has_shared {
                &scratch.proj_buf
            } else {
                scratch
                    .moe_tmp_buf
                    .as_ref()
                    .ok_or_else(|| hephaestus_core_err("missing moe_tmp_buf"))?
            };
            MetalRowIndexedDecodeOps::default().quant_gate_up_swiglu_active_rows_into(
                dev,
                &scratch.normed_buf,
                &se.gate.q,
                &se.gate.sb,
                &se.up.q,
                &se.up.sb,
                active_count,
                mlp_buf,
                max_rows,
                se.inter,
                l.d,
                K::IS_Q8,
            )?;
            MetalRowIndexedDecodeOps::default().quant_matmul_active_rows_into(
                dev,
                mlp_buf,
                &se.down.q,
                &se.down.sb,
                active_count,
                out_buf,
                max_rows,
                l.d,
                se.inter,
                K::IS_Q8,
            )?;
            if has_shared {
                MetalElementwiseOps::default().binary_update_inplace_into::<AddOp, 2>(
                    dev,
                    StridedView::new(&scratch.proj_buf, &l.md_2d),
                    StridedView::new(out_buf, &l.md_2d),
                )?;
            }
            has_shared = true;
        }
        if let Some(ref packed) = moe.routed_experts {
            let top_k = moe.router.config.top_k;
            if top_k > 0 {
                let (moe_indices, moe_weights, moe_mlp) =
                    scratch.moe_buffers_for(top_k, packed.inter)?;
                encode_moe_router_into(
                    dev,
                    moe,
                    &scratch.normed_buf,
                    moe_indices,
                    moe_weights,
                    max_rows,
                    l.d,
                )?;
                MetalRowIndexedDecodeOps::default().quant_moe_gate_up_swiglu_active_rows_into(
                    dev,
                    &scratch.normed_buf,
                    moe_indices,
                    &packed.gate_q,
                    &packed.gate_sb,
                    &packed.up_q,
                    &packed.up_sb,
                    active_count,
                    moe_mlp,
                    max_rows,
                    packed.num_experts,
                    top_k,
                    packed.inter,
                    l.d,
                    K::IS_Q8,
                )?;
                MetalRowIndexedDecodeOps::default().quant_moe_down_reduce_active_rows_into(
                    dev,
                    moe_mlp,
                    moe_indices,
                    moe_weights,
                    &packed.down_q,
                    &packed.down_sb,
                    active_count,
                    &scratch.proj_buf,
                    max_rows,
                    packed.num_experts,
                    top_k,
                    l.d,
                    packed.inter,
                    has_shared,
                    K::IS_Q8,
                )?;
            }
        }
        Ok(())
    }
}
