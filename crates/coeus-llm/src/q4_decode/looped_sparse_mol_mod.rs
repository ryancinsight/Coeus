//! Zero-D2H indirect GPU 4D sparse decode pipeline (`SparseMoH + SparseMoE +
//! SparseMoL + SparseMoD`) executing an entire decode step inside ONE
//! `MetalDevice::with_batch` submission without any mid-step host readbacks.

use super::kernels::{encode_moh_router_into, execute_lm_head_into, StepLayouts};
use super::looped::LoopedQ4FusedMetalLm;
use super::weights::{MetalMoeFfn, Q4Layer, QuantizedFfn};
use super::workspace::{hephaestus_core_err, LogitMode, Q4StepScratch, Q4Workspace};
use super::QuantKernel;
use coeus_metal::fused_q4::{
    AddOp, ComputeDevice, ElementwiseOps, EmbeddingOps, FlashDecodeConfig,
    HeadMaskedFlashDecodeConfig, HephaestusError, MetalBuffer, MetalDevice, MetalElementwiseOps,
    MetalEmbeddingOps, MetalRmsNormOps, MetalRotaryEmbeddingOps, MetalRowIndexedDecodeOps,
    MetalSparseDepthLoopOps, MetalSparseRouterMlpOps, MetalSparseRouterOps, ModRouteConfig,
    MolHaltStepConfig, MulOp, RmsNormOps, RotaryEmbeddingOps, RowIndexedDecodeOps,
    SparseDepthLoopOps, SparseRouterMlpOps, SparseRouterOps, StridedView,
};
use eunomia::F16;

impl LoopedQ4FusedMetalLm {
    pub(super) fn can_run_sparse_mol_mod(&self, seq_len: usize, allow_mol_early_exit: bool) -> bool {
        if seq_len != 1
            || !allow_mol_early_exit
            || !self.config.shared_kv_across_loops
            || self.config.num_loops <= 1
        {
            return false;
        }
        let want_sparse = self.config.mol.sparse_decode || self.config.mod_cfg.sparse_decode;
        if !want_sparse {
            return false;
        }
        // Only take the compacted delta fast-path when recurrent adapters have no LoRA,
        // prelude-injection gate, or per-channel norm-bias scale (otherwise fall back to
        // `run_general_pipeline` so no adapter terms are ever silently skipped).
        for row in self.loop_adapters.iter().skip(1) {
            for ad in row {
                if ad.prelude_gate.abs() >= 1e-7
                    || ad.loop_lora.is_some()
                    || ad.norm_bias_scale.is_some()
                {
                    return false;
                }
            }
        }
        true
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(super) fn run_sparse_mol_mod_single_batch<K: QuantKernel>(
        &self,
        ws: &Q4Workspace,
        seq_len: usize,
        l: &StepLayouts,
        cos_half: &MetalBuffer<F16>,
        sin_half: &MetalBuffer<F16>,
        rope_pos_offset: usize,
        kv_stride: usize,
        kv_write_offset: usize,
        kv_len_after: usize,
        mode: &LogitMode,
    ) -> Result<usize, String> {
        let scratch = ws.scratch_by_seq[seq_len]
            .as_ref()
            .ok_or_else(|| "LoopedQ4 scratch missing".to_owned())?;
        let sd = scratch
            .sparse_depth
            .as_ref()
            .ok_or_else(|| "LoopedQ4 SparseDepthScratch missing".to_owned())?;

        let num_loops = self.config.num_loops;
        let core_base = self.prelude.len();
        let coda_base = self.prelude.len() + self.core.len();
        let batch = l.batch;

        // Upload initial device-side MoL state before opening the single command batch.
        let init_remain = vec![1.0_f32; batch];
        let init_cum = vec![0.0_f32; batch];
        let init_mask = vec![1_u32; batch];
        let init_rows: Vec<u32> = (0..batch as u32).collect();
        let init_count = [batch as u32, 1, 1, 0];
        self.device
            .write_buffer(&sd.mol_remain_buf, &init_remain)
            .map_err(|e| e.to_string())?;
        self.device
            .write_buffer(&sd.mol_cum_halt_buf, &init_cum)
            .map_err(|e| e.to_string())?;
        self.device
            .write_buffer(&sd.mol_active_mask_buf, &init_mask)
            .map_err(|e| e.to_string())?;
        self.device
            .write_buffer(&sd.mol_active_rows_buf, &init_rows)
            .map_err(|e| e.to_string())?;
        self.device
            .write_buffer(&sd.mol_active_count_buf, &init_count)
            .map_err(|e| e.to_string())?;

        let use_mol = self.config.mol.enabled;
        let use_mod = self.config.mod_cfg.enabled && self.config.mod_cfg.sparse_decode;
        let hard_exit = self.config.mol.exit_threshold < 1.0;

        self.device
            .with_batch(|dev| {
                MetalEmbeddingOps::default().gather_into_unchecked(
                    dev,
                    &self.embed_tokens,
                    l.vocab,
                    l.d,
                    &scratch.token_ids,
                    &scratch.h_buf,
                )?;
                for (i, layer) in self.prelude.iter().enumerate() {
                    Self::run_block_in_batch::<K>(
                        dev,
                        &self.config.base,
                        layer,
                        cos_half,
                        sin_half,
                        &ws.k_caches[i],
                        &ws.v_caches[i],
                        scratch,
                        l,
                        rope_pos_offset,
                        kv_stride,
                        kv_write_offset,
                        kv_len_after,
                        false,
                        None,
                    )?;
                }
                if self.config.use_prelude_injection {
                    if let Some(ref pctx) = scratch.prelude_ctx_buf {
                        MetalElementwiseOps::default().copy_strided_into::<2>(
                            dev,
                            StridedView::new(&scratch.h_buf, &l.md_2d),
                            StridedView::new(pctx, &l.md_2d),
                        )?;
                    }
                }

                // Loop 0: full-batch core pass so Shared-KV holds 100% of tokens with zero holes.
                for (b, layer) in self.core.iter().enumerate() {
                    Self::run_block_in_batch::<K>(
                        dev,
                        &self.config.base,
                        layer,
                        cos_half,
                        sin_half,
                        &ws.k_caches[core_base + b],
                        &ws.v_caches[core_base + b],
                        scratch,
                        l,
                        rope_pos_offset,
                        kv_stride,
                        kv_write_offset,
                        kv_len_after,
                        false,
                        Some(&self.loop_adapters[0][b]),
                    )?;
                }
                if use_mol {
                    let mol_weighted = scratch
                        .mol_weighted_buf
                        .as_ref()
                        .ok_or_else(|| hephaestus_core_err("missing mol_weighted_buf"))?;
                    let gate0 = self
                        .mol_gates_gpu
                        .first()
                        .ok_or_else(|| hephaestus_core_err("missing mol_gates_gpu[0]"))?;
                    MetalSparseDepthLoopOps::default().mol_halt_step_into(
                        dev,
                        &scratch.h_buf,
                        &self.final_norm,
                        &gate0.weight,
                        gate0.bias,
                        &sd.mol_remain_buf,
                        &sd.mol_cum_halt_buf,
                        &sd.mol_active_mask_buf,
                        mol_weighted,
                        &sd.mol_active_rows_buf,
                        &sd.mol_active_count_buf,
                        MolHaltStepConfig {
                            rows: batch,
                            hidden: l.d,
                            is_last_loop: false,
                            hard_exit,
                            allow_exit: 1 >= self.config.mol.min_loops,
                            is_first_accum: true,
                            exit_threshold: self.config.mol.exit_threshold as f32,
                            norm_eps: l.eps,
                            has_pre_norm: true,
                            norm_feature_weight: 0.0,
                        },
                    )?;
                }

                // Loops 1..num_loops: zero-D2H compacted active-row execution.
                for r in 1..num_loops {
                    for (b, layer) in self.core.iter().enumerate() {
                        let ad = &self.loop_adapters[r][b];
                        if ad.is_noop {
                            continue;
                        }
                        let (row_ids, row_weights, active_count) = if use_mod {
                            let mr = self
                                .mod_routers_gpu
                                .get(b)
                                .ok_or_else(|| hephaestus_core_err("missing mod_routers_gpu"))?;
                            MetalSparseDepthLoopOps::default().mod_route_tokens_into(
                                dev,
                                &scratch.h_buf,
                                &sd.dummy_norm_buf,
                                &mr.weight,
                                mr.bias,
                                &sd.mol_active_mask_buf,
                                &sd.mod_selected_rows_buf,
                                &sd.mod_selected_weights_buf,
                                &sd.mod_active_count_buf,
                                ModRouteConfig {
                                    batch,
                                    seq_len: 1,
                                    hidden: l.d,
                                    capacity: 1,
                                    threshold: self.config.mod_cfg.decode_threshold as f32,
                                    use_threshold: true,
                                    has_parent_active: use_mol,
                                    norm_eps: l.eps,
                                    has_pre_norm: false,
                                    norm_feature_weight: 0.0,
                                },
                            )?;
                            (
                                &sd.mod_selected_rows_buf,
                                &sd.mod_selected_weights_buf,
                                &sd.mod_active_count_buf,
                            )
                        } else {
                            (
                                &sd.mol_active_rows_buf,
                                &sd.ones_weights_buf,
                                &sd.mol_active_count_buf,
                            )
                        };

                        MetalSparseDepthLoopOps::default().gather_rows_into(
                            dev,
                            &scratch.h_buf,
                            row_ids,
                            active_count,
                            &sd.compact_h_buf,
                            batch,
                            l.d,
                        )?;

                        Self::run_compacted_core_block::<K>(
                            dev,
                            &self.config.base,
                            layer,
                            cos_half,
                            sin_half,
                            &ws.k_caches[core_base + b],
                            &ws.v_caches[core_base + b],
                            scratch,
                            l,
                            rope_pos_offset,
                            kv_stride,
                            kv_len_after,
                            row_ids,
                            active_count,
                            ad.residual_scale,
                        )?;

                        MetalSparseDepthLoopOps::default().scatter_add_weighted_rows_into(
                            dev,
                            &sd.compact_delta_buf,
                            row_ids,
                            row_weights,
                            active_count,
                            &scratch.h_buf,
                            batch,
                            l.d,
                        )?;
                    }
                    if use_mol {
                        let mol_weighted = scratch
                            .mol_weighted_buf
                            .as_ref()
                            .ok_or_else(|| hephaestus_core_err("missing mol_weighted_buf"))?;
                        let gate = self
                            .mol_gates_gpu
                            .get(r)
                            .ok_or_else(|| hephaestus_core_err("missing mol_gates_gpu"))?;
                        MetalSparseDepthLoopOps::default().mol_halt_step_into(
                            dev,
                            &scratch.h_buf,
                            &self.final_norm,
                            &gate.weight,
                            gate.bias,
                            &sd.mol_remain_buf,
                            &sd.mol_cum_halt_buf,
                            &sd.mol_active_mask_buf,
                            mol_weighted,
                            &sd.mol_active_rows_buf,
                            &sd.mol_active_count_buf,
                            MolHaltStepConfig {
                                rows: batch,
                                hidden: l.d,
                                is_last_loop: r + 1 == num_loops,
                                hard_exit,
                                allow_exit: r + 1 >= self.config.mol.min_loops,
                                is_first_accum: false,
                                exit_threshold: self.config.mol.exit_threshold as f32,
                                norm_eps: l.eps,
                                has_pre_norm: true,
                                norm_feature_weight: 0.0,
                            },
                        )?;
                    }
                }

                if use_mol {
                    let mol_weighted = scratch
                        .mol_weighted_buf
                        .as_ref()
                        .ok_or_else(|| hephaestus_core_err("missing mol_weighted_buf"))?;
                    MetalElementwiseOps::default().copy_strided_into::<2>(
                        dev,
                        StridedView::new(mol_weighted, &l.md_2d),
                        StridedView::new(&scratch.h_buf, &l.md_2d),
                    )?;
                }

                for (i, layer) in self.coda.iter().enumerate() {
                    Self::run_block_in_batch::<K>(
                        dev,
                        &self.config.base,
                        layer,
                        cos_half,
                        sin_half,
                        &ws.k_caches[coda_base + i],
                        &ws.v_caches[coda_base + i],
                        scratch,
                        l,
                        rope_pos_offset,
                        kv_stride,
                        kv_write_offset,
                        kv_len_after,
                        false,
                        None,
                    )?;
                }
                MetalRmsNormOps::default().rms_norm_into(
                    dev,
                    &scratch.h_buf,
                    &self.final_norm,
                    &scratch.normed_buf,
                    l.m,
                    l.d,
                    l.eps,
                )?;
                execute_lm_head_into::<K>(
                    dev,
                    &self.embed_tokens,
                    &self.lm_head,
                    scratch,
                    &ws.last_normed_buf,
                    &ws.last_logits_buf,
                    &ws.last_argmax_buf,
                    l,
                    mode,
                )
            })
            .map_err(|e| e.to_string())?;
        Ok(num_loops)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_compacted_core_block<K: QuantKernel>(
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
                if let Some(mlp_cfg) = moe.router.router_mlp_cfg(max_rows, l.d, moe.routed_scale) {
                    MetalSparseRouterMlpOps::default().sparse_router_mlp_topk_into(
                        dev,
                        &scratch.normed_buf,
                        &moe.router.pre_norm_buf,
                        &moe.router.mlp_w1,
                        &moe.router.mlp_b1,
                        &moe.router.gate_w,
                        &moe.router.gate_b,
                        &moe.router.load_balance_bias,
                        moe_indices,
                        moe_weights,
                        mlp_cfg,
                    )?;
                } else {
                    MetalSparseRouterOps::default().sparse_router_topk_into(
                        dev,
                        &scratch.normed_buf,
                        &moe.router.pre_norm_buf,
                        &moe.router.gate_w,
                        &moe.router.load_balance_bias,
                        moe_indices,
                        moe_weights,
                        moe.router.router_cfg(max_rows, l.d, moe.routed_scale),
                    )?;
                }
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
