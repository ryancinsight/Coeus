//! Zero-D2H indirect GPU 4D sparse decode pipeline (`SparseMoH + SparseMoE +
//! SparseMoL + SparseMoD`) executing an entire decode step inside a single
//! `MetalDevice::with_batch` submission without mid-step host readbacks
//! (note: Hephaestus splits batches transparently if `INDIRECT_SLOTS = 4096` is exceeded).

use super::kernels::{
    execute_layer_attention_pre_o_into, execute_layer_fused_into, execute_lm_head_into, StepLayouts,
};
use super::looped::LoopedQ4FusedMetalLm;
use super::workspace::{hephaestus_core_err, LogitMode, Q4Workspace};
use super::QuantKernel;
use coeus_metal::fused_q4::{
    AddOp, ComputeDevice, ElementwiseOps, EmbeddingOps, Layout, MetalBuffer, MetalDevice,
    MetalElementwiseOps, MetalEmbeddingOps, MetalRmsNormOps, MetalRowIndexedDecodeOps,
    MetalSparseDepthLoopOps, ModRouteConfig, MolHaltStepConfig, RmsNormOps, RowIndexedDecodeOps,
    SparseDepthLoopOps, StridedView,
};
use eunomia::F16;

impl LoopedQ4FusedMetalLm {
    pub(super) fn can_run_sparse_mol_mod(
        &self,
        batch: usize,
        seq_len: usize,
        allow_mol_early_exit: bool,
        _bidirectional_block: bool,
    ) -> bool {
        let shape_ok = seq_len == 1 || batch == 1;
        if !shape_ok
            || !allow_mol_early_exit
            || !self.config.shared_kv_across_loops
            || self.config.num_loops <= 1
        {
            return false;
        }
        // Require >= 9 storage buffers per shader stage for `mol_halt_step_into`.
        if self
            .device
            .wgpu_device()
            .limits()
            .max_storage_buffers_per_shader_stage
            < 9
        {
            return false;
        }
        // Match CPU / `looped_exec.rs` semantics: `exit_threshold == 1.0` runs unweighted full-depth.
        let use_mol = self.config.mol.enabled && self.config.mol.exit_threshold < 1.0;
        let use_mod = self.config.mod_cfg.enabled && self.config.mod_cfg.sparse_decode;
        if !(use_mod || (use_mol && self.config.mol.sparse_decode)) {
            return false;
        }
        // Only take the compacted delta fast-path when recurrent adapters have no LoRA,
        // prelude-injection gate, or per-channel norm-bias scale.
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

    /// Zero the device-resident per-loop continuation counter before a timed decode window.
    pub(super) fn reset_sparse_mol_loop_counts(&self, ws: &Q4Workspace) -> Result<(), String> {
        if let Some(sd) = ws.scratch_by_seq[1]
            .as_ref()
            .and_then(|s| s.sparse_depth.as_ref())
        {
            let zeros = vec![0_u32; self.config.num_loops.max(1)];
            self.device
                .write_buffer(&sd.mol_loop_counts_buf, &zeros)
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// Read back exact end-of-sequence `(avg_loops, exit_histogram)` from the device
    /// counter without any mid-step D2H sync during decoding.
    pub(super) fn read_sparse_mol_loop_stats(
        &self,
        ws: &Q4Workspace,
        decode_steps: usize,
        batch: usize,
    ) -> Result<Option<(f64, Vec<usize>)>, String> {
        let num_loops = self.config.num_loops;
        if decode_steps == 0
            || batch == 0
            || num_loops <= 1
            || !self.can_run_sparse_mol_mod(batch, 1, true, false)
            || !self.config.mol.enabled
            || self.config.mol.exit_threshold >= 1.0
        {
            return Ok(None);
        }
        let Some(sd) = ws.scratch_by_seq[1]
            .as_ref()
            .and_then(|s| s.sparse_depth.as_ref())
        else {
            return Ok(None);
        };
        let mut counts = vec![0_u32; num_loops];
        self.device
            .download(&sd.mol_loop_counts_buf, &mut counts)
            .map_err(|e| e.to_string())?;
        let total_token_steps = decode_steps * batch;
        let cont: Vec<usize> = counts[..num_loops - 1]
            .iter()
            .map(|&v| v as usize)
            .collect();
        let extra_loops: usize = cont.iter().sum();
        let avg_loops = ((total_token_steps + extra_loops) as f64) / (total_token_steps as f64);
        let mut hist = vec![0_usize; num_loops];
        hist[0] = total_token_steps.saturating_sub(cont[0]);
        for r in 1..(num_loops - 1) {
            hist[r] = cont[r - 1].saturating_sub(cont[r]);
        }
        hist[num_loops - 1] = cont[num_loops - 2];
        Ok(Some((avg_loops, hist)))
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
        bidirectional_block: bool,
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
        let m_rows = l.m;

        let use_mol = self.config.mol.enabled && self.config.mol.exit_threshold < 1.0;
        let use_mod = self.config.mod_cfg.enabled && self.config.mod_cfg.sparse_decode;

        self.device
            .with_batch(|dev| {
                <MetalSparseDepthLoopOps as SparseDepthLoopOps<MetalDevice, F16>>::init_mol_state_into(
                    &MetalSparseDepthLoopOps::default(),
                    dev,
                    &sd.mol_remain_buf,
                    &sd.mol_cum_halt_buf,
                    &sd.mol_active_mask_buf,
                    &sd.mol_active_rows_buf,
                    &sd.mol_active_count_buf,
                    m_rows,
                )?;
                MetalEmbeddingOps::default().gather_into_unchecked(
                    dev,
                    &self.embed_tokens,
                    l.vocab,
                    l.d,
                    &scratch.token_ids,
                    &scratch.h_buf,
                )?;
                let mut normed_ready = false;
                for (i, layer) in self.prelude.iter().enumerate() {
                    let next_norm = if i + 1 < self.prelude.len() {
                        Some(&self.prelude[i + 1].in_norm)
                    } else if let Some(cl) = self.core.first() {
                        self.loop_adapters[0][0]
                            .is_identity
                            .then_some(&cl.in_norm)
                    } else if !use_mol {
                        self.coda.first().map(|cl| &cl.in_norm)
                    } else {
                        None
                    };
                    if let Some(nn) = next_norm {
                        if !normed_ready {
                            MetalRmsNormOps::default().rms_norm_into(
                                dev,
                                &scratch.h_buf,
                                &layer.in_norm,
                                &scratch.normed_buf,
                                l.m,
                                l.d,
                                l.eps,
                            )?;
                            normed_ready = true;
                        }
                        execute_layer_fused_into::<K>(
                            dev,
                            &self.config.base,
                            layer,
                            nn,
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
                            bidirectional_block,
                        )?;
                    } else {
                        Self::run_block_in_batch_normed::<K>(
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
                            normed_ready,
                            bidirectional_block,
                        )?;
                        normed_ready = false;
                    }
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
                    let ad = &self.loop_adapters[0][b];
                    let next_norm = if ad.is_identity && b + 1 < self.core.len() {
                        self.loop_adapters[0][b + 1]
                            .is_identity
                            .then_some(&self.core[b + 1].in_norm)
                    } else {
                        None
                    };
                    if let Some(nn) = next_norm {
                        if !normed_ready {
                            MetalRmsNormOps::default().rms_norm_into(
                                dev,
                                &scratch.h_buf,
                                &layer.in_norm,
                                &scratch.normed_buf,
                                l.m,
                                l.d,
                                l.eps,
                            )?;
                            normed_ready = true;
                        }
                        execute_layer_fused_into::<K>(
                            dev,
                            &self.config.base,
                            layer,
                            nn,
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
                            bidirectional_block,
                        )?;
                    } else {
                        Self::run_block_in_batch_normed::<K>(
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
                            Some(ad),
                            normed_ready,
                            bidirectional_block,
                        )?;
                        normed_ready = false;
                    }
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
                            rows: m_rows,
                            hidden: l.d,
                            is_last_loop: false,
                            hard_exit: true,
                            allow_exit: 1 >= self.config.mol.min_loops,
                            is_first_accum: true,
                            exit_threshold: self.config.mol.exit_threshold as f32,
                            norm_eps: l.eps,
                            has_pre_norm: true,
                            norm_feature_weight: 0.0,
                        },
                    )?;
                    let src_1d = Layout::try_new([1], [1], 0)
                        .map_err(|e| hephaestus_core_err(&e.to_string()))?;
                    let dst_1d = Layout::try_new([1], [1], 0)
                        .map_err(|e| hephaestus_core_err(&e.to_string()))?;
                    MetalElementwiseOps::default().binary_update_inplace_into::<AddOp, 1>(
                        dev,
                        StridedView::new(&sd.mol_loop_counts_buf, &dst_1d),
                        StridedView::new(&sd.mol_active_count_buf, &src_1d),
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
                                    batch: l.batch,
                                    seq_len: l.seq_len,
                                    hidden: l.d,
                                    capacity: m_rows,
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

                        if seq_len == 1 {
                            MetalSparseDepthLoopOps::default().gather_rows_into(
                                dev,
                                &scratch.h_buf,
                                row_ids,
                                active_count,
                                &sd.compact_h_buf,
                                m_rows,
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
                            )?;

                            MetalSparseDepthLoopOps::default()
                                .scatter_add_weighted_scaled_rows_into(
                                    dev,
                                    &sd.compact_delta_buf,
                                    row_ids,
                                    row_weights,
                                    active_count,
                                    &scratch.h_buf,
                                    m_rows,
                                    l.d,
                                    ad.residual_scale,
                                )?;
                        } else {
                            // Multi-query block (`batch == 1, seq_len = K`): compute Shared-KV
                            // attention (causal or intra-block bidirectional), then compact active
                            // (MoL & MoD) rows for `o_proj + FFN` (91% of Loop-1 weight bandwidth,
                            // zero extra GPU buffers, zero D2H).
                            MetalRmsNormOps::default().rms_norm_into(
                                dev,
                                &scratch.h_buf,
                                &layer.in_norm,
                                &scratch.normed_buf,
                                m_rows,
                                l.d,
                                l.eps,
                            )?;
                            let _ = execute_layer_attention_pre_o_into::<K>(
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
                                true,
                                bidirectional_block,
                            )?;
                            let attn_for_o =
                                scratch.attn_merged_buf.as_ref().ok_or_else(|| {
                                    hephaestus_core_err(
                                        "missing attn_merged_buf for seq_len > 1 sparse loop",
                                    )
                                })?;
                            MetalSparseDepthLoopOps::default().gather_rows_into(
                                dev,
                                attn_for_o,
                                row_ids,
                                active_count,
                                &scratch.attn_raw_buf,
                                m_rows,
                                l.q_dim,
                            )?;
                            MetalRowIndexedDecodeOps::default().quant_matmul_active_rows_into(
                                dev,
                                &scratch.attn_raw_buf,
                                &layer.o.q,
                                &layer.o.sb,
                                active_count,
                                &sd.compact_delta_buf,
                                m_rows,
                                l.d,
                                l.q_dim,
                                K::RESIDUAL_IS_Q8,
                            )?;
                            MetalSparseDepthLoopOps::default().gather_rows_into(
                                dev,
                                &scratch.h_buf,
                                row_ids,
                                active_count,
                                &sd.compact_h_buf,
                                m_rows,
                                l.d,
                            )?;
                            MetalRmsNormOps::default().rms_norm_residual_into(
                                dev,
                                &sd.compact_h_buf,
                                &sd.compact_delta_buf,
                                &layer.post_norm,
                                &sd.compact_h_buf,
                                &scratch.normed_buf,
                                m_rows,
                                l.d,
                                l.eps,
                            )?;
                            Self::encode_compacted_ffn_into::<K>(
                                dev,
                                &layer.ffn,
                                scratch,
                                l,
                                active_count,
                            )?;
                            MetalElementwiseOps::default().binary_update_inplace_into::<AddOp, 2>(
                                dev,
                                StridedView::new(&sd.compact_delta_buf, &l.md_2d),
                                StridedView::new(&scratch.proj_buf, &l.md_2d),
                            )?;
                            MetalSparseDepthLoopOps::default()
                                .scatter_add_weighted_scaled_rows_into(
                                    dev,
                                    &sd.compact_delta_buf,
                                    row_ids,
                                    row_weights,
                                    active_count,
                                    &scratch.h_buf,
                                    m_rows,
                                    l.d,
                                    ad.residual_scale,
                                )?;
                        }
                    }
                    if use_mol {
                        let mol_weighted = scratch
                            .mol_weighted_buf
                            .as_ref()
                            .ok_or_else(|| hephaestus_core_err("missing mol_weighted_buf"))?;
                        let gate_idx = if r + 1 == num_loops { 0 } else { r };
                        let gate = self
                            .mol_gates_gpu
                            .get(gate_idx)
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
                                rows: m_rows,
                                hidden: l.d,
                                is_last_loop: r + 1 == num_loops,
                                hard_exit: true,
                                allow_exit: r + 1 >= self.config.mol.min_loops,
                                is_first_accum: false,
                                exit_threshold: self.config.mol.exit_threshold as f32,
                                norm_eps: l.eps,
                                has_pre_norm: true,
                                norm_feature_weight: 0.0,
                            },
                        )?;
                        if r + 1 < num_loops {
                            let src_1d = Layout::try_new([1], [1], 0)
                                .map_err(|e| hephaestus_core_err(&e.to_string()))?;
                            let dst_1d = Layout::try_new([1], [1], r)
                                .map_err(|e| hephaestus_core_err(&e.to_string()))?;
                            MetalElementwiseOps::default().binary_update_inplace_into::<AddOp, 1>(
                                dev,
                                StridedView::new(&sd.mol_loop_counts_buf, &dst_1d),
                                StridedView::new(&sd.mol_active_count_buf, &src_1d),
                            )?;
                        }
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

                let mut coda_normed_ready = self.core.is_empty() && normed_ready && !use_mol;
                for (i, layer) in self.coda.iter().enumerate() {
                    let next_norm = if i + 1 < self.coda.len() {
                        &self.coda[i + 1].in_norm
                    } else {
                        &self.final_norm
                    };
                    if !coda_normed_ready {
                        MetalRmsNormOps::default().rms_norm_into(
                            dev,
                            &scratch.h_buf,
                            &layer.in_norm,
                            &scratch.normed_buf,
                            l.m,
                            l.d,
                            l.eps,
                        )?;
                        coda_normed_ready = true;
                    }
                    execute_layer_fused_into::<K>(
                        dev,
                        &self.config.base,
                        layer,
                        next_norm,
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
                        bidirectional_block,
                    )?;
                }
                if !coda_normed_ready {
                    MetalRmsNormOps::default().rms_norm_into(
                        dev,
                        &scratch.h_buf,
                        &self.final_norm,
                        &scratch.normed_buf,
                        l.m,
                        l.d,
                        l.eps,
                    )?;
                }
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::CausalLmConfig;
    use crate::looped::{LoopedCausalLm, LoopedConfig, ModConfig, MolConfig};
    use crate::q4_decode::QuantScheme;
    use coeus_core::MoiraiBackend;
    use coeus_nn::{MixtureOfHeadsConfig, MoeUpcycleStrategy};

    #[test]
    fn non_unit_moh_with_mlp_router_uses_sparse_mol_mod() {
        let mut base = CausalLmConfig::tiny_scratch(259);
        base.hidden_size = 128;
        base.intermediate_size = 256;
        base.num_hidden_layers = 3;
        base.num_attention_heads = 4;
        base.num_key_value_heads = 4;
        base.head_dim = 32;
        base.tie_word_embeddings = true;
        let mut moh = MixtureOfHeadsConfig::kv_grouped(4, 1, 2);
        moh.routed_weight_scale = 0.75;
        moh.shared_weight_scale = 1.25;
        moh.router.mlp_hidden = Some(32);
        moh.router.use_bias = true;
        let cfg = LoopedConfig {
            base,
            prelude_layers: 1,
            core_blocks: 1,
            num_loops: 2,
            coda_layers: 1,
            shared_kv_across_loops: true,
            use_prelude_injection: false,
            log_length_scale_alpha: 0.05,
            rope_table_cap: 256,
            mol: MolConfig {
                enabled: true,
                target_avg_loops: 1.5,
                budget_loss_weight: 0.05,
                exit_threshold: 0.85,
                min_loops: 1,
                sparse_decode: true,
            },
            mod_cfg: ModConfig {
                enabled: true,
                capacity_ratio: 0.5,
                min_seq_len: 8,
                aux_loss_weight: 0.02,
                decode_threshold: 0.5,
                causal_predictor_weight: 0.1,
                sparse_decode: true,
            },
            moh: Some(moh),
            moe: None,
            moe_upcycle: MoeUpcycleStrategy::ReZeroShared,
        };
        let cpu = LoopedCausalLm::<f32, MoiraiBackend>::new(cfg, 0, 831)
            .expect("build looped test model");
        let qm = LoopedQ4FusedMetalLm::from_looped_causal_lm_with_scheme(
            &cpu,
            QuantScheme::Q8Group64,
            false,
        )
        .expect("convert looped test model to Q8 Metal");
        assert!(
            qm.can_run_sparse_mol_mod(1, 1, true, false),
            "hephaestus-wgpu 0.50.0 scales active heads by hw; non-unit MoH + MLP router must use zero-D2H path"
        );
    }

    #[test]
    fn post_distill_step_preserves_sparse_mol_mod_with_frozen_incompatible_adapters() {
        use crate::distill::HybridDistillationConfig;
        use crate::looped::{LoopedDistillSample, LoopedDistillTrainer};
        use coeus_autograd::DivergenceKind;

        let mut base = CausalLmConfig::tiny_scratch(259);
        base.hidden_size = 64;
        base.intermediate_size = 128;
        base.num_hidden_layers = 2;
        base.num_attention_heads = 4;
        base.num_key_value_heads = 2;
        base.head_dim = 16;
        base.tie_word_embeddings = true;
        let cfg = LoopedConfig {
            base,
            prelude_layers: 1,
            core_blocks: 1,
            num_loops: 2,
            coda_layers: 0,
            shared_kv_across_loops: true,
            use_prelude_injection: true,
            log_length_scale_alpha: 0.0,
            rope_table_cap: 128,
            mol: MolConfig {
                enabled: true,
                target_avg_loops: 1.4,
                budget_loss_weight: 0.05,
                exit_threshold: 0.80,
                min_loops: 1,
                sparse_decode: true,
            },
            mod_cfg: ModConfig::default(),
            moh: None,
            moe: None,
            moe_upcycle: MoeUpcycleStrategy::ReZeroShared,
        };
        let mut model =
            LoopedCausalLm::<f32, MoiraiBackend>::new(cfg, 0, 913).expect("build model");
        model
            .freeze_sparse_incompatible_adapters()
            .expect("freeze sparse-incompatible adapters");
        let loss_cfg = HybridDistillationConfig {
            ce_weight: 1.0,
            kd_weight: 0.0,
            anchor_kl_weight: 0.0,
            temperature: 2.0,
            divergence: DivergenceKind::ForwardKl,
            ..HybridDistillationConfig::default()
        };
        let mut trainer = LoopedDistillTrainer::new_with_projectors(
            &model, 1e-2, 0.0, 1.0, 1, 1, loss_cfg, 0.0, None,
        )
        .expect("build trainer");
        let sample = LoopedDistillSample {
            input_ids: vec![1, 2, 3, 4],
            target_ids: vec![2, 3, 4, 5],
            assistant_mask: vec![true, true, true, true],
            teacher_top_ids: None,
            teacher_top_logprobs: None,
            top_k: 0,
            anchor_top_ids: None,
            anchor_top_logprobs: None,
            anchor_top_k: 0,
        };
        trainer
            .train_step(&mut model, &sample, None, None, None)
            .expect("run train_step");
        let qm = LoopedQ4FusedMetalLm::from_looped_causal_lm_with_scheme(
            &model,
            QuantScheme::Q8Group64,
            false,
        )
        .expect("convert post-distill model to Q8 Metal");
        assert!(
            qm.can_run_sparse_mol_mod(1, 1, true, false),
            "post-distill model with frozen prelude_gate/norm_bias_scale and lora_rank=0 must stay on zero-D2H path"
        );
        let has_non_unit_rs = qm
            .loop_adapters
            .iter()
            .skip(1)
            .flatten()
            .any(|ad| (ad.residual_scale - 1.0).abs() >= 1e-6);
        assert!(
            has_non_unit_rs,
            "expected at least one recurrent adapter with non-unit residual_scale after train_step"
        );
        // Also execute live Metal decode with non-unit residual_scale (regression for aliasing bug).
        if coeus_metal::metal_supports_f16().unwrap_or(false) {
            let gen_cfg = crate::generate::GenerationConfig {
                max_new_tokens: 2,
                temperature: 0.0,
                top_p: 1.0,
                ..crate::generate::GenerationConfig::default()
            };
            let out = qm
                .generate_with_metrics(&[1, 2, 3], &gen_cfg)
                .expect("zero-D2H decode with non-unit residual_scale must not alias");
            assert_eq!(out.generation.tokens.len(), 2);
        }
    }
}
