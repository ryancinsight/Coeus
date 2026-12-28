use super::kernels::{
    download_step_output, encode_moe_ffn_sparse_into, execute_layer_attention_into,
    execute_layer_fused_into, execute_lm_head_into, execute_quantized_swiglu_into, StepLayouts,
};
use super::looped::LoopedQ4FusedMetalLm;
use super::looped_adapter::MetalLoopAdapter;
use super::weights::{Q4Layer, QuantizedFfn};
use super::workspace::{hephaestus_core_err, LogitMode, Q4StepScratch, Q4Workspace, StepOutput};
use super::QuantKernel;
use coeus_metal::fused_q4::{
    AddOp, ComputeDevice, ElementwiseOps, EmbeddingOps, HephaestusError, MetalBuffer, MetalDevice,
    MetalElementwiseOps, MetalEmbeddingOps, MetalRmsNormOps, RmsNormOps, StridedView,
    FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q,
};
use coeus_nn::log_length_attention_scale;
use eunomia::F16;

impl LoopedQ4FusedMetalLm {
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(super) fn forward_chunk_mono<K: QuantKernel>(
        &self,
        ws: &mut Q4Workspace,
        tokens: &[u32],
        seq_len: usize,
        pos_offset: usize,
        kv_write_offset: usize,
        kv_len_after: usize,
        mode: LogitMode,
        allow_mol_early_exit: bool,
        bidirectional_block: bool,
    ) -> Result<(StepOutput, usize), String> {
        let batch = ws.batch;
        let m = batch * seq_len;
        if tokens.len() != m {
            return Err(format!(
                "LoopedQ4 forward_chunk token length mismatch: expected {m}, got {}",
                tokens.len()
            ));
        }
        if seq_len == 0 || seq_len > FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q {
            return Err(format!(
                "LoopedQ4 forward_chunk seq_len ({seq_len}) must be in 1..={FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q}"
            ));
        }
        if pos_offset + seq_len > self.max_supported_pos() {
            return Err(format!(
                "LoopedQ4 pos_offset + seq_len ({}) exceeds max_position_embeddings ({})",
                pos_offset + seq_len,
                self.max_supported_pos()
            ));
        }

        let scale_mult = log_length_attention_scale(
            kv_len_after,
            self.config.rope_table_cap,
            self.config.log_length_scale_alpha,
        );
        let l = StepLayouts::new(&self.config.base, batch, seq_len, scale_mult, &mode)?;
        let kv_stride = ws.kv_stride;
        let need_full_logits = matches!(
            mode,
            LogitMode::AllTokensGreedy | LogitMode::AllTokensLogits
        );
        let use_mol_hard = self.config.mol.enabled
            && allow_mol_early_exit
            && !bidirectional_block
            && (seq_len == 1 || batch == 1)
            && self.config.mol.exit_threshold < 1.0
            && self.config.num_loops > 1
            && self.config.shared_kv_across_loops;
        let use_mol_soft = self.config.mol.enabled
            && !use_mol_hard
            && self.config.num_loops > 1
            && (!allow_mol_early_exit
                || bidirectional_block
                || (!self.config.shared_kv_across_loops && self.config.mol.exit_threshold < 1.0));
        let use_sparse_mol_mod =
            self.can_run_sparse_mol_mod(batch, seq_len, allow_mol_early_exit, bidirectional_block);
        let need_mol_host = !use_sparse_mol_mod && (use_mol_hard || use_mol_soft);

        let scratch = match ws.scratch_by_seq[seq_len] {
            Some(ref mut s) => {
                if need_full_logits {
                    s.ensure_full_logits(self.device, m, l.vocab)?;
                }
                if use_sparse_mol_mod {
                    s.ensure_sparse_depth(self.device, m, l.d, self.config.num_loops.max(1))?;
                }
                if need_mol_host && self.extra_scratch_base.need_mol_weighted {
                    s.ensure_mol_row_weights(self.device, m)?;
                }
                s
            }
            ref mut slot => {
                let mut extra = self.extra_scratch_base.clone();
                extra.need_mol_row_weights = need_mol_host && extra.need_mol_weighted;
                extra.need_sparse_mol_mod = use_sparse_mol_mod;
                *slot = Some(Q4StepScratch::allocate(
                    self.device,
                    batch,
                    seq_len,
                    l.d,
                    l.qkv_dim,
                    l.q_dim,
                    l.n_q,
                    self.max_inter,
                    l.vocab,
                    need_full_logits,
                    extra,
                )?);
                slot.as_mut()
                    .ok_or_else(|| "LoopedQ4 scratch allocation invariant violated".to_owned())?
            }
        };

        self.device
            .write_buffer(&scratch.token_ids, tokens)
            .map_err(|e| e.to_string())?;

        let (cos_half, sin_half, rope_pos_offset) =
            self.resolve_rope_tables(ws, pos_offset, seq_len)?;

        let executed_loops = if use_sparse_mol_mod {
            self.run_sparse_mol_mod_single_batch::<K>(
                ws,
                seq_len,
                &l,
                cos_half,
                sin_half,
                rope_pos_offset,
                kv_stride,
                kv_write_offset,
                kv_len_after,
                &mode,
                bidirectional_block,
            )?
        } else if !need_mol_host {
            self.run_dense_single_batch::<K>(
                ws,
                seq_len,
                &l,
                cos_half,
                sin_half,
                rope_pos_offset,
                kv_stride,
                kv_write_offset,
                kv_len_after,
                &mode,
                bidirectional_block,
            )?
        } else {
            self.run_general_pipeline::<K>(
                ws,
                seq_len,
                &l,
                cos_half,
                sin_half,
                rope_pos_offset,
                kv_stride,
                kv_write_offset,
                kv_len_after,
                &mode,
                use_mol_hard,
                use_mol_soft,
                bidirectional_block,
            )?
        };

        let step_out = download_step_output(self.device, ws, seq_len, m, l.vocab, &mode)?;
        Ok((step_out, executed_loops))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_dense_single_batch<K: QuantKernel>(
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
        let num_loops = self.config.num_loops;
        let shared_kv = self.config.shared_kv_across_loops;
        let core_base = self.prelude.len();
        let coda_base = if shared_kv {
            self.prelude.len() + self.core.len()
        } else {
            self.prelude.len() + num_loops * self.core.len()
        };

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
                let mut normed_ready = false;
                for (i, layer) in self.prelude.iter().enumerate() {
                    let next_norm = if i + 1 < self.prelude.len() {
                        Some(&self.prelude[i + 1].in_norm)
                    } else if num_loops > 0 && !self.core.is_empty() {
                        self.loop_adapters[0][0]
                            .is_identity
                            .then_some(&self.core[0].in_norm)
                    } else if let Some(cl) = self.coda.first() {
                        Some(&cl.in_norm)
                    } else {
                        Some(&self.final_norm)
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
                // Build flat list of non-skipped core steps so consecutive identity blocks fuse.
                let mut core_steps = Vec::with_capacity(num_loops * self.core.len());
                for r in 0..num_loops {
                    for (b, layer) in self.core.iter().enumerate() {
                        let ad = &self.loop_adapters[r][b];
                        let (c_idx, readonly) = if shared_kv {
                            (core_base + b, r > 0)
                        } else {
                            (core_base + r * self.core.len() + b, false)
                        };
                        if ad.is_noop && readonly {
                            continue;
                        }
                        core_steps.push((r, b, layer, c_idx, readonly, ad));
                    }
                }
                for idx in 0..core_steps.len() {
                    let (_, _, layer, c_idx, readonly, ad) = core_steps[idx];
                    let next_norm = if ad.is_identity {
                        if let Some(&(_, _, nlayer, _, _, nad)) = core_steps.get(idx + 1) {
                            nad.is_identity.then_some(&nlayer.in_norm)
                        } else if let Some(cl) = self.coda.first() {
                            Some(&cl.in_norm)
                        } else {
                            Some(&self.final_norm)
                        }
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
                            &ws.k_caches[c_idx],
                            &ws.v_caches[c_idx],
                            scratch,
                            l,
                            rope_pos_offset,
                            kv_stride,
                            kv_write_offset,
                            kv_len_after,
                            readonly,
                            bidirectional_block,
                        )?;
                    } else {
                        Self::run_block_in_batch_normed::<K>(
                            dev,
                            &self.config.base,
                            layer,
                            cos_half,
                            sin_half,
                            &ws.k_caches[c_idx],
                            &ws.v_caches[c_idx],
                            scratch,
                            l,
                            rope_pos_offset,
                            kv_stride,
                            kv_write_offset,
                            kv_len_after,
                            readonly,
                            Some(ad),
                            normed_ready,
                            bidirectional_block,
                        )?;
                        normed_ready = false;
                    }
                }
                for (i, layer) in self.coda.iter().enumerate() {
                    let next_norm = if i + 1 < self.coda.len() {
                        &self.coda[i + 1].in_norm
                    } else {
                        &self.final_norm
                    };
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
                if !normed_ready {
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

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_block_in_batch<K: QuantKernel>(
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
        kv_write_offset: usize,
        kv_len_after: usize,
        shared_kv_readonly: bool,
        adapter: Option<&MetalLoopAdapter>,
        bidirectional_block: bool,
    ) -> Result<(), HephaestusError> {
        Self::run_block_in_batch_normed::<K>(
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
            adapter,
            false,
            bidirectional_block,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_block_in_batch_normed<K: QuantKernel>(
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
        kv_write_offset: usize,
        kv_len_after: usize,
        shared_kv_readonly: bool,
        adapter: Option<&MetalLoopAdapter>,
        normed_ready: bool,
        bidirectional_block: bool,
    ) -> Result<(), HephaestusError> {
        if let Some(ad) = adapter {
            if !ad.is_identity {
                let prev = scratch
                    .loop_prev_buf
                    .as_ref()
                    .ok_or_else(|| hephaestus_core_err("missing loop_prev_buf"))?;
                MetalElementwiseOps::default().copy_strided_into::<2>(
                    dev,
                    StridedView::new(&scratch.h_buf, &l.md_2d),
                    StridedView::new(prev, &l.md_2d),
                )?;
            }
        }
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
        }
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
        MetalElementwiseOps::default().binary_update_inplace_into::<AddOp, 2>(
            dev,
            StridedView::new(&scratch.h_buf, &l.md_2d),
            StridedView::new(&scratch.proj_buf, &l.md_2d),
        )?;
        if let Some(ad) = adapter {
            ad.apply_into(dev, scratch, l)?;
        }
        Ok(())
    }
}
