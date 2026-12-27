use super::kernels::{
    download_step_output, encode_moe_ffn_sparse_into, execute_layer_attention_into,
    execute_lm_head_into, execute_quantized_swiglu_into, StepLayouts,
};
use super::looped::LoopedQ4FusedMetalLm;
use super::looped_adapter::MetalLoopAdapter;
use super::weights::{Q4Layer, QuantizedFfn};
use super::workspace::{
    hephaestus_core_err, ExtraScratchSpec, LogitMode, Q4StepScratch, Q4Workspace, StepOutput,
};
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
        let need_full_logits = matches!(mode, LogitMode::AllTokensGreedy);
        let use_mol_hard = self.config.mol.enabled
            && allow_mol_early_exit
            && seq_len == 1
            && self.config.mol.exit_threshold < 1.0
            && self.config.num_loops > 1
            && self.config.shared_kv_across_loops;
        let use_mol_soft = self.config.mol.enabled
            && !use_mol_hard
            && self.config.num_loops > 1
            && (!allow_mol_early_exit
                || (!self.config.shared_kv_across_loops && self.config.mol.exit_threshold < 1.0));
        let use_sparse_mol_mod = self.can_run_sparse_mol_mod(seq_len, allow_mol_early_exit);
        let need_mol_host = !use_sparse_mol_mod && (use_mol_hard || use_mol_soft);

        let mut extra_mlp_inters = Vec::new();
        let mut moe_shapes = Vec::new();
        for ly in self
            .prelude
            .iter()
            .chain(self.core.iter())
            .chain(self.coda.iter())
        {
            ly.ffn
                .collect_distinct_inters(self.max_inter, &mut extra_mlp_inters);
            if let QuantizedFfn::Moe(ref m) = ly.ffn {
                let shape = (m.max_routed_top_k(), m.max_routed_inter());
                if shape.0 > 0 && shape.1 > 0 && !moe_shapes.contains(&shape) {
                    moe_shapes.push(shape);
                }
            }
        }
        let extra = ExtraScratchSpec {
            need_loop_buffers: true,
            need_prelude_ctx: self.config.use_prelude_injection,
            max_lora_rank: self.max_lora_rank,
            need_moh_weights: self
                .prelude
                .iter()
                .chain(self.core.iter())
                .chain(self.coda.iter())
                .any(|ly| ly.moh.is_some()),
            need_moe_tmp: self
                .prelude
                .iter()
                .chain(self.core.iter())
                .chain(self.coda.iter())
                .any(|ly| matches!(&ly.ffn, QuantizedFfn::Moe(m) if m.shared_experts.len() > 1)),
            moe_shapes,
            need_mol_weighted: self.config.mol.enabled && self.config.num_loops > 1,
            need_sparse_mol_mod: use_sparse_mol_mod,
            extra_mlp_inters,
        };

        let scratch = match ws.scratch_by_seq[seq_len] {
            Some(ref mut s) => {
                if need_full_logits {
                    s.ensure_full_logits(self.device, m, l.vocab)?;
                }
                if use_sparse_mol_mod {
                    s.ensure_sparse_depth(self.device, batch, l.d)?;
                }
                s
            }
            ref mut slot => {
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
                        Self::run_block_in_batch::<K>(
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
                        )?;
                    }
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
        MetalRmsNormOps::default().rms_norm_into(
            dev,
            &scratch.h_buf,
            &layer.in_norm,
            &scratch.normed_buf,
            l.m,
            l.d,
            l.eps,
        )?;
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
