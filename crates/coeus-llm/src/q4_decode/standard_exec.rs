use super::kernels::{
    download_step_output, eval_moh_weights_f16, execute_dense_layer_fused_into,
    execute_layer_attention_into, execute_lm_head_into, execute_moe_ffn_sparse,
    execute_quantized_swiglu_into, StepLayouts,
};
use super::standard::Q4FusedMetalLm;
use super::weights::QuantizedFfn;
use super::workspace::{
    ensure_workspace_generic, validate_prompt_u32, ExtraScratchSpec, LogitMode, Q4StepScratch,
    Q4Workspace, StepOutput,
};
use super::{Q4Kernel, Q8Kernel, QuantKernel, QuantScheme};
use coeus_metal::fused_q4::{
    AddOp, ComputeDevice, ElementwiseOps, EmbeddingOps, MetalElementwiseOps, MetalEmbeddingOps,
    MetalRmsNormOps, RmsNormOps, StridedView, FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q,
};
use eunomia::F16;

impl Q4FusedMetalLm {
    pub(super) fn ensure_workspace<'a>(
        &self,
        slot: &'a mut Option<Q4Workspace>,
        batch: usize,
        required_kv_len: usize,
    ) -> Result<&'a mut Q4Workspace, String> {
        ensure_workspace_generic(
            self.device,
            &self.config,
            self.layers.len(),
            self.config.max_position_embeddings,
            slot,
            batch,
            required_kv_len,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_chunk(
        &self,
        ws: &mut Q4Workspace,
        tokens: &[u32],
        seq_len: usize,
        pos_offset: usize,
        kv_write_offset: usize,
        kv_len_after: usize,
        mode: LogitMode,
    ) -> Result<StepOutput, String> {
        match self.scheme {
            QuantScheme::Q4Group64 => self.forward_chunk_mono::<Q4Kernel>(
                ws,
                tokens,
                seq_len,
                pos_offset,
                kv_write_offset,
                kv_len_after,
                mode,
            ),
            QuantScheme::Q8Group64 => self.forward_chunk_mono::<Q8Kernel>(
                ws,
                tokens,
                seq_len,
                pos_offset,
                kv_write_offset,
                kv_len_after,
                mode,
            ),
        }
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn forward_chunk_mono<K: QuantKernel>(
        &self,
        ws: &mut Q4Workspace,
        tokens: &[u32],
        seq_len: usize,
        pos_offset: usize,
        kv_write_offset: usize,
        kv_len_after: usize,
        mode: LogitMode,
    ) -> Result<StepOutput, String> {
        let batch = ws.batch;
        let m = batch * seq_len;
        if tokens.len() != m {
            return Err(format!(
                "Q4 forward_chunk token length mismatch: expected {m}, got {}",
                tokens.len()
            ));
        }
        if seq_len == 0 || seq_len > FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q {
            return Err(format!(
                "Q4 forward_chunk seq_len ({seq_len}) must be in 1..={FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q}"
            ));
        }
        let l = StepLayouts::new(&self.config, batch, seq_len, 1.0, &mode)?;
        let kv_stride = ws.kv_stride;
        let need_full_logits = matches!(mode, LogitMode::AllTokensGreedy);
        let mut extra_mlp_inters = Vec::new();
        for ly in &self.layers {
            ly.ffn
                .collect_distinct_inters(self.max_inter, &mut extra_mlp_inters);
        }
        let extra = ExtraScratchSpec {
            need_moh_weights: self.layers.iter().any(|ly| ly.moh.is_some()),
            need_moe_acc: self
                .layers
                .iter()
                .any(|ly| matches!(ly.ffn, QuantizedFfn::Moe(_))),
            extra_mlp_inters,
            ..ExtraScratchSpec::default()
        };

        let scratch = match ws.scratch_by_seq[seq_len] {
            Some(ref mut s) => {
                if need_full_logits {
                    s.ensure_full_logits(self.device, m, l.vocab)?;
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
                    .ok_or_else(|| "Q4 step scratch allocation invariant violated".to_owned())?
            }
        };

        self.device
            .write_buffer(&scratch.token_ids, tokens)
            .map_err(|e| e.to_string())?;

        let k_caches = &ws.k_caches;
        let v_caches = &ws.v_caches;
        let last_normed_buf = &ws.last_normed_buf;
        let last_logits_buf = &ws.last_logits_buf;
        let last_argmax_buf = &ws.last_argmax_buf;

        if !self.has_dynamic_routing {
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
                    MetalRmsNormOps::default().rms_norm_into(
                        dev,
                        &scratch.h_buf,
                        &self.layers[0].in_norm,
                        &scratch.normed_buf,
                        l.m,
                        l.d,
                        l.eps,
                    )?;
                    for (li, layer) in self.layers.iter().enumerate() {
                        let next_norm = if li + 1 < self.layers.len() {
                            &self.layers[li + 1].in_norm
                        } else {
                            &self.final_norm
                        };
                        execute_dense_layer_fused_into::<K>(
                            dev,
                            &self.config,
                            layer,
                            next_norm,
                            &self.cos_half,
                            &self.sin_half,
                            &k_caches[li],
                            &v_caches[li],
                            scratch,
                            &l,
                            pos_offset,
                            kv_stride,
                            kv_write_offset,
                            kv_len_after,
                            false,
                        )?;
                    }
                    execute_lm_head_into::<K>(
                        dev,
                        &self.embed_tokens,
                        &self.lm_head,
                        scratch,
                        last_normed_buf,
                        last_logits_buf,
                        last_argmax_buf,
                        &l,
                        &mode,
                    )
                })
                .map_err(|e| e.to_string())?;
        } else {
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
                    MetalRmsNormOps::default().rms_norm_into(
                        dev,
                        &scratch.h_buf,
                        &self.layers[0].in_norm,
                        &scratch.normed_buf,
                        l.m,
                        l.d,
                        l.eps,
                    )
                })
                .map_err(|e| e.to_string())?;

            let mut normed_f16 = vec![F16::from_f32(0.0); l.m * l.d];
            let mut normed_f32 = vec![0.0_f32; l.m * l.d];
            for (li, layer) in self.layers.iter().enumerate() {
                let apply_moh = if let Some(ref moh) = layer.moh {
                    self.device
                        .download(&scratch.normed_buf, &mut normed_f16)
                        .map_err(|e| e.to_string())?;
                    F16::widen_slice(&normed_f16, &mut normed_f32);
                    let w_f16 = eval_moh_weights_f16(moh, &normed_f32, l.m, l.d);
                    let mbuf = scratch
                        .moh_weights_buf
                        .as_ref()
                        .ok_or_else(|| "missing moh_weights_buf".to_owned())?;
                    self.device
                        .write_buffer(mbuf, &w_f16)
                        .map_err(|e| e.to_string())?;
                    true
                } else {
                    false
                };

                self.device
                    .with_batch(|dev| {
                        execute_layer_attention_into::<K>(
                            dev,
                            &self.config,
                            layer,
                            &self.cos_half,
                            &self.sin_half,
                            &k_caches[li],
                            &v_caches[li],
                            scratch,
                            &l,
                            pos_offset,
                            kv_stride,
                            kv_write_offset,
                            kv_len_after,
                            false,
                            apply_moh,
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
                        )
                    })
                    .map_err(|e| e.to_string())?;

                let next_norm = if li + 1 < self.layers.len() {
                    &self.layers[li + 1].in_norm
                } else {
                    &self.final_norm
                };
                match &layer.ffn {
                    QuantizedFfn::Dense(swiglu) => {
                        self.device
                            .with_batch(|dev| {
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
                            })
                            .map_err(|e| e.to_string())?;
                    }
                    QuantizedFfn::Moe(moe) => {
                        execute_moe_ffn_sparse::<K>(self.device, moe, scratch, &l)?;
                        self.device
                            .with_batch(|dev| {
                                MetalElementwiseOps::default()
                                    .binary_update_inplace_into::<AddOp, 2>(
                                        dev,
                                        StridedView::new(&scratch.h_buf, &l.md_2d),
                                        StridedView::new(&scratch.proj_buf, &l.md_2d),
                                    )?;
                                MetalRmsNormOps::default().rms_norm_into(
                                    dev,
                                    &scratch.h_buf,
                                    next_norm,
                                    &scratch.normed_buf,
                                    l.m,
                                    l.d,
                                    l.eps,
                                )
                            })
                            .map_err(|e| e.to_string())?;
                    }
                }
            }
            self.device
                .with_batch(|dev| {
                    execute_lm_head_into::<K>(
                        dev,
                        &self.embed_tokens,
                        &self.lm_head,
                        scratch,
                        last_normed_buf,
                        last_logits_buf,
                        last_argmax_buf,
                        &l,
                        &mode,
                    )
                })
                .map_err(|e| e.to_string())?;
        }

        download_step_output(self.device, ws, seq_len, m, l.vocab, &mode)
    }

    /// Run a single-stream (`batch = 1`) forward pass over `prompt_ids` and
    /// return the final-token `f32` logit vector of length `vocab_size`.
    ///
    /// # Errors
    ///
    /// Returns an error if `prompt_ids` is empty/out of range or Metal dispatch fails.
    pub fn forward_last_logits_f32(&self, prompt_ids: &[usize]) -> Result<Vec<f32>, String> {
        let prompt_u32 = validate_prompt_u32(
            &self.config,
            self.config.max_position_embeddings,
            prompt_ids,
        )?;
        let mut ws_guard = self
            .workspace
            .lock()
            .map_err(|_| "Q4 workspace mutex poisoned".to_owned())?;
        let ws = self.ensure_workspace(&mut ws_guard, 1, prompt_u32.len())?;

        let mut pos = 0usize;
        let total = prompt_u32.len();
        let mut out_f16 = Vec::new();
        while pos < total {
            let chunk = (total - pos).min(FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q);
            let is_last = pos + chunk == total;
            let mode = if is_last {
                LogitMode::LastTokenOnly { greedy: false }
            } else {
                LogitMode::None
            };
            let res = self.forward_chunk(
                ws,
                &prompt_u32[pos..pos + chunk],
                chunk,
                pos,
                pos,
                pos + chunk,
                mode,
            )?;
            if let StepOutput::Logits(v) = res {
                out_f16 = v;
            }
            pos += chunk;
        }
        let mut out_f32 = vec![0.0_f32; out_f16.len()];
        F16::widen_slice(&out_f16, &mut out_f32);
        Ok(out_f32)
    }
}
