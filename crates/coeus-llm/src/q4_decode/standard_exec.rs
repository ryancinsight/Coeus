use super::kernels::{
    download_step_output_into, execute_layer_fused_into, execute_lm_head_into, StepLayouts,
};
use super::standard::Q4FusedMetalLm;
use super::workspace::{
    ensure_workspace_generic, validate_prompt_u32, LogitMode, Q4StepScratch, Q4Workspace,
};
use super::{Q4Kernel, Q4MixedQ8Kernel, Q8Kernel, QuantKernel, QuantScheme};
use coeus_metal::fused_q4::{
    ComputeDevice, EmbeddingOps, MetalEmbeddingOps, MetalRmsNormOps, RmsNormOps,
    FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q,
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
    pub(super) fn forward_chunk_into(
        &self,
        ws: &mut Q4Workspace,
        tokens: &[u32],
        seq_len: usize,
        pos_offset: usize,
        kv_write_offset: usize,
        kv_len_after: usize,
        mode: LogitMode,
    ) -> Result<usize, String> {
        match self.scheme {
            QuantScheme::Q4Group64 => self.forward_chunk_mono_into::<Q4Kernel>(
                ws,
                tokens,
                seq_len,
                pos_offset,
                kv_write_offset,
                kv_len_after,
                mode,
            ),
            QuantScheme::Q8Group64 => self.forward_chunk_mono_into::<Q8Kernel>(
                ws,
                tokens,
                seq_len,
                pos_offset,
                kv_write_offset,
                kv_len_after,
                mode,
            ),
            QuantScheme::Q4MixedQ8 => self.forward_chunk_mono_into::<Q4MixedQ8Kernel>(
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
    fn forward_chunk_mono_into<K: QuantKernel>(
        &self,
        ws: &mut Q4Workspace,
        tokens: &[u32],
        seq_len: usize,
        pos_offset: usize,
        kv_write_offset: usize,
        kv_len_after: usize,
        mode: LogitMode,
    ) -> Result<usize, String> {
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
        let need_full_logits = matches!(
            mode,
            LogitMode::AllTokensGreedy | LogitMode::AllTokensLogits
        );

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
                    self.extra_scratch_base.clone(),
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
                    execute_layer_fused_into::<K>(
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

        download_step_output_into(self.device, ws, seq_len, m, l.vocab, &mode)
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
        let mut last_len = 0usize;
        while pos < total {
            let chunk = (total - pos).min(FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q);
            let is_last = pos + chunk == total;
            let mode = if is_last {
                LogitMode::LastTokenOnly { greedy: false }
            } else {
                LogitMode::None
            };
            let out_len = self.forward_chunk_into(
                ws,
                &prompt_u32[pos..pos + chunk],
                chunk,
                pos,
                pos,
                pos + chunk,
                mode,
            )?;
            if is_last {
                last_len = out_len;
            }
            pos += chunk;
        }
        let mut out_f32 = vec![0.0_f32; last_len];
        F16::widen_slice(&ws.host_logits_f16[..last_len], &mut out_f32);
        Ok(out_f32)
    }
}
