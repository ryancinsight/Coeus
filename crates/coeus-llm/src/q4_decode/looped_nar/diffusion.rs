//! Bidirectional intra-block masked refinement (`BlockDiffusion`) and CPU/GPU
//! bidirectional logit parity helper for [`LoopedQ4FusedMetalLm`].

use super::{BlockNarConfig, NarLoopCounters};
use crate::generate::GenerationConfig;
use crate::q4_decode::looped::LoopedQ4FusedMetalLm;
use crate::q4_decode::workspace::{
    is_stop_token, snapshot_metal_stats, validate_prompt_u32, LogitMode, StepOutput,
};
use crate::q4_decode::Q4_MAX_BATCH_SIZE;
use coeus_metal::fused_q4::FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q;
use eunomia::F16;

pub(super) fn row_argmax_f32(logits: &[f32], suppress_id: Option<usize>) -> usize {
    let mut max_v = f32::NEG_INFINITY;
    let mut best_idx = 0usize;
    let mut found = false;
    let mut first_unsuppressed: Option<usize> = None;
    for (i, &v) in logits.iter().enumerate() {
        if suppress_id == Some(i) {
            continue;
        }
        if first_unsuppressed.is_none() {
            first_unsuppressed = Some(i);
        }
        if !v.is_nan() && (!found || v > max_v) {
            max_v = v;
            best_idx = i;
            found = true;
        }
    }
    if found {
        best_idx
    } else {
        first_unsuppressed.unwrap_or(0)
    }
}

pub(super) fn row_argmax_and_confidence_f32(
    logits: &[f32],
    suppress_id: Option<usize>,
) -> (usize, f32) {
    let mut max_v = f32::NEG_INFINITY;
    let mut best_idx = 0usize;
    let mut found = false;
    let mut first_unsuppressed: Option<usize> = None;
    for (i, &v) in logits.iter().enumerate() {
        if suppress_id == Some(i) {
            continue;
        }
        if first_unsuppressed.is_none() {
            first_unsuppressed = Some(i);
        }
        if !v.is_nan() && (!found || v > max_v) {
            max_v = v;
            best_idx = i;
            found = true;
        }
    }
    if !found || !max_v.is_finite() {
        return (first_unsuppressed.unwrap_or(0), 0.0);
    }
    let mut sum_exp = 0.0_f64;
    for (i, &v) in logits.iter().enumerate() {
        if suppress_id == Some(i) {
            continue;
        }
        sum_exp += ((v - max_v) as f64).exp();
    }
    let conf = if sum_exp > 0.0 && sum_exp.is_finite() {
        (1.0 / sum_exp) as f32
    } else {
        0.0
    };
    (best_idx, conf)
}

impl LoopedQ4FusedMetalLm {
    /// Run causal prefill over `prefix_ids` followed by a single bidirectional intra-block
    /// forward pass over `block_ids` (`1 <= block_ids.len() <= 8`), returning `[block_len * vocab]`
    /// `f32` logits for parity verification with [`crate::looped::LoopedCausalLm::forward_logits_block_bidirectional`].
    ///
    /// # Errors
    ///
    /// Returns an error if `block_ids` is empty or exceeds `Q4_MAX_BATCH_SIZE`, or on Metal failure.
    pub fn forward_block_bidirectional_logits_f32(
        &self,
        prefix_ids: &[usize],
        block_ids: &[usize],
    ) -> Result<Vec<f32>, String> {
        if block_ids.is_empty() || block_ids.len() > Q4_MAX_BATCH_SIZE {
            return Err(format!(
                "block_ids length ({}) must be in 1..={Q4_MAX_BATCH_SIZE}",
                block_ids.len()
            ));
        }
        let block_u32 =
            validate_prompt_u32(&self.config.base, self.max_supported_pos(), block_ids)?;
        let prefix_u32 = if prefix_ids.is_empty() {
            Vec::new()
        } else {
            validate_prompt_u32(&self.config.base, self.max_supported_pos(), prefix_ids)?
        };
        let total = prefix_u32.len().saturating_add(block_u32.len());
        if total > self.max_supported_pos() {
            return Err(format!(
                "prefix ({}) + block ({}) exceeds max_supported_pos ({})",
                prefix_u32.len(),
                block_u32.len(),
                self.max_supported_pos()
            ));
        }
        let mut ws_guard = self
            .workspace
            .lock()
            .map_err(|_| "LoopedQ4 workspace mutex poisoned".to_owned())?;
        let ws = self.ensure_workspace(&mut ws_guard, 1, total)?;
        let mut pos = 0usize;
        while pos < prefix_u32.len() {
            let chunk = (prefix_u32.len() - pos).min(FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q);
            let _ = self.forward_chunk(
                ws,
                &prefix_u32[pos..pos + chunk],
                chunk,
                pos,
                pos,
                pos + chunk,
                LogitMode::None,
                false,
                false,
            )?;
            pos += chunk;
        }
        let (out, _) = self.forward_chunk(
            ws,
            &block_u32,
            block_u32.len(),
            pos,
            pos,
            pos + block_u32.len(),
            LogitMode::AllTokensLogits,
            false,
            true,
        )?;
        let StepOutput::Logits(f16s) = out else {
            return Err("forward_block_bidirectional_logits_f32 returned no logits".to_owned());
        };
        let mut f32_out = vec![0.0_f32; block_u32.len() * self.config.base.vocab_size];
        F16::widen_slice(&f16s[..f32_out.len()], &mut f32_out);
        Ok(f32_out)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_block_diffusion_loop(
        &self,
        ws: &mut crate::q4_decode::workspace::Q4Workspace,
        cfg: &GenerationConfig,
        nar_cfg: &BlockNarConfig,
        block_k: usize,
        mut pos: usize,
        mut cur_tok: usize,
        generated: &mut Vec<usize>,
        history: &mut Vec<usize>,
        stats: &mut NarLoopCounters,
    ) -> Result<(), String> {
        let vocab = self.config.base.vocab_size;
        let mask_id = match nar_cfg.mask_token_id {
            Some(id) if id >= vocab => {
                return Err(format!(
                    "BlockNarConfig mask_token_id ({id}) must be < vocab_size ({vocab})"
                ));
            }
            Some(id)
                if is_stop_token(&self.config.base, cfg, id)
                    || self.config.base.bos_token_id == Some(id) =>
            {
                return Err(format!(
                    "BlockNarConfig mask_token_id ({id}) cannot be a BOS/stop/EOS token"
                ));
            }
            Some(id) => id,
            None => self
                .config
                .base
                .resolve_nar_mask_token_id(&cfg.stop_token_ids),
        };
        let mut row_f32 = vec![0.0_f32; vocab];
        let mut block_ids = vec![0_u32; block_k];
        let mut locked = vec![false; block_k];
        let mut completed_blocks = 0usize;

        while generated.len() < cfg.max_new_tokens && pos < self.max_supported_pos() {
            // Keep seq_len constant at `block_k` (except right at `max_supported_pos`)
            // so both bidirectional refinement and causal commit bind groups stay hot.
            let cur_k = block_k.min(self.max_supported_pos().saturating_sub(pos));
            if cur_k == 0 {
                break;
            }
            block_ids[0] = cur_tok as u32;
            locked[0] = true;
            for slot in 1..cur_k {
                block_ids[slot] = mask_id as u32;
                locked[slot] = false;
            }

            let mut ref_steps = 0usize;
            while ref_steps < nar_cfg.max_refinement_steps && locked[..cur_k].iter().any(|&l| !l) {
                let (out, used_loops) = self.forward_chunk(
                    ws,
                    &block_ids[..cur_k],
                    cur_k,
                    pos,
                    pos,
                    pos + cur_k,
                    LogitMode::AllTokensLogits,
                    true,
                    true,
                )?;
                let StepOutput::Logits(f16_logits) = out else {
                    return Err("BlockDiffusion forward_chunk returned no logits".to_owned());
                };
                ref_steps += 1;
                stats.block_steps += 1;
                stats.total_rows_verified += cur_k;
                stats.total_loops_sum += used_loops * cur_k;

                let remaining_unlocked = locked[1..cur_k].iter().filter(|&&l| !l).count();
                let finalize_now =
                    ref_steps >= nar_cfg.max_refinement_steps || remaining_unlocked == 1;
                if finalize_now {
                    for s in 1..cur_k {
                        if locked[s] {
                            continue;
                        }
                        let row_f16 = &f16_logits[(s - 1) * vocab..s * vocab];
                        F16::widen_slice(row_f16, &mut row_f32);
                        block_ids[s] = row_argmax_f32(&row_f32, Some(mask_id)) as u32;
                        locked[s] = true;
                    }
                    break;
                }

                let mut best_slot = 0usize;
                let mut best_conf = -1.0_f32;
                let mut best_tok = 0usize;
                let mut newly_locked = 0usize;
                for s in 1..cur_k {
                    if locked[s] {
                        continue;
                    }
                    let row_f16 = &f16_logits[(s - 1) * vocab..s * vocab];
                    F16::widen_slice(row_f16, &mut row_f32);
                    let (tok, conf) = row_argmax_and_confidence_f32(&row_f32, Some(mask_id));
                    if conf >= nar_cfg.confidence_threshold {
                        block_ids[s] = tok as u32;
                        locked[s] = true;
                        newly_locked += 1;
                    }
                    if conf > best_conf {
                        best_conf = conf;
                        best_slot = s;
                        best_tok = tok;
                    }
                }
                if newly_locked == 0 && best_slot > 0 {
                    block_ids[best_slot] = best_tok as u32;
                    locked[best_slot] = true;
                }
            }

            // Commit finalized block's clean causal KV and sample next block anchor
            // with `mask_id` suppressed on host.
            let (commit_out, used_loops) = self.forward_chunk(
                ws,
                &block_ids[..cur_k],
                cur_k,
                pos,
                pos,
                pos + cur_k,
                LogitMode::LastTokenOnly { greedy: false },
                true,
                false,
            )?;
            let StepOutput::Logits(anchor_f16) = commit_out else {
                return Err("BlockDiffusion commit pass returned no logits".to_owned());
            };
            F16::widen_slice(&anchor_f16[..vocab], &mut row_f32);
            let next_anchor = row_argmax_f32(&row_f32, Some(mask_id));
            stats.block_steps += 1;
            stats.total_rows_verified += cur_k;
            stats.total_loops_sum += used_loops * cur_k;
            completed_blocks += 1;
            // Snapshot after the first complete block so both bidirectional refinement
            // and causal commit bind groups are warmed before measuring steady_misses.
            if completed_blocks == 1 {
                stats.bg_after_step1 = snapshot_metal_stats().0;
            }

            let mut hit_stop = false;
            for &tok_u32 in &block_ids[1..cur_k] {
                let tok = tok_u32 as usize;
                if is_stop_token(&self.config.base, cfg, tok) {
                    hit_stop = true;
                    break;
                }
                generated.push(tok);
                history.push(tok);
                stats.total_accepted_tokens += 1;
                if generated.len() >= cfg.max_new_tokens {
                    hit_stop = true;
                    break;
                }
            }
            stats.total_draft_tokens += cur_k - 1;
            pos += cur_k;
            if hit_stop {
                break;
            }
            if is_stop_token(&self.config.base, cfg, next_anchor) {
                break;
            }
            generated.push(next_anchor);
            history.push(next_anchor);
            cur_tok = next_anchor;
        }
        Ok(())
    }
}
