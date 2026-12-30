//! Bidirectional intra-block masked refinement (`BlockDiffusion`) and CPU/GPU
//! bidirectional logit parity helper for [`LoopedQ4FusedMetalLm`].

use super::{BlockNarConfig, NarLoopCounters};
use crate::generate::GenerationConfig;
use crate::q4_decode::looped::LoopedQ4FusedMetalLm;
use crate::q4_decode::workspace::{
    is_stop_token, snapshot_metal_stats, validate_prompt_u32, LogitMode, StepOutput,
};
use coeus_metal::fused_q4::{ComputeDevice, FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q};
use eunomia::F16;

pub(super) fn row_argmax_f32_excluding2(
    logits: &[f32],
    forbid1: Option<usize>,
    forbid2: Option<usize>,
) -> usize {
    let mut max_v = f32::NEG_INFINITY;
    let mut best_idx = 0usize;
    let mut found = false;
    let mut first_unsuppressed: Option<usize> = None;
    for (i, &v) in logits.iter().enumerate() {
        if forbid1 == Some(i) || forbid2 == Some(i) {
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

#[inline]
pub(super) fn is_parallel_adj_dup(
    slot: usize,
    tok: usize,
    locked_before_mask: u16,
    locked: &[bool],
    block_ids: &[u32],
) -> bool {
    slot > 1
        && (locked_before_mask & (1_u16 << (slot - 1))) == 0
        && locked[slot - 1]
        && tok == block_ids[slot - 1] as usize
}

pub(super) fn row_argmax_f32(logits: &[f32], suppress_id: Option<usize>) -> usize {
    row_argmax_f32_excluding2(logits, suppress_id, None)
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
    // `exp(-24.0) ≈ 3.77e-11`, so across 151,936 tokens omitted mass is `< 5.7e-6`
    // while skipping >99.5% of `exp()` calls with 5–6 digit exact `f32` confidence.
    let cutoff = max_v - 24.0;
    let mut sum_exp = 0.0_f64;
    for (i, &v) in logits.iter().enumerate() {
        if suppress_id == Some(i) || v.is_nan() || v < cutoff {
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
    /// Returns an error if `block_ids` is empty or exceeds `FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q`, or on Metal failure.
    pub fn forward_block_bidirectional_logits_f32(
        &self,
        prefix_ids: &[usize],
        block_ids: &[usize],
    ) -> Result<Vec<f32>, String> {
        if block_ids.is_empty() || block_ids.len() > FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q {
            return Err(format!(
                "block_ids length ({}) must be in 1..={FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q}",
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
    fn refine_block_diffusion_slots(
        &self,
        ws: &mut crate::q4_decode::workspace::Q4Workspace,
        nar_cfg: &BlockNarConfig,
        cur_k: usize,
        pos: usize,
        mask_id: usize,
        block_ids: &mut [u32],
        locked: &mut [bool],
        stats: &mut NarLoopCounters,
    ) -> Result<(), String> {
        let vocab = self.config.base.vocab_size;
        let mut ref_steps = 0usize;
        while ref_steps < nar_cfg.max_refinement_steps && locked[..cur_k].iter().any(|&l| !l) {
            let remaining_unlocked = locked[1..cur_k].iter().filter(|&&l| !l).count();
            let finalize_now =
                ref_steps + 1 >= nar_cfg.max_refinement_steps || remaining_unlocked == 1;
            let mode = if finalize_now {
                LogitMode::AllTokensGreedy
            } else {
                LogitMode::AllTokensLogits
            };
            let (_out_len, used_loops) = self.forward_chunk_into(
                ws,
                &block_ids[..cur_k],
                cur_k,
                pos,
                pos,
                pos + cur_k,
                mode,
                true,
                true,
            )?;
            ref_steps += 1;
            stats.block_steps += 1;
            stats.total_rows_verified += cur_k;
            stats.total_loops_sum += used_loops * cur_k;

            if cur_k > u16::BITS as usize {
                return Err(format!(
                    "BlockDiffusion cur_k ({cur_k}) exceeds locked_before_mask width ({})",
                    u16::BITS
                ));
            }
            let mut locked_before_mask = 0_u16;
            for (s, &is_l) in locked[..cur_k].iter().enumerate() {
                if is_l {
                    locked_before_mask |= 1_u16 << s;
                }
            }

            if finalize_now {
                let mut needs_fallback = false;
                let mut prev_tok = block_ids[0] as usize;
                for s in 1..cur_k {
                    if locked[s] {
                        prev_tok = block_ids[s] as usize;
                        continue;
                    }
                    let pred = ws.host_argmax_u32[s - 1] as usize;
                    if pred == mask_id
                        || (s > 1
                            && (locked_before_mask & (1_u16 << (s - 1))) == 0
                            && pred == prev_tok)
                    {
                        needs_fallback = true;
                        break;
                    }
                    prev_tok = pred;
                }
                if needs_fallback {
                    let needed = cur_k * vocab;
                    if ws.host_logits_f16.len() < needed {
                        ws.host_logits_f16.resize(needed, F16::from_f32(0.0));
                    }
                    let lbuf = ws.scratch_by_seq[cur_k]
                        .as_ref()
                        .and_then(|s| s.logits_buf.as_ref())
                        .ok_or_else(|| "missing logits_buf for mask_id fallback".to_owned())?;
                    self.device
                        .download(lbuf, &mut ws.host_logits_f16[..needed])
                        .map_err(|e| e.to_string())?;
                    if ws.host_row_f32.len() < vocab {
                        ws.host_row_f32.resize(vocab, 0.0);
                    }
                    for s in 1..cur_k {
                        if locked[s] {
                            continue;
                        }
                        let pred = ws.host_argmax_u32[s - 1] as usize;
                        let adj_forbid = if s > 1 && (locked_before_mask & (1_u16 << (s - 1))) == 0
                        {
                            Some(block_ids[s - 1] as usize)
                        } else {
                            None
                        };
                        block_ids[s] = if pred == mask_id || adj_forbid == Some(pred) {
                            F16::widen_slice(
                                &ws.host_logits_f16[(s - 1) * vocab..s * vocab],
                                &mut ws.host_row_f32[..vocab],
                            );
                            row_argmax_f32_excluding2(
                                &ws.host_row_f32[..vocab],
                                Some(mask_id),
                                adj_forbid,
                            ) as u32
                        } else {
                            pred as u32
                        };
                        locked[s] = true;
                    }
                } else {
                    for s in 1..cur_k {
                        if !locked[s] {
                            block_ids[s] = ws.host_argmax_u32[s - 1];
                            locked[s] = true;
                        }
                    }
                }
                break;
            }

            if ws.host_row_f32.len() < vocab {
                ws.host_row_f32.resize(vocab, 0.0);
            }
            let mut best_slot = 0usize;
            let mut best_conf = -1.0_f32;
            let mut best_tok = 0usize;
            let mut best_non_dup_slot = 0usize;
            let mut best_non_dup_conf = -1.0_f32;
            let mut best_non_dup_tok = 0usize;
            let mut newly_locked = 0usize;
            for s in 1..cur_k {
                if locked[s] {
                    continue;
                }
                F16::widen_slice(
                    &ws.host_logits_f16[(s - 1) * vocab..s * vocab],
                    &mut ws.host_row_f32[..vocab],
                );
                let (tok, conf) =
                    row_argmax_and_confidence_f32(&ws.host_row_f32[..vocab], Some(mask_id));
                let is_dup = is_parallel_adj_dup(s, tok, locked_before_mask, locked, block_ids);
                if conf >= nar_cfg.confidence_threshold && !is_dup {
                    block_ids[s] = tok as u32;
                    locked[s] = true;
                    newly_locked += 1;
                }
                if !is_dup && conf > best_non_dup_conf {
                    best_non_dup_conf = conf;
                    best_non_dup_slot = s;
                    best_non_dup_tok = tok;
                }
                if conf > best_conf {
                    best_conf = conf;
                    best_slot = s;
                    best_tok = tok;
                }
            }
            if newly_locked == 0 {
                if best_non_dup_slot > 0 {
                    block_ids[best_non_dup_slot] = best_non_dup_tok as u32;
                    locked[best_non_dup_slot] = true;
                } else if best_slot > 0 {
                    block_ids[best_slot] = best_tok as u32;
                    locked[best_slot] = true;
                }
            }
        }
        Ok(())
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
        mask_id: usize,
        generated: &mut Vec<usize>,
        history: &mut Vec<usize>,
        stats: &mut NarLoopCounters,
    ) -> Result<(), String> {
        let vocab = self.config.base.vocab_size;
        let mask_u32 = u32::try_from(mask_id).map_err(|_| "mask_token_id overflow".to_owned())?;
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
            block_ids[0] = u32::try_from(cur_tok).map_err(|_| "token id overflow".to_owned())?;
            locked[0] = true;
            for slot in 1..cur_k {
                block_ids[slot] = mask_u32;
                locked[slot] = false;
            }

            self.refine_block_diffusion_slots(
                ws,
                nar_cfg,
                cur_k,
                pos,
                mask_id,
                &mut block_ids,
                &mut locked,
                stats,
            )?;

            // Elide dead final causal commit when block already terminates via stop token or cap.
            let ends_now = generated.len().saturating_add(cur_k - 1) >= cfg.max_new_tokens
                || block_ids[1..cur_k]
                    .iter()
                    .any(|&t| is_stop_token(&self.config.base, cfg, t as usize));
            if ends_now {
                completed_blocks += 1;
                if completed_blocks == 1 {
                    stats.bg_after_step1 = snapshot_metal_stats().0;
                }
                for &tok_u32 in &block_ids[1..cur_k] {
                    let tok = tok_u32 as usize;
                    if is_stop_token(&self.config.base, cfg, tok) {
                        break;
                    }
                    generated.push(tok);
                    history.push(tok);
                    stats.total_accepted_tokens += 1;
                    if generated.len() >= cfg.max_new_tokens {
                        break;
                    }
                }
                stats.total_draft_tokens += cur_k - 1;
                break;
            }

            // Commit finalized block's clean causal KV and sample next block anchor via
            // 4-byte GPU argmax (falling back to logits only if predicted token == mask_id).
            let (_out_len, used_loops) = self.forward_chunk_into(
                ws,
                &block_ids[..cur_k],
                cur_k,
                pos,
                pos,
                pos + cur_k,
                LogitMode::LastTokenOnly { greedy: true },
                true,
                false,
            )?;
            let mut next_anchor = ws.host_argmax_u32[0] as usize;
            if next_anchor == mask_id {
                if ws.host_logits_f16.len() < vocab {
                    ws.host_logits_f16.resize(vocab, F16::from_f32(0.0));
                }
                self.device
                    .download(&ws.last_logits_buf, &mut ws.host_logits_f16[..vocab])
                    .map_err(|e| e.to_string())?;
                if ws.host_row_f32.len() < vocab {
                    ws.host_row_f32.resize(vocab, 0.0);
                }
                F16::widen_slice(&ws.host_logits_f16[..vocab], &mut ws.host_row_f32[..vocab]);
                next_anchor = row_argmax_f32(&ws.host_row_f32[..vocab], Some(mask_id));
            }
            stats.block_steps += 1;
            stats.total_rows_verified += cur_k;
            stats.total_loops_sum += used_loops * cur_k;
            completed_blocks += 1;
            // Snapshot after the first complete block so both bidirectional refinement
            // and causal commit bind groups are warmed before measuring steady_misses.
            if completed_blocks == 1 {
                stats.bg_after_step1 = snapshot_metal_stats().0;
            }

            for &tok_u32 in &block_ids[1..cur_k] {
                let tok = tok_u32 as usize;
                generated.push(tok);
                history.push(tok);
                stats.total_accepted_tokens += 1;
            }
            stats.total_draft_tokens += cur_k - 1;
            pos += cur_k;
            if is_stop_token(&self.config.base, cfg, next_anchor) {
                break;
            }
            generated.push(next_anchor);
            history.push(next_anchor);
            cur_tok = next_anchor;
        }
        Ok(())
    }

    /// Lossless verified `BlockDiffusion` (`DiffusionExact`): drafts `K - 1` tokens with
    /// bidirectional masked refinement and verifies causally in a single pass, guaranteeing
    /// **100% token-for-token parity** with greedy autoregressive decoding.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_block_diffusion_verified_loop(
        &self,
        ws: &mut crate::q4_decode::workspace::Q4Workspace,
        cfg: &GenerationConfig,
        nar_cfg: &BlockNarConfig,
        block_k: usize,
        mut pos: usize,
        mut cur_tok: usize,
        mask_id: usize,
        generated: &mut Vec<usize>,
        history: &mut Vec<usize>,
        stats: &mut NarLoopCounters,
    ) -> Result<(), String> {
        let mask_u32 = u32::try_from(mask_id).map_err(|_| "mask_token_id overflow".to_owned())?;
        let mut block_ids = vec![0_u32; block_k];
        let mut locked = vec![false; block_k];
        let mut completed_blocks = 0usize;

        while generated.len() < cfg.max_new_tokens && pos < self.max_supported_pos() {
            let log_scale_active = self.config.log_length_scale_alpha > 0.0
                && pos.saturating_add(block_k) > self.config.rope_table_cap;
            let cur_k = if log_scale_active {
                1
            } else {
                block_k.min(self.max_supported_pos().saturating_sub(pos))
            };
            if cur_k == 0 {
                break;
            }
            let max_draft = cur_k - 1;
            block_ids[0] = u32::try_from(cur_tok).map_err(|_| "token id overflow".to_owned())?;
            locked[0] = true;
            if max_draft > 0 {
                for slot in 1..cur_k {
                    block_ids[slot] = mask_u32;
                    locked[slot] = false;
                }
                self.refine_block_diffusion_slots(
                    ws,
                    nar_cfg,
                    cur_k,
                    pos,
                    mask_id,
                    &mut block_ids,
                    &mut locked,
                    stats,
                )?;
            }

            // Causal verify pass over `[cur_tok, d_1, ..., d_{cur_k - 1}]` with 16-byte argmax D2H.
            let (_out_len, used_loops) = self.forward_chunk_into(
                ws,
                &block_ids[..cur_k],
                cur_k,
                pos,
                pos,
                pos + cur_k,
                LogitMode::AllTokensGreedy,
                true,
                false,
            )?;
            let preds = &ws.host_argmax_u32[..cur_k];
            stats.block_steps += 1;
            stats.total_draft_tokens += max_draft;
            stats.total_rows_verified += cur_k;
            stats.total_loops_sum += used_loops * cur_k;
            completed_blocks += 1;
            if completed_blocks == 1 {
                stats.bg_after_step1 = snapshot_metal_stats().0;
            }

            let mut accepted = 0usize;
            let mut hit_stop = false;
            while accepted < max_draft {
                let pred = preds[accepted] as usize;
                if pred != block_ids[accepted + 1] as usize {
                    break;
                }
                if is_stop_token(&self.config.base, cfg, pred) {
                    hit_stop = true;
                    break;
                }
                generated.push(pred);
                history.push(pred);
                accepted += 1;
                if generated.len() >= cfg.max_new_tokens {
                    hit_stop = true;
                    break;
                }
            }
            stats.total_accepted_tokens += accepted;
            pos += accepted + 1;
            if hit_stop {
                break;
            }
            let bonus = preds[accepted] as usize;
            if is_stop_token(&self.config.base, cfg, bonus) {
                break;
            }
            generated.push(bonus);
            history.push(bonus);
            cur_tok = bonus;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_exp_confidence_matches_exact_f64_softmax_and_handles_edge_values() {
        let logits = vec![-100.0_f32, -20.0, 2.0, 3.5, 1.0, f32::NAN, 3.1, -50.0, 10.0];
        let (tok, conf) = row_argmax_and_confidence_f32(&logits, Some(8));
        assert_eq!(tok, 3);
        let max_v = 3.5_f64;
        let sum_exp: f64 = logits
            .iter()
            .enumerate()
            .filter(|&(i, v)| i != 8 && !v.is_nan())
            .map(|(_, &v)| ((v as f64) - max_v).exp())
            .sum();
        let exact = (1.0 / sum_exp) as f32;
        assert!(
            (conf - exact).abs() < 1e-5,
            "bounded exp confidence {conf} diverged from exact {exact}"
        );

        let all_bad = vec![f32::NEG_INFINITY, f32::NAN, f32::INFINITY];
        let (idx_bad, conf_bad) = row_argmax_and_confidence_f32(&all_bad, Some(0));
        assert_eq!(idx_bad, 1);
        assert_eq!(conf_bad, 0.0);

        let only_nan = vec![f32::NAN, f32::NAN];
        let (idx_nan, conf_nan) = row_argmax_and_confidence_f32(&only_nan, Some(0));
        assert_eq!(idx_nan, 1);
        assert_eq!(conf_nan, 0.0);
    }

    #[test]
    fn excluding2_and_parallel_adj_dup_guard_work() {
        let logits = [1.0_f32, 9.0, 5.0, 3.0, f32::NAN];
        assert_eq!(row_argmax_f32_excluding2(&logits, Some(1), Some(2)), 3);
        assert_eq!(row_argmax_f32_excluding2(&logits, Some(1), None), 2);
        // Only slot 0 locked at pass start (`mask = 0b0001`).
        let locked_before = 0b0001_u16;
        let locked = [true, true, false, false];
        let block_ids = [10_u32, 42, 0, 0];
        // Slot 2 predicting 42 collides with slot 1 locked in this same pass.
        assert!(is_parallel_adj_dup(
            2,
            42,
            locked_before,
            &locked,
            &block_ids
        ));
        // Slot 2 predicting 7 does not collide.
        assert!(!is_parallel_adj_dup(
            2,
            7,
            locked_before,
            &locked,
            &block_ids
        ));
        // If slot 1 was ALREADY locked before this pass, conditional repeat is allowed.
        assert!(!is_parallel_adj_dup(2, 42, 0b0011_u16, &locked, &block_ids));
        // Slot 1 never collides with anchor slot 0.
        assert!(!is_parallel_adj_dup(
            1,
            10,
            locked_before,
            &locked,
            &block_ids
        ));
    }
}
