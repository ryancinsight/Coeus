//! Lossless looped Jacobi / self-speculative parallel block verification (`JacobiExact`).

use super::{BlockNarConfig, NarLoopCounters};
use crate::generate::{prompt_lookup_draft, GenerationConfig};
use crate::q4_decode::looped::LoopedQ4FusedMetalLm;
use crate::q4_decode::workspace::{is_stop_token, snapshot_metal_stats, LogitMode};

impl LoopedQ4FusedMetalLm {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_jacobi_exact_loop(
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
        let mut jacobi_carry: Vec<usize> = Vec::with_capacity(block_k);
        let mut block_toks: Vec<u32> = Vec::with_capacity(block_k);
        let mut drafts: Vec<usize> = Vec::with_capacity(block_k);
        while generated.len() < cfg.max_new_tokens && pos < self.max_supported_pos() {
            // When log-length attention scaling activates past `rope_table_cap`,
            // `forward_chunk_into` applies `log_length_attention_scale(pos + cur_k)` to all
            // rows; drop to `cur_k = 1` to preserve exact token-for-token AR parity.
            let log_scale_active = self.config.log_length_scale_alpha > 0.0
                && pos.saturating_add(block_k) > self.config.rope_table_cap;
            // Otherwise keep seq_len constant at `block_k` (except right at `max_supported_pos`)
            // so cold runs avoid allocating a new `scratch_by_seq[rem]` + bind groups
            // on the final tail step. Emission guards below enforce exact AR parity.
            let cur_k = if log_scale_active {
                1
            } else {
                block_k.min(self.max_supported_pos().saturating_sub(pos))
            };
            if cur_k == 0 {
                break;
            }
            // Build hybrid draft: [cur_tok, d_1, ..., d_{cur_k - 1}]
            let max_draft = cur_k - 1;
            drafts.clear();
            if max_draft > 0 && nar_cfg.ngram_max > 0 {
                for n in (1..=nar_cfg.ngram_max).rev() {
                    let cand = prompt_lookup_draft(history, n, max_draft);
                    if !cand.is_empty() {
                        drafts.extend_from_slice(&cand);
                        break;
                    }
                }
            }
            if drafts.len() < max_draft && !jacobi_carry.is_empty() {
                for &t in &jacobi_carry {
                    if drafts.len() >= max_draft {
                        break;
                    }
                    drafts.push(t);
                }
            }
            while drafts.len() < max_draft {
                drafts.push(cur_tok);
            }
            block_toks.clear();
            block_toks.push(u32::try_from(cur_tok).map_err(|_| "token id overflow".to_owned())?);
            for &d in &drafts {
                block_toks
                    .push(u32::try_from(d).map_err(|_| "draft token id overflow".to_owned())?);
            }

            let (_out_len, used_loops) = self.forward_chunk_into(
                ws,
                &block_toks,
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
            if stats.block_steps == 1 {
                stats.bg_after_step1 = snapshot_metal_stats().0;
            }

            // Accept longest matching prefix + guaranteed bonus prediction.
            let mut accepted = 0usize;
            let mut hit_stop = false;
            while accepted < max_draft {
                let pred = preds[accepted] as usize;
                if pred != drafts[accepted] {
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

            jacobi_carry.clear();
            for &p in &preds[accepted + 1..] {
                jacobi_carry.push(p as usize);
            }
        }
        Ok(())
    }
}
