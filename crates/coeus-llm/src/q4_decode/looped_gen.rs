use super::looped::LoopedQ4FusedMetalLm;
use super::looped_adapter::{LoopedQ4BatchedOutput, LoopedQ4GenerationOutput};
use super::workspace::{
    build_telemetry, empty_telemetry, is_stop_token, snapshot_metal_stats, validate_prompt_u32,
    LogitMode, StepOutput,
};
use super::Q4_MAX_BATCH_SIZE;
use crate::generate::{
    sample_next_token_f32, validate_generation_config, GenerationConfig, GenerationOutput,
    SplitMix64,
};
use coeus_metal::fused_q4::FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q;
use eunomia::F16;
use std::collections::HashSet;
use std::time::Instant;

impl LoopedQ4FusedMetalLm {
    /// Run a chunked prefill on `prompt_ids` and return the final token's `f32`
    /// vocabulary logits (`len == vocab_size`).
    ///
    /// Uses soft PonderNet MoL weighting when `config.mol.enabled`, matching
    /// [`crate::looped::LoopedCausalLm::forward_logits_and_aux`].
    ///
    /// # Errors
    ///
    /// Returns an error if `prompt_ids` is empty, contains out-of-range tokens,
    /// exceeds supported RoPE/context length, or Metal dispatch fails.
    pub fn forward_last_logits_f32(&self, prompt_ids: &[usize]) -> Result<Vec<f32>, String> {
        let prompt_u32 =
            validate_prompt_u32(&self.config.base, self.max_supported_pos(), prompt_ids)?;
        let mut ws_guard = self
            .workspace
            .lock()
            .map_err(|_| "LoopedQ4 workspace mutex poisoned".to_owned())?;
        let ws = self.ensure_workspace(&mut ws_guard, 1, prompt_u32.len())?;

        let mut pos = 0usize;
        let mut final_out = StepOutput::None;
        while pos < prompt_u32.len() {
            let chunk = (prompt_u32.len() - pos).min(FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q);
            let is_last = pos + chunk == prompt_u32.len();
            let mode = if is_last {
                LogitMode::LastTokenOnly { greedy: false }
            } else {
                LogitMode::None
            };
            let (out, _) = self.forward_chunk(
                ws,
                &prompt_u32[pos..pos + chunk],
                chunk,
                pos,
                pos,
                pos + chunk,
                mode,
                false,
                false,
            )?;
            if is_last {
                final_out = out;
            }
            pos += chunk;
        }
        let StepOutput::Logits(f16s) = final_out else {
            return Err("LoopedQ4 forward_last_logits_f32 returned no logits".to_owned());
        };
        let vocab = self.config.base.vocab_size;
        let mut logits = vec![0.0_f32; vocab];
        F16::widen_slice(&f16s[..vocab], &mut logits);
        Ok(logits)
    }

    /// Generate tokens autoregressively (`batch = 1`) using fused `Q4Group64` / `Q8Group64`
    /// Metal kernels with Shared-KV, folded `LoopStepAdapter`s, PonderNet MoL early exit,
    /// MoH head routing, and sparse quantized MoE experts.
    ///
    /// # Errors
    ///
    /// Returns an error on invalid prompt/config or Metal dispatch failure.
    pub fn generate_with_metrics(
        &self,
        prompt_ids: &[usize],
        cfg: &GenerationConfig,
    ) -> Result<LoopedQ4GenerationOutput, String> {
        let prompt_u32 =
            validate_prompt_u32(&self.config.base, self.max_supported_pos(), prompt_ids)?;
        validate_generation_config(cfg)?;
        let num_loops = self.config.num_loops;
        let mut loop_exit_histogram = vec![0usize; num_loops];

        if cfg.max_new_tokens == 0 {
            return Ok(LoopedQ4GenerationOutput {
                generation: GenerationOutput {
                    tokens: Vec::new(),
                    prefill_ms: 0.0,
                    decode_tokens: 0,
                    decode_ms: 0.0,
                    tok_per_sec: 0.0,
                },
                avg_loops_per_token: 0.0,
                loop_exit_histogram,
                telemetry: empty_telemetry(self.weight_stats),
            });
        }

        let max_total = prompt_u32
            .len()
            .saturating_add(cfg.max_new_tokens)
            .min(self.max_supported_pos());
        let mut ws_guard = self
            .workspace
            .lock()
            .map_err(|_| "LoopedQ4 workspace mutex poisoned".to_owned())?;
        let ws = self.ensure_workspace(&mut ws_guard, 1, max_total)?;

        let use_gpu_greedy =
            cfg.temperature <= 1e-6 && (cfg.repetition_penalty - 1.0).abs() <= 1e-9;
        let vocab = self.config.base.vocab_size;
        let mut rng = SplitMix64::new(cfg.seed);
        let mut seen_tokens: HashSet<usize> = prompt_ids.iter().copied().collect();
        let mut logit_buf = if use_gpu_greedy {
            Vec::new()
        } else {
            vec![0.0_f32; vocab]
        };
        let mut candidates = Vec::new();
        let mut generated = Vec::with_capacity(cfg.max_new_tokens);

        let resolve_ws = |ws: &mut crate::q4_decode::workspace::Q4Workspace,
                          out_len: usize,
                          seen: &HashSet<usize>,
                          lbuf: &mut Vec<f32>,
                          rng: &mut SplitMix64,
                          cands: &mut Vec<(usize, f32)>|
         -> Result<usize, String> {
            if use_gpu_greedy {
                if out_len < 1 {
                    return Err("LoopedQ4 greedy decode returned empty argmax output".to_owned());
                }
                Ok(ws.host_argmax_u32[0] as usize)
            } else {
                if out_len < vocab {
                    return Err(format!(
                        "LoopedQ4 decode logits length mismatch: expected >= {vocab}, got {out_len}"
                    ));
                }
                if lbuf.len() != vocab {
                    lbuf.resize(vocab, 0.0);
                }
                F16::widen_slice(&ws.host_logits_f16[..vocab], lbuf);
                sample_next_token_f32(lbuf, seen, cfg, rng, cands)
            }
        };

        let prefill_start = Instant::now();
        let mut pos = 0usize;
        let mut first_len = 0usize;
        while pos < prompt_u32.len() {
            let chunk = (prompt_u32.len() - pos).min(FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q);
            let is_last = pos + chunk == prompt_u32.len();
            let mode = if is_last {
                LogitMode::LastTokenOnly {
                    greedy: use_gpu_greedy,
                }
            } else {
                LogitMode::None
            };
            let (out_len, _) = self.forward_chunk_into(
                ws,
                &prompt_u32[pos..pos + chunk],
                chunk,
                pos,
                pos,
                pos + chunk,
                mode,
                false,
                false,
            )?;
            if is_last {
                first_len = out_len;
            }
            pos += chunk;
        }
        let mut next_tok = resolve_ws(
            ws,
            first_len,
            &seen_tokens,
            &mut logit_buf,
            &mut rng,
            &mut candidates,
        )?;
        let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1e3;

        if is_stop_token(&self.config.base, cfg, next_tok) {
            return Ok(LoopedQ4GenerationOutput {
                generation: GenerationOutput {
                    tokens: generated,
                    prefill_ms,
                    decode_tokens: 0,
                    decode_ms: 0.0,
                    tok_per_sec: 0.0,
                },
                avg_loops_per_token: 0.0,
                loop_exit_histogram,
                telemetry: empty_telemetry(self.weight_stats),
            });
        }
        generated.push(next_tok);
        seen_tokens.insert(next_tok);

        let (bg_before, sp_before) = snapshot_metal_stats();
        let mut bg_after_step1 = bg_before;
        let mut decode_steps = 0usize;
        let mut total_decode_loops = 0usize;
        self.reset_sparse_mol_loop_counts(ws)?;
        let decode_start = Instant::now();

        for _ in 1..cfg.max_new_tokens {
            if pos >= max_total {
                break;
            }
            let tok_u32 = u32::try_from(next_tok).map_err(|_| "token id overflow".to_owned())?;
            let (out_len, used_loops) = self.forward_chunk_into(
                ws,
                &[tok_u32],
                1,
                pos,
                pos,
                pos + 1,
                LogitMode::LastTokenOnly {
                    greedy: use_gpu_greedy,
                },
                true,
                false,
            )?;
            pos += 1;
            decode_steps += 1;
            total_decode_loops += used_loops;
            if let Some(slot) = loop_exit_histogram.get_mut(used_loops.saturating_sub(1)) {
                *slot += 1;
            }
            if decode_steps == 1 {
                bg_after_step1 = snapshot_metal_stats().0;
            }
            next_tok = resolve_ws(
                ws,
                out_len,
                &seen_tokens,
                &mut logit_buf,
                &mut rng,
                &mut candidates,
            )?;
            if is_stop_token(&self.config.base, cfg, next_tok) {
                break;
            }
            generated.push(next_tok);
            seen_tokens.insert(next_tok);
        }

        let decode_s = decode_start.elapsed().as_secs_f64();
        let decode_ms = decode_s * 1e3;
        let (bg_after, sp_after) = snapshot_metal_stats();
        let decode_tokens = generated.len().saturating_sub(1);
        let tok_per_sec = if decode_tokens > 0 && decode_s > 0.0 {
            (decode_tokens as f64) / decode_s
        } else {
            0.0
        };
        let mut avg_loops_per_token = if decode_steps > 0 {
            (total_decode_loops as f64) / (decode_steps as f64)
        } else {
            0.0
        };
        if let Some((avg, hist)) = self.read_sparse_mol_loop_stats(ws, decode_steps, 1)? {
            avg_loops_per_token = avg;
            loop_exit_histogram = hist;
        }
        let telemetry = build_telemetry(
            &self.config.base,
            self.weight_stats,
            &self.lm_head,
            bg_before,
            if decode_steps >= 1 {
                bg_after_step1
            } else {
                bg_after
            },
            bg_after,
            sp_before,
            sp_after,
            decode_steps,
            decode_s,
        );

        Ok(LoopedQ4GenerationOutput {
            generation: GenerationOutput {
                tokens: generated,
                prefill_ms,
                decode_tokens,
                decode_ms,
                tok_per_sec,
            },
            avg_loops_per_token,
            loop_exit_histogram,
            telemetry,
        })
    }

    /// Generate `B` (`1 <= B <= 32`) equal-length prompts in lockstep, sharing every
    /// quantized weight read across all `B` sequences in a fused Metal command buffer.
    ///
    /// # Errors
    ///
    /// Returns an error if `prompts.is_empty()`, `prompts.len() > 32`, prompts have
    /// unequal lengths, any token is out of range, or Metal dispatch fails.
    pub fn generate_batched_with_metrics(
        &self,
        prompts: &[&[usize]],
        cfg: &GenerationConfig,
    ) -> Result<LoopedQ4BatchedOutput, String> {
        let batch = prompts.len();
        if batch == 0 || batch > Q4_MAX_BATCH_SIZE {
            return Err(format!(
                "LoopedQ4 batched decode requires 1 <= batch <= {Q4_MAX_BATCH_SIZE}, got {batch}"
            ));
        }
        validate_generation_config(cfg)?;
        let prompt_len = prompts[0].len();
        if prompt_len == 0 {
            return Err("prompt_ids must be non-empty".to_owned());
        }
        for (b, p) in prompts.iter().enumerate() {
            if p.len() != prompt_len {
                return Err(format!(
                    "LoopedQ4 lockstep batched decode requires equal prompt lengths (prompt[0]={prompt_len}, prompt[{b}]={})",
                    p.len()
                ));
            }
        }
        let max_pos = self.max_supported_pos();
        let prompts_u32: Vec<Vec<u32>> = prompts
            .iter()
            .map(|p| validate_prompt_u32(&self.config.base, max_pos, p))
            .collect::<Result<_, _>>()?;

        if cfg.max_new_tokens == 0 {
            return Ok(LoopedQ4BatchedOutput {
                sequences: vec![Vec::new(); batch],
                prefill_ms: 0.0,
                total_decode_tokens: 0,
                decode_ms: 0.0,
                aggregate_tok_per_sec: 0.0,
                step_ms: 0.0,
                avg_loops_per_step: 0.0,
                telemetry: empty_telemetry(self.weight_stats),
            });
        }

        let max_total = prompt_len.saturating_add(cfg.max_new_tokens).min(max_pos);
        let mut ws_guard = self
            .workspace
            .lock()
            .map_err(|_| "LoopedQ4 workspace mutex poisoned".to_owned())?;
        let ws = self.ensure_workspace(&mut ws_guard, batch, max_total)?;

        let use_gpu_greedy =
            cfg.temperature <= 1e-6 && (cfg.repetition_penalty - 1.0).abs() <= 1e-9;
        let vocab = self.config.base.vocab_size;
        let mut rngs: Vec<SplitMix64> = (0_u64..)
            .take(batch)
            .map(|b| SplitMix64::with_index(cfg.seed, b))
            .collect();
        let mut seen: Vec<HashSet<usize>> = prompts
            .iter()
            .map(|p| p.iter().copied().collect())
            .collect();
        let mut logit_buf = if use_gpu_greedy {
            Vec::new()
        } else {
            vec![0.0_f32; vocab]
        };
        let mut candidates = Vec::new();
        let mut sequences: Vec<Vec<usize>> = (0..batch)
            .map(|_| Vec::with_capacity(cfg.max_new_tokens))
            .collect();
        let mut finished = vec![false; batch];

        let mut next_toks = vec![0usize; batch];
        let resolve_batch_ws = |ws: &crate::q4_decode::workspace::Q4Workspace,
                                out_len: usize,
                                dst: &mut [usize],
                                seen: &[HashSet<usize>],
                                lbuf: &mut Vec<f32>,
                                rngs: &mut [SplitMix64],
                                cands: &mut Vec<(usize, f32)>|
         -> Result<(), String> {
            if use_gpu_greedy {
                if out_len < batch {
                    return Err(format!(
                        "LoopedQ4 batched argmax length mismatch: expected >= {batch}, got {out_len}"
                    ));
                }
                for (dst_slot, &tok) in dst.iter_mut().zip(&ws.host_argmax_u32).take(batch) {
                    *dst_slot = tok as usize;
                }
            } else {
                let needed = batch
                    .checked_mul(vocab)
                    .ok_or_else(|| "batched logits length overflow".to_owned())?;
                if out_len < needed {
                    return Err(format!(
                        "LoopedQ4 batched logits length mismatch: expected >= {needed}, got {out_len}"
                    ));
                }
                if lbuf.len() != vocab {
                    lbuf.resize(vocab, 0.0);
                }
                for b in 0..batch {
                    F16::widen_slice(&ws.host_logits_f16[b * vocab..(b + 1) * vocab], lbuf);
                    dst[b] = sample_next_token_f32(lbuf, &seen[b], cfg, &mut rngs[b], cands)?;
                }
            }
            Ok(())
        };

        let prefill_start = Instant::now();
        let mut pos = 0usize;
        let mut chunk_tokens = Vec::with_capacity(batch * FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q);
        let mut first_len = 0usize;
        while pos < prompt_len {
            let chunk = (prompt_len - pos).min(FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q);
            let is_last = pos + chunk == prompt_len;
            chunk_tokens.clear();
            for p in &prompts_u32 {
                chunk_tokens.extend_from_slice(&p[pos..pos + chunk]);
            }
            let mode = if is_last {
                LogitMode::LastTokenOnly {
                    greedy: use_gpu_greedy,
                }
            } else {
                LogitMode::None
            };
            let (out_len, _) = self.forward_chunk_into(
                ws,
                &chunk_tokens,
                chunk,
                pos,
                pos,
                pos + chunk,
                mode,
                false,
                false,
            )?;
            if is_last {
                first_len = out_len;
            }
            pos += chunk;
        }
        resolve_batch_ws(
            ws,
            first_len,
            &mut next_toks,
            &seen,
            &mut logit_buf,
            &mut rngs,
            &mut candidates,
        )?;
        let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1e3;

        for b in 0..batch {
            if is_stop_token(&self.config.base, cfg, next_toks[b]) {
                finished[b] = true;
            } else {
                sequences[b].push(next_toks[b]);
                seen[b].insert(next_toks[b]);
            }
        }

        let (bg_before, sp_before) = snapshot_metal_stats();
        let mut bg_after_step1 = bg_before;
        let mut decode_steps = 0usize;
        let mut total_decode_tokens = 0usize;
        let mut total_decode_loops = 0usize;
        let mut step_toks = vec![0u32; batch];
        self.reset_sparse_mol_loop_counts(ws)?;
        let decode_start = Instant::now();

        for _ in 1..cfg.max_new_tokens {
            if finished.iter().all(|&f| f) || pos >= max_total {
                break;
            }
            for b in 0..batch {
                step_toks[b] = u32::try_from(next_toks[b])
                    .map_err(|_| "token id overflow in batched decode".to_owned())?;
            }
            let (out_len, used_loops) = self.forward_chunk_into(
                ws,
                &step_toks,
                1,
                pos,
                pos,
                pos + 1,
                LogitMode::LastTokenOnly {
                    greedy: use_gpu_greedy,
                },
                true,
                false,
            )?;
            pos += 1;
            decode_steps += 1;
            total_decode_loops += used_loops;
            if decode_steps == 1 {
                bg_after_step1 = snapshot_metal_stats().0;
            }
            resolve_batch_ws(
                ws,
                out_len,
                &mut next_toks,
                &seen,
                &mut logit_buf,
                &mut rngs,
                &mut candidates,
            )?;
            for b in 0..batch {
                if !finished[b] {
                    if is_stop_token(&self.config.base, cfg, next_toks[b]) {
                        finished[b] = true;
                    } else {
                        sequences[b].push(next_toks[b]);
                        seen[b].insert(next_toks[b]);
                        total_decode_tokens += 1;
                    }
                }
            }
        }

        let decode_s = decode_start.elapsed().as_secs_f64();
        let decode_ms = decode_s * 1e3;
        let (bg_after, sp_after) = snapshot_metal_stats();
        let aggregate_tok_per_sec = if total_decode_tokens > 0 && decode_s > 0.0 {
            (total_decode_tokens as f64) / decode_s
        } else {
            0.0
        };
        let step_ms = if decode_steps > 0 {
            decode_ms / (decode_steps as f64)
        } else {
            0.0
        };
        let mut avg_loops_per_step = if decode_steps > 0 {
            (total_decode_loops as f64) / (decode_steps as f64)
        } else {
            0.0
        };
        if let Some((avg, _)) = self.read_sparse_mol_loop_stats(ws, decode_steps, batch)? {
            avg_loops_per_step = avg;
        }
        let telemetry = build_telemetry(
            &self.config.base,
            self.weight_stats,
            &self.lm_head,
            bg_before,
            if decode_steps >= 1 {
                bg_after_step1
            } else {
                bg_after
            },
            bg_after,
            sp_before,
            sp_after,
            decode_steps,
            decode_s,
        );

        Ok(LoopedQ4BatchedOutput {
            sequences,
            prefill_ms,
            total_decode_tokens,
            decode_ms,
            aggregate_tok_per_sec,
            step_ms,
            avg_loops_per_step,
            telemetry,
        })
    }
}
