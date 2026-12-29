use super::standard::Q4FusedMetalLm;
use super::workspace::{
    build_telemetry, empty_telemetry, is_stop_token, snapshot_metal_stats, validate_prompt_u32,
    LogitMode,
};
use super::{Q4GenerationOutput, Q4SpeculativeOutput};
use crate::generate::{
    prompt_lookup_draft, sample_next_token_f32, validate_generation_config, GenerationConfig,
    GenerationOutput, SpeculativeConfig, SpeculativeGenerationOutput, SplitMix64,
};
use coeus_metal::fused_q4::FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q;
use eunomia::F16;
use std::collections::HashSet;
use std::time::Instant;

impl Q4FusedMetalLm {
    /// Generate tokens autoregressively (`batch = 1`) using fused `Q4Group64` / `Q8Group64`
    /// Metal kernels, returning generated tokens and packing/cache/pool telemetry.
    ///
    /// # Errors
    ///
    /// Returns an error on invalid prompt/config or Metal dispatch failure.
    pub fn generate_with_metrics(
        &self,
        prompt_ids: &[usize],
        cfg: &GenerationConfig,
    ) -> Result<Q4GenerationOutput, String> {
        let prompt_u32 = validate_prompt_u32(
            &self.config,
            self.config.max_position_embeddings,
            prompt_ids,
        )?;
        validate_generation_config(cfg)?;
        if cfg.max_new_tokens == 0 {
            return Ok(Q4GenerationOutput {
                generation: GenerationOutput {
                    tokens: Vec::new(),
                    prefill_ms: 0.0,
                    decode_tokens: 0,
                    decode_ms: 0.0,
                    tok_per_sec: 0.0,
                },
                telemetry: empty_telemetry(self.weight_stats),
            });
        }

        let max_total = prompt_u32
            .len()
            .saturating_add(cfg.max_new_tokens)
            .min(self.config.max_position_embeddings);
        let mut ws_guard = self
            .workspace
            .lock()
            .map_err(|_| "Q4 workspace mutex poisoned".to_owned())?;
        let ws = self.ensure_workspace(&mut ws_guard, 1, max_total)?;

        let use_gpu_greedy =
            cfg.temperature <= 1e-6 && (cfg.repetition_penalty - 1.0).abs() <= 1e-9;
        let vocab = self.config.vocab_size;
        let mut rng = SplitMix64::new(cfg.seed);
        let mut seen_tokens: HashSet<usize> = prompt_ids.iter().copied().collect();
        let mut logit_buf = if use_gpu_greedy {
            Vec::new()
        } else {
            vec![0.0_f32; vocab]
        };
        let mut candidates = Vec::new();
        let mut generated = Vec::with_capacity(cfg.max_new_tokens);

        let resolve = |ws: &super::workspace::Q4Workspace,
                       out_len: usize,
                       seen: &HashSet<usize>,
                       lbuf: &mut Vec<f32>,
                       rng: &mut SplitMix64,
                       cands: &mut Vec<(usize, f32)>|
         -> Result<usize, String> {
            if use_gpu_greedy {
                if out_len == 0 {
                    return Err("unexpected empty argmax output".to_owned());
                }
                Ok(ws.host_argmax_u32[0] as usize)
            } else {
                if out_len < vocab {
                    return Err("unexpected truncated logits output".to_owned());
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
                first_len = out_len;
            }
            pos += chunk;
        }
        let mut next_tok = resolve(
            ws,
            first_len,
            &seen_tokens,
            &mut logit_buf,
            &mut rng,
            &mut candidates,
        )?;
        let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1e3;

        if is_stop_token(&self.config, cfg, next_tok) {
            return Ok(Q4GenerationOutput {
                generation: GenerationOutput {
                    tokens: generated,
                    prefill_ms,
                    decode_tokens: 0,
                    decode_ms: 0.0,
                    tok_per_sec: 0.0,
                },
                telemetry: empty_telemetry(self.weight_stats),
            });
        }
        generated.push(next_tok);
        seen_tokens.insert(next_tok);

        let (bg_before, sp_before) = snapshot_metal_stats();
        let mut bg_after_step1 = bg_before;
        let decode_start = Instant::now();
        let mut decode_tokens = 0usize;
        let mut decode_steps = 0usize;

        for (kv_pos, step_idx) in (prompt_u32.len()..).zip(1..cfg.max_new_tokens) {
            if kv_pos >= self.config.max_position_embeddings || kv_pos >= ws.kv_stride {
                break;
            }
            let tok_u32 = [next_tok as u32];
            let out_len = self.forward_chunk_into(
                ws,
                &tok_u32,
                1,
                kv_pos,
                kv_pos,
                kv_pos + 1,
                LogitMode::LastTokenOnly {
                    greedy: use_gpu_greedy,
                },
            )?;
            decode_steps += 1;
            if step_idx == 1 {
                bg_after_step1 = snapshot_metal_stats().0;
            }
            next_tok = resolve(
                ws,
                out_len,
                &seen_tokens,
                &mut logit_buf,
                &mut rng,
                &mut candidates,
            )?;
            decode_tokens += 1;
            if is_stop_token(&self.config, cfg, next_tok) {
                break;
            }
            generated.push(next_tok);
            seen_tokens.insert(next_tok);
        }

        let decode_s = decode_start.elapsed().as_secs_f64();
        let (bg_after, sp_after) = snapshot_metal_stats();
        let decode_ms = decode_s * 1e3;
        let tok_per_sec = if decode_s > 0.0 {
            (decode_tokens as f64) / decode_s
        } else {
            0.0
        };
        let telemetry = build_telemetry(
            &self.config,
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

        Ok(Q4GenerationOutput {
            generation: GenerationOutput {
                tokens: generated,
                prefill_ms,
                decode_tokens,
                decode_ms,
                tok_per_sec,
            },
            telemetry,
        })
    }

    /// Lossless prompt-lookup speculative decoding on fused `Q4Group64` / `Q8Group64` Metal.
    ///
    /// # Errors
    ///
    /// Returns an error on invalid config/prompt or Metal dispatch failure.
    pub fn generate_speculative_with_metrics(
        &self,
        prompt_ids: &[usize],
        cfg: &GenerationConfig,
        spec_cfg: &SpeculativeConfig,
    ) -> Result<Q4SpeculativeOutput, String> {
        if spec_cfg.draft_tokens == 0 {
            return Err("speculative draft_tokens must be >= 1".to_owned());
        }
        let is_greedy = cfg.temperature <= 1e-6 && (cfg.repetition_penalty - 1.0).abs() <= 1e-9;
        if !is_greedy {
            let single = self.generate_with_metrics(prompt_ids, cfg)?;
            return Ok(Q4SpeculativeOutput {
                speculative: SpeculativeGenerationOutput {
                    generation: single.generation,
                    draft_proposed: 0,
                    draft_accepted: 0,
                    verify_steps: 0,
                    acceptance_rate: 0.0,
                },
                telemetry: single.telemetry,
            });
        }

        let prompt_u32 = validate_prompt_u32(
            &self.config,
            self.config.max_position_embeddings,
            prompt_ids,
        )?;
        validate_generation_config(cfg)?;
        if cfg.max_new_tokens == 0 {
            return Ok(Q4SpeculativeOutput {
                speculative: SpeculativeGenerationOutput {
                    generation: GenerationOutput {
                        tokens: Vec::new(),
                        prefill_ms: 0.0,
                        decode_tokens: 0,
                        decode_ms: 0.0,
                        tok_per_sec: 0.0,
                    },
                    draft_proposed: 0,
                    draft_accepted: 0,
                    verify_steps: 0,
                    acceptance_rate: 0.0,
                },
                telemetry: empty_telemetry(self.weight_stats),
            });
        }

        let max_draft = spec_cfg
            .draft_tokens
            .min(FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q - 1);
        let max_total = prompt_u32
            .len()
            .saturating_add(cfg.max_new_tokens)
            .saturating_add(max_draft)
            .min(self.config.max_position_embeddings);
        let mut ws_guard = self
            .workspace
            .lock()
            .map_err(|_| "Q4 workspace mutex poisoned".to_owned())?;
        let ws = self.ensure_workspace(&mut ws_guard, 1, max_total)?;

        let prefill_start = Instant::now();
        let mut pos = 0usize;
        let mut first_tok = 0usize;
        while pos < prompt_u32.len() {
            let chunk = (prompt_u32.len() - pos).min(FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q);
            let is_last = pos + chunk == prompt_u32.len();
            let mode = if is_last {
                LogitMode::LastTokenOnly { greedy: true }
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
                if out_len == 0 {
                    return Err("unexpected empty argmax output in speculative prefill".to_owned());
                }
                first_tok = ws.host_argmax_u32[0] as usize;
            }
            pos += chunk;
        }
        let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1e3;

        let mut generated = Vec::with_capacity(cfg.max_new_tokens);
        if is_stop_token(&self.config, cfg, first_tok) {
            return Ok(Q4SpeculativeOutput {
                speculative: SpeculativeGenerationOutput {
                    generation: GenerationOutput {
                        tokens: generated,
                        prefill_ms,
                        decode_tokens: 0,
                        decode_ms: 0.0,
                        tok_per_sec: 0.0,
                    },
                    draft_proposed: 0,
                    draft_accepted: 0,
                    verify_steps: 0,
                    acceptance_rate: 0.0,
                },
                telemetry: empty_telemetry(self.weight_stats),
            });
        }
        generated.push(first_tok);
        let mut history: Vec<usize> = Vec::with_capacity(prompt_ids.len() + cfg.max_new_tokens);
        history.extend_from_slice(prompt_ids);
        history.push(first_tok);

        let (bg_before, sp_before) = snapshot_metal_stats();
        let mut bg_after_step1 = bg_before;
        let decode_start = Instant::now();
        let mut kv_pos = prompt_u32.len();
        let mut current_tok = first_tok;
        let mut decode_tokens = 0usize;
        let mut decode_steps = 0usize;
        let mut draft_proposed = 0usize;
        let mut draft_accepted = 0usize;
        let mut verify_steps = 0usize;
        let mut verify_buf = Vec::with_capacity(FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q);

        while generated.len() < cfg.max_new_tokens {
            let max_kv_room = self
                .config
                .max_position_embeddings
                .min(ws.kv_stride)
                .saturating_sub(kv_pos);
            if max_kv_room == 0 {
                break;
            }
            let remaining = cfg.max_new_tokens - generated.len();
            let allowed_draft = max_draft
                .min(remaining.saturating_sub(1))
                .min(max_kv_room.saturating_sub(1));
            let draft = if allowed_draft > 0 {
                prompt_lookup_draft(&history, spec_cfg.ngram_size, allowed_draft)
            } else {
                Vec::new()
            };

            if draft.is_empty() {
                let tok_u32 = [current_tok as u32];
                let out_len = self.forward_chunk_into(
                    ws,
                    &tok_u32,
                    1,
                    kv_pos,
                    kv_pos,
                    kv_pos + 1,
                    LogitMode::LastTokenOnly { greedy: true },
                )?;
                kv_pos += 1;
                decode_steps += 1;
                if decode_steps == 1 {
                    bg_after_step1 = snapshot_metal_stats().0;
                }
                if out_len == 0 {
                    return Err("unexpected empty argmax output in speculative step".to_owned());
                }
                let next_tok = ws.host_argmax_u32[0] as usize;
                decode_tokens += 1;
                if is_stop_token(&self.config, cfg, next_tok) {
                    break;
                }
                generated.push(next_tok);
                history.push(next_tok);
                current_tok = next_tok;
                continue;
            }

            let k = draft.len();
            let m = 1 + k;
            draft_proposed += k;
            verify_steps += 1;
            verify_buf.clear();
            verify_buf.push(current_tok as u32);
            for &d_tok in &draft {
                verify_buf.push(d_tok as u32);
            }

            let out_len = self.forward_chunk_into(
                ws,
                &verify_buf,
                m,
                kv_pos,
                kv_pos,
                kv_pos + m,
                LogitMode::AllTokensGreedy,
            )?;
            decode_steps += 1;
            if decode_steps == 1 {
                bg_after_step1 = snapshot_metal_stats().0;
            }
            if out_len < m {
                return Err("unexpected truncated argmax output in speculative verify".to_owned());
            }
            let preds = &ws.host_argmax_u32[..m];

            let mut matched_all = true;
            let mut stopped = false;
            for (j, &d_tok) in draft.iter().enumerate() {
                let p_j = preds[j] as usize;
                decode_tokens += 1;
                if is_stop_token(&self.config, cfg, p_j) {
                    kv_pos += 1 + j;
                    stopped = true;
                    matched_all = false;
                    break;
                }
                generated.push(p_j);
                history.push(p_j);
                if p_j == d_tok {
                    draft_accepted += 1;
                    if generated.len() >= cfg.max_new_tokens {
                        kv_pos += 1 + j;
                        stopped = true;
                        matched_all = false;
                        break;
                    }
                } else {
                    kv_pos += 1 + j;
                    current_tok = p_j;
                    matched_all = false;
                    break;
                }
            }
            if stopped {
                break;
            }
            if matched_all {
                kv_pos += m;
                if generated.len() >= cfg.max_new_tokens {
                    break;
                }
                let bonus = preds[k] as usize;
                decode_tokens += 1;
                if is_stop_token(&self.config, cfg, bonus) {
                    break;
                }
                generated.push(bonus);
                history.push(bonus);
                current_tok = bonus;
            }
        }

        let decode_s = decode_start.elapsed().as_secs_f64();
        let (bg_after, sp_after) = snapshot_metal_stats();
        let decode_ms = decode_s * 1e3;
        let tok_per_sec = if decode_s > 0.0 {
            (decode_tokens as f64) / decode_s
        } else {
            0.0
        };
        let acceptance_rate = if draft_proposed > 0 {
            (draft_accepted as f64) / (draft_proposed as f64)
        } else {
            0.0
        };
        let telemetry = build_telemetry(
            &self.config,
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

        Ok(Q4SpeculativeOutput {
            speculative: SpeculativeGenerationOutput {
                generation: GenerationOutput {
                    tokens: generated,
                    prefill_ms,
                    decode_tokens,
                    decode_ms,
                    tok_per_sec,
                },
                draft_proposed,
                draft_accepted,
                verify_steps,
                acceptance_rate,
            },
            telemetry,
        })
    }
}
