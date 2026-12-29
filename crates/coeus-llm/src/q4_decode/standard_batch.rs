use super::standard::Q4FusedMetalLm;
use super::workspace::{
    build_telemetry, empty_telemetry, is_stop_token, snapshot_metal_stats, validate_prompt_u32,
    LogitMode,
};
use super::{Q4BatchedOutput, Q4_MAX_BATCH_SIZE};
use crate::continual::eval::{
    format_probe_prompt, score_answer_probe, AnswerEvalReport, AnswerEvalSuite, ProbeOutcome,
};
use crate::continual::schema::DomainTag;
use crate::generate::{
    sample_next_token_f32, validate_generation_config, GenerationConfig, SpeculativeConfig,
    SplitMix64,
};
use crate::tokenizer::{ChatTemplate, Tokenizer};
use coeus_metal::fused_q4::FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q;
use eunomia::F16;
use std::collections::{BTreeMap, HashSet};
use std::time::Instant;

impl Q4FusedMetalLm {
    /// Generate `B` (`1 <= B <= 32`) equal-length prompts in lockstep, sharing every
    /// quantized weight read across all `B` sequences in a single fused Metal command buffer.
    ///
    /// # Errors
    ///
    /// Returns an error if `prompts.is_empty()`, `prompts.len() > 32`, prompts have
    /// unequal lengths, any token is out of range, or Metal dispatch fails.
    pub fn generate_batched_with_metrics(
        &self,
        prompts: &[&[usize]],
        cfg: &GenerationConfig,
    ) -> Result<Q4BatchedOutput, String> {
        let batch = prompts.len();
        if batch == 0 || batch > Q4_MAX_BATCH_SIZE {
            return Err(format!(
                "Q4 batched decode requires 1 <= batch <= {Q4_MAX_BATCH_SIZE}, got {batch}"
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
                    "Q4 lockstep batched decode requires equal prompt lengths (prompt[0]={prompt_len}, prompt[{b}]={})",
                    p.len()
                ));
            }
        }
        let prompts_u32: Vec<Vec<u32>> = prompts
            .iter()
            .map(|p| validate_prompt_u32(&self.config, self.config.max_position_embeddings, p))
            .collect::<Result<_, _>>()?;

        if cfg.max_new_tokens == 0 {
            return Ok(Q4BatchedOutput {
                sequences: vec![Vec::new(); batch],
                prefill_ms: 0.0,
                total_decode_tokens: 0,
                decode_ms: 0.0,
                aggregate_tok_per_sec: 0.0,
                step_ms: 0.0,
                telemetry: empty_telemetry(self.weight_stats),
            });
        }

        let max_total = prompt_len
            .saturating_add(cfg.max_new_tokens)
            .min(self.config.max_position_embeddings);
        let mut ws_guard = self
            .workspace
            .lock()
            .map_err(|_| "Q4 workspace mutex poisoned".to_owned())?;
        let ws = self.ensure_workspace(&mut ws_guard, batch, max_total)?;

        let use_gpu_greedy =
            cfg.temperature <= 1e-6 && (cfg.repetition_penalty - 1.0).abs() <= 1e-9;
        let vocab = self.config.vocab_size;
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
        let resolve_batch = |ws: &super::workspace::Q4Workspace,
                             out_len: usize,
                             next_toks: &mut [usize],
                             seen: &[HashSet<usize>],
                             lbuf: &mut Vec<f32>,
                             rngs: &mut [SplitMix64],
                             cands: &mut Vec<(usize, f32)>|
         -> Result<(), String> {
            if use_gpu_greedy {
                if out_len < batch {
                    return Err("unexpected truncated argmax output in batched decode".to_owned());
                }
                for (slot, &id) in next_toks
                    .iter_mut()
                    .zip(&ws.host_argmax_u32[..batch])
                {
                    *slot = id as usize;
                }
                Ok(())
            } else {
                if out_len < batch * vocab {
                    return Err("unexpected truncated logits output in batched decode".to_owned());
                }
                if lbuf.len() != vocab {
                    lbuf.resize(vocab, 0.0);
                }
                for b in 0..batch {
                    F16::widen_slice(&ws.host_logits_f16[b * vocab..(b + 1) * vocab], lbuf);
                    next_toks[b] = sample_next_token_f32(lbuf, &seen[b], cfg, &mut rngs[b], cands)?;
                }
                Ok(())
            }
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
            let out_len = self.forward_chunk_into(
                ws,
                &chunk_tokens,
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
        resolve_batch(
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
            let tok = next_toks[b];
            if is_stop_token(&self.config, cfg, tok) {
                finished[b] = true;
            } else {
                sequences[b].push(tok);
                seen[b].insert(tok);
            }
        }

        let (bg_before, sp_before) = snapshot_metal_stats();
        let mut bg_after_step1 = bg_before;
        let decode_start = Instant::now();
        let mut total_decode_tokens = 0usize;
        let mut decode_steps = 0usize;
        let mut step_u32 = vec![0_u32; batch];

        let mut picked = vec![0usize; batch];
        for (kv_pos, step_idx) in (prompt_len..).zip(1..cfg.max_new_tokens) {
            if finished.iter().all(|&f| f) {
                break;
            }
            if kv_pos >= self.config.max_position_embeddings || kv_pos >= ws.kv_stride {
                break;
            }
            for b in 0..batch {
                step_u32[b] = if finished[b] { 0 } else { next_toks[b] as u32 };
            }
            let out_len = self.forward_chunk_into(
                ws,
                &step_u32,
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
            resolve_batch(
                ws,
                out_len,
                &mut picked,
                &seen,
                &mut logit_buf,
                &mut rngs,
                &mut candidates,
            )?;
            for b in 0..batch {
                if !finished[b] {
                    let tok = picked[b];
                    total_decode_tokens += 1;
                    if is_stop_token(&self.config, cfg, tok) {
                        finished[b] = true;
                    } else {
                        sequences[b].push(tok);
                        seen[b].insert(tok);
                        next_toks[b] = tok;
                    }
                }
            }
        }

        let decode_s = decode_start.elapsed().as_secs_f64();
        let (bg_after, sp_after) = snapshot_metal_stats();
        let decode_ms = decode_s * 1e3;
        let aggregate_tok_per_sec = if decode_s > 0.0 {
            (total_decode_tokens as f64) / decode_s
        } else {
            0.0
        };
        let step_ms = if decode_steps > 0 {
            decode_ms / (decode_steps as f64)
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

        Ok(Q4BatchedOutput {
            sequences,
            prefill_ms,
            total_decode_tokens,
            decode_ms,
            aggregate_tok_per_sec,
            step_ms,
            telemetry,
        })
    }
}

/// Evaluate an [`AnswerEvalSuite`] directly on a fused [`Q4FusedMetalLm`],
/// reusing the pre-allocated workspace across every probe.
///
/// # Errors
///
/// Returns an error string if generation fails on any probe.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_answer_suite_q4(
    model: &Q4FusedMetalLm,
    tokenizer: &dyn Tokenizer,
    template: ChatTemplate,
    suite: &AnswerEvalSuite,
    max_tokens_override: Option<usize>,
    temperature: f64,
    speculative: Option<&SpeculativeConfig>,
) -> Result<AnswerEvalReport, String> {
    let mut stop_token_ids = Vec::new();
    if let Some(eos) = tokenizer.eos_token_id() {
        stop_token_ids.push(eos);
    }

    let mut outcomes = Vec::with_capacity(suite.probes.len());
    let mut domain_counts: BTreeMap<DomainTag, (usize, usize)> = BTreeMap::new();
    let mut total_passed = 0usize;
    let mut tps_sum = 0.0_f64;
    let mut tps_count = 0usize;

    for probe in &suite.probes {
        let prompt_ids = format_probe_prompt(tokenizer, &probe.prompt, template);
        let gen_cfg = GenerationConfig {
            max_new_tokens: max_tokens_override.unwrap_or(probe.max_new_tokens),
            temperature,
            repetition_penalty: 1.0,
            stop_token_ids: stop_token_ids.clone(),
            ..GenerationConfig::default()
        };
        let gen = if let Some(sc) = speculative {
            model
                .generate_speculative_with_metrics(&prompt_ids, &gen_cfg, sc)?
                .speculative
                .generation
        } else {
            model
                .generate_with_metrics(&prompt_ids, &gen_cfg)?
                .generation
        };
        let response = tokenizer.decode(&gen.tokens);
        let (passed, final_answer, failures) = score_answer_probe(probe, &response);
        if passed {
            total_passed += 1;
        }
        let entry = domain_counts.entry(probe.domain).or_insert((0, 0));
        if passed {
            entry.0 += 1;
        }
        entry.1 += 1;
        if gen.tok_per_sec > 0.0 {
            tps_sum += gen.tok_per_sec;
            tps_count += 1;
        }
        outcomes.push(ProbeOutcome {
            id: probe.id.clone(),
            domain: probe.domain,
            passed,
            failures,
            response,
            final_answer,
            tokens_generated: gen.tokens.len(),
            tok_per_sec: gen.tok_per_sec,
        });
    }

    let mut domain_pass_rates = BTreeMap::new();
    for (domain, (pass, total)) in domain_counts {
        let rate = if total == 0 {
            0.0
        } else {
            (pass as f64) / (total as f64)
        };
        domain_pass_rates.insert(domain, rate);
    }
    let total_probes = outcomes.len();
    let overall_pass_rate = if total_probes == 0 {
        0.0
    } else {
        (total_passed as f64) / (total_probes as f64)
    };
    let mean_tok_per_sec = if tps_count == 0 {
        0.0
    } else {
        tps_sum / (tps_count as f64)
    };

    Ok(AnswerEvalReport {
        outcomes,
        domain_pass_rates,
        total_passed,
        total_probes,
        overall_pass_rate,
        mean_tok_per_sec,
    })
}
