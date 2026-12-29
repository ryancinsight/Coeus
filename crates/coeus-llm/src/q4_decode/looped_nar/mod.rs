//! Semi-autoregressive / block-parallel Non-Autoregressive (NAR) decoding for
//! [`LoopedQ4FusedMetalLm`]:
//! - [`BlockNarMode::JacobiExact`]: lossless parallel block verification (`K = 2..=8`)
//!   with hybrid n-gram + Jacobi carry-over drafting — mathematically **100% identical**
//!   to greedy autoregressive decoding (including zero-D2H Full-4D `MoL+MoD+MoH+MoE`).
//! - [`BlockNarMode::BlockDiffusion`]: bidirectional intra-block masked iterative
//!   refinement with confidence-driven per-token locking powered by Hephaestus `0.52.0`
//!   `flash_decode_multi_query_*_bidirectional_into`, followed by a single causal KV
//!   commit pass per finalized block.

mod diffusion;
mod jacobi;

use super::looped::LoopedQ4FusedMetalLm;
use super::workspace::{
    build_telemetry, empty_telemetry, is_stop_token, snapshot_metal_stats, validate_prompt_u32,
    LogitMode,
};
use super::{Q4DecodeTelemetry};
use crate::generate::{validate_generation_config, GenerationConfig, GenerationOutput};
use coeus_metal::fused_q4::{ComputeDevice, FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q};
use std::time::Instant;

/// Block-parallel non-autoregressive decoding mode for [`LoopedQ4FusedMetalLm`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BlockNarMode {
    /// Lossless looped Jacobi / self-speculative parallel block verification.
    /// Guarantees token-for-token parity with greedy autoregressive decoding.
    #[default]
    JacobiExact,
    /// Bidirectional intra-block masked iterative refinement with confidence-gated
    /// per-token locking across refinement passes.
    BlockDiffusion,
}

/// Configuration for block-parallel NAR generation (`block_size` in `2..=8`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlockNarConfig {
    /// Decoding algorithm (`JacobiExact` or `BlockDiffusion`).
    pub mode: BlockNarMode,
    /// Parallel tokens processed per block verification/refinement pass (`2..=8`).
    pub block_size: usize,
    /// Maximum bidirectional refinement passes per block (`BlockDiffusion` only).
    pub max_refinement_steps: usize,
    /// Softmax probability threshold to lock an unlocked token (`BlockDiffusion` only).
    pub confidence_threshold: f32,
    /// Optional mask token ID used to initialize unlocked slots (`BlockDiffusion` only;
    /// defaults to [`crate::config::CausalLmConfig::resolve_nar_mask_token_id`] when `None`).
    pub mask_token_id: Option<usize>,
    /// Maximum prompt/history n-gram length used by `JacobiExact` drafting.
    pub ngram_max: usize,
}

impl Default for BlockNarConfig {
    fn default() -> Self {
        Self {
            mode: BlockNarMode::JacobiExact,
            block_size: 8,
            max_refinement_steps: 4,
            confidence_threshold: 0.85,
            mask_token_id: None,
            ngram_max: 4,
        }
    }
}

/// Output and efficiency metrics returned by [`LoopedQ4FusedMetalLm::generate_block_nar_with_metrics`].
#[derive(Debug, Clone)]
pub struct LoopedQ4BlockNarOutput {
    /// Generated tokens and prefill/decode timings.
    pub generation: GenerationOutput,
    /// Number of block verification / refinement passes executed.
    pub block_steps: usize,
    /// Total speculative draft tokens verified (excluding the guaranteed anchor token).
    pub total_draft_tokens: usize,
    /// Total draft tokens accepted across all steps (excluding the guaranteed anchor token).
    pub total_accepted_tokens: usize,
    /// Mean emitted tokens per forward block pass (`decode_tokens / block_steps`).
    pub mean_tokens_per_step: f64,
    /// Draft acceptance fraction (`total_accepted_tokens / total_draft_tokens`).
    pub acceptance_rate: f64,
    /// Mean recurrent loops executed per verified token row.
    pub avg_loops_per_step: f64,
    /// Packing, allocation, bind-group cache, and bandwidth telemetry.
    pub telemetry: Q4DecodeTelemetry,
}

pub(super) struct NarLoopCounters {
    pub(super) bg_after_step1: coeus_metal::BindGroupCacheStats,
    pub(super) block_steps: usize,
    pub(super) total_draft_tokens: usize,
    pub(super) total_accepted_tokens: usize,
    pub(super) total_rows_verified: usize,
    pub(super) total_loops_sum: usize,
}

fn validate_block_nar_config(nar_cfg: &BlockNarConfig) -> Result<usize, String> {
    if nar_cfg.block_size < 2 || nar_cfg.block_size > FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q {
        return Err(format!(
            "BlockNarConfig block_size ({}) must be in 2..={FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q}",
            nar_cfg.block_size
        ));
    }
    if nar_cfg.max_refinement_steps == 0 {
        return Err("BlockNarConfig max_refinement_steps must be >= 1".to_owned());
    }
    if !nar_cfg.confidence_threshold.is_finite()
        || nar_cfg.confidence_threshold < 0.0
        || nar_cfg.confidence_threshold > 1.0
    {
        return Err(format!(
            "BlockNarConfig confidence_threshold ({}) must be in [0.0, 1.0]",
            nar_cfg.confidence_threshold
        ));
    }
    Ok(nar_cfg.block_size)
}

pub(super) enum NarExecMode {
    JacobiExact,
    BlockDiffusion,
    DiffusionExact,
}

impl LoopedQ4FusedMetalLm {
    fn reset_all_sparse_mol_loop_counts(
        &self,
        ws: &super::workspace::Q4Workspace,
    ) -> Result<(), String> {
        let zeros = vec![0_u32; self.config.num_loops.max(1)];
        for s in ws.scratch_by_seq.iter().flatten() {
            if let Some(ref sd) = s.sparse_depth {
                self.device
                    .write_buffer(&sd.mol_loop_counts_buf, &zeros)
                    .map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    }

    fn read_sparse_mol_extra_loops_across_seqs(
        &self,
        ws: &super::workspace::Q4Workspace,
    ) -> Result<Option<f64>, String> {
        let num_loops = self.config.num_loops;
        if num_loops <= 1
            || !self.config.mol.enabled
            || self.config.mol.exit_threshold >= 1.0
            || !self.can_run_sparse_mol_mod(1, 1, true, false)
        {
            return Ok(None);
        }
        let mut total_extra = 0usize;
        let mut counts = vec![0_u32; num_loops];
        for (seq_len, slot) in ws.scratch_by_seq.iter().enumerate() {
            if seq_len == 0 {
                continue;
            }
            if let Some(sd) = slot.as_ref().and_then(|s| s.sparse_depth.as_ref()) {
                self.device
                    .download(&sd.mol_loop_counts_buf, &mut counts)
                    .map_err(|e| e.to_string())?;
                // Loop 0..num_loops-1 continuation counts sum to extra loops executed.
                let extra: usize = counts[..num_loops - 1].iter().map(|&v| v as usize).sum();
                total_extra += extra;
            }
        }
        Ok(Some(total_extra as f64))
    }

    /// Generate tokens using block-parallel non-autoregressive decoding
    /// ([`BlockNarMode::JacobiExact`] or [`BlockNarMode::BlockDiffusion`]).
    ///
    /// Note: [`BlockNarMode::JacobiExact`] requires greedy decoding
    /// (`temperature <= 1e-6` and `repetition_penalty == 1.0`); non-greedy
    /// configs fall back cleanly to [`Self::generate_with_metrics`].
    /// [`BlockNarMode::BlockDiffusion`] always uses greedy argmax + confidence
    /// locking regardless of sampling fields in `cfg`.
    ///
    /// # Errors
    ///
    /// Returns an error on invalid prompt/config or Metal dispatch failure.
    pub fn generate_block_nar_with_metrics(
        &self,
        prompt_ids: &[usize],
        cfg: &GenerationConfig,
        nar_cfg: &BlockNarConfig,
    ) -> Result<LoopedQ4BlockNarOutput, String> {
        let exec_mode = match nar_cfg.mode {
            BlockNarMode::JacobiExact => NarExecMode::JacobiExact,
            BlockNarMode::BlockDiffusion => NarExecMode::BlockDiffusion,
        };
        self.generate_block_nar_internal(prompt_ids, cfg, nar_cfg, exec_mode)
    }

    /// Generate tokens using lossless verified `BlockDiffusion` (`DiffusionExact`):
    /// drafts `K - 1` tokens with `1..=max_refinement_steps` bidirectional masked
    /// passes and verifies them with a single causal pass, guaranteeing **100%
    /// token-for-token parity** with greedy autoregressive decoding.
    ///
    /// Non-greedy configs fall back cleanly to [`Self::generate_with_metrics`].
    ///
    /// # Errors
    ///
    /// Returns an error on invalid prompt/config or Metal dispatch failure.
    pub fn generate_block_diffusion_verified_with_metrics(
        &self,
        prompt_ids: &[usize],
        cfg: &GenerationConfig,
        nar_cfg: &BlockNarConfig,
    ) -> Result<LoopedQ4BlockNarOutput, String> {
        self.generate_block_nar_internal(prompt_ids, cfg, nar_cfg, NarExecMode::DiffusionExact)
    }

    fn generate_block_nar_internal(
        &self,
        prompt_ids: &[usize],
        cfg: &GenerationConfig,
        nar_cfg: &BlockNarConfig,
        exec_mode: NarExecMode,
    ) -> Result<LoopedQ4BlockNarOutput, String> {
        let block_k = validate_block_nar_config(nar_cfg)?;
        let prompt_u32 =
            validate_prompt_u32(&self.config.base, self.max_supported_pos(), prompt_ids)?;
        validate_generation_config(cfg)?;

        let is_greedy = cfg.temperature <= 1e-6 && (cfg.repetition_penalty - 1.0).abs() <= 1e-9;
        if matches!(
            exec_mode,
            NarExecMode::JacobiExact | NarExecMode::DiffusionExact
        ) && !is_greedy
        {
            let single = self.generate_with_metrics(prompt_ids, cfg)?;
            let steps = single.generation.decode_tokens;
            return Ok(LoopedQ4BlockNarOutput {
                generation: single.generation,
                block_steps: steps,
                total_draft_tokens: 0,
                total_accepted_tokens: 0,
                mean_tokens_per_step: if steps > 0 { 1.0 } else { 0.0 },
                acceptance_rate: 0.0,
                avg_loops_per_step: single.avg_loops_per_token,
                telemetry: single.telemetry,
            });
        }

        if cfg.max_new_tokens == 0 {
            return Ok(LoopedQ4BlockNarOutput {
                generation: GenerationOutput {
                    tokens: Vec::new(),
                    prefill_ms: 0.0,
                    decode_tokens: 0,
                    decode_ms: 0.0,
                    tok_per_sec: 0.0,
                },
                block_steps: 0,
                total_draft_tokens: 0,
                total_accepted_tokens: 0,
                mean_tokens_per_step: 0.0,
                acceptance_rate: 0.0,
                avg_loops_per_step: 0.0,
                telemetry: empty_telemetry(self.weight_stats),
            });
        }

        let max_total = prompt_u32
            .len()
            .saturating_add(cfg.max_new_tokens)
            .saturating_add(block_k)
            .min(self.max_supported_pos());
        let mut ws_guard = self
            .workspace
            .lock()
            .map_err(|_| "LoopedQ4 workspace mutex poisoned".to_owned())?;
        let ws = self.ensure_workspace(&mut ws_guard, 1, max_total)?;

        let resolved_mask_id = if matches!(
            exec_mode,
            NarExecMode::BlockDiffusion | NarExecMode::DiffusionExact
        ) {
            let vocab = self.config.base.vocab_size;
            Some(match nar_cfg.mask_token_id {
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
            })
        } else {
            None
        };

        let prefill_start = Instant::now();
        let mut pos = 0usize;
        while pos < prompt_u32.len() {
            let chunk = (prompt_u32.len() - pos).min(FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q);
            let is_last = pos + chunk == prompt_u32.len();
            let mode = if is_last {
                // 4-byte GPU-argmax fast-path for all modes; fall back to host logits
                // only if the predicted anchor happens to equal `mask_id`.
                LogitMode::LastTokenOnly { greedy: true }
            } else {
                LogitMode::None
            };
            let _ = self.forward_chunk_into(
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
            pos += chunk;
        }
        let mut cur_tok = ws.host_argmax_u32[0] as usize;
        if let Some(mask_id) = resolved_mask_id {
            if cur_tok == mask_id {
                let vocab = self.config.base.vocab_size;
                if ws.host_logits_f16.len() < vocab {
                    ws.host_logits_f16
                        .resize(vocab, eunomia::F16::from_f32(0.0));
                }
                self.device
                    .download(&ws.last_logits_buf, &mut ws.host_logits_f16[..vocab])
                    .map_err(|e| e.to_string())?;
                if ws.host_row_f32.len() < vocab {
                    ws.host_row_f32.resize(vocab, 0.0);
                }
                eunomia::F16::widen_slice(
                    &ws.host_logits_f16[..vocab],
                    &mut ws.host_row_f32[..vocab],
                );
                cur_tok = diffusion::row_argmax_f32(&ws.host_row_f32[..vocab], Some(mask_id));
            }
        }
        let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1e3;

        if is_stop_token(&self.config.base, cfg, cur_tok) {
            return Ok(LoopedQ4BlockNarOutput {
                generation: GenerationOutput {
                    tokens: Vec::new(),
                    prefill_ms,
                    decode_tokens: 0,
                    decode_ms: 0.0,
                    tok_per_sec: 0.0,
                },
                block_steps: 0,
                total_draft_tokens: 0,
                total_accepted_tokens: 0,
                mean_tokens_per_step: 0.0,
                acceptance_rate: 0.0,
                avg_loops_per_step: 0.0,
                telemetry: empty_telemetry(self.weight_stats),
            });
        }

        let mut history = prompt_ids.to_vec();
        history.push(cur_tok);
        let mut generated = Vec::with_capacity(cfg.max_new_tokens);
        generated.push(cur_tok);

        let (bg_before, sp_before) = snapshot_metal_stats();
        let mut stats = NarLoopCounters {
            bg_after_step1: bg_before,
            block_steps: 0,
            total_draft_tokens: 0,
            total_accepted_tokens: 0,
            total_rows_verified: 0,
            total_loops_sum: 0,
        };

        self.reset_all_sparse_mol_loop_counts(ws)?;
        let decode_start = Instant::now();

        match exec_mode {
            NarExecMode::JacobiExact => self.run_jacobi_exact_loop(
                ws,
                cfg,
                nar_cfg,
                block_k,
                pos,
                cur_tok,
                &mut generated,
                &mut history,
                &mut stats,
            )?,
            NarExecMode::BlockDiffusion => self.run_block_diffusion_loop(
                ws,
                cfg,
                nar_cfg,
                block_k,
                pos,
                cur_tok,
                resolved_mask_id.ok_or("missing resolved mask_id")?,
                &mut generated,
                &mut history,
                &mut stats,
            )?,
            NarExecMode::DiffusionExact => self.run_block_diffusion_verified_loop(
                ws,
                cfg,
                nar_cfg,
                block_k,
                pos,
                cur_tok,
                resolved_mask_id.ok_or("missing resolved mask_id")?,
                &mut generated,
                &mut history,
                &mut stats,
            )?,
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
        let mean_tokens_per_step = if stats.block_steps > 0 {
            (decode_tokens as f64) / (stats.block_steps as f64)
        } else {
            0.0
        };
        let acceptance_rate = if stats.total_draft_tokens > 0 {
            (stats.total_accepted_tokens as f64) / (stats.total_draft_tokens as f64)
        } else {
            0.0
        };
        let mut avg_loops_per_step = if stats.total_rows_verified > 0 {
            (stats.total_loops_sum as f64) / (stats.total_rows_verified as f64)
        } else {
            0.0
        };
        if matches!(
            nar_cfg.mode,
            BlockNarMode::JacobiExact | BlockNarMode::BlockDiffusion
        ) {
            if let Some(extra) = self.read_sparse_mol_extra_loops_across_seqs(ws)? {
                if stats.total_rows_verified > 0 && self.config.mol.enabled {
                    avg_loops_per_step = ((stats.total_rows_verified as f64) + extra)
                        / (stats.total_rows_verified as f64);
                }
            }
        }

        let telemetry = build_telemetry(
            &self.config.base,
            self.weight_stats,
            &self.lm_head,
            bg_before,
            if stats.block_steps >= 1 {
                stats.bg_after_step1
            } else {
                bg_after
            },
            bg_after,
            sp_before,
            sp_after,
            stats.block_steps,
            decode_s,
        );

        Ok(LoopedQ4BlockNarOutput {
            generation: GenerationOutput {
                tokens: generated,
                prefill_ms,
                decode_tokens,
                decode_ms,
                tok_per_sec,
            },
            block_steps: stats.block_steps,
            total_draft_tokens: stats.total_draft_tokens,
            total_accepted_tokens: stats.total_accepted_tokens,
            mean_tokens_per_step,
            acceptance_rate,
            avg_loops_per_step,
            telemetry,
        })
    }
}
