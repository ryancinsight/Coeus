//! Looped / Recurrent-Depth causal language model (`LoopedCausalLm`) with:
//!
//! - **Weight-tied core recurrence**: `prelude -> (core[0..K] + LoopStepAdapter[r, b]) × R -> coda`
//! - **Read-only Shared-KV across loops**: loop `0` populates K/V for every token;
//!   loops `1..R` attend read-only against the exact same cache (zero duplicate KV,
//!   zero holes under early exit).
//! - **MoL (Mixture of Loops)**: differentiable PonderNet/ACT soft halting during
//!   training and hard early-exit decoding with loop-exit histogram telemetry.
//! - **MoD (Mixture of Depths)**: KV-exact fixed-capacity top-`C` prefill routing
//!   preserving causal order via sorted indices and universal matrix gather/scatter
//!   autograd across CPU, WGPU, and Metal.
//! - **1M-context paged/DCA RoPE + chunked prefill** (`prefill_chunked`) and
//!   log-length attention scaling.
//! - **Stage-1 distillation trainer** (`LoopedDistillTrainer`) combining CE + KD +
//!   optional hidden-state taps + `mol_budget_loss` + `mod_aux_loss`.

use crate::config::CausalLmConfig;
use crate::distill::hidden::{
    compute_hidden_distill_loss, HiddenDistillKind, HiddenDistillProjectors,
};
use crate::distill::{HybridDistillationConfig, IGNORE_INDEX};
use crate::generate::{
    copy_logits_to_f32, sample_next_token_f32, validate_generation_config, GenerationConfig,
    SplitMix64,
};
use crate::model::{
    embed_token_ids, project_lm_head_shared, BlockRoutingAux, CausalLm, DecoderBlock,
    MaybeLoraLinear,
};
use coeus_autograd::{
    distillation_kl_loss_dense, distillation_kl_loss_sparse_topk, masked_cross_entropy_loss,
    no_grad_guard, Parameter, Var,
};
use coeus_core::{Float, FloatElement, MoiraiBackend, NumericElement};
use coeus_nn::{
    build_block_bidirectional_attention_mask, build_head_tiered_attention_mask,
    log_length_attention_scale, sigmoid, Embedding, KvCache, Linear, MixtureOfHeadsConfig, Module,
    ModuleError, MoeConfig, MoeUpcycleStrategy, RMSNorm, RotaryEmbedding, SdpAttentionDispatch,
};
use coeus_optim::{AdamW, AdamWParamGroup, Optimizer, SchedulerStrategy, WarmupCosine};
use coeus_tensor::Tensor;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::time::Instant;

/// Strategy for initializing shared `core` blocks from a pretrained [`CausalLm`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoopInitStrategy {
    /// Copy evenly spaced strided teacher layers (`mid_start + b * mid_len / core_blocks`).
    #[default]
    StridedFirst,
    /// Average weights (in `f64`) across each slot's assigned teacher layer group.
    LayerAverage,
    /// Copy a contiguous middle slice of teacher layers into `core`.
    MiddleSlice,
}

/// Configuration for **Mixture of Loops (MoL)** adaptive-depth halting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MolConfig {
    /// Enable adaptive-depth halting gates and budget loss.
    pub enabled: bool,
    /// Target expected number of executed loops during training (`[1, num_loops]`).
    pub target_avg_loops: f64,
    /// Weight on `mean((E[r] - target_avg_loops)^2)` budget loss.
    pub budget_loss_weight: f64,
    /// Cumulative halting probability threshold triggering hard early exit at decode time.
    pub exit_threshold: f64,
    /// Minimum number of loops executed before decode early exit is permitted (`>= 1`).
    pub min_loops: usize,
    /// Use zero-D2H indirect GPU SparseMoL halting & row compaction on Metal decode.
    #[serde(default)]
    pub sparse_decode: bool,
}

impl Default for MolConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            target_avg_loops: 3.0,
            budget_loss_weight: 0.05,
            exit_threshold: 0.85,
            min_loops: 1,
            sparse_decode: false,
        }
    }
}

fn default_mod_decode_threshold() -> f64 {
    0.5
}

fn default_mod_causal_predictor_weight() -> f64 {
    0.1
}

/// Configuration for **Mixture of Depths (MoD)** KV-exact fixed-capacity prefill routing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModConfig {
    /// Enable top-`cap` token routing during prefill (`seq_len >= min_seq_len`).
    pub enabled: bool,
    /// Fraction of tokens routed through heavy compute (`(0.0, 1.0]`).
    pub capacity_ratio: f64,
    /// Minimum prompt/chunk length required before MoD activates.
    pub min_seq_len: usize,
    /// Weight on router MSE load-balance auxiliary loss `mean((sigmoid(s) - is_selected)^2)`.
    pub aux_loss_weight: f64,
    /// Causal sigmoid threshold used during single-token decode (`(0.0, 1.0]`).
    #[serde(default = "default_mod_decode_threshold")]
    pub decode_threshold: f64,
    /// Weight on causal MoD predictor BCE loss against top-`C` prefill selection (`>= 0.0`).
    #[serde(default = "default_mod_causal_predictor_weight")]
    pub causal_predictor_weight: f64,
    /// Use zero-D2H indirect GPU SparseMoD token routing on Metal decode.
    #[serde(default)]
    pub sparse_decode: bool,
}

impl Default for ModConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            capacity_ratio: 0.5,
            min_seq_len: 8,
            aux_loss_weight: 0.02,
            decode_threshold: default_mod_decode_threshold(),
            causal_predictor_weight: default_mod_causal_predictor_weight(),
            sparse_decode: false,
        }
    }
}

/// Architecture configuration for [`LoopedCausalLm`].
#[derive(Debug, Clone, PartialEq)]
pub struct LoopedConfig {
    /// Base decoder-block architecture (hidden width, heads, vocab, RoPE scaling, etc.).
    pub base: CausalLmConfig,
    /// Number of unshared leading decoder blocks executed once before the loop.
    pub prelude_layers: usize,
    /// Number of unique decoder blocks inside the recurrent core.
    pub core_blocks: usize,
    /// Maximum number of recurrent passes over `core`.
    pub num_loops: usize,
    /// Number of unshared trailing decoder blocks executed once after the loop.
    pub coda_layers: usize,
    /// Share each core block's KV cache across all loop iterations (`true` = zero duplicate KV).
    pub shared_kv_across_loops: bool,
    /// Inject a gated prelude hidden state into each loop iteration.
    pub use_prelude_injection: bool,
    /// Coefficient `alpha` for [`log_length_attention_scale`] (`0.0` disables).
    pub log_length_scale_alpha: f64,
    /// Maximum rows materialized in the device RoPE `cos`/`sin` table.
    pub rope_table_cap: usize,
    /// Mixture-of-Loops adaptive halting settings.
    pub mol: MolConfig,
    /// Mixture-of-Depths prefill routing settings.
    pub mod_cfg: ModConfig,
    /// Optional stability-focused Mixture-of-Heads (MoH) attention routing configuration.
    pub moh: Option<MixtureOfHeadsConfig>,
    /// Optional stability-focused Sparse Mixture-of-Experts (MoE) FFN configuration.
    pub moe: Option<MoeConfig>,
    /// Upcycling strategy used when converting a dense MLP into [`Self::moe`].
    pub moe_upcycle: MoeUpcycleStrategy,
}

impl LoopedConfig {
    /// Total effective transformer depth (`prelude + core_blocks * num_loops + coda`).
    #[must_use]
    pub fn effective_layers(&self) -> usize {
        self.prelude_layers + self.core_blocks * self.num_loops + self.coda_layers
    }

    /// Number of unique physical decoder blocks held in memory.
    #[must_use]
    pub fn unique_blocks(&self) -> usize {
        self.prelude_layers + self.core_blocks + self.coda_layers
    }

    /// Validate structural and hyperparameter invariants for scratch or teacher conversion.
    ///
    /// # Errors
    ///
    /// Returns a descriptive error string if any field is out of range.
    pub fn validate(&self) -> Result<(), String> {
        self.base.validate().map_err(|e| e.to_string())?;
        if self.core_blocks == 0 {
            return Err("LoopedConfig requires core_blocks >= 1".to_owned());
        }
        if self.num_loops == 0 {
            return Err("LoopedConfig requires num_loops >= 1".to_owned());
        }
        if self.rope_table_cap == 0 {
            return Err("LoopedConfig requires rope_table_cap >= 1".to_owned());
        }
        if !self.log_length_scale_alpha.is_finite() || self.log_length_scale_alpha < 0.0 {
            return Err(format!(
                "log_length_scale_alpha must be finite and >= 0, got {}",
                self.log_length_scale_alpha
            ));
        }
        if !self.mol.exit_threshold.is_finite()
            || self.mol.exit_threshold <= 0.0
            || self.mol.exit_threshold > 1.0
        {
            return Err(format!(
                "mol.exit_threshold must be in (0.0, 1.0], got {}",
                self.mol.exit_threshold
            ));
        }
        if self.mol.min_loops == 0 || self.mol.min_loops > self.num_loops {
            return Err(format!(
                "mol.min_loops ({}) must be in 1..={}",
                self.mol.min_loops, self.num_loops
            ));
        }
        if !self.mol.target_avg_loops.is_finite()
            || self.mol.target_avg_loops < 1.0
            || self.mol.target_avg_loops > <f64 as FloatElement>::from_count(self.num_loops)
        {
            return Err(format!(
                "mol.target_avg_loops ({}) must be in [1.0, {}]",
                self.mol.target_avg_loops, self.num_loops
            ));
        }
        if !self.mol.budget_loss_weight.is_finite() || self.mol.budget_loss_weight < 0.0 {
            return Err(format!(
                "mol.budget_loss_weight must be finite and >= 0, got {}",
                self.mol.budget_loss_weight
            ));
        }
        if !self.mod_cfg.capacity_ratio.is_finite()
            || self.mod_cfg.capacity_ratio <= 0.0
            || self.mod_cfg.capacity_ratio > 1.0
        {
            return Err(format!(
                "mod_cfg.capacity_ratio must be in (0.0, 1.0], got {}",
                self.mod_cfg.capacity_ratio
            ));
        }
        if !self.mod_cfg.aux_loss_weight.is_finite() || self.mod_cfg.aux_loss_weight < 0.0 {
            return Err(format!(
                "mod_cfg.aux_loss_weight must be finite and >= 0, got {}",
                self.mod_cfg.aux_loss_weight
            ));
        }
        if !self.mod_cfg.decode_threshold.is_finite()
            || self.mod_cfg.decode_threshold <= 0.0
            || self.mod_cfg.decode_threshold > 1.0
        {
            return Err(format!(
                "mod_cfg.decode_threshold must be in (0.0, 1.0], got {}",
                self.mod_cfg.decode_threshold
            ));
        }
        if !self.mod_cfg.causal_predictor_weight.is_finite()
            || self.mod_cfg.causal_predictor_weight < 0.0
        {
            return Err(format!(
                "mod_cfg.causal_predictor_weight must be finite and >= 0, got {}",
                self.mod_cfg.causal_predictor_weight
            ));
        }
        if let Some(ref moh) = self.moh {
            moh.validate(self.base.num_attention_heads, self.base.num_key_value_heads)?;
            let total_blocks = self
                .prelude_layers
                .saturating_add(self.core_blocks)
                .saturating_add(self.coda_layers);
            let skipped = moh.skip_first_layers.saturating_add(moh.skip_last_layers);
            if skipped >= total_blocks {
                return Err(format!(
                    "MoH skip_first_layers ({}) + skip_last_layers ({}) must be < total_blocks ({total_blocks})",
                    moh.skip_first_layers, moh.skip_last_layers
                ));
            }
        }
        if let Some(ref moe) = self.moe {
            moe.validate()?;
        }
        Ok(())
    }

    /// Validate compatibility with a teacher stack of `teacher_layers` blocks and dimensions.
    ///
    /// # Errors
    ///
    /// Returns an error string if dimensions disagree or the prelude + core + coda
    /// partition does not fit inside `teacher_layers`.
    pub fn validate_for_teacher_config(&self, teacher: &CausalLmConfig) -> Result<(), String> {
        self.validate_for_teacher(teacher.num_hidden_layers)?;
        if self.base.hidden_size != teacher.hidden_size {
            return Err(format!(
                "hidden_size mismatch: looped={} teacher={}",
                self.base.hidden_size, teacher.hidden_size
            ));
        }
        if self.base.vocab_size != teacher.vocab_size {
            return Err(format!(
                "vocab_size mismatch: looped={} teacher={}",
                self.base.vocab_size, teacher.vocab_size
            ));
        }
        if self.base.num_attention_heads != teacher.num_attention_heads {
            return Err(format!(
                "num_attention_heads mismatch: looped={} teacher={}",
                self.base.num_attention_heads, teacher.num_attention_heads
            ));
        }
        if self.base.num_key_value_heads != teacher.num_key_value_heads {
            return Err(format!(
                "num_key_value_heads mismatch: looped={} teacher={}",
                self.base.num_key_value_heads, teacher.num_key_value_heads
            ));
        }
        if self.base.head_dim != teacher.head_dim {
            return Err(format!(
                "head_dim mismatch: looped={} teacher={}",
                self.base.head_dim, teacher.head_dim
            ));
        }
        if self.base.tie_word_embeddings != teacher.tie_word_embeddings {
            return Err(format!(
                "tie_word_embeddings mismatch: looped={} teacher={}",
                self.base.tie_word_embeddings, teacher.tie_word_embeddings
            ));
        }
        Ok(())
    }

    /// Validate compatibility with a teacher stack of `teacher_layers` blocks.
    ///
    /// # Errors
    ///
    /// Returns an error string if the prelude + core + coda partition does not fit.
    pub fn validate_for_teacher(&self, teacher_layers: usize) -> Result<(), String> {
        self.validate()?;
        if self.prelude_layers + self.coda_layers >= teacher_layers {
            return Err(format!(
                "prelude_layers ({}) + coda_layers ({}) must be < teacher_layers ({teacher_layers})",
                self.prelude_layers, self.coda_layers
            ));
        }
        if self.prelude_layers + self.core_blocks + self.coda_layers > teacher_layers {
            return Err(format!(
                "prelude_layers ({}) + core_blocks ({}) + coda_layers ({}) exceeds teacher_layers ({teacher_layers})",
                self.prelude_layers, self.core_blocks, self.coda_layers
            ));
        }
        Ok(())
    }
}

/// Memory and compression statistics comparing a [`LoopedCausalLm`] against its
/// unrolled/teacher equivalent.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoopedMemoryStats {
    /// Number of unique decoder blocks stored in memory.
    pub unique_blocks: usize,
    /// Effective depth when all loops run (`prelude + core_blocks * num_loops + coda`).
    pub effective_layers: usize,
    /// Total parameter count of the unrolled/teacher model.
    pub teacher_params: usize,
    /// Total parameter count of this looped model (including adapters/gates/routers).
    pub looped_params: usize,
    /// Parameter compression ratio (`teacher_params / looped_params`).
    pub param_compression_ratio: f64,
    /// Number of unique KV cache slots allocated.
    pub unique_kv_caches: usize,
    /// Number of KV cache slots required by the unrolled/teacher stack.
    pub teacher_kv_caches: usize,
    /// KV cache compression ratio (`teacher_kv_caches / unique_kv_caches`).
    pub kv_compression_ratio: f64,
    /// Total bytes occupied by the device RoPE `cos`/`sin`/`cos_half`/`sin_half` tables.
    pub rope_table_bytes: usize,
}

/// Output and runtime telemetry produced by [`LoopedCausalLm::generate_with_metrics`].
#[derive(Debug, Clone)]
pub struct LoopedGenerationOutput {
    /// Newly generated token IDs (excluding the prompt).
    pub token_ids: Vec<usize>,
    /// Wall-clock prefill duration in milliseconds.
    pub prefill_ms: f64,
    /// Wall-clock incremental decode duration in milliseconds.
    pub decode_ms: f64,
    /// Number of incremental decode steps executed.
    pub decode_tokens: usize,
    /// Pure incremental decode throughput (tokens/sec).
    pub tok_per_sec: f64,
    /// Mean number of loops executed per decode token.
    pub avg_loops_per_token: f64,
    /// Histogram of decode token exits indexed by 0-based loop index (`len == num_loops`).
    pub loop_exit_histogram: Vec<usize>,
    /// Percentage of prefill `(block, loop, token)` slots skipped by MoD routing.
    pub mod_tokens_skipped_pct: f64,
    /// Memory compression summary for this model configuration.
    pub memory_stats: LoopedMemoryStats,
}

/// Output pair returned by [`LoopedCausalLm::forward_logits_and_aux`].
pub type LoopedLogitsAndAux<T, B> = (Var<T, B>, LoopedAuxOutput<T, B>);

/// Output of [`LoopedCausalLm::forward_with_hidden_taps_and_aux`].
pub struct LoopedAuxOutput<T: Float + FloatElement, B: coeus_ops::BackendOps<T> + Default> {
    /// Final RMS-normalized hidden states `[batch, seq_len, hidden_size]`.
    pub hidden: Var<T, B>,
    /// Intermediate hidden-state taps: prelude output followed by each executed loop output.
    pub taps: Vec<Var<T, B>>,
    /// Differentiable MoL compute-budget loss (`[1]`).
    pub mol_budget_loss: Var<T, B>,
    /// Differentiable MoD router load-balance loss (`[1]`).
    pub mod_aux_loss: Var<T, B>,
    /// Differentiable MoH load-balance auxiliary loss (`[1]`).
    pub moh_aux_loss: Var<T, B>,
    /// Differentiable MoE load-balance auxiliary loss (`[1]`).
    pub moe_aux_loss: Var<T, B>,
    /// Differentiable ST-MoE / MoH router Z-loss (`[1]`).
    pub router_z_loss: Var<T, B>,
    /// Mean expected loop count across tokens on this forward pass.
    pub avg_loops: f64,
    /// Percentage of prefill `(block, loop, token)` slots skipped by MoD routing.
    pub mod_tokens_skipped_pct: f64,
    /// Mean active attention head fraction across blocks (`1.0` when MoH disabled).
    pub moh_active_head_ratio: f64,
    /// Mean MoE load coefficient of variation (`0.0` when MoE disabled).
    pub moe_load_cv: f64,
    /// Mean MoE routing entropy in `[0, 1]` (`1.0` when MoE disabled).
    pub moe_routing_entropy: f64,
    /// Per-unique-block (`prelude ++ core ++ coda`) observed MoH slot loads for dynamic bias updates.
    pub moh_slot_loads: Vec<Option<Vec<f64>>>,
    /// Per-unique-block (`prelude ++ core ++ coda`) observed MoE slot loads for dynamic bias updates.
    pub moe_slot_loads: Vec<Option<Vec<f64>>>,
}

/// Lightweight per-`(loop, core_block)` specialization adapter.
///
/// Initialized as an exact identity over the shared [`DecoderBlock`]:
/// `residual_scale = 1.0`, `prelude_gate = 0.0`, `norm_bias_scale = 1.0`, `lora_b = 0.0`.
#[derive(Clone)]
pub struct LoopStepAdapter<
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + Default = MoiraiBackend,
> {
    /// Trainable scalar multiplier on the block residual delta (`[1]`, init `1.0`).
    pub residual_scale: Var<T, B>,
    /// Optional trainable scalar gate injecting the prelude hidden state (`[1]`, init `0.0`).
    pub prelude_gate: Option<Var<T, B>>,
    /// Optional trainable per-channel modulation vector (`[d_model]`, init `1.0`).
    pub norm_bias_scale: Option<Var<T, B>>,
    /// Optional low-rank residual adapter `(A: [r, d_model], B: [d_model, r])`.
    pub loop_lora: Option<(Var<T, B>, Var<T, B>)>,
}

impl<T: Float + FloatElement + coeus_cpu::RealScalar, B: coeus_ops::BackendOps<T> + Default>
    LoopStepAdapter<T, B>
{
    /// Construct an identity-initialized [`LoopStepAdapter`] with `residual_scale = 1.0`.
    ///
    /// # Errors
    ///
    /// Returns an error string if tensor initialization fails.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        d_model: usize,
        use_prelude_injection: bool,
        lora_rank: usize,
        seed: u64,
    ) -> Result<Self, String> {
        Self::with_residual_scale(d_model, use_prelude_injection, lora_rank, 1.0, seed)
    }

    /// Construct a [`LoopStepAdapter`] with an explicit initial scalar `residual_scale`
    /// (`0.0` enables ReZero identity warm-start on recurrent loops `r >= 1`).
    ///
    /// # Errors
    ///
    /// Returns an error string if tensor initialization fails.
    #[allow(clippy::too_many_arguments)]
    pub fn with_residual_scale(
        d_model: usize,
        use_prelude_injection: bool,
        lora_rank: usize,
        residual_scale_init: f64,
        seed: u64,
    ) -> Result<Self, String> {
        let backend = B::default();
        let residual_scale = Var::new(
            Tensor::full_on(
                [1],
                <T as FloatElement>::from_f64(residual_scale_init),
                &backend,
            )
            .map_err(|e| e.to_string())?,
            true,
        )
        .map_err(|e| e.to_string())?;
        let prelude_gate = if use_prelude_injection {
            Some(
                Var::new(
                    Tensor::zeros_on([1], &backend).map_err(|e| e.to_string())?,
                    true,
                )
                .map_err(|e| e.to_string())?,
            )
        } else {
            None
        };
        let norm_bias_scale = Some(
            Var::new(
                Tensor::ones_on([d_model], &backend).map_err(|e| e.to_string())?,
                true,
            )
            .map_err(|e| e.to_string())?,
        );
        let loop_lora = if lora_rank > 0 {
            let mut rng = SplitMix64::new(seed);
            let scale = 0.02 / (<f64 as FloatElement>::from_count(lora_rank).sqrt());
            let mut a_vals = Vec::with_capacity(lora_rank * d_model);
            for _ in 0..(lora_rank * d_model) {
                let u = rng.next_f64() * 2.0 - 1.0;
                a_vals.push(<T as FloatElement>::from_f64(u * scale));
            }
            let a = Var::new(
                Tensor::from_slice_on([lora_rank, d_model], &a_vals, &backend)
                    .map_err(|e| e.to_string())?,
                true,
            )
            .map_err(|e| e.to_string())?;
            let b = Var::new(
                Tensor::zeros_on([d_model, lora_rank], &backend).map_err(|e| e.to_string())?,
                true,
            )
            .map_err(|e| e.to_string())?;
            Some((a, b))
        } else {
            None
        };
        Ok(Self {
            residual_scale,
            prelude_gate,
            norm_bias_scale,
            loop_lora,
        })
    }

    /// Apply per-loop specialization over `(h_prev, h_block)` with optional `prelude_ctx`.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] on shape mismatch or backend failure.
    pub fn apply(
        &self,
        h_prev: &Var<T, B>,
        h_block: &Var<T, B>,
        prelude_ctx: Option<&Var<T, B>>,
    ) -> Result<Var<T, B>, ModuleError<B::Error>> {
        let delta = coeus_autograd::sub(h_block, h_prev)?;
        let scaled_delta = coeus_autograd::mul(&delta, &self.residual_scale)?;
        let mut h = coeus_autograd::add(h_prev, &scaled_delta)?;
        if let Some((ref a, ref b)) = self.loop_lora {
            let a_t = coeus_autograd::permute(a, &[1, 0])?;
            let b_t = coeus_autograd::permute(b, &[1, 0])?;
            let low = coeus_autograd::matmul(h_prev, &a_t)?;
            let upd = coeus_autograd::matmul(&low, &b_t)?;
            h = coeus_autograd::add(&h, &upd)?;
        }
        if let (Some(ref gate), Some(pctx)) = (&self.prelude_gate, prelude_ctx) {
            let gated = coeus_autograd::mul(pctx, gate)?;
            h = coeus_autograd::add(&h, &gated)?;
        }
        if let Some(ref s) = self.norm_bias_scale {
            h = coeus_autograd::mul(&h, s)?;
        }
        Ok(h)
    }

    /// Collect named trainable parameters for this adapter.
    #[must_use]
    pub fn named_parameters(&self, prefix: &str) -> Vec<Parameter<T, B>> {
        let mut out = vec![Parameter::new(
            self.residual_scale.clone(),
            format!("{prefix}.residual_scale"),
        )];
        if let Some(ref g) = self.prelude_gate {
            out.push(Parameter::new(g.clone(), format!("{prefix}.prelude_gate")));
        }
        if let Some(ref s) = self.norm_bias_scale {
            out.push(Parameter::new(
                s.clone(),
                format!("{prefix}.norm_bias_scale"),
            ));
        }
        if let Some((ref a, ref b)) = self.loop_lora {
            out.push(Parameter::new(a.clone(), format!("{prefix}.lora_a")));
            out.push(Parameter::new(b.clone(), format!("{prefix}.lora_b")));
        }
        out
    }

    /// Push mutable references to trainable [`Var`]s matching [`Self::named_parameters`].
    pub fn push_trainable_vars_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Var<T, B>>) {
        out.push(&mut self.residual_scale);
        if let Some(ref mut g) = self.prelude_gate {
            out.push(g);
        }
        if let Some(ref mut s) = self.norm_bias_scale {
            out.push(s);
        }
        if let Some((ref mut a, ref mut b)) = self.loop_lora {
            out.push(a);
            out.push(b);
        }
    }

    /// Total scalar parameter count inside this adapter.
    #[must_use]
    pub fn numel(&self) -> usize {
        let mut n = self.residual_scale.tensor.numel();
        if let Some(ref g) = self.prelude_gate {
            n += g.tensor.numel();
        }
        if let Some(ref s) = self.norm_bias_scale {
            n += s.tensor.numel();
        }
        if let Some((ref a, ref b)) = self.loop_lora {
            n += a.tensor.numel() + b.tensor.numel();
        }
        n
    }
}

/// Recurrent-depth **Looped Causal Language Model** supporting Shared-KV across
/// loops, Mixture-of-Loops (MoL) adaptive halting, Mixture-of-Depths (MoD)
/// prefill routing, and 1M-context capped/DCA RoPE + chunked prefill.
#[derive(Clone)]
pub struct LoopedCausalLm<
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + Default = MoiraiBackend,
> {
    /// Looped architecture configuration.
    pub config: LoopedConfig,
    /// Token embedding table (`[vocab_size, hidden_size]`).
    pub embed_tokens: Embedding<T, B>,
    /// Unshared leading decoder blocks executed once before looping.
    pub prelude: Vec<DecoderBlock<T, B>>,
    /// Weight-tied recurrent core blocks executed up to `num_loops` times.
    pub core: Vec<DecoderBlock<T, B>>,
    /// Unshared trailing decoder blocks executed once after looping.
    pub coda: Vec<DecoderBlock<T, B>>,
    /// Per-`(loop, core_block)` specialization adapters (`[num_loops][core_blocks]`).
    pub loop_adapters: Vec<Vec<LoopStepAdapter<T, B>>>,
    /// Per-loop MoL halting gate linear heads (`[num_loops.saturating_sub(1)]`, `hidden_size -> 1`).
    pub mol_halting_gates: Vec<Linear<T, B>>,
    /// Per-core-block MoD router linear heads (`[core_blocks]`, `hidden_size -> 1`).
    pub mod_routers: Vec<Linear<T, B>>,
    /// Final RMSNorm layer.
    pub norm: RMSNorm<T, B>,
    /// Optional untied LM head (`None` when `tie_word_embeddings == true`).
    pub lm_head: Option<Linear<T, B>>,
    /// Capped/DCA Rotary Positional Embedding shared across all blocks.
    pub rope: RotaryEmbedding<T, B>,
    /// Optional trainable `[1, hidden_size]` embedding for a dedicated NAR mask token ID
    /// (left unfrozen by [`Self::freeze_embeddings`] and baked into Metal `embed_tokens` on export).
    pub nar_mask_embed: Option<(usize, Var<T, B>)>,
    /// Parameter count of the source teacher model (when converted via [`Self::from_causal_lm`]).
    teacher_param_count: Option<usize>,
    /// Layer count of the source teacher model (when converted via [`Self::from_causal_lm`]).
    teacher_layer_count: Option<usize>,
}

fn average_var<T, B>(vars: &[&Var<T, B>], requires_grad: bool) -> Result<Var<T, B>, String>
where
    T: Float + FloatElement + coeus_cpu::RealScalar,
    B: coeus_ops::BackendOps<T> + Default,
{
    if vars.is_empty() {
        return Err("cannot average empty slice of Vars".to_owned());
    }
    if vars.len() == 1 {
        return Var::new(vars[0].tensor.clone(), requires_grad).map_err(|e| e.to_string());
    }
    let shape = vars[0].tensor.shape().to_vec();
    let mut acc = vec![0.0_f64; vars[0].tensor.numel()];
    for v in vars {
        if v.tensor.shape() != shape.as_slice() {
            return Err(format!(
                "layer average shape mismatch: expected {shape:?}, got {:?}",
                v.tensor.shape()
            ));
        }
        let data = v.tensor.to_vec().map_err(|e| e.to_string())?;
        for (dst, src) in acc.iter_mut().zip(data.iter()) {
            *dst += <T as NumericElement>::to_f64(*src);
        }
    }
    let inv = 1.0 / <f64 as FloatElement>::from_count(vars.len());
    let averaged: Vec<T> = acc
        .into_iter()
        .map(|s| <T as FloatElement>::from_f64(s * inv))
        .collect();
    let backend = B::default();
    let t = Tensor::from_slice_on(shape, &averaged, &backend).map_err(|e| e.to_string())?;
    Var::new(t, requires_grad).map_err(|e| e.to_string())
}

fn average_linear<T, B>(lins: &[&Linear<T, B>]) -> Result<Linear<T, B>, String>
where
    T: Float + FloatElement + coeus_cpu::RealScalar,
    B: coeus_ops::BackendOps<T> + Default,
{
    let ws: Vec<&Var<T, B>> = lins.iter().map(|l| &l.weight).collect();
    let weight = average_var(&ws, true)?;
    let bias = if lins[0].bias.is_some() {
        let bs: Vec<&Var<T, B>> = lins.iter().filter_map(|l| l.bias.as_ref()).collect();
        if bs.len() != lins.len() {
            return Err("inconsistent bias presence during LayerAverage".to_owned());
        }
        Some(average_var(&bs, true)?)
    } else {
        None
    };
    Ok(Linear { weight, bias })
}

fn average_maybe_lora<T, B>(
    lins: &[&MaybeLoraLinear<T, B>],
) -> Result<MaybeLoraLinear<T, B>, String>
where
    T: Float + FloatElement + coeus_cpu::RealScalar,
    B: coeus_ops::BackendOps<T> + Default,
{
    let mut bases = Vec::with_capacity(lins.len());
    for l in lins {
        match l {
            MaybeLoraLinear::Base(b) => bases.push(b.as_ref()),
            MaybeLoraLinear::Lora(ll) => bases.push(&ll.base),
        }
    }
    Ok(MaybeLoraLinear::Base(Box::new(average_linear(&bases)?)))
}

fn average_decoder_blocks<T, B>(
    blocks: &[&DecoderBlock<T, B>],
    cfg: &CausalLmConfig,
) -> Result<DecoderBlock<T, B>, String>
where
    T: Float + FloatElement + coeus_cpu::RealScalar,
    B: SdpAttentionDispatch<T> + coeus_ops::RotateHalfOps<T> + coeus_ops::CatOps<T> + Default,
{
    if blocks.is_empty() {
        return Err("cannot average zero DecoderBlocks".to_owned());
    }
    if blocks.len() == 1 {
        let mut cloned = blocks[0].clone();
        cloned.set_base_requires_grad(true)?;
        return Ok(cloned);
    }
    let in_norms: Vec<&Var<T, B>> = blocks.iter().map(|b| &b.input_layernorm.weight).collect();
    let input_layernorm = RMSNorm::from_parts(average_var(&in_norms, true)?, cfg.rms_norm_eps)
        .map_err(|e| e.to_string())?;
    let post_norms: Vec<&Var<T, B>> = blocks
        .iter()
        .map(|b| &b.post_attention_layernorm.weight)
        .collect();
    let post_attention_layernorm =
        RMSNorm::from_parts(average_var(&post_norms, true)?, cfg.rms_norm_eps)
            .map_err(|e| e.to_string())?;

    let qs: Vec<&Linear<T, B>> = blocks.iter().map(|b| &b.self_attn.q_proj).collect();
    let ks: Vec<&Linear<T, B>> = blocks.iter().map(|b| &b.self_attn.k_proj).collect();
    let vs: Vec<&Linear<T, B>> = blocks.iter().map(|b| &b.self_attn.v_proj).collect();
    let os: Vec<&Linear<T, B>> = blocks.iter().map(|b| &b.self_attn.o_proj).collect();
    let q_norm = if blocks[0].self_attn.q_norm.is_some() {
        let qns: Vec<&Var<T, B>> = blocks
            .iter()
            .filter_map(|b| b.self_attn.q_norm.as_ref().map(|n| &n.weight))
            .collect();
        Some(
            RMSNorm::from_parts(average_var(&qns, true)?, cfg.rms_norm_eps)
                .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    let k_norm = if blocks[0].self_attn.k_norm.is_some() {
        let kns: Vec<&Var<T, B>> = blocks
            .iter()
            .filter_map(|b| b.self_attn.k_norm.as_ref().map(|n| &n.weight))
            .collect();
        Some(
            RMSNorm::from_parts(average_var(&kns, true)?, cfg.rms_norm_eps)
                .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    let self_attn = coeus_nn::GroupedQueryAttention::from_parts_general(
        average_linear(&qs)?,
        average_linear(&ks)?,
        average_linear(&vs)?,
        average_linear(&os)?,
        q_norm,
        k_norm,
        cfg.hidden_size,
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cfg.head_dim,
    )
    .map_err(|e| e.to_string())?;

    let gates: Vec<&MaybeLoraLinear<T, B>> = blocks.iter().map(|b| &b.mlp.gate_proj).collect();
    let ups: Vec<&MaybeLoraLinear<T, B>> = blocks.iter().map(|b| &b.mlp.up_proj).collect();
    let downs: Vec<&MaybeLoraLinear<T, B>> = blocks.iter().map(|b| &b.mlp.down_proj).collect();
    let mlp = crate::model::SwiGluMlp {
        gate_proj: average_maybe_lora(&gates)?,
        up_proj: average_maybe_lora(&ups)?,
        down_proj: average_maybe_lora(&downs)?,
        packed_gate_up: None,
    };
    Ok(DecoderBlock {
        input_layernorm,
        self_attn,
        moh_gate: None,
        attn_q_lora: None,
        attn_k_lora: None,
        attn_v_lora: None,
        attn_o_lora: None,
        post_attention_layernorm,
        mlp,
        moe: None,
    })
}

fn init_scalar_gate<T, B>(d_model: usize, bias_init: f64, seed: u64) -> Result<Linear<T, B>, String>
where
    T: Float + FloatElement + coeus_cpu::RealScalar,
    B: coeus_ops::BackendOps<T> + Default,
{
    let backend = B::default();
    let mut rng = SplitMix64::new(seed);
    let mut w_vals = Vec::with_capacity(d_model);
    let scale = 0.02 / (<f64 as FloatElement>::from_count(d_model).sqrt());
    for _ in 0..d_model {
        w_vals.push(<T as FloatElement>::from_f64(
            (rng.next_f64() * 2.0 - 1.0) * scale,
        ));
    }
    let weight = Var::new(
        Tensor::from_slice_on([1, d_model], &w_vals, &backend).map_err(|e| e.to_string())?,
        true,
    )
    .map_err(|e| e.to_string())?;
    let bias = Some(
        Var::new(
            Tensor::full_on([1], <T as FloatElement>::from_f64(bias_init), &backend)
                .map_err(|e| e.to_string())?,
            true,
        )
        .map_err(|e| e.to_string())?,
    );
    Ok(Linear { weight, bias })
}

fn count_block_params<T, B>(block: &DecoderBlock<T, B>) -> usize
where
    T: Float + FloatElement + coeus_cpu::RealScalar,
    B: SdpAttentionDispatch<T> + coeus_ops::RotateHalfOps<T> + coeus_ops::CatOps<T> + Default,
{
    block.total_parameters()
}

fn scalar_var<T, B>(val: f64, backend: &B) -> Result<Var<T, B>, String>
where
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + Default,
{
    Var::new(
        Tensor::full_on([1], <T as FloatElement>::from_f64(val), backend)
            .map_err(|e| e.to_string())?,
        false,
    )
    .map_err(|e| e.to_string())
}

fn add_opt_loss<T, B>(acc: &mut Option<Var<T, B>>, term: Var<T, B>) -> Result<(), String>
where
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + Default,
{
    *acc = Some(match acc.take() {
        Some(prev) => coeus_autograd::add(&prev, &term).map_err(|e| e.to_string())?,
        None => term,
    });
    Ok(())
}

/// Top-`cap` ascending index selection per batch row from `[B, S]` router scores.
fn select_mod_indices_host(
    scores: &[f64],
    batch: usize,
    seq: usize,
    cap: usize,
) -> Vec<Vec<usize>> {
    let mut out = Vec::with_capacity(batch);
    let mut ranked: Vec<(usize, f64)> = Vec::with_capacity(seq);
    for b in 0..batch {
        ranked.clear();
        let row = &scores[b * seq..(b + 1) * seq];
        for (i, &s) in row.iter().enumerate() {
            ranked.push((i, s));
        }
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        ranked.truncate(cap);
        let mut idxs: Vec<usize> = ranked.iter().map(|(i, _)| *i).collect();
        // Sort ascending to preserve exact causal token order.
        idxs.sort_unstable();
        out.push(idxs);
    }
    out
}

/// Build differentiable matrix gather operator `P: [B, cap, S]` and binary
/// target mask `is_selected: [B, S, 1]`. The scatter transpose `P^T` is derived
/// on device via `permute(&p_v, &[0, 2, 1])` to halve host→GPU traffic.
type ModMatrices<T, B> = (Tensor<T, B>, Tensor<T, B>);

fn build_mod_matrices<T, B>(
    selected: &[Vec<usize>],
    seq: usize,
    cap: usize,
    backend: &B,
) -> Result<ModMatrices<T, B>, String>
where
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + Default,
{
    let batch = selected.len();
    let mut p_vals = vec![T::ZERO; batch * cap * seq];
    let mut sel_vals = vec![T::ZERO; batch * seq];
    for (b, row) in selected.iter().enumerate() {
        for (k, &orig_idx) in row.iter().enumerate() {
            p_vals[(b * cap + k) * seq + orig_idx] = T::ONE;
            sel_vals[b * seq + orig_idx] = T::ONE;
        }
    }
    let p_t =
        Tensor::from_slice_on([batch, cap, seq], &p_vals, backend).map_err(|e| e.to_string())?;
    let sel_t =
        Tensor::from_slice_on([batch, seq, 1], &sel_vals, backend).map_err(|e| e.to_string())?;
    Ok((p_t, sel_t))
}

/// Fast zero-matrix gather for inference (`!is_grad_enabled()`), copying only
/// the `cap` selected rows per batch item into `[B, cap, D]`.
fn gather_rows_no_grad<T, B>(
    x: &Tensor<T, B>,
    selected: &[Vec<usize>],
    seq: usize,
    cap: usize,
    d: usize,
    backend: &B,
) -> Result<Var<T, B>, String>
where
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + Default,
{
    let batch = selected.len();
    let full = x.to_vec().map_err(|e| e.to_string())?;
    let mut out = vec![T::ZERO; batch * cap * d];
    for (b, row) in selected.iter().enumerate() {
        for (k, &orig_idx) in row.iter().enumerate() {
            let src = (b * seq + orig_idx) * d;
            let dst = (b * cap + k) * d;
            out[dst..dst + d].copy_from_slice(&full[src..src + d]);
        }
    }
    let t = Tensor::from_slice_on([batch, cap, d], &out, backend).map_err(|e| e.to_string())?;
    Var::new(t, false).map_err(|e| e.to_string())
}

/// Fast zero-matrix gated scatter-add for inference (`!is_grad_enabled()`),
/// adding `g_sub * delta_sub` back into `base` at the selected indices.
#[allow(clippy::too_many_arguments)]
fn scatter_add_rows_no_grad<T, B>(
    base: &Tensor<T, B>,
    delta_sub: &Tensor<T, B>,
    g_sub: &Tensor<T, B>,
    selected: &[Vec<usize>],
    seq: usize,
    cap: usize,
    d: usize,
    backend: &B,
) -> Result<Var<T, B>, String>
where
    T: Float + FloatElement + coeus_cpu::RealScalar,
    B: coeus_ops::BackendOps<T> + Default,
{
    let batch = selected.len();
    let mut out = base.to_vec().map_err(|e| e.to_string())?;
    let del = delta_sub.to_vec().map_err(|e| e.to_string())?;
    let gs = g_sub.to_vec().map_err(|e| e.to_string())?;
    for (b, row) in selected.iter().enumerate() {
        for (k, &orig_idx) in row.iter().enumerate() {
            let g = <T as NumericElement>::to_f64(gs[b * seq + orig_idx]);
            let src = (b * cap + k) * d;
            let dst = (b * seq + orig_idx) * d;
            for c in 0..d {
                let prev = <T as NumericElement>::to_f64(out[dst + c]);
                let dv = <T as NumericElement>::to_f64(del[src + c]);
                out[dst + c] = <T as FloatElement>::from_f64(prev + g * dv);
            }
        }
    }
    let t = Tensor::from_slice_on([batch, seq, d], &out, backend).map_err(|e| e.to_string())?;
    Var::new(t, false).map_err(|e| e.to_string())
}

impl<
        T: Float + FloatElement + coeus_cpu::RealScalar + 'static,
        B: SdpAttentionDispatch<T>
            + coeus_ops::RotateHalfOps<T>
            + coeus_ops::CatOps<T>
            + coeus_ops::EmbeddingOps<T>
            + Default
            + 'static,
    > LoopedCausalLm<T, B>
{
    /// Construct a randomly initialized [`LoopedCausalLm`] from scratch.
    ///
    /// # Errors
    ///
    /// Returns an error string if validation or backend initialization fails.
    #[allow(clippy::too_many_arguments)]
    pub fn new(config: LoopedConfig, lora_rank: usize, seed: u64) -> Result<Self, String>
    where
        T: coeus_ops::AttentionScalar,
        B: coeus_ops::AttentionOps<T> + coeus_ops::RandomInitOps<T>,
    {
        config.validate()?;
        let base = &config.base;
        let embed_tokens = Embedding::new_normal(base.vocab_size, base.hidden_size, 0.02, seed)
            .map_err(|e| e.to_string())?;
        let mut prelude = Vec::with_capacity(config.prelude_layers);
        for i in 0..config.prelude_layers {
            prelude.push(
                DecoderBlock::new(base, i, seed.wrapping_add(100)).map_err(|e| e.to_string())?,
            );
        }
        let mut core = Vec::with_capacity(config.core_blocks);
        for b in 0..config.core_blocks {
            core.push(
                DecoderBlock::new(base, config.prelude_layers + b, seed.wrapping_add(1000))
                    .map_err(|e| e.to_string())?,
            );
        }
        let mut coda = Vec::with_capacity(config.coda_layers);
        for i in 0..config.coda_layers {
            coda.push(
                DecoderBlock::new(
                    base,
                    config.prelude_layers + config.core_blocks + i,
                    seed.wrapping_add(5000),
                )
                .map_err(|e| e.to_string())?,
            );
        }
        let norm =
            RMSNorm::<T, B>::new(base.hidden_size, base.rms_norm_eps).map_err(|e| e.to_string())?;
        let lm_head = if base.tie_word_embeddings {
            None
        } else {
            Some(
                Linear::with_seed(
                    base.hidden_size,
                    base.vocab_size,
                    false,
                    seed.wrapping_add(9999),
                )
                .map_err(|e| e.to_string())?,
            )
        };
        let rope = RotaryEmbedding::with_scaling_capped(
            base.max_position_embeddings,
            config.rope_table_cap,
            base.head_dim,
            base.rope_theta,
            base.rope_scaling,
        )
        .map_err(|e| e.to_string())?;

        let (loop_adapters, mol_halting_gates, mod_routers) =
            Self::build_loop_modules(&config, lora_rank, false, seed)?;
        Self::apply_moh_and_moe(&config, &mut prelude, &mut core, &mut coda, seed)?;

        Ok(Self {
            config,
            embed_tokens,
            prelude,
            core,
            coda,
            loop_adapters,
            mol_halting_gates,
            mod_routers,
            norm,
            lm_head,
            rope,
            nar_mask_embed: None,
            teacher_param_count: None,
            teacher_layer_count: None,
        })
    }

    /// Convert a pretrained [`CausalLm`] into a weight-tied [`LoopedCausalLm`].
    ///
    /// Copies `embed_tokens`, `prelude` (`0..prelude_layers`), `coda`
    /// (`L - coda_layers..L`), `norm`, and `lm_head` verbatim, and initializes
    /// `core[0..core_blocks]` via `init`.
    ///
    /// # Errors
    ///
    /// Returns an error string if config validation fails or weight averaging fails.
    pub fn from_causal_lm(
        teacher: &CausalLm<T, B>,
        config: LoopedConfig,
        init: LoopInitStrategy,
        lora_rank: usize,
        seed: u64,
    ) -> Result<Self, String> {
        let teacher_layers = teacher.layers.len();
        config.validate_for_teacher_config(&teacher.config)?;

        let teacher_param_count = teacher.total_parameters();
        let embed_tokens = Embedding {
            weight: Var::new(teacher.embed_tokens.weight.tensor.clone(), true)
                .map_err(|e| e.to_string())?,
            num_embeddings: teacher.embed_tokens.num_embeddings,
            embedding_dim: teacher.embed_tokens.embedding_dim,
            padding_idx: teacher.embed_tokens.padding_idx,
        };
        let norm = RMSNorm::from_parts(
            Var::new(teacher.norm.weight.tensor.clone(), true).map_err(|e| e.to_string())?,
            config.base.rms_norm_eps,
        )
        .map_err(|e| e.to_string())?;
        let lm_head = match teacher.lm_head {
            Some(ref h) => Some(Linear {
                weight: Var::new(h.weight.tensor.clone(), true).map_err(|e| e.to_string())?,
                bias: match h.bias {
                    Some(ref b) => {
                        Some(Var::new(b.tensor.clone(), true).map_err(|e| e.to_string())?)
                    }
                    None => None,
                },
            }),
            None => None,
        };

        let mut prelude = Vec::with_capacity(config.prelude_layers);
        for layer in teacher.layers.iter().take(config.prelude_layers) {
            let mut blk = layer.clone();
            blk.set_base_requires_grad(true)?;
            prelude.push(blk);
        }

        let mid_start = config.prelude_layers;
        let mid_end = teacher_layers - config.coda_layers;
        let mid_len = mid_end - mid_start;
        let k = config.core_blocks;
        let mut core = Vec::with_capacity(k);
        match init {
            LoopInitStrategy::StridedFirst => {
                for b in 0..k {
                    let src_idx = mid_start + (b * mid_len) / k;
                    let mut blk = teacher.layers[src_idx].clone();
                    blk.set_base_requires_grad(true)?;
                    core.push(blk);
                }
            }
            LoopInitStrategy::MiddleSlice => {
                let offset = mid_start + (mid_len - k) / 2;
                for b in 0..k {
                    let mut blk = teacher.layers[offset + b].clone();
                    blk.set_base_requires_grad(true)?;
                    core.push(blk);
                }
            }
            LoopInitStrategy::LayerAverage => {
                for b in 0..k {
                    let mut group = Vec::new();
                    for idx in (mid_start + b..mid_end).step_by(k) {
                        group.push(&teacher.layers[idx]);
                    }
                    if group.is_empty() {
                        group.push(&teacher.layers[mid_start + (b % mid_len)]);
                    }
                    core.push(average_decoder_blocks(&group, &config.base)?);
                }
            }
        }

        let mut coda = Vec::with_capacity(config.coda_layers);
        for layer in teacher.layers.iter().skip(mid_end) {
            let mut blk = layer.clone();
            blk.set_base_requires_grad(true)?;
            coda.push(blk);
        }

        let rope = RotaryEmbedding::with_scaling_capped(
            config.base.max_position_embeddings,
            config.rope_table_cap,
            config.base.head_dim,
            config.base.rope_theta,
            config.base.rope_scaling,
        )
        .map_err(|e| e.to_string())?;

        // ReZero warm-start when converting a pretrained teacher: loop 0 runs the
        // intact backbone (`residual_scale = 1.0`), while loops 1..R start at exact
        // identity (`residual_scale = 0.0`) so conversion produces zero step-0 shock.
        let (loop_adapters, mol_halting_gates, mod_routers) =
            Self::build_loop_modules(&config, lora_rank, true, seed)?;
        Self::apply_moh_and_moe(&config, &mut prelude, &mut core, &mut coda, seed)?;

        Ok(Self {
            config,
            embed_tokens,
            prelude,
            core,
            coda,
            loop_adapters,
            mol_halting_gates,
            mod_routers,
            norm,
            lm_head,
            rope,
            nar_mask_embed: None,
            teacher_param_count: Some(teacher_param_count),
            teacher_layer_count: Some(teacher_layers),
        })
    }

    #[allow(clippy::type_complexity)]
    fn build_loop_modules(
        config: &LoopedConfig,
        lora_rank: usize,
        rezero_extra_loops: bool,
        seed: u64,
    ) -> Result<
        (
            Vec<Vec<LoopStepAdapter<T, B>>>,
            Vec<Linear<T, B>>,
            Vec<Linear<T, B>>,
        ),
        String,
    > {
        let d_model = config.base.hidden_size;
        let mut loop_adapters = Vec::with_capacity(config.num_loops);
        for r in 0..config.num_loops {
            let res_init = if rezero_extra_loops && r > 0 {
                0.0
            } else {
                1.0
            };
            let mut row = Vec::with_capacity(config.core_blocks);
            for b in 0..config.core_blocks {
                let s = seed.wrapping_add(((r * config.core_blocks + b) as u64).wrapping_mul(37));
                row.push(LoopStepAdapter::with_residual_scale(
                    d_model,
                    config.use_prelude_injection,
                    lora_rank,
                    res_init,
                    s,
                )?);
            }
            loop_adapters.push(row);
        }
        // Slight negative bias init encourages exploring multiple loops before halting.
        // Only `num_loops - 1` gates are needed because the final loop consumes remaining mass.
        let num_gates = config.num_loops.saturating_sub(1);
        let mut mol_halting_gates = Vec::with_capacity(num_gates);
        for r in 0..num_gates {
            mol_halting_gates.push(init_scalar_gate(
                d_model,
                -0.5,
                seed.wrapping_add(10_000 + r as u64 * 13),
            )?);
        }
        let mut mod_routers = Vec::with_capacity(config.core_blocks);
        for b in 0..config.core_blocks {
            mod_routers.push(init_scalar_gate(
                d_model,
                0.0,
                seed.wrapping_add(20_000 + b as u64 * 17),
            )?);
        }
        Ok((loop_adapters, mol_halting_gates, mod_routers))
    }

    fn apply_moh_and_moe(
        config: &LoopedConfig,
        prelude: &mut [DecoderBlock<T, B>],
        core: &mut [DecoderBlock<T, B>],
        coda: &mut [DecoderBlock<T, B>],
        seed: u64,
    ) -> Result<(), String> {
        let total_blocks = prelude.len() + core.len() + coda.len();
        if let Some(ref moh_cfg) = config.moh {
            let skipped = moh_cfg
                .skip_first_layers
                .saturating_add(moh_cfg.skip_last_layers);
            if skipped >= total_blocks {
                return Err(format!(
                    "MoH skip_first_layers ({}) + skip_last_layers ({}) must be < total_blocks ({total_blocks})",
                    moh_cfg.skip_first_layers, moh_cfg.skip_last_layers
                ));
            }
        }
        for (idx, blk) in prelude
            .iter_mut()
            .chain(core.iter_mut())
            .chain(coda.iter_mut())
            .enumerate()
        {
            let blk_seed = seed.wrapping_add(50_000 + (idx as u64).wrapping_mul(97));
            if let Some(ref moh_cfg) = config.moh {
                let keep_dense = idx < moh_cfg.skip_first_layers
                    || idx >= total_blocks.saturating_sub(moh_cfg.skip_last_layers);
                if !keep_dense {
                    blk.enable_moh(moh_cfg.clone(), blk_seed)?;
                }
            }
            if let Some(ref moe_cfg) = config.moe {
                blk.upcycle_mlp_to_moe(
                    moe_cfg.clone(),
                    config.moe_upcycle,
                    blk_seed.wrapping_add(31),
                )?;
            }
        }
        Ok(())
    }

    /// Update DeepSeek-V3 auxiliary-loss-free dynamic load-balance biases across all
    /// unique blocks (`prelude ++ core ++ coda`) from observed routing slot loads.
    pub fn update_load_balance_biases(
        &mut self,
        moh_loads: &[Option<Vec<f64>>],
        moe_loads: &[Option<Vec<f64>>],
    ) {
        for (i, blk) in self
            .prelude
            .iter_mut()
            .chain(self.core.iter_mut())
            .chain(self.coda.iter_mut())
            .enumerate()
        {
            let mh = moh_loads.get(i).and_then(Option::as_deref);
            let me = moe_loads.get(i).and_then(Option::as_deref);
            blk.update_load_balance_biases(mh, me);
        }
    }

    /// Total number of scalar parameters stored inside this looped model.
    #[must_use]
    pub fn total_parameters(&self) -> usize {
        let mut n = self.embed_tokens.weight.tensor.numel() + self.norm.weight.tensor.numel();
        if let Some(ref h) = self.lm_head {
            n += h.weight.tensor.numel() + h.bias.as_ref().map_or(0, |b| b.tensor.numel());
        }
        if let Some((_, ref me)) = self.nar_mask_embed {
            n += me.tensor.numel();
        }
        for blk in self
            .prelude
            .iter()
            .chain(self.core.iter())
            .chain(self.coda.iter())
        {
            n += count_block_params(blk);
        }
        for row in &self.loop_adapters {
            for ad in row {
                n += ad.numel();
            }
        }
        for g in self.mol_halting_gates.iter().chain(self.mod_routers.iter()) {
            n += g.weight.tensor.numel() + g.bias.as_ref().map_or(0, |b| b.tensor.numel());
        }
        n
    }

    /// Compute exact weight, KV-cache, and RoPE table memory statistics.
    #[must_use]
    pub fn memory_stats(&self, teacher_params_override: Option<usize>) -> LoopedMemoryStats {
        let looped_params = self.total_parameters();
        let unrolled_core_params: usize = self.core.iter().map(count_block_params).sum();
        let teacher_params = teacher_params_override
            .or(self.teacher_param_count)
            .unwrap_or_else(|| {
                let extra_loops = self.config.num_loops.saturating_sub(1);
                looped_params.saturating_add(unrolled_core_params.saturating_mul(extra_loops))
            });
        let unique_blocks = self.config.unique_blocks();
        let effective_layers = self.config.effective_layers();
        let teacher_kv_caches = self.teacher_layer_count.unwrap_or(effective_layers);
        let unique_kv_caches = if self.config.shared_kv_across_loops {
            unique_blocks
        } else {
            effective_layers
        };
        let rope_table_bytes = (self.rope.cos.numel()
            + self.rope.sin.numel()
            + self.rope.cos_half.numel()
            + self.rope.sin_half.numel())
            * std::mem::size_of::<T>();
        let param_compression_ratio = if looped_params > 0 {
            <f64 as FloatElement>::from_count(teacher_params)
                / <f64 as FloatElement>::from_count(looped_params)
        } else {
            1.0
        };
        let kv_compression_ratio = if unique_kv_caches > 0 {
            <f64 as FloatElement>::from_count(teacher_kv_caches)
                / <f64 as FloatElement>::from_count(unique_kv_caches)
        } else {
            1.0
        };
        LoopedMemoryStats {
            unique_blocks,
            effective_layers,
            teacher_params,
            looped_params,
            param_compression_ratio,
            unique_kv_caches,
            teacher_kv_caches,
            kv_compression_ratio,
            rope_table_bytes,
        }
    }

    /// Pre-allocate KV caches for this model (`prelude + core + coda` when
    /// `shared_kv_across_loops`, or `prelude + num_loops * core + coda` otherwise).
    #[must_use]
    pub fn allocate_kv_caches(&self) -> Vec<KvCache<T, B>> {
        let count = if self.config.shared_kv_across_loops {
            self.prelude.len() + self.core.len() + self.coda.len()
        } else {
            self.prelude.len() + self.config.num_loops * self.core.len() + self.coda.len()
        };
        (0..count).map(|_| KvCache::new()).collect()
    }

    /// Freeze `embed_tokens` and `lm_head` while keeping transformer blocks
    /// (`prelude`, `core`, `coda`, `norm`), loop adapters, MoL halting gates, and
    /// MoD routers trainable.
    ///
    /// Keeps Qwen3's 155.6M-element embedding matrix frozen during distillation
    /// and RL, avoiding `hephaestus-stateful-update` 1D dispatch-limit overflow
    /// (`607,744 > 65,535` workgroups) and saving `> 1.2 GiB` of AdamW state.
    ///
    /// # Errors
    ///
    /// Returns an error string if updating `requires_grad` fails.
    pub fn freeze_embeddings(&mut self) -> Result<(), String> {
        self.embed_tokens.weight =
            Var::new(self.embed_tokens.weight.tensor.clone(), false).map_err(|e| e.to_string())?;
        if let Some(ref mut h) = self.lm_head {
            h.weight = Var::new(h.weight.tensor.clone(), false).map_err(|e| e.to_string())?;
            if let Some(ref mut b) = h.bias {
                *b = Var::new(b.tensor.clone(), false).map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    }

    /// Unfreeze transformer blocks (`prelude`, `core`, `coda`, `norm`) while
    /// leaving `embed_tokens` and `lm_head` in their current frozen/trainable state.
    ///
    /// # Errors
    ///
    /// Returns an error string if updating `requires_grad` fails.
    pub fn unfreeze_transformer_blocks(&mut self) -> Result<(), String> {
        for blk in self
            .prelude
            .iter_mut()
            .chain(self.core.iter_mut())
            .chain(self.coda.iter_mut())
        {
            blk.set_base_requires_grad(true)?;
        }
        self.norm.weight =
            Var::new(self.norm.weight.tensor.clone(), true).map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Freeze `embed_tokens`, `prelude`, `core`, `coda`, `norm`, and `lm_head`
    /// while leaving per-loop adapters, MoL halting gates, and MoD routers trainable.
    ///
    /// # Errors
    ///
    /// Returns an error string if updating `requires_grad` fails.
    pub fn freeze_core_for_adapter_stage(&mut self) -> Result<(), String> {
        self.set_backbone_requires_grad(false, true)
    }

    /// Freeze dense/shared pretrained backbone weights (`embed_tokens`, norms,
    /// attention projections, dense MLPs, MoE shared experts, and `lm_head`)
    /// while leaving per-loop adapters, MoL/MoD gates, MoH head gates, and MoE
    /// routers + routed experts + `routed_scale` trainable.
    ///
    /// # Errors
    ///
    /// Returns an error string if updating `requires_grad` fails.
    pub fn freeze_backbone_preserving_routing(&mut self) -> Result<(), String> {
        self.set_backbone_requires_grad(false, false)
    }

    /// Freeze dense/shared pretrained backbone weights AND newly-initialized MoE
    /// `routed_experts`, leaving only routing gates, `routed_scale`, loop adapters,
    /// MoL/MoD gates, and any dedicated `nar_mask_embed` trainable (~0.5% of params
    /// on Qwen3-0.6B).
    ///
    /// # Errors
    ///
    /// Returns an error string if updating `requires_grad` fails.
    pub fn freeze_backbone_and_routed_experts(&mut self) -> Result<(), String> {
        self.freeze_backbone_preserving_routing()?;
        for blk in self
            .prelude
            .iter_mut()
            .chain(self.core.iter_mut())
            .chain(self.coda.iter_mut())
        {
            if let Some(ref mut moe) = blk.moe {
                for exp in &mut moe.routed_experts {
                    exp.set_requires_grad(false)?;
                }
            }
        }
        Ok(())
    }

    /// Set `soft_to_sparse_alpha` across all active MoH and MoE routers.
    pub fn set_soft_to_sparse_alpha(&mut self, alpha: f64) {
        for blk in self
            .prelude
            .iter_mut()
            .chain(self.core.iter_mut())
            .chain(self.coda.iter_mut())
        {
            if let Some(ref mut moh) = blk.moh_gate {
                moh.router.set_soft_to_sparse_alpha(alpha);
            }
            if let Some(ref mut moe) = blk.moe {
                moe.router.set_soft_to_sparse_alpha(alpha);
            }
        }
    }

    /// Freeze backbone, adapters, and expert weights so ONLY routers (MoH/MoE/MoD/MoL)
    /// and routed scale multipliers remain trainable during oracle warmup.
    ///
    /// # Errors
    ///
    /// Returns an error string if updating `requires_grad` fails.
    pub fn freeze_for_router_warmup(&mut self) -> Result<(), String> {
        self.set_backbone_requires_grad(false, false)?;
        for blk in self
            .prelude
            .iter_mut()
            .chain(self.core.iter_mut())
            .chain(self.coda.iter_mut())
        {
            if let Some(ref mut moe) = blk.moe {
                for exp in &mut moe.routed_experts {
                    exp.set_requires_grad(false)?;
                }
                moe.router.set_requires_grad(true)?;
                moe.routed_scale =
                    Var::new(moe.routed_scale.tensor.clone(), true).map_err(|e| e.to_string())?;
            }
            if let Some(ref mut moh) = blk.moh_gate {
                moh.set_requires_grad(true)?;
            }
        }
        for row in &mut self.loop_adapters {
            for ad in row {
                ad.residual_scale =
                    Var::new(ad.residual_scale.tensor.clone(), false).map_err(|e| e.to_string())?;
                if let Some(ref mut pg) = ad.prelude_gate {
                    *pg = Var::new(pg.tensor.clone(), false).map_err(|e| e.to_string())?;
                }
                if let Some(ref mut nb) = ad.norm_bias_scale {
                    *nb = Var::new(nb.tensor.clone(), false).map_err(|e| e.to_string())?;
                }
                if let Some((ref mut a, ref mut b)) = ad.loop_lora {
                    *a = Var::new(a.tensor.clone(), false).map_err(|e| e.to_string())?;
                    *b = Var::new(b.tensor.clone(), false).map_err(|e| e.to_string())?;
                }
            }
        }
        for g in self
            .mol_halting_gates
            .iter_mut()
            .chain(self.mod_routers.iter_mut())
        {
            g.weight = Var::new(g.weight.tensor.clone(), true).map_err(|e| e.to_string())?;
            if let Some(ref mut b) = g.bias {
                *b = Var::new(b.tensor.clone(), true).map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    }

    /// Restore `requires_grad` flags after router-only warmup: always unfreezes
    /// `loop_adapters`, restores `moe.routed_experts` when `keep_backbone_frozen`
    /// is `true` (matching `freeze_backbone_preserving_routing`), and unfreezes
    /// transformer blocks when `keep_backbone_frozen` is `false`.
    ///
    /// # Errors
    ///
    /// Returns an error string if updating `requires_grad` fails.
    pub fn restore_after_router_warmup(
        &mut self,
        keep_backbone_frozen: bool,
    ) -> Result<(), String> {
        if keep_backbone_frozen {
            for blk in self
                .prelude
                .iter_mut()
                .chain(self.core.iter_mut())
                .chain(self.coda.iter_mut())
            {
                if let Some(ref mut moe) = blk.moe {
                    for exp in &mut moe.routed_experts {
                        exp.set_requires_grad(true)?;
                    }
                }
            }
        } else {
            self.unfreeze_transformer_blocks()?;
        }
        for row in &mut self.loop_adapters {
            for ad in row {
                ad.residual_scale =
                    Var::new(ad.residual_scale.tensor.clone(), true).map_err(|e| e.to_string())?;
                if let Some(ref mut pg) = ad.prelude_gate {
                    *pg = Var::new(pg.tensor.clone(), true).map_err(|e| e.to_string())?;
                }
                if let Some(ref mut nb) = ad.norm_bias_scale {
                    *nb = Var::new(nb.tensor.clone(), true).map_err(|e| e.to_string())?;
                }
                if let Some((ref mut a, ref mut b)) = ad.loop_lora {
                    *a = Var::new(a.tensor.clone(), true).map_err(|e| e.to_string())?;
                    *b = Var::new(b.tensor.clone(), true).map_err(|e| e.to_string())?;
                }
            }
        }
        Ok(())
    }

    /// Freeze `prelude_gate` and `norm_bias_scale` on all recurrent loop adapters
    /// (keeping `residual_scale` trainable) so post-distill models remain eligible
    /// for the zero-D2H compacted GPU decode path (`can_run_sparse_mol_mod`).
    ///
    /// # Errors
    ///
    /// Returns an error string if updating `requires_grad` fails.
    pub fn freeze_sparse_incompatible_adapters(&mut self) -> Result<(), String> {
        for row in &mut self.loop_adapters {
            for ad in row {
                if let Some(ref mut pg) = ad.prelude_gate {
                    *pg = Var::new(pg.tensor.clone(), false).map_err(|e| e.to_string())?;
                }
                if let Some(ref mut nb) = ad.norm_bias_scale {
                    *nb = Var::new(nb.tensor.clone(), false).map_err(|e| e.to_string())?;
                }
            }
        }
        Ok(())
    }

    /// Unfreeze `embed_tokens`, `prelude`, `core`, `coda`, `norm`, and `lm_head`
    /// for low-LR full recovery fine-tuning.
    ///
    /// # Errors
    ///
    /// Returns an error string if updating `requires_grad` fails.
    pub fn unfreeze_core(&mut self) -> Result<(), String> {
        self.set_backbone_requires_grad(true, true)
    }

    fn set_backbone_requires_grad(
        &mut self,
        requires_grad: bool,
        include_routing: bool,
    ) -> Result<(), String> {
        self.embed_tokens.weight = Var::new(self.embed_tokens.weight.tensor.clone(), requires_grad)
            .map_err(|e| e.to_string())?;
        for blk in self
            .prelude
            .iter_mut()
            .chain(self.core.iter_mut())
            .chain(self.coda.iter_mut())
        {
            if include_routing {
                blk.set_base_requires_grad(requires_grad)?;
            } else {
                blk.set_dense_backbone_requires_grad(requires_grad)?;
            }
        }
        self.norm.weight =
            Var::new(self.norm.weight.tensor.clone(), requires_grad).map_err(|e| e.to_string())?;
        if let Some(ref mut h) = self.lm_head {
            h.weight =
                Var::new(h.weight.tensor.clone(), requires_grad).map_err(|e| e.to_string())?;
            if let Some(ref mut b) = h.bias {
                *b = Var::new(b.tensor.clone(), requires_grad).map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    }

    /// Project normalized hidden states `[..., D]` into vocabulary logits `[..., V]`.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] on shape mismatch or backend failure.
    pub fn project_lm_head(&self, hidden: &Var<T, B>) -> Result<Var<T, B>, ModuleError<B::Error>> {
        project_lm_head_shared(&self.embed_tokens, self.lm_head.as_ref(), hidden)
    }

    /// Enable a trainable `[1, hidden_size]` mask-token embedding for `BlockDiffusion`
    /// NAR training & serving, initialized to the mean of pretrained token embeddings
    /// (sampled over the first `min(vocab, 4096)` rows) so it starts cleanly inside
    /// the model's embedding manifold with zero EOS/stop-token bias.
    ///
    /// # Errors
    ///
    /// Returns an error if `mask_id >= vocab_size` or tensor creation fails.
    pub fn enable_nar_mask_embedding(&mut self, mask_id: usize) -> Result<(), String> {
        let vocab = self.config.base.vocab_size;
        let d = self.config.base.hidden_size;
        if mask_id >= vocab {
            return Err(format!(
                "nar mask_id ({mask_id}) must be < vocab_size ({vocab})"
            ));
        }
        let sample_rows = vocab.clamp(1, 4096);
        let embed_slice = self
            .embed_tokens
            .weight
            .tensor
            .slice(&[(0, sample_rows), (0, d)]);
        let flat = embed_slice.to_vec().map_err(|e| e.to_string())?;
        let mut mean_f64 = vec![0.0_f64; d];
        for r in 0..sample_rows {
            let row = &flat[r * d..(r + 1) * d];
            for (c, &v) in row.iter().enumerate() {
                mean_f64[c] += <T as NumericElement>::to_f64(v);
            }
        }
        let inv = 1.0_f64 / <f64 as FloatElement>::from_count(sample_rows);
        let init_vals: Vec<T> = mean_f64
            .into_iter()
            .map(|v| <T as FloatElement>::from_f64(v * inv))
            .collect();
        let backend = B::default();
        let t = Tensor::from_slice_on([1, d], &init_vals, &backend).map_err(|e| e.to_string())?;
        let var = Var::new(t, true).map_err(|e| e.to_string())?;
        self.nar_mask_embed = Some((mask_id, var));
        Ok(())
    }

    /// Collect all trainable named parameters (filtering `requires_grad`).
    #[must_use]
    pub fn trainable_named_parameters(&self) -> Vec<Parameter<T, B>> {
        let mut out = Vec::new();
        if self.embed_tokens.weight.grad.is_some() {
            out.push(Parameter::new(
                self.embed_tokens.weight.clone(),
                "model.embed_tokens.weight".to_owned(),
            ));
        }
        if let Some((_, ref me)) = self.nar_mask_embed {
            if me.grad.is_some() {
                out.push(Parameter::new(
                    me.clone(),
                    "model.nar_mask_embed".to_owned(),
                ));
            }
        }
        for (i, blk) in self.prelude.iter().enumerate() {
            for p in blk.trainable_named_parameters(i) {
                if p.var.grad.is_some() {
                    out.push(Parameter::new(p.var, format!("prelude.{}", p.name)));
                }
            }
        }
        for (b, blk) in self.core.iter().enumerate() {
            for p in blk.trainable_named_parameters(b) {
                if p.var.grad.is_some() {
                    out.push(Parameter::new(p.var, format!("core.{}", p.name)));
                }
            }
        }
        for (i, blk) in self.coda.iter().enumerate() {
            for p in blk.trainable_named_parameters(i) {
                if p.var.grad.is_some() {
                    out.push(Parameter::new(p.var, format!("coda.{}", p.name)));
                }
            }
        }
        for (r, row) in self.loop_adapters.iter().enumerate() {
            for (b, ad) in row.iter().enumerate() {
                for p in ad.named_parameters(&format!("loop_adapters.{r}.{b}")) {
                    if p.var.grad.is_some() {
                        out.push(p);
                    }
                }
            }
        }
        for (r, gate) in self.mol_halting_gates.iter().enumerate() {
            for p in gate.named_parameters() {
                if p.var.grad.is_some() {
                    out.push(p.with_prefix(&format!("mol_halting_gates.{r}")));
                }
            }
        }
        for (b, router) in self.mod_routers.iter().enumerate() {
            for p in router.named_parameters() {
                if p.var.grad.is_some() {
                    out.push(p.with_prefix(&format!("mod_routers.{b}")));
                }
            }
        }
        if self.norm.weight.grad.is_some() {
            out.push(Parameter::new(
                self.norm.weight.clone(),
                "model.norm.weight".to_owned(),
            ));
        }
        if let Some(ref h) = self.lm_head {
            for p in h.named_parameters() {
                if p.var.grad.is_some() {
                    out.push(p.with_prefix("lm_head"));
                }
            }
        }
        out
    }

    /// Collect mutable references to trainable [`Var`]s in exact canonical order
    /// matching [`Self::trainable_named_parameters`].
    pub fn trainable_vars_mut(&mut self) -> Vec<&mut Var<T, B>> {
        let mut out: Vec<&mut Var<T, B>> = Vec::new();
        if self.embed_tokens.weight.grad.is_some() {
            out.push(&mut self.embed_tokens.weight);
        }
        if let Some((_, ref mut me)) = self.nar_mask_embed {
            if me.grad.is_some() {
                out.push(me);
            }
        }
        for blk in &mut self.prelude {
            let mut slot = Vec::new();
            blk.push_trainable_vars_mut(&mut slot);
            for v in slot {
                if v.grad.is_some() {
                    out.push(v);
                }
            }
        }
        for blk in &mut self.core {
            let mut slot = Vec::new();
            blk.push_trainable_vars_mut(&mut slot);
            for v in slot {
                if v.grad.is_some() {
                    out.push(v);
                }
            }
        }
        for blk in &mut self.coda {
            let mut slot = Vec::new();
            blk.push_trainable_vars_mut(&mut slot);
            for v in slot {
                if v.grad.is_some() {
                    out.push(v);
                }
            }
        }
        for row in &mut self.loop_adapters {
            for ad in row {
                let mut slot = Vec::new();
                ad.push_trainable_vars_mut(&mut slot);
                for v in slot {
                    if v.grad.is_some() {
                        out.push(v);
                    }
                }
            }
        }
        for gate in &mut self.mol_halting_gates {
            if gate.weight.grad.is_some() {
                out.push(&mut gate.weight);
            }
            if let Some(ref mut b) = gate.bias {
                if b.grad.is_some() {
                    out.push(b);
                }
            }
        }
        for router in &mut self.mod_routers {
            if router.weight.grad.is_some() {
                out.push(&mut router.weight);
            }
            if let Some(ref mut b) = router.bias {
                if b.grad.is_some() {
                    out.push(b);
                }
            }
        }
        if self.norm.weight.grad.is_some() {
            out.push(&mut self.norm.weight);
        }
        if let Some(ref mut h) = self.lm_head {
            if h.weight.grad.is_some() {
                out.push(&mut h.weight);
            }
            if let Some(ref mut b) = h.bias {
                if b.grad.is_some() {
                    out.push(b);
                }
            }
        }
        out
    }

    fn attn_scale_multiplier(&self, kv_len: usize) -> f64 {
        // NOTE: `self.rope.mscale()` is already baked into `cos`/`sin` tables;
        // do NOT multiply it into the softmax scale factor (would cube it as mscale³).
        log_length_attention_scale(
            kv_len,
            self.config.rope_table_cap,
            self.config.log_length_scale_alpha,
        )
    }

    fn embed_input_ids(&self, input_ids: &[usize], batch_size: usize) -> Result<Var<T, B>, String> {
        embed_token_ids(
            &self.embed_tokens,
            self.config.base.vocab_size,
            input_ids,
            batch_size,
        )
    }

    /// Execute one core block with optional MoD routing (returning `(h_next, mod_aux_opt, skipped, total, routing_aux)`).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn run_core_block(
        &self,
        block_idx: usize,
        loop_idx: usize,
        h_in: &Var<T, B>,
        position_offset: usize,
        cache_opt: Option<&mut KvCache<T, B>>,
        readonly_cache: Option<&KvCache<T, B>>,
        attn_scale: f64,
        block_bidir: Option<(usize, usize)>,
        prebuilt_mask: Option<&Var<T, B>>,
        backend: &B,
    ) -> Result<
        (
            Var<T, B>,
            Option<Var<T, B>>,
            usize,
            usize,
            BlockRoutingAux<T, B>,
        ),
        String,
    > {
        let block = &self.core[block_idx];
        let sh = h_in.tensor.shape();
        let batch = sh[0];
        let seq = sh[1];
        let d_model = sh[2];
        let mod_cfg = &self.config.mod_cfg;
        // Single-token causal SparseMoD parity with Metal `mod_route_and_compact`:
        // only active on read-only shared-KV decode (`loop_idx >= 1`, `seq == 1`).
        if mod_cfg.enabled && mod_cfg.sparse_decode && seq == 1 && readonly_cache.is_some() {
            let ro_cache = readonly_cache.ok_or("invariant: readonly_cache checked")?;
            let router = &self.mod_routers[block_idx];
            let logits = router.forward(h_in).map_err(|e| e.to_string())?;
            let probs = sigmoid(&logits).map_err(|e| e.to_string())?;
            let scores_raw = probs.tensor.to_vec().map_err(|e| e.to_string())?;
            let thr = mod_cfg.decode_threshold;
            let mut active = Vec::with_capacity(batch);
            for (b, &p) in scores_raw.iter().enumerate() {
                if <T as NumericElement>::to_f64(p) >= thr {
                    active.push(b);
                }
            }
            if active.is_empty() {
                return Ok((h_in.clone(), None, batch, batch, BlockRoutingAux::default()));
            }
            let (full_out, r_aux) = block
                .forward_with_shared_kv_and_aux(
                    h_in,
                    &self.rope,
                    position_offset,
                    None,
                    ro_cache,
                    attn_scale,
                )
                .map_err(|e| e.to_string())?;
            let delta = coeus_autograd::sub(&full_out, h_in).map_err(|e| e.to_string())?;
            let mut mask_vals = vec![T::ZERO; batch];
            for &b in &active {
                mask_vals[b] = T::ONE;
            }
            let mask_t = Tensor::from_slice_on([batch, 1, 1], &mask_vals, backend)
                .map_err(|e| e.to_string())?;
            let mask_v = Var::new(mask_t, false).map_err(|e| e.to_string())?;
            // Preserve gradient flow through `probs` when autograd is enabled
            // (partial-batch compute compaction runs on GPU via `MetalSparseDepthLoopOps`).
            let gate_v = coeus_autograd::mul(&probs, &mask_v).map_err(|e| e.to_string())?;
            let scaled_delta = coeus_autograd::mul(&delta, &gate_v).map_err(|e| e.to_string())?;
            let h_out = coeus_autograd::add(h_in, &scaled_delta).map_err(|e| e.to_string())?;
            return Ok((h_out, None, batch - active.len(), batch, r_aux));
        }
        // For zero-D2H SparseMoD with Shared-KV and multiple loops, keep Loop 0
        // un-gated during prefill/training just like decode (`loop_idx >= 1`):
        // Loop 0 preserves the full pretrained backbone and Shared-KV without
        // step-0 `sigmoid(0) = 0.5` MLP halving, while Loops 1..R route via MoD.
        let skip_mod_on_loop0 = mod_cfg.sparse_decode
            && self.config.shared_kv_across_loops
            && self.config.num_loops > 1
            && loop_idx == 0;
        let mod_active = mod_cfg.enabled
            && !skip_mod_on_loop0
            && seq >= mod_cfg.min_seq_len
            && mod_cfg.capacity_ratio < 1.0
            && seq > 1;

        if !mod_active {
            let (h_out, r_aux) = if let Some(ro_cache) = readonly_cache {
                block
                    .forward_with_shared_kv_bidir_mask_and_aux(
                        h_in,
                        &self.rope,
                        position_offset,
                        None,
                        ro_cache,
                        attn_scale,
                        block_bidir,
                        prebuilt_mask,
                    )
                    .map_err(|e| e.to_string())?
            } else {
                block
                    .forward_with_mask_scale_bidir_and_aux(
                        h_in,
                        &self.rope,
                        position_offset,
                        cache_opt,
                        prebuilt_mask,
                        attn_scale,
                        block_bidir,
                    )
                    .map_err(|e| e.to_string())?
            };
            return Ok((h_out, None, 0, batch * seq, r_aux));
        }

        let cap = ((<f64 as FloatElement>::from_count(seq) * mod_cfg.capacity_ratio).ceil()
            as usize)
            .clamp(1, seq);
        if cap == seq {
            let (h_out, r_aux) = if let Some(ro_cache) = readonly_cache {
                block
                    .forward_with_shared_kv_bidir_mask_and_aux(
                        h_in,
                        &self.rope,
                        position_offset,
                        None,
                        ro_cache,
                        attn_scale,
                        block_bidir,
                        prebuilt_mask,
                    )
                    .map_err(|e| e.to_string())?
            } else {
                block
                    .forward_with_mask_scale_bidir_and_aux(
                        h_in,
                        &self.rope,
                        position_offset,
                        cache_opt,
                        prebuilt_mask,
                        attn_scale,
                        block_bidir,
                    )
                    .map_err(|e| e.to_string())?
            };
            return Ok((h_out, None, 0, batch * seq, r_aux));
        }

        let router = &self.mod_routers[block_idx];
        let grad_enabled = coeus_autograd::is_grad_enabled();
        let route_on =
            |x: &Var<T, B>| -> Result<(Var<T, B>, Option<Var<T, B>>, Vec<Vec<usize>>), String> {
                let logits = router.forward(x).map_err(|e| e.to_string())?;
                let probs = sigmoid(&logits).map_err(|e| e.to_string())?;
                let scores_raw = logits.tensor.to_vec().map_err(|e| e.to_string())?;
                let scores_f64: Vec<f64> = scores_raw
                    .iter()
                    .map(|&v| <T as NumericElement>::to_f64(v))
                    .collect();
                let selected = select_mod_indices_host(&scores_f64, batch, seq, cap);
                let aux = if grad_enabled {
                    let mut sel_vals = vec![T::ZERO; batch * seq];
                    for (b, row) in selected.iter().enumerate() {
                        for &orig_idx in row {
                            sel_vals[b * seq + orig_idx] = T::ONE;
                        }
                    }
                    let sel_t = Tensor::from_slice_on([batch, seq, 1], &sel_vals, backend)
                        .map_err(|e| e.to_string())?;
                    let sel_v = Var::new(sel_t, false).map_err(|e| e.to_string())?;
                    let diff = coeus_autograd::sub(&probs, &sel_v).map_err(|e| e.to_string())?;
                    let sq = coeus_autograd::mul(&diff, &diff).map_err(|e| e.to_string())?;
                    let mse = coeus_autograd::mean(&sq).map_err(|e| e.to_string())?;
                    let aux_v = if mod_cfg.aux_loss_weight > 0.0 {
                        let w = scalar_var(mod_cfg.aux_loss_weight, backend)?;
                        coeus_autograd::mul(&mse, &w).map_err(|e| e.to_string())?
                    } else {
                        mse
                    };
                    let total_aux = if mod_cfg.causal_predictor_weight > 0.0 {
                        // Causal MoD predictor BCE: trains `sigmoid(s)` to predict top-C
                        // membership strictly from the token's own hidden state so decode
                        // threshold filtering matches prefill capacity selection.
                        let eps_v = scalar_var(1e-6, backend)?;
                        let one_v = scalar_var(1.0, backend)?;
                        let p_safe =
                            coeus_autograd::add(&probs, &eps_v).map_err(|e| e.to_string())?;
                        let one_m_p =
                            coeus_autograd::sub(&one_v, &probs).map_err(|e| e.to_string())?;
                        let one_m_p_safe =
                            coeus_autograd::add(&one_m_p, &eps_v).map_err(|e| e.to_string())?;
                        let ln_p = coeus_autograd::log(&p_safe).map_err(|e| e.to_string())?;
                        let ln_1mp =
                            coeus_autograd::log(&one_m_p_safe).map_err(|e| e.to_string())?;
                        let one_m_y =
                            coeus_autograd::sub(&one_v, &sel_v).map_err(|e| e.to_string())?;
                        let pos = coeus_autograd::mul(&sel_v, &ln_p).map_err(|e| e.to_string())?;
                        let neg =
                            coeus_autograd::mul(&one_m_y, &ln_1mp).map_err(|e| e.to_string())?;
                        let sum_t = coeus_autograd::add(&pos, &neg).map_err(|e| e.to_string())?;
                        let neg_one = scalar_var(-mod_cfg.causal_predictor_weight, backend)?;
                        let mean_t = coeus_autograd::mean(&sum_t).map_err(|e| e.to_string())?;
                        let bce =
                            coeus_autograd::mul(&mean_t, &neg_one).map_err(|e| e.to_string())?;
                        coeus_autograd::add(&aux_v, &bce).map_err(|e| e.to_string())?
                    } else {
                        aux_v
                    };
                    Some(total_aux)
                } else {
                    None
                };
                Ok((probs, aux, selected))
            };

        // Branch 1: Loop 0 (or non-shared-KV) — run FULL attention for all S tokens
        // so Shared-KV holds 100% of tokens with zero holes, then route heavy SwiGLU MLP
        // exclusively over the top-`cap` tokens!
        let skipped = batch * (seq - cap);
        let total = batch * seq;
        if readonly_cache.is_none() || loop_idx == 0 {
            let (attn_delta, moh_dec) = block
                .forward_attn_delta_with_scale_bidir_and_aux(
                    h_in,
                    &self.rope,
                    position_offset,
                    cache_opt,
                    prebuilt_mask,
                    attn_scale,
                    block_bidir,
                )
                .map_err(|e| e.to_string())?;
            let h_mid = coeus_autograd::add(h_in, &attn_delta).map_err(|e| e.to_string())?;
            let (probs, aux, selected) = route_on(&h_mid)?;
            let (h_out, moe_out) = if grad_enabled {
                let (p_t, _sel_t) = build_mod_matrices::<T, B>(&selected, seq, cap, backend)?;
                let p_v = Var::new(p_t, false).map_err(|e| e.to_string())?;
                let pt_v = coeus_autograd::permute(&p_v, &[0, 2, 1]).map_err(|e| e.to_string())?;
                let h_sub = coeus_autograd::matmul(&p_v, &h_mid).map_err(|e| e.to_string())?;
                let g_sub = coeus_autograd::matmul(&p_v, &probs).map_err(|e| e.to_string())?;
                let (mlp_sub, m_out) = block
                    .forward_mlp_delta_with_aux(&h_sub)
                    .map_err(|e| e.to_string())?;
                let gated_sub = coeus_autograd::mul(&mlp_sub, &g_sub).map_err(|e| e.to_string())?;
                let scattered =
                    coeus_autograd::matmul(&pt_v, &gated_sub).map_err(|e| e.to_string())?;
                (
                    coeus_autograd::add(&h_mid, &scattered).map_err(|e| e.to_string())?,
                    m_out,
                )
            } else {
                let h_sub =
                    gather_rows_no_grad(&h_mid.tensor, &selected, seq, cap, d_model, backend)?;
                let (mlp_sub, m_out) = block
                    .forward_mlp_delta_with_aux(&h_sub)
                    .map_err(|e| e.to_string())?;
                let scattered = scatter_add_rows_no_grad(
                    &h_mid.tensor,
                    &mlp_sub.tensor,
                    &probs.tensor,
                    &selected,
                    seq,
                    cap,
                    d_model,
                    backend,
                )?;
                (scattered, m_out)
            };
            let r_aux =
                DecoderBlock::combine_routing_aux(moh_dec, moe_out).map_err(|e| e.to_string())?;
            return Ok((h_out, aux, skipped, total, r_aux));
        }

        // Branch 2: Loops 1..R with Shared-KV — route BOTH attention AND SwiGLU MLP
        // strictly over the top-`cap` tokens, using each token's exact original position!
        let ro_cache = readonly_cache.ok_or("missing read-only cache for MoD loop > 0")?;
        let (probs, aux, selected) = route_on(h_in)?;
        let merge_row_aux =
            |rows: Vec<BlockRoutingAux<T, B>>| -> Result<BlockRoutingAux<T, B>, String> {
                let mut out = BlockRoutingAux::default();
                let mut moh_cnt = 0usize;
                let mut moe_cnt = 0usize;
                let mut moh_ratio_sum = 0.0_f64;
                let mut moe_cv_sum = 0.0_f64;
                let mut moe_ent_sum = 0.0_f64;
                let mut moh_loads_acc: Option<Vec<f64>> = None;
                let mut moe_loads_acc: Option<Vec<f64>> = None;
                let inv_b = 1.0 / <f64 as FloatElement>::from_count(rows.len().max(1));
                let inv_b_v = scalar_var(inv_b, backend)?;
                for r_aux in rows {
                    if let Some(v) = r_aux.moh_balance_loss {
                        let scaled =
                            coeus_autograd::mul(&v, &inv_b_v).map_err(|e| e.to_string())?;
                        add_opt_loss(&mut out.moh_balance_loss, scaled)?;
                    }
                    if let Some(v) = r_aux.moe_balance_loss {
                        let scaled =
                            coeus_autograd::mul(&v, &inv_b_v).map_err(|e| e.to_string())?;
                        add_opt_loss(&mut out.moe_balance_loss, scaled)?;
                    }
                    if let Some(v) = r_aux.router_z_loss {
                        let scaled =
                            coeus_autograd::mul(&v, &inv_b_v).map_err(|e| e.to_string())?;
                        add_opt_loss(&mut out.router_z_loss, scaled)?;
                    }
                    if let Some(r) = r_aux.moh_active_head_ratio {
                        moh_ratio_sum += r;
                        moh_cnt += 1;
                    }
                    if let Some(cv) = r_aux.moe_load_cv {
                        moe_cv_sum += cv;
                        moe_cnt += 1;
                    }
                    if let Some(ent) = r_aux.moe_routing_entropy {
                        moe_ent_sum += ent;
                    }
                    if let Some(loads) = r_aux.moh_slot_loads {
                        match moh_loads_acc {
                            Some(ref mut acc) if acc.len() == loads.len() => {
                                for (dst, src) in acc.iter_mut().zip(loads.iter()) {
                                    *dst += *src;
                                }
                            }
                            _ => moh_loads_acc = Some(loads),
                        }
                    }
                    if let Some(loads) = r_aux.moe_slot_loads {
                        match moe_loads_acc {
                            Some(ref mut acc) if acc.len() == loads.len() => {
                                for (dst, src) in acc.iter_mut().zip(loads.iter()) {
                                    *dst += *src;
                                }
                            }
                            _ => moe_loads_acc = Some(loads),
                        }
                    }
                }
                if moh_cnt > 0 {
                    let inv_m = 1.0 / <f64 as FloatElement>::from_count(moh_cnt);
                    out.moh_active_head_ratio = Some(moh_ratio_sum * inv_m);
                    out.moh_slot_loads = moh_loads_acc.map(|mut v| {
                        for x in &mut v {
                            *x *= inv_m;
                        }
                        v
                    });
                }
                if moe_cnt > 0 {
                    let inv_e = 1.0 / <f64 as FloatElement>::from_count(moe_cnt);
                    out.moe_load_cv = Some(moe_cv_sum * inv_e);
                    out.moe_routing_entropy = Some(moe_ent_sum * inv_e);
                    out.moe_slot_loads = moe_loads_acc.map(|mut v| {
                        for x in &mut v {
                            *x *= inv_e;
                        }
                        v
                    });
                }
                Ok(out)
            };
        let (h_out, r_aux) = if !grad_enabled {
            let h_sub = gather_rows_no_grad(&h_in.tensor, &selected, seq, cap, d_model, backend)?;
            let (delta_sub, r_aux) = if batch == 1 {
                let abs_pos: Vec<usize> =
                    selected[0].iter().map(|&i| position_offset + i).collect();
                let (attn_sub, moh_dec) = block
                    .forward_attn_shared_kv_delta_batch_row_bidir_and_aux(
                        &h_sub,
                        &self.rope,
                        position_offset,
                        Some(&abs_pos),
                        ro_cache,
                        Some(0),
                        attn_scale,
                        block_bidir,
                    )
                    .map_err(|e| e.to_string())?;
                let h_mid_sub =
                    coeus_autograd::add(&h_sub, &attn_sub).map_err(|e| e.to_string())?;
                let (mlp_sub, moe_out) = block
                    .forward_mlp_delta_with_aux(&h_mid_sub)
                    .map_err(|e| e.to_string())?;
                let r_aux = DecoderBlock::combine_routing_aux(moh_dec, moe_out)
                    .map_err(|e| e.to_string())?;
                (
                    coeus_autograd::add(&attn_sub, &mlp_sub).map_err(|e| e.to_string())?,
                    r_aux,
                )
            } else {
                let mut joined = vec![T::ZERO; batch * cap * d_model];
                let mut row_auxs = Vec::with_capacity(batch);
                for (b, row_sel) in selected.iter().enumerate() {
                    let row_h = Var::new(
                        h_sub.tensor.slice(&[(b, b + 1), (0, cap), (0, d_model)]),
                        false,
                    )
                    .map_err(|e| e.to_string())?;
                    let abs_pos: Vec<usize> =
                        row_sel.iter().map(|&i| position_offset + i).collect();
                    let (row_attn, moh_dec) = block
                        .forward_attn_shared_kv_delta_batch_row_bidir_and_aux(
                            &row_h,
                            &self.rope,
                            position_offset,
                            Some(&abs_pos),
                            ro_cache,
                            Some(b),
                            attn_scale,
                            block_bidir,
                        )
                        .map_err(|e| e.to_string())?;
                    let row_mid =
                        coeus_autograd::add(&row_h, &row_attn).map_err(|e| e.to_string())?;
                    let (row_mlp, moe_out) = block
                        .forward_mlp_delta_with_aux(&row_mid)
                        .map_err(|e| e.to_string())?;
                    row_auxs.push(
                        DecoderBlock::combine_routing_aux(moh_dec, moe_out)
                            .map_err(|e| e.to_string())?,
                    );
                    let row_d =
                        coeus_autograd::add(&row_attn, &row_mlp).map_err(|e| e.to_string())?;
                    let rv = row_d.tensor.to_vec().map_err(|e| e.to_string())?;
                    let dst = b * cap * d_model;
                    joined[dst..dst + cap * d_model].copy_from_slice(&rv);
                }
                let joined_v = Var::new(
                    Tensor::from_slice_on([batch, cap, d_model], &joined, backend)
                        .map_err(|e| e.to_string())?,
                    false,
                )
                .map_err(|e| e.to_string())?;
                (joined_v, merge_row_aux(row_auxs)?)
            };
            let scattered = scatter_add_rows_no_grad(
                &h_in.tensor,
                &delta_sub.tensor,
                &probs.tensor,
                &selected,
                seq,
                cap,
                d_model,
                backend,
            )?;
            (scattered, r_aux)
        } else {
            let (p_t, _sel_t) = build_mod_matrices::<T, B>(&selected, seq, cap, backend)?;
            let p_v = Var::new(p_t, false).map_err(|e| e.to_string())?;
            let pt_v = coeus_autograd::permute(&p_v, &[0, 2, 1]).map_err(|e| e.to_string())?;
            let h_sub = coeus_autograd::matmul(&p_v, h_in).map_err(|e| e.to_string())?;
            let g_sub = coeus_autograd::matmul(&p_v, &probs).map_err(|e| e.to_string())?;

            if batch == 1 {
                let abs_pos: Vec<usize> =
                    selected[0].iter().map(|&i| position_offset + i).collect();
                let (attn_sub, moh_dec) = block
                    .forward_attn_shared_kv_delta_batch_row_bidir_and_aux(
                        &h_sub,
                        &self.rope,
                        position_offset,
                        Some(&abs_pos),
                        ro_cache,
                        Some(0),
                        attn_scale,
                        block_bidir,
                    )
                    .map_err(|e| e.to_string())?;
                let h_mid_sub =
                    coeus_autograd::add(&h_sub, &attn_sub).map_err(|e| e.to_string())?;
                let (mlp_sub, moe_out) = block
                    .forward_mlp_delta_with_aux(&h_mid_sub)
                    .map_err(|e| e.to_string())?;
                let r_aux = DecoderBlock::combine_routing_aux(moh_dec, moe_out)
                    .map_err(|e| e.to_string())?;
                let total_delta_sub =
                    coeus_autograd::add(&attn_sub, &mlp_sub).map_err(|e| e.to_string())?;
                let gated_sub =
                    coeus_autograd::mul(&total_delta_sub, &g_sub).map_err(|e| e.to_string())?;
                let scattered =
                    coeus_autograd::matmul(&pt_v, &gated_sub).map_err(|e| e.to_string())?;
                (
                    coeus_autograd::add(h_in, &scattered).map_err(|e| e.to_string())?,
                    r_aux,
                )
            } else {
                // Per-batch-row exact causal positions, KV batch row isolation, and
                // differentiable matrix gather/scatter across CPU, WGPU, and Metal.
                let mut acc = h_in.clone();
                let mut row_auxs = Vec::with_capacity(batch);
                let h_flat = coeus_autograd::reshape(h_in, [batch, seq * d_model])
                    .map_err(|e| e.to_string())?;
                let p_flat =
                    coeus_autograd::reshape(&probs, [batch, seq]).map_err(|e| e.to_string())?;
                for (b, row_sel) in selected.iter().enumerate() {
                    let mut e_vals = vec![T::ZERO; batch];
                    e_vals[b] = T::ONE;
                    let e_row = Var::new(
                        Tensor::from_slice_on([1, batch], &e_vals, backend)
                            .map_err(|e| e.to_string())?,
                        false,
                    )
                    .map_err(|e| e.to_string())?;
                    let row_full =
                        coeus_autograd::matmul(&e_row, &h_flat).map_err(|e| e.to_string())?;
                    let row_full = coeus_autograd::reshape(&row_full, [1, seq, d_model])
                        .map_err(|e| e.to_string())?;
                    let row_p_full =
                        coeus_autograd::matmul(&e_row, &p_flat).map_err(|e| e.to_string())?;
                    let row_p_full = coeus_autograd::reshape(&row_p_full, [1, seq, 1])
                        .map_err(|e| e.to_string())?;

                    let row_p =
                        Var::new(p_v.tensor.slice(&[(b, b + 1), (0, cap), (0, seq)]), false)
                            .map_err(|e| e.to_string())?;
                    let row_pt =
                        coeus_autograd::permute(&row_p, &[0, 2, 1]).map_err(|e| e.to_string())?;
                    let row_h =
                        coeus_autograd::matmul(&row_p, &row_full).map_err(|e| e.to_string())?;
                    let row_g =
                        coeus_autograd::matmul(&row_p, &row_p_full).map_err(|e| e.to_string())?;

                    let abs_pos: Vec<usize> =
                        row_sel.iter().map(|&i| position_offset + i).collect();
                    let (row_attn, moh_dec) = block
                        .forward_attn_shared_kv_delta_batch_row_bidir_and_aux(
                            &row_h,
                            &self.rope,
                            position_offset,
                            Some(&abs_pos),
                            ro_cache,
                            Some(b),
                            attn_scale,
                            block_bidir,
                        )
                        .map_err(|e| e.to_string())?;
                    let row_mid =
                        coeus_autograd::add(&row_h, &row_attn).map_err(|e| e.to_string())?;
                    let (row_mlp, moe_out) = block
                        .forward_mlp_delta_with_aux(&row_mid)
                        .map_err(|e| e.to_string())?;
                    row_auxs.push(
                        DecoderBlock::combine_routing_aux(moh_dec, moe_out)
                            .map_err(|e| e.to_string())?,
                    );
                    let row_delta =
                        coeus_autograd::add(&row_attn, &row_mlp).map_err(|e| e.to_string())?;
                    let row_gated =
                        coeus_autograd::mul(&row_delta, &row_g).map_err(|e| e.to_string())?;
                    let row_scat =
                        coeus_autograd::matmul(&row_pt, &row_gated).map_err(|e| e.to_string())?;
                    let e_v = Var::new(
                        Tensor::from_slice_on([batch, 1, 1], &e_vals, backend)
                            .map_err(|e| e.to_string())?,
                        false,
                    )
                    .map_err(|e| e.to_string())?;
                    let full_scat =
                        coeus_autograd::mul(&row_scat, &e_v).map_err(|e| e.to_string())?;
                    acc = coeus_autograd::add(&acc, &full_scat).map_err(|e| e.to_string())?;
                }
                (acc, merge_row_aux(row_auxs)?)
            }
        };
        Ok((h_out, aux, skipped, total, r_aux))
    }

    /// Run full forward pass returning final normalized hidden states, intermediate
    /// distillation taps, differentiable MoL budget loss, and MoD aux loss.
    ///
    /// # Errors
    ///
    /// Returns an error string on shape mismatch, invalid cache slice length, or backend failure.
    pub fn forward_with_hidden_taps_and_aux(
        &self,
        input_ids: &[usize],
        batch_size: usize,
        position_offset: usize,
        caches: Option<&mut [KvCache<T, B>]>,
    ) -> Result<LoopedAuxOutput<T, B>, String> {
        self.forward_internal(input_ids, batch_size, position_offset, caches, false, None)
            .map(|(out, _)| out)
    }

    /// Forward pass with optional block-causal / intra-block bidirectional attention
    /// masking `Some((prefix_len, block_size))` for block-diffusion training.
    ///
    /// # Errors
    ///
    /// Returns an error string on invalid input or backend failure.
    pub fn forward_with_block_bidirectional(
        &self,
        input_ids: &[usize],
        batch_size: usize,
        position_offset: usize,
        block_bidir: Option<(usize, usize)>,
    ) -> Result<LoopedAuxOutput<T, B>, String> {
        self.forward_internal(
            input_ids,
            batch_size,
            position_offset,
            None,
            false,
            block_bidir,
        )
        .map(|(out, _)| out)
    }

    #[allow(clippy::too_many_lines, clippy::type_complexity)]
    fn forward_internal(
        &self,
        input_ids: &[usize],
        batch_size: usize,
        position_offset: usize,
        mut caches: Option<&mut [KvCache<T, B>]>,
        decode_early_exit: bool,
        block_bidir: Option<(usize, usize)>,
    ) -> Result<(LoopedAuxOutput<T, B>, usize), String> {
        let backend = B::default();
        let seq_len = input_ids.len() / batch_size.max(1);
        let expected_caches = if self.config.shared_kv_across_loops {
            self.prelude.len() + self.core.len() + self.coda.len()
        } else {
            self.prelude.len() + self.config.num_loops * self.core.len() + self.coda.len()
        };
        if let Some(ref c) = caches {
            if c.len() != expected_caches {
                return Err(format!(
                    "expected {expected_caches} KV caches, got {}",
                    c.len()
                ));
            }
        }
        // Eliminate train–serve skew: when `shared_kv_across_loops == true` and
        // caller passed `caches: None`, use ephemeral per-forward core caches so
        // loop 0 populates shared K/V (keeping loop-0 K/V attached to autograd)
        // and loops 1..R execute read-only Shared-KV + MoD Branch 2 identically to serving.
        let mut ephemeral_core_caches: Option<Vec<KvCache<T, B>>> =
            if caches.is_none() && self.config.shared_kv_across_loops && seq_len > 1 {
                Some((0..self.core.len()).map(|_| KvCache::new()).collect())
            } else {
                None
            };
        let kv_len_est = position_offset.saturating_add(seq_len);
        let attn_scale = self.attn_scale_multiplier(kv_len_est);
        // Build a single shared attention mask per forward pass when `caches.is_none()`
        // and `seq_len > 1`, avoiding 28–56x redundant mask allocations + H2D uploads.
        let (shared_mask, shared_mask_is_4d): (Option<Var<T, B>>, bool) =
            if caches.is_none() && seq_len > 1 {
                let q_positions: Vec<usize> = (position_offset..kv_len_est).collect();
                let n_heads = self.config.base.num_attention_heads;
                let n_kv = self.config.base.num_key_value_heads;
                if let Some((num_shared_kv, r_win, r_sink)) = self
                    .config
                    .moh
                    .as_ref()
                    .and_then(|m| m.routed_tier(n_heads, n_kv))
                    .filter(|&(_, r_win, _)| r_win > 0)
                {
                    (
                        Some(
                            build_head_tiered_attention_mask(
                                n_heads,
                                n_kv,
                                seq_len,
                                &q_positions,
                                0,
                                0,
                                num_shared_kv,
                                r_win,
                                r_sink,
                                block_bidir,
                                &backend,
                            )
                            .map_err(|e| e.to_string())?,
                        ),
                        true,
                    )
                } else if let Some((prefix_len, block_size)) = block_bidir {
                    (
                        Some(
                            build_block_bidirectional_attention_mask(
                                &q_positions,
                                seq_len,
                                0,
                                0,
                                prefix_len,
                                block_size,
                                &backend,
                            )
                            .map_err(|e| e.to_string())?,
                        ),
                        false,
                    )
                } else {
                    (None, false)
                }
            } else {
                (None, false)
            };
        // Dense boundary blocks (moh_gate == None) must not receive a 4D head-tiered
        // mask (which would defeat fast SDP dispatch and reallocate a causal mask).
        // When `block_bidir` is also active, give them the matching 3D block-bidir mask.
        let dense_block_mask: Option<Var<T, B>> = if shared_mask_is_4d {
            if let Some((prefix_len, block_size)) = block_bidir {
                let q_positions: Vec<usize> = (position_offset..kv_len_est).collect();
                Some(
                    build_block_bidirectional_attention_mask(
                        &q_positions,
                        seq_len,
                        0,
                        0,
                        prefix_len,
                        block_size,
                        &backend,
                    )
                    .map_err(|e| e.to_string())?,
                )
            } else {
                None
            }
        } else {
            None
        };
        let mask_for_block = |has_moh: bool| -> Option<&Var<T, B>> {
            if shared_mask_is_4d && !has_moh {
                dense_block_mask.as_ref()
            } else {
                shared_mask.as_ref()
            }
        };

        let mut h = self.embed_input_ids(input_ids, batch_size)?;
        if let Some((mask_id, ref mask_var)) = self.nar_mask_embed {
            if input_ids.contains(&mask_id) {
                let d = self.config.base.hidden_size;
                let total_toks = batch_size * seq_len;
                let mut keep_vals = vec![T::ONE; total_toks];
                let mut m_vals = vec![T::ZERO; total_toks];
                for (i, &tid) in input_ids.iter().enumerate() {
                    if tid == mask_id {
                        keep_vals[i] = T::ZERO;
                        m_vals[i] = T::ONE;
                    }
                }
                let keep_t = Tensor::from_slice_on([batch_size, seq_len, 1], &keep_vals, &backend)
                    .map_err(|e| e.to_string())?;
                let m_t = Tensor::from_slice_on([total_toks, 1], &m_vals, &backend)
                    .map_err(|e| e.to_string())?;
                let masked_2d = coeus_autograd::matmul(
                    &Var::new(m_t, false).map_err(|e| e.to_string())?,
                    mask_var,
                )
                .map_err(|e| e.to_string())?;
                let masked_3d = coeus_autograd::reshape(&masked_2d, [batch_size, seq_len, d])
                    .map_err(|e| e.to_string())?;
                let h_kept =
                    coeus_autograd::mul(&h, &Var::new(keep_t, false).map_err(|e| e.to_string())?)
                        .map_err(|e| e.to_string())?;
                h = coeus_autograd::add(&h_kept, &masked_3d).map_err(|e| e.to_string())?;
            }
        }
        let mut taps: Vec<Var<T, B>> = Vec::new();
        let mut mod_aux_acc: Option<Var<T, B>> = None;
        let mut mod_aux_count = 0usize;
        let mut mod_skipped = 0usize;
        let mut mod_total = 0usize;
        let unique_n = self.prelude.len() + self.core.len() + self.coda.len();
        let mut moh_aux_acc: Option<Var<T, B>> = None;
        let mut moh_aux_count = 0usize;
        let mut moe_aux_acc: Option<Var<T, B>> = None;
        let mut moe_aux_count = 0usize;
        let mut router_z_acc: Option<Var<T, B>> = None;
        let mut router_z_count = 0usize;
        let mut moh_ratio_sum = 0.0_f64;
        let mut moh_ratio_cnt = 0usize;
        let mut moe_cv_sum = 0.0_f64;
        let mut moe_ent_sum = 0.0_f64;
        let mut moe_stat_cnt = 0usize;
        let mut moh_slot_loads: Vec<Option<Vec<f64>>> = vec![None; unique_n];
        let mut moh_slot_counts: Vec<usize> = vec![0; unique_n];
        let mut moe_slot_loads: Vec<Option<Vec<f64>>> = vec![None; unique_n];
        let mut moe_slot_counts: Vec<usize> = vec![0; unique_n];

        let mut record_routing_aux =
            |blk_slot: usize, r_aux: BlockRoutingAux<T, B>| -> Result<(), String> {
                if let Some(v) = r_aux.moh_balance_loss {
                    add_opt_loss(&mut moh_aux_acc, v)?;
                    moh_aux_count += 1;
                }
                if let Some(v) = r_aux.moe_balance_loss {
                    add_opt_loss(&mut moe_aux_acc, v)?;
                    moe_aux_count += 1;
                }
                if let Some(v) = r_aux.router_z_loss {
                    add_opt_loss(&mut router_z_acc, v)?;
                    router_z_count += 1;
                }
                if let Some(r) = r_aux.moh_active_head_ratio {
                    moh_ratio_sum += r;
                    moh_ratio_cnt += 1;
                } else if self.config.moh.is_some() {
                    // Dense boundary blocks skipped by `skip_first_layers`/`skip_last_layers`
                    // keep 100% of attention heads active.
                    moh_ratio_sum += 1.0;
                    moh_ratio_cnt += 1;
                }
                if let Some(cv) = r_aux.moe_load_cv {
                    moe_cv_sum += cv;
                    moe_stat_cnt += 1;
                }
                if let Some(ent) = r_aux.moe_routing_entropy {
                    moe_ent_sum += ent;
                }
                if let Some(loads) = r_aux.moh_slot_loads {
                    if let Some(slot) = moh_slot_loads.get_mut(blk_slot) {
                        match slot {
                            Some(ref mut acc) if acc.len() == loads.len() => {
                                for (dst, src) in acc.iter_mut().zip(loads.iter()) {
                                    *dst += *src;
                                }
                            }
                            _ => *slot = Some(loads),
                        }
                        moh_slot_counts[blk_slot] += 1;
                    }
                }
                if let Some(loads) = r_aux.moe_slot_loads {
                    if let Some(slot) = moe_slot_loads.get_mut(blk_slot) {
                        match slot {
                            Some(ref mut acc) if acc.len() == loads.len() => {
                                for (dst, src) in acc.iter_mut().zip(loads.iter()) {
                                    *dst += *src;
                                }
                            }
                            _ => *slot = Some(loads),
                        }
                        moe_slot_counts[blk_slot] += 1;
                    }
                }
                Ok(())
            };

        // 1. Prelude layers (executed once).
        for (i, blk) in self.prelude.iter().enumerate() {
            let c_opt = caches.as_deref_mut().map(|cs| &mut cs[i]);
            let (h_next, r_aux) = blk
                .forward_with_mask_scale_bidir_and_aux(
                    &h,
                    &self.rope,
                    position_offset,
                    c_opt,
                    mask_for_block(blk.moh_gate.is_some()),
                    attn_scale,
                    block_bidir,
                )
                .map_err(|e| e.to_string())?;
            h = h_next;
            record_routing_aux(i, r_aux)?;
        }
        let prelude_ctx = h.clone();
        taps.push(h.clone());

        // 2. Recurrent core loops.
        let core_cache_base = self.prelude.len();
        let num_loops = self.config.num_loops;
        let use_mol_hard = self.config.mol.enabled
            && decode_early_exit
            && seq_len == 1
            && self.config.mol.exit_threshold < 1.0
            && self.config.shared_kv_across_loops;
        let use_mol_soft = self.config.mol.enabled
            && !use_mol_hard
            && (!decode_early_exit
                || (!self.config.shared_kv_across_loops && self.config.mol.exit_threshold < 1.0));

        let mut remain: Option<Var<T, B>> = if use_mol_soft {
            Some(
                Var::new(
                    Tensor::ones_on([batch_size, seq_len, 1], &backend)
                        .map_err(|e| e.to_string())?,
                    false,
                )
                .map_err(|e| e.to_string())?,
            )
        } else {
            None
        };
        let mut h_weighted: Option<Var<T, B>> = None;
        let mut expected_loops_var: Option<Var<T, B>> = None;
        let mut cum_halt_scalar = 0.0_f64;
        let mut remain_scalar = 1.0_f64;
        let mut executed_loops = 0usize;

        for r in 0..num_loops {
            for b in 0..self.core.len() {
                let h_prev = h.clone();
                let (h_blk, aux_opt, sk, tot, r_aux) = if self.config.shared_kv_across_loops {
                    let c_idx = core_cache_base + b;
                    if r == 0 {
                        let c_opt = if let Some(cs) = caches.as_deref_mut() {
                            Some(&mut cs[c_idx])
                        } else {
                            ephemeral_core_caches.as_deref_mut().map(|cs| &mut cs[b])
                        };
                        self.run_core_block(
                            b,
                            r,
                            &h,
                            position_offset,
                            c_opt,
                            None,
                            attn_scale,
                            block_bidir,
                            mask_for_block(self.core[b].moh_gate.is_some()),
                            &backend,
                        )?
                    } else {
                        let ro_opt = if let Some(cs) = caches.as_deref() {
                            Some(&cs[c_idx])
                        } else {
                            ephemeral_core_caches.as_deref().map(|cs| &cs[b])
                        };
                        self.run_core_block(
                            b,
                            r,
                            &h,
                            position_offset,
                            None,
                            ro_opt,
                            attn_scale,
                            block_bidir,
                            mask_for_block(self.core[b].moh_gate.is_some()),
                            &backend,
                        )?
                    }
                } else {
                    let c_idx = core_cache_base + r * self.core.len() + b;
                    let c_opt = caches.as_deref_mut().map(|cs| &mut cs[c_idx]);
                    self.run_core_block(
                        b,
                        r,
                        &h,
                        position_offset,
                        c_opt,
                        None,
                        attn_scale,
                        block_bidir,
                        mask_for_block(self.core[b].moh_gate.is_some()),
                        &backend,
                    )?
                };
                if let Some(aux) = aux_opt {
                    add_opt_loss(&mut mod_aux_acc, aux)?;
                    mod_aux_count += 1;
                }
                record_routing_aux(self.prelude.len() + b, r_aux)?;
                mod_skipped += sk;
                mod_total += tot;
                let p_ctx = if self.config.use_prelude_injection {
                    Some(&prelude_ctx)
                } else {
                    None
                };
                h = self.loop_adapters[r][b]
                    .apply(&h_prev, &h_blk, p_ctx)
                    .map_err(|e| e.to_string())?;
            }
            executed_loops = r + 1;
            taps.push(h.clone());

            if use_mol_soft {
                let rem = remain
                    .take()
                    .ok_or("invariant: remain initialized when use_mol_soft")?;
                let w_r = if r + 1 == num_loops {
                    rem.clone()
                } else {
                    let nh = self.norm.forward(&h).map_err(|e| e.to_string())?;
                    let g_r = self.mol_halting_gates[r]
                        .forward(&nh)
                        .map_err(|e| e.to_string())?;
                    let p_r = sigmoid(&g_r).map_err(|e| e.to_string())?;
                    let one_v = scalar_var(1.0, &backend)?;
                    let one_minus_p =
                        coeus_autograd::sub(&one_v, &p_r).map_err(|e| e.to_string())?;
                    remain =
                        Some(coeus_autograd::mul(&rem, &one_minus_p).map_err(|e| e.to_string())?);
                    coeus_autograd::mul(&rem, &p_r).map_err(|e| e.to_string())?
                };
                let term_h = coeus_autograd::mul(&h, &w_r).map_err(|e| e.to_string())?;
                add_opt_loss(&mut h_weighted, term_h)?;
                let r_scalar = scalar_var(<f64 as FloatElement>::from_count(r + 1), &backend)?;
                let term_e = coeus_autograd::mul(&w_r, &r_scalar).map_err(|e| e.to_string())?;
                add_opt_loss(&mut expected_loops_var, term_e)?;
            } else if use_mol_hard {
                if r + 1 == num_loops {
                    let w_v = scalar_var(remain_scalar, &backend)?;
                    let term_h = coeus_autograd::mul(&h, &w_v).map_err(|e| e.to_string())?;
                    add_opt_loss(&mut h_weighted, term_h)?;
                } else {
                    let nh = self.norm.forward(&h).map_err(|e| e.to_string())?;
                    let g_r = self.mol_halting_gates[r]
                        .forward(&nh)
                        .map_err(|e| e.to_string())?;
                    let p_r = sigmoid(&g_r).map_err(|e| e.to_string())?;
                    let p_vals = p_r.tensor.to_vec().map_err(|e| e.to_string())?;
                    let p_mean = if p_vals.is_empty() {
                        0.0
                    } else {
                        p_vals
                            .iter()
                            .map(|&v| <T as NumericElement>::to_f64(v))
                            .sum::<f64>()
                            / <f64 as FloatElement>::from_count(p_vals.len())
                    };
                    cum_halt_scalar += remain_scalar * p_mean;
                    if self.config.shared_kv_across_loops
                        && r + 1 >= self.config.mol.min_loops
                        && cum_halt_scalar >= self.config.mol.exit_threshold
                    {
                        let w_v = scalar_var(remain_scalar, &backend)?;
                        let term_h = coeus_autograd::mul(&h, &w_v).map_err(|e| e.to_string())?;
                        add_opt_loss(&mut h_weighted, term_h)?;
                        break;
                    }
                    let w_r = remain_scalar * p_mean;
                    remain_scalar *= 1.0 - p_mean;
                    let w_v = scalar_var(w_r, &backend)?;
                    let term_h = coeus_autograd::mul(&h, &w_v).map_err(|e| e.to_string())?;
                    add_opt_loss(&mut h_weighted, term_h)?;
                }
            }
        }

        if let Some(hw) = h_weighted {
            h = hw;
        }

        let (mol_budget_loss, avg_loops) = if let Some(exp_l) = expected_loops_var {
            if coeus_autograd::is_grad_enabled() {
                let exp_vals = exp_l.tensor.to_vec().map_err(|e| e.to_string())?;
                let avg = if exp_vals.is_empty() {
                    <f64 as FloatElement>::from_count(executed_loops)
                } else {
                    exp_vals
                        .iter()
                        .map(|&v| <T as NumericElement>::to_f64(v))
                        .sum::<f64>()
                        / <f64 as FloatElement>::from_count(exp_vals.len())
                };
                let target_v = scalar_var(self.config.mol.target_avg_loops, &backend)?;
                let diff = coeus_autograd::sub(&exp_l, &target_v).map_err(|e| e.to_string())?;
                let sq = coeus_autograd::mul(&diff, &diff).map_err(|e| e.to_string())?;
                let mse = coeus_autograd::mean(&sq).map_err(|e| e.to_string())?;
                let w_v = scalar_var(self.config.mol.budget_loss_weight, &backend)?;
                let loss = coeus_autograd::mul(&mse, &w_v).map_err(|e| e.to_string())?;
                (loss, avg)
            } else {
                (
                    Var::new(
                        Tensor::zeros_on([1], &backend).map_err(|e| e.to_string())?,
                        false,
                    )
                    .map_err(|e| e.to_string())?,
                    <f64 as FloatElement>::from_count(executed_loops),
                )
            }
        } else {
            (
                Var::new(
                    Tensor::zeros_on([1], &backend).map_err(|e| e.to_string())?,
                    false,
                )
                .map_err(|e| e.to_string())?,
                <f64 as FloatElement>::from_count(executed_loops),
            )
        };

        let mod_aux_loss = match mod_aux_acc {
            Some(v) if mod_aux_count > 1 => {
                let inv = scalar_var(
                    1.0 / <f64 as FloatElement>::from_count(mod_aux_count),
                    &backend,
                )?;
                coeus_autograd::mul(&v, &inv).map_err(|e| e.to_string())?
            }
            Some(v) => v,
            None => Var::new(
                Tensor::zeros_on([1], &backend).map_err(|e| e.to_string())?,
                false,
            )
            .map_err(|e| e.to_string())?,
        };
        let mod_tokens_skipped_pct = if mod_total > 0 {
            100.0 * <f64 as FloatElement>::from_count(mod_skipped)
                / <f64 as FloatElement>::from_count(mod_total)
        } else {
            0.0
        };

        // 3. Coda layers (executed once).
        let coda_cache_base = if self.config.shared_kv_across_loops {
            self.prelude.len() + self.core.len()
        } else {
            self.prelude.len() + self.config.num_loops * self.core.len()
        };
        for (i, blk) in self.coda.iter().enumerate() {
            let c_opt = caches.as_deref_mut().map(|cs| &mut cs[coda_cache_base + i]);
            let (h_next, r_aux) = blk
                .forward_with_mask_scale_bidir_and_aux(
                    &h,
                    &self.rope,
                    position_offset,
                    c_opt,
                    mask_for_block(blk.moh_gate.is_some()),
                    attn_scale,
                    block_bidir,
                )
                .map_err(|e| e.to_string())?;
            h = h_next;
            record_routing_aux(self.prelude.len() + self.core.len() + i, r_aux)?;
        }

        let zero_loss = || -> Result<Var<T, B>, String> {
            Var::new(
                Tensor::zeros_on([1], &backend).map_err(|e| e.to_string())?,
                false,
            )
            .map_err(|e| e.to_string())
        };
        let normalize_aux = |acc: Option<Var<T, B>>, count: usize| -> Result<Var<T, B>, String> {
            match acc {
                Some(v) if count > 1 => {
                    let inv = scalar_var(1.0 / <f64 as FloatElement>::from_count(count), &backend)?;
                    coeus_autograd::mul(&v, &inv).map_err(|e| e.to_string())
                }
                Some(v) => Ok(v),
                None => zero_loss(),
            }
        };
        let moh_aux_loss = normalize_aux(moh_aux_acc, moh_aux_count)?;
        let moe_aux_loss = normalize_aux(moe_aux_acc, moe_aux_count)?;
        let router_z_loss = normalize_aux(router_z_acc, router_z_count)?;
        let moh_active_head_ratio = if moh_ratio_cnt > 0 {
            moh_ratio_sum / <f64 as FloatElement>::from_count(moh_ratio_cnt)
        } else {
            1.0
        };
        let moe_load_cv = if moe_stat_cnt > 0 {
            moe_cv_sum / <f64 as FloatElement>::from_count(moe_stat_cnt)
        } else {
            0.0
        };
        let moe_routing_entropy = if moe_stat_cnt > 0 {
            moe_ent_sum / <f64 as FloatElement>::from_count(moe_stat_cnt)
        } else {
            1.0
        };
        for (slot, &cnt) in moh_slot_loads.iter_mut().zip(moh_slot_counts.iter()) {
            if cnt > 1 {
                if let Some(ref mut v) = slot {
                    let inv = 1.0 / <f64 as FloatElement>::from_count(cnt);
                    for x in v.iter_mut() {
                        *x *= inv;
                    }
                }
            }
        }
        for (slot, &cnt) in moe_slot_loads.iter_mut().zip(moe_slot_counts.iter()) {
            if cnt > 1 {
                if let Some(ref mut v) = slot {
                    let inv = 1.0 / <f64 as FloatElement>::from_count(cnt);
                    for x in v.iter_mut() {
                        *x *= inv;
                    }
                }
            }
        }

        let hidden = self.norm.forward(&h).map_err(|e| e.to_string())?;
        Ok((
            LoopedAuxOutput {
                hidden,
                taps,
                mol_budget_loss,
                mod_aux_loss,
                moh_aux_loss,
                moe_aux_loss,
                router_z_loss,
                avg_loops,
                mod_tokens_skipped_pct,
                moh_active_head_ratio,
                moe_load_cv,
                moe_routing_entropy,
                moh_slot_loads,
                moe_slot_loads,
            },
            executed_loops,
        ))
    }

    /// Zero-overhead single-token decode fast path under `no_grad_guard()`.
    ///
    /// Slices row `tok` directly out of `embed_tokens.weight.tensor` (zero index
    /// upload, zero `embedding_device` error-flag D2H sync), skips `taps` cloning
    /// and zero-loss tensor allocations, and avoids any mid-token GPU→CPU sync
    /// when `mol.exit_threshold >= 1.0` or `!mol.enabled`.
    ///
    /// Returns `(normalized_hidden [1, 1, hidden_size], executed_loops)`.
    ///
    /// # Errors
    ///
    /// Returns an error string on out-of-range token id, invalid cache length, or backend failure.
    pub fn forward_decode_single_token(
        &self,
        tok: usize,
        position_offset: usize,
        caches: &mut [KvCache<T, B>],
    ) -> Result<(Var<T, B>, usize), String> {
        if coeus_autograd::is_grad_enabled() {
            return Err("forward_decode_single_token requires no_grad_guard()".to_owned());
        }
        let expected_caches = if self.config.shared_kv_across_loops {
            self.prelude.len() + self.core.len() + self.coda.len()
        } else {
            self.prelude.len() + self.config.num_loops * self.core.len() + self.coda.len()
        };
        if caches.len() != expected_caches {
            return Err(format!(
                "expected {expected_caches} KV caches, got {}",
                caches.len()
            ));
        }
        let w_shape = self.embed_tokens.weight.tensor.shape();
        let vocab_limit = self.config.base.vocab_size.min(w_shape[0]);
        if tok >= vocab_limit {
            return Err(format!(
                "token id {tok} out of range for vocab_size {vocab_limit}"
            ));
        }
        let d_model = w_shape[1];
        let row = self
            .embed_tokens
            .weight
            .tensor
            .slice(&[(tok, tok + 1), (0, d_model)])
            .reshape([1, 1, d_model]);
        let mut h = Var::new(row, false).map_err(|e| e.to_string())?;

        let attn_scale = self.attn_scale_multiplier(position_offset.saturating_add(1));

        // 1. Prelude layers.
        for (i, blk) in self.prelude.iter().enumerate() {
            h = blk
                .forward_with_mask_and_scale(
                    &h,
                    &self.rope,
                    position_offset,
                    Some(&mut caches[i]),
                    None,
                    attn_scale,
                )
                .map_err(|e| e.to_string())?;
        }
        let prelude_ctx = if self.config.use_prelude_injection {
            Some(h.clone())
        } else {
            None
        };

        // 2. Recurrent core loops.
        let backend = B::default();
        let core_cache_base = self.prelude.len();
        let num_loops = self.config.num_loops;
        let check_mol_exit = self.config.mol.enabled && self.config.mol.exit_threshold < 1.0;
        let mut cum_halt_scalar = 0.0_f64;
        let mut remain_scalar = 1.0_f64;
        let mut h_weighted: Option<Var<T, B>> = None;
        let mut executed_loops = 0usize;

        for r in 0..num_loops {
            for b in 0..self.core.len() {
                let h_prev = h.clone();
                let h_blk = if self.config.shared_kv_across_loops {
                    let c_idx = core_cache_base + b;
                    if r == 0 {
                        self.core[b]
                            .forward_with_mask_and_scale(
                                &h,
                                &self.rope,
                                position_offset,
                                Some(&mut caches[c_idx]),
                                None,
                                attn_scale,
                            )
                            .map_err(|e| e.to_string())?
                    } else {
                        self.core[b]
                            .forward_with_shared_kv(
                                &h,
                                &self.rope,
                                position_offset,
                                None,
                                &caches[c_idx],
                                attn_scale,
                            )
                            .map_err(|e| e.to_string())?
                    }
                } else {
                    let c_idx = core_cache_base + r * self.core.len() + b;
                    self.core[b]
                        .forward_with_mask_and_scale(
                            &h,
                            &self.rope,
                            position_offset,
                            Some(&mut caches[c_idx]),
                            None,
                            attn_scale,
                        )
                        .map_err(|e| e.to_string())?
                };
                h = self.loop_adapters[r][b]
                    .apply(&h_prev, &h_blk, prelude_ctx.as_ref())
                    .map_err(|e| e.to_string())?;
            }
            executed_loops = r + 1;

            if check_mol_exit {
                if r + 1 == num_loops {
                    let w_v = scalar_var(remain_scalar, &backend)?;
                    let term_h = coeus_autograd::mul(&h, &w_v).map_err(|e| e.to_string())?;
                    add_opt_loss(&mut h_weighted, term_h)?;
                } else {
                    let nh = self.norm.forward(&h).map_err(|e| e.to_string())?;
                    let g_r = self.mol_halting_gates[r]
                        .forward(&nh)
                        .map_err(|e| e.to_string())?;
                    let p_r = sigmoid(&g_r).map_err(|e| e.to_string())?;
                    let p_vals = p_r.tensor.to_vec().map_err(|e| e.to_string())?;
                    let p_mean = if p_vals.is_empty() {
                        0.0
                    } else {
                        p_vals
                            .iter()
                            .map(|&v| <T as NumericElement>::to_f64(v))
                            .sum::<f64>()
                            / <f64 as FloatElement>::from_count(p_vals.len())
                    };
                    cum_halt_scalar += remain_scalar * p_mean;
                    if self.config.shared_kv_across_loops
                        && r + 1 >= self.config.mol.min_loops
                        && cum_halt_scalar >= self.config.mol.exit_threshold
                    {
                        let w_v = scalar_var(remain_scalar, &backend)?;
                        let term_h = coeus_autograd::mul(&h, &w_v).map_err(|e| e.to_string())?;
                        add_opt_loss(&mut h_weighted, term_h)?;
                        break;
                    }
                    let w_r = remain_scalar * p_mean;
                    remain_scalar *= 1.0 - p_mean;
                    let w_v = scalar_var(w_r, &backend)?;
                    let term_h = coeus_autograd::mul(&h, &w_v).map_err(|e| e.to_string())?;
                    add_opt_loss(&mut h_weighted, term_h)?;
                }
            }
        }
        if let Some(hw) = h_weighted {
            h = hw;
        }

        // 3. Coda layers.
        let coda_cache_base = if self.config.shared_kv_across_loops {
            self.prelude.len() + self.core.len()
        } else {
            self.prelude.len() + self.config.num_loops * self.core.len()
        };
        for (i, blk) in self.coda.iter().enumerate() {
            h = blk
                .forward_with_mask_and_scale(
                    &h,
                    &self.rope,
                    position_offset,
                    Some(&mut caches[coda_cache_base + i]),
                    None,
                    attn_scale,
                )
                .map_err(|e| e.to_string())?;
        }

        let hidden = self.norm.forward(&h).map_err(|e| e.to_string())?;
        Ok((hidden, executed_loops))
    }

    /// Forward pass returning vocabulary logits `[batch_size, seq_len, vocab_size]`.
    ///
    /// # Errors
    ///
    /// Returns an error string if forward or LM-head projection fails.
    pub fn forward_logits(
        &self,
        input_ids: &[usize],
        batch_size: usize,
    ) -> Result<Var<T, B>, String> {
        let aux = self.forward_with_hidden_taps_and_aux(input_ids, batch_size, 0, None)?;
        self.project_lm_head(&aux.hidden).map_err(|e| e.to_string())
    }

    /// Forward pass returning `(logits, aux_output)`.
    ///
    /// # Errors
    ///
    /// Returns an error string if forward or LM-head projection fails.
    pub fn forward_logits_and_aux(
        &self,
        input_ids: &[usize],
        batch_size: usize,
    ) -> Result<LoopedLogitsAndAux<T, B>, String> {
        let aux = self.forward_with_hidden_taps_and_aux(input_ids, batch_size, 0, None)?;
        let logits = self
            .project_lm_head(&aux.hidden)
            .map_err(|e| e.to_string())?;
        Ok((logits, aux))
    }

    /// Stream a long token sequence through `caches` in bounded chunks of `chunk_size`,
    /// keeping peak activation memory proportional to `[1, chunk_size, d_model]`
    /// even for 1M-token contexts.
    ///
    /// Returns the final normalized hidden state `[1, 1, hidden_size]` for the last
    /// token in `ids`.
    ///
    /// # Errors
    ///
    /// Returns an error string if `ids` is empty, `chunk_size == 0`, or forward fails.
    pub fn prefill_chunked(
        &self,
        ids: &[usize],
        chunk_size: usize,
        caches: &mut [KvCache<T, B>],
    ) -> Result<Var<T, B>, String> {
        let (last_h, _skipped_pct) = self.prefill_chunked_with_stats(ids, chunk_size, caches)?;
        Ok(last_h)
    }

    fn prefill_chunked_with_stats(
        &self,
        ids: &[usize],
        chunk_size: usize,
        caches: &mut [KvCache<T, B>],
    ) -> Result<(Var<T, B>, f64), String> {
        if ids.is_empty() {
            return Err("prefill_chunked requires non-empty ids".to_owned());
        }
        if chunk_size == 0 {
            return Err("prefill_chunked requires chunk_size >= 1".to_owned());
        }
        let mut pos_offset = 0usize;
        let mut last_hidden: Option<Var<T, B>> = None;
        let mut total_skipped_weighted = 0.0_f64;
        let mut total_slots = 0.0_f64;
        while pos_offset < ids.len() {
            let end = (pos_offset + chunk_size).min(ids.len());
            let chunk = &ids[pos_offset..end];
            let (out, _) =
                self.forward_internal(chunk, 1, pos_offset, Some(caches), false, None)?;
            let clen = chunk.len();
            let slots = <f64 as FloatElement>::from_count(
                clen.saturating_mul(self.core.len())
                    .saturating_mul(self.config.num_loops),
            );
            total_skipped_weighted += (out.mod_tokens_skipped_pct / 100.0) * slots;
            total_slots += slots;
            let d = out.hidden.tensor.shape()[2];
            let last_slice = out.hidden.tensor.slice(&[(0, 1), (clen - 1, clen), (0, d)]);
            last_hidden = Some(Var::new(last_slice, false).map_err(|e| e.to_string())?);
            pos_offset = end;
        }
        let last = last_hidden.ok_or("prefill_chunked produced no hidden state")?;
        let avg_skip = if total_slots > 0.0 {
            100.0 * total_skipped_weighted / total_slots
        } else {
            0.0
        };
        Ok((last, avg_skip))
    }

    /// Autoregressive text generation using pre-allocated (optionally Shared-KV)
    /// caches, chunked prefill, log-length + `mscale` attention scaling, and
    /// hard MoL early-exit decoding.
    ///
    /// # Errors
    ///
    /// Returns an error string if `prompt_ids` is empty, config is invalid, or forward fails.
    pub fn generate_with_metrics(
        &self,
        prompt_ids: &[usize],
        cfg: &GenerationConfig,
        prefill_chunk_size: usize,
    ) -> Result<LoopedGenerationOutput, String>
    where
        B: coeus_ops::BatchControlOps,
    {
        if prompt_ids.is_empty() {
            return Err("generate_with_metrics requires at least 1 prompt token".to_owned());
        }
        validate_generation_config(cfg)?;
        let _ng = no_grad_guard();
        let backend = B::default();
        let memory_stats = self.memory_stats(None);
        let mut caches = self.allocate_kv_caches();
        let stop_set: HashSet<usize> = cfg.stop_token_ids.iter().copied().collect();
        let mut seen: HashSet<usize> = prompt_ids.iter().copied().collect();
        let mut rng = SplitMix64::new(cfg.seed);
        let mut candidates: Vec<(usize, f32)> = Vec::new();
        let mut logits_buf = vec![0.0_f32; self.config.base.vocab_size];
        let mut generated = Vec::with_capacity(cfg.max_new_tokens);
        let mut loop_exit_histogram = vec![0usize; self.config.num_loops];
        let mut total_decode_loops = 0usize;

        let t_pre = Instant::now();
        let chunk = prefill_chunk_size.max(1);
        let (last_h, mod_tokens_skipped_pct) =
            self.prefill_chunked_with_stats(prompt_ids, chunk, &mut caches)?;
        let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

        if cfg.max_new_tokens == 0 {
            return Ok(LoopedGenerationOutput {
                token_ids: generated,
                prefill_ms,
                decode_ms: 0.0,
                decode_tokens: 0,
                tok_per_sec: 0.0,
                avg_loops_per_token: 0.0,
                loop_exit_histogram,
                mod_tokens_skipped_pct,
                memory_stats,
            });
        }

        let first_logits = self.project_lm_head(&last_h).map_err(|e| e.to_string())?;
        let first_vec = first_logits.tensor.to_vec().map_err(|e| e.to_string())?;
        copy_logits_to_f32(&first_vec, &mut logits_buf);
        let mut next_tok =
            sample_next_token_f32(&mut logits_buf, &seen, cfg, &mut rng, &mut candidates)?;
        if stop_set.contains(&next_tok) {
            return Ok(LoopedGenerationOutput {
                token_ids: generated,
                prefill_ms,
                decode_ms: 0.0,
                decode_tokens: 0,
                tok_per_sec: 0.0,
                avg_loops_per_token: 0.0,
                loop_exit_histogram,
                mod_tokens_skipped_pct,
                memory_stats,
            });
        }
        generated.push(next_tok);
        seen.insert(next_tok);

        let t_dec = Instant::now();
        let mut pos = prompt_ids.len();
        let mut decode_tokens = 0usize;
        while generated.len() < cfg.max_new_tokens && pos < self.config.base.max_position_embeddings
        {
            let (raw_logits, executed) = run_in_batch(&backend, || {
                let (hidden, executed) =
                    self.forward_decode_single_token(next_tok, pos, &mut caches)?;
                let logits = self.project_lm_head(&hidden).map_err(|e| e.to_string())?;
                let vals = logits.tensor.to_vec().map_err(|e| e.to_string())?;
                Ok((vals, executed))
            })?;
            decode_tokens += 1;
            total_decode_loops += executed;
            if let Some(slot) = loop_exit_histogram.get_mut(executed.saturating_sub(1)) {
                *slot += 1;
            }
            copy_logits_to_f32(&raw_logits, &mut logits_buf);
            next_tok =
                sample_next_token_f32(&mut logits_buf, &seen, cfg, &mut rng, &mut candidates)?;
            pos += 1;
            if stop_set.contains(&next_tok) {
                break;
            }
            generated.push(next_tok);
            seen.insert(next_tok);
        }
        let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        let tok_per_sec = if decode_ms > 0.0 {
            <f64 as FloatElement>::from_count(decode_tokens) / (decode_ms / 1000.0)
        } else {
            0.0
        };
        let avg_loops_per_token = if decode_tokens > 0 {
            <f64 as FloatElement>::from_count(total_decode_loops)
                / <f64 as FloatElement>::from_count(decode_tokens)
        } else {
            0.0
        };

        Ok(LoopedGenerationOutput {
            token_ids: generated,
            prefill_ms,
            decode_ms,
            decode_tokens,
            tok_per_sec,
            avg_loops_per_token,
            loop_exit_histogram,
            mod_tokens_skipped_pct,
            memory_stats,
        })
    }
}

fn run_in_batch<B, R>(backend: &B, f: impl FnOnce() -> Result<R, String>) -> Result<R, String>
where
    B: coeus_ops::BatchControlOps,
{
    let mut inner_err: Option<String> = None;
    let batch_res = backend.with_batch(|_| match f() {
        Ok(value) => Ok(Some(value)),
        Err(err) => {
            inner_err = Some(err);
            Ok(None)
        }
    });
    match (inner_err, batch_res) {
        (Some(err), Ok(_)) => Err(err),
        (Some(err), Err(flush_err)) => Err(format!("{err} (batch flush also failed: {flush_err})")),
        (None, Err(flush_err)) => Err(flush_err.to_string()),
        (None, Ok(Some(value))) => Ok(value),
        (None, Ok(None)) => Err("deferred batch exited without result or error".to_owned()),
    }
}

/// Metrics returned after one Stage-1 [`LoopedDistillTrainer`] step.
#[derive(Debug, Clone)]
pub struct LoopedDistillStepMetrics {
    /// 1-based optimizer step index.
    pub step: usize,
    /// Total scalar loss (CE + KD + anchor-KL + hidden + MoL + MoD).
    pub total_loss: f64,
    /// MoL expected-loop compute-budget loss component.
    pub mol_budget_loss: f64,
    /// MoD load-balance auxiliary loss component.
    pub mod_aux_loss: f64,
    /// MoH load-balance auxiliary loss component.
    pub moh_aux_loss: f64,
    /// MoE load-balance auxiliary loss component.
    pub moe_aux_loss: f64,
    /// ST-MoE / MoH router Z-loss component.
    pub router_z_loss: f64,
    /// Mean MoE load coefficient of variation (`0.0` when MoE disabled).
    pub moe_load_cv: f64,
    /// Mean MoE routing entropy in `[0, 1]` (`1.0` when MoE disabled).
    pub moe_routing_entropy: f64,
    /// Mean expected loop count across tokens on this step.
    pub avg_loops: f64,
    /// Percentage of prefill slots skipped by MoD routing.
    pub mod_tokens_skipped_pct: f64,
    /// Pre-clip global L2 gradient norm.
    pub grad_norm: f64,
    /// Applied learning rate.
    pub learning_rate: f64,
}

/// Single training example for [`LoopedDistillTrainer`].
#[derive(Debug, Clone)]
pub struct LoopedDistillSample {
    /// Input token IDs (`len == target_ids.len()`).
    pub input_ids: Vec<usize>,
    /// Next-token target IDs.
    pub target_ids: Vec<usize>,
    /// Assistant-only loss mask.
    pub assistant_mask: Vec<bool>,
    /// Optional sparse top-K teacher IDs (`[len * top_k]`).
    pub teacher_top_ids: Option<Vec<u32>>,
    /// Optional sparse top-K teacher log-probs (`[len * top_k]`).
    pub teacher_top_logprobs: Option<Vec<f32>>,
    /// Top-K width (`0` if absent).
    pub top_k: usize,
    /// Optional sparse top-K anchor IDs (`[len * anchor_top_k]`) at `T = 1.0`.
    pub anchor_top_ids: Option<Vec<u32>>,
    /// Optional sparse top-K anchor log-probs (`[len * anchor_top_k]`) at `T = 1.0`.
    pub anchor_top_logprobs: Option<Vec<f32>>,
    /// Anchor top-K width (`0` if absent).
    pub anchor_top_k: usize,
}

/// Stage-1 knowledge distillation trainer for [`LoopedCausalLm`].
///
/// Combines masked CE, optional dense/sparse teacher KD, optional Anchor-KL,
/// optional hidden-state tap distillation, `mol_budget_loss`, and `mod_aux_loss`
/// using zero-COW `AdamW::step_external` inside `with_batch`.
pub struct LoopedDistillTrainer<
    T: coeus_ops::AttentionScalar + FloatElement + coeus_cpu::RealScalar + 'static,
    B: coeus_ops::BackendOps<T>
        + SdpAttentionDispatch<T>
        + coeus_ops::AttentionOps<T>
        + coeus_ops::RotateHalfOps<T>
        + coeus_ops::RandomInitOps<T>
        + coeus_ops::OptimizerOps<T>
        + coeus_ops::CatOps<T>
        + coeus_ops::EmbeddingOps<T>
        + coeus_ops::BatchControlOps
        + Default
        + 'static,
> {
    /// Active AdamW optimizer.
    pub optimizer: AdamW<T, B>,
    opt_to_model: Vec<usize>,
    /// Warmup + cosine learning-rate schedule.
    pub scheduler: WarmupCosine,
    /// Peak learning rate.
    pub learning_rate: f64,
    /// Gradient clipping L2 threshold.
    pub max_grad_norm: f64,
    /// Hybrid CE/KD/Anchor-KL loss configuration.
    pub loss_cfg: HybridDistillationConfig,
    /// Weight on intermediate hidden-state distillation (`0.0` disables).
    pub hidden_weight: f64,
    /// Optional cross-dimension hidden projectors.
    pub projectors: Option<HiddenDistillProjectors<T, B>>,
    /// Maximum tokens per LM-head chunk (`default = 64`, further capped by `vocab_size`).
    pub max_lm_head_chunk_tokens: usize,
    /// Completed optimizer steps.
    pub step_count: usize,
    scheduler_base_lr: f64,
    unlikelihood_weight: f64,
    unlikelihood_window: usize,
}

fn is_routing_or_adapter_param(name: &str) -> bool {
    name.contains(".self_attn.moh.")
        || name.contains(".moe.router.")
        || name.ends_with(".moe.routed_scale")
        || name.starts_with("loop_adapters.")
        || name.starts_with("mol_halting_gates.")
        || name.starts_with("mod_routers.")
        || name == "model.nar_mask_embed"
        || name.contains(".lora_")
}

impl<
        T: coeus_ops::AttentionScalar + FloatElement + coeus_cpu::RealScalar + 'static,
        B: coeus_ops::BackendOps<T>
            + SdpAttentionDispatch<T>
            + coeus_ops::AttentionOps<T>
            + coeus_ops::RotateHalfOps<T>
            + coeus_ops::RandomInitOps<T>
            + coeus_ops::OptimizerOps<T>
            + coeus_ops::CatOps<T>
            + coeus_ops::EmbeddingOps<T>
            + coeus_ops::BatchControlOps
            + Default
            + 'static,
    > LoopedDistillTrainer<T, B>
{
    /// Construct a [`LoopedDistillTrainer`] matching the currently trainable parameters of `model`.
    ///
    /// # Errors
    ///
    /// Returns an error string if `model` has no trainable parameters or optimizer init fails.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model: &LoopedCausalLm<T, B>,
        learning_rate: f64,
        weight_decay: f64,
        max_grad_norm: f64,
        warmup_steps: usize,
        total_steps: usize,
        loss_cfg: HybridDistillationConfig,
        hidden_weight: f64,
    ) -> Result<Self, String> {
        Self::new_with_projectors(
            model,
            learning_rate,
            weight_decay,
            max_grad_norm,
            warmup_steps,
            total_steps,
            loss_cfg,
            hidden_weight,
            None,
        )
    }

    /// Construct a [`LoopedDistillTrainer`] with optional persistent cross-dimension
    /// [`HiddenDistillProjectors`] whose weights are registered inside `AdamW`.
    ///
    /// # Errors
    ///
    /// Returns an error string if `model` has no trainable parameters or optimizer init fails.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_projectors(
        model: &LoopedCausalLm<T, B>,
        learning_rate: f64,
        weight_decay: f64,
        max_grad_norm: f64,
        warmup_steps: usize,
        total_steps: usize,
        loss_cfg: HybridDistillationConfig,
        hidden_weight: f64,
        projectors: Option<HiddenDistillProjectors<T, B>>,
    ) -> Result<Self, String> {
        Self::new_with_projectors_and_routing_lr_mult(
            model,
            learning_rate,
            weight_decay,
            max_grad_norm,
            warmup_steps,
            total_steps,
            loss_cfg,
            hidden_weight,
            projectors,
            1.0,
        )
    }

    /// Construct a [`LoopedDistillTrainer`] with optional [`HiddenDistillProjectors`]
    /// and a dedicated learning-rate multiplier `routing_lr_mult` for added routing,
    /// ReZero scale, loop-adapter, LoRA, and `nar_mask_embed` parameters.
    ///
    /// # Errors
    ///
    /// Returns an error string if `routing_lr_mult` is non-finite/`<= 0.0`, `model` has
    /// no trainable parameters, or optimizer init fails.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn new_with_projectors_and_routing_lr_mult(
        model: &LoopedCausalLm<T, B>,
        learning_rate: f64,
        weight_decay: f64,
        max_grad_norm: f64,
        warmup_steps: usize,
        total_steps: usize,
        loss_cfg: HybridDistillationConfig,
        hidden_weight: f64,
        projectors: Option<HiddenDistillProjectors<T, B>>,
        routing_lr_mult: f64,
    ) -> Result<Self, String> {
        if !learning_rate.is_finite() || learning_rate < 0.0 {
            return Err(format!(
                "learning_rate must be finite and >= 0.0, got {learning_rate}"
            ));
        }
        if !routing_lr_mult.is_finite() || routing_lr_mult <= 0.0 {
            return Err(format!(
                "routing_lr_mult must be finite and > 0.0, got {routing_lr_mult}"
            ));
        }
        let routing_lr_f64 = learning_rate * routing_lr_mult;
        if !routing_lr_f64.is_finite() {
            return Err(format!(
                "learning_rate * routing_lr_mult overflows to non-finite value ({learning_rate} * {routing_lr_mult})"
            ));
        }
        let mut all_params = model.trainable_named_parameters();
        if let Some(ref p) = projectors {
            all_params.extend(p.named_parameters());
        }
        if all_params.is_empty() {
            return Err("LoopedDistillTrainer requires at least 1 trainable parameter".to_owned());
        }
        let mut decay = Vec::new();
        let mut no_decay = Vec::new();
        let mut routing_and_scales = Vec::new();
        for (idx, p) in all_params.into_iter().enumerate() {
            if is_routing_or_adapter_param(&p.name) {
                routing_and_scales.push((idx, p));
                continue;
            }
            let skip_wd = p.var.tensor.ndim() < 2
                || p.name.contains("norm")
                || p.name.contains("bias")
                || p.name.contains("embed_tokens");
            if skip_wd {
                no_decay.push((idx, p));
            } else {
                decay.push((idx, p));
            }
        }
        let lr_t = <T as FloatElement>::from_f64(learning_rate);
        let routing_lr_t = <T as FloatElement>::from_f64(routing_lr_f64);
        let wd_t = <T as FloatElement>::from_f64(weight_decay);
        let scheduler_base_lr = if !decay.is_empty() || !no_decay.is_empty() {
            learning_rate
        } else {
            routing_lr_f64
        };
        let mut opt_to_model =
            Vec::with_capacity(decay.len() + no_decay.len() + routing_and_scales.len());
        let mut groups = Vec::new();
        if !decay.is_empty() {
            let mut ps = Vec::with_capacity(decay.len());
            for (i, p) in decay {
                opt_to_model.push(i);
                ps.push(p);
            }
            groups.push(AdamWParamGroup {
                params: ps,
                lr: lr_t,
                weight_decay: wd_t,
            });
        }
        if !no_decay.is_empty() {
            let mut ps = Vec::with_capacity(no_decay.len());
            for (i, p) in no_decay {
                opt_to_model.push(i);
                ps.push(p);
            }
            groups.push(AdamWParamGroup {
                params: ps,
                lr: lr_t,
                weight_decay: T::ZERO,
            });
        }
        if !routing_and_scales.is_empty() {
            let mut ps = Vec::with_capacity(routing_and_scales.len());
            for (i, p) in routing_and_scales {
                opt_to_model.push(i);
                ps.push(p);
            }
            groups.push(AdamWParamGroup {
                params: ps,
                lr: routing_lr_t,
                weight_decay: T::ZERO,
            });
        }
        let mut optimizer = AdamW::from_groups(
            groups,
            <T as FloatElement>::from_f64(0.9),
            <T as FloatElement>::from_f64(0.95),
            <T as FloatElement>::from_f64(1e-8),
        )
        .map_err(|e| e.to_string())?;
        let backend = B::default();
        let placeholder = Tensor::zeros_on([1], &backend).map_err(|e| e.to_string())?;
        for p in &mut optimizer.params {
            p.var.tensor = placeholder.clone();
        }
        let scheduler = WarmupCosine {
            warmup_steps,
            t_max: total_steps.saturating_sub(warmup_steps).max(1),
            eta_min: scheduler_base_lr * 0.05,
        };
        Ok(Self {
            optimizer,
            opt_to_model,
            scheduler,
            learning_rate,
            max_grad_norm,
            loss_cfg,
            hidden_weight,
            projectors,
            max_lm_head_chunk_tokens: 64,
            step_count: 0,
            scheduler_base_lr,
            unlikelihood_weight: 0.0,
            unlikelihood_window: 32,
        })
    }

    /// Configure smooth `C^∞` context-window token unlikelihood regularization.
    ///
    /// When `weight > 0.0`, penalizes recent context tokens in
    /// `input_ids[pos.saturating_sub(window - 1)..=pos]` (excluding the target
    /// token and any dedicated `nar_mask_embed` token) on active assistant rows.
    ///
    /// # Errors
    ///
    /// Returns an error if `weight` is negative/non-finite or `window == 0` when `weight > 0.0`.
    pub fn set_unlikelihood(&mut self, weight: f64, window: usize) -> Result<(), String> {
        if !weight.is_finite() || weight < 0.0 {
            return Err(format!(
                "unlikelihood_weight must be finite and >= 0.0, got {weight}"
            ));
        }
        if weight > 0.0 && window == 0 {
            return Err("unlikelihood_window must be >= 1 when unlikelihood_weight > 0".to_owned());
        }
        self.unlikelihood_weight = weight;
        self.unlikelihood_window = window.max(1);
        Ok(())
    }

    /// Execute a single non-reinforced **anchor-KL-only** distillation step using
    /// `sample`'s sparse `anchor_top_ids` / `anchor_top_logprobs`.
    ///
    /// Temporarily zeroes `ce_weight`, `kd_weight`, `hidden_weight`, and
    /// `unlikelihood_weight`, sets `anchor_kl_weight = anchor_weight`, runs
    /// [`Self::train_step`], and unconditionally restores all five loss weights
    /// on `Ok`, `Err`, and panic unwind paths. Note that router auxiliary losses
    /// (`mol`/`mod`/`moh`/`moe`/`z`) and DeepSeek-V3 dynamic `load_balance_biases`
    /// remain active so routing stays balanced on non-reinforced distributions.
    ///
    /// # Errors
    ///
    /// Returns an error string if `anchor_weight` is non-finite or `<= 0.0`, if
    /// sparse anchor targets are missing, if no non-EOS masked position is active,
    /// or if the underlying step fails.
    pub fn train_anchor_only_step(
        &mut self,
        model: &mut LoopedCausalLm<T, B>,
        sample: &LoopedDistillSample,
        anchor_weight: f64,
    ) -> Result<LoopedDistillStepMetrics, String> {
        if !anchor_weight.is_finite() || anchor_weight <= 0.0 {
            return Err(format!(
                "anchor_weight must be finite and > 0.0, got {anchor_weight}"
            ));
        }
        if sample.anchor_top_ids.is_none()
            || sample.anchor_top_logprobs.is_none()
            || sample.anchor_top_k == 0
        {
            return Err(
                "train_anchor_only_step requires Some(anchor_top_ids), Some(anchor_top_logprobs), and anchor_top_k > 0"
                    .to_owned(),
            );
        }
        let has_non_eos_active = sample
            .assistant_mask
            .iter()
            .zip(sample.target_ids.iter())
            .any(|(&m, &t)| {
                m && model.config.base.eos_token_id != Some(t)
                    && !model.config.base.eos_token_ids.contains(&t)
            });
        if !has_non_eos_active {
            return Err(
                "train_anchor_only_step requires at least one non-EOS active position in assistant_mask"
                    .to_owned(),
            );
        }
        let saved_ce = self.loss_cfg.ce_weight;
        let saved_kd = self.loss_cfg.kd_weight;
        let saved_anchor = self.loss_cfg.anchor_kl_weight;
        let saved_hidden = self.hidden_weight;
        let saved_ul = self.unlikelihood_weight;
        self.loss_cfg.ce_weight = 0.0;
        self.loss_cfg.kd_weight = 0.0;
        self.loss_cfg.anchor_kl_weight = anchor_weight;
        self.hidden_weight = 0.0;
        self.unlikelihood_weight = 0.0;
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.train_step(model, sample, None, None, None)
        }));
        self.loss_cfg.ce_weight = saved_ce;
        self.loss_cfg.kd_weight = saved_kd;
        self.loss_cfg.anchor_kl_weight = saved_anchor;
        self.hidden_weight = saved_hidden;
        self.unlikelihood_weight = saved_ul;
        match outcome {
            Ok(res) => res,
            Err(payload) => std::panic::resume_unwind(payload),
        }
    }

    /// Execute one Stage-1 distillation optimizer step on `sample` with optional
    /// dense teacher logits `[seq_len, vocab_size]` and optional teacher hidden tap.
    ///
    /// # Errors
    ///
    /// Returns an error string on forward, loss, backward, clipping, or optimizer step failure.
    pub fn train_step(
        &mut self,
        model: &mut LoopedCausalLm<T, B>,
        sample: &LoopedDistillSample,
        teacher_logits: Option<&Tensor<T, B>>,
        teacher_hidden_taps: Option<&[Tensor<T, B>]>,
        anchor_logits: Option<&Tensor<T, B>>,
    ) -> Result<LoopedDistillStepMetrics, String> {
        self.train_step_with_block_bidirectional(
            model,
            sample,
            teacher_logits,
            teacher_hidden_taps,
            anchor_logits,
            None,
        )
    }

    /// Variant of [`Self::train_step`] supporting optional block-causal / intra-block
    /// bidirectional attention masking `Some((prefix_len, block_size))` for
    /// block-diffusion denoising steps.
    ///
    /// # Errors
    ///
    /// Returns an error string on forward, loss, backward, clipping, or optimizer step failure.
    pub fn train_step_with_block_bidirectional(
        &mut self,
        model: &mut LoopedCausalLm<T, B>,
        sample: &LoopedDistillSample,
        teacher_logits: Option<&Tensor<T, B>>,
        teacher_hidden_taps: Option<&[Tensor<T, B>]>,
        anchor_logits: Option<&Tensor<T, B>>,
        block_bidir: Option<(usize, usize)>,
    ) -> Result<LoopedDistillStepMetrics, String> {
        let seq = sample.input_ids.len();
        if seq == 0 || sample.target_ids.len() != seq || sample.assistant_mask.len() != seq {
            return Err("LoopedDistillSample length mismatch or empty sequence".to_owned());
        }
        let next_step = self.step_count.saturating_add(1);
        let lr_f64 = self.scheduler.lr(self.scheduler_base_lr, next_step);
        self.optimizer.set_lr(<T as FloatElement>::from_f64(lr_f64));
        self.optimizer.zero_grad().map_err(|e| e.to_string())?;

        let backend = B::default();
        let masked_targets: Vec<usize> = sample
            .target_ids
            .iter()
            .zip(sample.assistant_mask.iter())
            .map(|(&t, &m)| if m { t } else { IGNORE_INDEX })
            .collect();

        // Validate teacher/anchor shapes and sparse top-K pairings before forward pass.
        let vocab = model.config.base.vocab_size;
        if self.loss_cfg.kd_weight > 0.0 {
            if let Some(t_logits) = teacher_logits {
                if t_logits.shape() != [seq, vocab] {
                    return Err(format!(
                        "teacher_logits shape mismatch: expected [{seq}, {vocab}], got {:?}",
                        t_logits.shape()
                    ));
                }
            } else {
                match (&sample.teacher_top_ids, &sample.teacher_top_logprobs) {
                    (Some(ids), Some(lps)) if sample.top_k > 0 => {
                        if sample.top_k > vocab {
                            return Err(format!(
                                "sparse teacher top_k ({}) exceeds vocab_size ({vocab})",
                                sample.top_k
                            ));
                        }
                        let expected = seq
                            .checked_mul(sample.top_k)
                            .ok_or_else(|| "seq * top_k overflows usize".to_owned())?;
                        if ids.len() != expected || lps.len() != expected {
                            return Err(format!(
                                "sparse teacher top-K length mismatch: expected {expected} (seq={seq}, top_k={}), got ids={} logprobs={}",
                                sample.top_k,
                                ids.len(),
                                lps.len()
                            ));
                        }
                    }
                    (Some(ids), Some(lps)) if !ids.is_empty() || !lps.is_empty() => {
                        return Err(
                            "sparse teacher top_k must be > 0 when teacher_top_ids/logprobs are non-empty"
                                .to_owned(),
                        );
                    }
                    (Some(_), None) | (None, Some(_)) => {
                        return Err(
                            "sparse teacher_top_ids and teacher_top_logprobs must both be Some or both None"
                                .to_owned(),
                        );
                    }
                    _ => {}
                }
            }
        }
        if self.loss_cfg.anchor_kl_weight > 0.0 {
            if let Some(a_logits) = anchor_logits {
                if a_logits.shape() != [seq, vocab] {
                    return Err(format!(
                        "anchor_logits shape mismatch: expected [{seq}, {vocab}], got {:?}",
                        a_logits.shape()
                    ));
                }
            } else {
                match (&sample.anchor_top_ids, &sample.anchor_top_logprobs) {
                    (Some(ids), Some(lps)) if sample.anchor_top_k > 0 => {
                        if sample.anchor_top_k > vocab {
                            return Err(format!(
                                "sparse anchor_top_k ({}) exceeds vocab_size ({vocab})",
                                sample.anchor_top_k
                            ));
                        }
                        let expected = seq
                            .checked_mul(sample.anchor_top_k)
                            .ok_or_else(|| "seq * anchor_top_k overflows usize".to_owned())?;
                        if ids.len() != expected || lps.len() != expected {
                            return Err(format!(
                                "sparse anchor top-K length mismatch: expected {expected} (seq={seq}, anchor_top_k={}), got ids={} logprobs={}",
                                sample.anchor_top_k,
                                ids.len(),
                                lps.len()
                            ));
                        }
                    }
                    (Some(ids), Some(lps)) if !ids.is_empty() || !lps.is_empty() => {
                        return Err(
                            "sparse anchor_top_k must be > 0 when anchor_top_ids/logprobs are non-empty"
                                .to_owned(),
                        );
                    }
                    (Some(_), None) | (None, Some(_)) => {
                        return Err(
                            "sparse anchor_top_ids and anchor_top_logprobs must both be Some or both None"
                                .to_owned(),
                        );
                    }
                    _ => {}
                }
            }
        }

        let (
            total_loss_val,
            mol_val,
            mod_val,
            moh_val,
            moe_val,
            z_val,
            avg_loops,
            skipped_pct,
            moe_load_cv,
            moe_routing_entropy,
            moh_slot_loads,
            moe_slot_loads,
        ) = run_in_batch(&backend, || {
            let aux =
                model.forward_with_block_bidirectional(&sample.input_ids, 1, 0, block_bidir)?;
            let d_model = aux.hidden.tensor.shape()[2];
            // Keep `[chunk_toks, vocab] <= 8.4M` elems (`<= 32,768` WGs, `< 34 MiB`)
            // so WebGPU/Metal 1D dispatch limits (`65,535` WGs) are never exceeded.
            let chunk_toks =
                (8_388_608 / vocab.max(1)).clamp(1, self.max_lm_head_chunk_tokens.max(1));
            let total_active = sample.assistant_mask.iter().filter(|&&m| m).count();
            // EOS-protected Anchor-KL: skip pretrained anchor KL on positions whose
            // target is an EOS token so anchor regularization cannot cap p*(EOS) < 1.
            let anchor_mask: Vec<bool> = sample
                .assistant_mask
                .iter()
                .zip(sample.target_ids.iter())
                .map(|(&m, &t)| {
                    if !m {
                        return false;
                    }
                    let is_eos = model.config.base.eos_token_id == Some(t)
                        || model.config.base.eos_token_ids.contains(&t);
                    !is_eos
                })
                .collect();
            let total_anchor_active = anchor_mask.iter().filter(|&&m| m).count();
            let anchor_active_f64 = <f64 as FloatElement>::from_count(total_anchor_active.max(1));

            // Context-window Token Unlikelihood negatives (deduplicated per active row,
            // excluding the target token and any dedicated NAR mask token).
            let nar_mask_id = model.nar_mask_embed.as_ref().map(|(id, _)| *id);
            let ul_rows: Vec<Vec<u32>> = if self.unlikelihood_weight > 0.0 {
                let win = self.unlikelihood_window.max(1);
                let mut rows = Vec::with_capacity(seq);
                let mut seen = std::collections::HashSet::with_capacity(win);
                for pos in 0..seq {
                    if !sample.assistant_mask[pos] {
                        rows.push(Vec::new());
                        continue;
                    }
                    let target = sample.target_ids[pos];
                    let start = pos.saturating_sub(win - 1);
                    seen.clear();
                    let mut negs = Vec::new();
                    for &tok in &sample.input_ids[start..=pos] {
                        let is_eos = model.config.base.eos_token_id == Some(tok)
                            || model.config.base.eos_token_ids.contains(&tok);
                        if tok >= vocab || tok == target || nar_mask_id == Some(tok) || is_eos {
                            continue;
                        }
                        if seen.insert(tok) {
                            if let Ok(tok_u32) = u32::try_from(tok) {
                                negs.push(tok_u32);
                            }
                        }
                    }
                    rows.push(negs);
                }
                rows
            } else {
                Vec::new()
            };
            let total_ul_active = if self.unlikelihood_weight > 0.0 {
                ul_rows.iter().filter(|r| !r.is_empty()).count()
            } else {
                0
            };
            let ul_active_f64 = <f64 as FloatElement>::from_count(total_ul_active.max(1));
            let mut total_var: Option<Var<T, B>> = None;

            if total_active > 0 {
                let active_f64 = <f64 as FloatElement>::from_count(total_active);
                let mut c0 = 0usize;
                while c0 < seq {
                    let c1 = (c0 + chunk_toks).min(seq);
                    let chunk_mask = &sample.assistant_mask[c0..c1];
                    let chunk_active = chunk_mask.iter().filter(|&&m| m).count();
                    if chunk_active == 0 {
                        c0 = c1;
                        continue;
                    }
                    let clen = c1 - c0;
                    let frac = <f64 as FloatElement>::from_count(chunk_active) / active_f64;
                    let h_chunk =
                        coeus_autograd::slice(&aux.hidden, &[(0, 1), (c0, c1), (0, d_model)])
                            .map_err(|e| e.to_string())?;
                    let h_2d = coeus_autograd::reshape(&h_chunk, [clen, d_model])
                        .map_err(|e| e.to_string())?;
                    let logits_chunk = model.project_lm_head(&h_2d).map_err(|e| e.to_string())?;

                    if self.loss_cfg.ce_weight > 0.0 {
                        let ce = masked_cross_entropy_loss(
                            &logits_chunk,
                            &masked_targets[c0..c1],
                            IGNORE_INDEX,
                        )
                        .map_err(|e| e.to_string())?;
                        let w = scalar_var(self.loss_cfg.ce_weight * frac, &backend)?;
                        add_opt_loss(
                            &mut total_var,
                            coeus_autograd::mul(&ce, &w).map_err(|e| e.to_string())?,
                        )?;
                    }

                    if self.unlikelihood_weight > 0.0 && total_ul_active > 0 {
                        let mut neg_ids = Vec::new();
                        let mut row_offsets = Vec::with_capacity(clen + 1);
                        row_offsets.push(0);
                        let mut chunk_ul_active = 0usize;
                        for row_negs in &ul_rows[c0..c1] {
                            if !row_negs.is_empty() {
                                chunk_ul_active += 1;
                                neg_ids.extend_from_slice(row_negs);
                            }
                            row_offsets.push(neg_ids.len());
                        }
                        if chunk_ul_active > 0 {
                            let ul = coeus_autograd::token_unlikelihood_loss(
                                &logits_chunk,
                                &neg_ids,
                                &row_offsets,
                            )
                            .map_err(|e| e.to_string())?;
                            let ul_frac =
                                <f64 as FloatElement>::from_count(chunk_ul_active) / ul_active_f64;
                            let w = scalar_var(self.unlikelihood_weight * ul_frac, &backend)?;
                            add_opt_loss(
                                &mut total_var,
                                coeus_autograd::mul(&ul, &w).map_err(|e| e.to_string())?,
                            )?;
                        }
                    }

                    if self.loss_cfg.kd_weight > 0.0 {
                        let kd_opt = if let Some(t_logits) = teacher_logits {
                            let t_chunk = t_logits.slice(&[(c0, c1), (0, vocab)]);
                            Some(
                                distillation_kl_loss_dense(
                                    &logits_chunk,
                                    &t_chunk,
                                    self.loss_cfg.temperature,
                                    self.loss_cfg.divergence,
                                    Some(chunk_mask),
                                )
                                .map_err(|e| e.to_string())?,
                            )
                        } else if let (Some(ids), Some(lps)) =
                            (&sample.teacher_top_ids, &sample.teacher_top_logprobs)
                        {
                            if sample.top_k > 0 {
                                let k = sample.top_k;
                                let ids_chunk = &ids[c0 * k..c1 * k];
                                let lps_t: Vec<T> = lps[c0 * k..c1 * k]
                                    .iter()
                                    .map(|&v| <T as FloatElement>::from_f64(f64::from(v)))
                                    .collect();
                                Some(
                                    distillation_kl_loss_sparse_topk(
                                        &logits_chunk,
                                        ids_chunk,
                                        &lps_t,
                                        k,
                                        self.loss_cfg.temperature,
                                        self.loss_cfg.divergence,
                                        Some(chunk_mask),
                                    )
                                    .map_err(|e| e.to_string())?,
                                )
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        if let Some(kd) = kd_opt {
                            let w = scalar_var(self.loss_cfg.kd_weight * frac, &backend)?;
                            add_opt_loss(
                                &mut total_var,
                                coeus_autograd::mul(&kd, &w).map_err(|e| e.to_string())?,
                            )?;
                        }
                    }

                    if self.loss_cfg.anchor_kl_weight > 0.0 && total_anchor_active > 0 {
                        let anchor_chunk_mask = &anchor_mask[c0..c1];
                        let chunk_anchor_active = anchor_chunk_mask.iter().filter(|&&m| m).count();
                        if chunk_anchor_active > 0 {
                            let anc_opt = if let Some(a_logits) = anchor_logits {
                                let a_chunk = a_logits.slice(&[(c0, c1), (0, vocab)]);
                                Some(
                                    distillation_kl_loss_dense(
                                        &logits_chunk,
                                        &a_chunk,
                                        1.0,
                                        coeus_autograd::DivergenceKind::ForwardKl,
                                        Some(anchor_chunk_mask),
                                    )
                                    .map_err(|e| e.to_string())?,
                                )
                            } else if let (Some(ids), Some(lps)) =
                                (&sample.anchor_top_ids, &sample.anchor_top_logprobs)
                            {
                                if sample.anchor_top_k > 0 {
                                    let k = sample.anchor_top_k;
                                    let ids_chunk = &ids[c0 * k..c1 * k];
                                    let lps_t: Vec<T> = lps[c0 * k..c1 * k]
                                        .iter()
                                        .map(|&v| <T as FloatElement>::from_f64(f64::from(v)))
                                        .collect();
                                    Some(
                                        distillation_kl_loss_sparse_topk(
                                            &logits_chunk,
                                            ids_chunk,
                                            &lps_t,
                                            k,
                                            1.0,
                                            coeus_autograd::DivergenceKind::ForwardKl,
                                            Some(anchor_chunk_mask),
                                        )
                                        .map_err(|e| e.to_string())?,
                                    )
                                } else {
                                    None
                                }
                            } else {
                                None
                            };
                            if let Some(anc) = anc_opt {
                                let anc_frac =
                                    <f64 as FloatElement>::from_count(chunk_anchor_active)
                                        / anchor_active_f64;
                                let w = scalar_var(
                                    self.loss_cfg.anchor_kl_weight * anc_frac,
                                    &backend,
                                )?;
                                add_opt_loss(
                                    &mut total_var,
                                    coeus_autograd::mul(&anc, &w).map_err(|e| e.to_string())?,
                                )?;
                            }
                        }
                    }
                    c0 = c1;
                }
            }

            if self.hidden_weight > 0.0 {
                if let Some(t_taps) = teacher_hidden_taps {
                    let n = t_taps.len().min(aux.taps.len());
                    if n > 0 {
                        let s_slice = &aux.taps[aux.taps.len() - n..];
                        let t_slice = &t_taps[t_taps.len() - n..];
                        let t_dim = t_slice[0].shape()[t_slice[0].shape().len() - 1];
                        let need_init = self
                            .projectors
                            .as_ref()
                            .is_none_or(|p| p.projectors.len() != n);
                        if need_init {
                            if model.config.base.hidden_size != t_dim {
                                return Err(format!(
                                        "cross-dimension hidden distillation (student={}, teacher={t_dim}) requires passing HiddenDistillProjectors via LoopedDistillTrainer::new_with_projectors",
                                        model.config.base.hidden_size
                                    ));
                            }
                            let p = HiddenDistillProjectors::new(
                                n,
                                model.config.base.hidden_size,
                                t_dim,
                                42,
                            )?;
                            self.projectors = Some(p);
                        }
                        let projs = self
                            .projectors
                            .as_ref()
                            .ok_or("invariant: projectors initialized above")?;
                        let h_loss = compute_hidden_distill_loss(
                            s_slice,
                            t_slice,
                            &sample.assistant_mask,
                            projs,
                            HiddenDistillKind::Cosine,
                            1e-6,
                        )?;
                        let w = scalar_var(self.hidden_weight, &backend)?;
                        add_opt_loss(
                            &mut total_var,
                            coeus_autograd::mul(&h_loss, &w).map_err(|e| e.to_string())?,
                        )?;
                    }
                }
            }

            let mol_v = aux
                .mol_budget_loss
                .tensor
                .to_vec()
                .map_err(|e| e.to_string())?
                .first()
                .map_or(0.0, |&v| <T as NumericElement>::to_f64(v));
            let mod_v = aux
                .mod_aux_loss
                .tensor
                .to_vec()
                .map_err(|e| e.to_string())?
                .first()
                .map_or(0.0, |&v| <T as NumericElement>::to_f64(v));

            let moh_v = aux
                .moh_aux_loss
                .tensor
                .to_vec()
                .map_err(|e| e.to_string())?
                .first()
                .map_or(0.0, |&v| <T as NumericElement>::to_f64(v));
            let moe_v = aux
                .moe_aux_loss
                .tensor
                .to_vec()
                .map_err(|e| e.to_string())?
                .first()
                .map_or(0.0, |&v| <T as NumericElement>::to_f64(v));
            let z_v = aux
                .router_z_loss
                .tensor
                .to_vec()
                .map_err(|e| e.to_string())?
                .first()
                .map_or(0.0, |&v| <T as NumericElement>::to_f64(v));

            add_opt_loss(&mut total_var, aux.mol_budget_loss)?;
            add_opt_loss(&mut total_var, aux.mod_aux_loss)?;
            add_opt_loss(&mut total_var, aux.moh_aux_loss)?;
            add_opt_loss(&mut total_var, aux.moe_aux_loss)?;
            add_opt_loss(&mut total_var, aux.router_z_loss)?;

            let loss_var = total_var.ok_or("no loss terms active")?;
            let loss_f64 = loss_var
                .tensor
                .to_vec()
                .map_err(|e| e.to_string())?
                .first()
                .map_or(0.0, |&v| <T as NumericElement>::to_f64(v));
            loss_var.backward().map_err(|e| e.to_string())?;
            Ok((
                loss_f64,
                mol_v,
                mod_v,
                moh_v,
                moe_v,
                z_v,
                aux.avg_loops,
                aux.mod_tokens_skipped_pct,
                aux.moe_load_cv,
                aux.moe_routing_entropy,
                aux.moh_slot_loads,
                aux.moe_slot_loads,
            ))
        })?;

        let grad_norm_t = self
            .optimizer
            .clip_grad_norm(<T as FloatElement>::from_f64(self.max_grad_norm))
            .map_err(|e| e.to_string())?;
        let grad_norm = <T as NumericElement>::to_f64(grad_norm_t);
        if !total_loss_val.is_finite() || !grad_norm.is_finite() {
            let _ = self.optimizer.zero_grad();
            return Err(format!(
                "non-finite training state before optimizer step (loss={total_loss_val}, grad_norm={grad_norm}); skipped weight update"
            ));
        }

        let mut model_slots: Vec<Option<&mut Var<T, B>>> =
            model.trainable_vars_mut().into_iter().map(Some).collect();
        if let Some(ref mut projs) = self.projectors {
            for lin in projs.projectors.iter_mut().flatten() {
                model_slots.push(Some(&mut lin.weight));
                if let Some(ref mut b) = lin.bias {
                    model_slots.push(Some(b));
                }
            }
        }
        if model_slots.len() != self.opt_to_model.len() {
            return Err(format!(
                "trainable parameter count mismatch: model={}, optimizer={}",
                model_slots.len(),
                self.opt_to_model.len()
            ));
        }
        let mut live_vars = Vec::with_capacity(self.opt_to_model.len());
        for &model_idx in &self.opt_to_model {
            let slot = model_slots
                .get_mut(model_idx)
                .ok_or_else(|| format!("model parameter index {model_idx} out of bounds"))?;
            let var = slot
                .take()
                .ok_or_else(|| format!("duplicate model parameter index {model_idx}"))?;
            live_vars.push(var);
        }
        self.optimizer
            .step_external(&mut live_vars)
            .map_err(|e| e.to_string())?;
        drop(live_vars);
        // Apply DeepSeek-V3 auxiliary-loss-free dynamic load-balance bias updates outside autograd.
        model.update_load_balance_biases(&moh_slot_loads, &moe_slot_loads);
        self.step_count += 1;

        Ok(LoopedDistillStepMetrics {
            step: self.step_count,
            total_loss: total_loss_val,
            mol_budget_loss: mol_val,
            mod_aux_loss: mod_val,
            moh_aux_loss: moh_val,
            moe_aux_loss: moe_val,
            router_z_loss: z_val,
            moe_load_cv,
            moe_routing_entropy,
            avg_loops,
            mod_tokens_skipped_pct: skipped_pct,
            grad_norm,
            learning_rate: lr_f64,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use coeus_nn::MoeConfig;

    #[test]
    fn moh_moe_and_router_z_aux_losses_are_depth_normalized() {
        let make_model = |num_loops: usize| -> LoopedCausalLm<f32, MoiraiBackend> {
            let mut base = CausalLmConfig::tiny_scratch(259);
            base.hidden_size = 32;
            base.intermediate_size = 64;
            base.num_hidden_layers = 4;
            base.num_attention_heads = 4;
            base.num_key_value_heads = 2;
            base.head_dim = 8;
            base.tie_word_embeddings = true;
            let mut moh = MixtureOfHeadsConfig::kv_grouped(2, 1, 1);
            moh.router.balance_loss_weight = 0.05;
            moh.router.z_loss_weight = 0.02;
            let mut moe = MoeConfig::with_shared_expert(2, 1, 32, 32);
            moe.router.balance_loss_weight = 0.05;
            moe.router.z_loss_weight = 0.02;
            let cfg = LoopedConfig {
                base,
                prelude_layers: 0,
                core_blocks: 1,
                num_loops,
                coda_layers: 0,
                shared_kv_across_loops: true,
                use_prelude_injection: false,
                log_length_scale_alpha: 0.0,
                rope_table_cap: 64,
                mol: MolConfig {
                    enabled: false,
                    target_avg_loops: 1.0,
                    ..MolConfig::default()
                },
                mod_cfg: ModConfig::default(),
                moh: Some(moh),
                moe: Some(moe),
                moe_upcycle: MoeUpcycleStrategy::ReZeroShared,
            };
            LoopedCausalLm::new(cfg, 0, 123).expect("build looped MoH+MoE test model")
        };

        let ids = [1_usize, 5, 9, 13, 17, 21, 25, 29];
        let m1 = make_model(1);
        let m3 = make_model(3);
        let aux1 = m1
            .forward_with_hidden_taps_and_aux(&ids, 1, 0, None)
            .expect("m1 forward_with_hidden_taps_and_aux");
        let aux3 = m3
            .forward_with_hidden_taps_and_aux(&ids, 1, 0, None)
            .expect("m3 forward_with_hidden_taps_and_aux");

        let scalar =
            |v: &Var<f32, MoiraiBackend>| -> f32 { v.tensor.to_vec().expect("aux to_vec")[0] };
        let (moh1, moh3) = (scalar(&aux1.moh_aux_loss), scalar(&aux3.moh_aux_loss));
        let (moe1, moe3) = (scalar(&aux1.moe_aux_loss), scalar(&aux3.moe_aux_loss));
        let (z1, z3) = (scalar(&aux1.router_z_loss), scalar(&aux3.router_z_loss));

        assert!(moh1 > 0.0 && moh3.is_finite(), "moh1={moh1}, moh3={moh3}");
        assert!(moe1 > 0.0 && moe3.is_finite(), "moe1={moe1}, moe3={moe3}");
        assert!(z1 > 0.0 && z3.is_finite(), "z1={z1}, z3={z3}");

        // Without depth normalization, 3 loops would be ~3x the 1-loop sum.
        assert!(
            moh3 < moh1 * 1.8,
            "moh_aux_loss must be depth-normalized (moh1={moh1}, moh3={moh3})"
        );
        assert!(
            moe3 < moe1 * 1.8,
            "moe_aux_loss must be depth-normalized (moe1={moe1}, moe3={moe3})"
        );
        assert!(
            z3 < z1 * 1.8,
            "router_z_loss must be depth-normalized (z1={z1}, z3={z3})"
        );
    }

    #[test]
    fn shared_mask_block_bidir_moh_matches_unshared_reference() {
        let mut base = CausalLmConfig::tiny_scratch(259);
        base.hidden_size = 32;
        base.intermediate_size = 64;
        base.num_hidden_layers = 4;
        base.num_attention_heads = 4;
        base.num_key_value_heads = 2;
        base.head_dim = 8;
        base.tie_word_embeddings = true;
        let mut moh = MixtureOfHeadsConfig::kv_grouped(2, 1, 1);
        moh.routed_window_size = Some(3);
        moh.routed_sink_tokens = 1;
        let cfg = LoopedConfig {
            base,
            prelude_layers: 1,
            core_blocks: 1,
            num_loops: 2,
            coda_layers: 1,
            shared_kv_across_loops: true,
            use_prelude_injection: false,
            log_length_scale_alpha: 0.0,
            rope_table_cap: 64,
            mol: MolConfig {
                enabled: false,
                target_avg_loops: 1.0,
                ..MolConfig::default()
            },
            mod_cfg: ModConfig::default(),
            moh: Some(moh),
            moe: None,
            moe_upcycle: MoeUpcycleStrategy::ReZeroShared,
        };
        let model =
            LoopedCausalLm::<f32, MoiraiBackend>::new(cfg, 0, 515).expect("build looped MoH model");
        let ids = [1_usize, 3, 5, 7, 9, 11, 13, 15];
        let aux_shared = model
            .forward_with_block_bidirectional(&ids, 1, 0, Some((2, 3)))
            .expect("shared mask forward");
        let backend = MoiraiBackend;
        let mut caches = model.allocate_kv_caches();
        let (aux_unshared, _) = model
            .forward_internal(&ids, 1, 0, Some(&mut caches), false, Some((2, 3)))
            .expect("unshared mask forward");
        let _ = backend;
        let a = aux_shared.hidden.tensor.to_vec().expect("shared to_vec");
        let b = aux_unshared
            .hidden
            .tensor
            .to_vec()
            .expect("unshared to_vec");
        assert_eq!(a.len(), b.len());
        let max_diff = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-5,
            "shared mask diverged from unshared ref: max_diff={max_diff}"
        );
    }

    #[test]
    fn non_finite_teacher_logits_skip_optimizer_update() {
        let mut base = CausalLmConfig::tiny_scratch(259);
        base.hidden_size = 16;
        base.intermediate_size = 32;
        base.num_hidden_layers = 2;
        base.num_attention_heads = 2;
        base.num_key_value_heads = 2;
        base.head_dim = 8;
        base.tie_word_embeddings = true;
        let cfg = LoopedConfig {
            base,
            prelude_layers: 1,
            core_blocks: 1,
            num_loops: 1,
            coda_layers: 0,
            shared_kv_across_loops: false,
            use_prelude_injection: false,
            log_length_scale_alpha: 0.0,
            rope_table_cap: 32,
            mol: MolConfig {
                enabled: false,
                target_avg_loops: 1.0,
                ..MolConfig::default()
            },
            mod_cfg: ModConfig::default(),
            moh: None,
            moe: None,
            moe_upcycle: MoeUpcycleStrategy::ReZeroShared,
        };
        let mut model =
            LoopedCausalLm::<f32, MoiraiBackend>::new(cfg, 0, 777).expect("build model");
        let before = model.norm.weight.tensor.to_vec().expect("before to_vec");
        let loss_cfg = HybridDistillationConfig {
            ce_weight: 0.0,
            kd_weight: 1.0,
            anchor_kl_weight: 0.0,
            temperature: 1.0,
            divergence: coeus_autograd::DivergenceKind::ForwardKl,
            ..HybridDistillationConfig::default()
        };
        let mut trainer = LoopedDistillTrainer::new_with_projectors(
            &model, 1e-2, 0.0, 1.0, 1, 4, loss_cfg, 0.0, None,
        )
        .expect("build trainer");
        let sample = LoopedDistillSample {
            input_ids: vec![1, 2, 3, 4],
            target_ids: vec![2, 3, 4, 5],
            assistant_mask: vec![true, true, true, true],
            teacher_top_ids: None,
            teacher_top_logprobs: None,
            top_k: 0,
            anchor_top_ids: None,
            anchor_top_logprobs: None,
            anchor_top_k: 0,
        };
        let bad_teacher = Tensor::from_slice_on([4, 259], &vec![f32::NAN; 4 * 259], &MoiraiBackend)
            .expect("bad_teacher tensor");
        let err = trainer
            .train_step(&mut model, &sample, Some(&bad_teacher), None, None)
            .expect_err("NaN loss must be rejected before optimizer step");
        assert!(
            err.contains("non-finite"),
            "unexpected error message: {err}"
        );
        let after = model.norm.weight.tensor.to_vec().expect("after to_vec");
        assert_eq!(before, after, "weights must not change on non-finite step");
        assert_eq!(trainer.step_count, 0);
    }

    #[test]
    fn unlikelihood_and_eos_protected_anchor_kl_run_cleanly() {
        let mut base = CausalLmConfig::tiny_scratch(259);
        base.hidden_size = 16;
        base.intermediate_size = 32;
        base.num_hidden_layers = 2;
        base.num_attention_heads = 2;
        base.num_key_value_heads = 2;
        base.head_dim = 8;
        base.tie_word_embeddings = true;
        base.eos_token_id = Some(257);
        base.eos_token_ids = vec![257];
        let cfg = LoopedConfig {
            base,
            prelude_layers: 1,
            core_blocks: 1,
            num_loops: 1,
            coda_layers: 0,
            shared_kv_across_loops: false,
            use_prelude_injection: false,
            log_length_scale_alpha: 0.0,
            rope_table_cap: 32,
            mol: MolConfig {
                enabled: false,
                target_avg_loops: 1.0,
                ..MolConfig::default()
            },
            mod_cfg: ModConfig::default(),
            moh: None,
            moe: None,
            moe_upcycle: MoeUpcycleStrategy::ReZeroShared,
        };
        let mut model =
            LoopedCausalLm::<f32, MoiraiBackend>::new(cfg, 0, 888).expect("build model");
        let loss_cfg = HybridDistillationConfig {
            ce_weight: 0.0,
            kd_weight: 0.0,
            anchor_kl_weight: 1.0,
            temperature: 1.0,
            divergence: coeus_autograd::DivergenceKind::ForwardKl,
            ..HybridDistillationConfig::default()
        };
        let mut trainer = LoopedDistillTrainer::new_with_projectors(
            &model, 1e-3, 0.0, 1.0, 1, 4, loss_cfg, 0.0, None,
        )
        .expect("build trainer");
        assert!(trainer.set_unlikelihood(-0.1, 8).is_err());
        assert!(trainer.set_unlikelihood(0.25, 0).is_err());
        trainer
            .set_unlikelihood(0.25, 4)
            .expect("valid unlikelihood cfg");

        // All active positions predict EOS (257), so EOS-protected anchor KL must ignore NaN anchor logits on EOS.
        let before = model.norm.weight.tensor.to_vec().expect("before");
        let sample = LoopedDistillSample {
            input_ids: vec![5, 6, 5, 7],
            target_ids: vec![257, 257, 257, 257],
            assistant_mask: vec![false, true, true, true],
            teacher_top_ids: None,
            teacher_top_logprobs: None,
            top_k: 0,
            anchor_top_ids: None,
            anchor_top_logprobs: None,
            anchor_top_k: 0,
        };
        let nan_anchor = Tensor::from_slice_on([4, 259], &vec![f32::NAN; 4 * 259], &MoiraiBackend)
            .expect("nan anchor");
        let metrics = trainer
            .train_step(&mut model, &sample, None, None, Some(&nan_anchor))
            .expect("EOS-protected anchor KL must skip EOS slots and apply finite unlikelihood");
        assert!(metrics.total_loss.is_finite() && metrics.total_loss > 0.0);
        assert!(metrics.grad_norm.is_finite());
        let after = model.norm.weight.tensor.to_vec().expect("after");
        assert_ne!(before, after, "unlikelihood step must update weights");
    }

    #[test]
    fn freeze_backbone_preserving_routing_keeps_zero_pretrained_backbone_params_trainable() {
        let mut base = CausalLmConfig::tiny_scratch(259);
        base.hidden_size = 32;
        base.intermediate_size = 64;
        base.num_hidden_layers = 2;
        base.num_attention_heads = 4;
        base.num_key_value_heads = 2;
        base.head_dim = 8;
        base.tie_word_embeddings = false;
        let teacher = CausalLm::<f32, MoiraiBackend>::new(base.clone(), 41).expect("teacher");
        let cfg = LoopedConfig {
            base,
            prelude_layers: 0,
            core_blocks: 2,
            num_loops: 2,
            coda_layers: 0,
            shared_kv_across_loops: true,
            use_prelude_injection: false,
            log_length_scale_alpha: 0.0,
            rope_table_cap: 64,
            mol: MolConfig {
                enabled: true,
                target_avg_loops: 1.5,
                exit_threshold: 0.8,
                sparse_decode: true,
                ..MolConfig::default()
            },
            mod_cfg: ModConfig {
                enabled: true,
                capacity_ratio: 0.5,
                min_seq_len: 4,
                sparse_decode: true,
                ..ModConfig::default()
            },
            moh: Some(MixtureOfHeadsConfig::kv_grouped(2, 1, 1)),
            moe: Some(coeus_nn::MoeConfig::with_shared_expert(2, 1, 64, 32)),
            moe_upcycle: MoeUpcycleStrategy::ReZeroShared,
        };
        let mut model = LoopedCausalLm::<f32, MoiraiBackend>::from_causal_lm(
            &teacher,
            cfg,
            LoopInitStrategy::StridedFirst,
            0,
            9,
        )
        .expect("model");
        model
            .freeze_backbone_preserving_routing()
            .expect("freeze backbone");
        model
            .freeze_sparse_incompatible_adapters()
            .expect("freeze sparse incompatible");
        model
            .enable_nar_mask_embedding(258)
            .expect("enable nar mask embed");

        let names: Vec<String> = model
            .trainable_named_parameters()
            .into_iter()
            .map(|p| p.name)
            .collect();
        for forbidden in [
            "embed_tokens",
            "lm_head",
            "model.norm",
            "input_layernorm",
            "post_attention_layernorm",
            ".q_proj",
            ".k_proj",
            ".v_proj",
            ".o_proj",
            ".q_norm",
            ".k_norm",
            "shared_experts",
        ] {
            assert!(
                !names.iter().any(|n| n.contains(forbidden)),
                "pretrained param matching '{forbidden}' must be frozen: {names:?}"
            );
        }
        for required in [
            ".self_attn.moh.",
            ".moe.router.",
            ".moe.routed_scale",
            ".moe.experts.",
            "loop_adapters.",
            "mol_halting_gates.",
            "mod_routers.",
            "model.nar_mask_embed",
        ] {
            assert!(
                names.iter().any(|n| n.contains(required)),
                "routing/residual param matching '{required}' must remain trainable: {names:?}"
            );
        }

        let emb_before = model.embed_tokens.weight.tensor.to_vec().expect("emb0");
        let q_before = model.core[0]
            .self_attn
            .q_proj
            .weight
            .tensor
            .to_vec()
            .expect("q0");
        let sh_before = model.core[0].moe.as_ref().expect("moe").shared_experts[0]
            .down_proj
            .weight
            .tensor
            .to_vec()
            .expect("sh0");
        let norm_before = model.norm.weight.tensor.to_vec().expect("n0");

        let loss_cfg = HybridDistillationConfig {
            ce_weight: 1.0,
            kd_weight: 0.0,
            anchor_kl_weight: 0.0,
            temperature: 2.0,
            divergence: coeus_autograd::DivergenceKind::ForwardKl,
            ..HybridDistillationConfig::default()
        };
        let mut trainer = LoopedDistillTrainer::new_with_projectors_and_routing_lr_mult(
            &model, 1e-3, 0.01, 1.0, 1, 2, loss_cfg, 0.0, None, 5.0,
        )
        .expect("trainer");
        let sample = LoopedDistillSample {
            input_ids: vec![1, 2, 258, 3],
            target_ids: vec![2, 3, 4, 5],
            assistant_mask: vec![true, true, true, true],
            teacher_top_ids: None,
            teacher_top_logprobs: None,
            top_k: 0,
            anchor_top_ids: None,
            anchor_top_logprobs: None,
            anchor_top_k: 0,
        };
        trainer
            .train_step(&mut model, &sample, None, None, None)
            .expect("train step");

        assert_eq!(
            emb_before,
            model.embed_tokens.weight.tensor.to_vec().expect("emb1")
        );
        assert_eq!(
            q_before,
            model.core[0]
                .self_attn
                .q_proj
                .weight
                .tensor
                .to_vec()
                .expect("q1")
        );
        assert_eq!(
            sh_before,
            model.core[0].moe.as_ref().expect("moe").shared_experts[0]
                .down_proj
                .weight
                .tensor
                .to_vec()
                .expect("sh1")
        );
        assert_eq!(norm_before, model.norm.weight.tensor.to_vec().expect("n1"));
    }

    #[test]
    fn routing_lr_mult_scales_routing_and_rezero_groups_cleanly() {
        let mut base = CausalLmConfig::tiny_scratch(259);
        base.hidden_size = 32;
        base.intermediate_size = 64;
        base.num_hidden_layers = 2;
        base.num_attention_heads = 4;
        base.num_key_value_heads = 2;
        base.head_dim = 8;
        base.tie_word_embeddings = true;
        let teacher = CausalLm::<f32, MoiraiBackend>::new(base.clone(), 43).expect("teacher");
        let cfg = LoopedConfig {
            base,
            prelude_layers: 0,
            core_blocks: 1,
            num_loops: 2,
            coda_layers: 0,
            shared_kv_across_loops: true,
            use_prelude_injection: false,
            log_length_scale_alpha: 0.0,
            rope_table_cap: 64,
            mol: MolConfig {
                target_avg_loops: 1.5,
                ..MolConfig::default()
            },
            mod_cfg: ModConfig::default(),
            moh: Some(MixtureOfHeadsConfig::kv_grouped(2, 1, 1)),
            moe: Some(coeus_nn::MoeConfig::with_shared_expert(2, 1, 64, 32)),
            moe_upcycle: MoeUpcycleStrategy::ReZeroShared,
        };
        let mut model = LoopedCausalLm::<f32, MoiraiBackend>::from_causal_lm(
            &teacher,
            cfg,
            LoopInitStrategy::StridedFirst,
            0,
            11,
        )
        .expect("model");
        model
            .freeze_backbone_preserving_routing()
            .expect("freeze backbone");
        let loss_cfg = HybridDistillationConfig::default();
        for bad in [0.0, -2.0, f64::NAN, f64::INFINITY] {
            assert!(
                LoopedDistillTrainer::new_with_projectors_and_routing_lr_mult(
                    &model,
                    1e-4,
                    0.01,
                    1.0,
                    1,
                    4,
                    loss_cfg.clone(),
                    0.0,
                    None,
                    bad,
                )
                .is_err(),
                "invalid routing_lr_mult={bad} must fail"
            );
        }

        // Case 1: routed_experts (decay) + routing_and_scales (5x lr, wd=0).
        let t_mixed = LoopedDistillTrainer::new_with_projectors_and_routing_lr_mult(
            &model,
            1e-4,
            0.01,
            1.0,
            1,
            4,
            loss_cfg.clone(),
            0.0,
            None,
            5.0,
        )
        .expect("mixed trainer");
        let mut saw_base = false;
        let mut saw_routed = false;
        for (i, p) in t_mixed.optimizer.params.iter().enumerate() {
            let lr = t_mixed.optimizer.param_lrs[i];
            if p.name.contains(".moe.experts.") && p.name.contains("gate_proj") {
                assert!(
                    (lr - 1e-4).abs() < 1e-7,
                    "moe routed expert gate_proj must use base LR 1e-4, got {lr} ({})",
                    p.name
                );
                saw_base = true;
            }
            if p.name.ends_with(".moe.routed_scale") || p.name.contains(".self_attn.moh.") {
                assert!(
                    (lr - 5e-4).abs() < 1e-7,
                    "routing/scale param must use 5x LR 5e-4, got {lr} ({})",
                    p.name
                );
                saw_routed = true;
            }
        }
        assert!(saw_base && saw_routed);

        // Case 2: router-only warmup state (only routing_and_scales group present).
        model.freeze_for_router_warmup().expect("router only");
        let t_only = LoopedDistillTrainer::new_with_projectors_and_routing_lr_mult(
            &model, 1e-4, 0.01, 1.0, 1, 4, loss_cfg, 0.0, None, 5.0,
        )
        .expect("router-only trainer");
        assert!((t_only.scheduler_base_lr - 5e-4).abs() < 1e-10);
        assert!(
            t_only
                .optimizer
                .param_lrs
                .iter()
                .all(|&lr| (lr - 5e-4).abs() < 1e-7),
            "all router-only params must receive scaled LR 5e-4"
        );
    }

    #[test]
    fn permute_kv_groups_by_importance_is_exact_identity_and_orders_shared_heads() {
        let mut cfg = CausalLmConfig::tiny_scratch(64);
        cfg.hidden_size = 32;
        cfg.intermediate_size = 64;
        cfg.num_hidden_layers = 1;
        cfg.num_attention_heads = 8;
        cfg.num_key_value_heads = 4;
        cfg.head_dim = 8;
        cfg.attention_bias = true;
        cfg.qk_norm = true;

        let mut blk = DecoderBlock::<f32, MoiraiBackend>::new(&cfg, 0, 17).expect("block");
        // Scale KV group 2's v_proj rows and o_proj cols by 5.0 so group 2 must move to slot 0,
        // and group 3 by 2.5 so group 3 moves to slot 1.
        let backend = MoiraiBackend::new();
        let d_model = 32usize;
        let d_head = 8usize;
        let n_kv = 4usize;
        let n_rep = 2usize;
        let q_dim = 64usize;
        let mut v_w = blk.self_attn.v_proj.weight.tensor.to_vec().expect("v");
        let mut o_w = blk.self_attn.o_proj.weight.tensor.to_vec().expect("o");
        for (g, factor) in [(2usize, 5.0_f32), (3usize, 2.5_f32)] {
            for r in g * d_head..(g + 1) * d_head {
                for c in 0..d_model {
                    v_w[r * d_model + c] *= factor;
                }
            }
            for r in 0..d_model {
                for c in g * n_rep * d_head..(g + 1) * n_rep * d_head {
                    o_w[r * q_dim + c] *= factor;
                }
            }
        }
        blk.self_attn.v_proj.weight = Var::new(
            Tensor::from_slice_on([n_kv * d_head, d_model], &v_w, &backend).expect("v"),
            true,
        )
        .expect("v var");
        blk.self_attn.o_proj.weight = Var::new(
            Tensor::from_slice_on([d_model, q_dim], &o_w, &backend).expect("o"),
            true,
        )
        .expect("o var");

        let rope = RotaryEmbedding::<f32, MoiraiBackend>::with_scaling(
            32,
            d_head,
            10_000.0,
            coeus_nn::RopeScaling::None,
        )
        .expect("rope");
        let x_vals: Vec<f32> = (0..4 * d_model)
            .map(|i| (((i * 19 + 5) % 41) as f32 - 20.0) * 0.04)
            .collect();
        let x = Var::new(
            Tensor::from_slice_on([1, 4, d_model], &x_vals, &backend).expect("x"),
            false,
        )
        .expect("x var");
        let before = blk
            .forward_with_mask(&x, &rope, 0, None, None)
            .expect("before")
            .tensor
            .to_vec()
            .expect("before vec");

        let perm = blk
            .permute_kv_groups_by_importance()
            .expect("permute_kv_groups_by_importance");
        assert_eq!(perm[0], 2, "strongest KV group 2 must move to slot 0");
        assert_eq!(
            perm[1], 3,
            "second strongest KV group 3 must move to slot 1"
        );

        // All projections must keep requires_grad == true.
        assert!(blk.self_attn.q_proj.weight.grad.is_some());
        assert!(blk.self_attn.k_proj.weight.grad.is_some());
        assert!(blk.self_attn.v_proj.weight.grad.is_some());
        assert!(blk.self_attn.o_proj.weight.grad.is_some());
        assert!(blk
            .self_attn
            .q_proj
            .bias
            .as_ref()
            .expect("q_proj bias")
            .grad
            .is_some());

        let after = blk
            .forward_with_mask(&x, &rope, 0, None, None)
            .expect("after")
            .tensor
            .to_vec()
            .expect("after vec");
        let max_diff = before
            .iter()
            .zip(after.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "KV group permutation must be an exact dense identity, max_diff={max_diff}"
        );

        // Second call must now be the identity permutation.
        let perm2 = blk.permute_kv_groups_by_importance().expect("idempotent");
        assert_eq!(perm2, vec![0, 1, 2, 3]);

        // Reject permutation after MoH gate is attached.
        blk.enable_moh(MixtureOfHeadsConfig::kv_grouped(n_kv, 2, 1), 9)
            .expect("enable_moh");
        assert!(blk.permute_kv_groups_by_importance().is_err());
    }

    #[test]
    fn freeze_backbone_and_routed_experts_keeps_only_routing_and_scales_trainable() {
        let mut base = CausalLmConfig::tiny_scratch(259);
        base.hidden_size = 32;
        base.intermediate_size = 64;
        base.num_hidden_layers = 2;
        base.num_attention_heads = 4;
        base.num_key_value_heads = 2;
        base.head_dim = 8;
        base.tie_word_embeddings = false;
        let teacher = CausalLm::<f32, MoiraiBackend>::new(base.clone(), 51).expect("teacher");
        let cfg = LoopedConfig {
            base,
            prelude_layers: 0,
            core_blocks: 2,
            num_loops: 2,
            coda_layers: 0,
            shared_kv_across_loops: true,
            use_prelude_injection: false,
            log_length_scale_alpha: 0.0,
            rope_table_cap: 64,
            mol: MolConfig {
                enabled: true,
                target_avg_loops: 1.5,
                exit_threshold: 0.8,
                sparse_decode: true,
                ..MolConfig::default()
            },
            mod_cfg: ModConfig {
                enabled: true,
                capacity_ratio: 0.5,
                min_seq_len: 4,
                sparse_decode: true,
                ..ModConfig::default()
            },
            moh: Some(MixtureOfHeadsConfig::kv_grouped(2, 1, 1)),
            moe: Some(coeus_nn::MoeConfig::with_shared_expert(2, 1, 64, 32)),
            moe_upcycle: MoeUpcycleStrategy::ReZeroShared,
        };
        let mut model = LoopedCausalLm::<f32, MoiraiBackend>::from_causal_lm(
            &teacher,
            cfg,
            LoopInitStrategy::StridedFirst,
            0,
            13,
        )
        .expect("model");
        model
            .freeze_backbone_and_routed_experts()
            .expect("freeze pure routing");
        let names: Vec<String> = model
            .trainable_named_parameters()
            .into_iter()
            .map(|p| p.name)
            .collect();
        for forbidden in [
            "embed_tokens",
            "lm_head",
            ".q_proj",
            ".k_proj",
            ".v_proj",
            ".o_proj",
            "shared_experts",
            ".moe.experts.",
        ] {
            assert!(
                !names.iter().any(|n| n.contains(forbidden)),
                "param matching '{forbidden}' must be frozen in pure-routing mode: {names:?}"
            );
        }
        for required in [".self_attn.moh.", ".moe.router.", ".moe.routed_scale"] {
            assert!(
                names.iter().any(|n| n.contains(required)),
                "routing param matching '{required}' must remain trainable: {names:?}"
            );
        }

        // Router warmup must preserve frozen `moe.routed_experts` when restoring.
        let sample = LoopedDistillSample {
            input_ids: vec![1, 2, 3, 4],
            target_ids: vec![2, 3, 4, 5],
            assistant_mask: vec![true, true, true, true],
            teacher_top_ids: None,
            teacher_top_logprobs: None,
            top_k: 0,
            anchor_top_ids: None,
            anchor_top_logprobs: None,
            anchor_top_k: 0,
        };
        let wcfg = crate::distill::RouterOracleConfig {
            warmup_steps: 1,
            kd_weight: 0.0,
            ..crate::distill::RouterOracleConfig::default()
        };
        crate::distill::run_router_oracle_warmup(&mut model, &[sample], &wcfg, true)
            .expect("router warmup preserves pure-routing freeze");
        let after_names: Vec<String> = model
            .trainable_named_parameters()
            .into_iter()
            .map(|p| p.name)
            .collect();
        assert!(
            !after_names.iter().any(|n| n.contains(".moe.experts.")),
            "router warmup must not unfreeze moe.routed_experts: {after_names:?}"
        );
    }

    #[test]
    fn train_anchor_only_step_validates_and_restores_all_loss_weights() {
        let mut base = CausalLmConfig::tiny_scratch(259);
        base.hidden_size = 16;
        base.intermediate_size = 32;
        base.num_hidden_layers = 1;
        base.num_attention_heads = 2;
        base.num_key_value_heads = 2;
        base.head_dim = 8;
        base.tie_word_embeddings = true;
        let cfg = LoopedConfig {
            base,
            prelude_layers: 0,
            core_blocks: 1,
            num_loops: 1,
            coda_layers: 0,
            shared_kv_across_loops: true,
            use_prelude_injection: false,
            log_length_scale_alpha: 0.0,
            rope_table_cap: 32,
            mol: MolConfig {
                target_avg_loops: 1.0,
                ..MolConfig::default()
            },
            mod_cfg: ModConfig::default(),
            moh: None,
            moe: None,
            moe_upcycle: MoeUpcycleStrategy::ReZeroShared,
        };
        let mut model =
            LoopedCausalLm::<f32, MoiraiBackend>::new(cfg, 0, 29).expect("looped model");
        let loss_cfg = HybridDistillationConfig {
            ce_weight: 0.7,
            kd_weight: 0.3,
            anchor_kl_weight: 0.15,
            temperature: 2.0,
            divergence: coeus_autograd::DivergenceKind::ForwardKl,
            ..HybridDistillationConfig::default()
        };
        let mut trainer = LoopedDistillTrainer::new(&model, 1e-3, 0.0, 1.0, 1, 4, loss_cfg, 0.25)
            .expect("trainer");
        trainer.set_unlikelihood(0.2, 8).expect("set ul");

        // Missing anchor targets must fail without mutating loss weights.
        let bad_sample = LoopedDistillSample {
            input_ids: vec![1, 2, 3],
            target_ids: vec![2, 3, 4],
            assistant_mask: vec![true, true, true],
            teacher_top_ids: None,
            teacher_top_logprobs: None,
            top_k: 0,
            anchor_top_ids: None,
            anchor_top_logprobs: None,
            anchor_top_k: 0,
        };
        assert!(trainer
            .train_anchor_only_step(&mut model, &bad_sample, 0.5)
            .is_err());
        assert!((trainer.loss_cfg.ce_weight - 0.7).abs() < 1e-12);
        assert!((trainer.loss_cfg.kd_weight - 0.3).abs() < 1e-12);
        assert!((trainer.loss_cfg.anchor_kl_weight - 0.15).abs() < 1e-12);
        assert!((trainer.hidden_weight - 0.25).abs() < 1e-12);
        assert!((trainer.unlikelihood_weight - 0.2).abs() < 1e-12);

        // Invalid anchor_weight must fail without mutating weights.
        let k = 2usize;
        let good_sample = LoopedDistillSample {
            input_ids: vec![1, 2, 3],
            target_ids: vec![2, 3, 4],
            assistant_mask: vec![true, true, true],
            teacher_top_ids: None,
            teacher_top_logprobs: None,
            top_k: 0,
            anchor_top_ids: Some(vec![0, 1, 1, 2, 2, 3]),
            anchor_top_logprobs: Some(vec![-0.5, -1.0, -0.5, -1.0, -0.5, -1.0]),
            anchor_top_k: k,
        };
        for bad_w in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(trainer
                .train_anchor_only_step(&mut model, &good_sample, bad_w)
                .is_err());
        }

        // Valid step succeeds and restores all 5 weights.
        let m = trainer
            .train_anchor_only_step(&mut model, &good_sample, 0.8)
            .expect("anchor-only step");
        assert!(m.total_loss.is_finite());
        assert!((trainer.loss_cfg.ce_weight - 0.7).abs() < 1e-12);
        assert!((trainer.loss_cfg.kd_weight - 0.3).abs() < 1e-12);
        assert!((trainer.loss_cfg.anchor_kl_weight - 0.15).abs() < 1e-12);
        assert!((trainer.hidden_weight - 0.25).abs() < 1e-12);
        assert!((trainer.unlikelihood_weight - 0.2).abs() < 1e-12);

        // Zero non-EOS active positions must fail without stepping or mutating weights.
        let eos_only = LoopedDistillSample {
            assistant_mask: vec![false, false, false],
            anchor_top_ids: Some(vec![0, 1, 1, 2, 2, 3]),
            anchor_top_logprobs: Some(vec![-0.5, -1.0, -0.5, -1.0, -0.5, -1.0]),
            anchor_top_k: k,
            ..good_sample.clone()
        };
        assert!(trainer
            .train_anchor_only_step(&mut model, &eos_only, 0.8)
            .is_err());

        // Mismatched anchor lengths fail inside train_step AND still restore weights.
        let mismatched = LoopedDistillSample {
            anchor_top_ids: Some(vec![0, 1]),
            anchor_top_logprobs: Some(vec![-0.5, -1.0]),
            ..good_sample
        };
        assert!(trainer
            .train_anchor_only_step(&mut model, &mismatched, 0.8)
            .is_err());
        assert!((trainer.loss_cfg.ce_weight - 0.7).abs() < 1e-12);
        assert!((trainer.loss_cfg.kd_weight - 0.3).abs() < 1e-12);
        assert!((trainer.loss_cfg.anchor_kl_weight - 0.15).abs() < 1e-12);
        assert!((trainer.hidden_weight - 0.25).abs() < 1e-12);
        assert!((trainer.unlikelihood_weight - 0.2).abs() < 1e-12);
    }

    #[test]
    fn moh_skip_first_and_last_keeps_boundary_blocks_dense_and_rejects_all_skipped() {
        let mut base = CausalLmConfig::tiny_scratch(259);
        base.hidden_size = 32;
        base.intermediate_size = 64;
        base.num_hidden_layers = 4;
        base.num_attention_heads = 4;
        base.num_key_value_heads = 4;
        base.head_dim = 8;
        base.tie_word_embeddings = true;
        let teacher = CausalLm::<f32, MoiraiBackend>::new(base.clone(), 61).expect("teacher");

        let mut bad_moh = MixtureOfHeadsConfig::kv_grouped(4, 1, 1);
        bad_moh.skip_first_layers = 2;
        bad_moh.skip_last_layers = 2;
        let bad_cfg = LoopedConfig {
            base: base.clone(),
            prelude_layers: 1,
            core_blocks: 2,
            num_loops: 2,
            coda_layers: 1,
            shared_kv_across_loops: true,
            use_prelude_injection: true,
            log_length_scale_alpha: 0.0,
            rope_table_cap: 64,
            mol: MolConfig {
                target_avg_loops: 1.5,
                ..MolConfig::default()
            },
            mod_cfg: ModConfig::default(),
            moh: Some(bad_moh),
            moe: None,
            moe_upcycle: MoeUpcycleStrategy::ReZeroShared,
        };
        assert!(
            LoopedCausalLm::<f32, MoiraiBackend>::from_causal_lm(
                &teacher,
                bad_cfg,
                LoopInitStrategy::StridedFirst,
                0,
                19,
            )
            .is_err(),
            "skip_first + skip_last >= total_blocks must fail"
        );

        let mut moh = MixtureOfHeadsConfig::kv_grouped(4, 1, 1);
        moh.skip_first_layers = 1;
        moh.skip_last_layers = 1;
        moh.router.bias_update_rate = 0.01;
        let cfg = LoopedConfig {
            base,
            prelude_layers: 1,
            core_blocks: 2,
            num_loops: 2,
            coda_layers: 1,
            shared_kv_across_loops: true,
            use_prelude_injection: true,
            log_length_scale_alpha: 0.0,
            rope_table_cap: 64,
            mol: MolConfig {
                target_avg_loops: 1.5,
                ..MolConfig::default()
            },
            mod_cfg: ModConfig::default(),
            moh: Some(moh),
            moe: None,
            moe_upcycle: MoeUpcycleStrategy::ReZeroShared,
        };
        let mut model = LoopedCausalLm::<f32, MoiraiBackend>::from_causal_lm(
            &teacher,
            cfg,
            LoopInitStrategy::StridedFirst,
            0,
            23,
        )
        .expect("mixed boundary-dense MoH model");

        assert!(model.prelude[0].moh_gate.is_none());
        assert!(model.core[0].moh_gate.is_some());
        assert!(model.core[1].moh_gate.is_some());
        assert!(model.coda[0].moh_gate.is_none());

        let (logits, aux) = model
            .forward_logits_and_aux(&[1, 2, 3, 4], 1)
            .expect("forward");
        assert!(logits
            .tensor
            .to_vec()
            .expect("logits")
            .iter()
            .all(|v| v.is_finite()));
        assert_eq!(aux.moh_slot_loads.len(), 4);
        assert!(aux.moh_slot_loads[0].is_none());
        assert!(aux.moh_slot_loads[1].is_some());
        assert!(aux.moh_slot_loads[2].is_some());
        assert!(aux.moh_slot_loads[3].is_none());
        assert!(
            aux.moh_active_head_ratio > 0.5 && aux.moh_active_head_ratio < 1.0,
            "block-mean moh_active_head_ratio must average dense boundary (1.0) and interior MoH (0.5): got {}",
            aux.moh_active_head_ratio
        );
        let bias_before: Vec<f64> = model.core[0]
            .moh_gate
            .as_ref()
            .expect("core[0] moh")
            .router
            .load_balance_bias
            .clone();
        let loss = coeus_autograd::mean(&logits).expect("mean");
        let loss = coeus_autograd::add(&loss, &aux.moh_aux_loss).expect("add");
        loss.backward().expect("backward");
        model.update_load_balance_biases(&aux.moh_slot_loads, &aux.moe_slot_loads);
        let bias_after = &model.core[0]
            .moh_gate
            .as_ref()
            .expect("core[0] moh")
            .router
            .load_balance_bias;
        assert!(bias_after.iter().all(|v| v.is_finite()));
        assert_eq!(bias_after.len(), bias_before.len());
    }
}
