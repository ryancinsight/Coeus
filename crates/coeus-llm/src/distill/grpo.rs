//! From-scratch **GRPO (Group Relative Policy Optimization)** verifiable-reward
//! reinforcement learning trainer over [`crate::looped::LoopedCausalLm`].
//!
//! Features:
//! - Deterministic domain verifiers reusing [`crate::continual::eval::AnswerEvalSuite::atlas_default`]
//!   (including `rustc` compilation & behavioral harnesses), exact substring match,
//!   and balanced `<think>...</think>` checking.
//! - Correctness-gated loop-efficiency bonus: fewer MoL loops are rewarded **only**
//!   when the rollout passes verification, preventing accuracy collapse.
//! - Group-normalized advantages `A_i = (r_i - mean_G) / (std_G + 1e-6)` with clean
//!   zero-variance skip (`std_G < 1e-6`).
//! - PPO-style clipped surrogate + clamped Schulman unbiased KL estimator
//!   (`exp(ref - pol) - (ref - pol) - 1`) + `mol_budget_loss`.
//! - Universal CPU/WGPU/Metal autograd (`log_softmax`, `clamp`, `exp`, `mul`, `sum_axis`)
//!   with zero host-indexed gather kernels.

use crate::continual::eval::{score_answer_probe, strip_think_block, AnswerEvalSuite};
use crate::generate::GenerationConfig;
use crate::looped::LoopedCausalLm;
use crate::tokenizer::Tokenizer;
use coeus_autograd::{no_grad_guard, Var};
use coeus_core::{Float, FloatElement, NumericElement};
use coeus_nn::SdpAttentionDispatch;
use coeus_optim::{AdamW, AdamWParamGroup, Optimizer};
use coeus_tensor::Tensor;
use serde::{Deserialize, Serialize};

/// Hyperparameters for [`GrpoTrainer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GrpoConfig {
    /// Number of rollouts sampled per prompt group (`G >= 1`).
    pub group_size: usize,
    /// Coefficient on the Schulman unbiased KL penalty toward the reference policy.
    pub kl_beta: f64,
    /// PPO surrogate clipping epsilon (`ratio` clipped to `[1 - eps, 1 + eps]`).
    pub clip_eps: f64,
    /// Maximum newly generated tokens per rollout.
    pub max_new_tokens: usize,
    /// Sampling temperature for rollout exploration.
    pub temperature: f64,
    /// Weight on the model's MoL compute-budget loss during policy updates.
    pub mol_budget_weight: f64,
    /// Bonus multiplier awarded for fewer loops **only** when `passed == true`.
    pub loop_efficiency_bonus: f64,
    /// Optimizer learning rate.
    pub lr: f64,
    /// Global pre-clip L2 gradient norm threshold.
    pub grad_clip: f64,
    /// Top-K truncation cap during rollout sampling (`0` disables).
    pub top_k_cap: usize,
}

impl Default for GrpoConfig {
    fn default() -> Self {
        Self {
            group_size: 4,
            kl_beta: 0.04,
            clip_eps: 0.2,
            max_new_tokens: 64,
            temperature: 0.8,
            mol_budget_weight: 0.02,
            loop_efficiency_bonus: 0.15,
            lr: 1e-4,
            grad_clip: 1.0,
            top_k_cap: 40,
        }
    }
}

impl GrpoConfig {
    /// Validate GRPO hyperparameter invariants.
    ///
    /// # Errors
    ///
    /// Returns a descriptive error string if any field is out of bounds or non-finite.
    pub fn validate(&self) -> Result<(), String> {
        if self.group_size == 0 {
            return Err("GrpoConfig requires group_size >= 1".to_owned());
        }
        if !self.kl_beta.is_finite() || self.kl_beta < 0.0 {
            return Err(format!(
                "kl_beta must be finite and >= 0, got {}",
                self.kl_beta
            ));
        }
        if !self.clip_eps.is_finite() || self.clip_eps <= 0.0 || self.clip_eps >= 1.0 {
            return Err(format!(
                "clip_eps must be finite and in (0.0, 1.0), got {}",
                self.clip_eps
            ));
        }
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(format!(
                "temperature must be finite and >= 0, got {}",
                self.temperature
            ));
        }
        if !self.mol_budget_weight.is_finite() || self.mol_budget_weight < 0.0 {
            return Err(format!(
                "mol_budget_weight must be finite and >= 0, got {}",
                self.mol_budget_weight
            ));
        }
        if !self.loop_efficiency_bonus.is_finite() || self.loop_efficiency_bonus < 0.0 {
            return Err(format!(
                "loop_efficiency_bonus must be finite and >= 0, got {}",
                self.loop_efficiency_bonus
            ));
        }
        if !self.lr.is_finite() || self.lr <= 0.0 {
            return Err(format!("lr must be finite and > 0, got {}", self.lr));
        }
        if !self.grad_clip.is_finite() || self.grad_clip <= 0.0 {
            return Err(format!(
                "grad_clip must be finite and > 0, got {}",
                self.grad_clip
            ));
        }
        Ok(())
    }
}

/// Deterministic verifiable-reward oracle attached to a [`GrpoPrompt`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum GrpoVerifierKind {
    /// Score using a probe ID from [`AnswerEvalSuite::atlas_default`]
    /// (including `rustc` compile and behavioral harness checks).
    AnswerEvalProbe(String),
    /// Case-insensitive exact substring match on the visible final answer.
    ExactSubstring(String),
    /// Reward non-empty responses with balanced `<think>...</think>` tags.
    BalancedThink,
}

/// Single verifiable-reward RL prompt task.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GrpoPrompt {
    /// Stable prompt identifier.
    pub id: String,
    /// User prompt text.
    pub prompt: String,
    /// Domain label (`ultrasound`, `physics`, `biology`, `rust`, etc.).
    pub domain: String,
    /// Deterministic verifier oracle used to score rollouts.
    pub verifier: GrpoVerifierKind,
}

/// One sampled rollout and its scored reward / group-normalized advantage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GrpoRollout {
    /// Full sequence (`prompt ++ completion`) token IDs.
    pub token_ids: Vec<u32>,
    /// Number of leading prompt tokens inside `token_ids`.
    pub prompt_len: usize,
    /// Scalar reward assigned by the verifier (+ efficiency bonus when `passed`).
    pub reward: f64,
    /// Group-normalized advantage `A_i = (r_i - mean_G) / (std_G + 1e-6)`.
    pub advantage: f64,
    /// Mean number of MoL loops executed during generation of this rollout.
    pub avg_loops: f64,
    /// Whether the verifier accepted the completion.
    pub passed: bool,
}

/// Diagnostics emitted after each GRPO optimization step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GrpoStepMetrics {
    /// 1-based GRPO step index.
    pub step: usize,
    /// Mean reward across all rollouts in the batch.
    pub mean_reward: f64,
    /// Maximum reward observed in the batch.
    pub max_reward: f64,
    /// Fraction of rollouts that passed deterministic verification.
    pub pass_rate: f64,
    /// Mean clamped Schulman unbiased KL divergence (`exp(ref - pol) - (ref - pol) - 1`).
    pub mean_kl: f64,
    /// Mean MoL loops executed per decode token across rollouts.
    pub mean_loops: f64,
    /// Mean policy surrogate + KL + budget loss.
    pub policy_loss: f64,
    /// Pre-clip global L2 gradient norm (`0.0` when skipped due to zero variance).
    pub grad_norm: f64,
}

/// Compute group-normalized GRPO advantages `A_i = (r_i - mean_G) / (std_G + 1e-6)`.
///
/// Returns `(advantages, skipped)` where `skipped == true` when `std_G < 1e-6`
/// (all advantages are set to `0.0` so zero-variance groups do not amplify noise).
#[must_use]
pub fn compute_group_advantages(rewards: &[f64]) -> (Vec<f64>, bool) {
    if rewards.is_empty() {
        return (Vec::new(), true);
    }
    let n = <f64 as FloatElement>::from_count(rewards.len());
    let mean = rewards.iter().sum::<f64>() / n;
    let var = rewards.iter().map(|r| (r - mean) * (r - mean)).sum::<f64>() / n;
    let std = var.sqrt();
    if !std.is_finite() || std < 1e-6 {
        return (vec![0.0; rewards.len()], true);
    }
    let denom = std + 1e-6;
    let advs = rewards.iter().map(|r| (r - mean) / denom).collect();
    (advs, false)
}

/// Clamped Schulman unbiased KL estimator `exp(ref_lp - pol_lp) - (ref_lp - pol_lp) - 1`.
#[must_use]
pub fn schulman_kl_scalar(ref_lp: f64, pol_lp: f64) -> f64 {
    let delta = (ref_lp - pol_lp).clamp(-10.0, 10.0);
    delta.exp() - delta - 1.0
}

/// Score a decoded completion against a [`GrpoVerifierKind`], returning
/// `(passed, reward)`. Fewer loops receive `loop_efficiency_bonus` **only** when
/// `passed == true`.
#[must_use]
pub fn score_grpo_completion(
    verifier: &GrpoVerifierKind,
    suite: &AnswerEvalSuite,
    completion: &str,
    avg_loops: f64,
    max_loops: usize,
    loop_efficiency_bonus: f64,
) -> (bool, f64) {
    let passed = match verifier {
        GrpoVerifierKind::AnswerEvalProbe(probe_id) => suite
            .probes
            .iter()
            .find(|p| p.id == *probe_id)
            .is_some_and(|probe| score_answer_probe(probe, completion).0),
        GrpoVerifierKind::ExactSubstring(needle) => {
            let (_think, final_answer, _balanced) = strip_think_block(completion);
            final_answer
                .to_ascii_lowercase()
                .contains(&needle.to_ascii_lowercase())
        }
        GrpoVerifierKind::BalancedThink => {
            let (_think, final_answer, balanced) = strip_think_block(completion);
            completion.contains("<think>")
                && completion.contains("</think>")
                && balanced
                && !final_answer.trim().is_empty()
        }
    };
    if !passed {
        return (false, 0.0);
    }
    let eff = if avg_loops >= 1.0 {
        let max_l = <f64 as FloatElement>::from_count(max_loops.max(1));
        (1.0 - avg_loops / max_l).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (true, 1.0 + loop_efficiency_bonus * eff)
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

fn run_in_batch<B, R>(backend: &B, f: impl FnOnce() -> Result<R, String>) -> Result<R, String>
where
    B: coeus_ops::BatchControlOps,
{
    let mut inner_err: Option<String> = None;
    let batch_res = backend.with_batch(|_| match f() {
        Ok(v) => Ok(Some(v)),
        Err(e) => {
            inner_err = Some(e);
            Ok(None)
        }
    });
    match (inner_err, batch_res) {
        (Some(err), Ok(_)) => Err(err),
        (Some(err), Err(flush_err)) => Err(format!("{err} (batch flush also failed: {flush_err})")),
        (None, Err(flush_err)) => Err(flush_err.to_string()),
        (None, Ok(Some(v))) => Ok(v),
        (None, Ok(None)) => Err("deferred batch exited without result or error".to_owned()),
    }
}

/// Pure from-scratch GRPO trainer over [`LoopedCausalLm`].
pub struct GrpoTrainer<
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
    /// GRPO hyperparameters.
    pub config: GrpoConfig,
    /// AdamW optimizer over trainable policy parameters.
    pub optimizer: AdamW<T, B>,
    opt_to_model: Vec<usize>,
    /// Evaluation suite used by [`GrpoVerifierKind::AnswerEvalProbe`].
    pub eval_suite: AnswerEvalSuite,
    /// Completed GRPO step count.
    pub step_count: usize,
    /// Deterministic PRNG seed offset incremented per rollout.
    pub seed: u64,
}

struct SequenceLogprobsAux<T: Float + FloatElement, B: coeus_ops::BackendOps<T> + Default> {
    chosen_lps: Vec<Var<T, B>>,
    mol_budget_loss: Var<T, B>,
    routing_aux_loss: Var<T, B>,
    moh_slot_loads: Vec<Option<Vec<f64>>>,
    moe_slot_loads: Vec<Option<Vec<f64>>>,
}

fn accumulate_slot_loads(
    acc: &mut Vec<Option<Vec<f64>>>,
    counts: &mut Vec<usize>,
    incoming: &[Option<Vec<f64>>],
) {
    if acc.len() < incoming.len() {
        acc.resize(incoming.len(), None);
        counts.resize(incoming.len(), 0);
    }
    for (i, loads_opt) in incoming.iter().enumerate() {
        if let Some(loads) = loads_opt {
            match acc[i] {
                Some(ref mut dst) if dst.len() == loads.len() => {
                    for (d, s) in dst.iter_mut().zip(loads.iter()) {
                        *d += *s;
                    }
                }
                _ => acc[i] = Some(loads.clone()),
            }
            counts[i] += 1;
        }
    }
}

fn finalize_slot_loads(acc: &mut [Option<Vec<f64>>], counts: &[usize]) {
    for (slot, &cnt) in acc.iter_mut().zip(counts.iter()) {
        if cnt > 1 {
            if let Some(ref mut v) = slot {
                let inv = 1.0 / <f64 as FloatElement>::from_count(cnt);
                for x in v.iter_mut() {
                    *x *= inv;
                }
            }
        }
    }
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
    > GrpoTrainer<T, B>
{
    /// Construct a [`GrpoTrainer`] over the currently trainable parameters of `model`.
    ///
    /// # Errors
    ///
    /// Returns an error string if `config` is invalid, `model` has no trainable
    /// parameters, or optimizer allocation fails.
    pub fn new(
        model: &LoopedCausalLm<T, B>,
        config: GrpoConfig,
        seed: u64,
    ) -> Result<Self, String> {
        config.validate()?;
        let params = model.trainable_named_parameters();
        if params.is_empty() {
            return Err("GrpoTrainer requires at least 1 trainable parameter".to_owned());
        }
        let lr_t = <T as FloatElement>::from_f64(config.lr);
        let opt_to_model: Vec<usize> = (0..params.len()).collect();
        let group = AdamWParamGroup {
            params,
            lr: lr_t,
            weight_decay: T::ZERO,
        };
        let mut optimizer = AdamW::from_groups(
            vec![group],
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
        Ok(Self {
            config,
            optimizer,
            opt_to_model,
            eval_suite: AnswerEvalSuite::atlas_default(),
            step_count: 0,
            seed,
        })
    }

    /// Compute differentiable per-completion-token log-probabilities (`Vec<[1]>`)
    /// and `mol_budget_loss` using chunked `lm_head` projection and tracked
    /// `coeus_autograd::slice` (zero `[comp_len, vocab]` one-hot or `[comp_len, seq]`
    /// selection matrices!).
    ///
    /// Peak logits memory stays bounded to `[chunk_toks, vocab]` (`< 10 MiB` at
    /// `vocab = 151,936`, `chunk_toks = 16`).
    fn sequence_completion_logprobs(
        model: &LoopedCausalLm<T, B>,
        token_ids: &[usize],
        prompt_len: usize,
    ) -> Result<SequenceLogprobsAux<T, B>, String> {
        let total = token_ids.len();
        if prompt_len == 0 || prompt_len >= total {
            return Err(format!(
                "invalid prompt_len={prompt_len} for sequence len={total}"
            ));
        }
        let input = &token_ids[..total - 1];
        let aux = model.forward_with_hidden_taps_and_aux(input, 1, 0, None)?;
        let d_model = aux.hidden.tensor.shape()[2];
        let comp_len = total - prompt_len;
        let start = prompt_len - 1;
        let vocab = model.config.base.vocab_size;

        let comp_h = coeus_autograd::slice(
            &aux.hidden,
            &[(0, 1), (start, start + comp_len), (0, d_model)],
        )
        .map_err(|e| e.to_string())?;

        let chunk_toks = 16_usize;
        let mut chosen_lps = Vec::with_capacity(comp_len);
        let mut c0 = 0_usize;
        while c0 < comp_len {
            let c1 = (c0 + chunk_toks).min(comp_len);
            let clen = c1 - c0;
            let h_chunk = coeus_autograd::slice(&comp_h, &[(0, 1), (c0, c1), (0, d_model)])
                .map_err(|e| e.to_string())?;
            let h_2d =
                coeus_autograd::reshape(&h_chunk, [clen, d_model]).map_err(|e| e.to_string())?;
            let logits_chunk = model.project_lm_head(&h_2d).map_err(|e| e.to_string())?;
            let log_probs =
                coeus_autograd::log_softmax(&logits_chunk, 1).map_err(|e| e.to_string())?;
            for k in 0..clen {
                let tok = token_ids[prompt_len + c0 + k];
                if tok >= vocab {
                    return Err(format!("completion token {tok} >= vocab_size {vocab}"));
                }
                let lp_scalar = coeus_autograd::slice(&log_probs, &[(k, k + 1), (tok, tok + 1)])
                    .map_err(|e| e.to_string())?;
                let lp_1d = coeus_autograd::reshape(&lp_scalar, [1]).map_err(|e| e.to_string())?;
                chosen_lps.push(lp_1d);
            }
            c0 = c1;
        }
        let r1 =
            coeus_autograd::add(&aux.mod_aux_loss, &aux.moh_aux_loss).map_err(|e| e.to_string())?;
        let r2 = coeus_autograd::add(&r1, &aux.moe_aux_loss).map_err(|e| e.to_string())?;
        let routing_aux_loss =
            coeus_autograd::add(&r2, &aux.router_z_loss).map_err(|e| e.to_string())?;
        Ok(SequenceLogprobsAux {
            chosen_lps,
            mol_budget_loss: aux.mol_budget_loss,
            routing_aux_loss,
            moh_slot_loads: aux.moh_slot_loads,
            moe_slot_loads: aux.moe_slot_loads,
        })
    }

    /// Execute one GRPO optimization step on `prompt`, sampling `group_size` rollouts,
    /// scoring them deterministically, computing group-normalized advantages, and
    /// updating `model` unless group reward variance is zero (`std < 1e-6`).
    ///
    /// # Errors
    ///
    /// Returns an error string on tokenization, generation, forward, backward, or step failure.
    pub fn train_step<Tok: Tokenizer>(
        &mut self,
        model: &mut LoopedCausalLm<T, B>,
        reference_model: Option<&LoopedCausalLm<T, B>>,
        tokenizer: &Tok,
        prompt: &GrpoPrompt,
        stop_token_ids: &[usize],
    ) -> Result<(GrpoStepMetrics, Vec<GrpoRollout>), String> {
        let prompt_ids = tokenizer.encode(&prompt.prompt);
        self.train_step_with_prompt_ids(
            model,
            reference_model,
            tokenizer,
            prompt,
            &prompt_ids,
            stop_token_ids,
        )
    }

    /// Execute one GRPO optimization step using pre-tokenized `prompt_ids`
    /// (eliminating BOS / BPE-boundary skew against `prepare_generate_inputs`).
    ///
    /// # Errors
    ///
    /// Returns an error string on empty `prompt_ids`, generation, forward, backward, or step failure.
    pub fn train_step_with_prompt_ids<Tok: Tokenizer>(
        &mut self,
        model: &mut LoopedCausalLm<T, B>,
        reference_model: Option<&LoopedCausalLm<T, B>>,
        tokenizer: &Tok,
        prompt: &GrpoPrompt,
        prompt_ids: &[usize],
        stop_token_ids: &[usize],
    ) -> Result<(GrpoStepMetrics, Vec<GrpoRollout>), String> {
        if prompt_ids.is_empty() {
            return Err(format!("GRPO prompt '{}' has empty prompt_ids", prompt.id));
        }
        let prompt_len = prompt_ids.len();
        let g_size = self.config.group_size;
        let max_loops = model.config.num_loops;

        // 1. Sample G rollouts under no_grad_guard().
        let mut raw_seqs: Vec<Vec<usize>> = Vec::with_capacity(g_size);
        let mut rewards = Vec::with_capacity(g_size);
        let mut passed_flags = Vec::with_capacity(g_size);
        let mut avg_loops_vec = Vec::with_capacity(g_size);

        for g in 0..g_size {
            let gen_cfg = GenerationConfig {
                max_new_tokens: self.config.max_new_tokens,
                temperature: self.config.temperature,
                top_k: self.config.top_k_cap,
                top_p: 0.95,
                min_p: 0.0,
                repetition_penalty: 1.0,
                seed: self
                    .seed
                    .wrapping_add((self.step_count as u64).wrapping_mul(1009))
                    .wrapping_add(g as u64 * 37),
                stop_token_ids: stop_token_ids.to_vec(),
            };
            let out = {
                let _ng = no_grad_guard();
                model.generate_with_metrics(prompt_ids, &gen_cfg, 256)?
            };
            let decoded = tokenizer.decode(&out.token_ids);
            let (passed, reward) = score_grpo_completion(
                &prompt.verifier,
                &self.eval_suite,
                &decoded,
                out.avg_loops_per_token,
                max_loops,
                self.config.loop_efficiency_bonus,
            );
            let mut full = prompt_ids.to_vec();
            full.extend_from_slice(&out.token_ids);
            raw_seqs.push(full);
            rewards.push(reward);
            passed_flags.push(passed);
            avg_loops_vec.push(out.avg_loops_per_token);
        }

        self.apply_group_step(
            model,
            reference_model,
            &raw_seqs,
            prompt_len,
            &rewards,
            &passed_flags,
            &avg_loops_vec,
        )
    }

    /// Execute a GRPO policy update directly from pre-sampled sequences and
    /// deterministic rewards (useful for offline/batched RL and deterministic tests).
    ///
    /// # Errors
    ///
    /// Returns an error string if slice lengths disagree or forward/backward/step fails.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn apply_group_step(
        &mut self,
        model: &mut LoopedCausalLm<T, B>,
        reference_model: Option<&LoopedCausalLm<T, B>>,
        raw_seqs: &[Vec<usize>],
        prompt_len: usize,
        rewards: &[f64],
        passed_flags: &[bool],
        avg_loops_vec: &[f64],
    ) -> Result<(GrpoStepMetrics, Vec<GrpoRollout>), String> {
        let g_size = raw_seqs.len();
        if g_size == 0
            || rewards.len() != g_size
            || passed_flags.len() != g_size
            || avg_loops_vec.len() != g_size
        {
            return Err("apply_group_step slice length mismatch or empty group".to_owned());
        }
        let backend = B::default();

        // Group-normalized advantages with zero-variance skip.
        let (advantages, skipped_zero_var) = compute_group_advantages(rewards);
        let mean_reward = rewards.iter().sum::<f64>() / <f64 as FloatElement>::from_count(g_size);
        let max_reward = rewards.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let pass_rate = passed_flags.iter().filter(|&&p| p).count() as f64
            / <f64 as FloatElement>::from_count(g_size);
        let mean_loops =
            avg_loops_vec.iter().sum::<f64>() / <f64 as FloatElement>::from_count(g_size);

        let rollouts: Vec<GrpoRollout> = (0..g_size)
            .map(|g| GrpoRollout {
                token_ids: raw_seqs[g]
                    .iter()
                    .map(|&id| u32::try_from(id).unwrap_or(u32::MAX))
                    .collect(),
                prompt_len,
                reward: rewards[g],
                advantage: advantages[g],
                avg_loops: avg_loops_vec[g],
                passed: passed_flags[g],
            })
            .collect();

        let next_step = self.step_count.saturating_add(1);
        if skipped_zero_var {
            self.step_count = next_step;
            return Ok((
                GrpoStepMetrics {
                    step: next_step,
                    mean_reward,
                    max_reward,
                    pass_rate,
                    mean_kl: 0.0,
                    mean_loops,
                    policy_loss: 0.0,
                    grad_norm: 0.0,
                },
                rollouts,
            ));
        }

        // Reference & old-policy logprobs under no_grad_guard().
        let mut ref_lps: Vec<Option<Vec<Tensor<T, B>>>> = Vec::with_capacity(g_size);
        let mut old_lps: Vec<Option<Vec<Tensor<T, B>>>> = Vec::with_capacity(g_size);
        let ref_src = reference_model.unwrap_or(model);
        {
            let _ng = no_grad_guard();
            for seq in raw_seqs {
                if seq.len() <= prompt_len {
                    ref_lps.push(None);
                    old_lps.push(None);
                    continue;
                }
                let rlp = Self::sequence_completion_logprobs(ref_src, seq, prompt_len)?.chosen_lps;
                let olp = if reference_model.is_some() {
                    Self::sequence_completion_logprobs(model, seq, prompt_len)?.chosen_lps
                } else {
                    rlp.clone()
                };
                ref_lps.push(Some(rlp.into_iter().map(|v| v.tensor).collect()));
                old_lps.push(Some(olp.into_iter().map(|v| v.tensor).collect()));
            }
        }

        // Policy gradient + clipped PPO surrogate + clamped Schulman KL + MoL budget loss.
        self.optimizer.zero_grad().map_err(|e| e.to_string())?;
        let active_rollouts = raw_seqs.iter().filter(|s| s.len() > prompt_len).count();
        if active_rollouts == 0 {
            self.step_count = next_step;
            return Ok((
                GrpoStepMetrics {
                    step: next_step,
                    mean_reward,
                    max_reward,
                    pass_rate,
                    mean_kl: 0.0,
                    mean_loops,
                    policy_loss: 0.0,
                    grad_norm: 0.0,
                },
                rollouts,
            ));
        }
        let inv_g = 1.0 / <f64 as FloatElement>::from_count(active_rollouts);
        let neg_ten = <T as FloatElement>::from_f64(-10.0);
        let pos_ten = <T as FloatElement>::from_f64(10.0);
        let clip_lo = <T as FloatElement>::from_f64(1.0 - self.config.clip_eps);
        let clip_hi = <T as FloatElement>::from_f64(1.0 + self.config.clip_eps);
        let kl_beta_v = scalar_var(self.config.kl_beta, &backend)?;
        let mol_w_v = scalar_var(self.config.mol_budget_weight, &backend)?;
        let inv_g_v = scalar_var(inv_g, &backend)?;
        let one_v = scalar_var(1.0, &backend)?;
        let neg_one_v = scalar_var(-1.0, &backend)?;

        let mut total_loss_f64 = 0.0_f64;
        let mut total_kl_f64 = 0.0_f64;
        let mut moh_load_acc: Vec<Option<Vec<f64>>> = Vec::new();
        let mut moh_load_cnt: Vec<usize> = Vec::new();
        let mut moe_load_acc: Vec<Option<Vec<f64>>> = Vec::new();
        let mut moe_load_cnt: Vec<usize> = Vec::new();

        for g in 0..g_size {
            if raw_seqs[g].len() <= prompt_len {
                continue;
            }
            let Some(ref ref_vec) = ref_lps[g] else {
                continue;
            };
            let Some(ref old_vec) = old_lps[g] else {
                continue;
            };
            let adv_val = advantages[g];
            let (loss_f64, kl_f64, g_moh, g_moe) = run_in_batch(&backend, || {
                let seq_aux = Self::sequence_completion_logprobs(model, &raw_seqs[g], prompt_len)?;
                let pol_vec = seq_aux.chosen_lps;
                let mol_loss = seq_aux.mol_budget_loss;
                let routing_aux = seq_aux.routing_aux_loss;
                let comp_len = pol_vec.len();
                let inv_c = scalar_var(
                    1.0 / <f64 as FloatElement>::from_count(comp_len.max(1)),
                    &backend,
                )?;
                let adv_v = scalar_var(adv_val, &backend)?;
                let mut ppo_acc: Option<Var<T, B>> = None;
                let mut kl_acc: Option<Var<T, B>> = None;

                for c in 0..comp_len {
                    let pol_lp = &pol_vec[c];
                    let old_v = Var::new(old_vec[c].clone(), false).map_err(|e| e.to_string())?;
                    let ref_v = Var::new(ref_vec[c].clone(), false).map_err(|e| e.to_string())?;

                    let log_ratio =
                        coeus_autograd::sub(pol_lp, &old_v).map_err(|e| e.to_string())?;
                    let log_ratio_c = coeus_autograd::clamp(&log_ratio, neg_ten, pos_ten)
                        .map_err(|e| e.to_string())?;
                    let ratio = coeus_autograd::exp(&log_ratio_c).map_err(|e| e.to_string())?;
                    let ratio_c = coeus_autograd::clamp(&ratio, clip_lo, clip_hi)
                        .map_err(|e| e.to_string())?;
                    let surr1 = coeus_autograd::mul(&ratio, &adv_v).map_err(|e| e.to_string())?;
                    let surr2 = coeus_autograd::mul(&ratio_c, &adv_v).map_err(|e| e.to_string())?;
                    let chosen_surr =
                        coeus_autograd::minimum(&surr1, &surr2).map_err(|e| e.to_string())?;
                    let tok_ppo =
                        coeus_autograd::mul(&chosen_surr, &neg_one_v).map_err(|e| e.to_string())?;
                    ppo_acc = Some(match ppo_acc {
                        Some(acc) => {
                            coeus_autograd::add(&acc, &tok_ppo).map_err(|e| e.to_string())?
                        }
                        None => tok_ppo,
                    });

                    let delta = coeus_autograd::sub(&ref_v, pol_lp).map_err(|e| e.to_string())?;
                    let delta_c = coeus_autograd::clamp(&delta, neg_ten, pos_ten)
                        .map_err(|e| e.to_string())?;
                    let exp_d = coeus_autograd::exp(&delta_c).map_err(|e| e.to_string())?;
                    let d_plus_1 =
                        coeus_autograd::add(&delta_c, &one_v).map_err(|e| e.to_string())?;
                    let tok_kl =
                        coeus_autograd::sub(&exp_d, &d_plus_1).map_err(|e| e.to_string())?;
                    kl_acc = Some(match kl_acc {
                        Some(acc) => {
                            coeus_autograd::add(&acc, &tok_kl).map_err(|e| e.to_string())?
                        }
                        None => tok_kl,
                    });
                }

                let ppo_sum = ppo_acc.ok_or("empty completion in GRPO")?;
                let kl_sum = kl_acc.ok_or("empty completion KL in GRPO")?;
                let ppo_mean = coeus_autograd::mul(&ppo_sum, &inv_c).map_err(|e| e.to_string())?;
                let kl_mean = coeus_autograd::mul(&kl_sum, &inv_c).map_err(|e| e.to_string())?;
                let kl_scaled =
                    coeus_autograd::mul(&kl_mean, &kl_beta_v).map_err(|e| e.to_string())?;

                let mol_scaled =
                    coeus_autograd::mul(&mol_loss, &mol_w_v).map_err(|e| e.to_string())?;
                let sum1 = coeus_autograd::add(&ppo_mean, &kl_scaled).map_err(|e| e.to_string())?;
                let sum2 = coeus_autograd::add(&sum1, &mol_scaled).map_err(|e| e.to_string())?;
                let sum3 = coeus_autograd::add(&sum2, &routing_aux).map_err(|e| e.to_string())?;
                let scaled_total =
                    coeus_autograd::mul(&sum3, &inv_g_v).map_err(|e| e.to_string())?;

                let lv = scaled_total
                    .tensor
                    .to_vec()
                    .map_err(|e| e.to_string())?
                    .first()
                    .map_or(0.0, |&v| <T as NumericElement>::to_f64(v));
                let kv = kl_mean
                    .tensor
                    .to_vec()
                    .map_err(|e| e.to_string())?
                    .first()
                    .map_or(0.0, |&v| <T as NumericElement>::to_f64(v));

                scaled_total.backward().map_err(|e| e.to_string())?;
                Ok((lv, kv, seq_aux.moh_slot_loads, seq_aux.moe_slot_loads))
            })?;
            total_loss_f64 += loss_f64;
            total_kl_f64 += kl_f64 * inv_g;
            accumulate_slot_loads(&mut moh_load_acc, &mut moh_load_cnt, &g_moh);
            accumulate_slot_loads(&mut moe_load_acc, &mut moe_load_cnt, &g_moe);
        }

        let grad_norm_t = self
            .optimizer
            .clip_grad_norm(<T as FloatElement>::from_f64(self.config.grad_clip))
            .map_err(|e| e.to_string())?;
        let grad_norm = <T as NumericElement>::to_f64(grad_norm_t);

        let mut model_slots: Vec<Option<&mut Var<T, B>>> =
            model.trainable_vars_mut().into_iter().map(Some).collect();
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
        finalize_slot_loads(&mut moh_load_acc, &moh_load_cnt);
        finalize_slot_loads(&mut moe_load_acc, &moe_load_cnt);
        model.update_load_balance_biases(&moh_load_acc, &moe_load_acc);
        self.step_count = next_step;

        Ok((
            GrpoStepMetrics {
                step: next_step,
                mean_reward,
                max_reward,
                pass_rate,
                mean_kl: total_kl_f64,
                mean_loops,
                policy_loss: total_loss_f64,
                grad_norm,
            },
            rollouts,
        ))
    }

    /// Compute mean completion log-probability for `token_ids` under `no_grad_guard()`.
    ///
    /// # Errors
    ///
    /// Returns an error string if `prompt_len` is invalid or forward fails.
    pub fn mean_completion_logprob(
        model: &LoopedCausalLm<T, B>,
        token_ids: &[usize],
        prompt_len: usize,
    ) -> Result<f64, String> {
        let _ng = no_grad_guard();
        let lps = Self::sequence_completion_logprobs(model, token_ids, prompt_len)?.chosen_lps;
        let mut sum = 0.0_f64;
        for v in &lps {
            let d = v.tensor.to_vec().map_err(|e| e.to_string())?;
            sum += d.first().map_or(0.0, |&x| <T as NumericElement>::to_f64(x));
        }
        Ok(sum / <f64 as FloatElement>::from_count(lps.len().max(1)))
    }
}
