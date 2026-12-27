//! KV-cached autoregressive text generation and sampling utilities.

use crate::model::CausalLm;
use coeus_autograd::no_grad_guard;
use coeus_core::{Float, FloatElement, NumericElement, Storage};
use coeus_tensor::Tensor;
use std::collections::HashSet;
use std::time::Instant;
use tyche_core::{Counter, Seed, SplitMix64 as TycheSplitMix64, UserDomain};

const LLM_SAMPLE_DOMAIN_TAG: u64 = u64::from_le_bytes(*b"culmsmp1");
type LlmSampleStream = Counter<UserDomain<LLM_SAMPLE_DOMAIN_TAG>, TycheSplitMix64>;

/// Output tokens and timing metrics produced by [`generate_with_metrics`].
#[derive(Debug, Clone)]
pub struct GenerationOutput {
    /// Newly generated token IDs (excluding the prompt).
    pub tokens: Vec<usize>,
    /// Wall-clock prompt prefill duration (including first-token sampling) in milliseconds.
    pub prefill_ms: f64,
    /// Number of incremental single-token decode steps executed.
    pub decode_tokens: usize,
    /// Wall-clock incremental decode duration in milliseconds.
    pub decode_ms: f64,
    /// Pure incremental decode throughput in tokens per second (`0.0` when `decode_ms == 0`).
    pub tok_per_sec: f64,
}

#[inline]
pub(crate) fn copy_logits_to_f32<T: NumericElement + 'static>(src: &[T], dst: &mut [f32]) {
    let n = dst.len().min(src.len());
    if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f32>() {
        // SAFETY: guarded by exact `TypeId` equality between `T` and `f32`.
        let src_f32 = unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<f32>(), n) };
        dst[..n].copy_from_slice(src_f32);
    } else if std::any::TypeId::of::<T>() == std::any::TypeId::of::<eunomia::F16>() {
        // SAFETY: guarded by exact `TypeId` equality between `T` and `eunomia::F16`.
        let src_f16 = unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<eunomia::F16>(), n) };
        eunomia::F16::widen_slice(src_f16, &mut dst[..n]);
    } else {
        for (d, &s) in dst[..n].iter_mut().zip(&src[..n]) {
            *d = <T as NumericElement>::to_f64(s) as f32;
        }
    }
}

/// Sampling parameters for autoregressive decoding.
#[derive(Debug, Clone)]
pub struct GenerationConfig {
    /// Maximum number of new tokens to generate.
    pub max_new_tokens: usize,
    /// Softmax temperature (`0.0` selects greedy argmax).
    pub temperature: f64,
    /// Optional top-K truncation (`0` disables).
    pub top_k: usize,
    /// Optional nucleus (top-p) truncation in `[0.0, 1.0]` (`0.0` or `1.0` disables).
    pub top_p: f64,
    /// Optional min-p filter relative to the top token probability (`0.0` disables).
    pub min_p: f64,
    /// Repetition penalty (`1.0` disables).
    pub repetition_penalty: f64,
    /// Deterministic PRNG seed for sampling.
    pub seed: u64,
    /// Token IDs that halt generation immediately when sampled.
    pub stop_token_ids: Vec<usize>,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 128,
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            min_p: 0.05,
            repetition_penalty: 1.05,
            seed: 42,
            stop_token_ids: Vec::new(),
        }
    }
}

/// Counter-addressed PRNG cursor backed by Tyche's domain-separated
/// [`TycheSplitMix64`] stream.
pub(crate) struct SplitMix64 {
    seed: Seed,
    index: u64,
    draw: u64,
}

impl SplitMix64 {
    #[inline]
    pub(crate) const fn new(seed: u64) -> Self {
        Self::with_index(seed, 0)
    }

    #[inline]
    pub(crate) const fn with_index(seed: u64, index: u64) -> Self {
        Self {
            seed: Seed::new(seed),
            index,
            draw: 0,
        }
    }

    #[inline]
    pub(crate) fn next_f64(&mut self) -> f64 {
        let draw = self.draw;
        self.draw = draw.wrapping_add(1);
        LlmSampleStream::unit::<f64>(self.seed, self.index, draw)
    }
}

pub(crate) fn validate_generation_config(cfg: &GenerationConfig) -> Result<(), String> {
    if !cfg.repetition_penalty.is_finite() || cfg.repetition_penalty <= 0.0 {
        return Err(format!(
            "repetition_penalty must be finite and > 0, got {}",
            cfg.repetition_penalty
        ));
    }
    if !cfg.temperature.is_finite() || cfg.temperature < 0.0 {
        return Err(format!(
            "temperature must be finite and >= 0, got {}",
            cfg.temperature
        ));
    }
    if !cfg.min_p.is_finite() || !(0.0..=1.0).contains(&cfg.min_p) {
        return Err(format!(
            "min_p must be finite and in [0.0, 1.0], got {}",
            cfg.min_p
        ));
    }
    if !cfg.top_p.is_finite() || !(0.0..=1.0).contains(&cfg.top_p) {
        return Err(format!(
            "top_p must be finite and in [0.0, 1.0], got {}",
            cfg.top_p
        ));
    }
    Ok(())
}

/// Execute `f` inside `backend.with_batch(...)`, preserving both closure and
/// flush errors if both fail. Note that `with_batch` flushes the outermost
/// batch on exit even after `f` returns an error.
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

enum StepOutput<T: coeus_core::Scalar, B: coeus_core::ComputeBackend> {
    Argmax(B::DeviceBuffer<u32>),
    Logits(Tensor<T, B>),
}

fn format_err_chain(err: &dyn std::error::Error) -> String {
    let mut msg = err.to_string();
    let mut cur = err.source();
    while let Some(src) = cur {
        msg.push_str(": ");
        msg.push_str(&src.to_string());
        cur = src.source();
    }
    msg
}

fn maybe_dispatch_gpu_greedy_rows<T, B>(
    logits: Tensor<T, B>,
    rows: usize,
    vocab_size: usize,
    backend: &B,
) -> Result<StepOutput<T, B>, String>
where
    T: coeus_core::Scalar,
    B: coeus_ops::ReductionOps<T>,
{
    if rows > 0
        && vocab_size > 0
        && logits.is_contiguous()
        && logits.layout().offset() == 0
        && logits.numel() == rows * vocab_size
        && logits.storage().len() == rows * vocab_size
    {
        if let Some(res) = backend.try_argmax_last_dim_u32(logits.storage(), rows, vocab_size) {
            return Ok(StepOutput::Argmax(res.map_err(|e| e.to_string())?));
        }
    }
    Ok(StepOutput::Logits(logits))
}

fn maybe_dispatch_gpu_greedy<T, B>(
    logits: Tensor<T, B>,
    vocab_size: usize,
    use_gpu_greedy: bool,
    backend: &B,
) -> Result<StepOutput<T, B>, String>
where
    T: coeus_core::Scalar,
    B: coeus_ops::ReductionOps<T>,
{
    // GPU greedy fast-path returns the lowest-index max (matching
    // `hephaestus_core::ArgReduceOps` tie-break semantics) and downloads only
    // 4 bytes (`u32`) instead of the full `[vocab_size]` logit vector. Unlike
    // the CPU path it does not inspect non-winning logits for NaN/+Inf.
    // Falls back cleanly to CPU only when `try_argmax_last_dim_u32` returns `None`.
    if use_gpu_greedy
        && vocab_size > 0
        && logits.is_contiguous()
        && logits.layout().offset() == 0
        && logits.numel() == vocab_size
        && logits.storage().len() == vocab_size
    {
        if let Some(res) = backend.try_argmax_last_dim_u32(logits.storage(), 1, vocab_size) {
            return Ok(StepOutput::Argmax(res.map_err(|e| e.to_string())?));
        }
    }
    Ok(StepOutput::Logits(logits))
}

pub(crate) fn sample_next_token_f32(
    logits: &mut [f32],
    seen_tokens: &HashSet<usize>,
    cfg: &GenerationConfig,
    rng: &mut SplitMix64,
    candidates: &mut Vec<(usize, f32)>,
) -> Result<usize, String> {
    validate_generation_config(cfg)?;

    if (cfg.repetition_penalty - 1.0).abs() > 1e-9 {
        let penalty = cfg.repetition_penalty as f32;
        for &tok in seen_tokens {
            if let Some(v) = logits.get_mut(tok) {
                if v.is_finite() {
                    if *v > 0.0 {
                        *v /= penalty;
                    } else {
                        *v *= penalty;
                    }
                }
            }
        }
    }

    let mut max_val = f32::NEG_INFINITY;
    let mut max_idx = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_nan() || v == f32::INFINITY {
            return Err(format!("non-finite logit at token index {i}: {v}"));
        }
        if v > max_val {
            max_val = v;
            max_idx = i;
        }
    }
    if !max_val.is_finite() {
        return Err("all logits are non-finite".to_owned());
    }
    if cfg.temperature <= 1e-6 {
        return Ok(max_idx);
    }

    // Filter in logit space (`max + T * ln(min_p)`) before exp() or sorting.
    let min_p_thresh = if cfg.min_p >= 1.0 {
        max_val
    } else if cfg.min_p > 0.0 {
        max_val + (cfg.temperature * cfg.min_p.ln()) as f32
    } else {
        f32::NEG_INFINITY
    };

    candidates.clear();
    for (i, &v) in logits.iter().enumerate() {
        if v.is_finite() && v >= min_p_thresh {
            candidates.push((i, v));
        }
    }
    if candidates.is_empty() {
        candidates.push((max_idx, max_val));
    }

    if cfg.top_k > 0 && cfg.top_k < candidates.len() {
        candidates.select_nth_unstable_by(cfg.top_k - 1, |a, b| b.1.total_cmp(&a.1));
        candidates.truncate(cfg.top_k);
    }
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1));

    let inv_t = 1.0 / (cfg.temperature as f32);
    let mut probs: Vec<(usize, f64)> = Vec::with_capacity(candidates.len());
    let mut sum = 0.0_f64;
    for &(id, logit) in candidates.iter() {
        let p = f64::from(((logit - max_val) * inv_t).exp());
        sum += p;
        probs.push((id, p));
    }
    if !sum.is_finite() || sum <= 0.0 {
        return Err("softmax normalization produced non-positive or non-finite sum".to_owned());
    }
    let inv_sum = 1.0 / sum;
    for (_, p) in &mut probs {
        *p *= inv_sum;
    }

    if cfg.top_p > 0.0 && cfg.top_p < 1.0 {
        let mut cum = 0.0;
        let mut keep = 0;
        for (_, p) in &probs {
            cum += *p;
            keep += 1;
            if cum >= cfg.top_p {
                break;
            }
        }
        probs.truncate(keep.max(1));
    }

    let filtered_sum: f64 = probs.iter().map(|(_, p)| p).sum();
    let u = rng.next_f64() * filtered_sum;
    let mut acc = 0.0;
    for &(id, p) in &probs {
        acc += p;
        if u <= acc {
            return Ok(id);
        }
    }
    probs
        .last()
        .map(|(id, _)| *id)
        .ok_or_else(|| "no valid tokens remained after sampling filters".to_owned())
}

/// Generate token IDs autoregressively from `prompt_ids` using KV caching.
///
/// Returns only the newly generated tokens (excluding `prompt_ids`).
///
/// # Errors
///
/// Returns an error string if `prompt_ids` is empty or model forward fails.
pub fn generate<T, B>(
    model: &CausalLm<T, B>,
    prompt_ids: &[usize],
    cfg: &GenerationConfig,
) -> Result<Vec<usize>, String>
where
    T: Float + FloatElement + coeus_cpu::RealScalar + 'static,
    B: coeus_nn::SdpAttentionDispatch<T>
        + coeus_ops::RotateHalfOps<T>
        + coeus_ops::CatOps<T>
        + coeus_ops::EmbeddingOps<T>
        + coeus_ops::BatchControlOps
        + Default
        + 'static,
{
    generate_with_metrics(model, prompt_ids, cfg).map(|o| o.tokens)
}

/// Generate token IDs autoregressively from `prompt_ids` using KV caching,
/// returning both the generated tokens and prefill/decode timing metrics.
///
/// # Errors
///
/// Returns an error string if `prompt_ids` is empty or model forward fails.
pub fn generate_with_metrics<T, B>(
    model: &CausalLm<T, B>,
    prompt_ids: &[usize],
    cfg: &GenerationConfig,
) -> Result<GenerationOutput, String>
where
    T: Float + FloatElement + coeus_cpu::RealScalar + 'static,
    B: coeus_nn::SdpAttentionDispatch<T>
        + coeus_ops::RotateHalfOps<T>
        + coeus_ops::CatOps<T>
        + coeus_ops::EmbeddingOps<T>
        + coeus_ops::BatchControlOps
        + Default
        + 'static,
{
    if prompt_ids.is_empty() {
        return Err("prompt_ids must be non-empty".to_owned());
    }
    if prompt_ids.len() > model.config.max_position_embeddings {
        return Err(format!(
            "prompt length {} exceeds max_position_embeddings {}",
            prompt_ids.len(),
            model.config.max_position_embeddings
        ));
    }
    validate_generation_config(cfg)?;
    if cfg.max_new_tokens == 0 {
        return Ok(GenerationOutput {
            tokens: Vec::new(),
            prefill_ms: 0.0,
            decode_tokens: 0,
            decode_ms: 0.0,
            tok_per_sec: 0.0,
        });
    }
    let is_stop = |tok: usize| -> bool {
        cfg.stop_token_ids.contains(&tok)
            || model.config.eos_token_id == Some(tok)
            || model.config.eos_token_ids.contains(&tok)
    };
    let use_gpu_greedy = cfg.temperature <= 1e-6 && (cfg.repetition_penalty - 1.0).abs() <= 1e-9;
    let _guard = no_grad_guard();
    let backend = B::default();
    let mut caches = model.new_kv_caches();
    let mut rng = SplitMix64::new(cfg.seed);
    let mut seen_tokens: HashSet<usize> = prompt_ids.iter().copied().collect();
    let mut generated = Vec::with_capacity(cfg.max_new_tokens);
    let v = model.config.vocab_size;
    let mut logit_buf = if use_gpu_greedy {
        Vec::new()
    } else {
        vec![0.0_f32; v]
    };
    let mut candidates: Vec<(usize, f32)> = Vec::new();

    // Validate prompt token IDs on the host against both `config.vocab_size`
    // and the actual embedding table row count so prefill can use
    // zero-readback `gather_into_unchecked` safely.
    let embed_rows = model.embed_tokens.weight.tensor.shape()[0];
    let token_limit = v.min(embed_rows);
    let prompt_u32: Vec<u32> = prompt_ids
        .iter()
        .map(|&id| {
            if id >= token_limit {
                return Err(format!(
                    "prompt token id {id} >= embedding/vocab limit {token_limit}"
                ));
            }
            u32::try_from(id).map_err(|_| format!("token id {id} overflows u32"))
        })
        .collect::<Result<_, _>>()?;

    let resolve_next_token = |step: StepOutput<T, B>,
                              seen: &HashSet<usize>,
                              logit_buf: &mut Vec<f32>,
                              rng: &mut SplitMix64,
                              candidates: &mut Vec<(usize, f32)>|
     -> Result<usize, String> {
        match step {
            StepOutput::Argmax(idx_buf) => {
                let mut out = [0_u32; 1];
                backend
                    .copy_to_host(&idx_buf, &mut out)
                    .map_err(|e| e.to_string())?;
                let tok = out[0] as usize;
                if tok >= v {
                    return Err(format!(
                        "GPU argmax returned out-of-range token id {tok} >= vocab_size {v}"
                    ));
                }
                Ok(tok)
            }
            StepOutput::Logits(logits) => {
                if logit_buf.len() != v {
                    logit_buf.resize(v, 0.0);
                }
                let host_logits = logits.host_cow_on(&backend).map_err(|e| e.to_string())?;
                let slice = host_logits.get(..v).ok_or_else(|| {
                    format!(
                        "logits buffer length {} smaller than vocab_size {v}",
                        host_logits.len()
                    )
                })?;
                copy_logits_to_f32(slice, logit_buf);
                sample_next_token_f32(logit_buf, seen, cfg, rng, candidates)
            }
        }
    };

    // Prefill full prompt, projecting only the final token's hidden state.
    let prefill_start = Instant::now();
    let prompt_tensor = Tensor::from_slice_on([1, prompt_u32.len()], &prompt_u32, &backend)
        .map_err(|e| e.to_string())?;
    let last_pos = prompt_ids.len() - 1;
    let d = model.config.hidden_size;
    let prefill_step = run_in_batch(&backend, || {
        let hidden_var = model
            .forward_hidden_u32_unchecked(&prompt_tensor, 0, Some(&mut caches))
            .map_err(|e| format_err_chain(&e))?;
        let last_hidden_slice =
            hidden_var
                .tensor
                .slice(&[(0, 1), (last_pos, prompt_ids.len()), (0, d)]);
        let last_hidden =
            coeus_autograd::Var::new(last_hidden_slice, false).map_err(|e| e.to_string())?;
        let logits_var = model
            .project_lm_head(&last_hidden)
            .map_err(|e| e.to_string())?;
        maybe_dispatch_gpu_greedy(logits_var.tensor, v, use_gpu_greedy, &backend)
    })?;
    let mut next_tok = resolve_next_token(
        prefill_step,
        &seen_tokens,
        &mut logit_buf,
        &mut rng,
        &mut candidates,
    )?;
    let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1e3;
    if is_stop(next_tok) {
        return Ok(GenerationOutput {
            tokens: generated,
            prefill_ms,
            decode_tokens: 0,
            decode_ms: 0.0,
            tok_per_sec: 0.0,
        });
    }
    generated.push(next_tok);
    seen_tokens.insert(next_tok);

    // Incremental decode loop using zero-copy 1-token embedding slice and
    // deferred command-encoder batching per step (flushing before readback).
    let decode_start = Instant::now();
    let mut decode_tokens = 0usize;
    for _ in 1..cfg.max_new_tokens {
        let pos = caches[0].total_seen();
        if !caches[0].is_cache_relative_rope() && pos >= model.config.max_position_embeddings {
            break;
        }
        let step_out = run_in_batch(&backend, || {
            let step_logits = model
                .forward_logits_single_token(next_tok, pos, Some(&mut caches))
                .map_err(|e| format_err_chain(&e))?;
            maybe_dispatch_gpu_greedy(step_logits.tensor, v, use_gpu_greedy, &backend)
        })?;
        next_tok = resolve_next_token(
            step_out,
            &seen_tokens,
            &mut logit_buf,
            &mut rng,
            &mut candidates,
        )?;
        decode_tokens += 1;
        if is_stop(next_tok) {
            break;
        }
        generated.push(next_tok);
        seen_tokens.insert(next_tok);
    }
    let decode_ms = decode_start.elapsed().as_secs_f64() * 1e3;
    let tok_per_sec = if decode_tokens > 0 && decode_ms > 0.0 {
        (decode_tokens as f64) / (decode_ms * 1e-3)
    } else {
        0.0
    };

    Ok(GenerationOutput {
        tokens: generated,
        prefill_ms,
        decode_tokens,
        decode_ms,
        tok_per_sec,
    })
}

/// Configuration for lossless speculative decoding ([`generate_speculative_with_metrics`]).
#[derive(Debug, Clone)]
pub struct SpeculativeConfig {
    /// Number of candidate draft tokens to propose per target verification step (`>= 1`).
    pub draft_tokens: usize,
    /// Trailing n-gram size for zero-model prompt-lookup self-drafting when no
    /// external draft model is supplied.
    pub ngram_size: usize,
}

impl Default for SpeculativeConfig {
    fn default() -> Self {
        Self {
            draft_tokens: 4,
            ngram_size: 3,
        }
    }
}

/// Output tokens, timing metrics, and draft acceptance statistics from
/// [`generate_speculative_with_metrics`].
#[derive(Debug, Clone)]
pub struct SpeculativeGenerationOutput {
    /// Core generation tokens and prefill/decode timing metrics.
    pub generation: GenerationOutput,
    /// Total number of speculative draft tokens proposed.
    pub draft_proposed: usize,
    /// Total number of speculative draft tokens accepted by the target model.
    pub draft_accepted: usize,
    /// Number of target verification forward passes executed during decode.
    pub verify_steps: usize,
    /// Fraction of proposed draft tokens accepted (`0.0` when none were proposed).
    pub acceptance_rate: f64,
}

/// Zero-cost prompt-lookup / n-gram self-drafter: searches `history` backwards for
/// the most recent match of its trailing `n`-gram and proposes up to `max_draft`
/// following tokens.
#[must_use]
pub fn prompt_lookup_draft(history: &[usize], ngram_size: usize, max_draft: usize) -> Vec<usize> {
    if max_draft == 0 || ngram_size == 0 || history.len() <= ngram_size {
        return Vec::new();
    }
    let min_n = ngram_size.min(2);
    for n in (min_n..=ngram_size).rev() {
        if history.len() <= n {
            continue;
        }
        let needle = &history[history.len() - n..];
        let search_limit = history.len() - n;
        for start in (0..search_limit).rev() {
            if &history[start..start + n] == needle {
                let draft_start = start + n;
                let draft_end = (draft_start + max_draft).min(history.len());
                if draft_end > draft_start {
                    return history[draft_start..draft_end].to_vec();
                }
            }
        }
    }
    Vec::new()
}

/// Lossless speculative decoding with KV-cache rollback.
///
/// Supports either an external smaller `draft_model` (`Some(dm)`) or zero-cost
/// prompt-lookup / n-gram self-drafting (`None`). Verifies `[last_tok, d_0, ..., d_{k-1}]`
/// in a single batched target forward pass and truncates the KV cache cleanly on
/// rejection. Under greedy decoding (`temperature <= 1e-6`, `repetition_penalty == 1.0`),
/// produces token-for-token identical output to [`generate_with_metrics`].
///
/// # Errors
///
/// Returns an error string on invalid arguments, forward failure, or KV rollback error.
pub fn generate_speculative_with_metrics<T, B>(
    model: &CausalLm<T, B>,
    draft_model: Option<&CausalLm<T, B>>,
    prompt_ids: &[usize],
    cfg: &GenerationConfig,
    spec_cfg: &SpeculativeConfig,
) -> Result<SpeculativeGenerationOutput, String>
where
    T: Float + FloatElement + coeus_cpu::RealScalar + 'static,
    B: coeus_nn::SdpAttentionDispatch<T>
        + coeus_ops::RotateHalfOps<T>
        + coeus_ops::CatOps<T>
        + coeus_ops::EmbeddingOps<T>
        + coeus_ops::BatchControlOps
        + Default
        + 'static,
{
    if prompt_ids.is_empty() {
        return Err("prompt_ids must be non-empty".to_owned());
    }
    if prompt_ids.len() > model.config.max_position_embeddings {
        return Err(format!(
            "prompt length {} exceeds max_position_embeddings {}",
            prompt_ids.len(),
            model.config.max_position_embeddings
        ));
    }
    if let Some(dm) = draft_model {
        if dm.config.vocab_size != model.config.vocab_size {
            return Err(format!(
                "draft model vocab_size ({}) must match target model vocab_size ({})",
                dm.config.vocab_size, model.config.vocab_size
            ));
        }
        if prompt_ids.len() > dm.config.max_position_embeddings {
            return Err(format!(
                "prompt length {} exceeds draft model max_position_embeddings {}",
                prompt_ids.len(),
                dm.config.max_position_embeddings
            ));
        }
    }
    validate_generation_config(cfg)?;
    if cfg.max_new_tokens == 0 {
        return Ok(SpeculativeGenerationOutput {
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
        });
    }
    // Speculative verification requires exact greedy, repetition-free sampling
    // AND a non-evicting `KvCachePolicy::Full` cache (SlidingWindow / BlockSparse
    // change eviction or block-selection boundaries when verifying `k + 1` tokens
    // in a single batch). Fall back cleanly to exact standard decoding so output
    // remains 100% token-for-token identical to `generate_with_metrics`.
    let use_gpu_greedy = cfg.temperature <= 1e-6 && (cfg.repetition_penalty - 1.0).abs() <= 1e-9;
    let target_is_full = matches!(
        model.config.kv_cache_policy(),
        coeus_nn::KvCachePolicy::Full
    );
    if !use_gpu_greedy || !target_is_full || spec_cfg.draft_tokens == 0 {
        let gen = generate_with_metrics(model, prompt_ids, cfg)?;
        let verify_steps = gen.decode_tokens;
        return Ok(SpeculativeGenerationOutput {
            generation: gen,
            draft_proposed: 0,
            draft_accepted: 0,
            verify_steps,
            acceptance_rate: 0.0,
        });
    }

    let is_stop = |tok: usize| -> bool {
        cfg.stop_token_ids.contains(&tok)
            || model.config.eos_token_id == Some(tok)
            || model.config.eos_token_ids.contains(&tok)
    };

    let _guard = no_grad_guard();
    let backend = B::default();
    let mut caches = model.new_kv_caches();
    let mut draft_caches = draft_model.map(CausalLm::new_kv_caches);
    let mut generated = Vec::with_capacity(cfg.max_new_tokens);
    let mut history: Vec<usize> = Vec::with_capacity(prompt_ids.len() + cfg.max_new_tokens);
    history.extend_from_slice(prompt_ids);

    let v = model.config.vocab_size;
    let embed_rows = model.embed_tokens.weight.tensor.shape()[0];
    let mut token_limit = v.min(embed_rows);
    if let Some(dm) = draft_model {
        token_limit = token_limit.min(dm.embed_tokens.weight.tensor.shape()[0]);
    }
    let prompt_u32: Vec<u32> = prompt_ids
        .iter()
        .map(|&id| {
            if id >= token_limit {
                return Err(format!(
                    "prompt token id {id} >= embedding/vocab limit {token_limit}"
                ));
            }
            u32::try_from(id).map_err(|_| format!("token id {id} overflows u32"))
        })
        .collect::<Result<_, _>>()?;

    let mut logit_buf = Vec::new();
    let mut resolve_batch_greedy = |step: StepOutput<T, B>,
                                    rows: usize|
     -> Result<Vec<usize>, String> {
        match step {
            StepOutput::Argmax(idx_buf) => {
                let mut host = vec![0_u32; rows];
                backend
                    .copy_to_host(&idx_buf, &mut host)
                    .map_err(|e| e.to_string())?;
                let mut out = Vec::with_capacity(rows);
                for id in host {
                    let tok = id as usize;
                    if tok >= v {
                        return Err(format!(
                            "GPU argmax returned out-of-range token id {tok} >= vocab_size {v}"
                        ));
                    }
                    out.push(tok);
                }
                Ok(out)
            }
            StepOutput::Logits(logits) => {
                let host_logits = logits.host_cow_on(&backend).map_err(|e| e.to_string())?;
                if logit_buf.len() != v {
                    logit_buf.resize(v, 0.0);
                }
                let mut out = Vec::with_capacity(rows);
                for r in 0..rows {
                    let start = r * v;
                    let slice = host_logits
                        .get(start..start + v)
                        .ok_or_else(|| format!("logits row {r} out of bounds"))?;
                    copy_logits_to_f32(slice, &mut logit_buf);
                    let mut max_val = f32::NEG_INFINITY;
                    let mut max_idx = 0usize;
                    for (i, &val) in logit_buf.iter().enumerate() {
                        if val.is_nan() || val == f32::INFINITY {
                            return Err(format!("non-finite logit at row {r} token {i}: {val}"));
                        }
                        if val > max_val {
                            max_val = val;
                            max_idx = i;
                        }
                    }
                    out.push(max_idx);
                }
                Ok(out)
            }
        }
    };

    // Prefill target (and optional draft model) on full prompt inside one batch.
    let prefill_start = Instant::now();
    let prompt_tensor = Tensor::from_slice_on([1, prompt_u32.len()], &prompt_u32, &backend)
        .map_err(|e| e.to_string())?;
    let last_pos = prompt_ids.len() - 1;
    let d = model.config.hidden_size;
    let prefill_step = run_in_batch(&backend, || {
        let hidden_var = model
            .forward_hidden_u32_unchecked(&prompt_tensor, 0, Some(&mut caches))
            .map_err(|e| format_err_chain(&e))?;
        let last_hidden_slice =
            hidden_var
                .tensor
                .slice(&[(0, 1), (last_pos, prompt_ids.len()), (0, d)]);
        let last_hidden =
            coeus_autograd::Var::new(last_hidden_slice, false).map_err(|e| e.to_string())?;
        let logits_var = model
            .project_lm_head(&last_hidden)
            .map_err(|e| e.to_string())?;
        if let (Some(dm), Some(ref mut d_caches)) = (draft_model, &mut draft_caches) {
            dm.forward_hidden_u32_unchecked(&prompt_tensor, 0, Some(d_caches))
                .map_err(|e| format_err_chain(&e))?;
        }
        maybe_dispatch_gpu_greedy_rows(logits_var.tensor, 1, v, &backend)
    })?;
    let mut next_tok = resolve_batch_greedy(prefill_step, 1)?[0];
    let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1e3;
    if is_stop(next_tok) {
        return Ok(SpeculativeGenerationOutput {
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
        });
    }
    generated.push(next_tok);
    history.push(next_tok);

    let draft_is_swa = draft_model.is_some_and(|dm| {
        matches!(
            dm.config.kv_cache_policy(),
            coeus_nn::KvCachePolicy::SlidingWindow { .. }
        )
    });

    let decode_start = Instant::now();
    let mut decode_tokens = 0usize;
    let mut draft_proposed = 0usize;
    let mut draft_accepted = 0usize;
    let mut verify_steps = 0usize;

    while generated.len() < cfg.max_new_tokens {
        let pos = caches[0].total_seen();
        if !caches[0].is_cache_relative_rope() && pos >= model.config.max_position_embeddings {
            break;
        }
        let rem = cfg.max_new_tokens - generated.len();
        let max_pos_room = if caches[0].is_cache_relative_rope() {
            spec_cfg.draft_tokens
        } else {
            model.config.max_position_embeddings.saturating_sub(pos + 1)
        };
        let k_cap = spec_cfg
            .draft_tokens
            .min(rem.saturating_sub(1))
            .min(max_pos_room);

        // Snapshot draft KV caches before speculative drafting when SlidingWindow
        // eviction could make post-rejection `truncate()` impossible.
        let pre_draft_caches = if draft_is_swa && k_cap > 0 {
            draft_caches.clone()
        } else {
            None
        };

        // Step 1: Propose up to `k_cap` draft tokens.
        let mut draft: Vec<usize> = Vec::new();
        if k_cap > 0 {
            if let (Some(dm), Some(ref mut d_caches)) = (draft_model, &mut draft_caches) {
                let mut cur_tok = next_tok;
                for _ in 0..k_cap {
                    let d_pos = d_caches[0].total_seen();
                    if !d_caches[0].is_cache_relative_rope()
                        && d_pos >= dm.config.max_position_embeddings
                    {
                        break;
                    }
                    let d_step = run_in_batch(&backend, || {
                        let l = dm
                            .forward_logits_single_token(cur_tok, d_pos, Some(d_caches))
                            .map_err(|e| format_err_chain(&e))?;
                        maybe_dispatch_gpu_greedy_rows(l.tensor, 1, v, &backend)
                    })?;
                    let pred = resolve_batch_greedy(d_step, 1)?[0];
                    if pred >= token_limit {
                        break;
                    }
                    draft.push(pred);
                    cur_tok = pred;
                    if is_stop(pred) {
                        break;
                    }
                }
            } else {
                for tok in prompt_lookup_draft(&history, spec_cfg.ngram_size, k_cap) {
                    if tok >= token_limit {
                        break;
                    }
                    draft.push(tok);
                    if is_stop(tok) {
                        break;
                    }
                }
            }
        }

        verify_steps += 1;
        if draft.is_empty() {
            let step_out = run_in_batch(&backend, || {
                let l = model
                    .forward_logits_single_token(next_tok, pos, Some(&mut caches))
                    .map_err(|e| format_err_chain(&e))?;
                maybe_dispatch_gpu_greedy_rows(l.tensor, 1, v, &backend)
            })?;
            next_tok = resolve_batch_greedy(step_out, 1)?[0];
            decode_tokens += 1;
            if is_stop(next_tok) {
                break;
            }
            generated.push(next_tok);
            history.push(next_tok);
            continue;
        }

        // Step 2: Verify `[next_tok, draft[0], ..., draft[k - 1]]` in ONE batched target pass.
        let k = draft.len();
        draft_proposed += k;
        let mut verify_u32 = Vec::with_capacity(k + 1);
        verify_u32.push(
            u32::try_from(next_tok).map_err(|_| format!("token id {next_tok} overflows u32"))?,
        );
        for &dt in &draft {
            verify_u32.push(u32::try_from(dt).map_err(|_| format!("token id {dt} overflows u32"))?);
        }
        let verify_tensor =
            Tensor::from_slice_on([1, k + 1], &verify_u32, &backend).map_err(|e| e.to_string())?;
        let verify_step = run_in_batch(&backend, || {
            let hidden = model
                .forward_hidden_u32_unchecked(&verify_tensor, pos, Some(&mut caches))
                .map_err(|e| format_err_chain(&e))?;
            let logits = model.project_lm_head(&hidden).map_err(|e| e.to_string())?;
            maybe_dispatch_gpu_greedy_rows(logits.tensor, k + 1, v, &backend)
        })?;
        let target_preds = resolve_batch_greedy(verify_step, k + 1)?;

        // Step 3: Exact lossless acceptance + KV rollback.
        let mut accepted = 0usize;
        let mut hit_stop = false;
        while accepted < k {
            let target_tok = target_preds[accepted];
            if target_tok == draft[accepted] {
                decode_tokens += 1;
                if is_stop(target_tok) {
                    accepted += 1;
                    hit_stop = true;
                    break;
                }
                generated.push(target_tok);
                history.push(target_tok);
                accepted += 1;
            } else {
                break;
            }
        }
        draft_accepted += accepted;

        if hit_stop {
            break;
        }

        let bonus = target_preds[accepted];
        // Keep `[0..pos]` + `next_tok` + `draft[0..accepted]` in KV caches.
        let keep_kv = pos + 1 + accepted;
        if keep_kv < caches[0].total_seen() {
            for c in &mut caches {
                c.truncate(keep_kv).map_err(|e| e.to_string())?;
            }
        }
        if let (Some(dm), Some(ref mut d_caches)) = (draft_model, &mut draft_caches) {
            let d_seen = d_caches[0].total_seen();
            if keep_kv < d_seen {
                let mut rolled_back = true;
                if draft_is_swa && d_caches[0].seq_len() < d_seen {
                    rolled_back = false;
                } else {
                    for c in d_caches.iter_mut() {
                        if c.truncate(keep_kv).is_err() {
                            rolled_back = false;
                            break;
                        }
                    }
                }
                if !rolled_back {
                    let mut restored = pre_draft_caches.ok_or_else(|| {
                        format!(
                            "draft KvCache::truncate failed rolling back from {d_seen} to {keep_kv}"
                        )
                    })?;
                    let accepted_u32 = &verify_u32[..=accepted];
                    let replay_tensor =
                        Tensor::from_slice_on([1, accepted_u32.len()], accepted_u32, &backend)
                            .map_err(|e| e.to_string())?;
                    run_in_batch(&backend, || {
                        dm.forward_hidden_u32_unchecked(&replay_tensor, pos, Some(&mut restored))
                            .map_err(|e| format_err_chain(&e))?;
                        Ok(())
                    })?;
                    *d_caches = restored;
                }
            } else if keep_kv == d_seen + 1 {
                if let Some(&last_draft) = draft.last() {
                    run_in_batch(&backend, || {
                        dm.forward_hidden_single_token(last_draft, d_seen, Some(d_caches))
                            .map_err(|e| format_err_chain(&e))?;
                        Ok(())
                    })?;
                }
            }
        }

        if generated.len() < cfg.max_new_tokens {
            decode_tokens += 1;
            if is_stop(bonus) {
                break;
            }
            generated.push(bonus);
            history.push(bonus);
            next_tok = bonus;
        }
    }

    let decode_ms = decode_start.elapsed().as_secs_f64() * 1e3;
    let tok_per_sec = if decode_tokens > 0 && decode_ms > 0.0 {
        (decode_tokens as f64) / (decode_ms * 1e-3)
    } else {
        0.0
    };
    let acceptance_rate = if draft_proposed > 0 {
        (draft_accepted as f64) / (draft_proposed as f64)
    } else {
        0.0
    };

    Ok(SpeculativeGenerationOutput {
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
    })
}
