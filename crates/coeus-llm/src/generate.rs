//! KV-cached autoregressive text generation and sampling utilities.

use crate::model::CausalLm;
use coeus_autograd::no_grad_guard;
use coeus_core::{FloatElement, NumericElement};
use coeus_tensor::Tensor;
use std::collections::HashSet;
use std::time::Instant;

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
fn copy_logits_to_f32<T: NumericElement + 'static>(src: &[T], dst: &mut [f32]) {
    let n = dst.len().min(src.len());
    if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f32>() {
        // SAFETY: guarded by exact `TypeId` equality between `T` and `f32`.
        let src_f32 = unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<f32>(), n) };
        dst[..n].copy_from_slice(src_f32);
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
    /// Optional nucleus (top-p) truncation in `(0.0, 1.0]`.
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

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let bits = z ^ (z >> 31);
        // Scale to [0, 1) using top 53 bits.
        ((bits >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

fn sample_next_token_f32(
    logits: &mut [f32],
    seen_tokens: &HashSet<usize>,
    cfg: &GenerationConfig,
    rng: &mut SplitMix64,
    candidates: &mut Vec<(usize, f32)>,
) -> Result<usize, String> {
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
    T: coeus_ops::AttentionScalar + FloatElement + coeus_cpu::RealScalar + 'static,
    B: coeus_ops::BackendOps<T>
        + coeus_ops::AttentionOps<T>
        + coeus_ops::RotateHalfOps<T>
        + coeus_ops::RandomInitOps<T>
        + coeus_ops::CatOps<T>
        + coeus_ops::EmbeddingOps<T>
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
    T: coeus_ops::AttentionScalar + FloatElement + coeus_cpu::RealScalar + 'static,
    B: coeus_ops::BackendOps<T>
        + coeus_ops::AttentionOps<T>
        + coeus_ops::RotateHalfOps<T>
        + coeus_ops::RandomInitOps<T>
        + coeus_ops::CatOps<T>
        + coeus_ops::EmbeddingOps<T>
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
    let _guard = no_grad_guard();
    let backend = B::default();
    let mut caches = model.new_kv_caches();
    let mut rng = SplitMix64(cfg.seed);
    let mut seen_tokens: HashSet<usize> = prompt_ids.iter().copied().collect();
    let mut generated = Vec::with_capacity(cfg.max_new_tokens);
    let v = model.config.vocab_size;
    let mut logit_buf = vec![0.0_f32; v];
    let mut candidates: Vec<(usize, f32)> = Vec::new();

    // Prefill full prompt, projecting only the final token's hidden state.
    let prefill_start = Instant::now();
    let prompt_u32: Vec<u32> = prompt_ids
        .iter()
        .map(|&id| u32::try_from(id).map_err(|_| format!("token id {id} overflows u32")))
        .collect::<Result<_, _>>()?;
    let prompt_tensor = Tensor::from_slice_on([1, prompt_u32.len()], &prompt_u32, &backend)
        .map_err(|e| e.to_string())?;
    let hidden_var = model
        .forward_hidden_u32(&prompt_tensor, 0, Some(&mut caches))
        .map_err(|e| e.to_string())?;
    let last_pos = prompt_ids.len() - 1;
    let d = model.config.hidden_size;
    let last_hidden_slice =
        hidden_var
            .tensor
            .slice(&[(0, 1), (last_pos, prompt_ids.len()), (0, d)]);
    let last_hidden =
        coeus_autograd::Var::new(last_hidden_slice, false).map_err(|e| e.to_string())?;
    let logits_var = model
        .project_lm_head(&last_hidden)
        .map_err(|e| e.to_string())?;
    let host_logits = logits_var
        .tensor
        .host_cow_on(&backend)
        .map_err(|e| e.to_string())?;
    copy_logits_to_f32(&host_logits[..v], &mut logit_buf);

    let mut next_tok =
        sample_next_token_f32(&mut logit_buf, &seen_tokens, cfg, &mut rng, &mut candidates)?;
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

    // Incremental decode loop using zero-copy 1-token embedding slice.
    let decode_start = Instant::now();
    let mut decode_tokens = 0usize;
    for _ in 1..cfg.max_new_tokens {
        let pos = caches[0].seq_len();
        if pos >= model.config.max_position_embeddings {
            break;
        }
        let step_logits = model
            .forward_logits_single_token(next_tok, pos, Some(&mut caches))
            .map_err(|e| e.to_string())?;
        let step_host = step_logits
            .tensor
            .host_cow_on(&backend)
            .map_err(|e| e.to_string())?;
        copy_logits_to_f32(&step_host[..v], &mut logit_buf);
        next_tok =
            sample_next_token_f32(&mut logit_buf, &seen_tokens, cfg, &mut rng, &mut candidates)?;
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
