//! Automated domain perplexity benchmark and regression-gated adapter promotion.

use crate::continual::schema::{ConversationRecord, DomainTag};
use crate::distill::IGNORE_INDEX;
use crate::model::CausalLm;
use crate::tokenizer::{ChatTemplate, Tokenizer};
use coeus_autograd::{masked_cross_entropy_loss, no_grad_guard};
use coeus_core::{FloatElement, NumericElement};
use coeus_tensor::Tensor;
use std::collections::BTreeMap;

/// Pinned evaluation suite partitioned by [`DomainTag`].
#[derive(Debug, Clone, Default)]
pub struct BenchmarkSuite {
    /// Held-out evaluation conversations per domain.
    pub domain_sets: BTreeMap<DomainTag, Vec<ConversationRecord>>,
}

/// Evaluation metrics returned for a model snapshot across a [`BenchmarkSuite`].
#[derive(Debug, Clone, Default)]
pub struct EvalResult {
    /// Assistant-token mean negative log-likelihood per domain.
    pub domain_nll: BTreeMap<DomainTag, f64>,
    /// Perplexity `exp(NLL)` per domain.
    pub domain_ppl: BTreeMap<DomainTag, f64>,
    /// Unweighted mean NLL across all evaluated domains.
    pub mean_nll: f64,
}

/// Promotion decision comparing a candidate adapter against the active baseline.
#[derive(Debug, Clone, PartialEq)]
pub enum PromotionDecision {
    /// Candidate satisfies all anti-regression gates and improves target domains.
    Promote {
        /// Change in mean NLL (`candidate - baseline`, negative is better).
        mean_nll_delta: f64,
    },
    /// Candidate regressed on at least one anchor domain or failed to improve.
    Reject {
        /// Specific gate failure reasons.
        reasons: Vec<String>,
    },
}

/// Gate policy controlling whether a newly distilled adapter replaces the active model.
#[derive(Debug, Clone)]
pub struct PromotionGate {
    /// Maximum allowed NLL increase (regression) on any anchor domain.
    pub max_anchor_nll_regression: f64,
    /// Minimum required mean NLL improvement (`baseline - candidate >= min_improvement`).
    pub min_mean_improvement: f64,
}

impl Default for PromotionGate {
    fn default() -> Self {
        Self {
            max_anchor_nll_regression: 0.05,
            min_mean_improvement: 0.0,
        }
    }
}

impl PromotionGate {
    /// Evaluate whether `candidate` passes anti-forgetting gates against `baseline`.
    #[must_use]
    pub fn evaluate(&self, baseline: &EvalResult, candidate: &EvalResult) -> PromotionDecision {
        let mut reasons = Vec::new();
        if baseline.domain_nll.is_empty() {
            reasons.push("baseline evaluation has no domain metrics".to_owned());
        }
        if !self.max_anchor_nll_regression.is_finite() || self.max_anchor_nll_regression < 0.0 {
            reasons.push(format!(
                "invalid max_anchor_nll_regression threshold: {}",
                self.max_anchor_nll_regression
            ));
        }
        if !self.min_mean_improvement.is_finite() {
            reasons.push(format!(
                "invalid min_mean_improvement threshold: {}",
                self.min_mean_improvement
            ));
        }
        if !baseline.mean_nll.is_finite() || !candidate.mean_nll.is_finite() {
            reasons.push(format!(
                "non-finite mean NLL (baseline={}, candidate={})",
                baseline.mean_nll, candidate.mean_nll
            ));
        }
        for (&domain, &base_nll) in &baseline.domain_nll {
            if !base_nll.is_finite() {
                reasons.push(format!(
                    "non-finite baseline NLL for {domain:?}: {base_nll}"
                ));
                continue;
            }
            if let Some(&cand_nll) = candidate.domain_nll.get(&domain) {
                if !cand_nll.is_finite() {
                    reasons.push(format!(
                        "non-finite candidate NLL for {domain:?}: {cand_nll}"
                    ));
                    continue;
                }
                let regression = cand_nll - base_nll;
                if !regression.is_finite() || regression > self.max_anchor_nll_regression {
                    reasons.push(format!(
                        "{domain:?} regressed by +{regression:.4} NLL (limit +{:.4})",
                        self.max_anchor_nll_regression
                    ));
                }
            } else {
                reasons.push(format!("missing candidate metric for {domain:?}"));
            }
        }
        let improvement = baseline.mean_nll - candidate.mean_nll;
        if !improvement.is_finite() || improvement < self.min_mean_improvement {
            reasons.push(format!(
                "mean NLL improvement {improvement:.4} below required {:.4}",
                self.min_mean_improvement
            ));
        }

        if reasons.is_empty() {
            PromotionDecision::Promote {
                mean_nll_delta: candidate.mean_nll - baseline.mean_nll,
            }
        } else {
            PromotionDecision::Reject { reasons }
        }
    }
}

/// Compute assistant-token NLL and perplexity for a slice of conversations,
/// using `model.config.max_position_embeddings` and a default LM-head chunk
/// size of `128` tokens.
///
/// # Errors
///
/// Returns an error string if model forward or loss evaluation fails.
pub fn compute_dataset_perplexity<T, B>(
    model: &CausalLm<T, B>,
    records: &[ConversationRecord],
    tokenizer: &dyn Tokenizer,
    template: ChatTemplate,
) -> Result<(f64, f64), String>
where
    T: coeus_ops::AttentionScalar + FloatElement + coeus_cpu::RealScalar + 'static,
    B: coeus_ops::BackendOps<T>
        + coeus_nn::SdpAttentionDispatch<T>
        + coeus_ops::AttentionOps<T>
        + coeus_ops::RotateHalfOps<T>
        + coeus_ops::RandomInitOps<T>
        + coeus_ops::CatOps<T>
        + coeus_ops::EmbeddingOps<T>
        + coeus_ops::BatchControlOps
        + Default
        + 'static,
{
    compute_dataset_perplexity_with_limits(
        model,
        records,
        tokenizer,
        template,
        model.config.max_position_embeddings,
        128,
    )
}

/// Compute assistant-token NLL and perplexity for a slice of conversations with
/// explicit sequence-length and LM-head chunk-size limits.
///
/// # Errors
///
/// Returns an error string if model forward or loss evaluation fails.
pub fn compute_dataset_perplexity_with_limits<T, B>(
    model: &CausalLm<T, B>,
    records: &[ConversationRecord],
    tokenizer: &dyn Tokenizer,
    template: ChatTemplate,
    max_seq_len: usize,
    chunk_tokens: usize,
) -> Result<(f64, f64), String>
where
    T: coeus_ops::AttentionScalar + FloatElement + coeus_cpu::RealScalar + 'static,
    B: coeus_ops::BackendOps<T>
        + coeus_nn::SdpAttentionDispatch<T>
        + coeus_ops::AttentionOps<T>
        + coeus_ops::RotateHalfOps<T>
        + coeus_ops::RandomInitOps<T>
        + coeus_ops::CatOps<T>
        + coeus_ops::EmbeddingOps<T>
        + coeus_ops::BatchControlOps
        + Default
        + 'static,
{
    let _guard = no_grad_guard();
    let backend = B::default();
    let mut total_nll = 0.0_f64;
    let mut total_tokens = 0usize;
    let seq_cap = max_seq_len.max(1).min(model.config.max_position_embeddings);
    let chunk_size = chunk_tokens.max(1);
    let vocab_limit = model
        .config
        .vocab_size
        .min(model.embed_tokens.weight.tensor.shape()[0]);

    for rec in records {
        let enc = template.encode_conversation(&rec.turns, tokenizer);
        if enc.input_ids.is_empty() {
            continue;
        }
        let take = enc.input_ids.len().min(seq_cap);
        let active = enc.assistant_mask[..take].iter().filter(|&&m| m).count();
        if active == 0 {
            continue;
        }
        let ids_u32: Vec<u32> = enc.input_ids[..take]
            .iter()
            .map(|&id| {
                if id >= vocab_limit {
                    return Err(format!("token id {id} exceeds vocab limit {vocab_limit}"));
                }
                u32::try_from(id).map_err(|_| format!("token id {id} overflows u32"))
            })
            .collect::<Result<_, _>>()?;
        let inp =
            Tensor::from_slice_on([1, take], &ids_u32, &backend).map_err(|e| e.to_string())?;
        let mut inner_err: Option<String> = None;
        let batch_res = backend.with_batch(|_| {
            let res = (|| -> Result<Option<(f64, usize)>, String> {
                let hidden = model
                    .forward_hidden_u32_unchecked(&inp, 0, None)
                    .map_err(|e| e.to_string())?;
                let d = model.config.hidden_size;
                let hidden_flat = hidden.tensor.reshape([take, d]);
                let mut example_nll_dev: Option<Tensor<T, B>> = None;
                let mut cached_active: Option<(usize, Tensor<T, B>)> = None;
                let mut example_tokens = 0usize;
                let mut start = 0usize;
                while start < take {
                    let end = (start + chunk_size).min(take);
                    let chunk_active = enc.assistant_mask[start..end]
                        .iter()
                        .filter(|&&m| m)
                        .count();
                    if chunk_active == 0 {
                        start = end;
                        continue;
                    }
                    let h_slice = hidden_flat.slice(&[(start, end), (0, d)]);
                    let h_var =
                        coeus_autograd::Var::new(h_slice, false).map_err(|e| e.to_string())?;
                    let logits_2d = model.project_lm_head(&h_var).map_err(|e| e.to_string())?;
                    let targets: Vec<usize> = enc.target_ids[start..end]
                        .iter()
                        .zip(enc.assistant_mask[start..end].iter())
                        .map(|(&t, &m)| if m { t } else { IGNORE_INDEX })
                        .collect();
                    let loss = masked_cross_entropy_loss(&logits_2d, &targets, IGNORE_INDEX)
                        .map_err(|e| e.to_string())?;
                    let active_t = match cached_active {
                        Some((a, ref t)) if a == chunk_active => t.clone(),
                        _ => {
                            let t = Tensor::full_on(
                                [1],
                                <T as FloatElement>::from_f64(<f64 as FloatElement>::from_count(
                                    chunk_active,
                                )),
                                &backend,
                            )
                            .map_err(|e| e.to_string())?;
                            cached_active = Some((chunk_active, t.clone()));
                            t
                        }
                    };
                    let weighted = coeus_ops::mul(&loss.tensor, &active_t, &backend)
                        .map_err(|e| e.to_string())?;
                    example_nll_dev = Some(match example_nll_dev {
                        Some(acc) => {
                            coeus_ops::add(&acc, &weighted, &backend).map_err(|e| e.to_string())?
                        }
                        None => weighted,
                    });
                    example_tokens += chunk_active;
                    start = end;
                }
                if let Some(ref nll_dev) = example_nll_dev {
                    let mut scalar = [T::ZERO; 1];
                    backend
                        .copy_to_host(nll_dev.storage(), &mut scalar)
                        .map_err(|e| e.to_string())?;
                    Ok(Some((
                        <T as NumericElement>::to_f64(scalar[0]),
                        example_tokens,
                    )))
                } else {
                    Ok(None)
                }
            })();
            match res {
                Ok(v) => Ok(Some(v)),
                Err(e) => {
                    inner_err = Some(e);
                    Ok(None)
                }
            }
        });
        let sample_stats = match (inner_err, batch_res) {
            (Some(err), Ok(_)) => return Err(err),
            (Some(err), Err(flush_err)) => {
                return Err(format!("{err} (batch flush also failed: {flush_err})"))
            }
            (None, Err(flush_err)) => return Err(flush_err.to_string()),
            (None, Ok(Some(v))) => v,
            (None, Ok(None)) => {
                return Err("deferred batch exited without result or error".to_owned())
            }
        };
        if let Some((nll, toks)) = sample_stats {
            total_nll += nll;
            total_tokens += toks;
        }
    }

    if total_tokens == 0 {
        return Err("dataset contained zero active assistant tokens to evaluate".to_owned());
    }
    let mean_nll = total_nll / <f64 as FloatElement>::from_count(total_tokens);
    let ppl = if mean_nll.is_finite() {
        mean_nll.min(700.0).exp()
    } else {
        f64::INFINITY
    };
    Ok((mean_nll, ppl))
}

impl BenchmarkSuite {
    /// Evaluate `model` across every domain bucket in this suite using
    /// `model.config.max_position_embeddings` and a default LM-head chunk size
    /// of `128` tokens.
    ///
    /// # Errors
    ///
    /// Returns an error string if evaluation fails on any domain.
    pub fn evaluate_model<T, B>(
        &self,
        model: &CausalLm<T, B>,
        tokenizer: &dyn Tokenizer,
        template: ChatTemplate,
    ) -> Result<EvalResult, String>
    where
        T: coeus_ops::AttentionScalar + FloatElement + coeus_cpu::RealScalar + 'static,
        B: coeus_ops::BackendOps<T>
            + coeus_ops::AttentionOps<T>
            + coeus_ops::RotateHalfOps<T>
            + coeus_ops::RandomInitOps<T>
            + coeus_ops::CatOps<T>
            + coeus_ops::EmbeddingOps<T>
            + coeus_ops::BatchControlOps
            + coeus_nn::SdpAttentionDispatch<T>
            + Default
            + 'static,
    {
        self.evaluate_model_with_limits(
            model,
            tokenizer,
            template,
            model.config.max_position_embeddings,
            128,
        )
    }

    /// Evaluate `model` across every domain bucket in this suite with explicit
    /// sequence-length and LM-head chunk-size limits.
    ///
    /// # Errors
    ///
    /// Returns an error string if evaluation fails on any domain.
    pub fn evaluate_model_with_limits<T, B>(
        &self,
        model: &CausalLm<T, B>,
        tokenizer: &dyn Tokenizer,
        template: ChatTemplate,
        max_seq_len: usize,
        chunk_tokens: usize,
    ) -> Result<EvalResult, String>
    where
        T: coeus_ops::AttentionScalar + FloatElement + coeus_cpu::RealScalar + 'static,
        B: coeus_ops::BackendOps<T>
            + coeus_ops::AttentionOps<T>
            + coeus_ops::RotateHalfOps<T>
            + coeus_ops::RandomInitOps<T>
            + coeus_ops::CatOps<T>
            + coeus_ops::EmbeddingOps<T>
            + coeus_ops::BatchControlOps
            + coeus_nn::SdpAttentionDispatch<T>
            + Default
            + 'static,
    {
        let mut domain_nll = BTreeMap::new();
        let mut domain_ppl = BTreeMap::new();
        let mut sum_nll = 0.0_f64;
        let mut count = 0usize;
        for (&domain, records) in &self.domain_sets {
            if records.is_empty() {
                continue;
            }
            let (nll, ppl) = compute_dataset_perplexity_with_limits(
                model,
                records,
                tokenizer,
                template,
                max_seq_len,
                chunk_tokens,
            )?;
            domain_nll.insert(domain, nll);
            domain_ppl.insert(domain, ppl);
            sum_nll += nll;
            count += 1;
        }
        let mean_nll = if count == 0 {
            0.0
        } else {
            sum_nll / <f64 as FloatElement>::from_count(count)
        };
        Ok(EvalResult {
            domain_nll,
            domain_ppl,
            mean_nll,
        })
    }
}
