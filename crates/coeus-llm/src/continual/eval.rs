//! Automated domain perplexity benchmark and regression-gated adapter promotion.

use crate::continual::schema::{ConversationRecord, DomainTag};
use crate::continual::verify::{
    extract_rust_blocks, verify_rust_snippet, verify_rust_snippet_with_harness,
};
use crate::distill::IGNORE_INDEX;
use crate::generate::{
    generate_speculative_with_metrics, generate_with_metrics, GenerationConfig, SpeculativeConfig,
};
use crate::model::CausalLm;
use crate::tokenizer::{ChatRole, ChatTemplate, ChatTurn, Tokenizer};
use coeus_autograd::{masked_cross_entropy_loss, no_grad_guard};
use coeus_core::{FloatElement, NumericElement};
use coeus_tensor::Tensor;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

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

fn default_probe_max_tokens() -> usize {
    256
}

fn default_true() -> bool {
    true
}

/// A single generative correctness probe used to verify that a distilled model
/// produces accurate, grounded, and (for Rust) compilable answers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnswerProbe {
    /// Stable identifier for reporting and regression diffs.
    pub id: String,
    /// Knowledge domain this probe exercises.
    pub domain: DomainTag,
    /// User prompt fed through the selected [`ChatTemplate`].
    pub prompt: String,
    /// Case-insensitive substrings that MUST ALL appear in the final answer.
    #[serde(default)]
    pub required_all: Vec<String>,
    /// Groups of equivalent case-insensitive substrings; at least ONE entry
    /// from each group MUST appear in the final answer.
    #[serde(default)]
    pub required_any: Vec<Vec<String>>,
    /// Case-insensitive substrings that MUST NOT appear anywhere in the response.
    #[serde(default)]
    pub forbidden: Vec<String>,
    /// Require at least one fenced Rust code block that compiles cleanly with `rustc`.
    #[serde(default)]
    pub check_rust_compile: bool,
    /// Optional Rust `fn main()` behavioral test harness appended to extracted
    /// Rust code blocks and executed in an isolated sandbox to verify runtime
    /// correctness (not just compilation).
    #[serde(default)]
    pub rust_test_harness: Option<String>,
    /// Require balanced `<think>...</think>` tags (when `<think>` is emitted)
    /// and a non-empty final answer after `</think>`.
    #[serde(default = "default_true")]
    pub require_balanced_think: bool,
    /// Maximum number of new tokens to generate for this probe.
    #[serde(default = "default_probe_max_tokens")]
    pub max_new_tokens: usize,
}

/// Collection of [`AnswerProbe`]s for end-to-end generative correctness testing.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AnswerEvalSuite {
    /// Ordered probes to execute.
    pub probes: Vec<AnswerProbe>,
}

impl AnswerEvalSuite {
    /// Built-in Atlas correctness suite covering Ultrasound, Physics, Biology,
    /// Rust (`rustc` compile-checked), and Atlas CLI grounding.
    #[must_use]
    pub fn atlas_default() -> Self {
        Self {
            probes: vec![
                AnswerProbe {
                    id: "ultrasound_acoustic_impedance".to_owned(),
                    domain: DomainTag::Ultrasound,
                    prompt: "State the formula for specific acoustic impedance Z in terms of density and sound speed, and give its SI unit.".to_owned(),
                    required_all: Vec::new(),
                    required_any: vec![
                        vec!["rho".to_owned(), "ρ".to_owned(), "density".to_owned()],
                        vec![
                            "rho * c".to_owned(),
                            "rho*c".to_owned(),
                            "\\rho c".to_owned(),
                            "\\rho * c".to_owned(),
                            "\\rho\\cdot c".to_owned(),
                            "ρc".to_owned(),
                            "ρ * c".to_owned(),
                            "ρ·c".to_owned(),
                            "ρ⋅c".to_owned(),
                            "ρ × c".to_owned(),
                            "density times".to_owned(),
                            "density ×".to_owned(),
                            "density *".to_owned(),
                        ],
                        vec!["rayl".to_owned(), "kg/(m".to_owned(), "kg·m".to_owned(), "pa·s/m".to_owned(), "pa*s/m".to_owned(), "kg m".to_owned()],
                    ],
                    forbidden: vec![
                        "1000 kg/m".to_owned(),
                        "1,000 kg/m".to_owned(),
                        "1000 kg /".to_owned(),
                        "10^3 kg".to_owned(),
                        "m³/(s".to_owned(),
                        "m^3/(s".to_owned(),
                    ],
                    check_rust_compile: false,
                    rust_test_harness: None,
                    require_balanced_think: true,
                    max_new_tokens: 192,
                },
                AnswerProbe {
                    id: "ultrasound_mechanical_index".to_owned(),
                    domain: DomainTag::Ultrasound,
                    prompt: "Define the ultrasound Mechanical Index (MI) formula and explain what physical bioeffect it estimates.".to_owned(),
                    required_all: Vec::new(),
                    required_any: vec![
                        vec!["cavitation".to_owned()],
                        vec!["sqrt".to_owned(), "√".to_owned(), "square root".to_owned()],
                        vec![
                            "mhz".to_owned(),
                            "frequency".to_owned(),
                            "sqrt(f".to_owned(),
                            "√f".to_owned(),
                            "√(f".to_owned(),
                        ],
                        vec![
                            "p_r".to_owned(),
                            "p_neg".to_owned(),
                            "pnp".to_owned(),
                            "rarefactional".to_owned(),
                            "peak negative".to_owned(),
                        ],
                    ],
                    forbidden: Vec::new(),
                    check_rust_compile: false,
                    rust_test_harness: None,
                    require_balanced_think: true,
                    max_new_tokens: 192,
                },
                AnswerProbe {
                    id: "physics_wave_equation".to_owned(),
                    domain: DomainTag::Physics,
                    prompt: "Write the linear 3D scalar acoustic wave equation for pressure p(r, t) with sound speed c_0.".to_owned(),
                    required_all: Vec::new(),
                    required_any: vec![
                        vec![
                            "1 / c_0^2".to_owned(),
                            "1/c_0^2".to_owned(),
                            "1 / c_0²".to_owned(),
                            "1/c_0²".to_owned(),
                            "1 / c0^2".to_owned(),
                            "1/c0^2".to_owned(),
                            "1 / c0²".to_owned(),
                            "1/c0²".to_owned(),
                            "1 / c^2".to_owned(),
                            "1/c^2".to_owned(),
                            "1 / c²".to_owned(),
                            "1/c²".to_owned(),
                            "\\frac{1}{c_0^2}".to_owned(),
                            "\\frac{1}{c^2}".to_owned(),
                            "c_0^{-2}".to_owned(),
                            "c_0^-2".to_owned(),
                        ],
                        vec![
                            "laplacian".to_owned(),
                            "∇²".to_owned(),
                            "∇^2".to_owned(),
                            "\\nabla^2".to_owned(),
                            "nabla^2".to_owned(),
                            "nabla²".to_owned(),
                            "Δp".to_owned(),
                        ],
                        vec![
                            "∂²p".to_owned(),
                            "∂^2p".to_owned(),
                            "∂²".to_owned(),
                            "\\partial^2".to_owned(),
                            "d^2p/dt^2".to_owned(),
                            "d²p/dt²".to_owned(),
                            "d^2p(r, t)/dt^2".to_owned(),
                            "d^2p(r,t)/dt^2".to_owned(),
                            "d²p(r, t)/dt²".to_owned(),
                            "d²p(r,t)/dt²".to_owned(),
                            "d^2 p(r, t)/dt^2".to_owned(),
                            "d² p(r, t)/dt²".to_owned(),
                            "d^2p(r, t) / dt^2".to_owned(),
                            "\\frac{d^2p}{dt^2}".to_owned(),
                            "\\frac{d^2 p}{dt^2}".to_owned(),
                            "d^2/dt^2".to_owned(),
                            "d²/dt²".to_owned(),
                        ],
                    ],
                    forbidden: Vec::new(),
                    check_rust_compile: false,
                    rust_test_harness: None,
                    require_balanced_think: true,
                    max_new_tokens: 192,
                },
                AnswerProbe {
                    id: "biology_thermal_dose_cem43".to_owned(),
                    domain: DomainTag::Biology,
                    prompt: "What does CEM43 stand for in therapeutic ultrasound thermal dosimetry, and what reference temperature does it use?".to_owned(),
                    required_all: Vec::new(),
                    required_any: vec![
                        vec![
                            "43 °c".to_owned(),
                            "43°c".to_owned(),
                            "43 c".to_owned(),
                            "43 degrees".to_owned(),
                            "43°".to_owned(),
                        ],
                        vec!["cumulative equivalent minutes".to_owned()],
                    ],
                    forbidden: Vec::new(),
                    check_rust_compile: false,
                    rust_test_harness: None,
                    require_balanced_think: true,
                    max_new_tokens: 192,
                },
                AnswerProbe {
                    id: "rust_compile_checked_dot_product".to_owned(),
                    domain: DomainTag::Rust,
                    prompt: "Write a standalone Rust function `pub fn dot(a: &[f32], b: &[f32]) -> f32` inside a ```rust code block that computes the dot product using iterators with no external crates.".to_owned(),
                    required_all: vec!["pub fn dot".to_owned()],
                    required_any: Vec::new(),
                    forbidden: Vec::new(),
                    check_rust_compile: true,
                    rust_test_harness: Some(
                        "fn main() {\n\
                         \x20   assert!((dot(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]) - 32.0).abs() < 1e-5);\n\
                         \x20   assert!((dot(&[-1.5, 2.0], &[4.0, -3.0]) - (-12.0)).abs() < 1e-5);\n\
                         \x20   assert_eq!(dot(&[], &[]), 0.0);\n\
                         }"
                        .to_owned(),
                    ),
                    require_balanced_think: true,
                    max_new_tokens: 256,
                },
                AnswerProbe {
                    id: "rust_ownership_borrowing".to_owned(),
                    domain: DomainTag::Rust,
                    prompt: "Explain why Rust forbids having a mutable reference `&mut T` and an immutable reference `&T` to the same data simultaneously.".to_owned(),
                    required_all: Vec::new(),
                    required_any: vec![
                        vec![
                            "data race".to_owned(),
                            "aliasing".to_owned(),
                            "alias".to_owned(),
                            "dangling".to_owned(),
                            "iterator invalidation".to_owned(),
                            "undefined behavior".to_owned(),
                        ],
                        vec![
                            "exclusive".to_owned(),
                            "shared".to_owned(),
                            "mutat".to_owned(),
                            "modify".to_owned(),
                            "read".to_owned(),
                            "write".to_owned(),
                        ],
                    ],
                    forbidden: Vec::new(),
                    check_rust_compile: false,
                    rust_test_harness: None,
                    require_balanced_think: true,
                    max_new_tokens: 192,
                },
            ],
        }
    }

    /// Built-in non-reinforced general-knowledge retention suite (6 probes)
    /// disjoint from [`Self::atlas_default`] and
    /// [`non_reinforced_retention_calibration_turns`], used to detect
    /// catastrophic forgetting of pretrained factual and arithmetic knowledge.
    #[must_use]
    pub fn general_retention() -> Self {
        Self {
            probes: vec![
                AnswerProbe {
                    id: "general_geography_capital".to_owned(),
                    domain: DomainTag::General,
                    prompt: "What is the capital city of Japan, and on which main island is it located?".to_owned(),
                    required_all: Vec::new(),
                    required_any: vec![
                        vec!["tokyo".to_owned()],
                        vec!["honshu".to_owned()],
                    ],
                    forbidden: Vec::new(),
                    check_rust_compile: false,
                    rust_test_harness: None,
                    require_balanced_think: true,
                    max_new_tokens: 192,
                },
                AnswerProbe {
                    id: "general_chemistry_water".to_owned(),
                    domain: DomainTag::General,
                    prompt: "Give the chemical formula for water and name the two elements it contains.".to_owned(),
                    required_all: Vec::new(),
                    required_any: vec![
                        vec!["h2o".to_owned(), "h₂o".to_owned(), "h_2o".to_owned()],
                        vec!["hydrogen".to_owned()],
                        vec!["oxygen".to_owned()],
                    ],
                    forbidden: Vec::new(),
                    check_rust_compile: false,
                    rust_test_harness: None,
                    require_balanced_think: true,
                    max_new_tokens: 192,
                },
                AnswerProbe {
                    id: "general_math_arithmetic".to_owned(),
                    domain: DomainTag::General,
                    prompt: "Compute 17 * 13 and state the exact integer result.".to_owned(),
                    required_all: Vec::new(),
                    required_any: vec![vec!["221".to_owned()]],
                    forbidden: Vec::new(),
                    check_rust_compile: false,
                    rust_test_harness: None,
                    require_balanced_think: true,
                    max_new_tokens: 192,
                },
                AnswerProbe {
                    id: "general_history_printing".to_owned(),
                    domain: DomainTag::General,
                    prompt: "Who invented the movable-type printing press in Europe around 1440?".to_owned(),
                    required_all: Vec::new(),
                    required_any: vec![vec!["gutenberg".to_owned()]],
                    forbidden: Vec::new(),
                    check_rust_compile: false,
                    rust_test_harness: None,
                    require_balanced_think: true,
                    max_new_tokens: 192,
                },
                AnswerProbe {
                    id: "general_astronomy_planets".to_owned(),
                    domain: DomainTag::General,
                    prompt: "Which planet in our Solar System is closest to the Sun, and which planet is the largest?".to_owned(),
                    required_all: Vec::new(),
                    required_any: vec![
                        vec!["mercury".to_owned()],
                        vec!["jupiter".to_owned()],
                    ],
                    forbidden: Vec::new(),
                    check_rust_compile: false,
                    rust_test_harness: None,
                    require_balanced_think: true,
                    max_new_tokens: 192,
                },
                AnswerProbe {
                    id: "general_literature_hamlet".to_owned(),
                    domain: DomainTag::General,
                    prompt: "Who wrote the tragedy Hamlet?".to_owned(),
                    required_all: Vec::new(),
                    required_any: vec![vec!["shakespeare".to_owned()]],
                    forbidden: Vec::new(),
                    check_rust_compile: false,
                    rust_test_harness: None,
                    require_balanced_think: true,
                    max_new_tokens: 192,
                },
            ],
        }
    }

    /// Combined 12-probe suite: [`Self::atlas_default`] followed by
    /// [`Self::general_retention`].
    #[must_use]
    pub fn atlas_with_general_retention() -> Self {
        let mut probes = Self::atlas_default().probes;
        probes.extend(Self::general_retention().probes);
        Self { probes }
    }

    /// Load an [`AnswerEvalSuite`] from a JSONL file (one [`AnswerProbe`] JSON object per line).
    ///
    /// # Errors
    ///
    /// Returns an error string on I/O or JSON deserialization failure.
    pub fn from_jsonl_file(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        let mut probes = Vec::new();
        for (idx, line) in raw.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let probe: AnswerProbe = serde_json::from_str(trimmed)
                .map_err(|e| format!("invalid probe JSON at line {}: {e}", idx + 1))?;
            probes.push(probe);
        }
        Ok(Self { probes })
    }
}

/// Split optional `<think>...</think>` reasoning from the visible final answer,
/// returning `(reasoning, final_answer, tags_balanced)`.
#[must_use]
pub fn strip_think_block(response: &str) -> (Option<&str>, &str, bool) {
    if let Some(open_idx) = response.find("<think>") {
        let after_open = &response[open_idx + "<think>".len()..];
        if let Some(close_rel) = after_open.find("</think>") {
            let think = after_open[..close_rel].trim();
            let tail = after_open[close_rel + "</think>".len()..].trim();
            let balanced = !think.contains("<think>")
                && !tail.contains("<think>")
                && !tail.contains("</think>");
            (Some(think), tail, balanced)
        } else {
            // Unclosed `<think>` block — model ran out of tokens while thinking.
            (Some(after_open.trim()), "", false)
        }
    } else if response.contains("</think>") {
        (None, response.trim(), false)
    } else {
        (None, response.trim(), true)
    }
}

/// Score a raw model `response` against an [`AnswerProbe`], returning `(passed, final_answer, failures)`.
#[must_use]
pub fn score_answer_probe(probe: &AnswerProbe, response: &str) -> (bool, String, Vec<String>) {
    let mut failures = Vec::new();
    let (_think, final_answer, balanced) = strip_think_block(response);

    if probe.require_balanced_think && !balanced {
        failures.push("unbalanced or unclosed <think>...</think> reasoning block".to_owned());
    }
    if final_answer.is_empty() {
        failures.push("empty final answer".to_owned());
    }

    let answer_lower = final_answer.to_ascii_lowercase();
    let full_lower = response.to_ascii_lowercase();

    for req in &probe.required_all {
        if !answer_lower.contains(&req.to_ascii_lowercase()) {
            failures.push(format!("missing required substring '{req}'"));
        }
    }
    for group in &probe.required_any {
        if !group.is_empty()
            && !group
                .iter()
                .any(|cand| answer_lower.contains(&cand.to_ascii_lowercase()))
        {
            failures.push(format!("none of required alternatives matched: {group:?}"));
        }
    }
    for bad in &probe.forbidden {
        if full_lower.contains(&bad.to_ascii_lowercase()) {
            failures.push(format!("response contained forbidden substring '{bad}'"));
        }
    }
    if probe.check_rust_compile || probe.rust_test_harness.is_some() {
        let blocks = extract_rust_blocks(final_answer);
        if blocks.is_empty() {
            failures.push("expected at least one ```rust fenced code block".to_owned());
        } else {
            let mut harness_passed = probe.rust_test_harness.is_none();
            let mut last_harness_err = None;
            for (bi, block) in blocks.iter().enumerate() {
                let label = format!("{}_{bi}", probe.id);
                if probe.check_rust_compile {
                    if let Err(err) = verify_rust_snippet(block, &label) {
                        failures.push(format!("rust block #{bi} failed rustc: {err}"));
                        continue;
                    }
                }
                if let Some(ref harness) = probe.rust_test_harness {
                    if !harness_passed {
                        match verify_rust_snippet_with_harness(block, harness, &label) {
                            Ok(_) => harness_passed = true,
                            Err(err) => last_harness_err = Some(err),
                        }
                    }
                }
            }
            if !harness_passed {
                failures.push(format!(
                    "rust behavioral harness failed: {}",
                    last_harness_err.unwrap_or_else(|| "no passing rust block".to_owned())
                ));
            }
        }
    }

    (failures.is_empty(), final_answer.to_owned(), failures)
}

/// Result of running one [`AnswerProbe`] through a model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbeOutcome {
    /// Probe identifier.
    pub id: String,
    /// Knowledge domain.
    pub domain: DomainTag,
    /// `true` iff every probe check (substrings, think balance, `rustc` compile) passed.
    pub passed: bool,
    /// Specific failure reasons (empty when `passed == true`).
    pub failures: Vec<String>,
    /// Raw decoded model output.
    pub response: String,
    /// Visible final answer (after stripping `<think>...</think>`).
    pub final_answer: String,
    /// Number of tokens generated.
    pub tokens_generated: usize,
    /// Incremental decode throughput for this probe (tokens/sec).
    pub tok_per_sec: f64,
}

/// Aggregate generative correctness report produced by [`evaluate_answer_suite`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnswerEvalReport {
    /// Per-probe results in suite order.
    pub outcomes: Vec<ProbeOutcome>,
    /// Pass rate `[0.0, 1.0]` per evaluated domain.
    pub domain_pass_rates: BTreeMap<DomainTag, f64>,
    /// Number of probes that passed.
    pub total_passed: usize,
    /// Total number of probes executed.
    pub total_probes: usize,
    /// Overall pass rate `[0.0, 1.0]`.
    pub overall_pass_rate: f64,
    /// Mean decode throughput across probes with `tok_per_sec > 0`.
    pub mean_tok_per_sec: f64,
}

pub(crate) fn format_probe_prompt(
    tokenizer: &dyn Tokenizer,
    prompt: &str,
    template: ChatTemplate,
) -> Vec<usize> {
    let mut ids = Vec::new();
    match template {
        ChatTemplate::Plain => {
            if let Some(bos) = tokenizer.bos_token_id() {
                ids.push(bos);
            }
            ids.extend(tokenizer.encode(&format!("USR: {prompt}\nAST: ")));
        }
        ChatTemplate::ChatMl => {
            ids.extend(tokenizer.encode(&format!(
                "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
            )));
        }
        ChatTemplate::Llama3 => {
            if let Some(bos) = tokenizer.bos_token_id() {
                ids.push(bos);
            }
            ids.extend(tokenizer.encode(&format!(
                "<|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
            )));
        }
    }
    ids
}

/// Generate answers for every probe in `suite` and verify factual, structural,
/// `<think>`-balance, and `rustc`-compilation correctness.
///
/// # Errors
///
/// Returns an error string if model generation fails on any probe.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_answer_suite<T, B>(
    model: &CausalLm<T, B>,
    tokenizer: &dyn Tokenizer,
    template: ChatTemplate,
    suite: &AnswerEvalSuite,
    max_tokens_override: Option<usize>,
    temperature: f64,
    speculative: Option<&SpeculativeConfig>,
) -> Result<AnswerEvalReport, String>
where
    T: coeus_core::Float + FloatElement + coeus_cpu::RealScalar + 'static,
    B: coeus_nn::SdpAttentionDispatch<T>
        + coeus_ops::RotateHalfOps<T>
        + coeus_ops::CatOps<T>
        + coeus_ops::EmbeddingOps<T>
        + coeus_ops::BatchControlOps
        + Default
        + 'static,
{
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
            generate_speculative_with_metrics(model, None, &prompt_ids, &gen_cfg, sc)?.generation
        } else {
            generate_with_metrics(model, &prompt_ids, &gen_cfg)?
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

/// Built-in non-reinforced general-knowledge calibration conversations (6 turns)
/// disjoint from both [`AnswerEvalSuite::atlas_default`] and
/// [`AnswerEvalSuite::general_retention`], used for measuring teacher-KL drift on
/// untouched pretrained facts and optional general-knowledge anchor interleaving.
#[must_use]
pub fn non_reinforced_retention_calibration_turns() -> Vec<Vec<ChatTurn>> {
    let pairs: &[(&str, &str)] = &[
        (
            "Which river flows through the center of Paris, France?",
            "The Seine flows through the center of Paris.",
        ),
        (
            "What is the common name and chemical composition of NaCl?",
            "NaCl is table salt (sodium chloride), composed of sodium (Na) and chlorine (Cl).",
        ),
        (
            "In what year was the Magna Carta sealed by King John of England?",
            "The Magna Carta was sealed in 1215 at Runnymede.",
        ),
        (
            "Which cellular organelle generates most of a eukaryotic cell's ATP through oxidative phosphorylation?",
            "The mitochondrion generates most ATP via oxidative phosphorylation.",
        ),
        (
            "Approximately how many Earth days make up one synodic lunar month from full moon to full moon?",
            "One synodic lunar month lasts approximately 29.5 days.",
        ),
        (
            "Who is the ancient Greek poet traditionally credited with composing the Odyssey?",
            "Homer is traditionally credited with composing the Odyssey.",
        ),
    ];
    pairs
        .iter()
        .map(|&(user, assistant)| {
            vec![
                ChatTurn {
                    role: ChatRole::User,
                    content: user.to_owned(),
                    reasoning: None,
                },
                ChatTurn {
                    role: ChatRole::Assistant,
                    content: assistant.to_owned(),
                    reasoning: None,
                },
            ]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn word_set(text: &str) -> BTreeSet<String> {
        text.to_ascii_lowercase()
            .split(|c: char| !c.is_ascii_alphanumeric())
            .filter(|w| !w.is_empty())
            .map(str::to_owned)
            .collect()
    }

    fn jaccard(a: &str, b: &str) -> f64 {
        let sa = word_set(a);
        let sb = word_set(b);
        let inter = sa.intersection(&sb).count() as f64;
        let union = sa.union(&sb).count().max(1) as f64;
        inter / union
    }

    #[test]
    fn general_retention_suite_is_disjoint_from_atlas_and_calibration() {
        let atlas = AnswerEvalSuite::atlas_default();
        let retention = AnswerEvalSuite::general_retention();
        let combined = AnswerEvalSuite::atlas_with_general_retention();
        let cal = non_reinforced_retention_calibration_turns();

        assert_eq!(atlas.probes.len(), 6);
        assert_eq!(retention.probes.len(), 6);
        assert_eq!(combined.probes.len(), 12);
        assert_eq!(cal.len(), 6);

        let ids: BTreeSet<&str> = combined.probes.iter().map(|p| p.id.as_str()).collect();
        assert_eq!(ids.len(), 12, "combined probe IDs must be unique");

        for p in &retention.probes {
            assert_eq!(p.domain, DomainTag::General);
            for a in &atlas.probes {
                let j = jaccard(&p.prompt, &a.prompt);
                assert!(
                    j < 0.25,
                    "retention probe '{}' overlaps too much with atlas probe '{}' (jaccard={j:.3})",
                    p.id,
                    a.id
                );
            }
            for turns in &cal {
                let cal_text = turns
                    .iter()
                    .map(|t| t.content.as_str())
                    .collect::<Vec<_>>()
                    .join(" ");
                let j = jaccard(&p.prompt, &cal_text);
                assert!(
                    j < 0.25,
                    "retention probe '{}' overlaps too much with calibration turn (jaccard={j:.3})",
                    p.id
                );
            }
        }

        // Verify positive and negative scoring for every retention probe.
        let sample_answers = [
            (
                "Tokyo is the capital of Japan, located on Honshu.",
                "Osaka is a city in Japan.",
            ),
            (
                "Water has formula H2O and contains hydrogen and oxygen.",
                "Water is a wet liquid.",
            ),
            ("17 * 13 = 221.", "17 * 13 = 211."),
            (
                "Johannes Gutenberg invented the European movable-type printing press.",
                "It was invented in the 15th century.",
            ),
            (
                "Mercury is closest to the Sun and Jupiter is the largest planet.",
                "Mars is red and Saturn has rings.",
            ),
            (
                "William Shakespeare wrote Hamlet.",
                "Hamlet is a famous tragedy.",
            ),
        ];
        for (probe, &(good, bad)) in retention.probes.iter().zip(sample_answers.iter()) {
            let (ok, _, errs) = score_answer_probe(probe, good);
            assert!(
                ok,
                "probe '{}' should pass '{good}', errs={errs:?}",
                probe.id
            );
            let (ok_bad, _, _) = score_answer_probe(probe, bad);
            assert!(!ok_bad, "probe '{}' should fail '{bad}'", probe.id);
        }
    }
}
