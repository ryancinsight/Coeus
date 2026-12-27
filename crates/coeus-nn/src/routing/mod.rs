//! Shared stability-focused sparse top-K routing primitives consolidated across
//! **Mixture of Heads (MoH)** and **Sparse Mixture of Experts (MoE)**.
//!
//! Centralizes:
//! - Optional pre-router [`crate::RMSNorm`] to decouple routing from residual-stream norm drift
//!   over long contexts (`128K–1M` tokens).
//! - Optional bounded logit soft-capping (`cap * tanh(z / cap)`) preventing softmax saturation.
//! - Numerically stable **Router Z-loss** (`mean(logsumexp(z)^2)`, ST-MoE) keeping router
//!   logits well-conditioned in mixed precision.
//! - **Auxiliary-loss-free dynamic load-balance bias** (DeepSeek-V3 style) added strictly to
//!   top-K selection scores (not output weights) and updated outside autograd via
//!   [`SparseRouter::update_load_balance_bias`].
//! - Optional differentiable Switch-style load-balancing auxiliary loss (`N * sum(f_i * P_i)`).
//! - Deterministic top-K selection with optional probability renormalization (`norm_topk_prob`)
//!   preserving activation variance across tokens.

mod router;
#[cfg(test)]
mod tests;

pub use router::SparseRouter;

use coeus_autograd::Var;
use coeus_core::{Float, FloatElement};

/// Affinity activation applied to stabilized router logits before top-K selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RouterScoreKind {
    /// Standard softmax distribution across routed slots (Qwen3-MoE / Mixtral).
    #[default]
    Softmax,
    /// Independent sigmoid affinities with L1 top-K normalization (DeepSeek-V3).
    Sigmoid,
}

/// Configuration for [`SparseRouter`].
#[derive(Debug, Clone, PartialEq)]
pub struct RouterConfig {
    /// Total number of routable slots (`>= 1`).
    pub num_slots: usize,
    /// Number of routed slots activated per token (`1 <= top_k <= num_slots`).
    pub top_k: usize,
    /// Affinity function (`Softmax` or `Sigmoid`).
    pub score_kind: RouterScoreKind,
    /// Apply pre-router [`crate::RMSNorm`] to stabilize routing against long-context norm drift.
    pub pre_norm: bool,
    /// Epsilon for pre-router [`crate::RMSNorm`].
    pub norm_eps: f64,
    /// Optional logit soft-cap `C > 0` applying `C * tanh(logits / C)`.
    pub logit_softcap: Option<f64>,
    /// Weight on ST-MoE router z-loss `mean(logsumexp(logits)^2)` (`0.0` disables).
    pub z_loss_weight: f64,
    /// Weight on Switch load-balancing loss `N * sum_i(f_i * P_i)` (`0.0` = aux-loss-free).
    pub balance_loss_weight: f64,
    /// Step size `gamma` for DeepSeek-V3 auxiliary-loss-free dynamic routing bias (`0.0` disables).
    pub bias_update_rate: f64,
    /// Symmetric clamp `[-bias_clamp, +bias_clamp]` on dynamic routing bias (`>= 0.0`).
    pub bias_clamp: f64,
    /// Renormalize selected top-K slot weights to sum to `1.0` per token.
    pub norm_topk_prob: bool,
    /// Optional bottleneck hidden width for a 2-layer SiLU MLP router (`None` = linear gate).
    pub mlp_hidden: Option<usize>,
    /// Enable learnable bias on router linear projection(s).
    pub use_bias: bool,
    /// Add a learnable scalar feature `w * ln(rms(x) + norm_eps)` to router logits.
    pub use_norm_feature: bool,
    /// Smooth annealing mix in `[0.0, 1.0]`: `0.0` = dense soft routing, `1.0` = strict sparse top-K.
    pub soft_to_sparse_alpha: f64,
}

impl RouterConfig {
    /// Construct a stability-hardened default router configuration for `num_slots` with `top_k` active.
    #[must_use]
    pub fn new(num_slots: usize, top_k: usize) -> Self {
        Self {
            num_slots,
            top_k,
            score_kind: RouterScoreKind::Softmax,
            pre_norm: true,
            norm_eps: 1e-6,
            logit_softcap: Some(10.0),
            z_loss_weight: 1e-3,
            balance_loss_weight: 1e-2,
            bias_update_rate: 1e-3,
            bias_clamp: 2.0,
            norm_topk_prob: true,
            mlp_hidden: None,
            use_bias: false,
            use_norm_feature: false,
            soft_to_sparse_alpha: 1.0,
        }
    }

    /// Validate all structural and numerical stability invariants.
    ///
    /// # Errors
    ///
    /// Returns a descriptive error string when any parameter is invalid or non-finite.
    pub fn validate(&self) -> Result<(), String> {
        if self.num_slots == 0 {
            return Err("RouterConfig requires num_slots >= 1".to_owned());
        }
        if self.top_k == 0 || self.top_k > self.num_slots {
            return Err(format!(
                "RouterConfig requires 1 <= top_k <= num_slots ({}), got {}",
                self.num_slots, self.top_k
            ));
        }
        if !self.norm_eps.is_finite() || self.norm_eps <= 0.0 {
            return Err(format!(
                "RouterConfig norm_eps must be finite and > 0, got {}",
                self.norm_eps
            ));
        }
        if let Some(cap) = self.logit_softcap {
            if !cap.is_finite() || cap <= 0.0 {
                return Err(format!(
                    "RouterConfig logit_softcap must be finite and > 0, got {cap}"
                ));
            }
        }
        if !self.z_loss_weight.is_finite() || self.z_loss_weight < 0.0 {
            return Err(format!(
                "RouterConfig z_loss_weight must be finite and >= 0, got {}",
                self.z_loss_weight
            ));
        }
        if !self.balance_loss_weight.is_finite() || self.balance_loss_weight < 0.0 {
            return Err(format!(
                "RouterConfig balance_loss_weight must be finite and >= 0, got {}",
                self.balance_loss_weight
            ));
        }
        if !self.bias_update_rate.is_finite() || self.bias_update_rate < 0.0 {
            return Err(format!(
                "RouterConfig bias_update_rate must be finite and >= 0, got {}",
                self.bias_update_rate
            ));
        }
        if !self.bias_clamp.is_finite() || self.bias_clamp < 0.0 {
            return Err(format!(
                "RouterConfig bias_clamp must be finite and >= 0, got {}",
                self.bias_clamp
            ));
        }
        if let Some(r) = self.mlp_hidden {
            if r == 0 {
                return Err("RouterConfig mlp_hidden must be >= 1 when enabled".to_owned());
            }
        }
        if !self.soft_to_sparse_alpha.is_finite()
            || !(0.0..=1.0).contains(&self.soft_to_sparse_alpha)
        {
            return Err(format!(
                "RouterConfig soft_to_sparse_alpha must be in [0, 1], got {}",
                self.soft_to_sparse_alpha
            ));
        }
        Ok(())
    }
}

/// Telemetry summarizing load balance and numerical conditioning for one routing call.
#[derive(Debug, Clone, PartialEq)]
pub struct RouterStabilityMetrics {
    /// Normalized empirical load per slot (`sum == 1.0`; uniform = `1.0 / num_slots`).
    pub slot_loads: Vec<f64>,
    /// Coefficient of variation (`std / mean`) of `slot_loads` (`0.0` = perfectly uniform).
    pub load_cv: f64,
    /// Mean normalized Shannon entropy of router affinities in `[0.0, 1.0]`.
    pub entropy: f64,
    /// Maximum absolute stabilized router logit observed on this batch.
    pub max_abs_logit: f64,
    /// Scalar router z-loss value (`0.0` when disabled or `!is_grad_enabled()`).
    pub z_loss_value: f64,
    /// Scalar Switch balance-loss value (`0.0` when disabled or `!is_grad_enabled()`).
    pub balance_loss_value: f64,
}

/// Differentiable routing decision plus sparse host indices for compute-skipping dispatch.
pub struct RoutingDecision<T: Float + FloatElement, B: coeus_ops::BackendOps<T> + Default> {
    /// Sparse (or soft-to-sparse annealed) differentiable routing weights `[batch, seq_len, num_slots]`.
    pub weights: Var<T, B>,
    /// Unmasked dense differentiable slot probabilities `[batch, seq_len, num_slots]`
    /// (for teacher-oracle router distillation).
    pub raw_probs: Var<T, B>,
    /// Selected top-K slot indices per flattened token (`len == batch * seq_len`, sorted ascending).
    pub active_slots: Vec<Vec<usize>>,
    /// Effective normalized weights aligned with `active_slots` for sparse inference dispatch.
    pub active_weights: Vec<Vec<f64>>,
    /// Differentiable ST-MoE router z-loss scalar (`[1]`).
    pub z_loss: Var<T, B>,
    /// Differentiable Switch load-balancing loss scalar (`[1]`).
    pub balance_loss: Var<T, B>,
    /// Numerical stability and load-balance metrics for monitoring & bias updates.
    pub metrics: RouterStabilityMetrics,
}

/// Host top-K selection result: `(active_slots, active_weights, slot_loads, load_cv, entropy)`.
pub type TopKSelectionResult = (Vec<Vec<usize>>, Vec<Vec<f64>>, Vec<f64>, f64, f64);

/// Deterministic top-K slot selection with ascending-index tie-breaking and optional
/// dynamic load-balance bias applied exclusively to selection scores.
#[must_use]
pub fn select_top_k_slots_host(
    probs: &[f64],
    load_balance_bias: &[f64],
    num_tokens: usize,
    num_slots: usize,
    top_k: usize,
    norm_topk_prob: bool,
) -> TopKSelectionResult {
    let mut active_slots = Vec::with_capacity(num_tokens);
    let mut active_weights = Vec::with_capacity(num_tokens);
    let mut counts = vec![0usize; num_slots];
    let mut ranked: Vec<(usize, f64)> = Vec::with_capacity(num_slots);
    let mut entropy_sum = 0.0_f64;
    let inv_ln_slots = if num_slots > 1 {
        1.0 / <f64 as FloatElement>::from_count(num_slots).ln()
    } else {
        0.0
    };

    for t in 0..num_tokens {
        let row = &probs[t * num_slots..(t + 1) * num_slots];
        if num_slots > 1 {
            let row_sum: f64 = row.iter().copied().filter(|v| *v > 0.0).sum();
            if row_sum > 0.0 {
                let mut h = 0.0_f64;
                for &p in row {
                    if p > 0.0 {
                        let pn = p / row_sum;
                        h -= pn * pn.ln();
                    }
                }
                entropy_sum += h * inv_ln_slots;
            }
        } else {
            entropy_sum += 1.0;
        }

        ranked.clear();
        for (slot, &p) in row.iter().enumerate() {
            let bias = load_balance_bias.get(slot).copied().unwrap_or(0.0);
            ranked.push((slot, p + bias));
        }
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(top_k);
        ranked.sort_unstable_by_key(|&(slot, _)| slot);

        let mut idxs = Vec::with_capacity(top_k);
        let mut wts = Vec::with_capacity(top_k);
        let mut w_sum = 0.0_f64;
        for &(slot, _) in &ranked {
            counts[slot] += 1;
            idxs.push(slot);
            let w = row[slot];
            wts.push(w);
            w_sum += w;
        }
        if norm_topk_prob {
            let denom = w_sum + 1e-6;
            for w in &mut wts {
                *w /= denom;
            }
        }
        active_slots.push(idxs);
        active_weights.push(wts);
    }

    let total_assignments = <f64 as FloatElement>::from_count(num_tokens.saturating_mul(top_k));
    let slot_loads: Vec<f64> = if total_assignments > 0.0 {
        counts
            .iter()
            .map(|&c| <f64 as FloatElement>::from_count(c) / total_assignments)
            .collect()
    } else {
        vec![1.0 / <f64 as FloatElement>::from_count(num_slots); num_slots]
    };

    let mean_load = 1.0 / <f64 as FloatElement>::from_count(num_slots);
    let var_load: f64 = slot_loads
        .iter()
        .map(|&l| {
            let d = l - mean_load;
            d * d
        })
        .sum::<f64>()
        / <f64 as FloatElement>::from_count(num_slots);
    let load_cv = if mean_load > 0.0 {
        var_load.sqrt() / mean_load
    } else {
        0.0
    };
    let entropy = if num_tokens > 0 {
        entropy_sum / <f64 as FloatElement>::from_count(num_tokens)
    } else {
        1.0
    };
    (active_slots, active_weights, slot_loads, load_cv, entropy)
}
