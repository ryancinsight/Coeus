//! Stability-focused **Mixture of Heads (MoH)** attention built on the shared
//! [`crate::SparseRouter`] and [`crate::GroupedQueryAttention`].
//!
//! Partitions attention heads (or GQA KV-head groups) into:
//! - **Shared heads** (`num_shared_heads >= 1`): always active on every token to preserve
//!   attention sinks, local syntax, induction heads, and residual rank over long contexts.
//! - **Routed heads**: sparse top-K selection via [`crate::SparseRouter`] with pre-router
//!   RMSNorm, bounded logit soft-capping, ST-MoE router Z-loss, auxiliary-loss-free
//!   dynamic bias balancing, and optional Switch load-balancing loss.
//!
//! When `route_by_kv_group = true` on GQA models, unselected KV groups contribute zero
//! weight and are skipped during read-only sparse single-token decode, directly cutting
//! KV-cache memory bandwidth over long contexts while keeping full-head KV writes intact
//! so future tokens never encounter cache holes.

mod layer;
#[cfg(test)]
mod tests;

pub use layer::{
    sparse_shared_kv_single_token_decode, sparse_shared_kv_single_token_decode_tiered,
    MixtureOfHeadsAttention, MohOutput,
};

use crate::module::ModuleError;
use crate::routing::{RouterConfig, RouterScoreKind, RouterStabilityMetrics, SparseRouter};
use coeus_autograd::{Parameter, Var};
use coeus_core::{BackendError, Float, FloatElement, MoiraiBackend, NumericElement};
use coeus_tensor::Tensor;

/// Configuration for **Mixture of Heads (MoH)** dynamic head routing.
#[derive(Debug, Clone, PartialEq)]
pub struct MixtureOfHeadsConfig {
    /// Always-active shared heads (or shared KV groups when `route_by_kv_group == true`).
    ///
    /// Keeping `>= 1` shared head stabilizes long-context attention sinks and rank.
    pub num_shared_heads: usize,
    /// Number of routed heads (or routed KV groups) activated per token.
    pub top_k_routed: usize,
    /// Route at KV-head group granularity (`true` recommended for GQA long-context KV savings).
    pub route_by_kv_group: bool,
    /// Fixed multiplier applied to always-active shared heads (default `1.0`).
    pub shared_weight_scale: f64,
    /// Initial trainable scalar multiplier on routed head outputs (`1.0` standard;
    /// `0.0` enables ReZero warm-start from dense pretrained GQA).
    pub routed_weight_scale: f64,
    /// Shared sparse router stability configuration (`num_slots` is validated against
    /// `total_slots - num_shared_heads`).
    pub router: RouterConfig,
    /// Optional tighter sliding window applied only to routed KV groups during
    /// head-tiered long-context SparseMoH decoding (`None` inherits the layer window).
    pub routed_window_size: Option<usize>,
    /// Number of leading sink tokens retained by routed KV groups when
    /// `routed_window_size` is `Some`.
    pub routed_sink_tokens: usize,
    /// Number of leading transformer blocks kept dense (without MoH routing).
    ///
    /// Callers such as `LoopedCausalLm` enforce
    /// `skip_first_layers + skip_last_layers < total_blocks`.
    pub skip_first_layers: usize,
    /// Number of trailing transformer blocks kept dense (without MoH routing).
    ///
    /// Callers such as `LoopedCausalLm` enforce
    /// `skip_first_layers + skip_last_layers < total_blocks`.
    pub skip_last_layers: usize,
}

impl MixtureOfHeadsConfig {
    /// Construct a stability-focused KV-group MoH configuration for a GQA layer.
    #[must_use]
    pub fn kv_grouped(
        n_kv_heads: usize,
        num_shared_kv_groups: usize,
        top_k_routed_kv_groups: usize,
    ) -> Self {
        let num_routed = n_kv_heads.saturating_sub(num_shared_kv_groups);
        let mut router = RouterConfig::new(num_routed.max(1), top_k_routed_kv_groups.max(1));
        router.norm_topk_prob = true;
        Self {
            num_shared_heads: num_shared_kv_groups,
            top_k_routed: top_k_routed_kv_groups,
            route_by_kv_group: true,
            shared_weight_scale: 1.0,
            routed_weight_scale: <f64 as FloatElement>::from_count(top_k_routed_kv_groups.max(1)),
            router,
            routed_window_size: None,
            routed_sink_tokens: 0,
            skip_first_layers: 0,
            skip_last_layers: 0,
        }
    }

    /// Construct a stability-focused per-query-head MoH configuration.
    #[must_use]
    pub fn per_query_head(
        n_heads: usize,
        num_shared_heads: usize,
        top_k_routed_heads: usize,
    ) -> Self {
        let num_routed = n_heads.saturating_sub(num_shared_heads);
        let mut router = RouterConfig::new(num_routed.max(1), top_k_routed_heads.max(1));
        router.norm_topk_prob = true;
        Self {
            num_shared_heads,
            top_k_routed: top_k_routed_heads,
            route_by_kv_group: false,
            shared_weight_scale: 1.0,
            routed_weight_scale: <f64 as FloatElement>::from_count(top_k_routed_heads.max(1)),
            router,
            routed_window_size: None,
            routed_sink_tokens: 0,
            skip_first_layers: 0,
            skip_last_layers: 0,
        }
    }

    /// Validate structural compatibility against `(n_heads, n_kv_heads)`.
    ///
    /// # Errors
    ///
    /// Returns a descriptive error string when head partitions or router settings are invalid.
    pub fn validate(&self, n_heads: usize, n_kv_heads: usize) -> Result<(), String> {
        if n_heads == 0 || n_kv_heads == 0 || !n_heads.is_multiple_of(n_kv_heads) {
            return Err(format!(
                "invalid GQA head counts for MoH: n_heads={n_heads}, n_kv_heads={n_kv_heads}"
            ));
        }
        let total_slots = if self.route_by_kv_group {
            n_kv_heads
        } else {
            n_heads
        };
        if self.num_shared_heads >= total_slots {
            return Err(format!(
                "MoH requires num_shared_heads ({}) < total routable slots ({total_slots})",
                self.num_shared_heads
            ));
        }
        let routed_slots = total_slots - self.num_shared_heads;
        if self.top_k_routed == 0 || self.top_k_routed > routed_slots {
            return Err(format!(
                "MoH requires 1 <= top_k_routed <= routed_slots ({routed_slots}), got {}",
                self.top_k_routed
            ));
        }
        if self.router.num_slots != routed_slots || self.router.top_k != self.top_k_routed {
            return Err(format!(
                "MoH router config ({}, top_k={}) does not match routed_slots={routed_slots}, top_k_routed={}",
                self.router.num_slots, self.router.top_k, self.top_k_routed
            ));
        }
        if !self.shared_weight_scale.is_finite() || self.shared_weight_scale < 0.0 {
            return Err(format!(
                "MoH shared_weight_scale must be finite and >= 0, got {}",
                self.shared_weight_scale
            ));
        }
        if !self.routed_weight_scale.is_finite() {
            return Err(format!(
                "MoH routed_weight_scale must be finite, got {}",
                self.routed_weight_scale
            ));
        }
        if let Some(win) = self.routed_window_size {
            if win == 0 {
                return Err("MoH routed_window_size must be > 0 when Some".to_owned());
            }
        }
        self.router.validate()
    }

    /// Fraction of heads/KV-groups active per token (`(shared + top_k_routed) / total_slots`).
    #[must_use]
    pub fn active_head_ratio(&self, n_heads: usize, n_kv_heads: usize) -> f64 {
        let total_slots = if self.route_by_kv_group {
            n_kv_heads
        } else {
            n_heads
        };
        if total_slots == 0 {
            return 1.0;
        }
        <f64 as FloatElement>::from_count(self.num_shared_heads + self.top_k_routed)
            / <f64 as FloatElement>::from_count(total_slots)
    }

    /// Number of leading KV groups treated as shared/global for head-tiered KV windows.
    ///
    /// For per-query-head routing, rounds up (`div_ceil`) so no shared query head
    /// sharing a KV group with a routed head ever has its KV context truncated.
    #[must_use]
    pub fn num_shared_kv_heads(&self, n_heads: usize, n_kv_heads: usize) -> usize {
        if self.route_by_kv_group {
            self.num_shared_heads.min(n_kv_heads)
        } else {
            let n_rep = (n_heads / n_kv_heads.max(1)).max(1);
            self.num_shared_heads.div_ceil(n_rep).min(n_kv_heads)
        }
    }

    /// Optional head-tiered routed KV window tuple `(num_shared_kv_heads,
    /// routed_window_size, routed_sink_tokens)`.
    #[must_use]
    pub fn routed_tier(&self, n_heads: usize, n_kv_heads: usize) -> Option<(usize, usize, usize)> {
        self.routed_window_size.map(|w| {
            (
                self.num_shared_kv_heads(n_heads, n_kv_heads),
                w,
                self.routed_sink_tokens,
            )
        })
    }
}

/// Output of [`MohHeadGate::compute_head_weights`].
pub struct MohHeadDecision<T: Float + FloatElement, B: coeus_ops::BackendOps<T> + Default> {
    /// Differentiable per-head weights `[batch, seq_len, n_heads, 1]`.
    pub head_weights: Var<T, B>,
    /// Active KV-group indices for `batch == 1 && seq_len == 1` sparse KV decode.
    pub active_kv_groups: Vec<usize>,
    /// Per-head scalar weights for `batch == 1 && seq_len == 1` sparse KV decode (`len == n_heads`).
    pub single_token_head_weights: Vec<f64>,
    /// Fraction of total heads active per token.
    pub active_head_ratio: f64,
    /// Differentiable router Z-loss (`[1]`).
    pub z_loss: Var<T, B>,
    /// Differentiable Switch load-balancing loss (`[1]`).
    pub balance_loss: Var<T, B>,
    /// Stability and load-balance telemetry.
    pub metrics: RouterStabilityMetrics,
}

/// Reusable MoH head-routing module shared by [`MixtureOfHeadsAttention`] and
/// `DecoderBlock` so head routing logic lives in exactly one place.
#[derive(Clone)]
pub struct MohHeadGate<
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + Default = MoiraiBackend,
> {
    /// MoH configuration.
    pub config: MixtureOfHeadsConfig,
    /// Query head count `n_heads`.
    pub n_heads: usize,
    /// KV head count `n_kv_heads`.
    pub n_kv_heads: usize,
    /// Underlying stabilized sparse router over the routed head partition.
    pub router: SparseRouter<T, B>,
    /// Trainable scalar multiplier on routed head outputs (`[1]`).
    pub routed_scale: Var<T, B>,
}

impl<T: Float + FloatElement + coeus_cpu::RealScalar, B: coeus_ops::BackendOps<T> + Default>
    MohHeadGate<T, B>
{
    /// Construct a new [`MohHeadGate`].
    ///
    /// # Errors
    ///
    /// Returns an error string if configuration validation or initialization fails.
    pub fn new(
        d_model: usize,
        n_heads: usize,
        n_kv_heads: usize,
        config: MixtureOfHeadsConfig,
        seed: u64,
    ) -> Result<Self, String> {
        config.validate(n_heads, n_kv_heads)?;
        let router = SparseRouter::new(d_model, config.router.clone(), seed)?;
        let backend = B::default();
        let routed_scale = Var::new(
            Tensor::full_on(
                [1],
                <T as FloatElement>::from_f64(config.routed_weight_scale),
                &backend,
            )
            .map_err(|e| e.to_string())?,
            true,
        )
        .map_err(|e| e.to_string())?;
        Ok(Self {
            config,
            n_heads,
            n_kv_heads,
            router,
            routed_scale,
        })
    }

    /// Initialize a [`MohHeadGate`] from pretrained `q_proj` (`[n_heads * d_head, d_model]`)
    /// and `o_proj` (`[d_model, n_heads * d_head]`) weights using 16-step power iteration
    /// on `Q_g^T Q_g` per routed head/KV-group, sign-aligned, plus centered log output-energy
    /// bias when `config.router.use_bias` is enabled.
    ///
    /// # Errors
    ///
    /// Returns an error string on invalid config, shape mismatch, or tensor failure.
    #[allow(clippy::too_many_arguments)]
    pub fn from_gqa_weights(
        q_proj: &crate::linear::Linear<T, B>,
        o_proj: &crate::linear::Linear<T, B>,
        d_model: usize,
        n_heads: usize,
        n_kv_heads: usize,
        config: MixtureOfHeadsConfig,
        seed: u64,
    ) -> Result<Self, String> {
        let mut gate = Self::new(d_model, n_heads, n_kv_heads, config.clone(), seed)?;
        let q_sh = q_proj.weight.tensor.shape();
        let o_sh = o_proj.weight.tensor.shape();
        if q_sh.len() != 2
            || o_sh.len() != 2
            || q_sh[1] != d_model
            || o_sh[0] != d_model
            || q_sh[0] == 0
            || q_sh[0] != o_sh[1]
            || !q_sh[0].is_multiple_of(n_heads.max(1))
        {
            return Err(format!(
                "MohHeadGate::from_gqa_weights shape mismatch: q={q_sh:?} o={o_sh:?} d_model={d_model} n_heads={n_heads}"
            ));
        }
        let q_dim = q_sh[0];
        let d_head = q_dim / n_heads.max(1);
        let q_f64: Vec<f64> = q_proj
            .weight
            .tensor
            .to_vec()
            .map_err(|e| e.to_string())?
            .into_iter()
            .map(<T as NumericElement>::to_f64)
            .collect();
        let o_f64: Vec<f64> = o_proj
            .weight
            .tensor
            .to_vec()
            .map_err(|e| e.to_string())?
            .into_iter()
            .map(<T as NumericElement>::to_f64)
            .collect();
        let n_rep = n_heads / n_kv_heads.max(1);
        let slots = config.router.num_slots;
        let shared = config.num_shared_heads;
        let mut dirs = Vec::with_capacity(slots);
        let mut log_energies = Vec::with_capacity(slots);
        let mut tmp_q = vec![0.0_f64; q_dim.min(n_rep * d_head).max(d_head)];
        for s in 0..slots {
            let group_or_head = shared + s;
            let (h_start, h_end) = if config.route_by_kv_group {
                (group_or_head * n_rep, (group_or_head + 1) * n_rep)
            } else {
                (group_or_head, group_or_head + 1)
            };
            let row_start = h_start * d_head;
            let row_end = (h_end * d_head).min(q_dim);
            let n_rows = row_end.saturating_sub(row_start);
            // Deterministic seed vector.
            let mut v: Vec<f64> = (0..d_model)
                .map(|c| {
                    let t = ((c + s * 17 + 1) as f64) * 0.618_033_988_75;
                    t.sin()
                })
                .collect();
            let v0_n = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
            for x in &mut v {
                *x /= v0_n;
            }
            for _ in 0..16 {
                // tmp_q = Q_g * v
                for r in 0..n_rows {
                    let qr = &q_f64[(row_start + r) * d_model..(row_start + r + 1) * d_model];
                    tmp_q[r] = qr.iter().zip(v.iter()).map(|(a, b)| a * b).sum();
                }
                // next_v = Q_g^T * tmp_q
                let mut nv = vec![0.0_f64; d_model];
                for r in 0..n_rows {
                    let qr = &q_f64[(row_start + r) * d_model..(row_start + r + 1) * d_model];
                    let tv = tmp_q[r];
                    for c in 0..d_model {
                        nv[c] += qr[c] * tv;
                    }
                }
                let n = nv.iter().map(|x| x * x).sum::<f64>().sqrt();
                if n > 1e-12 {
                    for x in &mut nv {
                        *x /= n;
                    }
                    v = nv;
                } else {
                    break;
                }
            }
            // Sign-align deterministically to first significant component.
            if let Some(&first_sig) = v.iter().find(|&&x| x.abs() > 1e-6) {
                if first_sig < 0.0 {
                    for x in &mut v {
                        *x = -*x;
                    }
                }
            }
            dirs.push(v);
            let mut o_sq = 0.0_f64;
            for r in 0..d_model {
                for c in row_start..row_end.min(o_sh[1]) {
                    let val = o_f64[r * o_sh[1] + c];
                    o_sq += val * val;
                }
            }
            if !o_sq.is_finite() {
                return Err(format!(
                    "MohHeadGate::from_gqa_weights encountered non-finite o_proj weight in slot {s}"
                ));
            }
            log_energies.push((o_sq.sqrt() + 1e-6).ln());
        }
        // Normalize logit amplitude across linear and MLP routers so step-0
        // routing weights remain well-conditioned instead of saturating softmax.
        let init_scale = match config.router.mlp_hidden {
            Some(r) => 0.05 / (r.max(1) as f64).sqrt(),
            None => 0.05,
        };
        gate.router.init_from_directions(&dirs, init_scale)?;
        if config.router.use_bias {
            let mean_le = log_energies.iter().sum::<f64>() / (slots.max(1) as f64);
            let b_vals: Vec<T> = log_energies
                .iter()
                .map(|&le| <T as FloatElement>::from_f64((le - mean_le) * 0.05))
                .collect();
            let backend = B::default();
            let req_grad = gate
                .router
                .gate
                .bias
                .as_ref()
                .is_some_and(|b| b.grad.is_some());
            gate.router.gate.bias = Some(
                Var::new(
                    Tensor::from_slice_on([slots], &b_vals, &backend).map_err(|e| e.to_string())?,
                    req_grad,
                )
                .map_err(|e| e.to_string())?,
            );
        }
        Ok(gate)
    }

    /// Compute differentiable per-head routing weights `[batch, seq_len, n_heads, 1]`
    /// and sparse single-token active KV groups for `x: [batch, seq_len, d_model]`.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] on invalid rank, non-finite logits, or backend failure.
    pub fn compute_head_weights(
        &self,
        x: &Var<T, B>,
    ) -> Result<MohHeadDecision<T, B>, ModuleError<B::Error>>
    where
        B::Error: From<BackendError>,
    {
        let shape = x.tensor.shape();
        if shape.len() != 3 {
            return Err(ModuleError::InvalidRank {
                module: "MohHeadGate",
                expected: "3",
                actual: shape.len(),
            });
        }
        let batch = shape[0];
        let seq = shape[1];
        let backend = B::default();

        let dec = self.router.route(x)?;
        let shared_slots = self.config.num_shared_heads;
        let routed_slots = self.config.router.num_slots;
        let total_slots = shared_slots + routed_slots;
        let alpha = self.router.config.soft_to_sparse_alpha;
        let soft_scale = if self.router.config.score_kind == RouterScoreKind::Softmax
            && self.router.config.norm_topk_prob
            && alpha < 1.0 - 1e-12
            && routed_slots > self.config.top_k_routed
            && self.config.top_k_routed > 0
        {
            (1.0 - alpha)
                * (<f64 as FloatElement>::from_count(routed_slots)
                    / <f64 as FloatElement>::from_count(self.config.top_k_routed))
                + alpha
        } else {
            1.0
        };
        let base_scaled = coeus_autograd::mul(&dec.weights, &self.routed_scale)?;
        let scaled_routed = if (soft_scale - 1.0).abs() > 1e-12 {
            let ss_v = Var::new(
                Tensor::full_on([1], <T as FloatElement>::from_f64(soft_scale), &backend)?,
                false,
            )?;
            coeus_autograd::mul(&base_scaled, &ss_v)?
        } else {
            base_scaled
        };

        // Place routed slots into `[shared_slots..total_slots]` via constant matmul
        // and add fixed shared weights into `[0..shared_slots]` (universal autograd
        // across CPU, WGPU, and Metal with zero `CpuAddressableStorageMut` requirement).
        let slot_weights = if shared_slots > 0 {
            let mut place = vec![T::ZERO; routed_slots * total_slots];
            for r in 0..routed_slots {
                place[r * total_slots + (shared_slots + r)] = T::ONE;
            }
            let place_v = Var::new(
                Tensor::from_slice_on([routed_slots, total_slots], &place, &backend)?,
                false,
            )?;
            let routed_placed = coeus_autograd::matmul(&scaled_routed, &place_v)?;
            let mut shared_vec = vec![T::ZERO; total_slots];
            let s_val = <T as FloatElement>::from_f64(self.config.shared_weight_scale);
            for slot in shared_vec.iter_mut().take(shared_slots) {
                *slot = s_val;
            }
            let shared_v = Var::new(
                Tensor::from_slice_on([1, 1, total_slots], &shared_vec, &backend)?,
                false,
            )?;
            coeus_autograd::add(&routed_placed, &shared_v)?
        } else {
            scaled_routed
        };

        let n_rep = self.n_heads / self.n_kv_heads;
        let head_weights = if self.config.route_by_kv_group && n_rep > 1 {
            let sw4 = coeus_autograd::reshape(&slot_weights, [batch, seq, self.n_kv_heads, 1])?;
            let zeros = Var::new(Tensor::zeros_on([1, 1, 1, n_rep], &backend)?, false)?;
            let expanded = coeus_autograd::add(&sw4, &zeros)?;
            coeus_autograd::reshape(&expanded, [batch, seq, self.n_heads, 1])?
        } else {
            coeus_autograd::reshape(&slot_weights, [batch, seq, self.n_heads, 1])?
        };

        let mut active_kv_groups = Vec::new();
        let mut single_token_head_weights = Vec::new();
        if batch == 1 && seq == 1 {
            let r_scale = self
                .routed_scale
                .tensor
                .to_vec()?
                .first()
                .map_or(1.0, |&v| <T as NumericElement>::to_f64(v));
            single_token_head_weights = vec![0.0_f64; self.n_heads];
            let soft_blend = self.router.config.soft_to_sparse_alpha < 1.0 - 1e-12;
            if self.config.route_by_kv_group {
                for g in 0..shared_slots {
                    active_kv_groups.push(g);
                    for r in 0..n_rep {
                        single_token_head_weights[g * n_rep + r] = self.config.shared_weight_scale;
                    }
                }
                if soft_blend {
                    let w_host = dec.weights.tensor.to_vec()?;
                    for (slot, &w_val) in
                        w_host.iter().enumerate().take(self.config.router.num_slots)
                    {
                        let wt = <T as NumericElement>::to_f64(w_val);
                        if wt.abs() > 1e-12 {
                            let g = shared_slots + slot;
                            active_kv_groups.push(g);
                            for r in 0..n_rep {
                                single_token_head_weights[g * n_rep + r] =
                                    wt * r_scale * soft_scale;
                            }
                        }
                    }
                } else {
                    for (&slot, &wt) in dec.active_slots[0].iter().zip(dec.active_weights[0].iter())
                    {
                        let g = shared_slots + slot;
                        active_kv_groups.push(g);
                        for r in 0..n_rep {
                            single_token_head_weights[g * n_rep + r] = wt * r_scale;
                        }
                    }
                }
                active_kv_groups.sort_unstable();
                active_kv_groups.dedup();
            } else {
                let mut kv_seen = vec![false; self.n_kv_heads];
                for h in 0..shared_slots {
                    single_token_head_weights[h] = self.config.shared_weight_scale;
                    kv_seen[h / n_rep] = true;
                }
                if soft_blend {
                    let w_host = dec.weights.tensor.to_vec()?;
                    for (slot, &w_val) in
                        w_host.iter().enumerate().take(self.config.router.num_slots)
                    {
                        let wt = <T as NumericElement>::to_f64(w_val);
                        if wt.abs() > 1e-12 {
                            let h = shared_slots + slot;
                            single_token_head_weights[h] = wt * r_scale * soft_scale;
                            kv_seen[h / n_rep] = true;
                        }
                    }
                } else {
                    for (&slot, &wt) in dec.active_slots[0].iter().zip(dec.active_weights[0].iter())
                    {
                        let h = shared_slots + slot;
                        single_token_head_weights[h] = wt * r_scale;
                        kv_seen[h / n_rep] = true;
                    }
                }
                for (g, &used) in kv_seen.iter().enumerate() {
                    if used {
                        active_kv_groups.push(g);
                    }
                }
            }
        }

        let active_head_ratio = self.config.active_head_ratio(self.n_heads, self.n_kv_heads);

        Ok(MohHeadDecision {
            head_weights,
            active_kv_groups,
            single_token_head_weights,
            active_head_ratio,
            z_loss: dec.z_loss,
            balance_loss: dec.balance_loss,
            metrics: dec.metrics,
        })
    }

    /// Update the auxiliary-loss-free dynamic load-balance bias from observed slot loads.
    pub fn update_load_balance_bias(&mut self, slot_loads: &[f64]) {
        self.router.update_load_balance_bias(slot_loads);
    }

    /// Set `requires_grad` on all trainable gate parameters.
    ///
    /// # Errors
    ///
    /// Returns an error string if updating gradient state fails.
    pub fn set_requires_grad(&mut self, requires_grad: bool) -> Result<(), String> {
        self.router.set_requires_grad(requires_grad)?;
        self.routed_scale =
            Var::new(self.routed_scale.tensor.clone(), requires_grad).map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Collect all trainable parameters.
    #[must_use]
    pub fn parameters(&self) -> Vec<Var<T, B>> {
        let mut p = self.router.parameters();
        p.push(self.routed_scale.clone());
        p
    }

    /// Collect named trainable parameters with `prefix`.
    #[must_use]
    pub fn named_parameters(&self, prefix: &str) -> Vec<Parameter<T, B>> {
        let mut p = self.router.named_parameters(prefix);
        p.push(Parameter::new(
            self.routed_scale.clone(),
            format!("{prefix}.routed_scale"),
        ));
        p
    }

    /// Collect mutable references to trainable [`Var`]s in canonical order.
    pub fn push_trainable_vars_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Var<T, B>>) {
        self.router.push_trainable_vars_mut(out);
        out.push(&mut self.routed_scale);
    }

    /// Write updated trainable parameters back into this gate.
    pub fn load_parameters(&mut self, params: &[Var<T, B>]) {
        let r_len = self.router.parameters().len();
        self.router.load_parameters(&params[..r_len]);
        if let Some(scale) = params.get(r_len) {
            self.routed_scale = scale.clone();
        }
    }

    /// Total scalar parameter count inside this head gate.
    #[must_use]
    pub fn numel(&self) -> usize {
        self.router.numel() + self.routed_scale.tensor.numel()
    }
}
