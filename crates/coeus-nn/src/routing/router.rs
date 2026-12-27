use super::{
    select_top_k_slots_host, RouterConfig, RouterScoreKind, RouterStabilityMetrics, RoutingDecision,
};
use crate::activation::{sigmoid, silu, tanh};
use crate::linear::Linear;
use crate::module::{prefixed_parameters, Module, ModuleError};
use crate::normalization::RMSNorm;
use coeus_autograd::{Parameter, Var};
use coeus_core::{BackendError, Float, FloatElement, MoiraiBackend, NumericElement};
use coeus_tensor::Tensor;
use tyche_core::{Counter, Seed, SplitMix64 as TycheSplitMix64, UserDomain};

const ROUTER_INIT_DOMAIN_TAG: u64 = u64::from_le_bytes(*b"cnnrout1");
type RouterInitStream = Counter<UserDomain<ROUTER_INIT_DOMAIN_TAG>, TycheSplitMix64>;

type AuxLossPair<T, B> = (Var<T, B>, f64);

fn make_linear<T, B>(
    in_dim: usize,
    out_dim: usize,
    use_bias: bool,
    seed: u64,
    stream_off: u64,
    backend: &B,
) -> Result<Linear<T, B>, String>
where
    T: Float + FloatElement + coeus_cpu::RealScalar,
    B: coeus_ops::BackendOps<T> + Default,
{
    let tyche_seed = Seed::new(seed);
    let scale = 0.02 / <f64 as FloatElement>::from_count(in_dim).sqrt();
    let total = out_dim * in_dim;
    let mut w_vals = Vec::with_capacity(total);
    for draw in 0..total {
        let u = RouterInitStream::unit::<f64>(tyche_seed, stream_off, draw as u64) * 2.0 - 1.0;
        w_vals.push(<T as FloatElement>::from_f64(u * scale));
    }
    let weight = Var::new(
        Tensor::from_slice_on([out_dim, in_dim], &w_vals, backend).map_err(|e| e.to_string())?,
        true,
    )
    .map_err(|e| e.to_string())?;
    let bias = if use_bias {
        Some(
            Var::new(
                Tensor::zeros_on([out_dim], backend).map_err(|e| e.to_string())?,
                true,
            )
            .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    Ok(Linear { weight, bias })
}

fn silu_f64(x: f64) -> f64 {
    if x >= 0.0 {
        x / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        x * (e / (1.0 + e))
    }
}

/// Monomorphized, stability-hardened sparse top-K router shared by MoH and MoE.
///
/// Supports optional 2-layer SiLU bottleneck MLP (`mlp_hidden`), learnable biases
/// (`use_bias`), activation-norm difficulty feature (`use_norm_feature`),
/// soft-to-sparse annealing (`soft_to_sparse_alpha`), and pretrained-geometry
/// initialization (`init_from_directions`).
#[derive(Clone)]
pub struct SparseRouter<
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + Default = MoiraiBackend,
> {
    /// Router configuration.
    pub config: RouterConfig,
    /// Optional pre-router RMSNorm guarding against long-context activation drift.
    pub pre_norm: Option<RMSNorm<T, B>>,
    /// Optional bottleneck first layer (`d_model -> mlp_hidden`) when `config.mlp_hidden.is_some()`.
    pub mlp_up: Option<Linear<T, B>>,
    /// Gating projection (`d_model -> num_slots` when linear, or `mlp_hidden -> num_slots` when MLP).
    pub gate: Linear<T, B>,
    /// Optional per-slot weights (`[num_slots]`) multiplying `ln(rms(x) + norm_eps)`
    /// added to each slot logit so activation norm can shift relative Softmax preferences.
    pub norm_feature_weight: Option<Var<T, B>>,
    /// Non-differentiable DeepSeek-V3 load-balancing bias (`len == num_slots`).
    pub load_balance_bias: Vec<f64>,
}

impl<T: Float + FloatElement + coeus_cpu::RealScalar, B: coeus_ops::BackendOps<T> + Default>
    SparseRouter<T, B>
{
    /// Construct a deterministic small-init [`SparseRouter`] (`d_model -> config.num_slots`).
    ///
    /// # Errors
    ///
    /// Returns an error string if configuration validation or tensor allocation fails.
    pub fn new(d_model: usize, config: RouterConfig, seed: u64) -> Result<Self, String> {
        config.validate()?;
        if d_model == 0 {
            return Err("SparseRouter requires d_model >= 1".to_owned());
        }
        let backend = B::default();
        let pre_norm = if config.pre_norm {
            Some(RMSNorm::<T, B>::new(d_model, config.norm_eps).map_err(|e| e.to_string())?)
        } else {
            None
        };
        let (mlp_up, gate) = match config.mlp_hidden {
            Some(r) => (
                Some(make_linear(d_model, r, config.use_bias, seed, 1, &backend)?),
                make_linear(r, config.num_slots, config.use_bias, seed, 2, &backend)?,
            ),
            None => (
                None,
                make_linear(
                    d_model,
                    config.num_slots,
                    config.use_bias,
                    seed,
                    0,
                    &backend,
                )?,
            ),
        };
        let norm_feature_weight = if config.use_norm_feature {
            Some(
                Var::new(
                    Tensor::zeros_on([config.num_slots], &backend).map_err(|e| e.to_string())?,
                    true,
                )
                .map_err(|e| e.to_string())?,
            )
        } else {
            None
        };
        let load_balance_bias = vec![0.0_f64; config.num_slots];
        Ok(Self {
            config,
            pre_norm,
            mlp_up,
            gate,
            norm_feature_weight,
            load_balance_bias,
        })
    }

    /// Initialize router gating weights from pretrained slot direction vectors
    /// (`directions.len() == config.num_slots`, each of length `d_model`).
    ///
    /// For linear routers, sets `gate.weight[s] = scale * unit(directions[s])`.
    /// For 2-layer SiLU MLP routers, projects each unit direction through `mlp_up`
    /// and sets `gate.weight[s] = scale * unit(silu(W1 d_s + b1))`.
    ///
    /// # Errors
    ///
    /// Returns an error string on dimension mismatch or tensor allocation failure.
    pub fn init_from_directions(
        &mut self,
        directions: &[Vec<f64>],
        scale: f64,
    ) -> Result<(), String> {
        let slots = self.config.num_slots;
        if directions.len() != slots {
            return Err(format!(
                "init_from_directions expected {slots} directions, got {}",
                directions.len()
            ));
        }
        let d_model = self.mlp_up.as_ref().map_or_else(
            || self.gate.weight.tensor.shape()[1],
            |u| u.weight.tensor.shape()[1],
        );
        if !scale.is_finite() {
            return Err("init_from_directions scale must be finite".to_owned());
        }
        let backend = B::default();
        if let Some(ref mut up) = self.mlp_up {
            let r = up.weight.tensor.shape()[0];
            let mut w1 = vec![T::ZERO; r * d_model];
            // Validate every slot direction length up front.
            let mut unit_dirs: Vec<Vec<f64>> = Vec::with_capacity(slots);
            for (s, d_vec) in directions.iter().enumerate() {
                if d_vec.len() != d_model {
                    return Err(format!(
                        "direction[{s}] len {} != d_model {d_model}",
                        d_vec.len()
                    ));
                }
                let norm = d_vec.iter().map(|v| v * v).sum::<f64>().sqrt();
                if norm > 1e-12 {
                    unit_dirs.push(d_vec.iter().map(|&x| x / norm).collect());
                } else {
                    let mut fallback = vec![0.0_f64; d_model];
                    fallback[s % d_model] = 1.0;
                    unit_dirs.push(fallback);
                }
            }
            // Build `r` orthonormalized rows spanning ALL directions (even when `r < slots`,
            // blend all directions with deterministic sign-alternating Fourier weights so
            // no slot `s >= r` collapses to zero).
            let mut w1_f64 = vec![0.0_f64; r * d_model];
            for row in 0..r {
                let mut acc = vec![0.0_f64; d_model];
                if r >= slots {
                    let src = &unit_dirs[row % slots];
                    let sign = if (row / slots).is_multiple_of(2) {
                        1.0
                    } else {
                        -1.0
                    };
                    for c in 0..d_model {
                        acc[c] = sign * src[c];
                    }
                } else {
                    for (s, src) in unit_dirs.iter().enumerate() {
                        let phase = ((row + 1) * (s + 1)) as f64 * std::f64::consts::PI
                            / ((slots + 1) as f64);
                        let coeff = phase.cos();
                        for c in 0..d_model {
                            acc[c] += coeff * src[c];
                        }
                    }
                }
                // Modified Gram-Schmidt against earlier rows for conditioning.
                for prev in 0..row {
                    let dot: f64 = (0..d_model)
                        .map(|c| acc[c] * w1_f64[prev * d_model + c])
                        .sum();
                    for c in 0..d_model {
                        acc[c] -= dot * w1_f64[prev * d_model + c];
                    }
                }
                let n = acc.iter().map(|v| v * v).sum::<f64>().sqrt();
                if n > 1e-12 {
                    for c in 0..d_model {
                        w1_f64[row * d_model + c] = acc[c] / n;
                    }
                } else {
                    w1_f64[row * d_model + (row % d_model)] = 1.0;
                }
            }
            for (dst, &src) in w1.iter_mut().zip(w1_f64.iter()) {
                *dst = <T as FloatElement>::from_f64(src);
            }
            up.weight = Var::new(
                Tensor::from_slice_on([r, d_model], &w1, &backend).map_err(|e| e.to_string())?,
                up.weight.grad.is_some(),
            )
            .map_err(|e| e.to_string())?;
            let b1_f64: Vec<f64> = match up.bias {
                Some(ref b) => b
                    .tensor
                    .to_vec()
                    .map_err(|e| e.to_string())?
                    .into_iter()
                    .map(<T as NumericElement>::to_f64)
                    .collect(),
                None => vec![0.0_f64; r],
            };
            let mut w2 = vec![T::ZERO; slots * r];
            for (s, d_vec) in unit_dirs.iter().enumerate() {
                let mut h = vec![0.0_f64; r];
                for row in 0..r {
                    let mut acc = b1_f64.get(row).copied().unwrap_or(0.0);
                    for c in 0..d_model {
                        acc += w1_f64[row * d_model + c] * d_vec[c];
                    }
                    h[row] = silu_f64(acc);
                }
                let h_norm = h.iter().map(|v| v * v).sum::<f64>().sqrt();
                if h_norm > 1e-12 {
                    for row in 0..r {
                        w2[s * r + row] = <T as FloatElement>::from_f64(scale * h[row] / h_norm);
                    }
                }
            }
            self.gate.weight = Var::new(
                Tensor::from_slice_on([slots, r], &w2, &backend).map_err(|e| e.to_string())?,
                self.gate.weight.grad.is_some(),
            )
            .map_err(|e| e.to_string())?;
        } else {
            let mut w = vec![T::ZERO; slots * d_model];
            for (s, d_vec) in directions.iter().enumerate() {
                if d_vec.len() != d_model {
                    return Err(format!(
                        "direction[{s}] len {} != d_model {d_model}",
                        d_vec.len()
                    ));
                }
                let norm = d_vec.iter().map(|v| v * v).sum::<f64>().sqrt();
                if norm > 1e-12 {
                    for c in 0..d_model {
                        w[s * d_model + c] = <T as FloatElement>::from_f64(scale * d_vec[c] / norm);
                    }
                }
            }
            self.gate.weight = Var::new(
                Tensor::from_slice_on([slots, d_model], &w, &backend).map_err(|e| e.to_string())?,
                self.gate.weight.grad.is_some(),
            )
            .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// Update the soft-to-sparse annealing mix clamped to `[0.0, 1.0]`.
    pub fn set_soft_to_sparse_alpha(&mut self, alpha: f64) {
        if alpha.is_finite() {
            self.config.soft_to_sparse_alpha = alpha.clamp(0.0, 1.0);
        }
    }

    /// Compute stabilized sparse routing weights, top-K active slots, z-loss, and
    /// Switch load-balancing loss for `x: [batch, seq_len, d_model]`.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] on invalid rank, non-finite router logits, or backend error.
    pub fn route(&self, x: &Var<T, B>) -> Result<RoutingDecision<T, B>, ModuleError<B::Error>>
    where
        B::Error: From<BackendError>,
    {
        let shape = x.tensor.shape();
        if shape.len() != 3 {
            return Err(ModuleError::InvalidRank {
                module: "SparseRouter",
                expected: "3",
                actual: shape.len(),
            });
        }
        let batch = shape[0];
        let seq = shape[1];
        let num_tokens = batch * seq;
        let num_slots = self.config.num_slots;
        let top_k = self.config.top_k;
        let backend = B::default();

        let normed_opt;
        let gate_in = if let Some(ref norm) = self.pre_norm {
            normed_opt = norm.forward(x)?;
            &normed_opt
        } else {
            x
        };

        let mid_opt;
        let proj_in = if let Some(ref up) = self.mlp_up {
            let h = up.forward(gate_in)?;
            mid_opt = silu(&h)?;
            &mid_opt
        } else {
            gate_in
        };

        let mut raw_logits = self.gate.forward(proj_in)?;
        if let Some(ref nfw) = self.norm_feature_weight {
            let sq = coeus_autograd::mul(x, x)?;
            let mean_sq = coeus_autograd::mean_axis(&sq, 2)?;
            let eps_v = Var::new(
                Tensor::full_on(
                    [1],
                    <T as FloatElement>::from_f64(self.config.norm_eps),
                    &backend,
                )?,
                false,
            )?;
            let var_eps = coeus_autograd::add(&mean_sq, &eps_v)?;
            let rms = coeus_autograd::sqrt(&var_eps)?;
            let rms_safe = coeus_autograd::add(&rms, &eps_v)?;
            let ln_rms = coeus_autograd::log(&rms_safe)?;
            let nfw_3d = coeus_autograd::reshape(nfw, [1, 1, num_slots])?;
            let feat = coeus_autograd::mul(&ln_rms, &nfw_3d)?;
            raw_logits = coeus_autograd::add(&raw_logits, &feat)?;
        }

        let logits = if let Some(cap) = self.config.logit_softcap {
            let inv_cap = Var::new(
                Tensor::full_on([1], <T as FloatElement>::from_f64(1.0 / cap), &backend)?,
                false,
            )?;
            let cap_v = Var::new(
                Tensor::full_on([1], <T as FloatElement>::from_f64(cap), &backend)?,
                false,
            )?;
            let scaled = coeus_autograd::mul(&raw_logits, &inv_cap)?;
            let squashed = tanh(&scaled)?;
            coeus_autograd::mul(&squashed, &cap_v)?
        } else {
            raw_logits
        };

        let logits_host = logits.tensor.to_vec()?;
        let mut max_abs_logit = 0.0_f64;
        let mut row_max = vec![f64::NEG_INFINITY; num_tokens];
        for t in 0..num_tokens {
            let row = &logits_host[t * num_slots..(t + 1) * num_slots];
            let mut m = f64::NEG_INFINITY;
            for &v in row {
                let f = <T as NumericElement>::to_f64(v);
                if !f.is_finite() {
                    return Err(ModuleError::Backend {
                        module: "SparseRouter",
                        source: BackendError::Storage {
                            operation: "SparseRouter::route",
                            reason: format!("non-finite router logit detected: {f}"),
                        }
                        .into(),
                    });
                }
                let a = f.abs();
                if a > max_abs_logit {
                    max_abs_logit = a;
                }
                if f > m {
                    m = f;
                }
            }
            row_max[t] = m;
        }

        let probs = match self.config.score_kind {
            RouterScoreKind::Softmax => coeus_autograd::softmax(&logits, 2)?,
            RouterScoreKind::Sigmoid => sigmoid(&logits)?,
        };
        let raw_probs = probs.clone();
        let probs_host_raw = probs.tensor.to_vec()?;
        let probs_f64: Vec<f64> = probs_host_raw
            .iter()
            .map(|&v| <T as NumericElement>::to_f64(v))
            .collect();

        let (active_slots, active_weights, slot_loads, load_cv, entropy) = select_top_k_slots_host(
            &probs_f64,
            &self.load_balance_bias,
            num_tokens,
            num_slots,
            top_k,
            self.config.norm_topk_prob,
        );

        let mut mask_vals = vec![T::ZERO; num_tokens * num_slots];
        for (t, slots) in active_slots.iter().enumerate() {
            for &s in slots {
                mask_vals[t * num_slots + s] = T::ONE;
            }
        }
        let mask_v = Var::new(
            Tensor::from_slice_on([batch, seq, num_slots], &mask_vals, &backend)?,
            false,
        )?;
        let masked = coeus_autograd::mul(&probs, &mask_v)?;
        let sparse_weights = if self.config.norm_topk_prob {
            let masked_2d = coeus_autograd::reshape(&masked, [num_tokens, num_slots])?;
            let sum_2d = coeus_autograd::sum_axis(&masked_2d, 1)?;
            let eps_v = Var::new(
                Tensor::full_on([1], <T as FloatElement>::from_f64(1e-6), &backend)?,
                false,
            )?;
            let denom_2d = coeus_autograd::add(&sum_2d, &eps_v)?;
            let denom_3d = coeus_autograd::reshape(&denom_2d, [batch, seq, 1])?;
            coeus_autograd::div(&masked, &denom_3d)?
        } else {
            masked
        };

        let alpha = self.config.soft_to_sparse_alpha;
        let weights = if alpha >= 1.0 - 1e-12 {
            sparse_weights
        } else if alpha <= 1e-12 {
            raw_probs.clone()
        } else {
            let a_v = Var::new(
                Tensor::full_on([1], <T as FloatElement>::from_f64(alpha), &backend)?,
                false,
            )?;
            let oa_v = Var::new(
                Tensor::full_on([1], <T as FloatElement>::from_f64(1.0 - alpha), &backend)?,
                false,
            )?;
            let s_part = coeus_autograd::mul(&sparse_weights, &a_v)?;
            let d_part = coeus_autograd::mul(&raw_probs, &oa_v)?;
            coeus_autograd::add(&s_part, &d_part)?
        };

        let grad_enabled = coeus_autograd::is_grad_enabled();
        let (z_loss, z_loss_value) = if grad_enabled && self.config.z_loss_weight > 0.0 {
            self.compute_z_loss(&logits, &row_max, num_tokens, num_slots, &backend)?
        } else {
            (Var::new(Tensor::zeros_on([1], &backend)?, false)?, 0.0)
        };
        let (balance_loss, balance_loss_value) =
            if grad_enabled && self.config.balance_loss_weight > 0.0 {
                self.compute_balance_loss(&probs, &slot_loads, num_tokens, num_slots, &backend)?
            } else {
                (Var::new(Tensor::zeros_on([1], &backend)?, false)?, 0.0)
            };

        Ok(RoutingDecision {
            weights,
            raw_probs,
            active_slots,
            active_weights,
            z_loss,
            balance_loss,
            metrics: RouterStabilityMetrics {
                slot_loads,
                load_cv,
                entropy,
                max_abs_logit,
                z_loss_value,
                balance_loss_value,
            },
        })
    }

    fn compute_z_loss(
        &self,
        logits: &Var<T, B>,
        row_max: &[f64],
        num_tokens: usize,
        num_slots: usize,
        backend: &B,
    ) -> Result<AuxLossPair<T, B>, ModuleError<B::Error>> {
        let logits_2d = coeus_autograd::reshape(logits, [num_tokens, num_slots])?;
        let m_vals: Vec<T> = row_max
            .iter()
            .map(|&m| <T as FloatElement>::from_f64(m))
            .collect();
        let m_v = Var::new(
            Tensor::from_slice_on([num_tokens, 1], &m_vals, backend)?,
            false,
        )?;
        let shifted = coeus_autograd::sub(&logits_2d, &m_v)?;
        let exps = coeus_autograd::exp(&shifted)?;
        let sum_exp = coeus_autograd::sum_axis(&exps, 1)?;
        let log_sum = coeus_autograd::log(&sum_exp)?;
        let lse = coeus_autograd::add(&log_sum, &m_v)?;
        let lse_sq = coeus_autograd::mul(&lse, &lse)?;
        let mean_sq = coeus_autograd::mean(&lse_sq)?;
        let w_v = Var::new(
            Tensor::full_on(
                [1],
                <T as FloatElement>::from_f64(self.config.z_loss_weight),
                backend,
            )?,
            false,
        )?;
        let zl = coeus_autograd::mul(&mean_sq, &w_v)?;
        let zv = zl
            .tensor
            .to_vec()?
            .first()
            .map_or(0.0, |&v| <T as NumericElement>::to_f64(v));
        Ok((zl, zv))
    }

    fn compute_balance_loss(
        &self,
        probs: &Var<T, B>,
        slot_loads: &[f64],
        num_tokens: usize,
        num_slots: usize,
        backend: &B,
    ) -> Result<AuxLossPair<T, B>, ModuleError<B::Error>> {
        let probs_2d = coeus_autograd::reshape(probs, [num_tokens, num_slots])?;
        let mean_p = coeus_autograd::mean_axis(&probs_2d, 0)?;
        let f_vals: Vec<T> = slot_loads
            .iter()
            .map(|&f| <T as FloatElement>::from_f64(f))
            .collect();
        let f_v = Var::new(
            Tensor::from_slice_on([1, num_slots], &f_vals, backend)?,
            false,
        )?;
        let prod = coeus_autograd::mul(&mean_p, &f_v)?;
        let dot = coeus_autograd::sum(&prod)?;
        let scale = <f64 as FloatElement>::from_count(num_slots) * self.config.balance_loss_weight;
        let s_v = Var::new(
            Tensor::full_on([1], <T as FloatElement>::from_f64(scale), backend)?,
            false,
        )?;
        let bl = coeus_autograd::mul(&dot, &s_v)?;
        let bv = bl
            .tensor
            .to_vec()?
            .first()
            .map_or(0.0, |&v| <T as NumericElement>::to_f64(v));
        Ok((bl, bv))
    }

    /// DeepSeek-V3 auxiliary-loss-free dynamic load-balance bias update.
    pub fn update_load_balance_bias(&mut self, slot_loads: &[f64]) {
        if self.config.bias_update_rate <= 0.0 || slot_loads.len() != self.config.num_slots {
            return;
        }
        let target = 1.0 / <f64 as FloatElement>::from_count(self.config.num_slots);
        let rate = self.config.bias_update_rate;
        let clamp = self.config.bias_clamp;
        for (bias, &load) in self.load_balance_bias.iter_mut().zip(slot_loads.iter()) {
            if !load.is_finite() {
                continue;
            }
            let rel_err = ((target - load) / target).clamp(-1.0, 1.0);
            if rel_err.abs() > 1e-6 {
                *bias = (*bias + rate * rel_err).clamp(-clamp, clamp);
            }
        }
    }

    /// Set `requires_grad` on all trainable router parameters.
    ///
    /// # Errors
    ///
    /// Returns an error string if creating gradient buffers fails.
    pub fn set_requires_grad(&mut self, requires_grad: bool) -> Result<(), String> {
        if let Some(ref mut norm) = self.pre_norm {
            norm.weight =
                Var::new(norm.weight.tensor.clone(), requires_grad).map_err(|e| e.to_string())?;
        }
        if let Some(ref mut up) = self.mlp_up {
            up.weight =
                Var::new(up.weight.tensor.clone(), requires_grad).map_err(|e| e.to_string())?;
            if let Some(ref mut b) = up.bias {
                *b = Var::new(b.tensor.clone(), requires_grad).map_err(|e| e.to_string())?;
            }
        }
        self.gate.weight =
            Var::new(self.gate.weight.tensor.clone(), requires_grad).map_err(|e| e.to_string())?;
        if let Some(ref mut b) = self.gate.bias {
            *b = Var::new(b.tensor.clone(), requires_grad).map_err(|e| e.to_string())?;
        }
        if let Some(ref mut nfw) = self.norm_feature_weight {
            *nfw = Var::new(nfw.tensor.clone(), requires_grad).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// Collect all trainable parameters of this router.
    #[must_use]
    pub fn parameters(&self) -> Vec<Var<T, B>> {
        let mut out = Vec::new();
        if let Some(ref norm) = self.pre_norm {
            out.extend(norm.parameters());
        }
        if let Some(ref up) = self.mlp_up {
            out.extend(up.parameters());
        }
        out.extend(self.gate.parameters());
        if let Some(ref nfw) = self.norm_feature_weight {
            out.push(nfw.clone());
        }
        out
    }

    /// Collect named trainable parameters with `prefix`.
    #[must_use]
    pub fn named_parameters(&self, prefix: &str) -> Vec<Parameter<T, B>> {
        let mut out = Vec::new();
        if let Some(ref norm) = self.pre_norm {
            out.extend(prefixed_parameters(&format!("{prefix}.pre_norm"), norm));
        }
        if let Some(ref up) = self.mlp_up {
            out.extend(prefixed_parameters(&format!("{prefix}.mlp_up"), up));
        }
        out.extend(prefixed_parameters(&format!("{prefix}.gate"), &self.gate));
        if let Some(ref nfw) = self.norm_feature_weight {
            out.push(Parameter::new(
                nfw.clone(),
                format!("{prefix}.norm_feature_weight"),
            ));
        }
        out
    }

    /// Collect mutable references to trainable [`Var`]s in canonical order.
    pub fn push_trainable_vars_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Var<T, B>>) {
        if let Some(ref mut norm) = self.pre_norm {
            out.push(&mut norm.weight);
        }
        if let Some(ref mut up) = self.mlp_up {
            out.push(&mut up.weight);
            if let Some(ref mut b) = up.bias {
                out.push(b);
            }
        }
        out.push(&mut self.gate.weight);
        if let Some(ref mut b) = self.gate.bias {
            out.push(b);
        }
        if let Some(ref mut nfw) = self.norm_feature_weight {
            out.push(nfw);
        }
    }

    /// Write updated trainable parameters back into this router.
    pub fn load_parameters(&mut self, params: &[Var<T, B>]) {
        let mut cursor = 0usize;
        if let Some(ref mut norm) = self.pre_norm {
            let n = norm.parameters().len();
            norm.load_parameters(&params[cursor..cursor + n]);
            cursor += n;
        }
        if let Some(ref mut up) = self.mlp_up {
            let n = up.parameters().len();
            up.load_parameters(&params[cursor..cursor + n]);
            cursor += n;
        }
        let g_len = self.gate.parameters().len();
        self.gate.load_parameters(&params[cursor..cursor + g_len]);
        cursor += g_len;
        if let Some(ref mut nfw) = self.norm_feature_weight {
            if let Some(v) = params.get(cursor) {
                *nfw = v.clone();
            }
        }
    }

    /// Total scalar parameter count inside this router.
    #[must_use]
    pub fn numel(&self) -> usize {
        let up_n = self.mlp_up.as_ref().map_or(0, |u| {
            u.weight.tensor.numel() + u.bias.as_ref().map_or(0, |b| b.tensor.numel())
        });
        self.pre_norm
            .as_ref()
            .map_or(0, |n| n.weight.tensor.numel())
            + up_n
            + self.gate.weight.tensor.numel()
            + self.gate.bias.as_ref().map_or(0, |b| b.tensor.numel())
            + self
                .norm_feature_weight
                .as_ref()
                .map_or(0, |w| w.tensor.numel())
    }
}
