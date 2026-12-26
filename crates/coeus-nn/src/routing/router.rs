use super::{
    select_top_k_slots_host, RouterConfig, RouterScoreKind, RouterStabilityMetrics, RoutingDecision,
};
use crate::activation::{sigmoid, tanh};
use crate::linear::Linear;
use crate::module::{prefixed_parameters, Module, ModuleError};
use crate::normalization::RMSNorm;
use coeus_autograd::{Parameter, Var};
use coeus_core::{BackendError, Float, FloatElement, MoiraiBackend, NumericElement};
use coeus_tensor::Tensor;

type AuxLossPair<T, B> = (Var<T, B>, f64);

/// Monomorphized, stability-hardened sparse top-K router shared by MoH and MoE.
#[derive(Clone)]
pub struct SparseRouter<
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + Default = MoiraiBackend,
> {
    /// Router configuration.
    pub config: RouterConfig,
    /// Optional pre-router RMSNorm guarding against long-context activation drift.
    pub pre_norm: Option<RMSNorm<T, B>>,
    /// Linear gating projection `d_model -> num_slots` (bias-free).
    pub gate: Linear<T, B>,
    /// Non-differentiable DeepSeek-V3 load-balancing bias (`len == num_slots`).
    pub load_balance_bias: Vec<f64>,
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        const INV: f64 = 1.0 / ((1_u64 << 53) as f64);
        let bits = self.next_u64() >> 11;
        #[allow(clippy::cast_precision_loss)]
        {
            (bits as f64) * INV
        }
    }
}

impl<T: Float + FloatElement + coeus_cpu::RealScalar, B: coeus_ops::BackendOps<T> + Default>
    SparseRouter<T, B>
{
    /// Construct a deterministic small-init [`SparseRouter`] (`d_model -> config.num_slots`).
    ///
    /// Small zero-mean initialization keeps initial routing near-uniform and high-entropy.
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
        let mut rng = SplitMix64(seed);
        let scale = 0.02 / <f64 as FloatElement>::from_count(d_model).sqrt();
        let mut w_vals = Vec::with_capacity(config.num_slots * d_model);
        for _ in 0..(config.num_slots * d_model) {
            let u = rng.next_f64() * 2.0 - 1.0;
            w_vals.push(<T as FloatElement>::from_f64(u * scale));
        }
        let weight = Var::new(
            Tensor::from_slice_on([config.num_slots, d_model], &w_vals, &backend)
                .map_err(|e| e.to_string())?,
            true,
        )
        .map_err(|e| e.to_string())?;
        let gate = Linear { weight, bias: None };
        let load_balance_bias = vec![0.0_f64; config.num_slots];
        Ok(Self {
            config,
            pre_norm,
            gate,
            load_balance_bias,
        })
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

        let raw_logits = self.gate.forward(gate_in)?;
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
        let weights = if self.config.norm_topk_prob {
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

    /// DeepSeek-V3 auxiliary-loss-free dynamic load-balance bias update with
    /// bounded proportional damping near equilibrium.
    ///
    /// Nudges under-utilized slots upward and over-utilized slots downward by up
    /// to `config.bias_update_rate`, tapering smoothly to zero as `load -> target`
    /// to prevent small-batch limit-cycle oscillation, clamped to
    /// `[-config.bias_clamp, +config.bias_clamp]`.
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
        self.gate.weight =
            Var::new(self.gate.weight.tensor.clone(), requires_grad).map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Collect all trainable parameters of this router.
    #[must_use]
    pub fn parameters(&self) -> Vec<Var<T, B>> {
        let mut out = Vec::new();
        if let Some(ref norm) = self.pre_norm {
            out.extend(norm.parameters());
        }
        out.extend(self.gate.parameters());
        out
    }

    /// Collect named trainable parameters with `prefix`.
    #[must_use]
    pub fn named_parameters(&self, prefix: &str) -> Vec<Parameter<T, B>> {
        let mut out = Vec::new();
        if let Some(ref norm) = self.pre_norm {
            out.extend(prefixed_parameters(&format!("{prefix}.pre_norm"), norm));
        }
        out.extend(prefixed_parameters(&format!("{prefix}.gate"), &self.gate));
        out
    }

    /// Collect mutable references to trainable [`Var`]s in canonical order.
    pub fn push_trainable_vars_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Var<T, B>>) {
        if let Some(ref mut norm) = self.pre_norm {
            out.push(&mut norm.weight);
        }
        out.push(&mut self.gate.weight);
        if let Some(ref mut b) = self.gate.bias {
            out.push(b);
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
        self.gate.load_parameters(&params[cursor..]);
    }

    /// Total scalar parameter count inside this router.
    #[must_use]
    pub fn numel(&self) -> usize {
        self.pre_norm
            .as_ref()
            .map_or(0, |n| n.weight.tensor.numel())
            + self.gate.weight.tensor.numel()
            + self.gate.bias.as_ref().map_or(0, |b| b.tensor.numel())
    }
}
