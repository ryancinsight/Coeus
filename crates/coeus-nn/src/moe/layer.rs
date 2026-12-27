use super::cluster::{cluster_dense_swiglu_neurons, gather_expert_from_indices};
use super::expert::{slice_expert_from_dense, SwiGluExpert};
use super::{MoeConfig, MoeMemoryStats, MoeOutput, MoeUpcycleStrategy};
use crate::linear::Linear;
use crate::module::ModuleError;
use crate::routing::SparseRouter;
use coeus_autograd::{Parameter, Var};
use coeus_core::{BackendError, Float, FloatElement, MoiraiBackend, NumericElement};
use coeus_tensor::Tensor;

/// Stability-focused **Sparse Mixture of Experts (MoE)** layer combining
/// always-active shared experts with sparsely routed SwiGLU experts.
#[derive(Clone)]
pub struct SparseMoe<T: Float + FloatElement, B: coeus_ops::BackendOps<T> + Default = MoiraiBackend>
{
    /// MoE architecture & stability configuration.
    pub config: MoeConfig,
    /// Stabilized sparse top-K router (`d_model -> num_routed_experts`).
    pub router: SparseRouter<T, B>,
    /// Always-active shared SwiGLU experts.
    pub shared_experts: Vec<SwiGluExpert<T, B>>,
    /// Sparse routed SwiGLU experts.
    pub routed_experts: Vec<SwiGluExpert<T, B>>,
    /// Trainable scalar multiplier on the routed expert branch (`[1]`).
    pub routed_scale: Var<T, B>,
}

impl<T: Float + FloatElement + coeus_cpu::RealScalar, B: coeus_ops::BackendOps<T> + Default>
    SparseMoe<T, B>
{
    /// Construct a randomly initialized [`SparseMoe`] layer from scratch.
    ///
    /// # Errors
    ///
    /// Returns an error string if config validation or backend initialization fails.
    pub fn new(d_model: usize, config: MoeConfig, seed: u64) -> Result<Self, String>
    where
        B: coeus_ops::RandomInitOps<T>,
    {
        config.validate()?;
        if d_model == 0 {
            return Err("SparseMoe requires d_model >= 1".to_owned());
        }
        let router = SparseRouter::new(d_model, config.router.clone(), seed)?;
        let mut shared_experts = Vec::with_capacity(config.num_shared_experts);
        for s in 0..config.num_shared_experts {
            shared_experts.push(
                SwiGluExpert::new(
                    d_model,
                    config.shared_intermediate_size,
                    seed.wrapping_add(100 + (s as u64).wrapping_mul(17)),
                )
                .map_err(|e| e.to_string())?,
            );
        }
        let mut routed_experts = Vec::with_capacity(config.num_routed_experts);
        for e in 0..config.num_routed_experts {
            routed_experts.push(
                SwiGluExpert::new(
                    d_model,
                    config.expert_intermediate_size,
                    seed.wrapping_add(1000 + (e as u64).wrapping_mul(29)),
                )
                .map_err(|e| e.to_string())?,
            );
        }
        let backend = B::default();
        let routed_scale = Var::new(
            Tensor::full_on(
                [1],
                <T as FloatElement>::from_f64(config.routed_scale_init),
                &backend,
            )
            .map_err(|e| e.to_string())?,
            true,
        )
        .map_err(|e| e.to_string())?;
        Ok(Self {
            config,
            router,
            shared_experts,
            routed_experts,
            routed_scale,
        })
    }

    /// Upcycle a pretrained dense SwiGLU MLP (`gate_proj`, `up_proj`, `down_proj`)
    /// into a stability-hardened [`SparseMoe`] layer.
    ///
    /// Under [`MoeUpcycleStrategy::ReZeroShared`], `shared_experts[0]` receives the
    /// exact pretrained dense weights and `routed_scale` is initialized to `0.0`,
    /// guaranteeing **zero step-0 output drift** while letting routed experts smoothly
    /// specialize during continual distillation.
    ///
    /// # Errors
    ///
    /// Returns an error string if shapes mismatch, config is invalid, or tensor ops fail.
    pub fn from_dense_swiglu(
        gate_proj: &Linear<T, B>,
        up_proj: &Linear<T, B>,
        down_proj: &Linear<T, B>,
        mut config: MoeConfig,
        strategy: MoeUpcycleStrategy,
        seed: u64,
    ) -> Result<Self, String> {
        let g_sh = gate_proj.weight.tensor.shape();
        let u_sh = up_proj.weight.tensor.shape();
        let d_sh = down_proj.weight.tensor.shape();
        if g_sh.len() != 2
            || u_sh != g_sh
            || d_sh.len() != 2
            || d_sh[0] != g_sh[1]
            || d_sh[1] != g_sh[0]
        {
            return Err(format!(
                "incompatible dense SwiGLU shapes: gate={g_sh:?}, up={u_sh:?}, down={d_sh:?}"
            ));
        }
        if gate_proj.bias.is_some() || up_proj.bias.is_some() || down_proj.bias.is_some() {
            return Err(
                "SparseMoe::from_dense_swiglu requires bias-free SwiGLU projections".to_owned(),
            );
        }
        let src_inter = g_sh[0];
        let d_model = g_sh[1];
        if strategy == MoeUpcycleStrategy::ReZeroShared {
            if config.num_shared_experts == 0 {
                return Err(
                    "MoeUpcycleStrategy::ReZeroShared requires num_shared_experts >= 1".to_owned(),
                );
            }
            config.shared_intermediate_size = src_inter;
            config.routed_scale_init = 0.0;
        }
        config.validate()?;

        let backend = B::default();
        let gate_w: Vec<f64> = gate_proj
            .weight
            .tensor
            .to_vec()
            .map_err(|e| e.to_string())?
            .into_iter()
            .map(<T as NumericElement>::to_f64)
            .collect();
        let up_w: Vec<f64> = up_proj
            .weight
            .tensor
            .to_vec()
            .map_err(|e| e.to_string())?
            .into_iter()
            .map(<T as NumericElement>::to_f64)
            .collect();
        let down_w: Vec<f64> = down_proj
            .weight
            .tensor
            .to_vec()
            .map_err(|e| e.to_string())?
            .into_iter()
            .map(<T as NumericElement>::to_f64)
            .collect();

        let mut router = SparseRouter::new(d_model, config.router.clone(), seed)?;
        let (shared_experts, routed_experts) = if strategy == MoeUpcycleStrategy::ClusteredSplit {
            let (shared_lists, routed_lists, centroids) = cluster_dense_swiglu_neurons(
                &gate_w,
                &up_w,
                &down_w,
                d_model,
                src_inter,
                config.num_shared_experts,
                config.shared_intermediate_size,
                config.num_routed_experts,
                config.expert_intermediate_size,
            );
            let mut sh = Vec::with_capacity(shared_lists.len());
            for idxs in &shared_lists {
                sh.push(gather_expert_from_indices(
                    &gate_w, &up_w, &down_w, d_model, src_inter, idxs, &backend,
                )?);
            }
            let mut rt = Vec::with_capacity(routed_lists.len());
            for idxs in &routed_lists {
                rt.push(gather_expert_from_indices(
                    &gate_w, &up_w, &down_w, d_model, src_inter, idxs, &backend,
                )?);
            }
            router.init_from_directions(&centroids, 0.5)?;
            (sh, rt)
        } else {
            let mut shared_experts = Vec::with_capacity(config.num_shared_experts);
            for s in 0..config.num_shared_experts {
                if strategy == MoeUpcycleStrategy::ReZeroShared && s == 0 {
                    let g = Linear {
                        weight: Var::new(gate_proj.weight.tensor.clone(), true)
                            .map_err(|e| e.to_string())?,
                        bias: None,
                    };
                    let u = Linear {
                        weight: Var::new(up_proj.weight.tensor.clone(), true)
                            .map_err(|e| e.to_string())?,
                        bias: None,
                    };
                    let d = Linear {
                        weight: Var::new(down_proj.weight.tensor.clone(), true)
                            .map_err(|e| e.to_string())?,
                        bias: None,
                    };
                    shared_experts.push(SwiGluExpert::from_parts(g, u, d));
                } else {
                    let start = (s * config.shared_intermediate_size) % src_inter;
                    let mut extra_shared = slice_expert_from_dense(
                        &gate_w,
                        &up_w,
                        &down_w,
                        d_model,
                        src_inter,
                        config.shared_intermediate_size,
                        start,
                        1e-3,
                        seed.wrapping_add(100 + s as u64),
                        &backend,
                    )?;
                    if strategy == MoeUpcycleStrategy::ReZeroShared {
                        extra_shared.down_proj.weight = Var::new(
                            Tensor::zeros_on([d_model, config.shared_intermediate_size], &backend)
                                .map_err(|e| e.to_string())?,
                            true,
                        )
                        .map_err(|e| e.to_string())?;
                    }
                    shared_experts.push(extra_shared);
                }
            }

            let mut routed_experts = Vec::with_capacity(config.num_routed_experts);
            let stride = (src_inter / config.num_routed_experts.max(1)).max(1);
            for e in 0..config.num_routed_experts {
                let start = (e * stride) % src_inter;
                routed_experts.push(slice_expert_from_dense(
                    &gate_w,
                    &up_w,
                    &down_w,
                    d_model,
                    src_inter,
                    config.expert_intermediate_size,
                    start,
                    2e-3,
                    seed.wrapping_add(1000 + (e as u64).wrapping_mul(31)),
                    &backend,
                )?);
            }
            (shared_experts, routed_experts)
        };

        let routed_scale = Var::new(
            Tensor::full_on(
                [1],
                <T as FloatElement>::from_f64(config.routed_scale_init),
                &backend,
            )
            .map_err(|e| e.to_string())?,
            true,
        )
        .map_err(|e| e.to_string())?;

        Ok(Self {
            config,
            router,
            shared_experts,
            routed_experts,
            routed_scale,
        })
    }

    /// Run sparse MoE forward pass returning combined output plus router stability losses.
    ///
    /// Skips every expert with zero assigned tokens in both training and inference.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] on invalid rank, non-finite router logits, or backend error.
    pub fn forward_with_aux(&self, x: &Var<T, B>) -> Result<MoeOutput<T, B>, ModuleError<B::Error>>
    where
        B::Error: From<BackendError>,
    {
        let shape = x.tensor.shape();
        if shape.len() != 3 {
            return Err(ModuleError::InvalidRank {
                module: "SparseMoe",
                expected: "3",
                actual: shape.len(),
            });
        }
        let batch = shape[0];
        let seq = shape[1];
        let d_model = shape[2];
        let num_tokens = batch * seq;
        let num_experts = self.routed_experts.len();
        let backend = B::default();

        let dec = self.router.route(x)?;
        let x_2d = coeus_autograd::reshape(x, [num_tokens, d_model])?;

        let mut shared_acc: Option<Var<T, B>> = None;
        for se in &self.shared_experts {
            let y = se.forward(&x_2d)?;
            shared_acc = Some(match shared_acc {
                Some(prev) => coeus_autograd::add(&prev, &y)?,
                None => y,
            });
        }

        let mut buckets: Vec<Vec<(usize, f64)>> = vec![Vec::new(); num_experts];
        let soft_blend = self.router.config.soft_to_sparse_alpha < 1.0 - 1e-12;
        if soft_blend {
            let w_host = dec.weights.tensor.to_vec()?;
            for t in 0..num_tokens {
                for e in 0..num_experts {
                    let wt = <T as NumericElement>::to_f64(w_host[t * num_experts + e]);
                    if wt.abs() > 1e-12 {
                        buckets[e].push((t, wt));
                    }
                }
            }
        } else {
            for (t, (slots, wts)) in dec
                .active_slots
                .iter()
                .zip(dec.active_weights.iter())
                .enumerate()
            {
                for (&e, &w) in slots.iter().zip(wts.iter()) {
                    buckets[e].push((t, w));
                }
            }
        }

        let routed_2d = if !coeus_autograd::is_grad_enabled() {
            self.dispatch_routed_no_grad(&x_2d, &buckets, num_tokens, d_model, &backend)?
        } else {
            self.dispatch_routed_autograd(
                &x_2d,
                &dec.weights,
                &buckets,
                num_tokens,
                d_model,
                &backend,
            )?
        };

        let combined_2d = match shared_acc {
            Some(sh) => coeus_autograd::add(&sh, &routed_2d)?,
            None => routed_2d,
        };
        let output = coeus_autograd::reshape(&combined_2d, [batch, seq, d_model])?;
        Ok(MoeOutput {
            output,
            z_loss: dec.z_loss,
            balance_loss: dec.balance_loss,
            metrics: dec.metrics,
        })
    }

    fn dispatch_routed_no_grad(
        &self,
        x_2d: &Var<T, B>,
        buckets: &[Vec<(usize, f64)>],
        num_tokens: usize,
        d_model: usize,
        backend: &B,
    ) -> Result<Var<T, B>, ModuleError<B::Error>> {
        let r_scale = self
            .routed_scale
            .tensor
            .to_vec()?
            .first()
            .map_or(1.0, |&v| <T as NumericElement>::to_f64(v));
        let mut acc_host = vec![0.0_f64; num_tokens * d_model];
        if r_scale.abs() > 1e-12 {
            let x_host = x_2d.tensor.to_vec()?;
            for (e, bucket) in buckets.iter().enumerate() {
                if bucket.is_empty() {
                    continue;
                }
                let k_e = bucket.len();
                let mut sub_in = Vec::with_capacity(k_e * d_model);
                for &(t, _) in bucket {
                    let s = t * d_model;
                    sub_in.extend_from_slice(&x_host[s..s + d_model]);
                }
                let sub_var = Var::new(
                    Tensor::from_slice_on([k_e, d_model], &sub_in, backend)?,
                    false,
                )?;
                let sub_out = self.routed_experts[e].forward(&sub_var)?;
                let out_host = sub_out.tensor.to_vec()?;
                for (row_j, &(t, w)) in bucket.iter().enumerate() {
                    let coeff = w * r_scale;
                    let src = row_j * d_model;
                    let dst = t * d_model;
                    for c in 0..d_model {
                        acc_host[dst + c] +=
                            coeff * <T as NumericElement>::to_f64(out_host[src + c]);
                    }
                }
            }
        }
        let acc_t: Vec<T> = acc_host
            .into_iter()
            .map(<T as FloatElement>::from_f64)
            .collect();
        Ok(Var::new(
            Tensor::from_slice_on([num_tokens, d_model], &acc_t, backend)?,
            false,
        )?)
    }

    fn dispatch_routed_autograd(
        &self,
        x_2d: &Var<T, B>,
        weights: &Var<T, B>,
        buckets: &[Vec<(usize, f64)>],
        num_tokens: usize,
        d_model: usize,
        backend: &B,
    ) -> Result<Var<T, B>, ModuleError<B::Error>> {
        let num_experts = self.routed_experts.len();
        let weights_2d = coeus_autograd::reshape(weights, [num_tokens, num_experts])?;
        let mut acc: Option<Var<T, B>> = None;
        for (e, bucket) in buckets.iter().enumerate() {
            if bucket.is_empty() {
                continue;
            }
            let k_e = bucket.len();
            let mut p_vals = vec![T::ZERO; k_e * num_tokens];
            for (row_j, &(t, _)) in bucket.iter().enumerate() {
                p_vals[row_j * num_tokens + t] = T::ONE;
            }
            let p_v = Var::new(
                Tensor::from_slice_on([k_e, num_tokens], &p_vals, backend)?,
                false,
            )?;
            let pt_v = coeus_autograd::permute(&p_v, &[1, 0])?;

            let mut e_col = vec![T::ZERO; num_experts];
            e_col[e] = T::ONE;
            let e_col_v = Var::new(
                Tensor::from_slice_on([num_experts, 1], &e_col, backend)?,
                false,
            )?;
            let w_col = coeus_autograd::matmul(&weights_2d, &e_col_v)?;
            let w_sub = coeus_autograd::matmul(&p_v, &w_col)?;

            let x_sub = coeus_autograd::matmul(&p_v, x_2d)?;
            let y_sub = self.routed_experts[e].forward(&x_sub)?;
            let gated_sub = coeus_autograd::mul(&y_sub, &w_sub)?;
            let scattered = coeus_autograd::matmul(&pt_v, &gated_sub)?;
            acc = Some(match acc {
                Some(prev) => coeus_autograd::add(&prev, &scattered)?,
                None => scattered,
            });
        }
        Ok(match acc {
            Some(sum) => coeus_autograd::mul(&sum, &self.routed_scale)?,
            None => Var::new(Tensor::zeros_on([num_tokens, d_model], backend)?, false)?,
        })
    }

    /// Update the router's DeepSeek-V3 auxiliary-loss-free dynamic load-balance bias.
    pub fn update_load_balance_bias(&mut self, slot_loads: &[f64]) {
        self.router.update_load_balance_bias(slot_loads);
    }

    /// Compute total and per-token active parameter statistics.
    #[must_use]
    pub fn memory_stats(&self) -> MoeMemoryStats {
        let router_p = self.router.numel() + self.routed_scale.tensor.numel();
        let shared_p: usize = self.shared_experts.iter().map(SwiGluExpert::numel).sum();
        let routed_each = self.routed_experts.first().map_or(0, SwiGluExpert::numel);
        let routed_total: usize = self.routed_experts.iter().map(SwiGluExpert::numel).sum();
        let total_params = router_p + shared_p + routed_total;
        let active_params_per_token =
            router_p + shared_p + routed_each.saturating_mul(self.config.top_k_experts);
        let active_param_ratio = if total_params > 0 {
            <f64 as FloatElement>::from_count(active_params_per_token)
                / <f64 as FloatElement>::from_count(total_params)
        } else {
            1.0
        };
        MoeMemoryStats {
            total_params,
            active_params_per_token,
            active_param_ratio,
        }
    }

    /// Set `requires_grad` on all trainable parameters of this MoE layer.
    ///
    /// # Errors
    ///
    /// Returns an error string if updating gradient state fails.
    pub fn set_requires_grad(&mut self, requires_grad: bool) -> Result<(), String> {
        self.router.set_requires_grad(requires_grad)?;
        self.set_shared_requires_grad(requires_grad)?;
        for e in &mut self.routed_experts {
            e.set_requires_grad(requires_grad)?;
        }
        self.routed_scale =
            Var::new(self.routed_scale.tensor.clone(), requires_grad).map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Set `requires_grad` on always-active shared experts only, leaving the
    /// sparse router, routed experts, and `routed_scale` in their current state.
    ///
    /// # Errors
    ///
    /// Returns an error string if updating gradient state fails.
    pub fn set_shared_requires_grad(&mut self, requires_grad: bool) -> Result<(), String> {
        for e in &mut self.shared_experts {
            e.set_requires_grad(requires_grad)?;
        }
        Ok(())
    }

    /// Collect all trainable parameters.
    #[must_use]
    pub fn parameters(&self) -> Vec<Var<T, B>> {
        let mut p = self.router.parameters();
        for e in &self.shared_experts {
            p.extend(e.parameters());
        }
        for e in &self.routed_experts {
            p.extend(e.parameters());
        }
        p.push(self.routed_scale.clone());
        p
    }

    /// Collect named trainable parameters with `prefix`.
    #[must_use]
    pub fn named_parameters(&self, prefix: &str) -> Vec<Parameter<T, B>> {
        let mut p = self.router.named_parameters(&format!("{prefix}.router"));
        for (i, e) in self.shared_experts.iter().enumerate() {
            p.extend(e.named_parameters(&format!("{prefix}.shared_experts.{i}")));
        }
        for (i, e) in self.routed_experts.iter().enumerate() {
            p.extend(e.named_parameters(&format!("{prefix}.experts.{i}")));
        }
        p.push(Parameter::new(
            self.routed_scale.clone(),
            format!("{prefix}.routed_scale"),
        ));
        p
    }

    /// Collect mutable references to trainable [`Var`]s in canonical order.
    pub fn push_trainable_vars_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Var<T, B>>) {
        self.router.push_trainable_vars_mut(out);
        for e in &mut self.shared_experts {
            e.push_trainable_vars_mut(out);
        }
        for e in &mut self.routed_experts {
            e.push_trainable_vars_mut(out);
        }
        out.push(&mut self.routed_scale);
    }

    /// Write updated trainable parameters back into this MoE layer.
    pub fn load_parameters(&mut self, params: &[Var<T, B>]) {
        let mut cursor = 0usize;
        let rn = self.router.parameters().len();
        self.router.load_parameters(&params[cursor..cursor + rn]);
        cursor += rn;
        for e in &mut self.shared_experts {
            let en = e.parameters().len();
            e.load_parameters(&params[cursor..cursor + en]);
            cursor += en;
        }
        for e in &mut self.routed_experts {
            let en = e.parameters().len();
            e.load_parameters(&params[cursor..cursor + en]);
            cursor += en;
        }
        if let Some(scale) = params.get(cursor) {
            self.routed_scale = scale.clone();
        }
    }

    /// Total scalar parameter count inside this MoE layer.
    #[must_use]
    pub fn numel(&self) -> usize {
        self.memory_stats().total_params
    }
}
