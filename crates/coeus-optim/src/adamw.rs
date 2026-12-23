// ── AdamW Optimizer ──
//
// Decoupled weight-decay regularization (Loshchilov & Hutter, 2019).
// Weight decay is applied directly to the parameter vector rather than
// being folded into the gradient, which prevents the interaction between
// L2 regularization and adaptive learning rates that occurs in Adam+L2.

use crate::traits::Optimizer;
use coeus_autograd::Parameter;
use coeus_core::{Float, MoiraiBackend};
use coeus_ops::{OptimizerStateRef, OptimizerStepRule, OptimizerStepValidation};
use coeus_tensor::{StateDict, Tensor};

/// A parameter group for [`AdamW`] with its own learning rate and weight decay.
pub struct AdamWParamGroup<T: Float, B: coeus_ops::BackendOps<T> + Default = MoiraiBackend> {
    /// Trainable parameters belonging to this group.
    pub params: Vec<Parameter<T, B>>,
    /// Learning rate for this group.
    pub lr: T,
    /// Decoupled weight-decay coefficient for this group.
    pub weight_decay: T,
}

/// AdamW optimizer.
///
/// # Algorithm
/// ```text
/// m = β₁·m + (1−β₁)·g
/// v = β₂·v + (1−β₂)·g²
/// m̂ = m / (1 − β₁ᵗ),  v̂ = v / (1 − β₂ᵗ)
/// p = p − lr·(m̂ / (√v̂+ε) + λ·p)
/// ```
/// where `λ` is the `weight_decay` coefficient.
///
/// # Examples
///
/// ```
/// use coeus_autograd::{Parameter, Var};
/// use coeus_optim::{AdamW, Optimizer};
/// use coeus_tensor::Tensor;
///
/// let x: Var<f32> = Var::new(
///     Tensor::from_slice(vec![2], &[2.0f32, 3.0]).expect("example tensor allocation succeeds"),
///     true,
/// )
/// .expect("example variable allocation succeeds");
/// x.set_grad(
///     Tensor::from_slice(vec![2], &[1.0f32, -2.0])
///         .expect("example gradient allocation succeeds"),
/// );
///
/// let mut opt = AdamW::new(vec![Parameter::new(x.clone(), "x")], 0.1f32, 0.9f32, 0.999f32, 1e-8f32, 0.01f32)
///     .expect("example optimizer allocation succeeds");
/// opt.step().unwrap();
/// // adam_update ≈ lr * [1.0, -1.0] = [0.1, -0.1]; wd_update = lr * wd * p = [0.002, 0.003]
/// // p' = [2.0, 3.0] - [0.1, -0.1] - [0.002, 0.003] = [1.898, 3.097]
/// let updated = opt.params[0].var.tensor.as_slice();
/// assert!((updated[0] - 1.898).abs() < 1e-4);
/// assert!((updated[1] - 3.097).abs() < 1e-4);
/// ```
pub struct AdamW<T: Float, B: coeus_ops::BackendOps<T> + Default = MoiraiBackend> {
    /// Tracked parameter variables.
    pub params: Vec<Parameter<T, B>>,
    /// Learning rate.
    pub lr: T,
    /// First-moment decay coefficient (β₁).
    pub beta1: T,
    /// Second-moment decay coefficient (β₂).
    pub beta2: T,
    /// Numerical stability constant (ε).
    pub eps: T,
    /// Decoupled weight-decay coefficient (λ).
    pub weight_decay: T,
    /// Current time step (for bias correction).
    pub t: usize,
    /// Per-parameter learning-rate overrides (aligned with `params`; empty means use `self.lr`).
    pub param_lrs: Vec<T>,
    /// Per-parameter weight-decay overrides (aligned with `params`; empty means use `self.weight_decay`).
    pub param_weight_decays: Vec<T>,
    /// Immutable base learning rate captured at construction for drift-free `set_lr` scaling.
    base_lr: T,
    /// Immutable per-parameter base learning rates captured at construction.
    base_param_lrs: Vec<T>,
    /// First moment buffers (m), one per parameter.
    pub m: Vec<Tensor<T, B>>,
    /// Second moment buffers (v), one per parameter.
    pub v: Vec<Tensor<T, B>>,
}

impl<T: Float + coeus_core::FloatElement, B: coeus_ops::BackendOps<T> + Default> AdamW<T, B> {
    /// Construct an AdamW optimizer.
    ///
    /// # Parameters
    /// - `params`:       trainable variables to optimize.
    /// - `lr`:           learning rate (e.g. `1e-3`).
    /// - `beta1`:        first-moment decay (default `0.9`).
    /// - `beta2`:        second-moment decay (default `0.999`).
    /// - `eps`:          stability constant (default `1e-8`).
    /// - `weight_decay`: decoupled L2 penalty coefficient (e.g. `0.01`).
    pub fn new(
        params: Vec<Parameter<T, B>>,
        lr: T,
        beta1: T,
        beta2: T,
        eps: T,
        weight_decay: T,
    ) -> Result<Self, B::Error> {
        let backend = B::default();
        let m = params
            .iter()
            .map(|p| Tensor::zeros_on(p.var.tensor.shape(), &backend))
            .collect::<Result<_, _>>()?;
        let v = params
            .iter()
            .map(|p| Tensor::zeros_on(p.var.tensor.shape(), &backend))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            params,
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            t: 0,
            param_lrs: Vec::new(),
            param_weight_decays: Vec::new(),
            base_lr: lr,
            base_param_lrs: Vec::new(),
            m,
            v,
        })
    }

    /// Construct an AdamW optimizer from parameter groups with distinct learning
    /// rates and decoupled weight-decay coefficients (e.g., `0.0` on norms/biases).
    ///
    /// # Errors
    ///
    /// Returns a backend error if moment buffer allocation fails.
    pub fn from_groups(
        groups: Vec<AdamWParamGroup<T, B>>,
        beta1: T,
        beta2: T,
        eps: T,
    ) -> Result<Self, B::Error> {
        let backend = B::default();
        let base_lr = groups
            .iter()
            .find(|g| !g.params.is_empty() && g.lr > T::ZERO)
            .or_else(|| groups.first())
            .map_or(T::ZERO, |g| g.lr);
        let base_wd = groups.first().map_or(T::ZERO, |g| g.weight_decay);
        let mut params = Vec::new();
        let mut param_lrs = Vec::new();
        let mut param_weight_decays = Vec::new();
        let mut m = Vec::new();
        let mut v = Vec::new();
        for group in groups {
            for p in group.params {
                m.push(Tensor::zeros_on(p.var.tensor.shape(), &backend)?);
                v.push(Tensor::zeros_on(p.var.tensor.shape(), &backend)?);
                param_lrs.push(group.lr);
                param_weight_decays.push(group.weight_decay);
                params.push(p);
            }
        }
        let base_param_lrs = param_lrs.clone();
        Ok(Self {
            params,
            lr: base_lr,
            beta1,
            beta2,
            eps,
            weight_decay: base_wd,
            t: 0,
            param_lrs,
            param_weight_decays,
            base_lr,
            base_param_lrs,
            m,
            v,
        })
    }

    /// Snapshot optimizer moments (`m.<name>`, `v.<name>`) and step count into a [`StateDict`].
    ///
    /// Note: hyperparameters and per-group learning-rate / weight-decay schedules
    /// are NOT stored in the `StateDict`; reconstruct the optimizer with the same
    /// group configuration before calling [`Self::load_state_dict`].
    ///
    /// # Errors
    ///
    /// Returns a backend error if parameter names collide (or use reserved name
    /// `"optimizer.step"`) or if the step scalar tensor cannot be allocated.
    pub fn state_dict(&self) -> Result<StateDict<T, B>, B::Error>
    where
        B::Error: From<coeus_core::BackendError>,
    {
        let backend = B::default();
        let mut dict = StateDict::new();
        let mut seen = std::collections::HashSet::with_capacity(self.params.len());
        for param in &self.params {
            if param.name == "optimizer.step" {
                return Err(coeus_core::BackendError::Storage {
                    operation: "adamw_state_dict",
                    reason: "reserved parameter name 'optimizer.step'".to_owned(),
                }
                .into());
            }
            if !seen.insert(param.name.as_str()) {
                return Err(coeus_core::BackendError::Storage {
                    operation: "adamw_state_dict",
                    reason: format!("duplicate parameter name '{}'", param.name),
                }
                .into());
            }
        }
        let step_val = <T as coeus_core::FloatElement>::from_count(self.t);
        dict.insert("optimizer.step", Tensor::full_on([1], step_val, &backend)?);
        for (i, param) in self.params.iter().enumerate() {
            dict.insert(format!("m.{}", param.name), self.m[i].clone());
            dict.insert(format!("v.{}", param.name), self.v[i].clone());
        }
        Ok(dict)
    }

    /// Restore optimizer moments and step count from a [`StateDict`] produced by [`Self::state_dict`].
    ///
    /// # Errors
    ///
    /// Returns a backend error if a required moment buffer or step tensor is missing,
    /// has a mismatched shape, or cannot be read to host.
    pub fn load_state_dict(
        &mut self,
        state: &StateDict<T, B>,
    ) -> Result<(), coeus_core::BackendError> {
        let backend = B::default();
        let step_tensor =
            state
                .get("optimizer.step")
                .ok_or_else(|| coeus_core::BackendError::Storage {
                    operation: "adamw_load_state_dict",
                    reason: "missing 'optimizer.step' tensor".to_owned(),
                })?;
        let step_host =
            step_tensor
                .host_cow_on(&backend)
                .map_err(|e| coeus_core::BackendError::Storage {
                    operation: "adamw_load_state_dict",
                    reason: e.to_string(),
                })?;
        if step_host.len() != 1 {
            return Err(coeus_core::BackendError::ShapeMismatch {
                operation: "adamw_load_state_dict",
                lhs: step_tensor.shape().to_vec(),
                rhs: vec![1],
            });
        }
        let step_f64 = <T as coeus_core::NumericElement>::to_f64(step_host[0]);
        let max_step_f64 = 9_007_199_254_740_992.0_f64; // 2^53 exact integer bound
        if !step_f64.is_finite()
            || step_f64 < 0.0
            || step_f64 > max_step_f64
            || (step_f64 - step_f64.round()).abs() != 0.0
        {
            return Err(coeus_core::BackendError::Storage {
                operation: "adamw_load_state_dict",
                reason: format!("invalid optimizer step value {step_f64}"),
            });
        }
        let mut new_m = Vec::with_capacity(self.params.len());
        let mut new_v = Vec::with_capacity(self.params.len());
        for (i, param) in self.params.iter().enumerate() {
            let m_key = format!("m.{}", param.name);
            let v_key = format!("v.{}", param.name);
            let m_t = state
                .get(&m_key)
                .ok_or_else(|| coeus_core::BackendError::Storage {
                    operation: "adamw_load_state_dict",
                    reason: format!("missing '{m_key}' tensor"),
                })?;
            let v_t = state
                .get(&v_key)
                .ok_or_else(|| coeus_core::BackendError::Storage {
                    operation: "adamw_load_state_dict",
                    reason: format!("missing '{v_key}' tensor"),
                })?;
            if m_t.shape() != self.m[i].shape() {
                return Err(coeus_core::BackendError::ShapeMismatch {
                    operation: "adamw_load_state_dict",
                    lhs: m_t.shape().to_vec(),
                    rhs: self.m[i].shape().to_vec(),
                });
            }
            if v_t.shape() != self.v[i].shape() {
                return Err(coeus_core::BackendError::ShapeMismatch {
                    operation: "adamw_load_state_dict",
                    lhs: v_t.shape().to_vec(),
                    rhs: self.v[i].shape().to_vec(),
                });
            }
            new_m.push(m_t.clone());
            new_v.push(v_t.clone());
        }
        self.m = new_m;
        self.v = new_v;
        // Safety contract: finite non-negative integer count checked above.
        self.t = step_f64.round() as usize;
        Ok(())
    }

    /// Construct with standard defaults: β₁=0.9, β₂=0.999, ε=1e-8.
    #[inline]
    pub fn with_defaults(
        params: Vec<Parameter<T, B>>,
        lr: T,
        weight_decay: T,
    ) -> Result<Self, B::Error> {
        Self::new(
            params,
            lr,
            <T as coeus_core::FloatElement>::from_f64(0.9),
            <T as coeus_core::FloatElement>::from_f64(0.999),
            <T as coeus_core::FloatElement>::from_f64(1e-8),
            weight_decay,
        )
    }

    /// Perform one AdamW step updating each live variable in `live_vars`
    /// directly in-place using this optimizer's moments and per-group
    /// hyperparameters.
    ///
    /// Callers that drop duplicate `Parameter` handles (or pass uniquely owned
    /// model `Var`s) avoid copy-on-write parameter duplication on every step.
    ///
    /// # Errors
    ///
    /// Returns a backend error if `live_vars.len()` does not match the
    /// optimizer moment buffers, a variable shape mismatches its moments, or
    /// the backend rejects validation or execution. A runtime failure mid-loop
    /// (for example, OOM inside `storage_mut_and_layout`) may leave earlier
    /// parameters and moment buffers mutated while `self.t` stays unchanged,
    /// matching [`Optimizer::step`].
    pub fn step_external(
        &mut self,
        live_vars: &mut [&mut coeus_autograd::Var<T, B>],
    ) -> Result<(), B::Error>
    where
        B: coeus_ops::OptimizerOps<T>,
    {
        if live_vars.len() != self.m.len() || live_vars.len() != self.v.len() {
            return Err(coeus_core::BackendError::Storage {
                operation: "adamw_step_external",
                reason: format!(
                    "expected {} live variables, got {} (m={}, v={})",
                    self.m.len(),
                    live_vars.len(),
                    self.m.len(),
                    self.v.len()
                ),
            }
            .into());
        }
        let next_t = self.t.saturating_add(1);
        let backend = B::default();

        for (i, var) in live_vars.iter().enumerate() {
            if var.tensor.shape() != self.m[i].shape() || var.tensor.shape() != self.v[i].shape() {
                return Err(coeus_core::BackendError::ShapeMismatch {
                    operation: "adamw_step_external",
                    lhs: var.tensor.shape().to_vec(),
                    rhs: self.m[i].shape().to_vec(),
                }
                .into());
            }
            if let Some(ref g) = var.grad {
                let grad_tensor = g.read();
                let lr_i = self.param_lrs.get(i).copied().unwrap_or(self.lr);
                let wd_i = self
                    .param_weight_decays
                    .get(i)
                    .copied()
                    .unwrap_or(self.weight_decay);
                backend.validate_optimizer_step(OptimizerStepValidation {
                    parameter: (var.tensor.storage(), var.tensor.layout()),
                    gradient: (grad_tensor.storage(), grad_tensor.layout()),
                    state: OptimizerStateRef::Two(
                        self.m[i].storage(),
                        self.m[i].layout(),
                        self.v[i].storage(),
                        self.v[i].layout(),
                    ),
                    rule: OptimizerStepRule::AdamW {
                        learning_rate: lr_i,
                        beta_one: self.beta1,
                        beta_two: self.beta2,
                        epsilon: self.eps,
                        weight_decay: wd_i,
                        step: next_t,
                    },
                })?;
            }
        }

        for (i, var) in live_vars.iter_mut().enumerate() {
            if let Some(ref g) = var.grad {
                let grad_tensor = g.read();
                let m_tensor = &mut self.m[i];
                let v_tensor = &mut self.v[i];
                let lr_i = self.param_lrs.get(i).copied().unwrap_or(self.lr);
                let wd_i = self
                    .param_weight_decays
                    .get(i)
                    .copied()
                    .unwrap_or(self.weight_decay);

                let (param_storage, param_layout) = var.tensor.storage_mut_and_layout()?;
                let (m_storage, m_layout) = m_tensor.storage_mut_and_layout()?;
                let (v_storage, v_layout) = v_tensor.storage_mut_and_layout()?;

                backend.adamw_step(
                    param_storage,
                    param_layout,
                    grad_tensor.storage(),
                    grad_tensor.layout(),
                    m_storage,
                    m_layout,
                    v_storage,
                    v_layout,
                    lr_i,
                    self.beta1,
                    self.beta2,
                    self.eps,
                    wd_i,
                    next_t,
                )?;
            }
        }
        self.t = next_t;
        Ok(())
    }
}

impl<T: Float, B: coeus_ops::BackendOps<T> + coeus_ops::OptimizerOps<T> + Default> Optimizer<T, B>
    for AdamW<T, B>
{
    fn step(&mut self) -> Result<(), B::Error> {
        let next_t = self.t.saturating_add(1);
        let backend = B::default();

        for (i, param) in self.params.iter().enumerate() {
            if let Some(ref g) = param.var.grad {
                let grad_tensor = g.read();
                let lr_i = self.param_lrs.get(i).copied().unwrap_or(self.lr);
                let wd_i = self
                    .param_weight_decays
                    .get(i)
                    .copied()
                    .unwrap_or(self.weight_decay);
                backend.validate_optimizer_step(OptimizerStepValidation {
                    parameter: (param.var.tensor.storage(), param.var.tensor.layout()),
                    gradient: (grad_tensor.storage(), grad_tensor.layout()),
                    state: OptimizerStateRef::Two(
                        self.m[i].storage(),
                        self.m[i].layout(),
                        self.v[i].storage(),
                        self.v[i].layout(),
                    ),
                    rule: OptimizerStepRule::AdamW {
                        learning_rate: lr_i,
                        beta_one: self.beta1,
                        beta_two: self.beta2,
                        epsilon: self.eps,
                        weight_decay: wd_i,
                        step: next_t,
                    },
                })?;
            }
        }

        for (i, param) in self.params.iter_mut().enumerate() {
            if let Some(ref g) = param.var.grad {
                let grad_tensor = g.read();
                let m_tensor = &mut self.m[i];
                let v_tensor = &mut self.v[i];
                let lr_i = self.param_lrs.get(i).copied().unwrap_or(self.lr);
                let wd_i = self
                    .param_weight_decays
                    .get(i)
                    .copied()
                    .unwrap_or(self.weight_decay);

                let (param_storage, param_layout) = param.var.tensor.storage_mut_and_layout()?;
                let (m_storage, m_layout) = m_tensor.storage_mut_and_layout()?;
                let (v_storage, v_layout) = v_tensor.storage_mut_and_layout()?;

                backend.adamw_step(
                    param_storage,
                    param_layout,
                    grad_tensor.storage(),
                    grad_tensor.layout(),
                    m_storage,
                    m_layout,
                    v_storage,
                    v_layout,
                    lr_i,
                    self.beta1,
                    self.beta2,
                    self.eps,
                    wd_i,
                    next_t,
                )?;
            }
        }
        self.t = next_t;
        Ok(())
    }

    fn zero_grad(&mut self) -> Result<(), B::Error> {
        for p in &self.params {
            p.var.zero_grad()?;
        }
        Ok(())
    }

    fn set_lr(&mut self, lr: T) {
        if !self.base_param_lrs.is_empty() && self.base_lr > T::ZERO {
            let scale = lr / self.base_lr;
            for (group_lr, &base_group_lr) in
                self.param_lrs.iter_mut().zip(self.base_param_lrs.iter())
            {
                *group_lr = base_group_lr * scale;
            }
        } else {
            for group_lr in &mut self.param_lrs {
                *group_lr = lr;
            }
        }
        self.lr = lr;
    }

    fn clip_grad_norm(&mut self, max_norm: T) -> Result<T, B::Error>
    where
        T: coeus_core::Float,
    {
        crate::clip::clip_grad_norm_iter(
            self.params.iter().map(|parameter| &parameter.var),
            max_norm,
        )
    }
}
