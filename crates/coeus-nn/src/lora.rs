//! Low-Rank Adaptation (LoRA) wrapper for [`Linear`] layers.
//!
//! Computes:
//! ```text
//! y = W_base(x) + (alpha / rank) * B(A(dropout(x)))
//! ```
//! where `W_base` is frozen (`requires_grad = false`), `A` is Kaiming-uniform
//! initialized, and `B` is zero-initialized so the adapter is an exact identity
//! perturbation at step 0.
//!
//! [`LoraLinear::set_enabled`] toggles the adapter branch off cleanly for
//! zero-extra-model reference forward passes (such as Anchor-KL regularization
//! during continual distillation). [`LoraLinear::merge_into_base`] folds the
//! low-rank update into `W_base` for zero-overhead inference or adapter promotion.

use crate::dropout::Dropout;
use crate::init::{kaiming_uniform_with_seed, InitializationError};
use crate::linear::Linear;
use crate::module::{Module, ModuleError};
use coeus_autograd::Var;
use coeus_core::{Float, FloatElement, MoiraiBackend};
use coeus_ops::RandomInitOps;
use coeus_tensor::Tensor;

/// Configuration for injecting LoRA adapters into linear projections.
#[derive(Debug, Clone, PartialEq)]
pub struct LoraConfig {
    /// Low-rank bottleneck dimension `r`.
    pub rank: usize,
    /// Scaling numerator `alpha`; effective scale is `alpha / rank`.
    pub alpha: f64,
    /// Dropout probability applied to the input of the low-rank branch.
    pub dropout: f64,
    /// Target module projection names (e.g. `["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]`).
    pub target_modules: Vec<String>,
}

impl Default for LoraConfig {
    fn default() -> Self {
        Self {
            rank: 16,
            alpha: 32.0,
            dropout: 0.0,
            target_modules: vec![
                "q_proj".to_owned(),
                "k_proj".to_owned(),
                "v_proj".to_owned(),
                "o_proj".to_owned(),
                "gate_proj".to_owned(),
                "up_proj".to_owned(),
                "down_proj".to_owned(),
            ],
        }
    }
}

impl LoraConfig {
    /// Whether `name` matches any configured target projection suffix.
    #[must_use]
    pub fn matches_target(&self, name: &str) -> bool {
        self.target_modules.iter().any(|target| target == name)
    }
}

/// LoRA-wrapped linear layer keeping the base weight frozen.
#[derive(Clone)]
pub struct LoraLinear<
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + Default = MoiraiBackend,
> {
    /// Frozen base linear layer.
    pub base: Linear<T, B>,
    /// Low-rank down-projection `A`: `[rank, in_features]`.
    pub lora_a: Var<T, B>,
    /// Low-rank up-projection `B`: `[out_features, rank]`.
    pub lora_b: Var<T, B>,
    /// Low-rank dimension `r`.
    pub rank: usize,
    /// Effective multiplier `alpha / rank`.
    pub scaling: T,
    /// Optional dropout on the adapter input path.
    pub dropout: Dropout,
    /// Whether the adapter branch is active during forward.
    pub enabled: bool,
    /// Whether `scaling * B @ A` has already been folded into `base.weight`.
    pub merged: bool,
}

impl<T: Float + FloatElement + coeus_cpu::RealScalar, B: coeus_ops::BackendOps<T> + Default>
    LoraLinear<T, B>
{
    /// Wrap an existing [`Linear`] layer with trainable LoRA matrices `A` and `B`.
    ///
    /// Freezes `base.weight` and `base.bias` (`requires_grad = false`).
    ///
    /// # Errors
    ///
    /// Returns [`InitializationError`] if `rank == 0` or backend initialization fails.
    pub fn from_linear(
        base: Linear<T, B>,
        rank: usize,
        alpha: f64,
        dropout_p: f64,
        seed: u64,
    ) -> Result<Self, InitializationError<B::Error>>
    where
        B: RandomInitOps<T>,
    {
        if rank == 0 {
            return Err(InitializationError::InvalidFan {
                parameter: "lora_rank",
                value: 0,
            });
        }
        if !alpha.is_finite() || alpha < 0.0 {
            return Err(InitializationError::NonFiniteParameter {
                parameter: "lora_alpha",
                value: alpha,
            });
        }
        if !dropout_p.is_finite() || !(0.0..1.0).contains(&dropout_p) {
            return Err(InitializationError::NonFiniteParameter {
                parameter: "lora_dropout",
                value: dropout_p,
            });
        }
        let shape = base.weight.tensor.shape();
        if shape.len() != 2 {
            return Err(InitializationError::InvalidRank {
                actual: shape.len(),
                minimum: 2,
                maximum: 2,
            });
        }
        let out_features = shape[0];
        let in_features = shape[1];
        let backend = B::default();

        // Freeze base weights and optional bias so no gradient buffers are allocated.
        let frozen_weight = Var::new(base.weight.tensor.clone(), false)?;
        let frozen_bias = match base.bias {
            Some(ref b) => Some(Var::new(b.tensor.clone(), false)?),
            None => None,
        };
        let frozen_base = Linear {
            weight: frozen_weight,
            bias: frozen_bias,
        };

        let mut lora_a = Var::new(Tensor::zeros_on([rank, in_features], &backend)?, true)?;
        kaiming_uniform_with_seed(&mut lora_a, in_features, seed)?;
        let lora_b = Var::new(Tensor::zeros_on([out_features, rank], &backend)?, true)?;

        let scaling =
            <T as FloatElement>::from_f64(alpha / <f64 as FloatElement>::from_count(rank));
        Ok(Self {
            base: frozen_base,
            lora_a,
            lora_b,
            rank,
            scaling,
            dropout: Dropout::new(dropout_p),
            enabled: true,
            merged: false,
        })
    }

    /// Enable or disable the LoRA adapter branch without modifying weights.
    ///
    /// Disabling inside a `no_grad_guard()` yields the exact frozen base model
    /// output for Anchor-KL regularization.
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    /// Fold `scaling * (lora_b @ lora_a)` into `base.weight` in place.
    ///
    /// No-op if already merged.
    ///
    /// # Errors
    ///
    /// Returns a backend error if matmul or weight addition fails.
    pub fn merge_into_base(&mut self) -> Result<(), B::Error> {
        if self.merged {
            return Ok(());
        }
        let backend = B::default();
        let delta = coeus_ops::matmul(&self.lora_b.tensor, &self.lora_a.tensor, &backend)?;
        let scale_t = Tensor::full_on([1], self.scaling, &backend)?;
        let scaled = coeus_ops::mul(&delta, &scale_t, &backend)?;
        let merged_w = coeus_ops::add(&self.base.weight.tensor, &scaled, &backend)?;
        self.base.weight = Var::new(merged_w, false)?;
        self.merged = true;
        Ok(())
    }

    /// Subtract `scaling * (lora_b @ lora_a)` from `base.weight` to restore unmerged state.
    ///
    /// No-op if not currently merged.
    ///
    /// # Errors
    ///
    /// Returns a backend error if matmul or weight subtraction fails.
    pub fn unmerge_from_base(&mut self) -> Result<(), B::Error> {
        if !self.merged {
            return Ok(());
        }
        let backend = B::default();
        let delta = coeus_ops::matmul(&self.lora_b.tensor, &self.lora_a.tensor, &backend)?;
        let scale_t = Tensor::full_on([1], self.scaling, &backend)?;
        let scaled = coeus_ops::mul(&delta, &scale_t, &backend)?;
        let unmerged_w = coeus_ops::sub(&self.base.weight.tensor, &scaled, &backend)?;
        self.base.weight = Var::new(unmerged_w, false)?;
        self.merged = false;
        Ok(())
    }
}

impl<T: Float + FloatElement + coeus_cpu::RealScalar, B: coeus_ops::BackendOps<T> + Default>
    Module<T, B> for LoraLinear<T, B>
{
    fn parameters(&self) -> Vec<Var<T, B>> {
        vec![self.lora_a.clone(), self.lora_b.clone()]
    }

    fn named_parameters(&self) -> Vec<coeus_autograd::Parameter<T, B>> {
        vec![
            coeus_autograd::Parameter::new(self.lora_a.clone(), "lora_a.weight"),
            coeus_autograd::Parameter::new(self.lora_b.clone(), "lora_b.weight"),
        ]
    }

    fn forward(&self, input: &Var<T, B>) -> Result<Var<T, B>, ModuleError<B::Error>> {
        let base_out = self.base.forward(input)?;
        if !self.enabled {
            if !self.merged {
                return Ok(base_out);
            }
            // If merged and temporarily disabled (e.g. Anchor-KL), subtract the
            // merged LoRA delta so the caller receives the exact frozen base output.
            let input_shape = input.tensor.shape();
            let in_features = input_shape[input_shape.len() - 1];
            let out_features = self.base.weight.tensor.shape()[0];
            let rows: usize = input_shape[..input_shape.len() - 1].iter().product();
            let flat = if input_shape.len() == 2 {
                input.clone()
            } else {
                coeus_autograd::reshape(input, [rows, in_features])?
            };
            let a_t = coeus_autograd::transpose_2d(&self.lora_a)?;
            let b_t = coeus_autograd::transpose_2d(&self.lora_b)?;
            let hidden = coeus_autograd::matmul(&flat, &a_t)?;
            let delta_flat = coeus_autograd::matmul(&hidden, &b_t)?;
            let backend = B::default();
            let scale_var = Var::new(Tensor::full_on([1], self.scaling, &backend)?, false)?;
            let scaled_flat = coeus_autograd::mul(&delta_flat, &scale_var)?;
            let delta = if input_shape.len() == 2 {
                scaled_flat
            } else {
                let mut out_shape = input_shape.to_vec();
                if let Some(last) = out_shape.last_mut() {
                    *last = out_features;
                }
                coeus_autograd::reshape(&scaled_flat, out_shape)?
            };
            return Ok(coeus_autograd::sub(&base_out, &delta)?);
        }
        if self.merged {
            return Ok(base_out);
        }

        let input_shape = input.tensor.shape();
        let in_features = input_shape[input_shape.len() - 1];
        let out_features = self.base.weight.tensor.shape()[0];
        let rows: usize = input_shape[..input_shape.len() - 1].iter().product();

        let dropped = self.dropout.forward(input)?;
        let flat = if input_shape.len() == 2 {
            dropped
        } else {
            coeus_autograd::reshape(&dropped, [rows, in_features])?
        };
        let a_t = coeus_autograd::transpose_2d(&self.lora_a)?;
        let b_t = coeus_autograd::transpose_2d(&self.lora_b)?;
        let hidden = coeus_autograd::matmul(&flat, &a_t)?;
        let delta_flat = coeus_autograd::matmul(&hidden, &b_t)?;

        let backend = B::default();
        let scale_var = Var::new(Tensor::full_on([1], self.scaling, &backend)?, false)?;
        let scaled_flat = coeus_autograd::mul(&delta_flat, &scale_var)?;

        let delta = if input_shape.len() == 2 {
            scaled_flat
        } else {
            let mut out_shape = input_shape.to_vec();
            if let Some(last) = out_shape.last_mut() {
                *last = out_features;
            }
            coeus_autograd::reshape(&scaled_flat, out_shape)?
        };

        Ok(coeus_autograd::add(&base_out, &delta)?)
    }

    fn load_parameters(&mut self, params: &[Var<T, B>]) {
        let was_merged = self.merged;
        if was_merged {
            let _ = self.unmerge_from_base();
        }
        self.lora_a = params[0].clone();
        self.lora_b = params[1].clone();
        if was_merged {
            let _ = self.merge_into_base();
        }
    }

    fn train(&mut self, mode: bool) {
        self.base.train(mode);
        self.dropout.set_training(mode);
    }
}
