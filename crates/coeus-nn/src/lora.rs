//! Low-Rank Adaptation (LoRA) and Weight-Decomposed Low-Rank Adaptation (DoRA)
//! wrapper for [`Linear`] layers.
//!
//! Standard LoRA computes:
//! ```text
//! y = W_base(x) + (alpha / rank) * B(A(dropout(x)))
//! ```
//! where `W_base` is frozen (`requires_grad = false`), `A` is Kaiming-uniform
//! initialized, and `B` is zero-initialized so the adapter is an exact identity
//! perturbation at step 0.
//!
//! When [`LoraConfig::use_dora`] is enabled, DoRA additionally learns a per-row
//! magnitude vector `m` initialized to `sqrt(||W_0||_row^2 + eps)` and scales
//! the directional linear output before adding `base.bias`:
//! ```text
//! y = (m / stop_grad(sqrt(||W_0 + s * B @ A||_row^2 + eps))) * (W_0 + s * B @ A) x + b
//! ```
//! The row norm squared is computed using only `[d_out, r]` and `[r, r]`
//! intermediates so no `[d_out, d_in]` temporary is allocated during forward.
//!
//! [`LoraLinear::set_enabled`] toggles the adapter branch off cleanly for
//! zero-extra-model reference forward passes (such as Anchor-KL regularization
//! during continual distillation). [`LoraLinear::merge_into_base`] folds the
//! low-rank (and magnitude) update into `W_base` for zero-overhead inference or
//! adapter promotion.

use crate::dropout::Dropout;
use crate::init::{kaiming_uniform_with_seed, InitializationError};
use crate::linear::Linear;
use crate::module::{Module, ModuleError};
use coeus_autograd::Var;
use coeus_core::{Float, FloatElement, MoiraiBackend};
use coeus_ops::RandomInitOps;
use coeus_tensor::Tensor;
use std::sync::{Arc, Mutex, PoisonError};

/// Opt-in per-step cache for detached DoRA row-norm denominators.
///
/// Inactive (`active == false`) by default so direct parameter mutation outside
/// a training step scope can never observe a stale denominator. The monotonic
/// `generation` counter prevents an unlocked `compute_dora_denom` call from
/// writing back a stale tensor after a concurrent `clear_dora_cache()`.
struct DoraDenomCache<T: Float + FloatElement, B: coeus_ops::BackendOps<T> + Default> {
    active: bool,
    generation: u64,
    denom: Option<Tensor<T, B>>,
}

impl<T: Float + FloatElement, B: coeus_ops::BackendOps<T> + Default> Default
    for DoraDenomCache<T, B>
{
    fn default() -> Self {
        Self {
            active: false,
            generation: 0,
            denom: None,
        }
    }
}

/// RAII scope guard that activates a [`LoraLinear`] DoRA denominator cache on
/// creation and guarantees [`LoraLinear::end_dora_cache`] runs on drop (even on
/// early return or panic).
pub struct DoraCacheGuard<
    'a,
    T: Float + FloatElement + coeus_cpu::RealScalar,
    B: coeus_ops::BackendOps<T> + Default,
> {
    layer: &'a LoraLinear<T, B>,
}

impl<T: Float + FloatElement + coeus_cpu::RealScalar, B: coeus_ops::BackendOps<T> + Default> Drop
    for DoraCacheGuard<'_, T, B>
{
    fn drop(&mut self) {
        self.layer.end_dora_cache();
    }
}

/// Numerical stabilizer added inside `sqrt(||W||_row^2 + eps)` for DoRA.
///
/// Uses a larger floor (`1e-4`) for 16-bit floats (`f16`/`bf16`) to avoid
/// underflow/cancellation, matching `clip.rs`/`distill_device.rs`.
#[inline]
fn dora_eps<T>() -> f64 {
    if std::mem::size_of::<T>() <= 2 {
        1e-4
    } else {
        1e-12
    }
}

/// Configuration for injecting LoRA / DoRA adapters into linear projections.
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
    /// Whether to enable Weight-Decomposed Low-Rank Adaptation (DoRA).
    pub use_dora: bool,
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
            use_dora: false,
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

/// LoRA / DoRA-wrapped linear layer keeping the base weight frozen.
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
    /// Trainable per-row magnitude vector `m`: `[out_features]` (only when `use_dora` is true).
    pub lora_magnitude: Option<Var<T, B>>,
    /// Low-rank dimension `r`.
    pub rank: usize,
    /// Effective multiplier `alpha / rank`.
    scaling: T,
    /// Cached device-resident `[1]` tensor holding `scaling` to avoid per-forward uploads.
    scaling_var: Var<T, B>,
    /// Whether DoRA weight decomposition is enabled.
    pub use_dora: bool,
    /// Precomputed detached per-row squared norm `||W_{0,i}||^2`: `[out_features]`.
    base_row_norm_sq: Option<Tensor<T, B>>,
    /// Cached device-resident `[1]` tensor holding `2 * scaling` (only when `use_dora` is true).
    two_s_t: Option<Tensor<T, B>>,
    /// Cached device-resident `[1]` tensor holding `scaling * scaling` (only when `use_dora` is true).
    s_sq_t: Option<Tensor<T, B>>,
    /// Cached device-resident `[1]` tensor holding `dora_eps::<T>()` (only when `use_dora` is true).
    dora_eps_t: Option<Tensor<T, B>>,
    /// Opt-in per-step cache for detached DoRA row-norm denominators, shared
    /// across `Clone` so checkpoint recomputation reuses the forward denominator.
    dora_denom_cache: Arc<Mutex<DoraDenomCache<T, B>>>,
    /// Detached denominator saved during DoRA [`Self::merge_into_base`] for exact unmerge.
    merged_denom: Option<Tensor<T, B>>,
    /// Backup of `W_0` saved during DoRA merge only if any magnitude entry is near zero.
    unmerged_base_backup: Option<Tensor<T, B>>,
    /// Optional dropout on the adapter input path.
    pub dropout: Dropout,
    /// Whether the adapter branch is active during forward.
    pub enabled: bool,
    /// Whether the adapter update has already been folded into `base.weight`.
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
        Self::from_linear_with_dora(base, rank, alpha, dropout_p, false, seed)
    }

    /// Wrap an existing [`Linear`] layer with trainable LoRA matrices `A` and `B`
    /// and optional DoRA per-row magnitude vector `m`.
    ///
    /// Freezes `base.weight` and `base.bias` (`requires_grad = false`).
    ///
    /// # Errors
    ///
    /// Returns [`InitializationError`] if `rank == 0` or backend initialization fails.
    pub fn from_linear_with_dora(
        base: Linear<T, B>,
        rank: usize,
        alpha: f64,
        dropout_p: f64,
        use_dora: bool,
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
        let scaling_var = Var::new(Tensor::full_on([1], scaling, &backend)?, false)?;

        let (lora_magnitude, base_row_norm_sq, two_s_t, s_sq_t, dora_eps_t) = if use_dora {
            let w_sq = coeus_ops::mul(
                &frozen_base.weight.tensor,
                &frozen_base.weight.tensor,
                &backend,
            )?;
            let row_sum_sq = coeus_ops::sum_axis(&w_sq, 1, &backend)?.reshape([out_features]);
            let eps_t = Tensor::full_on(
                [1],
                <T as FloatElement>::from_f64(dora_eps::<T>()),
                &backend,
            )?;
            let norm_sq_eps = coeus_ops::add(&row_sum_sq, &eps_t, &backend)?;
            let init_mag = coeus_ops::sqrt(&norm_sq_eps, &backend)?;
            let two_s = Tensor::full_on([1], scaling + scaling, &backend)?;
            let s_sq = Tensor::full_on([1], scaling * scaling, &backend)?;
            (
                Some(Var::new(init_mag, true)?),
                Some(row_sum_sq),
                Some(two_s),
                Some(s_sq),
                Some(eps_t),
            )
        } else {
            (None, None, None, None, None)
        };

        Ok(Self {
            base: frozen_base,
            lora_a,
            lora_b,
            lora_magnitude,
            rank,
            scaling,
            scaling_var,
            use_dora,
            base_row_norm_sq,
            two_s_t,
            s_sq_t,
            dora_eps_t,
            dora_denom_cache: Arc::new(Mutex::new(DoraDenomCache::default())),
            merged_denom: None,
            unmerged_base_backup: None,
            dropout: Dropout::new(dropout_p),
            enabled: true,
            merged: false,
        })
    }

    /// Return the effective LoRA scaling multiplier `alpha / rank`.
    #[must_use]
    pub fn scaling(&self) -> T {
        self.scaling
    }

    /// Update the effective LoRA scaling multiplier, keeping the cached device
    /// `scaling_var`, `two_s_t`, and `s_sq_t` tensors in sync.
    ///
    /// # Errors
    ///
    /// Returns a backend error if creating the cached scalar tensors fails.
    pub fn set_scaling(&mut self, scaling: T) -> Result<(), B::Error> {
        let backend = B::default();
        self.scaling_var = Var::new(Tensor::full_on([1], scaling, &backend)?, false)?;
        if self.use_dora {
            self.two_s_t = Some(Tensor::full_on([1], scaling + scaling, &backend)?);
            self.s_sq_t = Some(Tensor::full_on([1], scaling * scaling, &backend)?);
        }
        self.scaling = scaling;
        self.clear_dora_cache();
        Ok(())
    }

    /// Enable per-step caching of the detached DoRA denominator and clear any
    /// previous cached value.
    ///
    /// Prefer [`Self::dora_cache_guard`] for panic/early-return safety.
    pub fn begin_dora_cache(&self) {
        let mut cache = self
            .dora_denom_cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        cache.active = true;
        cache.generation = cache.generation.wrapping_add(1);
        cache.denom = None;
    }

    /// Return an RAII guard that enables DoRA denominator caching for its
    /// lifetime and clears/disables it on drop.
    #[must_use]
    pub fn dora_cache_guard(&self) -> DoraCacheGuard<'_, T, B> {
        self.begin_dora_cache();
        DoraCacheGuard { layer: self }
    }

    /// Disable per-step caching of the detached DoRA denominator and drop any
    /// cached tensor immediately.
    pub fn end_dora_cache(&self) {
        let mut cache = self
            .dora_denom_cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        cache.active = false;
        cache.generation = cache.generation.wrapping_add(1);
        cache.denom = None;
    }

    /// Drop any cached detached DoRA denominator without changing whether the
    /// cache scope is active.
    pub fn clear_dora_cache(&self) {
        let mut cache = self
            .dora_denom_cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        cache.generation = cache.generation.wrapping_add(1);
        cache.denom = None;
    }

    /// Return the detached DoRA denominator, reusing the cached value only
    /// when a step cache scope is active via [`Self::begin_dora_cache`].
    fn get_or_compute_dora_denom(&self, backend: &B) -> Result<Tensor<T, B>, B::Error> {
        let start_gen = {
            let cache = self
                .dora_denom_cache
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if cache.active {
                if let Some(ref cached) = cache.denom {
                    return Ok(cached.clone());
                }
                cache.generation
            } else {
                drop(cache);
                return self.compute_dora_denom(backend);
            }
        };
        let denom = self.compute_dora_denom(backend)?;
        {
            let mut cache = self
                .dora_denom_cache
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if cache.active && cache.generation == start_gen {
                cache.denom = Some(denom.clone());
            }
        }
        Ok(denom)
    }

    /// Compute detached DoRA row norm denominator `sqrt(max(||W_0 + s B A||_row^2, 0) + eps)`
    /// using only `[d_out, r]` and `[r, r]` intermediates.
    ///
    /// Note on numerical precision: expanding `||W_0 + sBA||^2` via the Gram
    /// identity `||W_0||^2 + 2s <W_0, BA> + s^2 <B A A^T, B>` avoids allocating
    /// a `[d_out, d_in]` temporary matrix during forward, but can experience
    /// catastrophic cancellation when `sBA ≈ -W_0` (especially in `f16`/`bf16`).
    /// The `relu` clamp and dtype-aware [`dora_eps`] floor prevent negative
    /// radicands and division by zero.
    ///
    /// Must only be called when `!self.merged` so `self.base.weight` holds `W_0`.
    fn compute_dora_denom(&self, backend: &B) -> Result<Tensor<T, B>, B::Error> {
        let base_nsq = self
            .base_row_norm_sq
            .as_ref()
            .expect("invariant: use_dora implies base_row_norm_sq is Some");
        let w0 = &self.base.weight.tensor;
        let out_features = w0.shape()[0];
        let a = &self.lora_a.tensor;
        let b = &self.lora_b.tensor;
        let a_t = a.t();

        let w0_at = coeus_ops::matmul(w0, &a_t, backend)?;
        let aa_t = coeus_ops::matmul(a, &a_t, backend)?;
        let b_aat = coeus_ops::matmul(b, &aa_t, backend)?;

        let cross_prod = coeus_ops::mul(&w0_at, b, backend)?;
        let cross = coeus_ops::sum_axis(&cross_prod, 1, backend)?.reshape([out_features]);
        let quad_prod = coeus_ops::mul(&b_aat, b, backend)?;
        let quad = coeus_ops::sum_axis(&quad_prod, 1, backend)?.reshape([out_features]);

        let two_s = self
            .two_s_t
            .as_ref()
            .expect("invariant: use_dora implies two_s_t is Some");
        let s_sq = self
            .s_sq_t
            .as_ref()
            .expect("invariant: use_dora implies s_sq_t is Some");
        let term1 = coeus_ops::mul(&cross, two_s, backend)?;
        let term2 = coeus_ops::mul(&quad, s_sq, backend)?;
        let nsq = coeus_ops::add(base_nsq, &term1, backend)?;
        let nsq = coeus_ops::add(&nsq, &term2, backend)?;
        let nsq_clamped = coeus_ops::relu(&nsq, backend)?;
        let eps_t = self
            .dora_eps_t
            .as_ref()
            .expect("invariant: use_dora implies dora_eps_t is Some");
        let nsq_eps = coeus_ops::add(&nsq_clamped, eps_t, backend)?;
        coeus_ops::sqrt(&nsq_eps, backend)
    }

    /// Enable or disable the LoRA/DoRA adapter branch without modifying weights.
    ///
    /// Disabling inside a `no_grad_guard()` yields the exact frozen base model
    /// output for Anchor-KL regularization.
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
        self.clear_dora_cache();
    }

    /// Fold the adapter update into `base.weight` in place.
    ///
    /// For standard LoRA, folds `scaling * (lora_b @ lora_a)`.
    /// For DoRA, folds `(m / denom) * (W_0 + scaling * B @ A)` and saves `denom`
    /// (plus a backup of `W_0` only if any magnitude entry is near zero) for
    /// exact [`Self::unmerge_from_base`].
    ///
    /// No-op if already merged.
    ///
    /// # Errors
    ///
    /// Returns a backend error if matmul, norm, or weight update fails.
    pub fn merge_into_base(&mut self) -> Result<(), B::Error> {
        if self.merged {
            return Ok(());
        }
        let backend = B::default();
        let out_features = self.base.weight.tensor.shape()[0];
        let delta = coeus_ops::matmul(&self.lora_b.tensor, &self.lora_a.tensor, &backend)?;
        let scaled = coeus_ops::mul(&delta, &self.scaling_var.tensor, &backend)?;
        drop(delta);
        let w_plus = coeus_ops::add(&self.base.weight.tensor, &scaled, &backend)?;
        drop(scaled);
        if self.use_dora {
            let mag = self
                .lora_magnitude
                .as_ref()
                .expect("invariant: use_dora implies lora_magnitude is Some");
            let denom = self.compute_dora_denom(&backend)?;
            let zero_guard = <T as FloatElement>::from_f64(dora_eps::<T>());
            let mag_host = mag.tensor.host_cow_on(&backend)?;
            let needs_backup = mag_host
                .iter()
                .any(|&v| coeus_core::Float::abs(v) <= zero_guard);
            self.unmerged_base_backup = if needs_backup {
                Some(self.base.weight.tensor.clone())
            } else {
                None
            };
            let ratio = coeus_ops::div(&mag.tensor, &denom, &backend)?.reshape([out_features, 1]);
            let merged_w = coeus_ops::mul(&w_plus, &ratio, &backend)?;
            drop(w_plus);
            drop(ratio);
            self.merged_denom = Some(denom);
            self.base.weight = Var::new(merged_w, false)?;
        } else {
            self.base.weight = Var::new(w_plus, false)?;
        }
        self.clear_dora_cache();
        self.merged = true;
        Ok(())
    }

    /// Restore `base.weight` from a merged adapter state.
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
        if self.use_dora {
            if let Some(orig_w) = self.unmerged_base_backup.take() {
                self.merged_denom = None;
                self.base.weight = Var::new(orig_w, false)?;
                self.merged = false;
                return Ok(());
            }
            let out_features = self.base.weight.tensor.shape()[0];
            let mag = self
                .lora_magnitude
                .as_ref()
                .expect("invariant: use_dora implies lora_magnitude is Some");
            let denom = self
                .merged_denom
                .take()
                .expect("invariant: merged DoRA retains merged_denom or unmerged_base_backup");
            let inv_ratio =
                coeus_ops::div(&denom, &mag.tensor, &backend)?.reshape([out_features, 1]);
            let w_plus = coeus_ops::mul(&self.base.weight.tensor, &inv_ratio, &backend)?;
            let delta = coeus_ops::matmul(&self.lora_b.tensor, &self.lora_a.tensor, &backend)?;
            let scaled = coeus_ops::mul(&delta, &self.scaling_var.tensor, &backend)?;
            let unmerged_w = coeus_ops::sub(&w_plus, &scaled, &backend)?;
            self.base.weight = Var::new(unmerged_w, false)?;
        } else {
            let delta = coeus_ops::matmul(&self.lora_b.tensor, &self.lora_a.tensor, &backend)?;
            let scaled = coeus_ops::mul(&delta, &self.scaling_var.tensor, &backend)?;
            let unmerged_w = coeus_ops::sub(&self.base.weight.tensor, &scaled, &backend)?;
            self.base.weight = Var::new(unmerged_w, false)?;
        }
        self.clear_dora_cache();
        self.merged = false;
        Ok(())
    }
}

impl<T: Float + FloatElement + coeus_cpu::RealScalar, B: coeus_ops::BackendOps<T> + Default>
    Module<T, B> for LoraLinear<T, B>
{
    fn parameters(&self) -> Vec<Var<T, B>> {
        let mut params = vec![self.lora_a.clone(), self.lora_b.clone()];
        if let Some(ref mag) = self.lora_magnitude {
            params.push(mag.clone());
        }
        params
    }

    fn named_parameters(&self) -> Vec<coeus_autograd::Parameter<T, B>> {
        let mut params = vec![
            coeus_autograd::Parameter::new(self.lora_a.clone(), "lora_a.weight"),
            coeus_autograd::Parameter::new(self.lora_b.clone(), "lora_b.weight"),
        ];
        if let Some(ref mag) = self.lora_magnitude {
            params.push(coeus_autograd::Parameter::new(
                mag.clone(),
                "lora_magnitude",
            ));
        }
        params
    }

    fn forward(&self, input: &Var<T, B>) -> Result<Var<T, B>, ModuleError<B::Error>> {
        if !self.enabled {
            if !self.merged {
                return self.base.forward(input);
            }
            let input_shape = input.tensor.shape();
            let in_features = input_shape[input_shape.len() - 1];
            let out_features = self.base.weight.tensor.shape()[0];
            let rows: usize = input_shape[..input_shape.len() - 1].iter().product();
            let flat = if input_shape.len() == 2 {
                input.clone()
            } else {
                coeus_autograd::reshape(input, [rows, in_features])?
            };
            let out_flat = if self.use_dora {
                if let Some(ref orig_w) = self.unmerged_base_backup {
                    let w_var = Var::new(orig_w.clone(), false)?;
                    let w_t = coeus_autograd::transpose_2d(&w_var)?;
                    coeus_autograd::matmul(&flat, &w_t)?
                } else {
                    let backend = B::default();
                    let mag = self
                        .lora_magnitude
                        .as_ref()
                        .expect("invariant: use_dora implies lora_magnitude is Some");
                    let denom = self.merged_denom.as_ref().expect(
                        "invariant: merged DoRA retains merged_denom or unmerged_base_backup",
                    );
                    let inv_ratio =
                        coeus_ops::div(denom, &mag.tensor, &backend)?.reshape([1, out_features]);
                    let inv_ratio_var = Var::new(inv_ratio, false)?;
                    let w_t = coeus_autograd::transpose_2d(&self.base.weight)?;
                    let base_lin = coeus_autograd::matmul(&flat, &w_t)?;
                    let w_plus_out = coeus_autograd::mul(&base_lin, &inv_ratio_var)?;
                    let a_t = coeus_autograd::transpose_2d(&self.lora_a)?;
                    let b_t = coeus_autograd::transpose_2d(&self.lora_b)?;
                    let hidden = coeus_autograd::matmul(&flat, &a_t)?;
                    let hidden_scaled = coeus_autograd::mul(&hidden, &self.scaling_var)?;
                    let delta_flat = coeus_autograd::matmul(&hidden_scaled, &b_t)?;
                    coeus_autograd::sub(&w_plus_out, &delta_flat)?
                }
            } else {
                let w_t = coeus_autograd::transpose_2d(&self.base.weight)?;
                let base_lin = coeus_autograd::matmul(&flat, &w_t)?;
                let a_t = coeus_autograd::transpose_2d(&self.lora_a)?;
                let b_t = coeus_autograd::transpose_2d(&self.lora_b)?;
                let hidden = coeus_autograd::matmul(&flat, &a_t)?;
                let hidden_scaled = coeus_autograd::mul(&hidden, &self.scaling_var)?;
                let delta_flat = coeus_autograd::matmul(&hidden_scaled, &b_t)?;
                coeus_autograd::sub(&base_lin, &delta_flat)?
            };
            let out_flat = if let Some(ref bias) = self.base.bias {
                coeus_autograd::add(&out_flat, bias)?
            } else {
                out_flat
            };
            return if input_shape.len() == 2 {
                Ok(out_flat)
            } else {
                let mut out_shape = input_shape.to_vec();
                if let Some(last) = out_shape.last_mut() {
                    *last = out_features;
                }
                Ok(coeus_autograd::reshape(&out_flat, out_shape)?)
            };
        }

        if self.merged {
            return self.base.forward(input);
        }

        let input_shape = input.tensor.shape();
        let in_features = input_shape[input_shape.len() - 1];
        let out_features = self.base.weight.tensor.shape()[0];
        let rows: usize = input_shape[..input_shape.len() - 1].iter().product();

        let dropped = self.dropout.forward(input)?;
        let flat_drop = if input_shape.len() == 2 {
            dropped
        } else {
            coeus_autograd::reshape(&dropped, [rows, in_features])?
        };
        let a_t = coeus_autograd::transpose_2d(&self.lora_a)?;
        let b_t = coeus_autograd::transpose_2d(&self.lora_b)?;
        let hidden = coeus_autograd::matmul(&flat_drop, &a_t)?;
        // Apply scaling on the rank-r intermediate ([rows, r]) rather than [rows, d_out].
        let hidden_scaled = coeus_autograd::mul(&hidden, &self.scaling_var)?;
        let delta_flat = coeus_autograd::matmul(&hidden_scaled, &b_t)?;

        if self.use_dora {
            let backend = B::default();
            let flat_in = if input_shape.len() == 2 {
                input.clone()
            } else {
                coeus_autograd::reshape(input, [rows, in_features])?
            };
            let w_t = coeus_autograd::transpose_2d(&self.base.weight)?;
            let base_lin = coeus_autograd::matmul(&flat_in, &w_t)?;
            let combined = coeus_autograd::add(&base_lin, &delta_flat)?;
            let denom = self.get_or_compute_dora_denom(&backend)?;
            let denom_var = Var::new(denom, false)?;
            let mag = self
                .lora_magnitude
                .as_ref()
                .expect("invariant: use_dora implies lora_magnitude is Some");
            let ratio = coeus_autograd::div(mag, &denom_var)?;
            let ratio_2d = coeus_autograd::reshape(&ratio, [1, out_features])?;
            let scaled_out = coeus_autograd::mul(&combined, &ratio_2d)?;
            let out_flat = if let Some(ref bias) = self.base.bias {
                coeus_autograd::add(&scaled_out, bias)?
            } else {
                scaled_out
            };
            if input_shape.len() == 2 {
                Ok(out_flat)
            } else {
                let mut out_shape = input_shape.to_vec();
                if let Some(last) = out_shape.last_mut() {
                    *last = out_features;
                }
                Ok(coeus_autograd::reshape(&out_flat, out_shape)?)
            }
        } else {
            let base_out = self.base.forward(input)?;
            let delta = if input_shape.len() == 2 {
                delta_flat
            } else {
                let mut out_shape = input_shape.to_vec();
                if let Some(last) = out_shape.last_mut() {
                    *last = out_features;
                }
                coeus_autograd::reshape(&delta_flat, out_shape)?
            };
            Ok(coeus_autograd::add(&base_out, &delta)?)
        }
    }

    /// Load updated adapter parameters.
    ///
    /// If the layer is currently merged and unmerging fails, all adapter fields
    /// and `base.weight` are left completely untouched. If re-merging after
    /// updating fails, the previous adapter parameters and merged `base.weight`
    /// are restored atomically.
    fn load_parameters(&mut self, params: &[Var<T, B>]) {
        let was_merged = self.merged;
        if was_merged {
            let prev_w = self.base.weight.clone();
            let prev_a = self.lora_a.clone();
            let prev_b = self.lora_b.clone();
            let prev_mag = self.lora_magnitude.clone();
            let prev_denom = self.merged_denom.clone();
            let prev_backup = self.unmerged_base_backup.clone();
            if self.unmerge_from_base().is_err() {
                self.base.weight = prev_w;
                self.merged_denom = prev_denom;
                self.unmerged_base_backup = prev_backup;
                self.merged = true;
                return;
            }
            self.lora_a = params[0].clone();
            self.lora_b = params[1].clone();
            if self.use_dora && params.len() > 2 {
                self.lora_magnitude = Some(params[2].clone());
            }
            if self.merge_into_base().is_err() {
                self.base.weight = prev_w;
                self.lora_a = prev_a;
                self.lora_b = prev_b;
                self.lora_magnitude = prev_mag;
                self.merged_denom = prev_denom;
                self.unmerged_base_backup = prev_backup;
                self.merged = true;
            }
            return;
        }
        self.lora_a = params[0].clone();
        self.lora_b = params[1].clone();
        if self.use_dora && params.len() > 2 {
            self.lora_magnitude = Some(params[2].clone());
        }
        self.clear_dora_cache();
    }

    fn train(&mut self, mode: bool) {
        self.base.train(mode);
        self.dropout.set_training(mode);
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "unit test assertions surface failures immediately by design"
)]
mod tests {
    use super::*;

    #[test]
    fn dora_set_scaling_keeps_cached_scalars_in_sync() {
        let base = Linear::<f32, MoiraiBackend>::with_seed(8, 6, false, 11).unwrap();
        let mut dora = LoraLinear::from_linear_with_dora(base, 3, 6.0, 0.0, true, 17).unwrap();
        // Set non-zero lora_b so scaling affects the Gram denominator.
        let b_data: Vec<f32> = (0..18).map(|i| (i as f32) * 0.05 - 0.4).collect();
        dora.lora_b = Var::new(Tensor::from_slice([6, 3], &b_data).unwrap(), false).unwrap();

        let new_scale = 0.75_f32;
        dora.set_scaling(new_scale).unwrap();
        assert!((dora.scaling() - new_scale).abs() < 1e-7);
        assert!((dora.two_s_t.as_ref().unwrap().as_slice()[0] - (2.0 * new_scale)).abs() < 1e-7);
        assert!(
            (dora.s_sq_t.as_ref().unwrap().as_slice()[0] - (new_scale * new_scale)).abs() < 1e-7
        );
        assert!(
            (dora.dora_eps_t.as_ref().unwrap().as_slice()[0] - (dora_eps::<f32>() as f32)).abs()
                < 1e-12
        );

        let backend = MoiraiBackend;
        let denom = dora.compute_dora_denom(&backend).unwrap();
        // Direct full-matrix reference row norms of W_0 + s * (B @ A).
        let w0 = &dora.base.weight.tensor;
        let delta = coeus_ops::matmul(&dora.lora_b.tensor, &dora.lora_a.tensor, &backend).unwrap();
        let s_t = Tensor::full_on([1], new_scale, &backend).unwrap();
        let w_eff = coeus_ops::add(
            w0,
            &coeus_ops::mul(&delta, &s_t, &backend).unwrap(),
            &backend,
        )
        .unwrap();
        let w_sq = coeus_ops::mul(&w_eff, &w_eff, &backend).unwrap();
        let ref_nsq = coeus_ops::sum_axis(&w_sq, 1, &backend).unwrap();
        let eps = dora_eps::<f32>() as f32;
        for (i, (&got, &nsq)) in denom
            .as_slice()
            .iter()
            .zip(ref_nsq.as_slice().iter())
            .enumerate()
        {
            let want = (nsq + eps).sqrt();
            assert!((got - want).abs() < 1e-5, "row {i}: got={got} want={want}");
        }
    }

    #[test]
    fn dora_denom_cache_scope_reuses_within_step_and_never_stales_outside() {
        let base = Linear::<f32, MoiraiBackend>::with_seed(6, 4, false, 23).unwrap();
        let mut dora = LoraLinear::from_linear_with_dora(base, 2, 4.0, 0.0, true, 29).unwrap();
        let backend = MoiraiBackend;
        let x = Var::new(
            Tensor::from_slice_on(
                [2, 6],
                &(0..12).map(|i| i as f32 * 0.1 - 0.5).collect::<Vec<_>>(),
                &backend,
            )
            .unwrap(),
            false,
        )
        .unwrap();

        let y0 = dora.forward(&x).unwrap();
        // Mutating lora_b outside a cache scope must be reflected immediately.
        let b1 = vec![0.4_f32; 8];
        dora.lora_b =
            Var::new(Tensor::from_slice_on([4, 2], &b1, &backend).unwrap(), false).unwrap();
        let y1 = dora.forward(&x).unwrap();
        let diff_01: f32 = y0
            .tensor
            .as_slice()
            .iter()
            .zip(y1.tensor.as_slice().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(
            diff_01 > 1e-3,
            "expected output change after mutating lora_b"
        );

        // Inside cache scope, output matches uncached exact output and populates cache.
        dora.begin_dora_cache();
        let y1_cached = dora.forward(&x).unwrap();
        let has_cached = dora
            .dora_denom_cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .denom
            .is_some();
        assert!(
            has_cached,
            "expected DoRA denom cache to populate during active scope"
        );
        for (&a, &b) in y1
            .tensor
            .as_slice()
            .iter()
            .zip(y1_cached.tensor.as_slice().iter())
        {
            assert!((a - b).abs() < 1e-6);
        }

        // Ending the scope clears the cache and keeps subsequent mutations fresh.
        dora.end_dora_cache();
        let cleared = dora
            .dora_denom_cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .denom
            .is_none();
        assert!(cleared, "expected end_dora_cache to drop cached denom");

        let b2 = vec![-0.3_f32; 8];
        dora.lora_b =
            Var::new(Tensor::from_slice_on([4, 2], &b2, &backend).unwrap(), false).unwrap();
        let y2 = dora.forward(&x).unwrap();
        let diff_12: f32 = y1
            .tensor
            .as_slice()
            .iter()
            .zip(y2.tensor.as_slice().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(diff_12 > 1e-3, "expected fresh denom after end_dora_cache");
    }
}
