//! RMS normalization layers and helpers.
//!
//! [`RMSNorm`] rescales activations by their root-mean-square value over the
//! last dimension without subtracting the mean.

use super::validation;
use crate::module::{Module, ModuleError};
use coeus_autograd::Var;
use coeus_core::{Float, MoiraiBackend, Storage};
use coeus_tensor::Tensor;

/// Functional (stateless) RMS normalization.
///
/// Applies RMSNorm over the last dimension of an input with rank at least 2 (`[..., D]`).
/// `weight` defaults to ones of shape `[D]`.
///
/// # Errors
///
/// Returns a typed module or backend failure when the input has rank less than 2,
/// the weight shape differs from the trailing dimension, epsilon is invalid,
/// or a backend operation fails.
pub fn rms_norm<
    T: coeus_core::FloatElement + Float + coeus_cpu::RealScalar,
    B: coeus_ops::BackendOps<T> + Default,
>(
    input: &Var<T, B>,
    weight: Option<&Var<T, B>>,
    eps: f64,
) -> Result<Var<T, B>, ModuleError<B::Error>> {
    let d = input.tensor.shape().last().copied().unwrap_or(1);
    let backend = B::default();
    let w = match weight {
        Some(weight) => weight.clone(),
        None => Var::new(Tensor::ones_on([d], &backend)?, false)?,
    };
    RMSNorm::from_parts(w, eps)?.forward(input)
}

/// Root Mean Square Normalization (RMSNorm) module.
///
/// Applies RMSNorm over the last dimension of a tensor with rank at least 2 (`[..., D]`).
#[derive(Clone)]
pub struct RMSNorm<T: Float, B: coeus_ops::BackendOps<T> + Default = MoiraiBackend> {
    /// Trainable scale parameter gamma: `[D]`.
    pub weight: Var<T, B>,
    /// Small value for numerical stability.
    pub eps: f64,
    /// Cached epsilon tensor: `[1]`.
    eps_t: Tensor<T, B>,
}

impl<T: coeus_core::FloatElement + Float, B: coeus_ops::BackendOps<T> + Default> RMSNorm<T, B> {
    /// Create a new RMSNorm layer for a given feature dimension.
    pub fn new(normalized_shape: usize, eps: f64) -> Result<Self, B::Error> {
        let backend = B::default();
        let weight = Var::new(Tensor::ones_on([normalized_shape], &backend)?, true)?;
        let eps_t = Tensor::full_on([1], coeus_core::FloatElement::from_f64(eps), &backend)?;
        Ok(Self { weight, eps, eps_t })
    }

    /// Create an RMSNorm layer from existing parameters.
    pub fn from_parts(weight: Var<T, B>, eps: f64) -> Result<Self, B::Error> {
        let backend = B::default();
        let eps_t = Tensor::full_on([1], coeus_core::FloatElement::from_f64(eps), &backend)?;
        Ok(Self { weight, eps, eps_t })
    }
}

/// Implements the [`crate::module::Module`] interface for [`RMSNorm`].
impl<
        T: coeus_core::FloatElement + Float + coeus_cpu::RealScalar,
        B: coeus_ops::BackendOps<T> + Default,
    > Module<T, B> for RMSNorm<T, B>
{
    fn parameters(&self) -> Vec<Var<T, B>> {
        vec![self.weight.clone()]
    }

    fn load_parameters(&mut self, params: &[Var<T, B>]) {
        self.weight = params[0].clone();
    }

    fn forward(&self, input: &Var<T, B>) -> Result<Var<T, B>, ModuleError<B::Error>> {
        const MODULE: &str = "RMSNorm";
        let shape = input.tensor.shape_cloned();
        if shape.len() < 2 {
            return Err(validation::invalid_rank(MODULE, "at least 2", shape.len()));
        }
        let d = shape[shape.len() - 1];
        if self.weight.tensor.shape() != [d] {
            return Err(validation::shape_mismatch(
                MODULE,
                "weight",
                &[d],
                self.weight.tensor.shape(),
            ));
        }
        if !self.eps.is_finite() || self.eps < 0.0 {
            return Err(ModuleError::InvalidEpsilon { module: MODULE });
        }
        let backend = B::default();

        // ── Fused inference fast path (computes in f32 internally on GPU) ──
        let eps_f32 = self.eps as f32;
        if !coeus_autograd::is_grad_enabled()
            && eps_f32.is_finite()
            && (self.eps == 0.0 || eps_f32 > 0.0)
        {
            let n = shape[..shape.len() - 1]
                .iter()
                .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
                .ok_or_else(|| {
                    validation::shape_mismatch(
                        MODULE,
                        "flattened leading dims",
                        &[usize::MAX, d],
                        &shape,
                    )
                })?;
            let x_offset = input.tensor.layout().offset();
            let x_compact = input.tensor.is_contiguous()
                && x_offset == 0
                && input.tensor.storage().len() == input.tensor.numel();
            let w_compact = self.weight.tensor.is_contiguous()
                && self.weight.tensor.layout().offset() == 0
                && self.weight.tensor.storage().len() == self.weight.tensor.numel();
            if x_compact && w_compact {
                if let Some(res) = backend.try_rms_norm_storage(
                    input.tensor.storage(),
                    self.weight.tensor.storage(),
                    n,
                    d,
                    eps_f32,
                ) {
                    let out_buf = res.map_err(|source| validation::backend(MODULE, source))?;
                    let out_layout = coeus_core::Layout::new(shape);
                    let out_tensor = Tensor::from_raw_parts(out_buf, out_layout);
                    return Ok(Var::new(out_tensor, false)?);
                }
            } else if input.tensor.is_contiguous()
                && w_compact
                && x_offset
                    .checked_add(input.tensor.numel())
                    .is_some_and(|end| {
                        end <= input.tensor.storage().len() && u32::try_from(end).is_ok()
                    })
            {
                if let Some(res) = backend.try_rms_norm_offset_storage(
                    input.tensor.storage(),
                    x_offset,
                    self.weight.tensor.storage(),
                    n,
                    d,
                    eps_f32,
                ) {
                    let out_buf = res.map_err(|source| validation::backend(MODULE, source))?;
                    let out_layout = coeus_core::Layout::new(shape);
                    let out_tensor = Tensor::from_raw_parts(out_buf, out_layout);
                    return Ok(Var::new(out_tensor, false)?);
                }
            }
        }

        // Flatten leading dimensions to `[N, D]` for the 2D `rmsnorm` kernel.
        let flattened = if shape.len() == 2 {
            input.clone()
        } else {
            let n = shape[..shape.len() - 1]
                .iter()
                .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
                .ok_or_else(|| {
                    validation::shape_mismatch(
                        MODULE,
                        "flattened leading dims",
                        &[usize::MAX, d],
                        &shape,
                    )
                })?;
            coeus_autograd::reshape(input, [n, d])?
        };

        // ── Mean square ──
        let x_sq = coeus_ops::mul(&flattened.tensor, &flattened.tensor, &backend)?;
        let mut rms = coeus_ops::mean_axis(&x_sq, 1, &backend)
            .map_err(|source| validation::backend(MODULE, source))?; // [N, 1]

        // ── RMS ──
        coeus_ops::add_assign(&mut rms, &self.eps_t, &backend)
            .map_err(|source| validation::backend(MODULE, source))?;
        coeus_ops::sqrt_assign(&mut rms, &backend)
            .map_err(|source| validation::backend(MODULE, source))?;

        // ── Normalize ──
        let x_hat = coeus_ops::div(&flattened.tensor, &rms, &backend)?; // [N, D]

        // ── Scale ──
        let w_reshaped = self.weight.tensor.reshape([1, d]);
        let out_tensor = coeus_ops::mul(&x_hat, &w_reshaped, &backend)?;

        let normed = coeus_autograd::rmsnorm(&flattened, &self.weight, out_tensor, x_hat, rms)?;
        if shape.len() == 2 {
            Ok(normed)
        } else {
            Ok(coeus_autograd::reshape(&normed, shape)?)
        }
    }
}
