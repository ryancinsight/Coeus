//! elastix's automatic parameter estimation for adaptive stochastic gradient
//! descent, split at the image boundary.
//!
//! The estimation (Klein et al. 2009, §4; elastix
//! `AutomaticParameterEstimationOriginal`) needs two kinds of input. The
//! transform-Jacobian statistics over the fixed-image samples are image and
//! transform knowledge this crate does not have, so the caller computes them
//! into [`JacobianTerms`]. The gradient statistics need only the objective, so
//! [`sample_gradient_statistics`] measures them here. Both are taken in the
//! preconditioned coordinates `μ̃ⱼ = μⱼ·√scaleⱼ` that make this family's
//! `g/scale` step a plain gradient step — elastix's scaled space with elastix
//! scale `√scaleⱼ`: Jacobian columns and gradient components are divided by
//! `√scaleⱼ`.

use coeus_core::{FloatElement, NumericElement};

use super::adaptive::AdaptiveStochasticGradientDescent;
use super::evaluate::{non_negative, nonzero, prepare, Counted};
use super::normal::NormalVariates;
use super::report::{ConfigError, MinimizerError};
use crate::objective::{ObjectiveScalar, SmoothObjective};

/// elastix `ComputeJacobianTerms` output, which the caller computes from the
/// transform Jacobians `Jⱼ` at the fixed-image samples `j` (columns divided by
/// `√scale`), with `C = mean_j(Jⱼᵀ Jⱼ)`.
#[derive(Clone, Copy, Debug)]
pub struct JacobianTerms<T> {
    /// `TrC = trace(C)`.
    pub trace: T,
    /// `TrCC = ‖C‖²_F`.
    pub squared_frobenius: T,
    /// `maxJJ = maxⱼ(‖Jⱼ‖²_F + 2√2·‖Jⱼ Jⱼᵀ‖_F)`.
    pub max_jj: T,
    /// `maxJCJ = maxⱼ(trace(Jⱼ C Jⱼᵀ) + 2√2·‖Jⱼ C Jⱼᵀ‖_F)`.
    pub max_jcj: T,
}

impl<T: ObjectiveScalar> JacobianTerms<T> {
    /// elastix's gradient-measurement count `⌈8·TrCC / TrC² / (K − 1)²⌉` with
    /// `K = 1.5`, at least 2: enough measurements that the mean squared
    /// gradient norm stays within `K` times its expectation at two standard
    /// deviations.
    pub fn gradient_measurements(&self) -> usize {
        let [trace, squared] = [self.trace, self.squared_frobenius].map(NumericElement::to_f64);
        if trace > 1e-14 && squared > 1e-14 {
            ((8.0 * squared / trace / trace / 0.25).ceil() as usize).max(2)
        } else {
            2
        }
    }

    /// elastix's perturbation `σ = δ / √maxJJ` around which gradients are
    /// sampled, `δ` being the largest voxel displacement allowed per step; 0
    /// when `maxJJ` vanishes.
    pub fn perturbation_sigma(&self, maximum_step_length: T) -> T {
        if NumericElement::to_f64(self.max_jj) > 1e-14 {
            maximum_step_length / self.max_jj.sqrt_val()
        } else {
            T::ZERO
        }
    }
}

/// Mean squared norms of sampled gradients, elastix `SampleGradients`.
#[derive(Clone, Copy, Debug)]
pub struct GradientStatistics<T> {
    /// `gg`: mean `‖g‖²` of the exact gradients.
    pub exact_squared_norm: T,
    /// `ee`: mean `‖g − g̃‖²` between exact and stochastic gradients; zero for
    /// an exact optimizer gradient.
    pub error_squared_norm: T,
}

/// Measure [`GradientStatistics`] at `measurements` points drawn as
/// `μ̃ ~ N(μ̃₀, σ²I)` around `center`: the exact gradient from `exact`, the
/// stochastic one from `approximate` at the same point (a metric on a fresh
/// random sample set), both in preconditioned coordinates.
///
/// # Errors
///
/// [`MinimizerError`] for mismatched lengths or scales, a negative `σ`, zero
/// measurements, or a failed gradient evaluation.
pub fn sample_gradient_statistics<T, E, A>(
    (exact, approximate): (&E, &A),
    center: &[T],
    scales: Option<&[T]>,
    (perturbation_sigma, measurements, seed): (T, usize, u64),
) -> Result<GradientStatistics<T>, MinimizerError>
where
    T: ObjectiveScalar,
    E: SmoothObjective<T> + ?Sized,
    A: SmoothObjective<T> + ?Sized,
{
    non_negative("perturbation_sigma", perturbation_sigma)?;
    nonzero("measurements", measurements)?;
    let roots: Vec<T> = prepare(exact, center, scales)?
        .into_iter()
        .map(|scale| scale.sqrt_val())
        .collect();
    if approximate.parameter_count() != center.len() {
        return Err(ConfigError::LengthMismatch {
            field: "approximate",
            expected: center.len(),
            actual: approximate.parameter_count(),
        }
        .into());
    }
    let (mut exact_counted, mut approximate_counted) =
        (Counted::new(exact), Counted::new(approximate));
    let mut deviates = NormalVariates::new(seed);
    let mut point = vec![T::ZERO; center.len()];
    let mut exact_gradient = vec![T::ZERO; center.len()];
    let mut approximate_gradient = vec![T::ZERO; center.len()];
    let (mut gg, mut ee) = (T::ZERO, T::ZERO);
    for measurement in 0..measurements {
        for ((slot, start), root) in point.iter_mut().zip(center).zip(&roots) {
            *slot = *start
                + perturbation_sigma * <T as FloatElement>::from_f64(deviates.next()) / *root;
        }
        exact_counted.value_and_gradient(&point, &mut exact_gradient, measurement)?;
        approximate_counted.value_and_gradient(&point, &mut approximate_gradient, measurement)?;
        for ((g, a), root) in exact_gradient.iter().zip(&approximate_gradient).zip(&roots) {
            let (g, a) = (*g / *root, *a / *root);
            gg += g * g;
            ee += (g - a) * (g - a);
        }
    }
    let count = <T as FloatElement>::from_f64(measurements as f64);
    Ok(GradientStatistics {
        exact_squared_norm: gg / count,
        error_squared_norm: ee / count,
    })
}

impl<T: ObjectiveScalar> AdaptiveStochasticGradientDescent<T> {
    /// Apply elastix's automatic parameter estimation (Klein et al. 2009,
    /// `AutomaticParameterEstimationOriginal`): with `σ₁² = gg/TrC` and
    /// `σ₃² = ee/TrC`, the gain is `a = A·δ/(σ₁·√maxJCJ)` scaled by the noise
    /// factor `σ₁²/(σ₁² + σ₃²)`, `α = 1`, and the sigmoid becomes
    /// `f_max = 1`, `f_min = −0.99 + 0.98·noise`, `ω = max(10⁻¹⁴,
    /// ζ·σ₃²·√TrCC)`. `δ` is the largest voxel displacement one step may cause
    /// (elastix: the mean voxel spacing) and `ζ` the sigmoid scale factor
    /// (elastix default 0.1). `A` is this optimizer's
    /// [`Self::gain_offset`]. Degenerate statistics leave `a = 0`, which
    /// [`Self::validate`] then rejects.
    #[must_use]
    pub fn with_estimated_parameters(
        self,
        jacobian: &JacobianTerms<T>,
        gradients: &GradientStatistics<T>,
        maximum_step_length: T,
        sigmoid_scale_factor: T,
    ) -> Self {
        let [trace, squared, max_jcj, gg, ee, delta, zeta, offset] = [
            jacobian.trace,
            jacobian.squared_frobenius,
            jacobian.max_jcj,
            gradients.exact_squared_norm,
            gradients.error_squared_norm,
            maximum_step_length,
            sigmoid_scale_factor,
            self.gain_offset,
        ]
        .map(NumericElement::to_f64);
        let sigma1 = if gg > 1e-14 && trace > 1e-14 {
            (gg / trace).sqrt()
        } else {
            0.0
        };
        let sigma3 = if ee > 1e-14 && trace > 1e-14 {
            (ee / trace).sqrt()
        } else {
            0.0
        };
        let a_max = if sigma1 > 1e-14 && max_jcj > 1e-14 {
            offset * delta / sigma1 / max_jcj.sqrt()
        } else {
            0.0
        };
        let noise = sigma1 * sigma1 / (sigma1 * sigma1 + sigma3 * sigma3 + 1e-14);
        let of = <T as FloatElement>::from_f64;
        Self {
            step_gain: of(a_max * noise),
            gain_decay: T::ONE,
            sigmoid_max: T::ONE,
            sigmoid_min: of(-0.99 + 0.98 * noise),
            sigmoid_scale: of((zeta * sigma3 * sigma3 * squared.sqrt()).max(1e-14)),
            ..self
        }
    }
}
