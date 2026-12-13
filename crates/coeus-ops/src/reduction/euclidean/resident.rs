//! Backend-resident composition. Keep both axis reductions parallel and
//! give providers the option to fuse the maps between them.
use crate::{
    abs, add, div, elementwise_unary, eq, gt, mul, sub, sum_axis, ElementwiseOps, ReductionOps,
    UnaryOp,
};
use coeus_core::{ComputeBackend, Float};
use coeus_tensor::Tensor;

pub(super) struct Factors<T: Float, B: ComputeBackend> {
    scale: Tensor<T, B>,
    sum: Tensor<T, B>,
}

/// Operations used by the two reductions of a scaled Euclidean
/// norm. All reduced operands have singleton dimensions for broadcasting.
pub enum EuclideanStep<'a, T: Float, B: ComputeBackend> {
    /// Global maximum of the contiguous, flattened magnitudes.
    Maximum(&'a Tensor<T, B>),
    /// Global sum of the contiguous, flattened normalized squares.
    Sum(&'a Tensor<T, B>),
    /// Square x/m with m = max(abs(x)) replaced by one for zero or infinity.
    Squares(&'a Tensor<T, B>, &'a Tensor<T, B>),
    /// Reconstruct m * sqrt(sum) from the scale and normalized square sum.
    Length(&'a Tensor<T, B>, &'a Tensor<T, B>),
    /// Apply the cotangent using x, scale, normalized square sum and output seed.
    Pullback(
        &'a Tensor<T, B>,
        &'a Tensor<T, B>,
        &'a Tensor<T, B>,
        &'a Tensor<T, B>,
    ),
}

fn safe<T: Float, B: ElementwiseOps<T>>(
    v: &Tensor<T, B>,
    backend: &B,
) -> Result<Tensor<T, B>, B::Error> {
    // Guard before division. Arithmetic masking cannot discard a NaN.
    let zero = Tensor::zeros_on(v.shape_cloned(), backend)?;
    add(v, &eq(v, &zero, backend)?, backend)
}

fn divisor<T: Float, B: ElementwiseOps<T>>(
    m: &Tensor<T, B>,
    backend: &B,
) -> Result<Tensor<T, B>, B::Error> {
    // -threshold(-m, -infinity, -1) preserves finite magnitudes and maps
    // infinity to one. Infinite inputs then give infinite square sums.
    const LIMIT: u64 = (f32::NEG_INFINITY.to_bits() as u64) | (((-1.0_f32).to_bits() as u64) << 32);
    let neg = elementwise_unary(m, backend, UnaryOp::Neg)?;
    let bounded = elementwise_unary(&neg, backend, UnaryOp::Threshold(LIMIT))?;
    safe(&abs(&bounded, backend)?, backend)
}

impl<T: Float, B: ElementwiseOps<T> + ReductionOps<T> + Default> EuclideanStep<'_, T, B> {
    /// Evaluate with provider primitives on backends without expression fusion.
    ///
    /// # Errors
    /// Propagates provider and layout errors.
    pub fn evaluate(self, backend: &B) -> Result<Tensor<T, B>, B::Error> {
        match self {
            Self::Maximum(x) => crate::max_axis(x, 0, backend),
            Self::Sum(x) => sum_axis(x, 0, backend),
            Self::Squares(x, m) => {
                let z = div(x, &divisor(m, backend)?, backend)?;
                mul(&z, &z, backend)
            }
            Self::Length(m, sum) => {
                let root = elementwise_unary(sum, backend, UnaryOp::Sqrt)?;
                mul(m, &root, backend)
            }
            Self::Pullback(x, m, sum, g) => {
                let scale = divisor(m, backend)?;
                let root = elementwise_unary(&safe(sum, backend)?, backend, UnaryOp::Sqrt)?;
                // When both |g| and m exceed one, g/m cannot overflow.
                // Tiny lanes may require this ordering to survive weighting.
                let one = Tensor::ones_on(g.shape_cloned(), backend)?;
                let large = mul(
                    &gt(&abs(g, backend)?, &one, backend)?,
                    &gt(&scale, &one, backend)?,
                    backend,
                )?;
                // Restrict reassociation to |x| < 1. A dominant lane
                // multiplied by rounded MAX/m could otherwise overflow.
                let weak = gt(&one, &abs(x, backend)?, backend)?;
                let large = mul(&large, &weak, backend)?;
                let q = add(
                    &mul(&scale, &large, backend)?,
                    &sub(&one, &large, backend)?,
                    backend,
                )?;
                let unit = div(x, &div(&scale, &q, backend)?, backend)?;
                let weighted = mul(&unit, &div(g, &q, backend)?, backend)?;
                div(&weighted, &root, backend)
            }
        }
    }
}

type Reduction<T, B> = (Tensor<T, B>, Factors<T, B>);

pub(super) fn reduce<T: Float, B: ElementwiseOps<T> + ReductionOps<T> + Default>(
    x: &Tensor<T, B>,
    axis: Option<usize>,
    backend: &B,
) -> Result<Reduction<T, B>, B::Error> {
    // abs also compacts a strided logical view on the provider.
    let scale = match axis {
        Some(dim) => crate::max_axis(&abs(x, backend)?, dim, backend)?,
        None => backend.euclidean_step(EuclideanStep::Maximum(
            &abs(x, backend)?.reshape([x.numel()]),
        ))?,
    };
    let square = backend.euclidean_step(EuclideanStep::Squares(x, &scale))?;
    let sum = match axis {
        Some(dim) => sum_axis(&square, dim, backend)?,
        None => backend.euclidean_step(EuclideanStep::Sum(&square.reshape([x.numel()])))?,
    };
    let value = backend.euclidean_step(EuclideanStep::Length(&scale, &sum))?;
    Ok((value, Factors { scale, sum }))
}

impl<T: Float, B: ElementwiseOps<T> + ReductionOps<T> + Default> Factors<T, B> {
    pub(super) fn pullback(
        &self,
        x: &Tensor<T, B>,
        seed: &Tensor<T, B>,
        backend: &B,
    ) -> Result<Tensor<T, B>, B::Error> {
        backend.euclidean_step(EuclideanStep::Pullback(x, &self.scale, &self.sum, seed))
    }
}
