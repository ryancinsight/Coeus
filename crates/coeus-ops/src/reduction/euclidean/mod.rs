//! Range-stable Euclidean reductions shared by tensor and tape operations.
mod host;
mod resident;
pub use resident::EuclideanStep;

use crate::{ElementwiseOps, ReductionOps};
use coeus_core::{BackendError, Float, Storage};
use coeus_tensor::Tensor;

/// Saved Euclidean reduction. Retains the input by COW and only reduced-size
/// state. The rounded output alone cannot describe every finite direction.
pub struct EuclideanNorm<T: Float, B: ReductionOps<T>> {
    input: Tensor<T, B>,
    value: Tensor<T, B>,
    axis: Option<usize>,
    factors: Option<resident::Factors<T, B>>,
}

impl<T: Float, B: ElementwiseOps<T> + ReductionOps<T> + Default> EuclideanNorm<T, B> {
    /// Reduce all elements to `[1]` or keep the reduced axis with extent one.
    /// Empty global inputs have norm zero.
    ///
    /// # Errors
    /// Returns an axis, storage or backend execution error.
    pub fn reduce(
        input: &Tensor<T, B>,
        axis: Option<usize>,
        backend: &B,
    ) -> Result<Self, B::Error> {
        let shape = if let Some(dim) = axis {
            let mut shape = input.shape_cloned();
            let extent = shape
                .get_mut(dim)
                .ok_or_else(|| BackendError::AxisOutOfRange {
                    operation: "Euclidean norm",
                    axis: dim,
                    rank: input.ndim(),
                })?;
            *extent = 1;
            shape
        } else {
            [1].into()
        };
        let (value, factors) = if input.numel() == 0 {
            (Tensor::zeros_on(shape, backend)?, None)
        } else if input.storage().try_as_slice().is_some() {
            (host::reduce(input, axis, backend)?, None)
        } else {
            let (value, factors) = resident::reduce(input, axis, backend)?;
            (value, Some(factors))
        };
        Ok(Self {
            input: input.clone(),
            value,
            axis,
            factors,
        })
    }

    /// Borrow the norm on the original backend.
    #[inline]
    pub fn value(&self) -> &Tensor<T, B> {
        &self.value
    }

    /// Apply the transpose Jacobian to the output cotangent. At a zero
    /// vector choose the minimum-norm subgradient before applying the seed.
    ///
    /// # Errors
    /// Rejects differently shaped seeds and propagates backend errors.
    pub fn pullback(&self, seed: &Tensor<T, B>, backend: &B) -> Result<Tensor<T, B>, B::Error> {
        if seed.shape() != self.value.shape() {
            return Err(BackendError::ShapeMismatch {
                operation: "Euclidean pullback",
                lhs: seed.shape().to_vec(),
                rhs: self.value.shape().to_vec(),
            }
            .into());
        }
        if self.input.numel() == 0 {
            return Tensor::zeros_on(self.input.shape_cloned(), backend);
        }
        match &self.factors {
            Some(factors) => factors.pullback(&self.input, seed, backend),
            None => host::pullback(&self.input, self.axis, &self.value, seed, backend),
        }
    }
}
