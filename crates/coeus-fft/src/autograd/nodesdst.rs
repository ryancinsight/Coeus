//! Reverse-mode autograd nodes for the DST-II/DST-III pair.
//!
//! Both transforms are linear; each backward routes through the sibling
//! transform with reversal, alternating negation, and the diagonal lane
//! fix the transpose demands:
//!
//! ```text
//! dst2ᵀ·g = alternate_negate(dct3(double_first(reverse(g))))
//! dst3ᵀ·g = reverse(halve_first(dct2(alternate_negate(g))))
//! ```
//!
//! The lane fixes are host slices, the same placement as the `nodesdct`
//! helpers.

use crate::dst::{
    alternate_negate, double_first, dst2, dst3, halve_first, idst2, idst3, reverse, DstScalar,
};
use crate::fft::{accumulate_grad, tensor_to_vec};
use coeus_autograd::{BackwardNode, GradBuffer, Var};
use coeus_core::{ComputeBackend, MoiraiBackend};
use coeus_tensor::Tensor;
use std::sync::Arc;

fn dst2_adjoint<T: DstScalar>(grad_out: &[T]) -> Vec<T> {
    let reversed = reverse(grad_out);
    let doubled = double_first(&reversed);
    let wide = T::dct3_impl(&doubled);
    alternate_negate(&wide)
}

fn dst3_adjoint<T: DstScalar>(grad_out: &[T]) -> Vec<T> {
    let negated = alternate_negate(grad_out);
    let wide = T::dct2_impl(&negated);
    let halved = halve_first(&wide);
    reverse(&halved)
}

/// Backward node for `dst2_var`.
pub struct Dst2Node<T: DstScalar, B: ComputeBackend + Default = MoiraiBackend> {
    /// Input variable.
    pub x: Var<T, B>,
    /// Output gradient buffer.
    pub output_grad: Arc<GradBuffer<T, B>>,
}

impl<T, B> BackwardNode<T, B> for Dst2Node<T, B>
where
    T: DstScalar,
    B: ComputeBackend + Default,
{
    #[inline]
    fn op_name(&self) -> &'static str {
        "dst2"
    }

    #[inline]
    fn output_grad(&self) -> &Arc<GradBuffer<T, B>> {
        &self.output_grad
    }

    #[inline]
    fn inputs(&self) -> &[Var<T, B>] {
        &[]
    }

    fn backward(
        &self,
        grad_out: &Tensor<T, B>,
        _input_grads: &[Option<Arc<GradBuffer<T, B>>>],
    ) -> Result<(), B::Error> {
        let host = tensor_to_vec(grad_out)?;
        let fixed = dst2_adjoint(&host);
        let dx = Tensor::from_slice_on(grad_out.shape_cloned(), &fixed, &B::default())?;
        if let Some(ref grad) = self.x.grad {
            accumulate_grad(grad, &dx)?;
        }
        if self.x.creator.is_some() {
            if let Some(current_grad) = self.x.grad() {
                self.x.backward_with_seed(current_grad)?;
            }
        }
        Ok(())
    }
}

/// Differentiable DST-II forward transform.
///
/// # Errors
///
/// Returns the backend error when reading the input or allocating the output fails.
pub fn dst2_var<T, B>(x: &Var<T, B>) -> Result<Var<T, B>, B::Error>
where
    T: DstScalar,
    B: ComputeBackend + Default,
{
    let backend = B::default();
    let out_tensor = dst2(&x.tensor)?;
    let requires_grad = coeus_autograd::is_grad_enabled() && x.grad.is_some();
    let grad = if requires_grad {
        Some(Arc::new(GradBuffer::new(Tensor::zeros_on(
            out_tensor.shape_cloned(),
            &backend,
        )?)))
    } else {
        None
    };
    let creator = grad.as_ref().cloned().map(|output_grad| {
        let node: Arc<dyn BackwardNode<T, B>> = Arc::new(Dst2Node {
            x: x.clone(),
            output_grad,
        });
        node
    });

    Ok(Var {
        tensor: out_tensor,
        grad,
        creator,
    })
}

/// Backward node for `dst3_var`.
pub struct Dst3Node<T: DstScalar, B: ComputeBackend + Default = MoiraiBackend> {
    /// Input variable.
    pub x: Var<T, B>,
    /// Output gradient buffer.
    pub output_grad: Arc<GradBuffer<T, B>>,
}

impl<T, B> BackwardNode<T, B> for Dst3Node<T, B>
where
    T: DstScalar,
    B: ComputeBackend + Default,
{
    #[inline]
    fn op_name(&self) -> &'static str {
        "dst3"
    }

    #[inline]
    fn output_grad(&self) -> &Arc<GradBuffer<T, B>> {
        &self.output_grad
    }

    #[inline]
    fn inputs(&self) -> &[Var<T, B>] {
        &[]
    }

    fn backward(
        &self,
        grad_out: &Tensor<T, B>,
        _input_grads: &[Option<Arc<GradBuffer<T, B>>>],
    ) -> Result<(), B::Error> {
        let host = tensor_to_vec(grad_out)?;
        let fixed = dst3_adjoint(&host);
        let dx = Tensor::from_slice_on(grad_out.shape_cloned(), &fixed, &B::default())?;
        if let Some(ref grad) = self.x.grad {
            accumulate_grad(grad, &dx)?;
        }
        if self.x.creator.is_some() {
            if let Some(current_grad) = self.x.grad() {
                self.x.backward_with_seed(current_grad)?;
            }
        }
        Ok(())
    }
}

/// Differentiable DST-III forward transform.
///
/// # Errors
///
/// Returns the backend error when reading the input or allocating the output fails.
pub fn dst3_var<T, B>(x: &Var<T, B>) -> Result<Var<T, B>, B::Error>
where
    T: DstScalar,
    B: ComputeBackend + Default,
{
    let backend = B::default();
    let out_tensor = dst3(&x.tensor)?;
    let requires_grad = coeus_autograd::is_grad_enabled() && x.grad.is_some();
    let grad = if requires_grad {
        Some(Arc::new(GradBuffer::new(Tensor::zeros_on(
            out_tensor.shape_cloned(),
            &backend,
        )?)))
    } else {
        None
    };
    let creator = grad.as_ref().cloned().map(|output_grad| {
        let node: Arc<dyn BackwardNode<T, B>> = Arc::new(Dst3Node {
            x: x.clone(),
            output_grad,
        });
        node
    });

    Ok(Var {
        tensor: out_tensor,
        grad,
        creator,
    })
}

/// Scale a host lane by `2/n`.
fn scale_two_over_n<T: DstScalar>(values: &[T], n: usize) -> Vec<T> {
    let scale = T::from_count(2) / T::from_count(n);
    values.iter().map(|value| *value * scale).collect()
}

/// Backward node for `idst2_var`.
///
/// `idst2(y) = (2/N)·dst3(y)`, so the backward is the DST-III transpose
/// scaled by `2/N`.
pub struct Idst2Node<T: DstScalar, B: ComputeBackend + Default = MoiraiBackend> {
    /// Input variable.
    pub x: Var<T, B>,
    /// Output gradient buffer.
    pub output_grad: Arc<GradBuffer<T, B>>,
    /// Signal length (the inverse scale is `2/N`).
    pub n: usize,
}

impl<T, B> BackwardNode<T, B> for Idst2Node<T, B>
where
    T: DstScalar,
    B: ComputeBackend + Default,
{
    #[inline]
    fn op_name(&self) -> &'static str {
        "idst2"
    }

    #[inline]
    fn output_grad(&self) -> &Arc<GradBuffer<T, B>> {
        &self.output_grad
    }

    #[inline]
    fn inputs(&self) -> &[Var<T, B>] {
        &[]
    }

    fn backward(
        &self,
        grad_out: &Tensor<T, B>,
        _input_grads: &[Option<Arc<GradBuffer<T, B>>>],
    ) -> Result<(), B::Error> {
        let host = tensor_to_vec(grad_out)?;
        let fixed = scale_two_over_n(&dst3_adjoint(&host), self.n);
        let dx = Tensor::from_slice_on(grad_out.shape_cloned(), &fixed, &B::default())?;
        if let Some(ref grad) = self.x.grad {
            accumulate_grad(grad, &dx)?;
        }
        if self.x.creator.is_some() {
            if let Some(current_grad) = self.x.grad() {
                self.x.backward_with_seed(current_grad)?;
            }
        }
        Ok(())
    }
}

/// Differentiable inverse DST-II: `(2/N)·dst3`.
///
/// # Errors
///
/// Returns the backend error when reading the input or allocating the output fails.
pub fn idst2_var<T, B>(x: &Var<T, B>) -> Result<Var<T, B>, B::Error>
where
    T: DstScalar,
    B: ComputeBackend + Default,
{
    let backend = B::default();
    let out_tensor = idst2(&x.tensor)?;
    let n = out_tensor.numel();
    let requires_grad = coeus_autograd::is_grad_enabled() && x.grad.is_some();
    let grad = if requires_grad {
        Some(Arc::new(GradBuffer::new(Tensor::zeros_on(
            out_tensor.shape_cloned(),
            &backend,
        )?)))
    } else {
        None
    };
    let creator = grad.as_ref().cloned().map(|output_grad| {
        let node: Arc<dyn BackwardNode<T, B>> = Arc::new(Idst2Node {
            x: x.clone(),
            output_grad,
            n,
        });
        node
    });

    Ok(Var {
        tensor: out_tensor,
        grad,
        creator,
    })
}

/// Backward node for `idst3_var`.
///
/// `idst3(z) = (2/N)·dst2(z)`, so the backward is the DST-II transpose
/// scaled by `2/N`.
pub struct Idst3Node<T: DstScalar, B: ComputeBackend + Default = MoiraiBackend> {
    /// Input variable.
    pub x: Var<T, B>,
    /// Output gradient buffer.
    pub output_grad: Arc<GradBuffer<T, B>>,
    /// Signal length (the inverse scale is `2/N`).
    pub n: usize,
}

impl<T, B> BackwardNode<T, B> for Idst3Node<T, B>
where
    T: DstScalar,
    B: ComputeBackend + Default,
{
    #[inline]
    fn op_name(&self) -> &'static str {
        "idst3"
    }

    #[inline]
    fn output_grad(&self) -> &Arc<GradBuffer<T, B>> {
        &self.output_grad
    }

    #[inline]
    fn inputs(&self) -> &[Var<T, B>] {
        &[]
    }

    fn backward(
        &self,
        grad_out: &Tensor<T, B>,
        _input_grads: &[Option<Arc<GradBuffer<T, B>>>],
    ) -> Result<(), B::Error> {
        let host = tensor_to_vec(grad_out)?;
        let fixed = scale_two_over_n(&dst2_adjoint(&host), self.n);
        let dx = Tensor::from_slice_on(grad_out.shape_cloned(), &fixed, &B::default())?;
        if let Some(ref grad) = self.x.grad {
            accumulate_grad(grad, &dx)?;
        }
        if self.x.creator.is_some() {
            if let Some(current_grad) = self.x.grad() {
                self.x.backward_with_seed(current_grad)?;
            }
        }
        Ok(())
    }
}

/// Differentiable inverse DST-III: `(2/N)·dst2`.
///
/// # Errors
///
/// Returns the backend error when reading the input or allocating the output fails.
pub fn idst3_var<T, B>(x: &Var<T, B>) -> Result<Var<T, B>, B::Error>
where
    T: DstScalar,
    B: ComputeBackend + Default,
{
    let backend = B::default();
    let out_tensor = idst3(&x.tensor)?;
    let n = out_tensor.numel();
    let requires_grad = coeus_autograd::is_grad_enabled() && x.grad.is_some();
    let grad = if requires_grad {
        Some(Arc::new(GradBuffer::new(Tensor::zeros_on(
            out_tensor.shape_cloned(),
            &backend,
        )?)))
    } else {
        None
    };
    let creator = grad.as_ref().cloned().map(|output_grad| {
        let node: Arc<dyn BackwardNode<T, B>> = Arc::new(Idst3Node {
            x: x.clone(),
            output_grad,
            n,
        });
        node
    });

    Ok(Var {
        tensor: out_tensor,
        grad,
        creator,
    })
}
