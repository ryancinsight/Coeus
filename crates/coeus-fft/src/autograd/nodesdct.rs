//! Reverse-mode autograd nodes for the DCT-II/DCT-III pair.
//!
//! Both transforms are linear, so each backward routes through the sibling
//! transform with the diagonal scale the transpose demands:
//! `dct2ᵀ·g = dct3(h)` with the zero lane doubled (`h[0] = 2g[0]`), and
//! `dct3ᵀ·g = dct2(g)` with the zero lane halved. The lane fixes are host
//! slices, the same placement as the `rfftn` mirror/fold helpers.

use crate::dct::{dct2, dct3, idct2, idct3, DctScalar};
use crate::fft::{accumulate_grad, tensor_to_vec};
use coeus_autograd::{BackwardNode, GradBuffer, Var};
use coeus_core::{ComputeBackend, MoiraiBackend};
use coeus_tensor::Tensor;
use std::sync::Arc;

fn doubled_zero_lane<T: DctScalar>(gradient: &[T]) -> Vec<T> {
    let mut fixed = gradient.to_vec();
    if let Some(first) = fixed.first_mut() {
        *first = *first + *first;
    }
    fixed
}

fn halved_zero_lane<T: DctScalar>(gradient: &[T]) -> Vec<T> {
    let mut fixed = gradient.to_vec();
    if let Some(first) = fixed.first_mut() {
        *first = *first / T::from_count(2);
    }
    fixed
}

/// Backward node for `dct2_var`.
pub struct Dct2Node<T: DctScalar, B: ComputeBackend + Default = MoiraiBackend> {
    /// Input variable.
    pub x: Var<T, B>,
    /// Output gradient buffer.
    pub output_grad: Arc<GradBuffer<T, B>>,
}

impl<T, B> BackwardNode<T, B> for Dct2Node<T, B>
where
    T: DctScalar,
    B: ComputeBackend + Default,
{
    #[inline]
    fn op_name(&self) -> &'static str {
        "dct2"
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
        let fixed = doubled_zero_lane(&host);
        let fixed_tensor = Tensor::from_slice_on(grad_out.shape_cloned(), &fixed, &B::default())?;
        let dx = dct3(&fixed_tensor)?;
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

/// Differentiable DCT-II forward transform.
///
/// # Errors
///
/// Returns the backend error when reading the input or allocating the output fails.
pub fn dct2_var<T, B>(x: &Var<T, B>) -> Result<Var<T, B>, B::Error>
where
    T: DctScalar,
    B: ComputeBackend + Default,
{
    let backend = B::default();
    let out_tensor = dct2(&x.tensor)?;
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
        let node: Arc<dyn BackwardNode<T, B>> = Arc::new(Dct2Node {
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

/// Backward node for `dct3_var`.
pub struct Dct3Node<T: DctScalar, B: ComputeBackend + Default = MoiraiBackend> {
    /// Input variable.
    pub x: Var<T, B>,
    /// Output gradient buffer.
    pub output_grad: Arc<GradBuffer<T, B>>,
}

impl<T, B> BackwardNode<T, B> for Dct3Node<T, B>
where
    T: DctScalar,
    B: ComputeBackend + Default,
{
    #[inline]
    fn op_name(&self) -> &'static str {
        "dct3"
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
        let wide = T::dct2_impl(&host);
        let fixed = halved_zero_lane(&wide);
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

/// Differentiable DCT-III forward transform.
///
/// # Errors
///
/// Returns the backend error when reading the input or allocating the output fails.
pub fn dct3_var<T, B>(x: &Var<T, B>) -> Result<Var<T, B>, B::Error>
where
    T: DctScalar,
    B: ComputeBackend + Default,
{
    let backend = B::default();
    let out_tensor = dct3(&x.tensor)?;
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
        let node: Arc<dyn BackwardNode<T, B>> = Arc::new(Dct3Node {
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

/// Backward node for `idct2_var`.
///
/// `idct2(y) = (2/N)·dct3(y)`, so the backward is the DCT-III transpose
/// scaled by `2/N`.
pub struct Idct2Node<T: DctScalar, B: ComputeBackend + Default = MoiraiBackend> {
    /// Input variable.
    pub x: Var<T, B>,
    /// Output gradient buffer.
    pub output_grad: Arc<GradBuffer<T, B>>,
    /// Signal length (the inverse scale is `2/N`).
    pub n: usize,
}

impl<T, B> BackwardNode<T, B> for Idct2Node<T, B>
where
    T: DctScalar,
    B: ComputeBackend + Default,
{
    #[inline]
    fn op_name(&self) -> &'static str {
        "idct2"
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
        let wide = T::dct2_impl(&host);
        let fixed = halved_zero_lane(&wide);
        let scale = T::from_count(2) / T::from_count(self.n);
        let scaled: Vec<T> = fixed.iter().map(|value| *value * scale).collect();
        let dx = Tensor::from_slice_on(grad_out.shape_cloned(), &scaled, &B::default())?;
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

/// Differentiable inverse DCT-II: `(2/N)·dct3`.
///
/// # Errors
///
/// Returns the backend error when reading the input or allocating the output fails.
pub fn idct2_var<T, B>(x: &Var<T, B>) -> Result<Var<T, B>, B::Error>
where
    T: DctScalar,
    B: ComputeBackend + Default,
{
    let backend = B::default();
    let out_tensor = idct2(&x.tensor)?;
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
        let node: Arc<dyn BackwardNode<T, B>> = Arc::new(Idct2Node {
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

/// Backward node for `idct3_var`.
///
/// `idct3(z) = (2/N)·dct2(z)`, so the backward is the DCT-II transpose
/// scaled by `2/N`.
pub struct Idct3Node<T: DctScalar, B: ComputeBackend + Default = MoiraiBackend> {
    /// Input variable.
    pub x: Var<T, B>,
    /// Output gradient buffer.
    pub output_grad: Arc<GradBuffer<T, B>>,
    /// Signal length (the inverse scale is `2/N`).
    pub n: usize,
}

impl<T, B> BackwardNode<T, B> for Idct3Node<T, B>
where
    T: DctScalar,
    B: ComputeBackend + Default,
{
    #[inline]
    fn op_name(&self) -> &'static str {
        "idct3"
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
        let fixed = doubled_zero_lane(&host);
        let fixed_tensor = Tensor::from_slice_on(grad_out.shape_cloned(), &fixed, &B::default())?;
        let wide = dct3(&fixed_tensor)?;
        let scale = T::from_count(2) / T::from_count(self.n);
        let mut host_wide = tensor_to_vec(&wide)?;
        for value in &mut host_wide {
            *value *= scale;
        }
        let dx = Tensor::from_slice_on(wide.shape_cloned(), &host_wide, &B::default())?;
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

/// Differentiable inverse DCT-III: `(2/N)·dct2`.
///
/// # Errors
///
/// Returns the backend error when reading the input or allocating the output fails.
pub fn idct3_var<T, B>(x: &Var<T, B>) -> Result<Var<T, B>, B::Error>
where
    T: DctScalar,
    B: ComputeBackend + Default,
{
    let backend = B::default();
    let out_tensor = idct3(&x.tensor)?;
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
        let node: Arc<dyn BackwardNode<T, B>> = Arc::new(Idct3Node {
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
