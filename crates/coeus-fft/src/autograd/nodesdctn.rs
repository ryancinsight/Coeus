//! Reverse-mode autograd nodes for the separable 2-D DCT/DST.
//!
//! Each 2-D transform is a Kronecker product of 1-D maps, so its adjoint is
//! the separable product of the 1-D adjoints: the lane fix runs along the
//! rows, then along the columns. The 1-D adjoint maps are the same host
//! compositions the 1-D nodes use.

use crate::dct::DctScalar;
use crate::dctn::DctDst2DScalar;
use crate::dst::{double_first, halve_first, DstScalar};
use crate::fft::{accumulate_grad, tensor_to_vec};
use coeus_autograd::{BackwardNode, GradBuffer, Var};
use coeus_core::{ComputeBackend, MoiraiBackend};
use coeus_tensor::Tensor;
use std::sync::Arc;

/// Apply a 1-D lane map to every row of a row-major `[nx, ny]` host buffer.
fn map_rows<T: Clone, F>(buffer: &[T], nx: usize, ny: usize, mut map: F) -> Vec<T>
where
    F: FnMut(&[T]) -> Vec<T>,
{
    let mut out = Vec::with_capacity(nx * ny);
    for row in 0..nx {
        out.extend(map(&buffer[row * ny..(row + 1) * ny]));
    }
    out
}

/// Apply a 1-D lane map to every column of a row-major `[nx, ny]` host buffer.
fn map_columns<T: Clone, F>(buffer: &[T], nx: usize, ny: usize, mut map: F) -> Vec<T>
where
    F: FnMut(&[T]) -> Vec<T>,
{
    let mut out = vec![buffer[0].clone(); nx * ny];
    let mut lane = Vec::with_capacity(nx);
    for column in 0..ny {
        lane.clear();
        for row in 0..nx {
            lane.push(buffer[row * ny + column].clone());
        }
        for (row, value) in map(&lane).into_iter().enumerate() {
            out[row * ny + column] = value;
        }
    }
    out
}

/// Adjoint of separable 2-D DCT-II: `dct3(double_first(·))` along rows, then columns.
fn dct2_2d_adjoint<T: DctScalar>(grad_out: &[T], nx: usize, ny: usize) -> Vec<T> {
    let rows = map_rows(grad_out, nx, ny, |lane| {
        let doubled = double_first(lane);
        T::dct3_impl(&doubled)
    });
    map_columns(&rows, nx, ny, |lane| {
        let doubled = double_first(lane);
        T::dct3_impl(&doubled)
    })
}

/// Adjoint of separable 2-D DCT-III: `halve_first(dct2(·))` along rows, then columns.
fn dct3_2d_adjoint<T: DctScalar>(grad_out: &[T], nx: usize, ny: usize) -> Vec<T> {
    let rows = map_rows(grad_out, nx, ny, |lane| {
        let wide = T::dct2_impl(lane);
        halve_first(&wide)
    });
    map_columns(&rows, nx, ny, |lane| {
        let wide = T::dct2_impl(lane);
        halve_first(&wide)
    })
}

/// Adjoint of separable 2-D DST-II.
fn dst2_2d_adjoint<T: DstScalar>(grad_out: &[T], nx: usize, ny: usize) -> Vec<T> {
    let rows = map_rows(grad_out, nx, ny, |lane| {
        let reversed: Vec<T> = lane.iter().rev().copied().collect();
        let doubled = double_first(&reversed);
        let wide = T::dct3_impl(&doubled);
        alternate_negate_host(&wide)
    });
    map_columns(&rows, nx, ny, |lane| {
        let reversed: Vec<T> = lane.iter().rev().copied().collect();
        let doubled = double_first(&reversed);
        let wide = T::dct3_impl(&doubled);
        alternate_negate_host(&wide)
    })
}

/// Adjoint of separable 2-D DST-III.
fn dst3_2d_adjoint<T: DstScalar>(grad_out: &[T], nx: usize, ny: usize) -> Vec<T> {
    let rows = map_rows(grad_out, nx, ny, |lane| {
        let negated = alternate_negate_host(lane);
        let wide = T::dct2_impl(&negated);
        let halved = halve_first(&wide);
        halved.into_iter().rev().collect()
    });
    map_columns(&rows, nx, ny, |lane| {
        let negated = alternate_negate_host(lane);
        let wide = T::dct2_impl(&negated);
        let halved = halve_first(&wide);
        halved.into_iter().rev().collect()
    })
}

fn alternate_negate_host<T: DstScalar>(lane: &[T]) -> Vec<T> {
    crate::dst::alternate_negate(lane)
}

macro_rules! separable_var {
    ($var_fn:ident, $node:ident, $op:literal, $forward:expr) => {
        #[doc = concat!("Differentiable separable 2-D ", $op, " forward transform.")]
        ///
        /// # Errors
        ///
        /// Returns the backend error when reading the input or allocating the output fails.
        pub fn $var_fn<T, B>(x: &Var<T, B>) -> Result<Var<T, B>, B::Error>
        where
            T: DctDst2DScalar,
            B: ComputeBackend + Default,
        {
            let backend = B::default();
            let out_tensor = $forward(&x.tensor)?;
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
                let node: Arc<dyn BackwardNode<T, B>> = Arc::new($node {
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
    };
}

macro_rules! separable_node {
    ($node:ident, $op:literal, $adjoint:expr) => {
        #[doc = concat!("Backward node for separable 2-D ", $op, ".")]
        pub struct $node<T: DctDst2DScalar, B: ComputeBackend + Default = MoiraiBackend> {
            /// Input variable.
            pub x: Var<T, B>,
            /// Output gradient buffer.
            pub output_grad: Arc<GradBuffer<T, B>>,
        }

        impl<T, B> BackwardNode<T, B> for $node<T, B>
        where
            T: DctDst2DScalar,
            B: ComputeBackend + Default,
        {
            #[inline]
            fn op_name(&self) -> &'static str {
                $op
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
                let shape = grad_out.shape();
                let host = tensor_to_vec(grad_out)?;
                let fixed = $adjoint(&host, shape[0], shape[1]);
                let dx = Tensor::from_slice_on(shape, &fixed, &B::default())?;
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
    };
}

separable_node!(Dct2N2Node, "dct2_2d", dct2_2d_adjoint);
separable_node!(Dct3N2Node, "dct3_2d", dct3_2d_adjoint);
separable_node!(Dst2N2Node, "dst2_2d", dst2_2d_adjoint);
separable_node!(Dst3N2Node, "dst3_2d", dst3_2d_adjoint);

separable_var!(dct2_2d_var, Dct2N2Node, "DCT-II", crate::dctn::dct2_2d);
separable_var!(dct3_2d_var, Dct3N2Node, "DCT-III", crate::dctn::dct3_2d);
separable_var!(dst2_2d_var, Dst2N2Node, "DST-II", crate::dctn::dst2_2d);
separable_var!(dst3_2d_var, Dst3N2Node, "DST-III", crate::dctn::dst3_2d);

/// Separable 2-D inverse adjoint: the sibling forward adjoint scaled by
/// `(2/nx)·(2/ny)`.
fn scaled_adjoint<T: DctDst2DScalar>(
    grad_out: &[T],
    nx: usize,
    ny: usize,
    adjoint: impl Fn(&[T], usize, usize) -> Vec<T>,
) -> Vec<T> {
    let fixed = adjoint(grad_out, nx, ny);
    let scale = T::from_count(4) / (T::from_count(nx) * T::from_count(ny));
    fixed.iter().map(|value| *value * scale).collect()
}

macro_rules! separable_inverse_node {
    ($node:ident, $op:literal, $adjoint:ident) => {
        #[doc = concat!("Backward node for separable 2-D inverse ", $op, ".")]
        pub struct $node<T: DctDst2DScalar, B: ComputeBackend + Default = MoiraiBackend> {
            /// Input variable.
            pub x: Var<T, B>,
            /// Output gradient buffer.
            pub output_grad: Arc<GradBuffer<T, B>>,
        }

        impl<T, B> BackwardNode<T, B> for $node<T, B>
        where
            T: DctDst2DScalar,
            B: ComputeBackend + Default,
        {
            #[inline]
            fn op_name(&self) -> &'static str {
                $op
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
                let shape = grad_out.shape();
                let host = tensor_to_vec(grad_out)?;
                let fixed = scaled_adjoint(&host, shape[0], shape[1], $adjoint);
                let dx = Tensor::from_slice_on(shape, &fixed, &B::default())?;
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
    };
}

macro_rules! separable_inverse_var {
    ($var_fn:ident, $node:ident, $op:literal, $forward:expr) => {
        #[doc = concat!("Differentiable separable 2-D inverse ", $op, ".")]
        ///
        /// # Errors
        ///
        /// Returns the backend error when reading the input or allocating the output fails.
        pub fn $var_fn<T, B>(x: &Var<T, B>) -> Result<Var<T, B>, B::Error>
        where
            T: DctDst2DScalar,
            B: ComputeBackend + Default,
        {
            let backend = B::default();
            let out_tensor = $forward(&x.tensor)?;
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
                let node: Arc<dyn BackwardNode<T, B>> = Arc::new($node {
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
    };
}

separable_inverse_node!(Idct2N2Node, "idct2_2d", dct3_2d_adjoint);
separable_inverse_node!(Idct3N2Node, "idct3_2d", dct2_2d_adjoint);
separable_inverse_node!(Idst2N2Node, "idst2_2d", dst3_2d_adjoint);
separable_inverse_node!(Idst3N2Node, "idst3_2d", dst2_2d_adjoint);

separable_inverse_var!(idct2_2d_var, Idct2N2Node, "DCT-II", crate::dctn::idct2_2d);
separable_inverse_var!(idct3_2d_var, Idct3N2Node, "DCT-III", crate::dctn::idct3_2d);
separable_inverse_var!(idst2_2d_var, Idst2N2Node, "DST-II", crate::dctn::idst2_2d);
separable_inverse_var!(idst3_2d_var, Idst3N2Node, "DST-III", crate::dctn::idst3_2d);
