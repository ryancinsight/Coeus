//! Reverse-mode autograd nodes for the separable 3-D DCT/DST.
//!
//! Each transform is a Kronecker product of 1-D maps, so its adjoint is the
//! separable product of the 1-D adjoints: the lane fix runs along the rows,
//! then the columns, then the fibers. The 1-D adjoint maps are the same host
//! compositions the 1-D nodes use.

use crate::dctn3::DctDst3DScalar;
use crate::fft::{accumulate_grad, tensor_to_vec};
use coeus_autograd::{BackwardNode, GradBuffer, Var};
use coeus_core::{ComputeBackend, MoiraiBackend};
use coeus_tensor::Tensor;
use std::sync::Arc;

/// Map a 1-D lane function over every lane of one axis of a row-major
/// `[nx, ny, nz]` host buffer.
///
/// `axis` selects rows (2), columns (1) or fibers (0); `len` is the lane
/// length along that axis.
fn map_axis<T: Clone, F>(
    buffer: &[T],
    nx: usize,
    ny: usize,
    nz: usize,
    axis: usize,
    len: usize,
    mut map: F,
) -> Vec<T>
where
    F: FnMut(&[T]) -> Vec<T>,
{
    let mut out = vec![buffer[0].clone(); nx * ny * nz];
    let mut lane = Vec::with_capacity(len);
    let (outer0, outer1) = match axis {
        // Rows: fix (i, j), run over k.
        2 => (nx, ny),
        // Columns: fix (i, k), run over j.
        1 => (nx, nz),
        // Fibers: fix (j, k), run over i.
        _ => (ny, nz),
    };
    for a in 0..outer0 {
        for b in 0..outer1 {
            lane.clear();
            for lane_index in 0..len {
                let (i, j, k) = match axis {
                    2 => (a, b, lane_index),
                    1 => (a, lane_index, b),
                    _ => (lane_index, a, b),
                };
                lane.push(buffer[(i * ny + j) * nz + k].clone());
            }
            for (lane_index, value) in map(&lane).into_iter().enumerate() {
                let (i, j, k) = match axis {
                    2 => (a, b, lane_index),
                    1 => (a, lane_index, b),
                    _ => (lane_index, a, b),
                };
                out[(i * ny + j) * nz + k] = value;
            }
        }
    }
    out
}

macro_rules! adjoint_3d {
    ($name:ident, $lane:ident) => {
        fn $name<T: DctDst3DScalar>(grad_out: &[T], nx: usize, ny: usize, nz: usize) -> Vec<T> {
            let rows = map_axis(grad_out, nx, ny, nz, 2, nz, $lane);
            let cols = map_axis(&rows, nx, ny, nz, 1, ny, $lane);
            map_axis(&cols, nx, ny, nz, 0, nx, $lane)
        }
    };
}

fn dct2_lane<T: DctDst3DScalar>(lane: &[T]) -> Vec<T> {
    use crate::dst::double_first;
    let doubled = double_first(lane);
    T::dct3_impl(&doubled)
}

fn dct3_lane<T: DctDst3DScalar>(lane: &[T]) -> Vec<T> {
    use crate::dst::halve_first;
    let wide = T::dct2_impl(lane);
    halve_first(&wide)
}

fn dst2_lane<T: DctDst3DScalar>(lane: &[T]) -> Vec<T> {
    use crate::dst::{alternate_negate, double_first};
    let reversed: Vec<T> = lane.iter().rev().copied().collect();
    let doubled = double_first(&reversed);
    let wide = T::dct3_impl(&doubled);
    alternate_negate(&wide)
}

fn dst3_lane<T: DctDst3DScalar>(lane: &[T]) -> Vec<T> {
    use crate::dst::{alternate_negate, halve_first};
    let negated = alternate_negate(lane);
    let wide = T::dct2_impl(&negated);
    let halved = halve_first(&wide);
    halved.into_iter().rev().collect()
}

adjoint_3d!(dct2_3d_adjoint, dct2_lane);
adjoint_3d!(dct3_3d_adjoint, dct3_lane);
adjoint_3d!(dst2_3d_adjoint, dst2_lane);
adjoint_3d!(dst3_3d_adjoint, dst3_lane);

macro_rules! separable_node_3d {
    ($node:ident, $var_fn:ident, $op:literal, $adjoint:ident, $forward:expr) => {
        #[doc = concat!("Backward node for separable 3-D ", $op, ".")]
        pub struct $node<T: DctDst3DScalar, B: ComputeBackend + Default = MoiraiBackend> {
            /// Input variable.
            pub x: Var<T, B>,
            /// Output gradient buffer.
            pub output_grad: Arc<GradBuffer<T, B>>,
        }

        impl<T, B> BackwardNode<T, B> for $node<T, B>
        where
            T: DctDst3DScalar,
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
                let fixed = $adjoint(&host, shape[0], shape[1], shape[2]);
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

        #[doc = concat!("Differentiable separable 3-D ", $op, " transform.")]
        ///
        /// # Errors
        ///
        /// Returns the backend error when reading the input or allocating the output fails.
        pub fn $var_fn<T, B>(x: &Var<T, B>) -> Result<Var<T, B>, B::Error>
        where
            T: DctDst3DScalar,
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

fn scaled_adjoint<T: DctDst3DScalar>(
    grad_out: &[T],
    nx: usize,
    ny: usize,
    nz: usize,
    adjoint: impl Fn(&[T], usize, usize, usize) -> Vec<T>,
) -> Vec<T> {
    let fixed = adjoint(grad_out, nx, ny, nz);
    let scale = T::from_count(8) / (T::from_count(nx) * T::from_count(ny) * T::from_count(nz));
    fixed.iter().map(|value| *value * scale).collect()
}

macro_rules! separable_inverse_3d {
    ($node:ident, $var_fn:ident, $op:literal, $adjoint:ident, $forward:expr) => {
        #[doc = concat!("Backward node for separable 3-D inverse ", $op, ".")]
        pub struct $node<T: DctDst3DScalar, B: ComputeBackend + Default = MoiraiBackend> {
            /// Input variable.
            pub x: Var<T, B>,
            /// Output gradient buffer.
            pub output_grad: Arc<GradBuffer<T, B>>,
        }

        impl<T, B> BackwardNode<T, B> for $node<T, B>
        where
            T: DctDst3DScalar,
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
                let fixed = scaled_adjoint(&host, shape[0], shape[1], shape[2], $adjoint);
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

        #[doc = concat!("Differentiable separable 3-D inverse ", $op, ".")]
        ///
        /// # Errors
        ///
        /// Returns the backend error when reading the input or allocating the output fails.
        pub fn $var_fn<T, B>(x: &Var<T, B>) -> Result<Var<T, B>, B::Error>
        where
            T: DctDst3DScalar,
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

separable_node_3d!(
    Dct2N3Node,
    dct2_3d_var,
    "dct2_3d",
    dct2_3d_adjoint,
    crate::dctn3::dct2_3d
);
separable_node_3d!(
    Dct3N3Node,
    dct3_3d_var,
    "dct3_3d",
    dct3_3d_adjoint,
    crate::dctn3::dct3_3d
);
separable_node_3d!(
    Dst2N3Node,
    dst2_3d_var,
    "dst2_3d",
    dst2_3d_adjoint,
    crate::dctn3::dst2_3d
);
separable_node_3d!(
    Dst3N3Node,
    dst3_3d_var,
    "dst3_3d",
    dst3_3d_adjoint,
    crate::dctn3::dst3_3d
);
separable_inverse_3d!(
    Idct2N3Node,
    idct2_3d_var,
    "idct2_3d",
    dct3_3d_adjoint,
    crate::dctn3::idct2_3d
);
separable_inverse_3d!(
    Idct3N3Node,
    idct3_3d_var,
    "idct3_3d",
    dct2_3d_adjoint,
    crate::dctn3::idct3_3d
);
separable_inverse_3d!(
    Idst2N3Node,
    idst2_3d_var,
    "idst2_3d",
    dst3_3d_adjoint,
    crate::dctn3::idst2_3d
);
separable_inverse_3d!(
    Idst3N3Node,
    idst3_3d_var,
    "idst3_3d",
    dst2_3d_adjoint,
    crate::dctn3::idst3_3d
);
