//! Dense linear-algebra autograd: batched matmul and 2-D transpose.

use crate::grad_buffer::GradBuffer;
use crate::ops::activation::{unary_op, UnaryAutogradOp};
use crate::ops::arithmetic::{binary_op, BinaryAutogradOp};
use crate::var::Var;
use coeus_core::{Scalar, Shape, Storage};
use coeus_tensor::Tensor;
use std::borrow::Cow;
use std::sync::Arc;

/// ZST tag for Matrix Multiplication autograd.
pub struct MatmulOp;

impl<T: Scalar, B: coeus_ops::BackendOps<T> + Default> BinaryAutogradOp<T, B> for MatmulOp {
    const OP_NAME: &'static str = "matmul";

    #[inline(always)]
    fn forward(a: &Tensor<T, B>, b: &Tensor<T, B>, backend: &B) -> Result<Tensor<T, B>, B::Error> {
        // Keep the contiguous contraction order on CPU and for rank > 3
        // strided operands. Device-resident 2-D and 3-D views pass straight
        // through to the provider's strided GEMM / batched GEMM without a
        // host roundtrip or copy.
        let a = matmul_operand(a, backend)?;
        let b = matmul_operand(b, backend)?;
        coeus_ops::matmul(&a, &b, backend)
    }

    #[inline(always)]
    fn backward(
        grad_out: &Tensor<T, B>,
        a: &Tensor<T, B>,
        b: &Tensor<T, B>,
        _a_shape: &Shape,
        _b_shape: &Shape,
        input_grads: &[Option<Arc<GradBuffer<T, B>>>],
        backend: &B,
    ) -> Result<(), B::Error> {
        // Equal-batch adjoints retain the contiguous contraction order.
        if b.ndim() > 2 {
            assert_eq!(
                a.ndim(),
                b.ndim(),
                "matmul backward: batched B requires equally-batched A \
                 (broadcast batching is not differentiable yet)"
            );
            // ∂/∂A: grad_C @ B^T — [batch,m,n] × [batch,n,k] → [batch,m,k]
            if let Some(Some(ref g)) = input_grads.first() {
                let b_t_view = b.t_nd();
                let b_t = contiguous_operand(&b_t_view, backend)?;
                let gl = g.write();
                coeus_ops::matmul_accumulate(grad_out, &b_t, gl, backend)?;
            }
            // ∂/∂B: A^T @ grad_C — [batch,k,m] × [batch,m,n] → [batch,k,n]
            if let Some(Some(ref g)) = input_grads.get(1) {
                let a_t_view = a.t_nd();
                let a_t = contiguous_operand(&a_t_view, backend)?;
                let gl = g.write();
                coeus_ops::matmul_accumulate(&a_t, grad_out, gl, backend)?;
            }
            return Ok(());
        }

        // ∂/∂A: grad_C @ B^T — grad_C may be batched ([batch,m,n] × [n,k] → [batch,m,k])
        if let Some(Some(ref g)) = input_grads.first() {
            let b_t = b.t(); // B is 2-D on this path; b.t() is a stride view.
            let gl = g.write();
            coeus_ops::matmul_accumulate(grad_out, &b_t, gl, backend)?;
        }
        // ∂/∂B: A^T @ grad_C
        // When A is batched ([…,m,k]), flatten to [batch*m, k] to perform 2D matmul.
        if let Some(Some(ref g)) = input_grads.get(1) {
            let a_ndim = a.ndim();
            let (a_flat, go_flat) = if a_ndim > 2 {
                let a_shape = a.shape();
                let m = a_shape[a_ndim - 2];
                let k = a_shape[a_ndim - 1];
                let batch: usize = a_shape[..a_ndim - 2].iter().product();
                let go_shape = grad_out.shape();
                let n = go_shape[grad_out.ndim() - 1];
                (
                    flatten_batch_rows(a, [batch * m, k], backend)?,
                    flatten_batch_rows(grad_out, [batch * m, n], backend)?,
                )
            } else {
                (a.clone(), grad_out.clone())
            };
            let a_flat_t = a_flat.t();
            let gl = g.write();
            coeus_ops::matmul_accumulate(&a_flat_t, &go_flat, gl, backend)?;
        }
        Ok(())
    }
}

fn matmul_operand<'a, T: Scalar, B: coeus_ops::BackendOps<T> + Default>(
    tensor: &'a Tensor<T, B>,
    backend: &B,
) -> Result<Cow<'a, Tensor<T, B>>, B::Error> {
    if tensor.is_contiguous()
        || ((tensor.ndim() == 2 || tensor.ndim() == 3)
            && tensor.storage().try_as_slice().is_none())
    {
        Ok(Cow::Borrowed(tensor))
    } else {
        contiguous_operand(tensor, backend)
    }
}

fn contiguous_operand<'a, T: Scalar, B: coeus_ops::BackendOps<T> + Default>(
    tensor: &'a Tensor<T, B>,
    backend: &B,
) -> Result<Cow<'a, Tensor<T, B>>, B::Error> {
    if tensor.is_contiguous() {
        Ok(Cow::Borrowed(tensor))
    } else if tensor.storage().try_as_slice().is_none()
        && (1..=8).contains(&tensor.ndim())
        && !tensor.shape().contains(&0)
    {
        // Materialize non-contiguous device views on-device via unit-broadcast
        // multiply instead of `to_contiguous_on` (which round-trips via host).
        let one = Tensor::full_on([1], T::ONE, backend)?;
        Ok(Cow::Owned(coeus_ops::mul(tensor, &one, backend)?))
    } else {
        Ok(Cow::Owned(tensor.to_contiguous_on(backend)?))
    }
}

// The shared RHS gradient folds all rows into one matrix product. Compact
// views before combining their batch and row axes so reshape sees one span.
fn flatten_batch_rows<T: Scalar, B: coeus_ops::BackendOps<T> + Default>(
    tensor: &Tensor<T, B>,
    shape: [usize; 2],
    backend: &B,
) -> Result<Tensor<T, B>, B::Error> {
    Ok(contiguous_operand(tensor, backend)?.reshape(shape))
}

/// ZST tag for 2-D Transpose autograd.
pub struct Transpose2dOp;

impl<T: Scalar, B: coeus_ops::BackendOps<T> + Default> UnaryAutogradOp<T, B> for Transpose2dOp {
    const OP_NAME: &'static str = "transpose_2d";

    #[inline(always)]
    fn forward(x: &Tensor<T, B>, _backend: &B) -> Result<Tensor<T, B>, B::Error> {
        Ok(x.t())
    }

    #[inline(always)]
    fn backward(
        grad_out: &Tensor<T, B>,
        _x: &Tensor<T, B>,
        _y: &Tensor<T, B>,
        _backend: &B,
    ) -> Result<Tensor<T, B>, B::Error> {
        Ok(grad_out.t())
    }
}

/// Tracked matrix multiplication.
///
/// # Examples
///
/// For `C = A @ B` with `A = [[1, 2]]`, `B = [[3], [4]]`, the scalar output
/// `C[0,0] = 11` seeds with 1, giving `dA = B^T = [[3, 4]]` and
/// `dB = A^T = [[1], [2]]`.
///
/// ```
/// use coeus_autograd::Var;
/// use coeus_core::MoiraiBackend;
/// use coeus_tensor::Tensor;
///
/// let a = Var::<f32, MoiraiBackend>::new(
///     Tensor::from_slice([1, 2], &[1.0, 2.0]).expect("invariant: example shape matches data"),
///     true,
/// ).expect("invariant: example gradient buffer allocation succeeds");
/// let b = Var::<f32, MoiraiBackend>::new(
///     Tensor::from_slice([2, 1], &[3.0, 4.0]).expect("invariant: example shape matches data"),
///     true,
/// ).expect("invariant: example gradient buffer allocation succeeds");
/// let c = coeus_autograd::matmul(&a, &b).expect("invariant: example matrix shapes are compatible");
/// assert!((c.tensor.as_slice()[0] - 11.0).abs() < 1e-5); // 1*3 + 2*4
/// c.backward().expect("invariant: valid autograd fixture completes backward"); // scalar output, seed = 1
/// let ga = a.grad().expect("invariant: backward populates the tracked leaf gradient");
/// assert!((ga.as_slice()[0] - 3.0).abs() < 1e-5); // dA = B^T
/// assert!((ga.as_slice()[1] - 4.0).abs() < 1e-5);
/// let gb = b.grad().expect("invariant: backward populates the tracked leaf gradient");
/// assert!((gb.as_slice()[0] - 1.0).abs() < 1e-5); // dB = A^T
/// assert!((gb.as_slice()[1] - 2.0).abs() < 1e-5);
/// ```
#[inline]
pub fn matmul<T: Scalar, B: coeus_ops::BackendOps<T> + Default>(
    a: &Var<T, B>,
    b: &Var<T, B>,
) -> Result<Var<T, B>, B::Error> {
    binary_op::<T, B, MatmulOp>(a, b)
}

/// Tracked 2-D Transpose.
#[inline]
pub fn transpose_2d<T: Scalar, B: coeus_ops::BackendOps<T> + Default>(
    a: &Var<T, B>,
) -> Result<Var<T, B>, B::Error> {
    unary_op::<T, B, Transpose2dOp>(a)
}
