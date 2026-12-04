// ── Matrix multiplication kernel ──
//
// Backend-agnostic: uses Layout offset arithmetic for batched N-D support.
// No CPU-addressable storage requirements — works for GPU backends.

use crate::backend_ops::BackendOps;
use coeus_core::Scalar;

use super::batch::BatchPlan;
use coeus_tensor::Tensor;

/// Generalized matrix multiplication supporting 2-D and batched N-D inputs.
///
/// # Shape rules
/// - `A`: at least 2-D; inner dim `k = A.shape[-1]`.
/// - `B`: at least 2-D; if exactly 2-D, broadcast over all batch dims of `A`.
/// - `A.shape[-1] == B.shape[-2]`.
/// - Batch shapes match, or one operand contains a single matrix.
///
/// # Implementation
/// Affine batch layouts use the backend batch kernel. A non-affine batch
/// layout dispatches strided matrix views in logical batch order.
///
/// # Examples
///
/// ```
/// use coeus_tensor::Tensor;
/// use coeus_core::SequentialBackend;
/// use coeus_ops::matmul;
///
/// let backend = SequentialBackend::new();
/// let a = Tensor::<f32, SequentialBackend>::from_slice([2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
///     .expect("example tensor allocation succeeds");
/// let b = Tensor::<f32, SequentialBackend>::from_slice([3, 2], &[7.0, 8.0, 9.0, 10.0, 11.0, 12.0])
///     .expect("example tensor allocation succeeds");
/// let c = matmul(&a, &b, &backend).expect("example matrix multiplication succeeds");
/// assert_eq!(c.shape(), &[2, 2]);
/// let expected = [58.0, 64.0, 139.0, 154.0];
/// for (got, want) in c.as_slice().iter().zip(expected.iter()) {
///     assert!((got - want).abs() < 1e-4);
/// }
/// ```
#[inline]
pub fn matmul<T: Scalar, B: BackendOps<T> + Default>(
    a: &Tensor<T, B>,
    b: &Tensor<T, B>,
    backend: &B,
) -> Result<Tensor<T, B>, B::Error> {
    let plan = BatchPlan::new(a.shape(), b.shape(), "matmul");
    // SAFETY: The backend initializes every logical output on success.
    let mut out = unsafe { Tensor::alloc_on(plan.shape().clone(), backend) }?;
    plan.execute::<false, T, B>(a, b, &mut out, backend)?;
    Ok(out)
}

/// Accumulating matrix multiplication: `out += a * b`.
///
/// # Examples
///
/// ```
/// use coeus_tensor::Tensor;
/// use coeus_core::SequentialBackend;
/// use coeus_ops::matmul_accumulate;
///
/// let backend = SequentialBackend::new();
/// let a = Tensor::<f32, SequentialBackend>::from_slice([2, 2], &[1.0, 2.0, 3.0, 4.0])
///     .expect("example tensor allocation succeeds");
/// let b = Tensor::<f32, SequentialBackend>::from_slice([2, 2], &[5.0, 6.0, 7.0, 8.0])
///     .expect("example tensor allocation succeeds");
/// let mut out = Tensor::<f32, SequentialBackend>::from_slice([2, 2], &[10.0, 20.0, 30.0, 40.0])
///     .expect("example tensor allocation succeeds");
/// matmul_accumulate(&a, &b, &mut out, &backend).expect("valid matmul doctest inputs");
/// // out = [[10+19, 20+22], [30+43, 40+50]] = [[29, 42], [73, 90]]
/// let expected = [29.0, 42.0, 73.0, 90.0];
/// for (got, want) in out.as_slice().iter().zip(expected.iter()) {
///     assert!((got - want).abs() < 1e-4);
/// }
/// ```
#[inline]
pub fn matmul_accumulate<T: Scalar, B: BackendOps<T> + Default>(
    a: &Tensor<T, B>,
    b: &Tensor<T, B>,
    out: &mut Tensor<T, B>,
    backend: &B,
) -> Result<(), B::Error> {
    BatchPlan::new(a.shape(), b.shape(), "matmul_accumulate")
        .execute::<true, T, B>(a, b, out, backend)
}
