//! Elementwise CPU kernel delegations: unary and binary ops.

use coeus_core::{
    BackendError, CpuAddressableStorage, CpuAddressableStorageMut, Float, Layout, Scalar,
};

use super::error::map_leto_error;
use super::CpuBackend;
use crate::backend_ops::ops::{BinaryOp, UnaryOp};

fn validate_layout_bounds(
    operation: &'static str,
    layout: &Layout,
    slice_len: usize,
) -> Result<(), BackendError> {
    if layout.shape().len() != layout.strides().len() {
        return Err(BackendError::LayoutRankMismatch {
            operation,
            lhs: layout.shape().len(),
            rhs: layout.strides().len(),
        });
    }
    if layout.numel() == 0 {
        return Ok(());
    }
    let mut max_idx = layout.offset();
    for (&dim, &stride) in layout.shape().iter().zip(layout.strides()) {
        if dim > 1 {
            let span = (dim - 1)
                .checked_mul(stride)
                .ok_or(BackendError::Overflow {
                    operation,
                    reason: "layout span overflows usize",
                })?;
            max_idx = max_idx.checked_add(span).ok_or(BackendError::Overflow {
                operation,
                reason: "layout max offset overflows usize",
            })?;
        }
    }
    if max_idx >= slice_len {
        return Err(BackendError::Storage {
            operation,
            reason: format!(
                "layout max index {max_idx} out of bounds for storage length {slice_len}"
            ),
        });
    }
    Ok(())
}

#[inline]
pub(super) fn copy_into_strided<T, B>(
    _backend: &B,
    src: &B::DeviceBuffer<T>,
    src_layout: &Layout,
    dst: &mut B::DeviceBuffer<T>,
    dst_layout: &Layout,
) -> Result<(), B::Error>
where
    T: Scalar,
    B: CpuBackend,
    B::DeviceBuffer<T>: CpuAddressableStorage<T> + CpuAddressableStorageMut<T>,
{
    const OP: &str = "copy_into_strided_storage";
    if dst_layout
        .shape()
        .iter()
        .zip(dst_layout.strides())
        .any(|(&extent, &stride)| extent > 1 && stride == 0)
    {
        return Err(BackendError::Storage {
            operation: OP,
            reason: "output layout cannot broadcast a dimension larger than one".to_owned(),
        });
    }
    let dst_shape = dst_layout.shape();
    let src_shape = src_layout.shape();
    let dst_rank = dst_shape.len();
    let src_rank = src_shape.len();
    if src_rank > dst_rank && src_shape[..src_rank - dst_rank].iter().any(|&d| d != 1) {
        return Err(BackendError::IncompatibleBroadcast {
            operation: OP,
            from: src_shape.to_vec(),
            to: dst_shape.to_vec(),
        });
    }
    let align = dst_rank.saturating_sub(src_rank);
    let src_trim = src_rank.saturating_sub(dst_rank);
    let mut padded_src_strides = vec![0_usize; dst_rank];
    for d in 0..dst_rank {
        if d < align {
            continue;
        }
        let s_idx = src_trim + (d - align);
        let s_dim = src_shape[s_idx];
        let d_dim = dst_shape[d];
        if s_dim == d_dim {
            padded_src_strides[d] = src_layout.strides()[s_idx];
        } else if s_dim == 1 {
            padded_src_strides[d] = 0;
        } else {
            return Err(BackendError::IncompatibleBroadcast {
                operation: OP,
                from: src_shape.to_vec(),
                to: dst_shape.to_vec(),
            });
        }
    }

    let src_slice = src.as_slice();
    let dst_slice = dst.as_mut_slice()?;
    validate_layout_bounds(OP, src_layout, src_slice.len())?;
    validate_layout_bounds(OP, dst_layout, dst_slice.len())?;

    let n = dst_layout.numel();
    if n == 0 {
        return Ok(());
    }
    if dst_rank == 0 {
        dst_slice[dst_layout.offset()] = src_slice[src_layout.offset()];
        return Ok(());
    }
    if src_shape == dst_shape && src_layout.is_contiguous() && dst_layout.is_contiguous() {
        let s0 = src_layout.offset();
        let d0 = dst_layout.offset();
        dst_slice[d0..d0 + n].copy_from_slice(&src_slice[s0..s0 + n]);
        return Ok(());
    }

    let dst_strides = dst_layout.strides();
    let mut coords = vec![0_usize; dst_rank];
    let mut src_pos = src_layout.offset();
    let mut dst_pos = dst_layout.offset();
    for _ in 0..n {
        dst_slice[dst_pos] = src_slice[src_pos];
        for d in (0..dst_rank).rev() {
            coords[d] += 1;
            if coords[d] < dst_shape[d] {
                src_pos += padded_src_strides[d];
                dst_pos += dst_strides[d];
                break;
            }
            src_pos -= (dst_shape[d] - 1) * padded_src_strides[d];
            dst_pos -= (dst_shape[d] - 1) * dst_strides[d];
            coords[d] = 0;
        }
    }
    Ok(())
}

#[inline]
pub(super) fn elementwise_binary<T, B>(
    _backend: &B,
    op: BinaryOp,
    a: &B::DeviceBuffer<T>,
    a_layout: &Layout,
    b: &B::DeviceBuffer<T>,
    b_layout: &Layout,
    c: &mut B::DeviceBuffer<T>,
    c_layout: &Layout,
) -> Result<(), B::Error>
where
    T: Scalar + leto_ops::Scalar,
    B: CpuBackend,
    B::DeviceBuffer<T>: CpuAddressableStorageMut<T>,
{
    coeus_cpu::elementwise_binary_into(
        op,
        a_layout,
        a.as_slice(),
        b_layout,
        b.as_slice(),
        c_layout,
        c.as_mut_slice()?,
    )
    .map_err(|error| map_leto_error("elementwise binary", error))
}

#[inline]
pub(super) fn elementwise_binary_assign<T, B>(
    _backend: &B,
    op: BinaryOp,
    a: &mut B::DeviceBuffer<T>,
    a_layout: &Layout,
    b: &B::DeviceBuffer<T>,
    b_layout: &Layout,
) -> Result<(), B::Error>
where
    T: Scalar + leto_ops::Scalar,
    B: CpuBackend,
    B::DeviceBuffer<T>: CpuAddressableStorageMut<T>,
{
    coeus_cpu::elementwise_binary_assign(op, a_layout, a.as_mut_slice()?, b_layout, b.as_slice())
        .map_err(|error| map_leto_error("elementwise binary assign", error))
}

#[inline]
pub(super) fn elementwise_unary<T, B>(
    _backend: &B,
    op: UnaryOp,
    a: &B::DeviceBuffer<T>,
    a_layout: &Layout,
    c: &mut B::DeviceBuffer<T>,
    c_layout: &Layout,
) -> Result<(), B::Error>
where
    T: Scalar + leto_ops::Scalar,
    B: CpuBackend,
    B::DeviceBuffer<T>: CpuAddressableStorageMut<T>,
{
    coeus_cpu::elementwise_unary_into(op, a_layout, a.as_slice(), c_layout, c.as_mut_slice()?)
        .map_err(|error| map_leto_error("elementwise unary", error))
}

#[inline]
pub(super) fn elementwise_pow_scalar<T, B>(
    _backend: &B,
    exponent: T,
    a: &B::DeviceBuffer<T>,
    a_layout: &Layout,
    c: &mut B::DeviceBuffer<T>,
    c_layout: &Layout,
) -> Result<(), B::Error>
where
    T: Scalar + Float + leto_ops::Scalar + leto_ops::RealScalar,
    B: CpuBackend,
    B::DeviceBuffer<T>: CpuAddressableStorageMut<T>,
{
    coeus_cpu::elementwise_pow_scalar_into(
        exponent,
        a_layout,
        a.as_slice(),
        c_layout,
        c.as_mut_slice()?,
    )
    .map_err(|error| map_leto_error("elementwise scalar power", error))
}
