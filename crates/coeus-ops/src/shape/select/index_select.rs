// ── index_select — select slices from a tensor along one axis ──
//
// `index_select(input, dim, index)` returns a tensor with the same number of
// dimensions as `input` where the `dim`-th axis is replaced by the selected
// slices at positions given by the 1-D `index` tensor.
//
// This is the exact semantic of `torch.index_select(input, dim, index)`.

use super::checked_index;
use crate::backend_ops::BackendOps;
use crate::layout::offsets::Offsets;
use coeus_core::{CpuAddressableStorage, CpuAddressableStorageMut, Scalar};
use coeus_tensor::Tensor;

/// Select slices from `input` along `dim` at positions given by `index`.
///
/// `index` must be 1-D. The output shape equals `input.shape()` with
/// `dim` replaced by `index.len()`.
///
/// # Panics
/// - `index` must be 1-D.
/// - `dim` must be < `input.ndim()`.
/// - Every value in `index` must be in `[0, input.shape()[dim])`.
#[inline]
pub fn index_select<T: Scalar, B: BackendOps<T> + Default>(
    input: &Tensor<T, B>,
    dim: usize,
    index: &Tensor<T, B>,
    _backend: &B,
) -> Result<Tensor<T, B>, B::Error>
where
    B::DeviceBuffer<T>: CpuAddressableStorage<T> + CpuAddressableStorageMut<T>,
{
    let ndim = input.ndim();
    assert!(
        dim < ndim,
        "index_select: dim {dim} out of range for {ndim}-D tensor"
    );
    assert_eq!(
        index.ndim(),
        1,
        "index_select: index must be 1-D, got {}-D",
        index.ndim()
    );

    let extent = input.shape()[dim];
    let mut out_shape = input.shape_cloned();
    let count = index.shape()[0];
    out_shape[dim] = count;

    let raw = index.storage().as_slice();
    let index_origin = index.layout().offset();
    let index_stride = index.strides()[0];
    let at = |slot| raw[index_origin + slot * index_stride];
    if count == extent
        && input.is_contiguous()
        && input.layout().offset() == 0
        && (0..count).all(|slot| at(slot).to_f64() as usize == slot)
    {
        return Ok(input.clone());
    }

    let numel: usize = out_shape.iter().product();
    if numel == 0 {
        for slot in 0..count {
            checked_index(at(slot), extent, "index_select");
        }
        return Tensor::from_slice(out_shape, &[]);
    }

    let mut values = Vec::with_capacity(numel);
    if input.is_contiguous() {
        let data = input.as_slice();
        let suffix: usize = out_shape[dim + 1..].iter().product();
        for block in data.chunks_exact(extent * suffix) {
            for slot in 0..count {
                let position = checked_index(at(slot), extent, "index_select");
                let start = position * suffix;
                values.extend_from_slice(&block[start..][..suffix]);
            }
        }
    } else {
        let data = input.storage().as_slice();
        let axis_stride = input.strides()[dim];
        let offsets = Offsets::new(&out_shape, [input.layout().offset(), 0], |axis| {
            if axis == dim {
                [0, 1]
            } else {
                [input.strides()[axis], 0]
            }
        });
        values.extend(offsets.map(|[base, slot]| {
            let position = checked_index(at(slot), extent, "index_select");
            data[base + position * axis_stride]
        }));
    }
    Tensor::from_slice(out_shape, &values)
}

#[cfg(test)]
mod tests {
    use super::*;
    use coeus_core::SequentialBackend;
    use coeus_tensor::Tensor;

    #[test]
    fn index_select_1d_selects_correct_elements() {
        let b = SequentialBackend::new();
        let x = Tensor::from_slice(vec![5], &[10.0f32, 20.0, 30.0, 40.0, 50.0])
            .expect("invariant: test backend operation succeeds");
        let idx = Tensor::from_slice(vec![3], &[4.0f32, 0.0, 2.0])
            .expect("invariant: test backend operation succeeds");
        let out = index_select(&x, 0, &idx, &b).expect("invariant: test operation succeeds");
        assert_eq!(out.shape(), &[3]);
        assert_eq!(out.as_slice(), &[50.0, 10.0, 30.0]);
    }

    #[test]
    fn index_select_2d_selects_rows() {
        let b = SequentialBackend::new();
        let x = Tensor::from_slice(
            vec![4, 3],
            &[
                1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
            ],
        )
        .expect("invariant: test backend operation succeeds");
        let idx = Tensor::from_slice(vec![2], &[3.0f32, 1.0])
            .expect("invariant: test backend operation succeeds");
        let out = index_select(&x, 0, &idx, &b).expect("invariant: test operation succeeds");
        assert_eq!(out.shape(), &[2, 3]);
        assert_eq!(out.as_slice(), &[10.0, 11.0, 12.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn index_select_2d_selects_cols() {
        let b = SequentialBackend::new();
        let x = Tensor::from_slice(vec![2, 4], &[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
            .expect("invariant: test backend operation succeeds");
        let idx = Tensor::from_slice(vec![2], &[3.0f32, 0.0])
            .expect("invariant: test backend operation succeeds");
        let out = index_select(&x, 1, &idx, &b).expect("invariant: test operation succeeds");
        assert_eq!(out.shape(), &[2, 2]);
        assert_eq!(out.as_slice(), &[4.0, 1.0, 8.0, 5.0]);
    }

    #[test]
    fn index_select_identity_returns_shared_storage() {
        let b = SequentialBackend::new();
        let x = Tensor::from_slice(vec![2, 3], &[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0])
            .expect("invariant: test backend operation succeeds");
        let idx = Tensor::from_slice(vec![2], &[0.0f32, 1.0])
            .expect("invariant: test backend operation succeeds");
        let out = index_select(&x, 0, &idx, &b).expect("invariant: test operation succeeds");
        assert_eq!(out.shape(), &[2, 3]);
        assert_eq!(out.as_slice(), x.as_slice());
        assert_eq!(out.as_slice().as_ptr(), x.as_slice().as_ptr());
    }
}
