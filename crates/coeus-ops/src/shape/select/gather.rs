// ── gather — index-based element selection along one axis ──
//
// `gather(input, dim, index)` is the element-wise index look-up:
//
//   out[i0, …, id, …, iN] = input[i0, …, index[i0, …, id, …, iN], …, iN]
//
// where `id` is the coordinate along `dim`.
//
// Shape contract:
// - `input` and `index` must have the **same number of dimensions**.
// - Every dimension other than `dim` must have the same size in `input` and `index`.
// - The `dim`-dimension of `index` may have any length.
// - Output has the same shape as `index`.
//
// The element mapping follows `torch.gather` for the shape contract above.

use super::checked_index;
use crate::backend_ops::BackendOps;
use crate::layout::offsets::Offsets;
use coeus_core::{CpuAddressableStorage, CpuAddressableStorageMut, Scalar};
use coeus_tensor::Tensor;

/// Index-based element selection along `dim`.
///
/// Returns a tensor with the same shape as `index` where
/// `out[…, k, …] = input[…, index[…, k, …], …]` at position `dim`.
///
/// # Panics
/// - `input` and `index` must have the same number of dimensions.
/// - Every non-dim dimension must match between `input` and `index`.
/// - `dim` must be < `input.ndim()`.
/// - A converted index must identify a position along `dim`.
#[inline]
pub fn gather<T: Scalar, B: BackendOps<T> + Default>(
    input: &Tensor<T, B>,
    dim: usize,
    index: &Tensor<T, B>,
    _backend: &B,
) -> Result<Tensor<T, B>, B::Error>
where
    B::DeviceBuffer<T>: CpuAddressableStorage<T> + CpuAddressableStorageMut<T>,
{
    let ndim = input.ndim();
    assert_eq!(
        ndim,
        index.ndim(),
        "gather: input and index must have the same ndim"
    );
    assert!(
        dim < ndim,
        "gather: dim {dim} out of range for {ndim}-D tensor"
    );

    let in_shape = input.shape();
    let idx_shape = index.shape();
    for d in 0..ndim {
        if d != dim {
            assert_eq!(
                in_shape[d], idx_shape[d],
                "gather: shape mismatch at dim {d}: input={} index={}",
                in_shape[d], idx_shape[d]
            );
        }
    }

    let extent = in_shape[dim];
    if index.numel() == 0 {
        return Tensor::from_slice(idx_shape, &[]);
    }

    // A contiguous identity result can share the input's allocation.
    if idx_shape == in_shape
        && input.is_contiguous()
        && input.layout().offset() == 0
        && index.is_contiguous()
    {
        let suffix: usize = idx_shape[dim + 1..].iter().product();
        if index
            .as_slice()
            .iter()
            .enumerate()
            .all(|(flat, raw)| raw.to_f64() as usize == (flat / suffix) % extent)
        {
            return Ok(input.clone());
        }
    }

    if extent != 0 && input.is_contiguous() && index.is_contiguous() {
        let suffix: usize = idx_shape[dim + 1..].iter().product();
        let data = input.as_slice().chunks_exact(extent * suffix);
        let index_blocks = index.as_slice().chunks_exact(idx_shape[dim] * suffix);
        let mut values = Vec::with_capacity(index.numel());
        for (source, block) in data.zip(index_blocks) {
            for row in block.chunks_exact(suffix) {
                values.extend(row.iter().enumerate().map(|(column, &raw)| {
                    let selected = checked_index(raw, extent, "gather");
                    source[selected * suffix + column]
                }));
            }
        }
        return Tensor::from_slice(idx_shape, &values);
    }

    let data = input.storage().as_slice();
    let indices = index.storage().as_slice();
    let axis_stride = input.strides()[dim];
    let offsets = Offsets::new(
        idx_shape,
        [input.layout().offset(), index.layout().offset()],
        |axis| {
            [
                if axis == dim {
                    0
                } else {
                    input.strides()[axis]
                },
                index.strides()[axis],
            ]
        },
    );
    let values: Vec<T> = offsets
        .map(|[base, ix]| {
            let selected = checked_index(indices[ix], extent, "gather");
            data[base + selected * axis_stride]
        })
        .collect();
    Tensor::from_slice(idx_shape, &values)
}

#[cfg(test)]
mod tests {
    use super::*;
    use coeus_core::SequentialBackend;
    use coeus_tensor::Tensor;

    #[test]
    fn gather_identity_returns_shared_storage() {
        let b = SequentialBackend::new();
        let x = Tensor::from_slice(vec![2, 3], &[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0])
            .expect("invariant: test backend operation succeeds");
        let idx = Tensor::from_slice(vec![2, 3], &[0.0f32, 1.0, 2.0, 0.0, 1.0, 2.0])
            .expect("invariant: test backend operation succeeds");
        let out = gather(&x, 1, &idx, &b).expect("invariant: test operation succeeds");
        assert_eq!(out.shape(), &[2, 3]);
        assert_eq!(out.as_slice(), x.as_slice());
        assert_eq!(out.as_slice().as_ptr(), x.as_slice().as_ptr());
    }
}
