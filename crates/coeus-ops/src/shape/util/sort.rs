// ── sort — sort a tensor along an axis ──
//
// Returns (sorted_values, argsort_indices) where:
//   sorted_values[..axis_i..] = input values sorted ascending (or descending)
//   argsort_indices[..axis_i..] = original integer positions before sorting
//
// The sort is stable (preserves relative order of equal elements).

use crate::backend_ops::BackendOps;
use crate::shape::coordinates::Coordinates;
use coeus_core::{CpuAddressableStorage, CpuAddressableStorageMut, Scalar};
use coeus_tensor::Tensor;

/// Stably sorts `input` along `axis`, like PyTorch `torch.sort` or NumPy `sort`.
///
/// Returns `(sorted, indices)`, where `indices` stores the original axis
/// positions encoded as `T`.
///
/// # Panics
/// Panics if `axis >= input.ndim()`.
#[inline]
#[expect(
    clippy::type_complexity,
    reason = "the established sort contract returns sorted values and source indices together"
)]
pub fn sort<T: Scalar + PartialOrd + coeus_core::TryFromCount, B: BackendOps<T> + Default>(
    input: &Tensor<T, B>,
    axis: usize,
    descending: bool,
    backend: &B,
) -> Result<(Tensor<T, B>, Tensor<T, B>), B::Error>
where
    B::DeviceBuffer<T>: CpuAddressableStorage<T> + CpuAddressableStorageMut<T>,
{
    let ndim = input.ndim();
    assert!(
        axis < ndim,
        "sort: axis {axis} out of range for {ndim}-D tensor"
    );

    let shape = input.shape();
    let axis_len = shape[axis];

    // Outer dimensions: product of all dims except `axis`
    let outer: usize = shape[..axis].iter().product();
    let inner: usize = shape[axis + 1..].iter().product();
    let numel: usize = shape.iter().product();

    let mut out_vals = vec![T::ZERO; numel];
    let mut out_idx = vec![T::ZERO; numel];

    if numel == 0 {
        return Ok((
            Tensor::from_slice_on(shape, &out_vals, backend)?,
            Tensor::from_slice_on(shape, &out_idx, backend)?,
        ));
    }

    let mut coordinates = Coordinates::new(shape);
    let mut pairs = Vec::with_capacity(axis_len);
    for o in 0..outer {
        for i in 0..inner {
            let base = o * (axis_len * inner) + i;
            let index = coordinates.decode(base);
            // The original position at sort axis is zero at base. Only that
            // coordinate changes for the remaining elements in this slice.
            pairs.extend((0..axis_len).map(|a| {
                index[axis] = a;
                (input.get(index), a)
            }));

            // Stable sort.
            pairs.sort_by(|(va, _), (vb, _)| {
                let ord = va.partial_cmp(vb).unwrap_or(std::cmp::Ordering::Equal);
                if descending {
                    ord.reverse()
                } else {
                    ord
                }
            });

            // Write back.
            for (a, (val, orig_idx)) in pairs.drain(..).enumerate() {
                let flat = base + a * inner;
                out_vals[flat] = val;
                out_idx[flat] =
                    T::try_from_count(orig_idx).expect("sort axis positions fit the element type");
            }
        }
    }

    Ok((
        Tensor::from_slice_on(shape, &out_vals, backend)?,
        Tensor::from_slice_on(shape, &out_idx, backend)?,
    ))
}
