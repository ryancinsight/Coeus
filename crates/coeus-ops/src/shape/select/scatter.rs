// ── scatter_add — accumulate source values into output at given indices ──
//
// `scatter_add(input, dim, index, src)` builds an output tensor equal to
// `input` with `src` values accumulated at positions specified by `index`:
//
//   out[i0, …, index[i0, …, id, …, iN], …, iN] += src[i0, …, id, …, iN]
//
// The update mapping follows `torch.scatter_add` for the shape contract below.
//
// Shape contract:
// - `input`, `index`, and `src` must have the same number of dimensions.
// - `index` and `src` must have the same shape.
// - Every non-selected index extent must fit the destination.
//
// `scatter_add` is the **backward operator** of `gather`: if `out = gather(x, dim, idx)`,
// then `dx = scatter_add(zeros_like(x), dim, idx, grad_out)`.

use super::checked_index;
use crate::layout::offsets::Offsets;
use coeus_core::{ComputeBackend, CpuAddressableStorage, CpuAddressableStorageMut, Scalar};
use coeus_tensor::Tensor;

/// Scatter-accumulate: `out = input` then `out[…, index[…,k,…], …] += src[…,k,…]`.
///
/// Returns a new tensor (does not mutate `input`).
///
/// # Panics
/// - ndim mismatch between `input`, `index`, `src`.
/// - `index` and `src` shapes must match.
/// - `dim` out of range.
/// - Any index value ≥ `input.shape()[dim]`.
/// - A non-selected index extent exceeds the destination extent.
#[inline]
pub fn scatter_add<T: Scalar, B: ComputeBackend + Default>(
    input: &Tensor<T, B>,
    dim: usize,
    index: &Tensor<T, B>,
    src: &Tensor<T, B>,
    backend: &B,
) -> Result<Tensor<T, B>, B::Error>
where
    B::DeviceBuffer<T>: CpuAddressableStorage<T> + CpuAddressableStorageMut<T>,
{
    let ndim = input.ndim();
    assert_eq!(ndim, index.ndim(), "scatter_add: input/index ndim mismatch");
    assert_eq!(ndim, src.ndim(), "scatter_add: input/src ndim mismatch");
    assert_eq!(
        index.shape(),
        src.shape(),
        "scatter_add: index and src shapes must match"
    );
    assert!(
        dim < ndim,
        "scatter_add: dim {dim} out of range for {ndim}-D tensor"
    );

    let shape = input.shape();
    let extent = shape[dim];
    let indices = index.storage().as_slice();
    let updates = src.storage().as_slice();
    let offsets = |destination: &Tensor<T, B>| {
        Offsets::new(
            index.shape(),
            [
                destination.layout().offset(),
                index.layout().offset(),
                src.layout().offset(),
            ],
            |axis| {
                [
                    if axis == dim {
                        0
                    } else {
                        destination.strides()[axis]
                    },
                    index.strides()[axis],
                    src.strides()[axis],
                ]
            },
        )
    };
    for (axis, (&update, &destination)) in index.shape().iter().zip(shape).enumerate() {
        assert!(
            axis == dim || update <= destination,
            "scatter_add: shape mismatch at axis {axis}: index={update} destination={destination}"
        );
    }

    if input.is_contiguous() && input.layout().offset() == 0 {
        let mut source_offsets = Offsets::new(src.shape(), [src.layout().offset()], |axis| {
            [src.strides()[axis]]
        });
        if source_offsets.all(|[source]| updates[source] == T::ZERO) {
            let original = input.as_slice();
            let axis_stride = input.strides()[dim];
            if offsets(input).all(|[base, ix, source]| {
                let position = checked_index(indices[ix], extent, "scatter_add");
                let old = original[base + position * axis_stride];
                old.bitxor(old + updates[source]).has_zero_bit_pattern()
            }) {
                return Ok(input.clone());
            }
        }
    }

    let mut output = if input.is_contiguous() {
        Tensor::from_slice_on(shape, input.as_slice(), backend)?
    } else {
        let mut output = Tensor::zeros_on(shape, backend)?;
        let original = input.storage().as_slice();
        let source_offsets = Offsets::new(shape, [input.layout().offset()], |axis| {
            [input.strides()[axis]]
        });
        for (target, [source]) in output.as_mut_slice()?.iter_mut().zip(source_offsets) {
            *target = original[source];
        }
        output
    };
    let coordinates = offsets(&output);
    let axis_stride = output.strides()[dim];
    let out = output.as_mut_slice()?;
    // The logical source order defines the addition order for repeated indices.
    for [base, ix, source] in coordinates {
        let selected = checked_index(indices[ix], extent, "scatter_add");
        let target = &mut out[base + selected * axis_stride];
        *target += updates[source];
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use coeus_core::SequentialBackend;
    use coeus_tensor::Tensor;

    #[test]
    fn scatter_add_zero_src_returns_shared_storage() {
        let b = SequentialBackend::new();
        let x = Tensor::from_slice(vec![4], &[1.0f32, 2.0, 3.0, 4.0])
            .expect("invariant: test backend operation succeeds");
        let idx = Tensor::from_slice(vec![2], &[1.0f32, 3.0])
            .expect("invariant: test backend operation succeeds");
        let src = Tensor::from_slice(vec![2], &[0.0f32, 0.0])
            .expect("invariant: test backend operation succeeds");
        let out = scatter_add(&x, 0, &idx, &src, &b).expect("invariant: test operation succeeds");
        assert_eq!(out.shape(), &[4]);
        assert_eq!(out.as_slice(), x.as_slice());
        assert_eq!(out.as_slice().as_ptr(), x.as_slice().as_ptr());
    }
}
