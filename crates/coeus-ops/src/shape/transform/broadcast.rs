// ── broadcast_to — materialize broadcasted tensor ──
//
// Repeats elements along singleton dimensions without changing rank.

use crate::backend_ops::BackendOps;
use coeus_core::{CpuAddressableStorage, CpuAddressableStorageMut, Scalar};
use coeus_tensor::Tensor;
use smallvec::SmallVec;

/// Materialize `input` into `target_shape` by repeating along dimensions
/// whose source extent is `1`.
///
/// This follows standard NumPy/PyTorch broadcasting rules, except that the
/// rank must already match (`target_shape.len() == input.ndim()`).
///
/// # Panics
/// Panics if `target_shape.len() != input.ndim()` or if any dimension is
/// incompatible for broadcasting.
#[inline]
pub fn broadcast_to<T: Scalar, B: BackendOps<T> + Default>(
    input: &Tensor<T, B>,
    target_shape: &[usize],
    backend: &B,
) -> Result<Tensor<T, B>, B::Error>
where
    B::DeviceBuffer<T>: CpuAddressableStorage<T> + CpuAddressableStorageMut<T>,
{
    assert_eq!(
        target_shape.len(),
        input.ndim(),
        "broadcast_to: target rank {} must match input rank {}",
        target_shape.len(),
        input.ndim(),
    );

    for (dim, (&src, &dst)) in input.shape().iter().zip(target_shape.iter()).enumerate() {
        assert!(
            src == dst || src == 1,
            "broadcast_to: incompatible dimension at axis {dim}: input={src}, target={dst}"
        );
    }

    if input.shape() == target_shape && input.is_contiguous() {
        return Tensor::from_slice_on(target_shape, input.as_slice(), backend);
    }

    let numel: usize = target_shape.iter().product();
    if numel == 0 {
        return Tensor::from_slice_on(target_shape, &[], backend);
    }

    // A scalar always takes the contiguous path above.
    let inner = target_shape.len() - 1;
    let width = target_shape[inner];
    let strides = input.strides();
    let step = if input.shape()[inner] == 1 {
        0
    } else {
        strides[inner]
    };
    let mut outer_axes = SmallVec::<[(usize, usize, usize); 4]>::new();
    for axis in 0..inner {
        let extent = target_shape[axis];
        if extent > 1 {
            let stride = if input.shape()[axis] == 1 {
                0
            } else {
                strides[axis]
            };
            outer_axes.push((0, extent, stride));
        }
    }

    let source = input.storage().as_slice();
    let mut base = input.layout().offset();
    let mut values = Vec::with_capacity(numel);
    for _ in 0..numel / width {
        match step {
            0 => values.resize(values.len() + width, source[base]),
            1 => values.extend_from_slice(&source[base..][..width]),
            _ => values.extend((0..width).map(|column| source[base + column * step])),
        }

        // base is the physical offset for the current outer coordinates.
        // Carrying to an earlier axis first undoes the wrapped contribution.
        for (coordinate, extent, stride) in outer_axes.iter_mut().rev() {
            if *coordinate + 1 < *extent {
                *coordinate += 1;
                base += *stride;
                break;
            }
            base -= *coordinate * *stride;
            *coordinate = 0;
        }
    }

    Tensor::from_slice_on(target_shape, &values, backend)
}

#[cfg(test)]
mod tests {
    use super::*;
    use coeus_core::SequentialBackend;
    use coeus_tensor::Tensor;

    #[test]
    fn broadcast_1d_repeats_singleton_value() {
        let b = SequentialBackend::new();
        let input = Tensor::from_slice(vec![1], &[3.5f32])
            .expect("invariant: test backend operation succeeds");
        let out = broadcast_to(&input, &[4], &b).expect("invariant: test operation succeeds");
        assert_eq!(out.shape(), &[4]);
        assert_eq!(out.as_slice(), &[3.5, 3.5, 3.5, 3.5]);
    }

    #[test]
    fn broadcast_2d_repeats_along_first_axis() {
        let b = SequentialBackend::new();
        let input = Tensor::from_slice(vec![1, 3], &[1.0f32, 2.0, 3.0])
            .expect("invariant: test backend operation succeeds");
        let out = broadcast_to(&input, &[2, 3], &b).expect("invariant: test operation succeeds");
        assert_eq!(out.shape(), &[2, 3]);
        assert_eq!(out.as_slice(), &[1.0, 2.0, 3.0, 1.0, 2.0, 3.0]);
    }

    #[test]
    fn broadcast_identity_returns_same_values() {
        let b = SequentialBackend::new();
        let input = Tensor::from_slice(vec![2, 2], &[1.0f32, 2.0, 3.0, 4.0])
            .expect("invariant: test backend operation succeeds");
        let out = broadcast_to(&input, &[2, 2], &b).expect("invariant: test operation succeeds");
        assert_eq!(out.shape(), &[2, 2]);
        assert_eq!(out.as_slice(), input.as_slice());
    }

    #[test]
    #[should_panic(expected = "broadcast_to")]
    fn broadcast_incompatible_shape_panics() {
        let b = SequentialBackend::new();
        let input = Tensor::from_slice(vec![2], &[1.0f32, 2.0])
            .expect("invariant: test backend operation succeeds");
        let _ = broadcast_to(&input, &[3], &b).expect("invariant: test operation succeeds");
    }
}
