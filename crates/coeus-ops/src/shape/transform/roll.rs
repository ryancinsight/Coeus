// ── roll — circular shift along dimensions ──
//
// Matches `torch.roll(input, shifts, dims)`.
// Elements that would be shifted beyond the boundary wrap around.

use crate::backend_ops::BackendOps;
use crate::shape::coordinates::Coordinates;
use coeus_core::{CpuAddressableStorage, CpuAddressableStorageMut, Scalar};
use coeus_tensor::Tensor;
use smallvec::SmallVec;

/// Circular shift `input` along each of `dims` by the corresponding `shifts`.
///
/// For a 1-D tensor `[0, 1, 2, 3]` with `shift=1`:
/// `roll([0,1,2,3], 1, 0)` → `[3, 0, 1, 2]`.
///
/// When `shifts` and `dims` have more than one element, the shifts are applied
/// sequentially from left to right.
///
/// # Panics
/// - Panics if `shifts.len() != dims.len()`.
/// - Panics if any `dim >= input.ndim()`.
#[inline]
pub fn roll<T: Scalar, B: BackendOps<T> + Default>(
    input: &Tensor<T, B>,
    shifts: &[isize],
    dims: &[usize],
    _backend: &B,
) -> Result<Tensor<T, B>, B::Error>
where
    B::DeviceBuffer<T>: CpuAddressableStorage<T> + CpuAddressableStorageMut<T>,
{
    assert_eq!(
        shifts.len(),
        dims.len(),
        "roll: shifts and dims must have equal length"
    );

    let ndim = input.ndim();
    let shape = input.shape();
    let numel: usize = shape.iter().product();

    if numel == 0 {
        return Tensor::from_slice(shape, &[]);
    }

    let mut steps = SmallVec::<[(usize, usize); 4]>::new();
    for (&shift, &dim) in shifts.iter().zip(dims) {
        assert!(
            dim < ndim,
            "roll: dim {dim} out of range for {ndim}-D tensor"
        );
        let extent = shape[dim];
        let magnitude = shift.unsigned_abs() % extent;
        if magnitude != 0 {
            let distance = if shift.is_negative() {
                extent - magnitude
            } else {
                magnitude
            };
            steps.push((dim, distance));
        }
    }

    let mut coordinates = Coordinates::new(shape);
    let out_vec: Vec<T> = (0..numel)
        .map(|flat| {
            let index = coordinates.decode(flat);
            // Read the source at (output - shift) mod extent. Applying shifts
            // to the same axis composes by addition modulo that axis extent.
            for &(dim, distance) in &steps {
                let coordinate = index[dim];
                index[dim] = if coordinate >= distance {
                    coordinate - distance
                } else {
                    shape[dim] - (distance - coordinate)
                };
            }
            input.get(index)
        })
        .collect();

    Tensor::from_slice(shape, &out_vec)
}

#[cfg(test)]
mod tests {
    use super::*;
    use coeus_core::SequentialBackend;
    use coeus_tensor::Tensor;

    #[test]
    fn roll_1d_shift_1() {
        let b = SequentialBackend::new();
        let x = Tensor::from_slice(vec![4], &[0.0f32, 1.0, 2.0, 3.0])
            .expect("invariant: test backend operation succeeds");
        let out = roll(&x, &[1], &[0], &b).expect("invariant: test operation succeeds");
        assert_eq!(out.as_slice(), &[3.0, 0.0, 1.0, 2.0]);
    }

    #[test]
    fn roll_1d_negative_shift() {
        let b = SequentialBackend::new();
        let x = Tensor::from_slice(vec![4], &[0.0f32, 1.0, 2.0, 3.0])
            .expect("invariant: test backend operation succeeds");
        let out = roll(&x, &[-1], &[0], &b).expect("invariant: test operation succeeds");
        assert_eq!(out.as_slice(), &[1.0, 2.0, 3.0, 0.0]);
    }

    #[test]
    fn roll_2d_shift_row() {
        let b = SequentialBackend::new();
        let x = Tensor::from_slice(vec![2, 3], &[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0])
            .expect("invariant: test backend operation succeeds");
        // roll along rows by 1: row 1 → row 0, row 0 → row 1
        let out = roll(&x, &[1], &[0], &b).expect("invariant: test operation succeeds");
        assert_eq!(out.as_slice(), &[4.0, 5.0, 6.0, 1.0, 2.0, 3.0]);
    }

    #[test]
    fn roll_shift_zero_is_identity() {
        let b = SequentialBackend::new();
        let x = Tensor::from_slice(vec![3], &[7.0f32, 8.0, 9.0])
            .expect("invariant: test backend operation succeeds");
        let out = roll(&x, &[0], &[0], &b).expect("invariant: test operation succeeds");
        assert_eq!(out.as_slice(), &[7.0, 8.0, 9.0]);
    }
}
