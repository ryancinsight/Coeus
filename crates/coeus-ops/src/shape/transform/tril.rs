// ── tril / triu — triangular masking ──
//
// Both functions operate on the last two dimensions of any ≥2-D tensor,
// matching `torch.tril(input, diagonal=k)` and `torch.triu(input, diagonal=k)`.

use crate::backend_ops::BackendOps;
use crate::shape::coordinates::Coordinates;
use coeus_core::{CpuAddressableStorage, CpuAddressableStorageMut, Scalar};
use coeus_tensor::Tensor;

/// Return the lower-triangular part of `input`, zeroing elements above the
/// `k`-th diagonal.
///
/// For a matrix element at row `i`, column `j`:
/// - `k = 0` (default) keeps elements where `j <= i`.
/// - `k > 0` keeps elements where `j <= i + k` (keeps `k` super-diagonals).
/// - `k < 0` keeps elements where `j <= i + k` (zeros `|k|` sub-diagonals).
///
/// For ND tensors (`ndim > 2`) the operation is applied independently to each
/// `[rows, cols]` slice formed by the last two dimensions.
///
/// # Panics
/// Panics if `input.ndim() < 2`.
#[inline]
pub fn tril<T: Scalar, B: BackendOps<T> + Default>(
    input: &Tensor<T, B>,
    k: isize,
    _backend: &B,
) -> Result<Tensor<T, B>, B::Error>
where
    B::DeviceBuffer<T>: CpuAddressableStorage<T> + CpuAddressableStorageMut<T>,
{
    triangular::<false, T, B>(input, k)
}

/// Return the upper-triangular part of `input`, zeroing elements below the
/// `k`-th diagonal.
///
/// For a matrix element at row `i`, column `j`:
/// - `k = 0` (default) keeps elements where `j >= i`.
/// - `k > 0` keeps elements where `j >= i + k` (zeros `k` super-diagonals below).
/// - `k < 0` keeps elements where `j >= i + k` (keeps `|k|` sub-diagonals).
///
/// # Panics
/// Panics if `input.ndim() < 2`.
#[inline]
pub fn triu<T: Scalar, B: BackendOps<T> + Default>(
    input: &Tensor<T, B>,
    k: isize,
    _backend: &B,
) -> Result<Tensor<T, B>, B::Error>
where
    B::DeviceBuffer<T>: CpuAddressableStorage<T> + CpuAddressableStorageMut<T>,
{
    triangular::<true, T, B>(input, k)
}

#[inline]
fn triangular<const UPPER: bool, T: Scalar, B: BackendOps<T> + Default>(
    input: &Tensor<T, B>,
    k: isize,
) -> Result<Tensor<T, B>, B::Error>
where
    B::DeviceBuffer<T>: CpuAddressableStorage<T> + CpuAddressableStorageMut<T>,
{
    let ndim = input.ndim();
    let operation = if UPPER { "triu" } else { "tril" };
    assert!(
        ndim >= 2,
        "{operation}: requires at least a 2-D input, got {ndim}-D"
    );

    let shape = input.shape();
    let mut coordinates = Coordinates::new(shape);
    let out_vec: Vec<T> = (0..input.numel())
        .map(|flat| {
            let index = coordinates.decode(flat);
            let row = index[ndim - 2];
            let col = index[ndim - 1];
            // If row + k falls outside usize, every column is on the same
            // side of that diagonal. The sign of k determines which side.
            let keep = match row.checked_add_signed(k) {
                Some(diagonal) if UPPER => col >= diagonal,
                Some(diagonal) => col <= diagonal,
                None => UPPER == k.is_negative(),
            };
            if keep {
                input.get(index)
            } else {
                T::ZERO
            }
        })
        .collect();

    Tensor::from_slice(shape, &out_vec)
}

#[cfg(test)]
mod tests {
    use super::*;
    use coeus_core::SequentialBackend;
    use coeus_tensor::Tensor;

    fn mat() -> Tensor<f32, SequentialBackend> {
        Tensor::from_slice(
            vec![3, 3],
            &[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
        )
        .expect("invariant: test backend operation succeeds")
    }

    #[test]
    fn tril_k0_zeroes_above_main_diagonal() {
        let b = SequentialBackend::new();
        let out = tril(&mat(), 0, &b).expect("invariant: test operation succeeds");
        assert_eq!(
            out.as_slice(),
            &[1.0, 0.0, 0.0, 4.0, 5.0, 0.0, 7.0, 8.0, 9.0]
        );
    }

    #[test]
    fn tril_k1_keeps_one_superdiagonal() {
        let b = SequentialBackend::new();
        let out = tril(&mat(), 1, &b).expect("invariant: test operation succeeds");
        assert_eq!(
            out.as_slice(),
            &[1.0, 2.0, 0.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
        );
    }

    #[test]
    fn tril_k_neg1_zeroes_main_and_above() {
        let b = SequentialBackend::new();
        let out = tril(&mat(), -1, &b).expect("invariant: test operation succeeds");
        assert_eq!(
            out.as_slice(),
            &[0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 7.0, 8.0, 0.0]
        );
    }

    #[test]
    fn triu_k0_zeroes_below_main_diagonal() {
        let b = SequentialBackend::new();
        let out = triu(&mat(), 0, &b).expect("invariant: test operation succeeds");
        assert_eq!(
            out.as_slice(),
            &[1.0, 2.0, 3.0, 0.0, 5.0, 6.0, 0.0, 0.0, 9.0]
        );
    }

    #[test]
    fn triu_k1_zeroes_main_and_below() {
        let b = SequentialBackend::new();
        let out = triu(&mat(), 1, &b).expect("invariant: test operation succeeds");
        assert_eq!(
            out.as_slice(),
            &[0.0, 2.0, 3.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0]
        );
    }

    #[test]
    fn tril_triu_together_isolate_main_diagonal() {
        let b = SequentialBackend::new();
        let l = tril(&mat(), 0, &b).expect("invariant: test operation succeeds");
        // triu(tril(x, 0), 0) picks out only the diagonal
        let diag = triu(
            &Tensor::from_slice(vec![3, 3], l.as_slice())
                .expect("invariant: test backend operation succeeds"),
            0,
            &b,
        )
        .expect("invariant: test operation succeeds");
        assert_eq!(
            diag.as_slice(),
            &[1.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 9.0]
        );
    }
}
