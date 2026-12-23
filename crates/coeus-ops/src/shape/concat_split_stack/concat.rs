// ── Concatenation ──
// Concatenates a list of tensors along a given dimension.
// Zero-copy when a single input is given (returns a clone of the storage view).

use coeus_core::{ComputeBackend, CpuAddressableStorage, CpuAddressableStorageMut, Scalar};
use coeus_tensor::Tensor;

/// Concatenate `tensors` along `dim`.
///
/// All tensors must have the same shape in every dimension except `dim`.
///
/// # Panics
/// - `tensors` is empty.
/// - Any tensor has mismatched shape on a non-cat dimension.
/// - `dim` is out of range for any tensor.
#[inline]
pub fn cat<T: Scalar, B: ComputeBackend + Default>(
    tensors: &[&Tensor<T, B>],
    dim: usize,
) -> Result<Tensor<T, B>, B::Error>
where
    B::DeviceBuffer<T>: CpuAddressableStorage<T> + CpuAddressableStorageMut<T>,
{
    assert!(!tensors.is_empty(), "cat: input list is empty");
    // Fast path: single input.
    if tensors.len() == 1 {
        return Ok((*tensors[0]).clone());
    }

    let backend = B::default();
    let ndim = tensors[0].ndim();
    assert!(dim < ndim, "cat: dim {dim} out of range for {ndim}D tensor");

    // Validate shapes and compute output dim size.
    let mut out_shape = tensors[0].shape_cloned();
    let out_dim_size = tensors
        .iter()
        .map(|t| {
            assert_eq!(t.ndim(), ndim, "cat: all tensors must have the same rank");
            for d in 0..ndim {
                if d != dim {
                    assert_eq!(
                        t.shape()[d],
                        out_shape[d],
                        "cat: shape mismatch at dimension {d}"
                    );
                }
            }
            t.shape()[dim]
        })
        .sum::<usize>();
    out_shape[dim] = out_dim_size;

    let layouts: Vec<_> = tensors.iter().map(|tensor| tensor.layout()).collect();
    let inputs: Vec<_> = tensors
        .iter()
        .map(|tensor| tensor.storage().as_slice())
        .collect();
    let values = coeus_cpu::concat_values(&layouts, &inputs, dim).expect("coeus-cpu concat failed");
    Tensor::from_slice_on(out_shape, &values, &backend)
}

/// Device-resident tensor concatenation along `dim` using [`crate::CatOps`].
///
/// # Errors
///
/// Returns a typed backend error if `tensors` is empty, `dim` is out of range,
/// ranks/shapes disagree, or backend dispatch fails.
pub fn cat_on_device<T, B>(tensors: &[&Tensor<T, B>], dim: usize) -> Result<Tensor<T, B>, B::Error>
where
    T: Scalar,
    B: ComputeBackend + crate::CatOps<T> + Default,
    B::Error: From<coeus_core::BackendError>,
{
    let Some(first) = tensors.first() else {
        return Err(coeus_core::BackendError::Storage {
            operation: "cat_on_device",
            reason: "input list is empty".to_owned(),
        }
        .into());
    };
    let ndim = first.ndim();
    if dim >= ndim {
        return Err(coeus_core::BackendError::IndexOutOfRange {
            operation: "cat_on_device",
            position: 0,
            index: dim,
            bound: ndim,
        }
        .into());
    }
    if tensors.len() == 1 {
        return Ok((*first).clone());
    }
    let mut out_shape = first.shape_cloned();
    let mut out_dim = 0usize;
    for t in tensors {
        if t.ndim() != ndim {
            return Err(coeus_core::BackendError::ShapeMismatch {
                operation: "cat_on_device",
                lhs: t.shape().to_vec(),
                rhs: out_shape.to_vec(),
            }
            .into());
        }
        for d in 0..ndim {
            if d != dim && t.shape()[d] != out_shape[d] {
                return Err(coeus_core::BackendError::ShapeMismatch {
                    operation: "cat_on_device",
                    lhs: t.shape().to_vec(),
                    rhs: out_shape.to_vec(),
                }
                .into());
            }
        }
        out_dim = out_dim.checked_add(t.shape()[dim]).ok_or_else(|| {
            coeus_core::BackendError::Storage {
                operation: "cat_on_device",
                reason: "concatenated axis size overflows usize".to_owned(),
            }
        })?;
    }
    out_shape[dim] = out_dim;
    let _ = out_shape.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d)
            .ok_or(coeus_core::BackendError::Overflow {
                operation: "cat_on_device",
                reason: "concatenated output element count overflows usize",
            })
    })?;
    let out_layout = coeus_core::Layout::new(out_shape);
    let backend = B::default();
    let inputs: Vec<(&B::DeviceBuffer<T>, &coeus_core::Layout)> =
        tensors.iter().map(|t| (t.storage(), t.layout())).collect();
    let out_buf = backend.cat_storage(&inputs, dim, &out_layout)?;
    Ok(Tensor::from_raw_parts(out_buf, out_layout))
}
