use crate::ptr::{MutPtr, Ptr};
use coeus_core::{Backend, BackendError, CpuAddressableStorage, CpuAddressableStorageMut, Scalar};
use coeus_sparse::CsrTensor;
use coeus_tensor::Tensor;

use super::super::validation::{
    csr_index, validate_csr, validate_csr_components, validate_readable_layout,
};

/// Sparse-dense matrix multiplication `C = A B`.
///
/// The dense operand may be a strided view. Each output element accumulates
/// the corresponding CSR row's stored entries in order.
#[inline]
pub fn spmm<T: Scalar, B: Backend>(
    a: &CsrTensor<T, B>,
    b: &Tensor<T, B>,
    backend: &B,
) -> Result<Tensor<T, B>, B::Error>
where
    B::DeviceBuffer<T>: CpuAddressableStorageMut<T>,
    B::DeviceBuffer<i64>: CpuAddressableStorage<i64>,
{
    const OPERATION: &str = "sparse-dense matrix multiplication";
    validate_csr(a, OPERATION)?;
    let &[_, width] = b.shape() else {
        return Err(BackendError::UnsupportedRank {
            operation: OPERATION,
            rank: b.ndim(),
            max_rank: 2,
        }
        .into());
    };
    let rows = a.shape()[0];
    let columns = a.shape()[1];
    validate_readable_layout(b, OPERATION, Some(&[columns, width]))?;
    let mut output = Tensor::<T, B>::zeros_on([rows, width], backend)?;
    if rows == 0 || width == 0 || a.nnz() == 0 {
        return Ok(output);
    }

    let sparse = CsrRows::new(
        a.values().as_slice(),
        a.col_indices().as_slice(),
        a.row_offsets().as_slice(),
    );
    let rhs = DenseRows::new(b);
    let out = MutPtr(output.as_mut_slice()?.as_mut_ptr());

    // A whole output row already supplies an independent task. Split wide
    // rows when there are fewer rows than workers.
    let partitions = backend.num_threads().div_ceil(rows).max(1);
    let block = width.div_ceil(partitions).max(LANES);
    let tiles = width.div_ceil(block);
    backend.parallel_for(0, rows * tiles, move |tile| {
        let row = tile / tiles;
        let start = (tile % tiles) * block;
        let len = block.min(width - start);
        // SAFETY: (row, tile) pairs own disjoint ranges in the initialized
        // output. CSR validation bounds sparse reads and RHS row choices.
        // The dispatch joins all workers before any operand can be dropped.
        unsafe {
            let target = out.slice_mut(row * width + start, len);
            sparse.for_each(row, |column, value| {
                rhs.add_scaled::<false>(target, column, start, value);
            });
        }
    });
    Ok(output)
}

/// Compute the gradient with respect to the dense operand in `C = A B`.
///
/// Traverses CSR rows in stored order and accumulates each destination tile
/// directly in the zero-initialized output. Zero cotangents contribute no
/// update, as in the scalar backward kernel.
#[inline]
pub fn spmm_backward_dense<T: Scalar, B: Backend>(
    a_values: &Tensor<T, B>,
    a_col_indices: &Tensor<i64, B>,
    a_row_offsets: &Tensor<i64, B>,
    a_shape: &[usize],
    grad_out: &Tensor<T, B>,
    backend: &B,
) -> Result<Tensor<T, B>, B::Error>
where
    B::DeviceBuffer<T>: CpuAddressableStorageMut<T>,
    B::DeviceBuffer<i64>: CpuAddressableStorage<i64>,
{
    const OPERATION: &str = "sparse-dense backward";
    let &[rows, columns] = a_shape else {
        return Err(BackendError::UnsupportedRank {
            operation: OPERATION,
            rank: a_shape.len(),
            max_rank: 2,
        }
        .into());
    };
    let &[_, width] = grad_out.shape() else {
        return Err(BackendError::UnsupportedRank {
            operation: OPERATION,
            rank: grad_out.ndim(),
            max_rank: 2,
        }
        .into());
    };
    let count =
        validate_csr_components(a_values, a_col_indices, a_row_offsets, a_shape, OPERATION)?;
    validate_readable_layout(grad_out, OPERATION, Some(&[rows, width]))?;
    let mut output = Tensor::<T, B>::zeros_on([columns, width], backend)?;
    if width == 0 || count == 0 {
        return Ok(output);
    }

    let sparse = CsrRows::new(
        a_values.as_slice(),
        a_col_indices.as_slice(),
        a_row_offsets.as_slice(),
    );
    let gradient = DenseRows::new(grad_out);
    let out = MutPtr(output.as_mut_slice()?.as_mut_ptr());
    backend.parallel_for(0, width.div_ceil(LANES), move |tile| {
        let start = tile * LANES;
        let len = LANES.min(width - start);
        for row in 0..rows {
            // SAFETY: one worker owns each disjoint column interval for
            // every output row. Its mutable slice lives only for a single
            // update. Validated CSR columns and seed strides bound all reads
            // and writes. The backend joins before the borrows can expire.
            unsafe {
                sparse.for_each(row, |column, value| {
                    let target = out.slice_mut(column * width + start, len);
                    gradient.add_scaled::<true>(target, row, start, value);
                });
            }
        }
    });
    Ok(output)
}

// Process contiguous spans of several vector/cache-line widths so the
// backward pass shares CSR metadata loads across neighboring output values.
const LANES: usize = 32;

struct CsrRows<T> {
    values: Ptr<T>,
    columns: Ptr<i64>,
    offsets: Ptr<i64>,
}

impl<T: Scalar> CsrRows<T> {
    fn new(values: &[T], columns: &[i64], offsets: &[i64]) -> Self {
        Self {
            values: Ptr(values.as_ptr()),
            columns: Ptr(columns.as_ptr()),
            offsets: Ptr(offsets.as_ptr()),
        }
    }

    /// The caller must have validated the CSR parts and kept them alive.
    #[inline]
    unsafe fn for_each(&self, row: usize, mut update: impl FnMut(usize, T)) {
        unsafe {
            let start = csr_index(self.offsets.read(row));
            let end = csr_index(self.offsets.read(row + 1));
            for entry in start..end {
                update(csr_index(self.columns.read(entry)), self.values.read(entry));
            }
        }
    }
}

struct DenseRows<T> {
    storage: Ptr<T>,
    origin: usize,
    row_stride: usize,
    column_stride: usize,
}

impl<T: Scalar> DenseRows<T> {
    fn new<B: Backend>(tensor: &Tensor<T, B>) -> Self
    where
        B::DeviceBuffer<T>: CpuAddressableStorage<T>,
    {
        Self {
            storage: Ptr(tensor.storage().as_slice().as_ptr()),
            origin: tensor.layout().offset(),
            row_stride: tensor.strides()[0],
            column_stride: tensor.strides()[1],
        }
    }

    /// The caller supplies a validated live layout and an in-bounds subrow.
    #[inline]
    unsafe fn add_scaled<const SKIP_ZERO: bool>(
        &self,
        target: &mut [T],
        row: usize,
        start: usize,
        scale: T,
    ) {
        let base = self.origin + row * self.row_stride + start * self.column_stride;
        if self.column_stride == 1 {
            let source = unsafe { self.storage.slice(base, target.len()) };
            for (dst, &src) in target.iter_mut().zip(source) {
                if !SKIP_ZERO || src != T::ZERO {
                    *dst += scale * src;
                }
            }
        } else {
            for (column, dst) in target.iter_mut().enumerate() {
                let src = unsafe { self.storage.read(base + column * self.column_stride) };
                if !SKIP_ZERO || src != T::ZERO {
                    *dst += scale * src;
                }
            }
        }
    }
}
