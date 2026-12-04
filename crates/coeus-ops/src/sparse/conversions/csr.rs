use coeus_core::{Backend, BackendError, CpuAddressableStorage, CpuAddressableStorageMut, Scalar};
use coeus_sparse::CsrTensor;
use coeus_tensor::Tensor;

use super::super::validation::{csr_index, validate_csr, validate_readable_layout};

const ENCODE: &str = "dense to CSR conversion";
const DECODE: &str = "CSR to dense conversion";

/// Convert a 2D dense tensor to Compressed Sparse Row (CSR) format.
///
/// The columns within each row are emitted in increasing logical order.
#[inline]
pub fn dense_to_csr<T: Scalar, B: Backend>(
    dense: &Tensor<T, B>,
    backend: &B,
) -> Result<CsrTensor<T, B>, B::Error>
where
    B::DeviceBuffer<T>: CpuAddressableStorageMut<T>,
    B::DeviceBuffer<i64>: CpuAddressableStorageMut<i64>,
{
    let &[rows, cols] = dense.shape() else {
        return Err(BackendError::UnsupportedRank {
            operation: ENCODE,
            rank: dense.ndim(),
            max_rank: 2,
        }
        .into());
    };
    validate_readable_layout(dense, ENCODE, None)?;
    let row_count = rows.checked_add(1).ok_or(BackendError::Overflow {
        operation: ENCODE,
        reason: "CSR row count",
    })?;
    let mut row_offsets = Tensor::<i64, B>::zeros_on([row_count], backend)?;
    let offsets = row_offsets.as_mut_slice()?;
    let storage = dense.storage().as_slice();
    let origin = dense.layout().offset();
    let row_step = dense.strides()[0];
    let row = |index| &storage[origin + index * row_step..];
    let step = dense.strides()[1];

    // The prefix sum makes the exact compressed capacity available before
    // allocating values and columns. The second traversal uses the same
    // immutable rows, so each prefix interval receives exactly its count.
    let mut nnz = 0;
    if cols != 0 {
        for (index, end) in offsets[1..].iter_mut().enumerate() {
            let data = row(index);
            nnz += if step == 1 {
                data[..cols]
                    .iter()
                    .filter(|&&value| value != T::ZERO)
                    .count()
            } else {
                entries(data, cols, step).count()
            };
            *end = i64::try_from(nnz).map_err(|_| BackendError::Overflow {
                operation: ENCODE,
                reason: "nonzero count exceeds CSR index representation",
            })?;
        }
    }

    let mut values = Tensor::<T, B>::zeros_on([nnz], backend)?;
    let mut columns = Tensor::<i64, B>::zeros_on([nnz], backend)?;
    let values_out = values.as_mut_slice()?;
    let columns_out = columns.as_mut_slice()?;
    for (index, interval) in offsets.windows(2).enumerate() {
        let start = csr_index(interval[0]);
        let end = csr_index(interval[1]);
        if start == end {
            continue;
        }
        let destination = columns_out[start..end]
            .iter_mut()
            .zip(&mut values_out[start..end]);
        if step == 1 {
            let nonzeros = row(index)[..cols]
                .iter()
                .copied()
                .enumerate()
                .filter(|&(_, value)| value != T::ZERO);
            write_entries(destination, nonzeros, cols)?;
        } else {
            write_entries(destination, entries(row(index), cols, step), cols)?;
        }
    }
    Ok(CsrTensor::new(
        dense.shape_cloned(),
        values,
        columns,
        row_offsets,
    ))
}

#[inline]
fn entries<T: Scalar>(
    data: &[T],
    cols: usize,
    step: usize,
) -> impl Iterator<Item = (usize, T)> + '_ {
    (0..cols).filter_map(move |column| {
        let value = data[column * step];
        (value != T::ZERO).then_some((column, value))
    })
}

#[inline]
fn write_entries<'a, T: Scalar>(
    output: impl Iterator<Item = (&'a mut i64, &'a mut T)>,
    entries: impl Iterator<Item = (usize, T)>,
    cols: usize,
) -> Result<(), BackendError> {
    for ((column, value), (index, entry)) in output.zip(entries) {
        *column = i64::try_from(index).map_err(|_| BackendError::IndexOutOfRange {
            operation: ENCODE,
            position: 1,
            index,
            bound: cols,
        })?;
        *value = entry;
    }
    Ok(())
}

/// Convert a Compressed Sparse Row (CSR) tensor back to a dense tensor.
///
/// Duplicate columns in a row are accumulated in stored order from zero.
#[inline]
pub fn csr_to_dense<T: Scalar, B: Backend>(
    csr: &CsrTensor<T, B>,
    backend: &B,
) -> Result<Tensor<T, B>, B::Error>
where
    B::DeviceBuffer<T>: CpuAddressableStorageMut<T>,
    B::DeviceBuffer<i64>: CpuAddressableStorageMut<i64>,
{
    validate_csr(csr, DECODE)?;
    let [rows, cols] = [csr.shape()[0], csr.shape()[1]];
    let values = csr.values().as_slice();
    let columns = csr.col_indices().as_slice();
    let offsets = csr.row_offsets().as_slice();
    let mut dense = Tensor::<T, B>::zeros_on([rows, cols], backend)?;
    if cols == 0 {
        return Ok(dense);
    }

    for (output, interval) in dense
        .as_mut_slice()?
        .chunks_exact_mut(cols)
        .zip(offsets.windows(2))
    {
        let start = csr_index(interval[0]);
        let end = csr_index(interval[1]);
        for (&column, &value) in columns[start..end].iter().zip(&values[start..end]) {
            output[csr_index(column)] += value;
        }
    }
    Ok(dense)
}
