//! Row-major materialization outside Leto's const-rank dispatch range.

use coeus_core::{Layout, Shape};
use leto::{LetoError, Result};

pub(super) fn materialize<T: Clone>(layout: &Layout, storage: &[T]) -> Result<Vec<T>> {
    let shape = layout.shape();
    let strides = layout.strides();
    if shape.len() != strides.len() {
        return Err(storage_error("shape and strides have different ranks"));
    }
    if shape.contains(&0) {
        return Ok(Vec::new());
    }

    let count = shape
        .iter()
        .try_fold(1usize, |count, &extent| count.checked_mul(extent))
        .ok_or_else(|| storage_error("logical element count overflows usize"))?;
    // Strides are nonnegative. The last coordinate maximizes the physical
    // address, so a checked bound on that coordinate covers the whole view.
    shape
        .iter()
        .zip(strides)
        .try_fold(layout.offset(), |last, (&extent, &stride)| {
            last.checked_add((extent - 1).checked_mul(stride)?)
        })
        .filter(|&last| last < storage.len())
        .ok_or_else(|| storage_error("strided span exceeds storage"))?;

    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|error| storage_error(error.to_string()))?;
    let mut coordinate = Shape::with_capacity(shape.len());
    for _ in shape {
        coordinate.push(0);
    }
    let mut offset = layout.offset();
    for _ in 0..count {
        values.push(storage[offset].clone());
        // Keep offset equal to base + sum(coordinate * stride). On carry,
        // resetting an axis subtracts precisely its last contribution.
        for axis in (0..shape.len()).rev() {
            coordinate[axis] += 1;
            if coordinate[axis] < shape[axis] {
                offset += strides[axis];
                break;
            }
            coordinate[axis] = 0;
            offset -= (shape[axis] - 1) * strides[axis];
        }
    }
    Ok(values)
}

fn storage_error(reason: impl Into<String>) -> LetoError {
    LetoError::StorageError {
        reason: reason.into(),
    }
}
