use coeus_core::{NumericElement, Scalar};

/// Accumulate the adjoint of a one-dimensional selection into a zeroed buffer.
///
/// For an axis of length `n` and suffix product `s`, logical element
/// `(prefix, index, suffix)` has row-major offset
/// `(prefix * n + index) * s + suffix`. A selection changes only that
/// middle coordinate, so each update is a contiguous suffix slice.
/// Each destination receives its additions in selection order. The caller
/// adds the completed increment to the existing gradient separately.
pub(super) fn scatter_slices<T: Scalar>(
    input_shape: &[usize],
    axis: usize,
    indices: &[T],
    cotangent: &[T],
    increment: &mut [T],
) {
    // A zero prefix, suffix, or selection length contributes no updates.
    if cotangent.is_empty() {
        return;
    }
    let suffix = input_shape[axis + 1..].iter().product::<usize>();
    let input_block = input_shape[axis] * suffix;
    let selected_block = indices.len() * suffix;
    for (selected, input) in cotangent
        .chunks_exact(selected_block)
        .zip(increment.chunks_exact_mut(input_block))
    {
        for (&index, values) in indices.iter().zip(selected.chunks_exact(suffix)) {
            // Match the existing index conversion of the public forward op.
            let selected_offset = (<T as NumericElement>::to_f64(index) as usize) * suffix;
            let destination = &mut input[selected_offset..selected_offset + suffix];
            for (gradient, &value) in destination.iter_mut().zip(values) {
                *gradient += value;
            }
        }
    }
}
