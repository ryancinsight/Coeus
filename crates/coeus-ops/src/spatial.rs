//! Voxel kernels shared with consumers that own their own image buffers.
use coeus_core::ComputeBackend;
pub use coeus_spatial::*;
use coeus_tensor::Tensor;

/// Distinguish invalid image data or geometry from a backend storage error.
#[derive(Debug, thiserror::Error)]
pub enum DistanceError<E> {
    /// The mask does not match the physical grid.
    #[error("invalid mask: {0}")]
    Invalid(&'static str),
    /// Tensor materialisation or output allocation failed.
    #[error("spatial tensor storage: {0}")]
    Storage(E),
}

/// Apply a physical distance transform to a [z,y,x] tensor using the supplied backend.
/// A finite positive sample is foreground. The output has the same shape.
/// Device buffers are transferred to the host for the transform.
/// Non-contiguous views are materialised once in logical index order.
pub fn distance_map_on<B: ComputeBackend>(
    mask: &Tensor<f32, B>,
    grid: Grid3,
    measure: Measure,
    backend: &B,
) -> Result<Tensor<f32, B>, DistanceError<B::Error>> {
    if mask.shape() != grid.dims().as_slice() {
        return Err(DistanceError::Invalid("shape does not match physical grid"));
    }
    let values = mask.host_cow_on(backend).map_err(DistanceError::Storage)?;
    if values.iter().any(|v| !v.is_finite()) {
        return Err(DistanceError::Invalid("nonfinite sample"));
    }
    let sites = values.iter().map(|&v| v > 0.).collect::<Vec<_>>();
    drop(values);
    let result = distance_map(&sites, grid, measure).map_err(DistanceError::Invalid)?;
    Tensor::from_slice_on(grid.dims(), &result, backend).map_err(DistanceError::Storage)
}

#[cfg(test)]
mod tests {
    use super::*;
    use coeus_core::SequentialBackend;

    #[test]
    fn tensor_order_and_uniform_semantics() {
        let cpu = SequentialBackend;
        let input = Tensor::<f32, _>::from_slice_on([1, 2, 3], &[0., 1., 0., 0., 0., 0.], &cpu)
            .expect("tensor");
        let grid = Grid3::new([1, 2, 3], [3., 2., 0.5]).expect("grid");
        let signed = distance_map_on(&input, grid, Measure::Signed, &cpu).expect("signed distance");
        assert_eq!(
            signed.as_slice(),
            &[0.5, -0.5, 0.5, 4.25_f32.sqrt(), 2., 4.25_f32.sqrt()]
        );
        let swapped = Grid3::new([1, 3, 2], [3., 2., 0.5]).expect("grid");
        assert!(distance_map_on(&input, swapped, Measure::Squared, &cpu).is_err());
    }

    #[test]
    fn logical_views_exclude_off_view_nonfinite_samples() {
        let cpu = SequentialBackend;
        let mut values = [f32::NAN; 12];
        values[6..].copy_from_slice(&[0., 1., 0., 0., 0., 0.]);
        let source = Tensor::from_slice_on([2, 2, 3], &values, &cpu).expect("input");
        let view = source.slice(&[(1, 2), (0, 2), (0, 3)]);
        let grid = Grid3::new([1, 2, 3], [3., 2., 0.5]).expect("grid");
        let distances = distance_map_on(&view, grid, Measure::Squared, &cpu).expect("offset");
        assert_eq!(distances.as_slice(), &[0.25, 0., 0.25, 4.25, 4., 4.25]);
        let grid = Grid3::new([1, 3, 2], [3., 0.5, 2.]).expect("grid");
        let transposed =
            distance_map_on(&view.t_nd(), grid, Measure::Squared, &cpu).expect("strided");
        assert_eq!(transposed.as_slice(), &[0.25, 4.25, 0., 4., 0.25, 4.25]);
        let grid = Grid3::new([2, 2, 3], [3., 2., 0.5]).expect("grid");
        assert!(matches!(
            distance_map_on(&source, grid, Measure::Signed, &cpu),
            Err(DistanceError::Invalid(_))
        ));
    }
}
