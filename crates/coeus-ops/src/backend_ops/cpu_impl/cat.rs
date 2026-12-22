use crate::{CatOps, CpuBackend};
use coeus_core::{BackendError, CpuAddressableStorage, CpuAddressableStorageMut, Layout, Scalar};

impl<T, B> CatOps<T> for B
where
    T: Scalar,
    B: CpuBackend,
    B::DeviceBuffer<T>: CpuAddressableStorage<T> + CpuAddressableStorageMut<T>,
{
    fn cat_storage(
        &self,
        inputs: &[(&Self::DeviceBuffer<T>, &Layout)],
        dim: usize,
        out_layout: &Layout,
    ) -> Result<Self::DeviceBuffer<T>, Self::Error> {
        if inputs.is_empty() {
            return Err(BackendError::Storage {
                operation: "cat_storage",
                reason: "cat requires at least one input".to_owned(),
            });
        }
        let layouts: Vec<&Layout> = inputs.iter().map(|(_, l)| *l).collect();
        let slices: Vec<&[T]> = inputs.iter().map(|(buf, _)| buf.as_slice()).collect();
        let values = coeus_cpu::concat_values(&layouts, &slices, dim).map_err(|source| {
            BackendError::Storage {
                operation: "cat_storage",
                reason: source.to_string(),
            }
        })?;
        if values.len() != out_layout.numel() {
            return Err(BackendError::ShapeMismatch {
                operation: "cat_storage",
                lhs: vec![values.len()],
                rhs: vec![out_layout.numel()],
            });
        }
        let mut out = self.allocate_zeroed(values.len())?;
        out.as_mut_slice()?.copy_from_slice(&values);
        Ok(out)
    }
}
