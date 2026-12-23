use super::{cat, CatProvider};
use crate::{HephaestusBackend, HephaestusBackendError, HephaestusStorage};
use coeus_core::{Layout, Scalar};

impl<P, T> coeus_ops::CatOps<T> for HephaestusBackend<P>
where
    P: CatProvider<T>,
    T: Scalar,
{
    fn cat_storage(
        &self,
        inputs: &[(&Self::DeviceBuffer<T>, &Layout)],
        dim: usize,
        out_layout: &Layout,
    ) -> Result<Self::DeviceBuffer<T>, Self::Error> {
        let raw_inputs: Vec<(&_, &Layout)> = inputs
            .iter()
            .map(|(buf, layout)| (buf.buffer(), *layout))
            .collect();
        cat::<P, T>(&raw_inputs, dim, out_layout)
            .map(|buffer| {
                // SAFETY: `cat_into` writes every element of the validated
                // output window before returning (or allocates zeroed length 0).
                unsafe { HephaestusStorage::from_buffer(buffer) }
            })
            .map_err(|source| P::Error::from(HephaestusBackendError::device("cat", source)))
    }
}
