use super::{rotate_half, RotateHalfProvider};
use crate::{HephaestusBackend, HephaestusBackendError, HephaestusStorage};
use coeus_core::{Layout, Scalar};

impl<P, T> coeus_ops::RotateHalfOps<T> for HephaestusBackend<P>
where
    P: RotateHalfProvider<T>,
    T: Scalar,
    hephaestus_core::IdentityOp: hephaestus_core::UnaryExpr<
        <P::Operations as hephaestus_core::ElementwiseOps<P::Device, T>>::Dialect,
    >,
    hephaestus_core::NegOp: hephaestus_core::UnaryExpr<
        <P::Operations as hephaestus_core::ElementwiseOps<P::Device, T>>::Dialect,
    >,
{
    fn rotate_half_storage(
        &self,
        input: &Self::DeviceBuffer<T>,
        layout: &Layout,
    ) -> Result<Self::DeviceBuffer<T>, Self::Error> {
        rotate_half::<P, T>(input.buffer(), layout)
            .map(|buffer| {
                // SAFETY: rotate_half writes every element before returning.
                unsafe { HephaestusStorage::from_buffer(buffer) }
            })
            .map_err(|source| P::Error::from(HephaestusBackendError::device("rotate_half", source)))
    }

    fn supports_fused_rope(&self) -> bool {
        P::SUPPORTS_FUSED_ROPE
    }

    fn try_rope_storage(
        &self,
        x: &Self::DeviceBuffer<T>,
        cos: &Self::DeviceBuffer<T>,
        sin: &Self::DeviceBuffer<T>,
        batch: usize,
        heads: usize,
        seq_len: usize,
        head_dim: usize,
        pos_offset: usize,
    ) -> Option<Result<Self::DeviceBuffer<T>, Self::Error>> {
        P::try_rope(
            x.buffer(),
            cos.buffer(),
            sin.buffer(),
            batch,
            heads,
            seq_len,
            head_dim,
            pos_offset,
        )
        .map(|res| {
            res.map(|buffer| {
                // SAFETY: `rope_into` initializes all output elements (or
                // allocates zeroed length 0).
                unsafe { HephaestusStorage::from_buffer(buffer) }
            })
            .map_err(|source| P::Error::from(HephaestusBackendError::device("rope", source)))
        })
    }
}
