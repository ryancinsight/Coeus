use crate::HephaestusProvider;
use coeus_core::Scalar;
use hephaestus_core::CatOps;

/// Provider-owned operations required by device-resident n-D concatenation.
pub trait CatProvider<T>: HephaestusProvider
where
    T: Scalar,
{
    /// Monomorphized concatenation operation bundle selected by this provider.
    type Operations: CatOps<Self::Device, T> + Default;
}
