use crate::HephaestusProvider;
use coeus_core::Scalar;
use hephaestus_core::EmbeddingOps;

/// Provider-owned operations required by device-resident embedding lookup and
/// scatter-add backward.
pub trait EmbeddingProvider<T>: HephaestusProvider
where
    T: Scalar,
{
    /// Monomorphized embedding operation bundle selected by this provider.
    type Operations: EmbeddingOps<Self::Device, T> + Default;
}
