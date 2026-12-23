use coeus_core::{ComputeBackend, Layout, Scalar};

/// Device-resident n-D tensor concatenation capability.
///
/// Optional sub-trait implemented by CPU backends and GPU providers backed by
/// `hephaestus_core::CatOps` so KV-cache appends and sequence operations stay
/// device-resident.
pub trait CatOps<T: Scalar>: ComputeBackend {
    /// Concatenate strided `inputs` along `dim` into a newly allocated buffer
    /// with `out_layout`.
    ///
    /// # Errors
    ///
    /// Returns a typed backend error if `inputs` is empty, `dim` is out of
    /// range, ranks/shapes disagree, or backend dispatch fails.
    fn cat_storage(
        &self,
        inputs: &[(&Self::DeviceBuffer<T>, &Layout)],
        dim: usize,
        out_layout: &Layout,
    ) -> Result<Self::DeviceBuffer<T>, Self::Error>;
}
