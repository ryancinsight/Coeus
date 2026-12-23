use crate::HephaestusProvider;
use coeus_core::Scalar;
use hephaestus_core::{ComputeDevice, ElementwiseOps};

/// Provider-owned operations required by half-vector rotation.
pub trait RotateHalfProvider<T>: HephaestusProvider
where
    T: Scalar,
{
    /// Monomorphized elementwise operation bundle selected by this provider.
    type Operations: ElementwiseOps<Self::Device, T> + Default;

    /// Whether [`Self::try_rope`] is implemented with a fused kernel.
    const SUPPORTS_FUSED_ROPE: bool = false;

    /// Optional fused NeoX half-rotated RoPE hook returning a newly allocated
    /// compact output buffer.
    ///
    /// Returning `None` directs callers to fall back to the unfused composition.
    #[allow(clippy::too_many_arguments)]
    fn try_rope(
        _x: &<Self::Device as ComputeDevice>::Buffer<T>,
        _cos: &<Self::Device as ComputeDevice>::Buffer<T>,
        _sin: &<Self::Device as ComputeDevice>::Buffer<T>,
        _batch: usize,
        _heads: usize,
        _seq_len: usize,
        _head_dim: usize,
        _pos_offset: usize,
    ) -> Option<hephaestus_core::Result<<Self::Device as ComputeDevice>::Buffer<T>>> {
        None
    }
}
