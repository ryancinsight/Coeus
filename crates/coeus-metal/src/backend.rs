//! Metal provider wiring for the generic Hephaestus backend.

mod provider;
mod unsupported_f16;

pub use coeus_accelerator::HephaestusBackend;
pub use provider::{
    clear_metal_bind_group_cache, drain_metal_storage_pool, metal_bind_group_cache_stats,
    metal_device, metal_device_limits, metal_storage_pool_stats, metal_supports_f16,
    metal_supports_subgroups, MetalProvider,
};
pub use unsupported_f16::{UnsupportedF16ConvOps, UnsupportedF16PoolOps, UnsupportedF16WindowOps};
