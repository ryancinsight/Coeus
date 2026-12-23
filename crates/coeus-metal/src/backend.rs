//! Metal provider wiring for the generic Hephaestus backend.

mod provider;

pub use coeus_accelerator::HephaestusBackend;
pub use provider::{metal_device_limits, metal_supports_f16, MetalProvider};
