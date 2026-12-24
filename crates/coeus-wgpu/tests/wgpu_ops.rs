#![expect(
    clippy::unwrap_used,
    reason = "test/bench/example code asserts and reports by design"
)]

#[path = "wgpu_ops/backend_writes.rs"]
mod backend_writes;

#[path = "wgpu_ops/device_outputs.rs"]
mod device_outputs;

#[path = "wgpu_ops/state_updates.rs"]
mod state_updates;

#[path = "wgpu_ops/backend/availability.rs"]
mod availability;
#[path = "wgpu_ops/backend/mod.rs"]
mod backend;
#[path = "wgpu_ops/fusion.rs"]
mod fusion;

#[path = "wgpu_ops/linear_attention.rs"]
mod linear_attention;

#[path = "wgpu_ops/placement.rs"]
mod placement;
