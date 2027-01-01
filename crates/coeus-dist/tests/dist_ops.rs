//! Hierarchical distributed-contract integration harness.

#![expect(
    clippy::unwrap_used,
    reason = "test/bench/example code asserts and reports by design"
)]

#[path = "distributed/host_staging.rs"]
mod host_staging;
#[path = "distributed/local/mod.rs"]
mod local;
#[path = "distributed/providers.rs"]
mod providers;
#[path = "distributed/support.rs"]
mod support;
#[path = "distributed/tcp/mod.rs"]
mod tcp;
