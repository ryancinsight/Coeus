//! Stability-focused **Sparse Mixture of Experts (MoE)** feed-forward layer
//! consolidated on [`crate::SparseRouter`] and [`crate::swiglu_activate`].
//!
//! Combines:
//! - Always-active **shared SwiGLU expert(s)** (`num_shared_experts`, DeepSeek-V3 /
//!   Qwen3-MoE style) preserving common representations and stabilizing continual distillation.
//! - **Routed SwiGLU experts** (`num_routed_experts`, `top_k_experts` active per token)
//!   with true sparse dispatch skipping inactive experts in both training and inference.
//! - Consolidated router stability via [`crate::SparseRouter`]: pre-router RMSNorm, bounded
//!   logit soft-capping, ST-MoE router Z-loss, DeepSeek-V3 auxiliary-loss-free dynamic
//!   bias balancing, and optional Switch load-balancing loss.
//! - Zero-shock dense-to-MoE upcycling ([`SparseMoe::from_dense_swiglu`]) with
//!   ReZero-initialized `routed_scale` (`0.0`) or width-split expert initialization.

mod cluster;
mod expert;
mod layer;
#[cfg(test)]
mod tests;

pub use cluster::{cluster_dense_swiglu_neurons, ClusteredNeurons};
pub use expert::SwiGluExpert;
pub use layer::SparseMoe;

use crate::routing::{RouterConfig, RouterStabilityMetrics};
use coeus_autograd::Var;
use coeus_core::{Float, FloatElement};

/// Strategy for upcycling a dense SwiGLU MLP into a [`SparseMoe`] layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MoeUpcycleStrategy {
    /// Place the intact dense SwiGLU MLP in `shared_experts[0]` and initialize
    /// `routed_scale = 0.0` (ReZero) so step-0 output matches the dense MLP exactly.
    #[default]
    ReZeroShared,
    /// Partition the dense intermediate channels across shared and routed experts
    /// to preserve a tight parameter budget while unlocking sparse routing.
    SplitWidth,
    /// MoEfication neuron-clustering split: ranks neurons by `||gate||*||down||`
    /// for shared experts, runs capacity-balanced spherical k-means on `gate+up`
    /// for routed experts, and initializes the router from cluster centroids.
    ClusteredSplit,
}

/// Configuration for [`SparseMoe`].
#[derive(Debug, Clone, PartialEq)]
pub struct MoeConfig {
    /// Number of always-active shared experts (`>= 0`; `1` recommended for stability).
    pub num_shared_experts: usize,
    /// Number of sparse routed experts (`>= 1`).
    pub num_routed_experts: usize,
    /// Number of routed experts activated per token (`1 <= top_k_experts <= num_routed_experts`).
    pub top_k_experts: usize,
    /// SwiGLU intermediate width for each shared expert.
    pub shared_intermediate_size: usize,
    /// SwiGLU intermediate width for each routed expert.
    pub expert_intermediate_size: usize,
    /// Initial trainable scalar multiplier on the routed expert branch (`1.0` standard,
    /// `0.0` for ReZero warm-start from a pretrained dense MLP).
    pub routed_scale_init: f64,
    /// Shared sparse router configuration.
    pub router: RouterConfig,
}

impl MoeConfig {
    /// Construct a stability-hardened MoE configuration with 1 shared expert and
    /// `num_routed_experts` routed experts (`top_k_experts` active per token).
    #[must_use]
    pub fn with_shared_expert(
        num_routed_experts: usize,
        top_k_experts: usize,
        shared_intermediate_size: usize,
        expert_intermediate_size: usize,
    ) -> Self {
        Self {
            num_shared_experts: 1,
            num_routed_experts,
            top_k_experts,
            shared_intermediate_size,
            expert_intermediate_size,
            routed_scale_init: 1.0,
            router: RouterConfig::new(num_routed_experts, top_k_experts),
        }
    }

    /// Validate structural and stability invariants.
    ///
    /// # Errors
    ///
    /// Returns a descriptive error string when dimensions or router settings are invalid.
    pub fn validate(&self) -> Result<(), String> {
        if self.num_routed_experts == 0 {
            return Err("MoeConfig requires num_routed_experts >= 1".to_owned());
        }
        if self.top_k_experts == 0 || self.top_k_experts > self.num_routed_experts {
            return Err(format!(
                "MoeConfig requires 1 <= top_k_experts <= num_routed_experts ({}), got {}",
                self.num_routed_experts, self.top_k_experts
            ));
        }
        if self.expert_intermediate_size == 0 {
            return Err("MoeConfig requires expert_intermediate_size >= 1".to_owned());
        }
        if self.num_shared_experts > 0 && self.shared_intermediate_size == 0 {
            return Err(
                "MoeConfig requires shared_intermediate_size >= 1 when num_shared_experts > 0"
                    .to_owned(),
            );
        }
        if !self.routed_scale_init.is_finite() {
            return Err(format!(
                "MoeConfig routed_scale_init must be finite, got {}",
                self.routed_scale_init
            ));
        }
        if self.router.num_slots != self.num_routed_experts
            || self.router.top_k != self.top_k_experts
        {
            return Err(format!(
                "MoeConfig router ({}, top_k={}) disagrees with experts ({}, top_k={})",
                self.router.num_slots,
                self.router.top_k,
                self.num_routed_experts,
                self.top_k_experts
            ));
        }
        self.router.validate()
    }
}

/// Parameter and active-compute statistics for a [`SparseMoe`] layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoeMemoryStats {
    /// Total scalar parameters across router, shared experts, and all routed experts.
    pub total_params: usize,
    /// Scalar parameters active per token (`router + shared_experts + top_k * routed_expert`).
    pub active_params_per_token: usize,
    /// Ratio `active_params_per_token / total_params` (`< 1.0` reflects sparse compute).
    pub active_param_ratio: f64,
}

/// Output returned by [`SparseMoe::forward_with_aux`].
pub struct MoeOutput<T: Float + FloatElement, B: coeus_ops::BackendOps<T> + Default> {
    /// Combined shared + routed FFN output `[batch, seq_len, d_model]`.
    pub output: Var<T, B>,
    /// Differentiable ST-MoE router Z-loss (`[1]`).
    pub z_loss: Var<T, B>,
    /// Differentiable Switch load-balancing loss (`[1]`).
    pub balance_loss: Var<T, B>,
    /// Load balance and numerical stability metrics.
    pub metrics: RouterStabilityMetrics,
}
