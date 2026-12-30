//! Zero-allocation, monomorphized fused `Q4Group64` / `Q8Group64` / `Q4MixedQ8` Metal decode
//! engine consolidated across both standard [`Q4FusedMetalLm`] and recurrent-depth
//! [`LoopedQ4FusedMetalLm`] (with Shared-KV, folded `LoopStepAdapter`s, MoL early
//! exit, MoH head routing, and sparse top-K quantized MoE experts).
//!
//! All inner layer loops are statically monomorphized over the internal `QuantKernel`
//! trait (`Q4Kernel`, `Q8Kernel`, or `Q4MixedQ8Kernel`), eliminating per-projection scheme
//! branches inside the hot Metal command buffer (`dev.with_batch`).

mod kernels;
mod kernels_lm_head;
mod kernels_routing;
mod looped;
mod looped_adapter;
mod looped_exec;
mod looped_gen;
mod looped_general;
mod looped_nar;
mod looped_sparse_block;
mod looped_sparse_mol_mod;
mod standard;
mod standard_batch;
mod standard_exec;
mod standard_gen;
mod weights;
mod weights_pack;
mod weights_routing;
mod workspace;

pub use looped::LoopedQ4FusedMetalLm;
pub use looped_adapter::{LoopedQ4BatchedOutput, LoopedQ4GenerationOutput};
pub use looped_nar::{BlockNarConfig, BlockNarMode, LoopedQ4BlockNarOutput};
pub use standard::Q4FusedMetalLm;
pub use standard_batch::evaluate_answer_suite_q4;

use crate::generate::{GenerationOutput, SpeculativeGenerationOutput};
use coeus_metal::fused_q4::{
    HephaestusError, MetalBuffer, MetalDevice, MetalQuantizedMatmulOps, QuantizedMatmulOps,
    Q4_GROUP_SIZE, Q8_GROUP_SIZE,
};
use eunomia::F16;

/// Maximum batch size supported by [`Q4FusedMetalLm::generate_batched_with_metrics`]
/// and [`LoopedQ4FusedMetalLm::generate_batched_with_metrics`].
///
/// Autoregressive batched decode runs `seq_len = 1` through `flash_decode_into`,
/// which supports arbitrary batch sizes; multi-query prefill chunks and NAR
/// blocks remain bounded separately by `FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q`.
pub const Q4_MAX_BATCH_SIZE: usize = 32;

/// Affine group-64 weight quantization scheme for fused Metal decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QuantScheme {
    /// Affine 4-bit group-64 (`4.50` bits/weight, `3.56x` smaller than `F16`).
    #[default]
    Q4Group64,
    /// Affine 8-bit group-64 (`8.50` bits/weight, `1.88x` smaller than `F16`, near-`F16` fidelity).
    Q8Group64,
    /// Mixed `Q4_K_M`-style scheme: `Q4Group64` for `qkv`/`q_only`/`gate`/`up`,
    /// with `Q8Group64` for residual-writing `o_proj`/`down_proj` and `lm_head`.
    Q4MixedQ8,
}

impl QuantScheme {
    /// Short display label (`"Q4"`, `"Q8"`, or `"Q4-Q8"`).
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Q4Group64 => "Q4",
            Self::Q8Group64 => "Q8",
            Self::Q4MixedQ8 => "Q4-Q8",
        }
    }

    /// Required input-dimension group alignment (`64` for all schemes).
    #[must_use]
    pub const fn group_size(self) -> usize {
        match self {
            Self::Q4Group64 | Self::Q4MixedQ8 => Q4_GROUP_SIZE,
            Self::Q8Group64 => Q8_GROUP_SIZE,
        }
    }

    /// Quantization scheme used for non-residual transformer block projections
    /// (`qkv`, `q_only`, `gate`, `up`).
    #[must_use]
    pub const fn block_scheme(self) -> Self {
        match self {
            Self::Q4Group64 | Self::Q4MixedQ8 => Self::Q4Group64,
            Self::Q8Group64 => Self::Q8Group64,
        }
    }

    /// Quantization scheme used for residual-stream-writing projections
    /// (`o_proj`, `down_proj`, and MoE routed `down_proj`).
    #[must_use]
    pub const fn residual_proj_scheme(self) -> Self {
        match self {
            Self::Q4Group64 => Self::Q4Group64,
            Self::Q8Group64 | Self::Q4MixedQ8 => Self::Q8Group64,
        }
    }

    /// Quantization scheme used for the output `lm_head` projection.
    #[must_use]
    pub const fn lm_head_scheme(self) -> Self {
        match self {
            Self::Q4Group64 => Self::Q4Group64,
            Self::Q8Group64 | Self::Q4MixedQ8 => Self::Q8Group64,
        }
    }
}

/// Sealed compile-time kernel selector eliminating per-projection `QuantScheme`
/// branching inside hot Metal decode loops.
pub(crate) trait QuantKernel {
    const IS_Q8: bool;
    const RESIDUAL_IS_Q8: bool = Self::IS_Q8;

    #[allow(clippy::too_many_arguments)]
    fn matmul_into(
        dev: &MetalDevice,
        a: &MetalBuffer<F16>,
        q: &MetalBuffer<u32>,
        sb: &MetalBuffer<u32>,
        out: &MetalBuffer<F16>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), HephaestusError>;

    #[allow(clippy::too_many_arguments)]
    fn residual_matmul_into(
        dev: &MetalDevice,
        a: &MetalBuffer<F16>,
        q: &MetalBuffer<u32>,
        sb: &MetalBuffer<u32>,
        out: &MetalBuffer<F16>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), HephaestusError> {
        Self::matmul_into(dev, a, q, sb, out, m, n, k)
    }

    #[allow(clippy::too_many_arguments)]
    fn residual_matmul_head_masked_into(
        dev: &MetalDevice,
        a: &MetalBuffer<F16>,
        q: &MetalBuffer<u32>,
        sb: &MetalBuffer<u32>,
        head_weights: &MetalBuffer<F16>,
        out: &MetalBuffer<F16>,
        m: usize,
        n: usize,
        k: usize,
        n_heads: usize,
        d_head: usize,
        mask_output_heads: bool,
    ) -> Result<(), HephaestusError> {
        Self::matmul_head_masked_into(
            dev,
            a,
            q,
            sb,
            head_weights,
            out,
            m,
            n,
            k,
            n_heads,
            d_head,
            mask_output_heads,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn lm_head_matmul_into(
        dev: &MetalDevice,
        a: &MetalBuffer<F16>,
        q: &MetalBuffer<u32>,
        sb: &MetalBuffer<u32>,
        out: &MetalBuffer<F16>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), HephaestusError> {
        Self::matmul_into(dev, a, q, sb, out, m, n, k)
    }

    #[allow(clippy::too_many_arguments)]
    fn gate_up_swiglu_into(
        dev: &MetalDevice,
        a: &MetalBuffer<F16>,
        gate_q: &MetalBuffer<u32>,
        gate_sb: &MetalBuffer<u32>,
        up_q: &MetalBuffer<u32>,
        up_sb: &MetalBuffer<u32>,
        out: &MetalBuffer<F16>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), HephaestusError>;

    #[allow(clippy::too_many_arguments)]
    fn moe_gate_up_swiglu_indexed_into(
        dev: &MetalDevice,
        a: &MetalBuffer<F16>,
        expert_indices: &MetalBuffer<u32>,
        gate_q: &MetalBuffer<u32>,
        gate_sb: &MetalBuffer<u32>,
        up_q: &MetalBuffer<u32>,
        up_sb: &MetalBuffer<u32>,
        out: &MetalBuffer<F16>,
        m: usize,
        num_experts: usize,
        top_k: usize,
        n: usize,
        k: usize,
    ) -> Result<(), HephaestusError>;

    #[allow(clippy::too_many_arguments)]
    fn moe_down_reduce_indexed_into(
        dev: &MetalDevice,
        mlp_in: &MetalBuffer<F16>,
        expert_indices: &MetalBuffer<u32>,
        expert_weights: &MetalBuffer<f32>,
        down_q: &MetalBuffer<u32>,
        down_sb: &MetalBuffer<u32>,
        out: &MetalBuffer<F16>,
        m: usize,
        num_experts: usize,
        top_k: usize,
        n: usize,
        k: usize,
        accumulate: bool,
    ) -> Result<(), HephaestusError>;

    #[allow(clippy::too_many_arguments)]
    fn matmul_head_masked_into(
        dev: &MetalDevice,
        a: &MetalBuffer<F16>,
        q: &MetalBuffer<u32>,
        sb: &MetalBuffer<u32>,
        head_weights: &MetalBuffer<F16>,
        out: &MetalBuffer<F16>,
        m: usize,
        n: usize,
        k: usize,
        n_heads: usize,
        d_head: usize,
        mask_output_heads: bool,
    ) -> Result<(), HephaestusError>;
}

/// Zero-sized monomorphized `Q4Group64` kernel dispatcher.
pub(crate) struct Q4Kernel;

impl QuantKernel for Q4Kernel {
    const IS_Q8: bool = false;

    fn matmul_into(
        dev: &MetalDevice,
        a: &MetalBuffer<F16>,
        q: &MetalBuffer<u32>,
        sb: &MetalBuffer<u32>,
        out: &MetalBuffer<F16>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), HephaestusError> {
        MetalQuantizedMatmulOps::default().q4_matmul_into(dev, a, q, sb, out, m, n, k)
    }

    fn gate_up_swiglu_into(
        dev: &MetalDevice,
        a: &MetalBuffer<F16>,
        gate_q: &MetalBuffer<u32>,
        gate_sb: &MetalBuffer<u32>,
        up_q: &MetalBuffer<u32>,
        up_sb: &MetalBuffer<u32>,
        out: &MetalBuffer<F16>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), HephaestusError> {
        MetalQuantizedMatmulOps::default()
            .q4_gate_up_swiglu_into(dev, a, gate_q, gate_sb, up_q, up_sb, out, m, n, k)
    }

    fn moe_gate_up_swiglu_indexed_into(
        dev: &MetalDevice,
        a: &MetalBuffer<F16>,
        expert_indices: &MetalBuffer<u32>,
        gate_q: &MetalBuffer<u32>,
        gate_sb: &MetalBuffer<u32>,
        up_q: &MetalBuffer<u32>,
        up_sb: &MetalBuffer<u32>,
        out: &MetalBuffer<F16>,
        m: usize,
        num_experts: usize,
        top_k: usize,
        n: usize,
        k: usize,
    ) -> Result<(), HephaestusError> {
        MetalQuantizedMatmulOps::default().q4_moe_gate_up_swiglu_indexed_into(
            dev,
            a,
            expert_indices,
            gate_q,
            gate_sb,
            up_q,
            up_sb,
            out,
            m,
            num_experts,
            top_k,
            n,
            k,
        )
    }

    fn moe_down_reduce_indexed_into(
        dev: &MetalDevice,
        mlp_in: &MetalBuffer<F16>,
        expert_indices: &MetalBuffer<u32>,
        expert_weights: &MetalBuffer<f32>,
        down_q: &MetalBuffer<u32>,
        down_sb: &MetalBuffer<u32>,
        out: &MetalBuffer<F16>,
        m: usize,
        num_experts: usize,
        top_k: usize,
        n: usize,
        k: usize,
        accumulate: bool,
    ) -> Result<(), HephaestusError> {
        MetalQuantizedMatmulOps::default().q4_moe_down_reduce_indexed_into(
            dev,
            mlp_in,
            expert_indices,
            expert_weights,
            down_q,
            down_sb,
            out,
            m,
            num_experts,
            top_k,
            n,
            k,
            accumulate,
        )
    }

    fn matmul_head_masked_into(
        dev: &MetalDevice,
        a: &MetalBuffer<F16>,
        q: &MetalBuffer<u32>,
        sb: &MetalBuffer<u32>,
        head_weights: &MetalBuffer<F16>,
        out: &MetalBuffer<F16>,
        m: usize,
        n: usize,
        k: usize,
        n_heads: usize,
        d_head: usize,
        mask_output_heads: bool,
    ) -> Result<(), HephaestusError> {
        MetalQuantizedMatmulOps::default().q4_matmul_head_masked_into(
            dev,
            a,
            q,
            sb,
            head_weights,
            out,
            m,
            n,
            k,
            n_heads,
            d_head,
            mask_output_heads,
        )
    }
}

/// Zero-sized monomorphized `Q8Group64` kernel dispatcher.
pub(crate) struct Q8Kernel;

impl QuantKernel for Q8Kernel {
    const IS_Q8: bool = true;

    fn matmul_into(
        dev: &MetalDevice,
        a: &MetalBuffer<F16>,
        q: &MetalBuffer<u32>,
        sb: &MetalBuffer<u32>,
        out: &MetalBuffer<F16>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), HephaestusError> {
        MetalQuantizedMatmulOps::default().q8_matmul_into(dev, a, q, sb, out, m, n, k)
    }

    fn gate_up_swiglu_into(
        dev: &MetalDevice,
        a: &MetalBuffer<F16>,
        gate_q: &MetalBuffer<u32>,
        gate_sb: &MetalBuffer<u32>,
        up_q: &MetalBuffer<u32>,
        up_sb: &MetalBuffer<u32>,
        out: &MetalBuffer<F16>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), HephaestusError> {
        MetalQuantizedMatmulOps::default()
            .q8_gate_up_swiglu_into(dev, a, gate_q, gate_sb, up_q, up_sb, out, m, n, k)
    }

    fn moe_gate_up_swiglu_indexed_into(
        dev: &MetalDevice,
        a: &MetalBuffer<F16>,
        expert_indices: &MetalBuffer<u32>,
        gate_q: &MetalBuffer<u32>,
        gate_sb: &MetalBuffer<u32>,
        up_q: &MetalBuffer<u32>,
        up_sb: &MetalBuffer<u32>,
        out: &MetalBuffer<F16>,
        m: usize,
        num_experts: usize,
        top_k: usize,
        n: usize,
        k: usize,
    ) -> Result<(), HephaestusError> {
        MetalQuantizedMatmulOps::default().q8_moe_gate_up_swiglu_indexed_into(
            dev,
            a,
            expert_indices,
            gate_q,
            gate_sb,
            up_q,
            up_sb,
            out,
            m,
            num_experts,
            top_k,
            n,
            k,
        )
    }

    fn moe_down_reduce_indexed_into(
        dev: &MetalDevice,
        mlp_in: &MetalBuffer<F16>,
        expert_indices: &MetalBuffer<u32>,
        expert_weights: &MetalBuffer<f32>,
        down_q: &MetalBuffer<u32>,
        down_sb: &MetalBuffer<u32>,
        out: &MetalBuffer<F16>,
        m: usize,
        num_experts: usize,
        top_k: usize,
        n: usize,
        k: usize,
        accumulate: bool,
    ) -> Result<(), HephaestusError> {
        MetalQuantizedMatmulOps::default().q8_moe_down_reduce_indexed_into(
            dev,
            mlp_in,
            expert_indices,
            expert_weights,
            down_q,
            down_sb,
            out,
            m,
            num_experts,
            top_k,
            n,
            k,
            accumulate,
        )
    }

    fn matmul_head_masked_into(
        dev: &MetalDevice,
        a: &MetalBuffer<F16>,
        q: &MetalBuffer<u32>,
        sb: &MetalBuffer<u32>,
        head_weights: &MetalBuffer<F16>,
        out: &MetalBuffer<F16>,
        m: usize,
        n: usize,
        k: usize,
        n_heads: usize,
        d_head: usize,
        mask_output_heads: bool,
    ) -> Result<(), HephaestusError> {
        MetalQuantizedMatmulOps::default().q8_matmul_head_masked_into(
            dev,
            a,
            q,
            sb,
            head_weights,
            out,
            m,
            n,
            k,
            n_heads,
            d_head,
            mask_output_heads,
        )
    }
}

/// Zero-sized monomorphized `Q4_K_M`-style mixed dispatcher:
/// `Q4Group64` for `qkv`/`q_only`/`gate`/`up`, `Q8Group64` for residual-writing
/// `o_proj`/`down_proj` and `lm_head`.
pub(crate) struct Q4MixedQ8Kernel;

impl QuantKernel for Q4MixedQ8Kernel {
    const IS_Q8: bool = false;
    const RESIDUAL_IS_Q8: bool = true;

    fn matmul_into(
        dev: &MetalDevice,
        a: &MetalBuffer<F16>,
        q: &MetalBuffer<u32>,
        sb: &MetalBuffer<u32>,
        out: &MetalBuffer<F16>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), HephaestusError> {
        Q4Kernel::matmul_into(dev, a, q, sb, out, m, n, k)
    }

    fn residual_matmul_into(
        dev: &MetalDevice,
        a: &MetalBuffer<F16>,
        q: &MetalBuffer<u32>,
        sb: &MetalBuffer<u32>,
        out: &MetalBuffer<F16>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), HephaestusError> {
        Q8Kernel::matmul_into(dev, a, q, sb, out, m, n, k)
    }

    fn residual_matmul_head_masked_into(
        dev: &MetalDevice,
        a: &MetalBuffer<F16>,
        q: &MetalBuffer<u32>,
        sb: &MetalBuffer<u32>,
        head_weights: &MetalBuffer<F16>,
        out: &MetalBuffer<F16>,
        m: usize,
        n: usize,
        k: usize,
        n_heads: usize,
        d_head: usize,
        mask_output_heads: bool,
    ) -> Result<(), HephaestusError> {
        Q8Kernel::matmul_head_masked_into(
            dev,
            a,
            q,
            sb,
            head_weights,
            out,
            m,
            n,
            k,
            n_heads,
            d_head,
            mask_output_heads,
        )
    }

    fn lm_head_matmul_into(
        dev: &MetalDevice,
        a: &MetalBuffer<F16>,
        q: &MetalBuffer<u32>,
        sb: &MetalBuffer<u32>,
        out: &MetalBuffer<F16>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), HephaestusError> {
        Q8Kernel::matmul_into(dev, a, q, sb, out, m, n, k)
    }

    fn gate_up_swiglu_into(
        dev: &MetalDevice,
        a: &MetalBuffer<F16>,
        gate_q: &MetalBuffer<u32>,
        gate_sb: &MetalBuffer<u32>,
        up_q: &MetalBuffer<u32>,
        up_sb: &MetalBuffer<u32>,
        out: &MetalBuffer<F16>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), HephaestusError> {
        Q4Kernel::gate_up_swiglu_into(dev, a, gate_q, gate_sb, up_q, up_sb, out, m, n, k)
    }

    fn moe_gate_up_swiglu_indexed_into(
        dev: &MetalDevice,
        a: &MetalBuffer<F16>,
        expert_indices: &MetalBuffer<u32>,
        gate_q: &MetalBuffer<u32>,
        gate_sb: &MetalBuffer<u32>,
        up_q: &MetalBuffer<u32>,
        up_sb: &MetalBuffer<u32>,
        out: &MetalBuffer<F16>,
        m: usize,
        num_experts: usize,
        top_k: usize,
        n: usize,
        k: usize,
    ) -> Result<(), HephaestusError> {
        Q4Kernel::moe_gate_up_swiglu_indexed_into(
            dev,
            a,
            expert_indices,
            gate_q,
            gate_sb,
            up_q,
            up_sb,
            out,
            m,
            num_experts,
            top_k,
            n,
            k,
        )
    }

    fn moe_down_reduce_indexed_into(
        dev: &MetalDevice,
        mlp_in: &MetalBuffer<F16>,
        expert_indices: &MetalBuffer<u32>,
        expert_weights: &MetalBuffer<f32>,
        down_q: &MetalBuffer<u32>,
        down_sb: &MetalBuffer<u32>,
        out: &MetalBuffer<F16>,
        m: usize,
        num_experts: usize,
        top_k: usize,
        n: usize,
        k: usize,
        accumulate: bool,
    ) -> Result<(), HephaestusError> {
        Q8Kernel::moe_down_reduce_indexed_into(
            dev,
            mlp_in,
            expert_indices,
            expert_weights,
            down_q,
            down_sb,
            out,
            m,
            num_experts,
            top_k,
            n,
            k,
            accumulate,
        )
    }

    fn matmul_head_masked_into(
        dev: &MetalDevice,
        a: &MetalBuffer<F16>,
        q: &MetalBuffer<u32>,
        sb: &MetalBuffer<u32>,
        head_weights: &MetalBuffer<F16>,
        out: &MetalBuffer<F16>,
        m: usize,
        n: usize,
        k: usize,
        n_heads: usize,
        d_head: usize,
        mask_output_heads: bool,
    ) -> Result<(), HephaestusError> {
        Q4Kernel::matmul_head_masked_into(
            dev,
            a,
            q,
            sb,
            head_weights,
            out,
            m,
            n,
            k,
            n_heads,
            d_head,
            mask_output_heads,
        )
    }
}

/// Memory footprint and compression statistics for a quantized fused Metal model.
#[derive(Debug, Clone, Copy)]
pub struct Q4WeightStats {
    /// Total number of scalar weights stored in quantized linear projections.
    pub linear_weight_count: u64,
    /// Equivalent `F16` byte size of all linear weights (`2.0` bytes/weight).
    pub linear_f16_bytes: u64,
    /// Packed quantized byte size (`q_weights` + `scales_biases`).
    pub linear_q4_bytes: u64,
    /// Device bytes for `F16` non-linear tensors (`embed_tokens`, RMSNorm weights, RoPE tables).
    pub non_linear_f16_bytes: u64,
    /// Total resident weight bytes on Metal (`linear_q4_bytes + non_linear_f16_bytes`).
    pub total_device_bytes: u64,
    /// Effective bits per quantized linear weight (`4.50` for `Q4`, `8.50` for `Q8`).
    pub bits_per_linear_weight: f64,
    /// Linear weight compression ratio vs `F16` (`linear_f16_bytes / linear_q4_bytes`).
    pub linear_compression_ratio: f64,
}

/// Runtime allocation, caching, and effective bandwidth telemetry collected
/// during a fused quantized Metal generation run.
#[derive(Debug, Clone, Copy)]
pub struct Q4DecodeTelemetry {
    /// Static weight packing and compression statistics.
    pub weights: Q4WeightStats,
    /// Bind-group cache hits accumulated during the entire decode loop.
    pub decode_bind_group_hits: u64,
    /// Bind-group cache misses accumulated during the entire decode loop.
    pub decode_bind_group_misses: u64,
    /// Bind-group cache evictions accumulated during the entire decode loop.
    pub decode_bind_group_evictions: u64,
    /// Bind-group cache hits during steady-state decode steps (after step 1).
    pub steady_bind_group_hits: u64,
    /// Bind-group cache misses during steady-state decode steps (after step 1).
    pub steady_bind_group_misses: u64,
    /// Slab-pool hits during the decode loop (`0` means zero temporary pool traffic).
    pub decode_storage_pool_hits: u64,
    /// Slab-pool misses (fresh Metal buffer allocations) during the decode loop.
    pub decode_storage_pool_misses: u64,
    /// Slab-pool evictions during the decode loop.
    pub decode_storage_pool_evictions: u64,
    /// Number of forward passes executed during incremental decode.
    pub decode_steps: usize,
    /// Effective quantized linear-weight memory bandwidth during decode (GB/s).
    pub effective_weight_gb_per_sec: f64,
}

/// Single-stream Q4/Q8 generation output plus packing/cache/bandwidth telemetry.
#[derive(Debug, Clone)]
pub struct Q4GenerationOutput {
    /// Generated tokens and prefill/decode timings.
    pub generation: GenerationOutput,
    /// Packing, allocation, caching, and bandwidth telemetry.
    pub telemetry: Q4DecodeTelemetry,
}

/// Speculative Q4/Q8 generation output plus packing/cache/bandwidth telemetry.
#[derive(Debug, Clone)]
pub struct Q4SpeculativeOutput {
    /// Speculative decoding tokens, acceptance stats, and timings.
    pub speculative: SpeculativeGenerationOutput,
    /// Packing, allocation, caching, and bandwidth telemetry.
    pub telemetry: Q4DecodeTelemetry,
}

/// Lockstep batched Q4/Q8 generation output across `B` concurrent sequences (`1..=32`).
#[derive(Debug, Clone)]
pub struct Q4BatchedOutput {
    /// Generated token IDs for each sequence in the batch.
    pub sequences: Vec<Vec<usize>>,
    /// Wall-clock batched prefill duration (including first-token selection) in milliseconds.
    pub prefill_ms: f64,
    /// Total incremental decode tokens generated across all `B` sequences.
    pub total_decode_tokens: usize,
    /// Wall-clock batched decode duration in milliseconds.
    pub decode_ms: f64,
    /// Aggregate decode throughput across all `B` sequences (`total_decode_tokens / decode_s`).
    pub aggregate_tok_per_sec: f64,
    /// Mean per-sequence decode latency in milliseconds per step.
    pub step_ms: f64,
    /// Packing, allocation, caching, and bandwidth telemetry.
    pub telemetry: Q4DecodeTelemetry,
}
