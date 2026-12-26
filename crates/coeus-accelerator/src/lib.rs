//! Generic Coeus integration for Hephaestus device providers.
//!
//! This crate owns storage, transfer, layout validation, and Coeus dispatch
//! orchestration once. Vendor crates implement [`HephaestusProvider`] plus the
//! operation-specific [`ReductionProvider`], [`AttentionProvider`], and
//! [`AttentionBackend`] seams; they do not copy consumer-side request assembly.
#![deny(missing_docs)]

mod attention;
mod backend;
mod cat;
mod convolution;
mod cross_entropy;
mod cross_product;
#[cfg(test)]
mod dispatch_tests;
mod elementwise;
mod embedding;
mod error;
mod fused_reduction;
mod fusion;
mod layout;
mod llm_ops;
mod matmul;
mod pooling;
mod random_init;
mod reduction;
mod rotate_half;
mod seam;
mod staggered;
mod stateful_update;
mod storage;
mod unfold_fold;
mod window;

pub use attention::{AttentionBackend, AttentionProvider};
pub use backend::{HephaestusBackend, HephaestusProvider};
pub use cat::{cat, CatProvider};
pub use convolution::{
    regular_backward as convolution_backward, regular_forward as convolution_forward,
    transposed_backward as convolution_transposed_backward,
    transposed_forward as convolution_transposed_forward, ConvolutionBackend,
    ConvolutionBackwardDispatch, ConvolutionForwardDispatch, ConvolutionProvider,
};
pub use cross_entropy::{
    prepare_candidate, prepare_targets as prepare_cross_entropy_targets, CrossEntropyBackend,
    CrossEntropyProvider,
};
pub use cross_product::{
    cross_host_fallback, cross_product, CrossProductProvider, HostCrossProductOps,
};
pub use elementwise::{
    parameterized_unary, ActivationUnaryOperations, ArithmeticUnaryOperations,
    BinaryComparisonDispatch, BinaryElementwiseDispatch, ElementwiseProvider,
    ParameterizedElementwiseProvider, ScalarPowerDispatch, ScalarPowerProvider,
    UnaryElementwiseDispatch,
};
pub use embedding::{
    embedding_gather, embedding_gather_unchecked, embedding_scatter_add,
    embedding_scatter_add_unchecked, EmbeddingProvider,
};
pub use error::HephaestusBackendError;
pub use eunomia::Pod;
pub use fused_reduction::fused_selector;
pub use fusion::{dispatch_fused, dispatch_fused_reduce, FusionBackend};
pub use llm_ops::{
    argmax_last_dim_u32, flash_decode as fused_flash_decode,
    flash_decode_multi_query as fused_flash_decode_multi_query,
    flash_decode_paged as fused_flash_decode_paged,
    flash_decode_paged_two_tier as fused_flash_decode_paged_two_tier,
    flash_decode_two_tier as fused_flash_decode_two_tier,
    invert_unit_lower_tri as fused_invert_unit_lower_tri,
    q4_gate_up_swiglu as fused_q4_gate_up_swiglu, q4_matmul as fused_q4_matmul,
    q8_gate_up_swiglu as fused_q8_gate_up_swiglu, q8_matmul as fused_q8_matmul,
    quest_select_blocks as fused_quest_select_blocks,
    quest_select_blocks_into as fused_quest_select_blocks_into, rms_norm as fused_rms_norm,
    rms_norm_offset as fused_rms_norm_offset, rms_norm_residual as fused_rms_norm_residual,
    rope as fused_rope, swiglu as fused_swiglu, ArgReduceProvider, FlashDecodeProvider,
    LinearAttentionProvider, QuantizedMatmulProvider, RmsNormProvider, RotaryEmbeddingProvider,
    SwiGluProvider,
};
pub use matmul::{batched_matmul, matmul, MatmulBackend, MatmulProvider};
pub use pooling::{pooling_backward, pooling_forward, PoolingBackend, PoolingProvider};
pub use random_init::{normal as random_normal, uniform as random_uniform, RandomInitProvider};
pub use reduction::{
    AxisReductionDispatch, RankedOperand, ReductionProvider, ScanDispatch, ScanOperation,
};
pub use rotate_half::{rotate_half, RotateHalfProvider};
pub use seam::HephaestusSeamBackend;
pub use staggered::{
    staggered_divergence, staggered_gradient, PreparedStaggeredPair, StaggeredBackend,
    StaggeredProvider,
};
pub use stateful_update::{StatefulUpdateBackend, StatefulUpdateProvider};
pub use storage::{
    buffer_pool_stats, drain_buffer_pool, drain_buffer_pool_for, reset_buffer_pool_stats,
    AllocationId, BufferPoolStats, HephaestusStorage,
};
pub use unfold_fold::{
    unfold_fold_fold, unfold_fold_unfold, UnfoldFoldBackend, UnfoldFoldProvider,
};
pub use window::WindowConfiguration;
