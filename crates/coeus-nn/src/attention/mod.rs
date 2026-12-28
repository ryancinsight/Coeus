// ── Attention module root ──

/// Grouped-query attention layer and incremental KV cache.
pub mod gqa;
/// True O(N) linear-time sequence mixing layers (GLA, GatedDeltaNet).
pub mod linear;
/// Attention mask types (causal, null).
pub mod mask;
/// Multi-head attention layer.
pub mod mha;
/// Stability-focused Mixture of Heads (MoH) attention.
pub mod moh;
/// Scaled dot-product attention layer.
pub mod sdp;
/// Blocked KV-cache policies, Quest block summaries, and sparse selection helpers.
pub mod sparse;
mod validation;

// Re-export from coeus_autograd (the single authoritative source)
pub use coeus_autograd::{AttentionMask, CausalMask, NullMask};
pub use gqa::{
    build_block_bidirectional_attention_mask, build_head_tiered_attention_mask,
    log_length_attention_scale, GroupedQueryAttention, KvCache, SdpAttentionDispatch,
    KV_BLOCK_SIZE,
};
pub use linear::{GatedDeltaNet, GatedLinearAttention, RecurrentState, LINEAR_ATTN_CHUNK_SIZE};
pub use mha::{multi_head_attention_cross, MhaProjectionParams, MultiHeadAttention};
pub use moh::{
    sparse_shared_kv_single_token_decode, sparse_shared_kv_single_token_decode_tiered,
    MixtureOfHeadsAttention, MixtureOfHeadsConfig, MohHeadDecision, MohHeadGate, MohOutput,
};
pub use sdp::ScaledDotProductAttention;
pub use sparse::{
    quest_upper_bound_dot, score_blocks_quest_host, score_blocks_quest_stacked_host,
    select_top_k_blocks, BlockSummary, KvBlock, KvCachePolicy, SinkRopeMode,
};
