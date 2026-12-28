//! Runtime-configurable Grouped-Query Attention (GQA) with optional QK-Norm,
//! integrated RoPE, and incremental [`KvCache`].
//!
//! Designed for modern decoder-only LLM architectures (Llama-3, Qwen2.5, Qwen3,
//! Mistral, Gemma) without const-generic head count rigidity.

mod dispatch;
mod kernels;
mod kv_cache;
mod layer;
#[cfg(test)]
mod tests;

pub(crate) use dispatch::slice_window_kv_dim1;
pub use dispatch::{
    build_block_bidirectional_attention_mask, build_head_tiered_attention_mask,
    SdpAttentionDispatch,
};
pub use kv_cache::{KvCache, KvPair, KV_BLOCK_SIZE};
pub use layer::GroupedQueryAttention;

use coeus_core::FloatElement;

/// Compute the log-length attention temperature scale factor (YaRN / LongRoPE /
/// Scalable-Softmax style) for long-context attention stabilization.
///
/// Returns `1.0` when `alpha <= 0.0`, `alpha` is non-finite, `base_ctx == 0`,
/// or `kv_len <= base_ctx`. Otherwise returns
/// `1.0 + alpha * (kv_len as f64 / base_ctx as f64).ln()` clamped to finite positive values.
#[must_use]
pub fn log_length_attention_scale(kv_len: usize, base_ctx: usize, alpha: f64) -> f64 {
    if !alpha.is_finite() || alpha <= 0.0 || base_ctx == 0 || kv_len <= base_ctx {
        return 1.0;
    }
    let ratio =
        <f64 as FloatElement>::from_count(kv_len) / <f64 as FloatElement>::from_count(base_ctx);
    let scale = 1.0 + alpha * ratio.ln();
    if scale.is_finite() && scale > 0.0 {
        scale
    } else {
        1.0
    }
}
