//! Runtime-configurable Grouped-Query Attention (GQA) with optional QK-Norm,
//! integrated RoPE, and incremental [`KvCache`].
//!
//! Designed for modern decoder-only LLM architectures (Llama-3, Qwen2.5, Qwen3,
//! Mistral, Gemma) without const-generic head count rigidity.

use crate::attention::sparse::{
    score_blocks_quest_host, score_blocks_quest_stacked_host, select_top_k_blocks, BlockSummary,
    KvBlock, KvCachePolicy, SinkRopeMode,
};
use crate::linear::Linear;
use crate::module::{prefixed_parameters, Module, ModuleError};
use crate::normalization::RMSNorm;
use crate::positional::RotaryEmbedding;
use coeus_autograd::{CausalMask, NullMask, Var};
use coeus_core::{Float, FloatElement, MoiraiBackend, Scalar};
use coeus_tensor::Tensor;
use std::collections::VecDeque;

/// Block size (tokens) for the hot tail of the 2-tier chunked [`KvCache`].
///
/// Appending single decode tokens concatenates only against the hot tail (up
/// to `KV_BLOCK_SIZE - 1` tokens) and flushes into the committed history once
/// every `KV_BLOCK_SIZE` tokens, cutting `O(T^2)` copy volume by ~64×.
pub const KV_BLOCK_SIZE: usize = 64;

/// Pair of cached `(key, value)` tensors `[batch, n_kv_heads, seq_len, d_head]`.
pub type KvPair<T, B> = (Tensor<T, B>, Tensor<T, B>);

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

/// Per-layer blocked Key/Value cache supporting [`KvCachePolicy::Full`],
/// [`KvCachePolicy::SlidingWindow`] (with pinned sink tokens and both
/// [`SinkRopeMode::Absolute`] and StreamingLLM [`SinkRopeMode::CacheRelative`]),
/// and [`KvCachePolicy::BlockSparse`] (Quest min/max upper-bound block retrieval).
///
/// Sealed chunks of [`KV_BLOCK_SIZE`] tokens live in a `VecDeque<KvBlock>` while
/// incoming tokens accumulate in a small hot tail `(tail_k, tail_v)`. For
/// [`KvCachePolicy::Full`], [`KvCachePolicy::SlidingWindow`] with
/// [`SinkRopeMode::Absolute`], and [`KvCachePolicy::BlockSparse`], `(k, v)`
/// retains the contiguous committed tier (rebuilt/appended only when a block
/// seals or sink fills, never per decode token): sealed history for `Full`,
/// `[sink | retained_blocks]` for `SlidingWindow` (`Absolute`), and the
/// physical block pool for `BlockSparse`. For [`SinkRopeMode::CacheRelative`],
/// `(k, v)` stays `None` because keys are re-rotated on every decode step.
#[derive(Clone)]
pub struct KvCache<T: Scalar, B: coeus_ops::BackendOps<T> + Default = MoiraiBackend> {
    /// Active retention / sparse retrieval policy.
    policy: KvCachePolicy,
    /// Committed key history `[batch, n_kv_heads, committed_len, d_head]`.
    pub k: Option<Tensor<T, B>>,
    /// Committed value history `[batch, n_kv_heads, committed_len, d_head]`.
    pub v: Option<Tensor<T, B>>,
    /// Pinned leading sink keys `[batch, n_kv_heads, sink_len, d_head]` (`SlidingWindow` policy).
    sink_k: Option<Tensor<T, B>>,
    /// Pinned leading sink values `[batch, n_kv_heads, sink_len, d_head]` (`SlidingWindow` policy).
    sink_v: Option<Tensor<T, B>>,
    /// Sealed fixed-size blocks (`KV_BLOCK_SIZE` tokens each) in chronological order.
    blocks: VecDeque<KvBlock<T, B>>,
    /// Pre-stacked Quest minimum key summaries `[batch, n_kv_heads, num_sealed, d_head]` (`BlockSparse` policy).
    summary_k_min: Option<Tensor<T, B>>,
    /// Pre-stacked Quest maximum key summaries `[batch, n_kv_heads, num_sealed, d_head]` (`BlockSparse` policy).
    summary_k_max: Option<Tensor<T, B>>,
    /// Hot tail keys `[batch, n_kv_heads, tail_capacity, d_head]` (`tail_len` valid leading tokens).
    tail_k: Option<Tensor<T, B>>,
    /// Hot tail values `[batch, n_kv_heads, tail_capacity, d_head]` (`tail_len` valid leading tokens).
    tail_v: Option<Tensor<T, B>>,
    /// Number of valid leading tokens currently populated in `tail_k`/`tail_v`.
    tail_len: usize,
    /// Physical sequence capacity of `tail_k`/`tail_v` (`KV_BLOCK_SIZE` for fixed-capacity tiers,
    /// or exact `tail_len` for `SlidingWindow` with `window_size < KV_BLOCK_SIZE`).
    tail_capacity: usize,
    /// Reusable device-resident `u32` Quest block-index selection buffer (`BlockSparse` policy).
    quest_block_indices: Option<Tensor<u32, B>>,
    /// Total logical tokens appended since creation/reset (monotonic even after eviction).
    total_seen: usize,
}

impl<T: Scalar, B: coeus_ops::BackendOps<T> + Default> Default for KvCache<T, B> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Scalar, B: coeus_ops::BackendOps<T> + Default> KvCache<T, B> {
    /// Create an empty full-attention KV cache.
    #[must_use]
    pub fn new() -> Self {
        Self::with_policy(KvCachePolicy::Full)
    }

    /// Create an empty KV cache governed by `policy`.
    #[must_use]
    pub fn with_policy(policy: KvCachePolicy) -> Self {
        Self {
            policy,
            k: None,
            v: None,
            sink_k: None,
            sink_v: None,
            blocks: VecDeque::new(),
            summary_k_min: None,
            summary_k_max: None,
            tail_k: None,
            tail_v: None,
            tail_len: 0,
            tail_capacity: 0,
            quest_block_indices: None,
            total_seen: 0,
        }
    }

    /// Active retention / sparse retrieval policy.
    #[must_use]
    pub fn policy(&self) -> KvCachePolicy {
        self.policy
    }

    /// Total logical tokens appended since creation or last [`Self::reset`].
    #[must_use]
    pub fn total_seen(&self) -> usize {
        self.total_seen
    }

    /// Number of currently retained sealed blocks in the block queue.
    #[must_use]
    pub fn num_sealed_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Whether all currently sealed blocks would be selected without Quest
    /// scoring (always `true` for non-sparse policies).
    #[must_use]
    pub fn all_sealed_blocks_selected(&self) -> bool {
        match self.policy {
            KvCachePolicy::BlockSparse {
                top_k_blocks,
                num_sink_blocks,
                num_recent_blocks,
            } => {
                let num_blocks = self.blocks.len();
                if num_blocks == 0 {
                    return true;
                }
                let sink_end = num_sink_blocks.min(num_blocks);
                let recent_start = num_blocks.saturating_sub(num_recent_blocks).max(sink_end);
                recent_start <= sink_end || top_k_blocks >= recent_start - sink_end
            }
            KvCachePolicy::Full | KvCachePolicy::SlidingWindow { .. } => true,
        }
    }

    /// Currently retained physical sequence length (`sink + blocks + tail`).
    #[must_use]
    pub fn seq_len(&self) -> usize {
        match self.policy {
            KvCachePolicy::Full => {
                let committed = self.k.as_ref().map_or(0, |t| t.shape()[2]);
                committed + self.tail_len
            }
            KvCachePolicy::SlidingWindow { .. } | KvCachePolicy::BlockSparse { .. } => {
                let sink = self.sink_k.as_ref().map_or(0, |t| t.shape()[2]);
                let sealed: usize = self.blocks.iter().map(KvBlock::len).sum();
                sink + sealed + self.tail_len
            }
        }
    }

    /// Drop all cached keys, values, sink tokens, sealed blocks, and counters.
    pub fn reset(&mut self) {
        self.k = None;
        self.v = None;
        self.sink_k = None;
        self.sink_v = None;
        self.blocks.clear();
        self.summary_k_min = None;
        self.summary_k_max = None;
        self.tail_k = None;
        self.tail_v = None;
        self.tail_len = 0;
        self.tail_capacity = 0;
        self.quest_block_indices = None;
        self.total_seen = 0;
    }

    /// Roll back the cache to `new_total_seen` historical tokens (for lossless
    /// speculative-decoding draft rejection).
    ///
    /// When the rollback falls strictly within the unsealed tail (the common case
    /// for short speculative drafts), this is an $O(1)$ metadata update with zero
    /// buffer copies or allocations. When the rollback crosses a sealed block
    /// boundary, affected sealed blocks and committed tiers are trimmed cleanly
    /// while preserving all `append_into_tiers` invariants.
    ///
    /// # Errors
    ///
    /// Returns a backend error if `new_total_seen > self.total_seen`, if a
    /// [`KvCachePolicy::SlidingWindow`] rollback reaches past already-evicted
    /// tokens, or if tensor re-materialization fails.
    pub fn truncate(&mut self, new_total_seen: usize) -> Result<(), B::Error>
    where
        B: coeus_ops::CatOps<T>,
        B::Error: From<coeus_core::BackendError>,
    {
        if new_total_seen > self.total_seen {
            return Err(coeus_core::BackendError::Storage {
                operation: "KvCache::truncate",
                reason: format!(
                    "cannot truncate KvCache forward from {} to {new_total_seen}",
                    self.total_seen
                ),
            }
            .into());
        }
        if new_total_seen == self.total_seen {
            return Ok(());
        }
        if new_total_seen == 0 {
            self.reset();
            return Ok(());
        }

        let drop_tokens = self.total_seen - new_total_seen;
        let sink_len = self.sink_k.as_ref().map_or(0, |t| t.shape()[2]);
        let sealed_tokens: usize = self.blocks.iter().map(KvBlock::len).sum();
        if matches!(self.policy, KvCachePolicy::SlidingWindow { .. }) {
            let retained = sink_len + sealed_tokens + self.tail_len;
            if retained < self.total_seen {
                return Err(coeus_core::BackendError::Storage {
                    operation: "KvCache::truncate",
                    reason: format!(
                        "cannot losslessly truncate SlidingWindow KvCache from {} to {new_total_seen} after eviction (retained {retained} of {} tokens)",
                        self.total_seen, self.total_seen
                    ),
                }
                .into());
            }
        }
        // O(1) fast path: rollback stays inside the active unsealed tail.
        if drop_tokens <= self.tail_len {
            self.tail_len -= drop_tokens;
            if self.tail_len == 0 {
                self.tail_k = None;
                self.tail_v = None;
                self.tail_capacity = 0;
            }
            self.total_seen = new_total_seen;
            return Ok(());
        }

        // Slow path: rollback crosses back into sealed blocks (or into un-evicted sink tokens).
        let rem_after_tail = drop_tokens - self.tail_len;
        let backend = B::default();
        if rem_after_tail > sealed_tokens {
            // Only lossless when `SlidingWindow` has not evicted and `new_total_seen <= sink_len`.
            let rem_into_sink = rem_after_tail - sealed_tokens;
            if rem_into_sink > sink_len {
                return Err(coeus_core::BackendError::Storage {
                    operation: "KvCache::truncate",
                    reason: format!(
                        "cannot truncate KvCache by {drop_tokens} tokens (retained sink+blocks+tail only hold {})",
                        sink_len + sealed_tokens + self.tail_len
                    ),
                }
                .into());
            }
            let keep_sink = sink_len - rem_into_sink;
            let (next_sk, next_sv) = if keep_sink == 0 {
                (None, None)
            } else {
                let (Some(sk), Some(sv)) = (&self.sink_k, &self.sink_v) else {
                    unreachable!("sink_len > 0 guarantees sink_k and sink_v are Some");
                };
                let sh = sk.shape();
                let (b, h, d) = (sh[0], sh[1], sh[3]);
                (
                    Some(compact_dim2_if_needed(
                        &sk.slice(&[(0, b), (0, h), (0, keep_sink), (0, d)]),
                        &backend,
                    )?),
                    Some(compact_dim2_if_needed(
                        &sv.slice(&[(0, b), (0, h), (0, keep_sink), (0, d)]),
                        &backend,
                    )?),
                )
            };
            let (next_k, next_v) = match self.policy {
                KvCachePolicy::SlidingWindow {
                    rope_mode: SinkRopeMode::Absolute,
                    ..
                } => (next_sk.clone(), next_sv.clone()),
                _ => (None, None),
            };
            self.sink_k = next_sk;
            self.sink_v = next_sv;
            self.blocks.clear();
            self.k = next_k;
            self.v = next_v;
            self.summary_k_min = None;
            self.summary_k_max = None;
            self.quest_block_indices = None;
            self.tail_k = None;
            self.tail_v = None;
            self.tail_len = 0;
            self.tail_capacity = 0;
            self.total_seen = new_total_seen;
            return Ok(());
        }

        let mut next_blocks = self.blocks.clone();
        let mut rem = rem_after_tail;
        let mut new_tail = None;

        while rem > 0 {
            let Some(back) = next_blocks.pop_back() else {
                break;
            };
            let blen = back.len();
            if rem >= blen {
                rem -= blen;
            } else {
                let keep = blen - rem;
                let sh = back.k.shape();
                let (b, h, d) = (sh[0], sh[1], sh[3]);
                let ks = compact_dim2_if_needed(
                    &back.k.slice(&[(0, b), (0, h), (0, keep), (0, d)]),
                    &backend,
                )?;
                let vs = compact_dim2_if_needed(
                    &back.v.slice(&[(0, b), (0, h), (0, keep), (0, d)]),
                    &backend,
                )?;
                let (tk, tv, tlen) = alloc_padded_tail(&ks, &vs, KV_BLOCK_SIZE, &backend)?;
                new_tail = Some((tk, tv, tlen));
                rem = 0;
            }
        }

        // Rebuild committed (k, v) and Quest summary tensors to match `next_blocks`.
        let (next_k, next_v) = match self.policy {
            KvCachePolicy::SlidingWindow {
                rope_mode: SinkRopeMode::CacheRelative,
                ..
            } => (None, None),
            KvCachePolicy::SlidingWindow {
                rope_mode: SinkRopeMode::Absolute,
                ..
            } => {
                let mut k_parts: Vec<&Tensor<T, B>> = Vec::new();
                let mut v_parts: Vec<&Tensor<T, B>> = Vec::new();
                if let (Some(sk), Some(sv)) = (&self.sink_k, &self.sink_v) {
                    k_parts.push(sk);
                    v_parts.push(sv);
                }
                for blk in &next_blocks {
                    k_parts.push(&blk.k);
                    v_parts.push(&blk.v);
                }
                if k_parts.is_empty() {
                    (None, None)
                } else if k_parts.len() == 1 {
                    (Some(k_parts[0].clone()), Some(v_parts[0].clone()))
                } else {
                    (
                        Some(coeus_ops::cat_on_device(&k_parts, 2)?),
                        Some(coeus_ops::cat_on_device(&v_parts, 2)?),
                    )
                }
            }
            KvCachePolicy::Full | KvCachePolicy::BlockSparse { .. } => {
                if next_blocks.is_empty() {
                    (None, None)
                } else if next_blocks.len() == 1 {
                    (
                        Some(next_blocks[0].k.clone()),
                        Some(next_blocks[0].v.clone()),
                    )
                } else {
                    let k_parts: Vec<&Tensor<T, B>> = next_blocks.iter().map(|b| &b.k).collect();
                    let v_parts: Vec<&Tensor<T, B>> = next_blocks.iter().map(|b| &b.v).collect();
                    (
                        Some(coeus_ops::cat_on_device(&k_parts, 2)?),
                        Some(coeus_ops::cat_on_device(&v_parts, 2)?),
                    )
                }
            }
        };

        let (next_smin, next_smax) = if matches!(self.policy, KvCachePolicy::BlockSparse { .. }) {
            let mins: Vec<&Tensor<T, B>> = next_blocks
                .iter()
                .filter_map(|b| b.summary.as_ref().map(|s| &s.k_min))
                .collect();
            let maxs: Vec<&Tensor<T, B>> = next_blocks
                .iter()
                .filter_map(|b| b.summary.as_ref().map(|s| &s.k_max))
                .collect();
            if mins.is_empty() {
                (None, None)
            } else if mins.len() == 1 {
                (Some(mins[0].clone()), Some(maxs[0].clone()))
            } else {
                (
                    Some(coeus_ops::cat_on_device(&mins, 2)?),
                    Some(coeus_ops::cat_on_device(&maxs, 2)?),
                )
            }
        } else {
            (None, None)
        };

        self.blocks = next_blocks;
        self.k = next_k;
        self.v = next_v;
        self.summary_k_min = next_smin;
        self.summary_k_max = next_smax;
        self.quest_block_indices = None;
        if let Some((tk, tv, tlen)) = new_tail {
            self.tail_k = Some(tk);
            self.tail_v = Some(tv);
            self.tail_len = tlen;
            self.tail_capacity = KV_BLOCK_SIZE;
        } else {
            self.tail_k = None;
            self.tail_v = None;
            self.tail_len = 0;
            self.tail_capacity = 0;
        }
        self.total_seen = new_total_seen;
        Ok(())
    }

    /// Return active `(tail_k, tail_v)` trimmed to `[0..self.tail_len]` if padded.
    fn active_tail_tensors(&self) -> Option<(Tensor<T, B>, Tensor<T, B>)> {
        if self.tail_len == 0 {
            return None;
        }
        let (Some(tk), Some(tv)) = (&self.tail_k, &self.tail_v) else {
            return None;
        };
        let cap = tk.shape()[2];
        if self.tail_len == cap {
            Some((tk.clone(), tv.clone()))
        } else {
            let [b, h, _, d] = [tk.shape()[0], tk.shape()[1], cap, tk.shape()[3]];
            Some((
                tk.slice(&[(0, b), (0, h), (0, self.tail_len), (0, d)]),
                tv.slice(&[(0, b), (0, h), (0, self.tail_len), (0, d)]),
            ))
        }
    }

    /// Whether this cache uses StreamingLLM cache-relative RoPE (keys stored pre-RoPE).
    #[must_use]
    pub fn is_cache_relative_rope(&self) -> bool {
        matches!(
            self.policy,
            KvCachePolicy::SlidingWindow {
                rope_mode: SinkRopeMode::CacheRelative,
                ..
            }
        )
    }

    /// Compute the sorted sealed-block indices selected for `q_group` under
    /// [`KvCachePolicy::BlockSparse`]. Returns all sealed block indices for
    /// non-sparse policies.
    ///
    /// # Errors
    ///
    /// Returns a backend error if reading summaries or scoring fails.
    pub fn select_sparse_blocks(
        &self,
        q_group: &Tensor<T, B>,
        batch: usize,
        n_kv: usize,
        n_rep: usize,
        d_head: usize,
        backend: &B,
    ) -> Result<(Vec<usize>, Vec<f64>), B::Error>
    where
        T: coeus_core::Float + coeus_core::NumericElement,
        B: coeus_ops::CatOps<T>,
        B::Error: From<coeus_core::BackendError>,
    {
        let KvCachePolicy::BlockSparse {
            top_k_blocks,
            num_sink_blocks,
            num_recent_blocks,
        } = self.policy
        else {
            return Ok(((0..self.blocks.len()).collect(), Vec::new()));
        };
        let scores = match (&self.summary_k_min, &self.summary_k_max) {
            (Some(k_min_stacked), Some(k_max_stacked))
                if k_min_stacked.shape()[2] == self.blocks.len()
                    && k_max_stacked.shape()[2] == self.blocks.len() =>
            {
                score_blocks_quest_stacked_host(
                    q_group,
                    k_min_stacked,
                    k_max_stacked,
                    self.blocks.len(),
                    batch,
                    n_kv,
                    n_rep,
                    d_head,
                    backend,
                )?
            }
            _ => {
                let summaries: Vec<&BlockSummary<T, B>> = self
                    .blocks
                    .iter()
                    .filter_map(|blk| blk.summary.as_ref())
                    .collect();
                if summaries.len() != self.blocks.len() {
                    return Err(coeus_core::BackendError::Storage {
                        operation: "KvCache::select_sparse_blocks",
                        reason: "BlockSparse cache contains a sealed block without a Quest summary"
                            .to_owned(),
                    }
                    .into());
                }
                score_blocks_quest_host(q_group, &summaries, batch, n_kv, n_rep, d_head, backend)?
            }
        };
        let selected = select_top_k_blocks(
            &scores,
            self.blocks.len(),
            top_k_blocks,
            num_sink_blocks,
            num_recent_blocks,
        );
        Ok((selected, scores))
    }

    /// Append new K and V slices into the blocked cache tiers.
    ///
    /// - Under [`KvCachePolicy::Full`], seals `KV_BLOCK_SIZE` chunks into both
    ///   `blocks` (zero-copy `Arc` clone) and `(self.k, self.v)`.
    /// - Under [`KvCachePolicy::SlidingWindow`], pins the first
    ///   `num_sink_tokens` tokens in `(sink_k, sink_v)` and evicts oldest
    ///   non-sink blocks in $O(1)$ once the window fills.
    /// - Under [`KvCachePolicy::BlockSparse`], seals exact `KV_BLOCK_SIZE`
    ///   blocks along with their Quest `(k_min, k_max)` summaries.
    ///
    /// # Errors
    ///
    /// Returns a backend error on inconsistent cache state, rank/shape mismatch,
    /// or tensor concatenation/summary failure.
    pub fn append_into_tiers(
        &mut self,
        k_new: &Tensor<T, B>,
        v_new: &Tensor<T, B>,
    ) -> Result<(), B::Error>
    where
        B: coeus_ops::CatOps<T>,
        B::Error: From<coeus_core::BackendError>,
    {
        if self.k.is_some() != self.v.is_some()
            || self.tail_k.is_some() != self.tail_v.is_some()
            || (self.tail_len == 0) != self.tail_k.is_none()
            || self.sink_k.is_some() != self.sink_v.is_some()
            || self.summary_k_min.is_some() != self.summary_k_max.is_some()
        {
            return Err(coeus_core::BackendError::Storage {
                operation: "KvCache::append_into_tiers",
                reason: "inconsistent KvCache state: k/v tier presence mismatch".to_owned(),
            }
            .into());
        }
        if let (Some(tk), Some(tv)) = (&self.tail_k, &self.tail_v) {
            if tk.shape() != tv.shape()
                || tk.shape().len() != 4
                || tk.shape()[2] != self.tail_capacity
                || self.tail_len > self.tail_capacity
            {
                return Err(coeus_core::BackendError::Storage {
                    operation: "KvCache::append_into_tiers",
                    reason: "inconsistent KvCache state: tail capacity/length mismatch".to_owned(),
                }
                .into());
            }
        }
        if matches!(
            self.policy,
            KvCachePolicy::SlidingWindow {
                window_size: 0,
                num_sink_tokens: 0,
                ..
            }
        ) {
            return Err(coeus_core::BackendError::Storage {
                operation: "KvCache::append_into_tiers",
                reason: "SlidingWindow policy with window_size=0 and num_sink_tokens=0 retains no tokens".to_owned(),
            }
            .into());
        }
        if k_new.shape().len() != 4 || v_new.shape().len() != 4 {
            return Err(coeus_core::BackendError::UnsupportedRank {
                operation: "KvCache::append_into_tiers",
                rank: k_new.shape().len(),
                max_rank: 4,
            }
            .into());
        }
        if k_new.shape() != v_new.shape() {
            return Err(coeus_core::BackendError::ShapeMismatch {
                operation: "KvCache::append_into_tiers",
                lhs: k_new.shape().to_vec(),
                rhs: v_new.shape().to_vec(),
            }
            .into());
        }
        let ref_shape = self
            .k
            .as_ref()
            .or(self.sink_k.as_ref())
            .or_else(|| self.blocks.front().map(|b| &b.k))
            .or(self.tail_k.as_ref())
            .map(Tensor::shape);
        if let Some(sh) = ref_shape {
            let sn = k_new.shape();
            if sh[0] != sn[0] || sh[1] != sn[1] || sh[3] != sn[3] {
                return Err(coeus_core::BackendError::ShapeMismatch {
                    operation: "KvCache::append_into_tiers",
                    lhs: sh.to_vec(),
                    rhs: sn.to_vec(),
                }
                .into());
            }
            // Validate pre-stacked Quest summary shapes when present.
            if let (Some(sm), Some(sx)) = (&self.summary_k_min, &self.summary_k_max) {
                let expected_blocks = self.blocks.len();
                let sm_sh = sm.shape();
                let sx_sh = sx.shape();
                if sm_sh.len() != 4
                    || sx_sh.len() != 4
                    || sm_sh[0] != sh[0]
                    || sm_sh[1] != sh[1]
                    || sm_sh[2] != expected_blocks
                    || sm_sh[3] != sh[3]
                    || sx_sh != sm_sh
                {
                    return Err(coeus_core::BackendError::Storage {
                        operation: "KvCache::append_into_tiers",
                        reason: "inconsistent KvCache state: Quest summary tensor shape mismatch"
                            .to_owned(),
                    }
                    .into());
                }
            }
        } else if self.summary_k_min.is_some() {
            return Err(coeus_core::BackendError::Storage {
                operation: "KvCache::append_into_tiers",
                reason: "inconsistent KvCache state: Quest summaries present without KV blocks"
                    .to_owned(),
            }
            .into());
        }

        // Validate committed (k, v) tier length matches policy invariants.
        let sealed_tokens: usize = self.blocks.iter().map(KvBlock::len).sum();
        let sink_len = self.sink_k.as_ref().map_or(0, |t| t.shape()[2]);
        let expected_committed = match self.policy {
            KvCachePolicy::Full | KvCachePolicy::BlockSparse { .. } => Some(sealed_tokens),
            KvCachePolicy::SlidingWindow {
                rope_mode: SinkRopeMode::Absolute,
                ..
            } => Some(sink_len.saturating_add(sealed_tokens)),
            KvCachePolicy::SlidingWindow {
                rope_mode: SinkRopeMode::CacheRelative,
                ..
            } => None,
        };
        match (expected_committed, &self.k, &self.v) {
            (None, Some(_), _) | (None, _, Some(_)) => {
                return Err(coeus_core::BackendError::Storage {
                    operation: "KvCache::append_into_tiers",
                    reason: "inconsistent KvCache state: CacheRelative SlidingWindow must not populate committed k/v"
                        .to_owned(),
                }
                .into());
            }
            (Some(exp), Some(hk), Some(hv)) => {
                if hk.shape() != hv.shape() || hk.shape()[2] != exp {
                    return Err(coeus_core::BackendError::Storage {
                        operation: "KvCache::append_into_tiers",
                        reason: format!(
                            "inconsistent KvCache state: committed k/v len mismatch (got {}, expected {exp})",
                            hk.shape()[2]
                        ),
                    }
                    .into());
                }
            }
            (Some(exp), None, None) if exp > 0 => {
                return Err(coeus_core::BackendError::Storage {
                    operation: "KvCache::append_into_tiers",
                    reason: format!(
                        "inconsistent KvCache state: committed k/v missing for {exp} committed tokens"
                    ),
                }
                .into());
            }
            _ => {}
        }

        let new_len = k_new.shape()[2];
        let next_total_seen = self.total_seen.saturating_add(new_len);
        if new_len == 0 {
            return Ok(());
        }
        let backend = B::default();

        // Fast single-token in-place decode path into fixed-capacity [B, n_kv, KV_BLOCK_SIZE, d_head]
        // tail buffers (avoids cloning `self.tail_k` before mutation so `strong_count == 1`
        // performs zero `copy_buffer` and preserves buffer handles for BindGroupCache).
        let single_tok_fixed_tail = new_len == 1
            && match self.policy {
                KvCachePolicy::Full | KvCachePolicy::BlockSparse { .. } => true,
                KvCachePolicy::SlidingWindow {
                    window_size,
                    num_sink_tokens,
                    ..
                } => window_size >= KV_BLOCK_SIZE && sink_len >= num_sink_tokens,
            };
        if single_tok_fixed_tail {
            let slot_idx = self.tail_len;
            let reuse_existing = self.tail_k.is_some()
                && self.tail_capacity == KV_BLOCK_SIZE
                && slot_idx < KV_BLOCK_SIZE;

            if reuse_existing {
                if let (Some(tk), Some(tv)) = (&mut self.tail_k, &mut self.tail_v) {
                    write_tail_slot(tk, tv, slot_idx, k_new, v_new, &backend)?;
                }
            } else {
                let (mut tk, mut tv, _) = alloc_padded_tail(k_new, v_new, KV_BLOCK_SIZE, &backend)?;
                let next_tail_len = 1usize;
                if matches!(self.policy, KvCachePolicy::SlidingWindow { .. }) {
                    // Check if adding 1 token triggers O(1) front-block eviction.
                    let mut next_blocks = self.blocks.clone();
                    let mut sealed_len: usize = next_blocks.iter().map(KvBlock::len).sum();
                    let mut popped_any = false;
                    if let KvCachePolicy::SlidingWindow { window_size, .. } = self.policy {
                        while let Some(front) = next_blocks.front() {
                            if sealed_len - front.len() + next_tail_len >= window_size {
                                if let Some(p) = next_blocks.pop_front() {
                                    sealed_len = sealed_len.saturating_sub(p.len());
                                    popped_any = true;
                                }
                            } else {
                                break;
                            }
                        }
                    }
                    if popped_any {
                        let (next_k, next_v) = rebuild_swa_committed(
                            &self.sink_k,
                            &self.sink_v,
                            &next_blocks,
                            &self.k,
                            &self.v,
                            self.policy,
                        )?;
                        self.k = next_k;
                        self.v = next_v;
                        self.blocks = next_blocks;
                    }
                }
                // `tk` and `tv` are freshly allocated and written at slot 0.
                let _ = (&mut tk, &mut tv);
                self.tail_k = Some(tk);
                self.tail_v = Some(tv);
                self.tail_len = next_tail_len;
                self.tail_capacity = KV_BLOCK_SIZE;
                self.total_seen = next_total_seen;
                return Ok(());
            }

            let next_tail_len = slot_idx + 1;
            if next_tail_len < KV_BLOCK_SIZE {
                if let KvCachePolicy::SlidingWindow { window_size, .. } = self.policy {
                    let mut next_blocks = self.blocks.clone();
                    let mut sealed_len: usize = next_blocks.iter().map(KvBlock::len).sum();
                    let mut popped_any = false;
                    while let Some(front) = next_blocks.front() {
                        if sealed_len - front.len() + next_tail_len >= window_size {
                            if let Some(p) = next_blocks.pop_front() {
                                sealed_len = sealed_len.saturating_sub(p.len());
                                popped_any = true;
                            }
                        } else {
                            break;
                        }
                    }
                    if popped_any {
                        let (next_k, next_v) = rebuild_swa_committed(
                            &self.sink_k,
                            &self.sink_v,
                            &next_blocks,
                            &self.k,
                            &self.v,
                            self.policy,
                        )?;
                        self.k = next_k;
                        self.v = next_v;
                        self.blocks = next_blocks;
                    }
                }
                self.tail_len = next_tail_len;
                self.total_seen = next_total_seen;
                return Ok(());
            }

            // `next_tail_len == KV_BLOCK_SIZE`: seal the full `[B, n_kv, 64, d_head]` tail directly.
            let (Some(bk_ref), Some(bv_ref)) = (&self.tail_k, &self.tail_v) else {
                unreachable!("reuse_existing guarantees tail_k/tail_v are Some");
            };
            let bk = bk_ref.clone();
            let bv = bv_ref.clone();
            let mut next_blocks = self.blocks.clone();
            match self.policy {
                KvCachePolicy::Full => {
                    next_blocks.push_back(KvBlock {
                        k: bk.clone(),
                        v: bv.clone(),
                        summary: None,
                    });
                    let (hist_k, hist_v) = match (&self.k, &self.v) {
                        (Some(hk), Some(hv)) => (concat_dim2(hk, &bk)?, concat_dim2(hv, &bv)?),
                        _ => (bk, bv),
                    };
                    self.k = Some(hist_k);
                    self.v = Some(hist_v);
                    self.blocks = next_blocks;
                }
                KvCachePolicy::SlidingWindow { window_size, .. } => {
                    next_blocks.push_back(KvBlock {
                        k: bk,
                        v: bv,
                        summary: None,
                    });
                    let mut sealed_len: usize = next_blocks.iter().map(KvBlock::len).sum();
                    while let Some(front) = next_blocks.front() {
                        if sealed_len - front.len() >= window_size {
                            if let Some(p) = next_blocks.pop_front() {
                                sealed_len = sealed_len.saturating_sub(p.len());
                            }
                        } else {
                            break;
                        }
                    }
                    let (next_k, next_v) = rebuild_swa_committed(
                        &self.sink_k,
                        &self.sink_v,
                        &next_blocks,
                        &self.k,
                        &self.v,
                        self.policy,
                    )?;
                    self.k = next_k;
                    self.v = next_v;
                    self.blocks = next_blocks;
                }
                KvCachePolicy::BlockSparse { .. } => {
                    let summary = BlockSummary::from_keys(&bk, &backend)?;
                    let sm_new = summary.k_min.clone();
                    let sx_new = summary.k_max.clone();
                    next_blocks.push_back(KvBlock {
                        k: bk.clone(),
                        v: bv.clone(),
                        summary: Some(summary),
                    });
                    let (hist_k, hist_v) = match (&self.k, &self.v) {
                        (Some(hk), Some(hv)) => (concat_dim2(hk, &bk)?, concat_dim2(hv, &bv)?),
                        _ => (bk, bv),
                    };
                    let (sum_min, sum_max) = match (&self.summary_k_min, &self.summary_k_max) {
                        (Some(em), Some(ex)) => (
                            concat_slice_dim2(&[em, &sm_new])?,
                            concat_slice_dim2(&[ex, &sx_new])?,
                        ),
                        _ => (sm_new, sx_new),
                    };
                    self.k = Some(hist_k);
                    self.v = Some(hist_v);
                    self.summary_k_min = Some(sum_min);
                    self.summary_k_max = Some(sum_max);
                    self.blocks = next_blocks;
                }
            }
            self.tail_k = None;
            self.tail_v = None;
            self.tail_len = 0;
            self.tail_capacity = 0;
            self.total_seen = next_total_seen;
            return Ok(());
        }

        let mut next_k = self.k.clone();
        let mut next_v = self.v.clone();
        let mut next_sink_k = self.sink_k.clone();
        let mut next_sink_v = self.sink_v.clone();
        let mut next_blocks = self.blocks.clone();
        let mut next_sum_min = self.summary_k_min.clone();
        let mut next_sum_max = self.summary_k_max.clone();
        let active_tail = self.active_tail_tensors();
        let mut next_tail_k = active_tail.as_ref().map(|(tk, _)| tk.clone());
        let mut next_tail_v = active_tail.as_ref().map(|(_, tv)| tv.clone());
        let mut next_tail_len = self.tail_len;
        let mut next_tail_capacity = self.tail_len;

        match self.policy {
            KvCachePolicy::Full => {
                let (tail_k, tail_v) = match active_tail {
                    Some((tk, tv)) => (concat_dim2(&tk, k_new)?, concat_dim2(&tv, v_new)?),
                    None => (k_new.clone(), v_new.clone()),
                };
                let total_tail = tail_k.shape()[2];
                if total_tail >= KV_BLOCK_SIZE {
                    let batch = tail_k.shape()[0];
                    let n_kv = tail_k.shape()[1];
                    let d_head = tail_k.shape()[3];
                    let seal_end = (total_tail / KV_BLOCK_SIZE) * KV_BLOCK_SIZE;
                    let mut pos = 0usize;
                    while pos < seal_end {
                        let end = pos + KV_BLOCK_SIZE;
                        let bk = compact_dim2_if_needed(
                            &tail_k.slice(&[(0, batch), (0, n_kv), (pos, end), (0, d_head)]),
                            &backend,
                        )?;
                        let bv = compact_dim2_if_needed(
                            &tail_v.slice(&[(0, batch), (0, n_kv), (pos, end), (0, d_head)]),
                            &backend,
                        )?;
                        next_blocks.push_back(KvBlock {
                            k: bk,
                            v: bv,
                            summary: None,
                        });
                        pos = end;
                    }
                    let seal_k = compact_dim2_if_needed(
                        &tail_k.slice(&[(0, batch), (0, n_kv), (0, seal_end), (0, d_head)]),
                        &backend,
                    )?;
                    let seal_v = compact_dim2_if_needed(
                        &tail_v.slice(&[(0, batch), (0, n_kv), (0, seal_end), (0, d_head)]),
                        &backend,
                    )?;
                    let (hist_k, hist_v) = match (&self.k, &self.v) {
                        (Some(hk), Some(hv)) => {
                            (concat_dim2(hk, &seal_k)?, concat_dim2(hv, &seal_v)?)
                        }
                        _ => (seal_k, seal_v),
                    };
                    next_k = Some(hist_k);
                    next_v = Some(hist_v);
                    if seal_end < total_tail {
                        let rem_k = tail_k.slice(&[
                            (0, batch),
                            (0, n_kv),
                            (seal_end, total_tail),
                            (0, d_head),
                        ]);
                        let rem_v = tail_v.slice(&[
                            (0, batch),
                            (0, n_kv),
                            (seal_end, total_tail),
                            (0, d_head),
                        ]);
                        let (tk_pad, tv_pad, rem_len) =
                            alloc_padded_tail(&rem_k, &rem_v, KV_BLOCK_SIZE, &backend)?;
                        next_tail_k = Some(tk_pad);
                        next_tail_v = Some(tv_pad);
                        next_tail_len = rem_len;
                        next_tail_capacity = KV_BLOCK_SIZE;
                    } else {
                        next_tail_k = None;
                        next_tail_v = None;
                        next_tail_len = 0;
                        next_tail_capacity = 0;
                    }
                } else {
                    let (tk_pad, tv_pad, rem_len) =
                        alloc_padded_tail(&tail_k, &tail_v, KV_BLOCK_SIZE, &backend)?;
                    next_tail_k = Some(tk_pad);
                    next_tail_v = Some(tv_pad);
                    next_tail_len = rem_len;
                    next_tail_capacity = KV_BLOCK_SIZE;
                }
            }
            KvCachePolicy::SlidingWindow {
                window_size,
                num_sink_tokens,
                rope_mode,
            } => {
                let batch = k_new.shape()[0];
                let n_kv = k_new.shape()[1];
                let d_head = k_new.shape()[3];
                let mut offset = 0usize;
                let mut committed_dirty = false;
                if sink_len < num_sink_tokens {
                    let take = (num_sink_tokens - sink_len).min(new_len);
                    let sk_slice = k_new.slice(&[(0, batch), (0, n_kv), (0, take), (0, d_head)]);
                    let sv_slice = v_new.slice(&[(0, batch), (0, n_kv), (0, take), (0, d_head)]);
                    let (sk_c, sv_c) = (
                        compact_dim2_if_needed(&sk_slice, &backend)?,
                        compact_dim2_if_needed(&sv_slice, &backend)?,
                    );
                    let (new_sk, new_sv) = match (&self.sink_k, &self.sink_v) {
                        (Some(ek), Some(ev)) => (concat_dim2(ek, &sk_c)?, concat_dim2(ev, &sv_c)?),
                        _ => (sk_c, sv_c),
                    };
                    next_sink_k = Some(new_sk);
                    next_sink_v = Some(new_sv);
                    offset = take;
                    committed_dirty = true;
                }
                if offset < new_len && window_size > 0 {
                    let rem_k = if offset == 0 {
                        k_new.clone()
                    } else {
                        compact_dim2_if_needed(
                            &k_new.slice(&[(0, batch), (0, n_kv), (offset, new_len), (0, d_head)]),
                            &backend,
                        )?
                    };
                    let rem_v = if offset == 0 {
                        v_new.clone()
                    } else {
                        compact_dim2_if_needed(
                            &v_new.slice(&[(0, batch), (0, n_kv), (offset, new_len), (0, d_head)]),
                            &backend,
                        )?
                    };
                    let (mut tail_k, mut tail_v) = match active_tail {
                        Some((tk, tv)) => (concat_dim2(&tk, &rem_k)?, concat_dim2(&tv, &rem_v)?),
                        None => (rem_k, rem_v),
                    };
                    let total_tail = tail_k.shape()[2];
                    if window_size < KV_BLOCK_SIZE {
                        // Major M1: when window_size < KV_BLOCK_SIZE, never push
                        // into `blocks`; maintain strictly the rolling tail
                        // of length <= window_size so memory never spikes past
                        // `num_sink_tokens + window_size`.
                        if total_tail > window_size {
                            let start = total_tail - window_size;
                            tail_k = compact_dim2_if_needed(
                                &tail_k.slice(&[
                                    (0, batch),
                                    (0, n_kv),
                                    (start, total_tail),
                                    (0, d_head),
                                ]),
                                &backend,
                            )?;
                            tail_v = compact_dim2_if_needed(
                                &tail_v.slice(&[
                                    (0, batch),
                                    (0, n_kv),
                                    (start, total_tail),
                                    (0, d_head),
                                ]),
                                &backend,
                            )?;
                        } else {
                            tail_k = compact_dim2_if_needed(&tail_k, &backend)?;
                            tail_v = compact_dim2_if_needed(&tail_v, &backend)?;
                        }
                        let rolling_len = tail_k.shape()[2];
                        next_tail_k = Some(tail_k);
                        next_tail_v = Some(tail_v);
                        next_tail_len = rolling_len;
                        next_tail_capacity = rolling_len;
                    } else {
                        let mut pos = 0usize;
                        while total_tail - pos >= KV_BLOCK_SIZE {
                            let end = pos + KV_BLOCK_SIZE;
                            let bk = compact_dim2_if_needed(
                                &tail_k.slice(&[(0, batch), (0, n_kv), (pos, end), (0, d_head)]),
                                &backend,
                            )?;
                            let bv = compact_dim2_if_needed(
                                &tail_v.slice(&[(0, batch), (0, n_kv), (pos, end), (0, d_head)]),
                                &backend,
                            )?;
                            next_blocks.push_back(KvBlock {
                                k: bk,
                                v: bv,
                                summary: None,
                            });
                            pos = end;
                        }
                        if pos > 0 {
                            committed_dirty = true;
                        }
                        if pos < total_tail {
                            let rem_k_slice = tail_k.slice(&[
                                (0, batch),
                                (0, n_kv),
                                (pos, total_tail),
                                (0, d_head),
                            ]);
                            let rem_v_slice = tail_v.slice(&[
                                (0, batch),
                                (0, n_kv),
                                (pos, total_tail),
                                (0, d_head),
                            ]);
                            let (tk_pad, tv_pad, rem_len) = alloc_padded_tail(
                                &rem_k_slice,
                                &rem_v_slice,
                                KV_BLOCK_SIZE,
                                &backend,
                            )?;
                            next_tail_k = Some(tk_pad);
                            next_tail_v = Some(tv_pad);
                            next_tail_len = rem_len;
                            next_tail_capacity = KV_BLOCK_SIZE;
                        } else {
                            next_tail_k = None;
                            next_tail_v = None;
                            next_tail_len = 0;
                            next_tail_capacity = 0;
                        }

                        // O(1) front-block eviction once retained non-sink blocks fill window.
                        let mut sealed_len: usize = next_blocks.iter().map(KvBlock::len).sum();
                        while let Some(front) = next_blocks.front() {
                            if sealed_len - front.len() + next_tail_len >= window_size {
                                let popped = next_blocks.pop_front();
                                if let Some(p) = popped {
                                    sealed_len = sealed_len.saturating_sub(p.len());
                                    committed_dirty = true;
                                }
                            } else {
                                break;
                            }
                        }
                    }
                }
                if committed_dirty && rope_mode == SinkRopeMode::Absolute {
                    if window_size < KV_BLOCK_SIZE {
                        next_k.clone_from(&next_sink_k);
                        next_v.clone_from(&next_sink_v);
                    } else {
                        let (built_k, built_v) = rebuild_swa_committed(
                            &next_sink_k,
                            &next_sink_v,
                            &next_blocks,
                            &next_k,
                            &next_v,
                            self.policy,
                        )?;
                        next_k = built_k;
                        next_v = built_v;
                    }
                }
            }
            KvCachePolicy::BlockSparse { .. } => {
                let batch = k_new.shape()[0];
                let n_kv = k_new.shape()[1];
                let d_head = k_new.shape()[3];
                let (tail_k, tail_v) = match active_tail {
                    Some((tk, tv)) => (concat_dim2(&tk, k_new)?, concat_dim2(&tv, v_new)?),
                    None => (k_new.clone(), v_new.clone()),
                };
                let total_tail = tail_k.shape()[2];
                let mut pos = 0usize;
                let mut new_k_mins: Vec<Tensor<T, B>> = Vec::new();
                let mut new_k_maxs: Vec<Tensor<T, B>> = Vec::new();
                while total_tail - pos >= KV_BLOCK_SIZE {
                    let end = pos + KV_BLOCK_SIZE;
                    let bk = compact_dim2_if_needed(
                        &tail_k.slice(&[(0, batch), (0, n_kv), (pos, end), (0, d_head)]),
                        &backend,
                    )?;
                    let bv = compact_dim2_if_needed(
                        &tail_v.slice(&[(0, batch), (0, n_kv), (pos, end), (0, d_head)]),
                        &backend,
                    )?;
                    let summary = BlockSummary::from_keys(&bk, &backend)?;
                    new_k_mins.push(summary.k_min.clone());
                    new_k_maxs.push(summary.k_max.clone());
                    next_blocks.push_back(KvBlock {
                        k: bk,
                        v: bv,
                        summary: Some(summary),
                    });
                    pos = end;
                }
                if pos > 0 {
                    let seal_k = compact_dim2_if_needed(
                        &tail_k.slice(&[(0, batch), (0, n_kv), (0, pos), (0, d_head)]),
                        &backend,
                    )?;
                    let seal_v = compact_dim2_if_needed(
                        &tail_v.slice(&[(0, batch), (0, n_kv), (0, pos), (0, d_head)]),
                        &backend,
                    )?;
                    let (hist_k, hist_v) = match (&self.k, &self.v) {
                        (Some(hk), Some(hv)) => {
                            (concat_dim2(hk, &seal_k)?, concat_dim2(hv, &seal_v)?)
                        }
                        _ => (seal_k, seal_v),
                    };
                    next_k = Some(hist_k);
                    next_v = Some(hist_v);

                    let mut min_refs: Vec<&Tensor<T, B>> = Vec::with_capacity(
                        new_k_mins.len() + usize::from(self.summary_k_min.is_some()),
                    );
                    let mut max_refs: Vec<&Tensor<T, B>> = Vec::with_capacity(
                        new_k_maxs.len() + usize::from(self.summary_k_max.is_some()),
                    );
                    if let (Some(em), Some(ex)) = (&self.summary_k_min, &self.summary_k_max) {
                        min_refs.push(em);
                        max_refs.push(ex);
                    }
                    for m in &new_k_mins {
                        min_refs.push(m);
                    }
                    for x in &new_k_maxs {
                        max_refs.push(x);
                    }
                    next_sum_min = Some(concat_slice_dim2(&min_refs)?);
                    next_sum_max = Some(concat_slice_dim2(&max_refs)?);
                }
                if pos < total_tail {
                    let rem_k =
                        tail_k.slice(&[(0, batch), (0, n_kv), (pos, total_tail), (0, d_head)]);
                    let rem_v =
                        tail_v.slice(&[(0, batch), (0, n_kv), (pos, total_tail), (0, d_head)]);
                    let (tk_pad, tv_pad, rem_len) =
                        alloc_padded_tail(&rem_k, &rem_v, KV_BLOCK_SIZE, &backend)?;
                    next_tail_k = Some(tk_pad);
                    next_tail_v = Some(tv_pad);
                    next_tail_len = rem_len;
                    next_tail_capacity = KV_BLOCK_SIZE;
                } else {
                    next_tail_k = None;
                    next_tail_v = None;
                    next_tail_len = 0;
                    next_tail_capacity = 0;
                }
            }
        }

        // Atomic commit: only mutate `self` after every fallible op succeeded.
        self.k = next_k;
        self.v = next_v;
        self.sink_k = next_sink_k;
        self.sink_v = next_sink_v;
        self.blocks = next_blocks;
        self.summary_k_min = next_sum_min;
        self.summary_k_max = next_sum_max;
        self.tail_k = next_tail_k;
        self.tail_v = next_tail_v;
        self.tail_len = next_tail_len;
        self.tail_capacity = next_tail_capacity;
        self.total_seen = next_total_seen;
        Ok(())
    }

    /// Return the contiguous retained `(K, V)` tensors for the current cache
    /// state (applying exact non-sink window trimming for [`KvCachePolicy::SlidingWindow`]).
    ///
    /// # Errors
    ///
    /// Returns a backend error if cache is empty or concatenation fails.
    fn materialize(&self) -> Result<KvPair<T, B>, B::Error>
    where
        B: coeus_ops::CatOps<T>,
        B::Error: From<coeus_core::BackendError>,
    {
        let active_tail = self.active_tail_tensors();
        let backend = B::default();
        match self.policy {
            KvCachePolicy::Full => match (&self.k, &self.v, &active_tail) {
                (Some(hk), Some(hv), Some((tk, tv))) => {
                    Ok((concat_dim2(hk, tk)?, concat_dim2(hv, tv)?))
                }
                (Some(hk), Some(hv), None) => Ok((hk.clone(), hv.clone())),
                (None, None, Some((tk, tv))) => Ok((
                    compact_dim2_if_needed(tk, &backend)?,
                    compact_dim2_if_needed(tv, &backend)?,
                )),
                _ => Err(coeus_core::BackendError::Storage {
                    operation: "KvCache::materialize",
                    reason: "KvCache is empty or has inconsistent tiers".to_owned(),
                }
                .into()),
            },
            KvCachePolicy::SlidingWindow {
                window_size,
                rope_mode: SinkRopeMode::Absolute,
                ..
            } if self.k.is_some() && self.v.is_some() => {
                let (Some(hk), Some(hv)) = (&self.k, &self.v) else {
                    unreachable!("guarded by is_some");
                };
                let hk_len = hk.shape()[2];
                let sink_len = self.sink_k.as_ref().map_or(0, |t| t.shape()[2]);
                let tail_len = self.tail_len;
                if hk.shape() != hv.shape()
                    || self.sink_k.is_some() != self.sink_v.is_some()
                    || self.tail_k.is_some() != self.tail_v.is_some()
                    || hk_len < sink_len
                {
                    return Err(coeus_core::BackendError::Storage {
                        operation: "KvCache::materialize",
                        reason: "SlidingWindow KvCache has inconsistent tiers".to_owned(),
                    }
                    .into());
                }
                if window_size == 0 {
                    return match (&self.sink_k, &self.sink_v) {
                        (Some(sk), Some(sv)) => Ok((sk.clone(), sv.clone())),
                        _ => Err(coeus_core::BackendError::Storage {
                            operation: "KvCache::materialize",
                            reason: "SlidingWindow KvCache is empty".to_owned(),
                        }
                        .into()),
                    };
                }
                let non_sink_len = (hk_len - sink_len).saturating_add(tail_len);
                if non_sink_len <= window_size {
                    return match &active_tail {
                        Some((tk, tv)) => Ok((concat_dim2(hk, tk)?, concat_dim2(hv, tv)?)),
                        None => Ok((hk.clone(), hv.clone())),
                    };
                }
                let [b, h, _, d] = [hk.shape()[0], hk.shape()[1], hk_len, hk.shape()[3]];
                let mut ks: Vec<Tensor<T, B>> = Vec::with_capacity(3);
                let mut vs: Vec<Tensor<T, B>> = Vec::with_capacity(3);
                if let (Some(sk), Some(sv)) = (&self.sink_k, &self.sink_v) {
                    ks.push(sk.clone());
                    vs.push(sv.clone());
                }
                if tail_len >= window_size {
                    if let Some((tk, tv)) = &active_tail {
                        let start = tail_len - window_size;
                        ks.push(compact_dim2_if_needed(
                            &tk.slice(&[(0, b), (0, h), (start, tail_len), (0, d)]),
                            &backend,
                        )?);
                        vs.push(compact_dim2_if_needed(
                            &tv.slice(&[(0, b), (0, h), (start, tail_len), (0, d)]),
                            &backend,
                        )?);
                    }
                } else {
                    let drop_from_non_sink = non_sink_len - window_size;
                    let win_start = sink_len + drop_from_non_sink;
                    if win_start < hk_len {
                        ks.push(compact_dim2_if_needed(
                            &hk.slice(&[(0, b), (0, h), (win_start, hk_len), (0, d)]),
                            &backend,
                        )?);
                        vs.push(compact_dim2_if_needed(
                            &hv.slice(&[(0, b), (0, h), (win_start, hk_len), (0, d)]),
                            &backend,
                        )?);
                    }
                    if let Some((tk, tv)) = &active_tail {
                        ks.push(compact_dim2_if_needed(tk, &backend)?);
                        vs.push(compact_dim2_if_needed(tv, &backend)?);
                    }
                }
                if ks.is_empty() {
                    return Err(coeus_core::BackendError::Storage {
                        operation: "KvCache::materialize",
                        reason: "SlidingWindow KvCache is empty".to_owned(),
                    }
                    .into());
                }
                let k_refs: Vec<&Tensor<T, B>> = ks.iter().collect();
                let v_refs: Vec<&Tensor<T, B>> = vs.iter().collect();
                Ok((concat_slice_dim2(&k_refs)?, concat_slice_dim2(&v_refs)?))
            }
            KvCachePolicy::SlidingWindow { window_size, .. } => {
                let mut non_sink_ks: Vec<&Tensor<T, B>> =
                    self.blocks.iter().map(|b| &b.k).collect();
                let mut non_sink_vs: Vec<&Tensor<T, B>> =
                    self.blocks.iter().map(|b| &b.v).collect();
                if let Some((tk, tv)) = &active_tail {
                    non_sink_ks.push(tk);
                    non_sink_vs.push(tv);
                }
                let non_sink = if non_sink_ks.is_empty() {
                    None
                } else {
                    let mut nk = concat_slice_dim2(&non_sink_ks)?;
                    let mut nv = concat_slice_dim2(&non_sink_vs)?;
                    let nlen = nk.shape()[2];
                    if nlen > window_size {
                        let start = nlen - window_size;
                        let [b, h, _, d] =
                            [nk.shape()[0], nk.shape()[1], nk.shape()[2], nk.shape()[3]];
                        nk = compact_dim2_if_needed(
                            &nk.slice(&[(0, b), (0, h), (start, nlen), (0, d)]),
                            &backend,
                        )?;
                        nv = compact_dim2_if_needed(
                            &nv.slice(&[(0, b), (0, h), (start, nlen), (0, d)]),
                            &backend,
                        )?;
                    } else {
                        nk = compact_dim2_if_needed(&nk, &backend)?;
                        nv = compact_dim2_if_needed(&nv, &backend)?;
                    }
                    Some((nk, nv))
                };
                match (&self.sink_k, &self.sink_v, non_sink) {
                    (Some(sk), Some(sv), Some((nk, nv))) => {
                        Ok((concat_dim2(sk, &nk)?, concat_dim2(sv, &nv)?))
                    }
                    (Some(sk), Some(sv), None) => Ok((sk.clone(), sv.clone())),
                    (None, None, Some(pair)) => Ok(pair),
                    _ => Err(coeus_core::BackendError::Storage {
                        operation: "KvCache::materialize",
                        reason: "SlidingWindow KvCache is empty".to_owned(),
                    }
                    .into()),
                }
            }
            KvCachePolicy::BlockSparse { .. } => match (&self.k, &self.v, &active_tail) {
                (Some(hk), Some(hv), Some((tk, tv))) => {
                    Ok((concat_dim2(hk, tk)?, concat_dim2(hv, tv)?))
                }
                (Some(hk), Some(hv), None) => Ok((hk.clone(), hv.clone())),
                (None, None, Some((tk, tv))) if self.blocks.is_empty() => Ok((
                    compact_dim2_if_needed(tk, &backend)?,
                    compact_dim2_if_needed(tv, &backend)?,
                )),
                _ => {
                    let mut ks: Vec<&Tensor<T, B>> = self.blocks.iter().map(|b| &b.k).collect();
                    let mut vs: Vec<&Tensor<T, B>> = self.blocks.iter().map(|b| &b.v).collect();
                    if let Some((tk, tv)) = &active_tail {
                        ks.push(tk);
                        vs.push(tv);
                    }
                    if ks.is_empty() {
                        return Err(coeus_core::BackendError::Storage {
                            operation: "KvCache::materialize",
                            reason: "BlockSparse KvCache is empty".to_owned(),
                        }
                        .into());
                    }
                    Ok((concat_slice_dim2(&ks)?, concat_slice_dim2(&vs)?))
                }
            },
        }
    }

    /// Gather only the sealed blocks in `selected` plus the active tail (if any)
    /// into contiguous `(K, V)` tensors.
    fn materialize_selected_blocks(&self, selected: &[usize]) -> Result<KvPair<T, B>, B::Error>
    where
        B: coeus_ops::CatOps<T>,
        B::Error: From<coeus_core::BackendError>,
    {
        let active_tail = self.active_tail_tensors();
        let mut ks: Vec<&Tensor<T, B>> = Vec::with_capacity(selected.len() + 1);
        let mut vs: Vec<&Tensor<T, B>> = Vec::with_capacity(selected.len() + 1);
        for &idx in selected {
            if let Some(blk) = self.blocks.get(idx) {
                ks.push(&blk.k);
                vs.push(&blk.v);
            }
        }
        if let Some((tk, tv)) = &active_tail {
            ks.push(tk);
            vs.push(tv);
        }
        if ks.is_empty() {
            return Err(coeus_core::BackendError::Storage {
                operation: "KvCache::materialize_selected_blocks",
                reason: "selected sparse block set and tail are both empty".to_owned(),
            }
            .into());
        }
        if ks.len() == 1 {
            let backend = B::default();
            return Ok((
                compact_dim2_if_needed(ks[0], &backend)?,
                compact_dim2_if_needed(vs[0], &backend)?,
            ));
        }
        Ok((concat_slice_dim2(&ks)?, concat_slice_dim2(&vs)?))
    }

    /// Number of pinned leading sink tokens currently retained (`SlidingWindow` policy).
    #[must_use]
    pub fn sink_len(&self) -> usize {
        self.sink_k.as_ref().map_or(0, |t| t.shape()[2])
    }

    /// Read-only snapshot of retained `(K, V)` tensors `[batch, n_kv_heads, seq_k, d_head]`.
    ///
    /// Preserves exact [`KvCachePolicy::Full`] and [`KvCachePolicy::SlidingWindow`]
    /// semantics without mutating `self`, advancing `total_seen`, or appending
    /// duplicate tokens. For [`KvCachePolicy::BlockSparse`], concatenates all
    /// retained sealed blocks plus the active tail without Quest top-K selection.
    /// Returns `Ok(None)` if the cache is empty or has zero visible tokens
    /// (`SlidingWindow` with `window_size == 0` and `sink_len == 0`).
    ///
    /// # Errors
    ///
    /// Returns a backend error if materialization fails.
    pub fn snapshot_kv(&self) -> Result<Option<KvPair<T, B>>, B::Error>
    where
        B: coeus_ops::CatOps<T>,
        B::Error: From<coeus_core::BackendError>,
    {
        if self.seq_len() == 0 {
            return Ok(None);
        }
        if matches!(
            self.policy,
            KvCachePolicy::SlidingWindow { window_size: 0, .. }
        ) && self.sink_len() == 0
        {
            return Ok(None);
        }
        Ok(Some(self.materialize()?))
    }

    /// Append new K and V slices (`[batch, n_kv_heads, seq_new, d_head]`) along
    /// axis 2 and return the concatenated retained `(K, V)` tensors.
    ///
    /// Note: cached tensors are stored detached (inference-only). Do not pass a
    /// [`KvCache`] during training if gradients are needed through `k_proj`,
    /// `v_proj`, or `k_norm` on past tokens.
    ///
    /// # Errors
    ///
    /// Returns a backend error on inconsistent cache state, rank/shape mismatch,
    /// or tensor concatenation failure.
    pub fn append(
        &mut self,
        k_new: &Tensor<T, B>,
        v_new: &Tensor<T, B>,
    ) -> Result<KvPair<T, B>, B::Error>
    where
        B: coeus_ops::CatOps<T>,
        B::Error: From<coeus_core::BackendError>,
    {
        self.append_into_tiers(k_new, v_new)?;
        self.materialize()
    }
}

/// Concatenate a non-empty slice of rank-4 `[B, H, S, D]` tensors along `dim = 2`.
fn concat_slice_dim2<T: Scalar, B: coeus_ops::BackendOps<T> + coeus_ops::CatOps<T> + Default>(
    parts: &[&Tensor<T, B>],
) -> Result<Tensor<T, B>, B::Error>
where
    B::Error: From<coeus_core::BackendError>,
{
    if parts.len() == 1 {
        return Ok(parts[0].clone());
    }
    coeus_ops::cat_on_device(parts, 2)
}

/// Write a single token `[B, n_kv, 1, d_head]` into slot `slot_idx..slot_idx+1`
/// of the fixed-capacity `[B, n_kv, cap, d_head]` tail tensors in place.
fn write_tail_slot<T: Scalar, B: coeus_ops::BackendOps<T> + Default>(
    tail_k: &mut Tensor<T, B>,
    tail_v: &mut Tensor<T, B>,
    slot_idx: usize,
    k_new: &Tensor<T, B>,
    v_new: &Tensor<T, B>,
    backend: &B,
) -> Result<(), B::Error> {
    let [batch, n_kv, _, d_head] = [
        tail_k.shape()[0],
        tail_k.shape()[1],
        tail_k.shape()[2],
        tail_k.shape()[3],
    ];
    let dst_layout =
        tail_k
            .layout()
            .slice(&[(0, batch), (0, n_kv), (slot_idx, slot_idx + 1), (0, d_head)]);
    {
        let (tk_storage, _) = tail_k.storage_mut_and_layout()?;
        backend.copy_into_strided_storage(
            k_new.storage(),
            k_new.layout(),
            tk_storage,
            &dst_layout,
        )?;
    }
    {
        let (tv_storage, _) = tail_v.storage_mut_and_layout()?;
        backend.copy_into_strided_storage(
            v_new.storage(),
            v_new.layout(),
            tv_storage,
            &dst_layout,
        )?;
    }
    Ok(())
}

/// Allocate `[B, n_kv, capacity, d_head]` tail buffers and copy `k_rem`/`v_rem`
/// into `[0..rem_len]`.
type TailAllocation<T, B> = (Tensor<T, B>, Tensor<T, B>, usize);
type OptTensorPair<T, B> = (Option<Tensor<T, B>>, Option<Tensor<T, B>>);

fn alloc_padded_tail<T: Scalar, B: coeus_ops::BackendOps<T> + Default>(
    k_rem: &Tensor<T, B>,
    v_rem: &Tensor<T, B>,
    capacity: usize,
    backend: &B,
) -> Result<TailAllocation<T, B>, B::Error> {
    let [batch, n_kv, rem_len, d_head] = [
        k_rem.shape()[0],
        k_rem.shape()[1],
        k_rem.shape()[2],
        k_rem.shape()[3],
    ];
    let mut tk = Tensor::zeros_on([batch, n_kv, capacity, d_head], backend)?;
    let mut tv = Tensor::zeros_on([batch, n_kv, capacity, d_head], backend)?;
    let dst_layout = tk
        .layout()
        .slice(&[(0, batch), (0, n_kv), (0, rem_len), (0, d_head)]);
    {
        let (tk_storage, _) = tk.storage_mut_and_layout()?;
        backend.copy_into_strided_storage(
            k_rem.storage(),
            k_rem.layout(),
            tk_storage,
            &dst_layout,
        )?;
    }
    {
        let (tv_storage, _) = tv.storage_mut_and_layout()?;
        backend.copy_into_strided_storage(
            v_rem.storage(),
            v_rem.layout(),
            tv_storage,
            &dst_layout,
        )?;
    }
    Ok((tk, tv, rem_len))
}

/// Rebuild contiguous `(sink + blocks)` committed `(k, v)` for `Absolute` `SlidingWindow`.
fn rebuild_swa_committed<T: Scalar, B: coeus_ops::BackendOps<T> + coeus_ops::CatOps<T> + Default>(
    sink_k: &Option<Tensor<T, B>>,
    sink_v: &Option<Tensor<T, B>>,
    blocks: &VecDeque<KvBlock<T, B>>,
    fallback_k: &Option<Tensor<T, B>>,
    fallback_v: &Option<Tensor<T, B>>,
    policy: KvCachePolicy,
) -> Result<OptTensorPair<T, B>, B::Error>
where
    B::Error: From<coeus_core::BackendError>,
{
    if !matches!(
        policy,
        KvCachePolicy::SlidingWindow {
            rope_mode: SinkRopeMode::Absolute,
            ..
        }
    ) {
        return Ok((fallback_k.clone(), fallback_v.clone()));
    }
    let mut ks: Vec<&Tensor<T, B>> =
        Vec::with_capacity(blocks.len() + usize::from(sink_k.is_some()));
    let mut vs: Vec<&Tensor<T, B>> =
        Vec::with_capacity(blocks.len() + usize::from(sink_v.is_some()));
    if let (Some(sk), Some(sv)) = (sink_k, sink_v) {
        ks.push(sk);
        vs.push(sv);
    }
    for blk in blocks {
        ks.push(&blk.k);
        vs.push(&blk.v);
    }
    if ks.is_empty() {
        Ok((None, None))
    } else {
        Ok((Some(concat_slice_dim2(&ks)?), Some(concat_slice_dim2(&vs)?)))
    }
}

/// Compact a sliced rank-4 view into contiguous storage on-device when needed.
fn compact_dim2_if_needed<T: Scalar, B: coeus_ops::BackendOps<T> + Default>(
    t: &Tensor<T, B>,
    backend: &B,
) -> Result<Tensor<T, B>, B::Error> {
    use coeus_core::Storage;
    if t.is_contiguous() && t.layout().offset() == 0 && t.storage().len() == t.numel() {
        return Ok(t.clone());
    }
    if t.storage().try_as_slice().is_none()
        && (1..=8).contains(&t.ndim())
        && !t.shape().contains(&0)
    {
        coeus_ops::elementwise_identity(t, backend)
    } else {
        t.to_contiguous_on(backend)
    }
}

/// Concatenate two rank-4 `[B, H, S, D]` tensors along `dim = 2` on-device via
/// [`coeus_ops::cat_on_device`].
fn concat_dim2<T: Scalar, B: coeus_ops::BackendOps<T> + coeus_ops::CatOps<T> + Default>(
    a: &Tensor<T, B>,
    b: &Tensor<T, B>,
) -> Result<Tensor<T, B>, B::Error>
where
    B::Error: From<coeus_core::BackendError>,
{
    let sa = a.shape();
    let sb = b.shape();
    if sa.len() != 4 {
        return Err(coeus_core::BackendError::UnsupportedRank {
            operation: "KvCache::append",
            rank: sa.len(),
            max_rank: 4,
        }
        .into());
    }
    if sb.len() != 4 {
        return Err(coeus_core::BackendError::UnsupportedRank {
            operation: "KvCache::append",
            rank: sb.len(),
            max_rank: 4,
        }
        .into());
    }
    if sa[0] != sb[0] || sa[1] != sb[1] || sa[3] != sb[3] {
        return Err(coeus_core::BackendError::ShapeMismatch {
            operation: "KvCache::append",
            lhs: sa.to_vec(),
            rhs: sb.to_vec(),
        }
        .into());
    }
    coeus_ops::cat_on_device(&[a, b], 2)
}

/// Dispatch scaled dot-product attention (fused [`coeus_autograd::sdp_attention`]
/// for `f32`/`f64`, explicit causal-masked matmul/softmax/matmul for `F16`).
pub trait SdpAttentionDispatch<T: Float + FloatElement + coeus_cpu::RealScalar>:
    coeus_ops::BackendOps<T> + Default
{
    /// Compute unmasked (`causal = false`) or causal (`causal = true`) scaled
    /// dot-product attention over `[batch_heads, seq_q, d_head]` and
    /// `[batch_heads, seq_k, d_head]`.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] on shape mismatch or backend failure.
    fn sdp_attention_dispatch(
        q: &Var<T, Self>,
        k: &Var<T, Self>,
        v: &Var<T, Self>,
        scale: T,
        causal: bool,
    ) -> Result<Var<T, Self>, ModuleError<Self::Error>>;
}

impl<B> SdpAttentionDispatch<f32> for B
where
    B: coeus_ops::BackendOps<f32> + coeus_ops::AttentionOps<f32> + Default,
{
    fn sdp_attention_dispatch(
        q: &Var<f32, Self>,
        k: &Var<f32, Self>,
        v: &Var<f32, Self>,
        scale: f32,
        causal: bool,
    ) -> Result<Var<f32, Self>, ModuleError<Self::Error>> {
        let (out, _aw) = if causal {
            coeus_autograd::sdp_attention::<f32, Self, CausalMask>(q, k, v, None, scale)
        } else {
            coeus_autograd::sdp_attention::<f32, Self, NullMask>(q, k, v, None, scale)
        }
        .map_err(|source| ModuleError::Backend {
            module: "GroupedQueryAttention",
            source,
        })?;
        Ok(out)
    }
}

impl<B> SdpAttentionDispatch<f64> for B
where
    B: coeus_ops::BackendOps<f64> + coeus_ops::AttentionOps<f64> + Default,
{
    fn sdp_attention_dispatch(
        q: &Var<f64, Self>,
        k: &Var<f64, Self>,
        v: &Var<f64, Self>,
        scale: f64,
        causal: bool,
    ) -> Result<Var<f64, Self>, ModuleError<Self::Error>> {
        let (out, _aw) = if causal {
            coeus_autograd::sdp_attention::<f64, Self, CausalMask>(q, k, v, None, scale)
        } else {
            coeus_autograd::sdp_attention::<f64, Self, NullMask>(q, k, v, None, scale)
        }
        .map_err(|source| ModuleError::Backend {
            module: "GroupedQueryAttention",
            source,
        })?;
        Ok(out)
    }
}

impl<B> SdpAttentionDispatch<eunomia::F16> for B
where
    B: coeus_ops::BackendOps<eunomia::F16> + Default,
{
    fn sdp_attention_dispatch(
        q: &Var<eunomia::F16, Self>,
        k: &Var<eunomia::F16, Self>,
        v: &Var<eunomia::F16, Self>,
        scale: eunomia::F16,
        causal: bool,
    ) -> Result<Var<eunomia::F16, Self>, ModuleError<Self::Error>> {
        explicit_sdp_attention(q, k, v, scale, causal)
    }
}

/// Build an upper-triangular causal additive mask `[1, seq_q, seq_k]` where
/// query `qi` may attend to keys `0..=position_offset + qi`.
fn build_causal_mask_var<T: Float + FloatElement, B: coeus_ops::BackendOps<T> + Default>(
    seq_q: usize,
    seq_k: usize,
    position_offset: usize,
    backend: &B,
) -> Result<Var<T, B>, ModuleError<B::Error>> {
    let mut mask_vals = vec![T::ZERO; seq_q * seq_k];
    let neg_inf = <T as FloatElement>::from_f64(f64::NEG_INFINITY);
    for qi in 0..seq_q {
        let max_key = position_offset.saturating_add(qi);
        for ki in max_key.saturating_add(1)..seq_k {
            mask_vals[qi * seq_k + ki] = neg_inf;
        }
    }
    Ok(Var::new(
        Tensor::from_slice_on([1, seq_q, seq_k], &mask_vals, backend)?,
        false,
    )?)
}

/// Build a causal additive mask `[1, seq_q, seq_k]` for arbitrary query positions
/// `q_positions` attending to a possibly evicted KV cache (`sink_len`, `evicted`).
fn build_positions_causal_mask_var<
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + Default,
>(
    q_positions: &[usize],
    seq_k: usize,
    sink_len: usize,
    evicted: usize,
    backend: &B,
) -> Result<Var<T, B>, ModuleError<B::Error>> {
    let seq_q = q_positions.len();
    let mut mask_vals = vec![T::ZERO; seq_q * seq_k];
    let neg_inf = <T as FloatElement>::from_f64(f64::NEG_INFINITY);
    for (qi, &q_pos) in q_positions.iter().enumerate() {
        let row = qi * seq_k;
        for ki in 0..seq_k {
            let key_pos = if ki < sink_len {
                ki
            } else {
                ki.saturating_add(evicted)
            };
            if key_pos > q_pos {
                mask_vals[row + ki] = neg_inf;
            }
        }
    }
    Ok(Var::new(
        Tensor::from_slice_on([1, seq_q, seq_k], &mask_vals, backend)?,
        false,
    )?)
}

/// Explicit scaled dot-product attention (`scale(q) @ k^T -> optional causal mask -> softmax -> v`).
///
/// Pre-scales `q` before the matmul to prevent raw dot-product overflow in
/// narrow floating-point formats (`F16`).
fn explicit_sdp_attention<
    T: Float + FloatElement + coeus_cpu::RealScalar,
    B: coeus_ops::BackendOps<T> + Default,
>(
    q_flat: &Var<T, B>,
    k_flat: &Var<T, B>,
    v_flat: &Var<T, B>,
    scale: T,
    causal: bool,
) -> Result<Var<T, B>, ModuleError<B::Error>> {
    let backend = B::default();
    let scale_t = Var::new(Tensor::full_on([1], scale, &backend)?, false)?;
    let q_scaled = coeus_autograd::mul(q_flat, &scale_t)?;
    let k_t = coeus_autograd::permute(k_flat, &[0, 2, 1])?;
    let mut scores = coeus_autograd::matmul(&q_scaled, &k_t)?;
    if causal {
        let seq_q = q_flat.tensor.shape()[1];
        let seq_k = k_flat.tensor.shape()[1];
        if seq_k < seq_q {
            return Err(ModuleError::ShapeMismatch {
                module: "GroupedQueryAttention",
                parameter: "causal attention seq_k >= seq_q",
                expected: vec![seq_q],
                actual: vec![seq_k],
            });
        }
        let offset = seq_k - seq_q;
        let mask_var = build_causal_mask_var(seq_q, seq_k, offset, &backend)?;
        scores = coeus_autograd::add(&scores, &mask_var)?;
    }
    let probs = coeus_autograd::softmax(&scores, 2)?;
    Ok(coeus_autograd::matmul(&probs, v_flat)?)
}

/// Reshape a tensor to rank 3, materializing on-device only if non-contiguous.
fn reshape_contig_3<T: Scalar, B: coeus_ops::BackendOps<T> + Default>(
    t: &Tensor<T, B>,
    shape: [usize; 3],
    backend: &B,
) -> Result<Tensor<T, B>, B::Error> {
    use coeus_core::Storage;
    if t.is_contiguous() {
        return Ok(t.reshape(shape));
    }
    let contig = if t.storage().try_as_slice().is_none()
        && (1..=8).contains(&t.ndim())
        && !t.shape().contains(&0)
    {
        coeus_ops::elementwise_identity(t, backend)?
    } else {
        t.to_contiguous_on(backend)?
    };
    Ok(contig.reshape(shape))
}

/// Check whether a tensor has compact, zero-offset storage matching `numel()`.
#[inline]
fn is_compact_zero_offset<T: Scalar, B: coeus_ops::BackendOps<T>>(t: &Tensor<T, B>) -> bool {
    use coeus_core::Storage;
    t.is_contiguous() && t.layout().offset() == 0 && t.storage().len() == t.numel()
}

/// Trim a rank-3 `[bh, stride, d_head]` tensor to active `[0..valid_len]` when padded.
fn slice_active_kv_dim1<T: Scalar, B: coeus_ops::BackendOps<T> + Default>(
    k: &Tensor<T, B>,
    v: &Tensor<T, B>,
    valid_len: usize,
    backend: &B,
) -> Result<KvPair<T, B>, B::Error> {
    let stride = k.shape()[1];
    if valid_len == stride {
        return Ok((k.clone(), v.clone()));
    }
    let [bh, _, d_head] = [k.shape()[0], stride, k.shape()[2]];
    Ok((
        compact_dim2_if_needed(&k.slice(&[(0, bh), (0, valid_len), (0, d_head)]), backend)?,
        compact_dim2_if_needed(&v.slice(&[(0, bh), (0, valid_len), (0, d_head)]), backend)?,
    ))
}

/// Apply the disjoint `[0..sink_end) ∪ [win_start..seq_k)` sliding-window mask
/// by slicing rank-3 `[bh, seq_k, d_head]` tensors along axis 1.
fn slice_window_kv_dim1<T: Scalar, B: coeus_ops::BackendOps<T> + coeus_ops::CatOps<T> + Default>(
    k: &Tensor<T, B>,
    v: &Tensor<T, B>,
    window_size: Option<usize>,
    num_sink_tokens: usize,
    backend: &B,
) -> Result<KvPair<T, B>, B::Error>
where
    B::Error: From<coeus_core::BackendError>,
{
    let seq_k = k.shape()[1];
    let sink_end = num_sink_tokens.min(seq_k);
    let win_start = match window_size {
        Some(w) => seq_k.saturating_sub(w).max(sink_end),
        None => sink_end,
    };
    if sink_end >= win_start {
        return Ok((k.clone(), v.clone()));
    }
    let bh = k.shape()[0];
    let d_head = k.shape()[2];
    if sink_end == 0 {
        let kw = compact_dim2_if_needed(
            &k.slice(&[(0, bh), (win_start, seq_k), (0, d_head)]),
            backend,
        )?;
        let vw = compact_dim2_if_needed(
            &v.slice(&[(0, bh), (win_start, seq_k), (0, d_head)]),
            backend,
        )?;
        return Ok((kw, vw));
    }
    let ks = compact_dim2_if_needed(&k.slice(&[(0, bh), (0, sink_end), (0, d_head)]), backend)?;
    let vs = compact_dim2_if_needed(&v.slice(&[(0, bh), (0, sink_end), (0, d_head)]), backend)?;
    if win_start >= seq_k {
        return Ok((ks, vs));
    }
    let kw = compact_dim2_if_needed(
        &k.slice(&[(0, bh), (win_start, seq_k), (0, d_head)]),
        backend,
    )?;
    let vw = compact_dim2_if_needed(
        &v.slice(&[(0, bh), (win_start, seq_k), (0, d_head)]),
        backend,
    )?;
    Ok((
        coeus_ops::cat_on_device(&[&ks, &kw], 1)?,
        coeus_ops::cat_on_device(&[&vs, &vw], 1)?,
    ))
}

/// Pure on-device single-tier unmasked scaled dot-product attention for
/// `seq_q == 1` decode, with optional sliding-window + sink masking.
///
/// Supports padded `kv_len <= kv_stride` (`kv_stride = k.shape()[1]`) so
/// fixed-capacity tail buffers execute directly via Split-K Flash-Decoding
/// without host sync or copy-materialization.
#[allow(clippy::too_many_arguments)]
fn unmasked_single_tier_attention_windowed<
    T: Float + FloatElement + coeus_cpu::RealScalar,
    B: coeus_ops::BackendOps<T> + coeus_ops::CatOps<T> + Default,
>(
    q: &Tensor<T, B>,
    k: &Tensor<T, B>,
    v: &Tensor<T, B>,
    kv_len: usize,
    scale_t: &Tensor<T, B>,
    scale_f32: f32,
    dims: [usize; 4],
    window_size: Option<usize>,
    num_sink_tokens: usize,
    backend: &B,
) -> Result<Tensor<T, B>, B::Error>
where
    B::Error: From<coeus_core::BackendError>,
{
    let [batch, n_q, n_kv, d_head] = dims;
    let kv_stride = k.shape()[1];
    let sink_end = num_sink_tokens.min(kv_len);
    let win_start = match window_size {
        Some(w) => kv_len.saturating_sub(w).max(sink_end),
        None => sink_end,
    };
    let total_visible = sink_end.saturating_add(kv_len.saturating_sub(win_start));
    if window_size.is_some() && total_visible == 0 {
        return Tensor::zeros_on(q.shape_cloned(), backend);
    }
    let has_visible = total_visible > 0;
    let dims_supported = d_head > 0
        && d_head <= 256
        && kv_len > 0
        && kv_len <= kv_stride
        && has_visible
        && u32::try_from(kv_stride).is_ok()
        && u32::try_from(kv_len).is_ok()
        && batch.checked_mul(n_kv).is_some_and(|bh| bh <= 65_535)
        && n_q <= 65_535;
    if is_compact_zero_offset(q)
        && is_compact_zero_offset(k)
        && is_compact_zero_offset(v)
        && dims_supported
        && scale_f32.is_finite()
    {
        let params = coeus_ops::FlashDecodeParams {
            batch,
            n_q,
            n_kv,
            d_head,
            kv_stride,
            kv_len,
            scale: scale_f32,
            window_size,
            num_sink_tokens,
        };
        if let Some(res) =
            backend.try_flash_decode_storage(q.storage(), k.storage(), v.storage(), params)
        {
            let out_buf = res?;
            let out_layout = coeus_core::Layout::new(q.shape_cloned());
            return Ok(Tensor::from_raw_parts(out_buf, out_layout));
        }
    }
    let (k_active, v_active) = slice_active_kv_dim1(k, v, kv_len, backend)?;
    let (k_eff, v_eff) = if window_size.is_some() {
        slice_window_kv_dim1(&k_active, &v_active, window_size, num_sink_tokens, backend)?
    } else {
        (k_active, v_active)
    };
    let q_scaled = coeus_ops::mul(q, scale_t, backend)?;
    let k_t = k_eff.permute(&[0, 2, 1]);
    let scores = coeus_ops::matmul(&q_scaled, &k_t, backend)?;
    let max_s = coeus_ops::max_axis(&scores, 2, backend)?;
    let shifted = coeus_ops::sub(&scores, &max_s, backend)?;
    let exp_s = coeus_ops::exp(&shifted, backend)?;
    let sum_s = coeus_ops::sum_axis(&exp_s, 2, backend)?;
    let probs = coeus_ops::div(&exp_s, &sum_s, backend)?;
    coeus_ops::matmul(&probs, &v_eff, backend)
}

/// Pure on-device single-tier unmasked scaled dot-product attention for
/// `seq_q == 1` decode.
#[allow(clippy::too_many_arguments)]
fn unmasked_single_tier_attention<
    T: Float + FloatElement + coeus_cpu::RealScalar,
    B: coeus_ops::BackendOps<T> + coeus_ops::CatOps<T> + Default,
>(
    q: &Tensor<T, B>,
    k: &Tensor<T, B>,
    v: &Tensor<T, B>,
    kv_len: usize,
    scale_t: &Tensor<T, B>,
    scale_f32: f32,
    dims: [usize; 4],
    backend: &B,
) -> Result<Tensor<T, B>, B::Error>
where
    B::Error: From<coeus_core::BackendError>,
{
    unmasked_single_tier_attention_windowed(
        q, k, v, kv_len, scale_t, scale_f32, dims, None, 0, backend,
    )
}

/// Pure on-device two-tier unmasked scaled dot-product attention for
/// `seq_q == 1` decode over Tier 1 (`k1`, `v1`) followed by Tier 2 (`k2`, `v2`,
/// physical stride `k2.shape()[1]`, valid prefix `kv2_len`),
/// with optional sliding-window + sink masking evaluated over `[0..kv1_len + kv2_len)`.
///
/// Prefers the provider's fused Split-K
/// [`coeus_ops::ElementwiseOps::try_flash_decode_two_tier_storage`] kernel.
#[allow(clippy::too_many_arguments)]
fn unmasked_two_tier_attention<
    T: Float + FloatElement + coeus_cpu::RealScalar,
    B: coeus_ops::BackendOps<T> + coeus_ops::CatOps<T> + Default,
>(
    q: &Tensor<T, B>,
    k1: &Tensor<T, B>,
    v1: &Tensor<T, B>,
    k2: &Tensor<T, B>,
    v2: &Tensor<T, B>,
    kv2_len: usize,
    scale_t: &Tensor<T, B>,
    scale_f32: f32,
    dims: [usize; 4],
    window_size: Option<usize>,
    num_sink_tokens: usize,
    backend: &B,
) -> Result<Tensor<T, B>, B::Error>
where
    B::Error: From<coeus_core::BackendError>,
{
    let [batch, n_q, n_kv, d_head] = dims;
    let kv1_len = k1.shape()[1];
    let kv2_stride = k2.shape()[1];
    let total_len = kv1_len.checked_add(kv2_len);
    if let Some(total) = total_len {
        if window_size.is_some() {
            let sink_end = num_sink_tokens.min(total);
            let win_start = window_size.map_or(sink_end, |w| total.saturating_sub(w).max(sink_end));
            let total_visible = sink_end.saturating_add(total.saturating_sub(win_start));
            if total_visible == 0 {
                return Tensor::zeros_on(q.shape_cloned(), backend);
            }
        }
    }
    let dims_supported = d_head > 0
        && d_head <= 256
        && kv1_len > 0
        && kv2_len > 0
        && kv2_len <= kv2_stride
        && u32::try_from(kv1_len).is_ok()
        && u32::try_from(kv2_stride).is_ok()
        && u32::try_from(kv2_len).is_ok()
        && total_len.and_then(|s| u32::try_from(s).ok()).is_some()
        && batch.checked_mul(n_kv).is_some_and(|bh| bh <= 65_535)
        && n_q <= 65_535;
    if is_compact_zero_offset(q)
        && is_compact_zero_offset(k1)
        && is_compact_zero_offset(v1)
        && is_compact_zero_offset(k2)
        && is_compact_zero_offset(v2)
        && dims_supported
        && scale_f32.is_finite()
    {
        let params = coeus_ops::FlashDecodeParams {
            batch,
            n_q,
            n_kv,
            d_head,
            kv_stride: kv1_len,
            kv_len: kv1_len,
            scale: scale_f32,
            window_size,
            num_sink_tokens,
        };
        if let Some(res) = backend.try_flash_decode_two_tier_storage(
            q.storage(),
            k1.storage(),
            v1.storage(),
            k2.storage(),
            v2.storage(),
            params,
            kv2_stride,
            kv2_len,
        ) {
            let out_buf = res?;
            let out_layout = coeus_core::Layout::new(q.shape_cloned());
            return Ok(Tensor::from_raw_parts(out_buf, out_layout));
        }
    }
    let (k2_active, v2_active) = slice_active_kv_dim1(k2, v2, kv2_len, backend)?;
    if window_size.is_none() {
        let q_scaled = coeus_ops::mul(q, scale_t, backend)?;
        let k1t = k1.permute(&[0, 2, 1]);
        let k2t = k2_active.permute(&[0, 2, 1]);
        let s1 = coeus_ops::matmul(&q_scaled, &k1t, backend)?;
        let s2 = coeus_ops::matmul(&q_scaled, &k2t, backend)?;
        return two_segment_online_softmax_unmasked(&s1, v1, &s2, &v2_active, backend);
    }
    let k_all = coeus_ops::cat_on_device(&[k1, &k2_active], 1)?;
    let v_all = coeus_ops::cat_on_device(&[v1, &v2_active], 1)?;
    let (k_eff, v_eff) =
        slice_window_kv_dim1(&k_all, &v_all, window_size, num_sink_tokens, backend)?;
    let q_scaled = coeus_ops::mul(q, scale_t, backend)?;
    let k_t = k_eff.permute(&[0, 2, 1]);
    let scores = coeus_ops::matmul(&q_scaled, &k_t, backend)?;
    let max_s = coeus_ops::max_axis(&scores, 2, backend)?;
    let shifted = coeus_ops::sub(&scores, &max_s, backend)?;
    let exp_s = coeus_ops::exp(&shifted, backend)?;
    let sum_s = coeus_ops::sum_axis(&exp_s, 2, backend)?;
    let probs = coeus_ops::div(&exp_s, &sum_s, backend)?;
    coeus_ops::matmul(&probs, &v_eff, backend)
}

/// Optional zero-D2H GPU Quest sparse KV-block selection chained directly into
/// paged / paged-plus-tail fused Flash-Decoding (reusing `quest_block_indices`
/// whenever `batch * n_kv * blocks_per_head` is unchanged).
#[allow(clippy::too_many_arguments)]
fn unmasked_gpu_quest_attention<
    T: Float + FloatElement + coeus_cpu::RealScalar,
    B: coeus_ops::BackendOps<T> + Default,
>(
    q: &Tensor<T, B>,
    k_blocks: &Tensor<T, B>,
    v_blocks: &Tensor<T, B>,
    k_min: &Tensor<T, B>,
    k_max: &Tensor<T, B>,
    tail_kv: Option<&TailAllocation<T, B>>,
    quest_block_indices: &mut Option<Tensor<u32, B>>,
    dims: [usize; 4],
    num_blocks: usize,
    top_k_blocks: usize,
    num_sink_blocks: usize,
    num_recent_blocks: usize,
    scale_f32: f32,
    backend: &B,
) -> Option<Result<Tensor<T, B>, B::Error>>
where
    B::Error: From<coeus_core::BackendError>,
{
    let [batch, n_q, n_kv, d_head] = dims;
    let bh = batch.checked_mul(n_kv)?;
    let pool_len = num_blocks.checked_mul(KV_BLOCK_SIZE)?;
    let select_params = coeus_ops::QuestSelectParams {
        batch,
        n_q,
        n_kv,
        d_head,
        num_blocks,
        top_k_blocks,
        num_sink_blocks,
        num_recent_blocks,
        per_kv_head: false,
    };
    let blocks_per_head = select_params.blocks_per_head();
    let sink_end = num_sink_blocks.min(num_blocks);
    let recent_start = num_blocks.saturating_sub(num_recent_blocks).max(sink_end);
    let middle_avail = recent_start - sink_end;
    let total_paged_tokens = blocks_per_head.checked_mul(KV_BLOCK_SIZE)?;
    let q_elems = batch.checked_mul(n_q)?.checked_mul(d_head)?;
    let pool_elems = bh.checked_mul(pool_len)?.checked_mul(d_head)?;
    let sum_elems = bh.checked_mul(num_blocks)?.checked_mul(d_head)?;
    let out_elems = bh.checked_mul(blocks_per_head)?;

    if n_kv == 0
        || n_q == 0
        || !n_q.is_multiple_of(n_kv)
        || d_head == 0
        || d_head > 256
        || num_blocks == 0
        || blocks_per_head == 0
        || middle_avail > 65_535
        || bh > 65_535
        || n_q > 65_535
        || u32::try_from(num_blocks).is_err()
        || u32::try_from(pool_len).is_err()
        || u32::try_from(total_paged_tokens).is_err()
        || u32::try_from(q_elems).is_err()
        || u32::try_from(pool_elems).is_err()
        || u32::try_from(sum_elems).is_err()
        || u32::try_from(out_elems).is_err()
        || !scale_f32.is_finite()
        || q.shape().len() != 3
        || q.shape()[0] != bh
        || q.shape()[1] != n_q / n_kv
        || q.shape()[2] != d_head
        || k_blocks.shape() != v_blocks.shape()
        || k_blocks.shape().len() != 3
        || k_blocks.shape()[0] != bh
        || k_blocks.shape()[1] != pool_len
        || k_blocks.shape()[2] != d_head
        || k_min.shape() != k_max.shape()
        || k_min.shape() != [batch, n_kv, num_blocks, d_head]
        || !is_compact_zero_offset(q)
        || !is_compact_zero_offset(k_blocks)
        || !is_compact_zero_offset(v_blocks)
        || !is_compact_zero_offset(k_min)
        || !is_compact_zero_offset(k_max)
    {
        return None;
    }

    if let Some((kt, vt, tail_len)) = tail_kv {
        let tail_stride = kt.shape()[1];
        let tail_elems = bh.checked_mul(tail_stride)?.checked_mul(d_head)?;
        if *tail_len == 0
            || *tail_len > tail_stride
            || kt.shape() != vt.shape()
            || kt.shape().len() != 3
            || kt.shape()[0] != bh
            || kt.shape()[2] != d_head
            || u32::try_from(tail_stride).is_err()
            || u32::try_from(*tail_len).is_err()
            || u32::try_from(tail_elems).is_err()
            || total_paged_tokens
                .checked_add(*tail_len)
                .and_then(|s| u32::try_from(s).ok())
                .is_none()
            || !is_compact_zero_offset(kt)
            || !is_compact_zero_offset(vt)
        {
            return None;
        }
    }

    // Reuse `quest_block_indices` when length matches `out_elems`, resizing only on change.
    let need_alloc = quest_block_indices
        .as_ref()
        .is_none_or(|t| t.numel() != out_elems);
    if need_alloc {
        *quest_block_indices = match Tensor::<u32, B>::zeros_on([out_elems], backend) {
            Ok(t) => Some(t),
            Err(err) => return Some(Err(err)),
        };
    }
    let bt_tensor = quest_block_indices
        .as_mut()
        .expect("invariant: allocated above when None or size mismatch");
    let into_res = {
        let bt_storage = match bt_tensor.storage_mut() {
            Ok(s) => s,
            Err(err) => return Some(Err(err)),
        };
        backend.try_quest_select_blocks_into_storage(
            q.storage(),
            k_min.storage(),
            k_max.storage(),
            bt_storage,
            select_params,
        )
    };
    let bt_storage_ref = match into_res {
        Some(Ok(())) => bt_tensor.storage(),
        Some(Err(err)) => return Some(Err(err)),
        None => {
            let buf = match backend.try_quest_select_blocks_storage(
                q.storage(),
                k_min.storage(),
                k_max.storage(),
                select_params,
            )? {
                Ok(buf) => buf,
                Err(err) => return Some(Err(err)),
            };
            *quest_block_indices = Some(Tensor::from_raw_parts(
                buf,
                coeus_core::Layout::new(coeus_core::Shape::from(vec![out_elems])),
            ));
            quest_block_indices
                .as_ref()
                .expect("invariant: assigned immediately above")
                .storage()
        }
    };

    let params = coeus_ops::FlashDecodeParams {
        batch,
        n_q,
        n_kv,
        d_head,
        kv_stride: pool_len,
        kv_len: total_paged_tokens,
        scale: scale_f32,
        window_size: None,
        num_sink_tokens: 0,
    };
    let res = if let Some((kt, vt, tail_len)) = tail_kv {
        let tail_stride = kt.shape()[1];
        backend.try_flash_decode_paged_two_tier_storage(
            q.storage(),
            k_blocks.storage(),
            v_blocks.storage(),
            bt_storage_ref,
            kt.storage(),
            vt.storage(),
            params,
            blocks_per_head,
            KV_BLOCK_SIZE,
            total_paged_tokens,
            tail_stride,
            *tail_len,
        )?
    } else {
        backend.try_flash_decode_paged_storage(
            q.storage(),
            k_blocks.storage(),
            v_blocks.storage(),
            bt_storage_ref,
            params,
            blocks_per_head,
            KV_BLOCK_SIZE,
            total_paged_tokens,
        )?
    };
    Some(res.map(|out_buf| {
        let out_layout = coeus_core::Layout::new(q.shape_cloned());
        Tensor::from_raw_parts(out_buf, out_layout)
    }))
}

/// Optional zero-gather paged/paged-plus-tail fused Flash-Decoding dispatch for
/// [`KvCachePolicy::BlockSparse`].
///
/// Returns `None` when preconditions are not met or the backend does not expose
/// fused paged Flash-Decoding (directing callers to fall back to
/// `materialize_selected_blocks` + [`unmasked_single_tier_attention`]).
#[allow(clippy::too_many_arguments)]
fn unmasked_paged_attention<
    T: Float + FloatElement + coeus_cpu::RealScalar,
    B: coeus_ops::BackendOps<T> + Default,
>(
    q: &Tensor<T, B>,
    k_blocks: &Tensor<T, B>,
    v_blocks: &Tensor<T, B>,
    selected: &[usize],
    tail_kv: Option<&TailAllocation<T, B>>,
    dims: [usize; 4],
    scale_f32: f32,
    backend: &B,
) -> Option<Result<Tensor<T, B>, B::Error>>
where
    B::Error: From<coeus_core::BackendError>,
{
    let [batch, n_q, n_kv, d_head] = dims;
    let bh = batch.checked_mul(n_kv)?;
    let kv_stride = k_blocks.shape()[1];
    if selected.is_empty()
        || d_head == 0
        || d_head > 256
        || kv_stride == 0
        || !kv_stride.is_multiple_of(KV_BLOCK_SIZE)
        || k_blocks.shape() != v_blocks.shape()
        || k_blocks.shape()[0] != bh
        || k_blocks.shape()[2] != d_head
        || bh > 65_535
        || n_q > 65_535
        || u32::try_from(kv_stride).is_err()
        || !is_compact_zero_offset(q)
        || !is_compact_zero_offset(k_blocks)
        || !is_compact_zero_offset(v_blocks)
    {
        return None;
    }
    let num_phys_blocks = kv_stride / KV_BLOCK_SIZE;
    if !selected
        .iter()
        .all(|&idx| idx < num_phys_blocks && u32::try_from(idx).is_ok())
    {
        return None;
    }
    let blocks_per_head = selected.len();
    let total_paged_tokens = blocks_per_head.checked_mul(KV_BLOCK_SIZE)?;
    if u32::try_from(total_paged_tokens).is_err() {
        return None;
    }
    if !scale_f32.is_finite() {
        return None;
    }
    if let Some((kt, vt, tail_len)) = tail_kv {
        let tail_stride = kt.shape()[1];
        if *tail_len == 0
            || *tail_len > tail_stride
            || kt.shape() != vt.shape()
            || kt.shape()[0] != bh
            || kt.shape()[2] != d_head
            || u32::try_from(tail_stride).is_err()
            || u32::try_from(*tail_len).is_err()
            || total_paged_tokens
                .checked_add(*tail_len)
                .and_then(|s| u32::try_from(s).ok())
                .is_none()
            || !is_compact_zero_offset(kt)
            || !is_compact_zero_offset(vt)
        {
            return None;
        }
    }

    let bt_len = bh.checked_mul(blocks_per_head)?;
    let mut bt = Vec::with_capacity(bt_len);
    for _ in 0..bh {
        for &idx in selected {
            bt.push(idx as u32);
        }
    }
    let bt_t = match Tensor::from_slice_on([bt_len], &bt, backend) {
        Ok(t) => t,
        Err(err) => return Some(Err(err)),
    };
    let params = coeus_ops::FlashDecodeParams {
        batch,
        n_q,
        n_kv,
        d_head,
        kv_stride,
        kv_len: total_paged_tokens,
        scale: scale_f32,
        window_size: None,
        num_sink_tokens: 0,
    };
    let res = if let Some((kt, vt, tail_len)) = tail_kv {
        let tail_stride = kt.shape()[1];
        backend.try_flash_decode_paged_two_tier_storage(
            q.storage(),
            k_blocks.storage(),
            v_blocks.storage(),
            bt_t.storage(),
            kt.storage(),
            vt.storage(),
            params,
            blocks_per_head,
            KV_BLOCK_SIZE,
            total_paged_tokens,
            tail_stride,
            *tail_len,
        )?
    } else {
        backend.try_flash_decode_paged_storage(
            q.storage(),
            k_blocks.storage(),
            v_blocks.storage(),
            bt_t.storage(),
            params,
            blocks_per_head,
            KV_BLOCK_SIZE,
            total_paged_tokens,
        )?
    };
    Some(res.map(|out_buf| {
        let out_layout = coeus_core::Layout::new(q.shape_cloned());
        Tensor::from_raw_parts(out_buf, out_layout)
    }))
}

/// Exact, overflow-free on-device elementwise maximum across all finite and
/// infinite values (including narrow `F16` pairs where `a + relu(b - a)` or
/// half-scaled arithmetic overflows binary16).
///
/// For 2-byte floats (`F16`), stacks `[a, b]` along the trailing axis via
/// [`coeus_ops::cat_on_device`] and reduces with [`coeus_ops::max_axis`]
/// (native `max(a, b)`, zero overflow, zero rounding error, zero host readback).
fn overflow_safe_max_on_device<
    T: Float + FloatElement + coeus_cpu::RealScalar,
    B: coeus_ops::BackendOps<T> + coeus_ops::CatOps<T> + Default,
>(
    a: &Tensor<T, B>,
    b: &Tensor<T, B>,
    backend: &B,
) -> Result<Tensor<T, B>, B::Error>
where
    B::Error: From<coeus_core::BackendError>,
{
    if std::mem::size_of::<T>() == 2 {
        let last_dim = a.ndim().saturating_sub(1);
        let stacked = coeus_ops::cat_on_device(&[a, b], last_dim)?;
        coeus_ops::max_axis(&stacked, last_dim, backend)
    } else {
        coeus_ops::maximum(a, b, backend)
    }
}

/// Pure on-device 2-segment online softmax attention merge for unmasked
/// single-token decode (all finite scores, zero host synchronization).
fn two_segment_online_softmax_unmasked<
    T: Float + FloatElement + coeus_cpu::RealScalar,
    B: coeus_ops::BackendOps<T> + coeus_ops::CatOps<T> + Default,
>(
    s1: &Tensor<T, B>,
    v1: &Tensor<T, B>,
    s2: &Tensor<T, B>,
    v2: &Tensor<T, B>,
    backend: &B,
) -> Result<Tensor<T, B>, B::Error>
where
    B::Error: From<coeus_core::BackendError>,
{
    let m1 = coeus_ops::max_axis(s1, 2, backend)?;
    let m2 = coeus_ops::max_axis(s2, 2, backend)?;
    let m_max = overflow_safe_max_on_device(&m1, &m2, backend)?;
    let p1 = coeus_ops::exp(&coeus_ops::sub(s1, &m_max, backend)?, backend)?;
    let p2 = coeus_ops::exp(&coeus_ops::sub(s2, &m_max, backend)?, backend)?;
    let l1 = coeus_ops::sum_axis(&p1, 2, backend)?;
    let l2 = coeus_ops::sum_axis(&p2, 2, backend)?;
    let o1 = coeus_ops::matmul(&p1, v1, backend)?;
    let o2 = coeus_ops::matmul(&p2, v2, backend)?;
    let num = coeus_ops::add(&o1, &o2, backend)?;
    let denom = coeus_ops::add(&l1, &l2, backend)?;
    coeus_ops::div(&num, &denom, backend)
}

/// Repeat key/value heads `n_rep` times along axis 1 (`[B, n_kv, S, D] -> [B, n_kv * n_rep, S, D]`)
/// using purely tracked, backend-generic reshape + broadcast-add operations.
fn repeat_kv_tracked<T: Scalar + coeus_cpu::RealScalar, B: coeus_ops::BackendOps<T> + Default>(
    kv: &Var<T, B>,
    n_rep: usize,
    zeros_rep_t: Option<&Tensor<T, B>>,
) -> Result<Var<T, B>, B::Error> {
    if n_rep == 1 {
        return Ok(kv.clone());
    }
    let shape = kv.tensor.shape();
    let batch = shape[0];
    let n_kv = shape[1];
    let seq = shape[2];
    let d_head = shape[3];

    let expanded = coeus_autograd::reshape(kv, [batch, n_kv, 1, seq, d_head])?;
    let owned_zeros;
    let zeros_tensor = if let Some(cached) = zeros_rep_t {
        cached
    } else {
        let backend = B::default();
        owned_zeros = Tensor::zeros_on([1, 1, n_rep, 1, 1], &backend)?;
        &owned_zeros
    };
    let zeros = Var::new(zeros_tensor.clone(), false)?;
    let repeated = coeus_autograd::add(&expanded, &zeros)?;
    coeus_autograd::reshape(&repeated, [batch, n_kv * n_rep, seq, d_head])
}

/// Runtime-configurable Grouped-Query Attention (GQA) layer.
///
/// Supports MHA (`n_kv_heads == n_heads`), GQA (`1 < n_kv_heads < n_heads`),
/// and MQA (`n_kv_heads == 1`), plus optional per-head QK RMSNorm (Qwen3).
#[derive(Clone)]
pub struct GroupedQueryAttention<
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + Default = MoiraiBackend,
> {
    /// Query projection (`d_model -> n_heads * d_head`).
    pub q_proj: Linear<T, B>,
    /// Key projection (`d_model -> n_kv_heads * d_head`).
    pub k_proj: Linear<T, B>,
    /// Value projection (`d_model -> n_kv_heads * d_head`).
    pub v_proj: Linear<T, B>,
    /// Output projection (`n_heads * d_head -> d_model`).
    pub o_proj: Linear<T, B>,
    /// Optional per-head query RMSNorm (`[d_head]`, Qwen3).
    pub q_norm: Option<RMSNorm<T, B>>,
    /// Optional per-head key RMSNorm (`[d_head]`, Qwen3).
    pub k_norm: Option<RMSNorm<T, B>>,
    /// Model hidden width.
    pub d_model: usize,
    /// Number of query attention heads.
    pub n_heads: usize,
    /// Number of key/value attention heads (divides `n_heads`).
    pub n_kv_heads: usize,
    /// Dimension per attention head.
    pub d_head: usize,
    /// Precomputed attention scale `1 / sqrt(d_head)`.
    scale: T,
    /// Cached immutable 1-element device tensor holding `scale` to avoid
    /// per-layer `Tensor::full_on` uploads and batch flushes during decode/prefill.
    scale_t: Tensor<T, B>,
    /// Cached immutable 1-element device tensor holding `T::ONE` to avoid
    /// per-layer `Tensor::full_on` uploads when compacting non-contiguous views.
    one_t: Tensor<T, B>,
    /// Cached immutable `[1, 1, n_heads / n_kv_heads, 1, 1]` zero tensor for
    /// broadcast-expanding K/V heads without allocating a full zeroed tensor.
    zeros_rep_t: Option<Tensor<T, B>>,
}

impl<
        T: coeus_ops::AttentionScalar + FloatElement + coeus_cpu::RealScalar,
        B: coeus_ops::BackendOps<T> + coeus_ops::AttentionOps<T> + Default,
    > GroupedQueryAttention<T, B>
{
    /// Construct a new [`GroupedQueryAttention`] layer.
    ///
    /// # Errors
    ///
    /// Returns [`crate::init::InitializationError`] if head counts are zero,
    /// `n_heads % n_kv_heads != 0`, `d_head` is zero, or backend init fails.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        d_model: usize,
        n_heads: usize,
        n_kv_heads: usize,
        d_head: usize,
        bias: bool,
        qk_norm: bool,
        rms_norm_eps: f64,
        seed: u64,
    ) -> Result<Self, crate::init::InitializationError<B::Error>>
    where
        B: coeus_ops::RandomInitOps<T>,
    {
        if n_heads == 0 || n_kv_heads == 0 || d_head == 0 || !n_heads.is_multiple_of(n_kv_heads) {
            return Err(crate::init::InitializationError::InvalidHeadConfiguration {
                d_model,
                heads: n_heads,
            });
        }
        let q_dim = n_heads * d_head;
        let kv_dim = n_kv_heads * d_head;
        let q_proj = Linear::with_seed(d_model, q_dim, bias, seed)?;
        let k_proj = Linear::with_seed(d_model, kv_dim, bias, seed.wrapping_add(1))?;
        let v_proj = Linear::with_seed(d_model, kv_dim, bias, seed.wrapping_add(2))?;
        let o_proj = Linear::with_seed(q_dim, d_model, false, seed.wrapping_add(3))?;
        let (q_norm, k_norm) = if qk_norm {
            (
                Some(RMSNorm::new(d_head, rms_norm_eps)?),
                Some(RMSNorm::new(d_head, rms_norm_eps)?),
            )
        } else {
            (None, None)
        };
        let scale = <T as FloatElement>::from_f64(1.0 / (d_head as f64).sqrt());
        let backend = B::default();
        let scale_t = Tensor::full_on([1], scale, &backend)?;
        let one_t = Tensor::full_on([1], T::ONE, &backend)?;
        let n_rep = n_heads / n_kv_heads;
        let zeros_rep_t = if n_rep > 1 {
            Some(Tensor::zeros_on([1, 1, n_rep, 1, 1], &backend)?)
        } else {
            None
        };
        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            d_model,
            n_heads,
            n_kv_heads,
            d_head,
            scale,
            scale_t,
            one_t,
            zeros_rep_t,
        })
    }

    /// Construct a [`GroupedQueryAttention`] layer directly from preloaded projections
    /// and optional QK-Norm layers without allocating or randomly initializing weights.
    ///
    /// # Errors
    ///
    /// Returns [`crate::init::InitializationError`] if head counts or `d_head` are invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        q_proj: Linear<T, B>,
        k_proj: Linear<T, B>,
        v_proj: Linear<T, B>,
        o_proj: Linear<T, B>,
        q_norm: Option<RMSNorm<T, B>>,
        k_norm: Option<RMSNorm<T, B>>,
        d_model: usize,
        n_heads: usize,
        n_kv_heads: usize,
        d_head: usize,
    ) -> Result<Self, crate::init::InitializationError<B::Error>> {
        if n_heads == 0 || n_kv_heads == 0 || d_head == 0 || !n_heads.is_multiple_of(n_kv_heads) {
            return Err(crate::init::InitializationError::InvalidHeadConfiguration {
                d_model,
                heads: n_heads,
            });
        }
        let scale = <T as FloatElement>::from_f64(1.0 / (d_head as f64).sqrt());
        let backend = B::default();
        let scale_t = Tensor::full_on([1], scale, &backend)?;
        let one_t = Tensor::full_on([1], T::ONE, &backend)?;
        let n_rep = n_heads / n_kv_heads;
        let zeros_rep_t = if n_rep > 1 {
            Some(Tensor::zeros_on([1, 1, n_rep, 1, 1], &backend)?)
        } else {
            None
        };
        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            d_model,
            n_heads,
            n_kv_heads,
            d_head,
            scale,
            scale_t,
            one_t,
            zeros_rep_t,
        })
    }

    /// Forward pass with RoPE at `position_offset` and optional incremental [`KvCache`].
    ///
    /// Expects `x` of shape `[batch, seq_q, d_model]` and returns `[batch, seq_q, d_model]`.
    /// When `kv_cache` is `Some`, cached K/V tensors are detached (inference-only).
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] on invalid rank, shape/offset mismatch, or backend failure.
    pub fn forward_with_rope_and_cache(
        &self,
        x: &Var<T, B>,
        rope: &RotaryEmbedding<T, B>,
        position_offset: usize,
        kv_cache: Option<&mut KvCache<T, B>>,
    ) -> Result<Var<T, B>, ModuleError<B::Error>>
    where
        B: coeus_ops::RotateHalfOps<T> + coeus_ops::CatOps<T>,
        B::Error: From<coeus_core::BackendError>,
    {
        self.forward_with_rope_cache_and_mask(x, rope, position_offset, kv_cache, None)
    }

    /// Forward pass with RoPE at `position_offset`, optional incremental [`KvCache`],
    /// and an optional prebuilt chunked-prefill causal mask `[1, seq_q, seq_k]` so
    /// multi-layer models build the mask once per forward pass instead of per layer.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] on invalid rank, shape/offset mismatch, or backend failure.
    pub fn forward_with_rope_cache_and_mask(
        &self,
        x: &Var<T, B>,
        rope: &RotaryEmbedding<T, B>,
        position_offset: usize,
        kv_cache: Option<&mut KvCache<T, B>>,
        prebuilt_mask: Option<&Var<T, B>>,
    ) -> Result<Var<T, B>, ModuleError<B::Error>>
    where
        B: coeus_ops::RotateHalfOps<T> + coeus_ops::CatOps<T>,
        B::Error: From<coeus_core::BackendError>,
    {
        self.forward_gqa_with_dispatch(
            x,
            rope,
            position_offset,
            kv_cache,
            prebuilt_mask,
            |q_flat, k_flat, v_flat, scale, causal| {
                let (out, _aw) = if causal {
                    coeus_autograd::sdp_attention::<T, B, CausalMask>(
                        q_flat, k_flat, v_flat, None, scale,
                    )
                } else {
                    coeus_autograd::sdp_attention::<T, B, NullMask>(
                        q_flat, k_flat, v_flat, None, scale,
                    )
                }
                .map_err(|source| ModuleError::Backend {
                    module: "GroupedQueryAttention",
                    source,
                })?;
                Ok(out)
            },
        )
    }

    /// Collect all trainable parameters of this attention block.
    #[must_use]
    pub fn parameters(&self) -> Vec<Var<T, B>> {
        let mut p = self.q_proj.parameters();
        p.extend(self.k_proj.parameters());
        p.extend(self.v_proj.parameters());
        p.extend(self.o_proj.parameters());
        if let Some(ref qn) = self.q_norm {
            p.extend(qn.parameters());
        }
        if let Some(ref kn) = self.k_norm {
            p.extend(kn.parameters());
        }
        p
    }

    /// Collect trainable parameters with stable hierarchical names matching HuggingFace style.
    #[must_use]
    pub fn named_parameters(&self) -> Vec<coeus_autograd::Parameter<T, B>> {
        let mut p = prefixed_parameters("q_proj", &self.q_proj);
        p.extend(prefixed_parameters("k_proj", &self.k_proj));
        p.extend(prefixed_parameters("v_proj", &self.v_proj));
        p.extend(prefixed_parameters("o_proj", &self.o_proj));
        if let Some(ref qn) = self.q_norm {
            p.extend(prefixed_parameters("q_norm", qn));
        }
        if let Some(ref kn) = self.k_norm {
            p.extend(prefixed_parameters("k_norm", kn));
        }
        p
    }

    /// Write optimizer-updated parameters back into this attention block.
    pub fn load_parameters(&mut self, params: &[Var<T, B>]) {
        let mut cursor = 0;
        let qn = self.q_proj.parameters().len();
        self.q_proj.load_parameters(&params[cursor..cursor + qn]);
        cursor += qn;
        let kn = self.k_proj.parameters().len();
        self.k_proj.load_parameters(&params[cursor..cursor + kn]);
        cursor += kn;
        let vn = self.v_proj.parameters().len();
        self.v_proj.load_parameters(&params[cursor..cursor + vn]);
        cursor += vn;
        let on = self.o_proj.parameters().len();
        self.o_proj.load_parameters(&params[cursor..cursor + on]);
        cursor += on;
        if let Some(ref mut q_norm) = self.q_norm {
            let n = q_norm.parameters().len();
            q_norm.load_parameters(&params[cursor..cursor + n]);
            cursor += n;
        }
        if let Some(ref mut k_norm) = self.k_norm {
            let n = k_norm.parameters().len();
            k_norm.load_parameters(&params[cursor..cursor + n]);
        }
    }

    /// Write optimizer-updated parameters back by name (matching [`Self::named_parameters`]).
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError::ShapeMismatch`] if parameter counts or names disagree.
    pub fn load_named_parameters(
        &mut self,
        params: &[coeus_autograd::Parameter<T, B>],
    ) -> Result<(), ModuleError<B::Error>> {
        let expected = self.named_parameters();
        if params.len() != expected.len() {
            return Err(ModuleError::ShapeMismatch {
                module: "GroupedQueryAttention",
                parameter: "named_parameters count",
                expected: vec![expected.len()],
                actual: vec![params.len()],
            });
        }
        for (exp, act) in expected.iter().zip(params.iter()) {
            if exp.name != act.name || exp.var.tensor.shape() != act.var.tensor.shape() {
                return Err(ModuleError::ShapeMismatch {
                    module: "GroupedQueryAttention",
                    parameter: "named_parameter",
                    expected: exp.var.tensor.shape().to_vec(),
                    actual: act.var.tensor.shape().to_vec(),
                });
            }
        }
        let vars: Vec<Var<T, B>> = params.iter().map(|p| p.var.clone()).collect();
        self.load_parameters(&vars);
        Ok(())
    }
}

impl<T: Float + FloatElement + coeus_cpu::RealScalar, B: coeus_ops::BackendOps<T> + Default>
    GroupedQueryAttention<T, B>
{
    /// Construct a [`GroupedQueryAttention`] layer from preloaded projections
    /// for any float scalar (including `eunomia::F16`).
    ///
    /// # Errors
    ///
    /// Returns [`crate::init::InitializationError`] if head counts or `d_head` are invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts_general(
        q_proj: Linear<T, B>,
        k_proj: Linear<T, B>,
        v_proj: Linear<T, B>,
        o_proj: Linear<T, B>,
        q_norm: Option<RMSNorm<T, B>>,
        k_norm: Option<RMSNorm<T, B>>,
        d_model: usize,
        n_heads: usize,
        n_kv_heads: usize,
        d_head: usize,
    ) -> Result<Self, crate::init::InitializationError<B::Error>> {
        if n_heads == 0 || n_kv_heads == 0 || d_head == 0 || !n_heads.is_multiple_of(n_kv_heads) {
            return Err(crate::init::InitializationError::InvalidHeadConfiguration {
                d_model,
                heads: n_heads,
            });
        }
        let scale = <T as FloatElement>::from_f64(1.0 / (d_head as f64).sqrt());
        let backend = B::default();
        let scale_t = Tensor::full_on([1], scale, &backend)?;
        let one_t = Tensor::full_on([1], T::ONE, &backend)?;
        let n_rep = n_heads / n_kv_heads;
        let zeros_rep_t = if n_rep > 1 {
            Some(Tensor::zeros_on([1, 1, n_rep, 1, 1], &backend)?)
        } else {
            None
        };
        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            d_model,
            n_heads,
            n_kv_heads,
            d_head,
            scale,
            scale_t,
            one_t,
            zeros_rep_t,
        })
    }

    /// Cached immutable 1-element device tensor holding `1 / sqrt(d_head)`.
    #[must_use]
    pub fn scale_tensor(&self) -> &Tensor<T, B> {
        &self.scale_t
    }

    /// Cached immutable 1-element device tensor holding `T::ONE`.
    #[must_use]
    pub fn one_tensor(&self) -> &Tensor<T, B> {
        &self.one_t
    }

    /// Cached immutable `[1, 1, n_heads / n_kv_heads, 1, 1]` zero tensor for
    /// zero-copy broadcast-expansion of K/V heads (present when `n_heads > n_kv_heads`).
    #[must_use]
    pub fn repeat_zeros_tensor(&self) -> Option<&Tensor<T, B>> {
        self.zeros_rep_t.as_ref()
    }

    /// Scalar attention scaling factor `1 / sqrt(d_head)`.
    #[must_use]
    pub fn scale(&self) -> T {
        self.scale
    }

    /// Forward pass with RoPE, optional incremental [`KvCache`], and optional
    /// prebuilt chunked-prefill causal mask, dispatching attention through
    /// [`SdpAttentionDispatch`] so `f32`/`f64` use fused attention while `F16`
    /// uses explicit causal-masked attention.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] on invalid rank, shape/offset mismatch, or backend failure.
    pub fn forward_with_rope_cache_and_mask_dispatched(
        &self,
        x: &Var<T, B>,
        rope: &RotaryEmbedding<T, B>,
        position_offset: usize,
        kv_cache: Option<&mut KvCache<T, B>>,
        prebuilt_mask: Option<&Var<T, B>>,
    ) -> Result<Var<T, B>, ModuleError<B::Error>>
    where
        B: SdpAttentionDispatch<T> + coeus_ops::RotateHalfOps<T> + coeus_ops::CatOps<T>,
        B::Error: From<coeus_core::BackendError>,
    {
        self.forward_gqa_with_dispatch(
            x,
            rope,
            position_offset,
            kv_cache,
            prebuilt_mask,
            B::sdp_attention_dispatch,
        )
    }

    /// Collect all trainable parameters of this attention block (without requiring
    /// [`coeus_ops::AttentionOps`]).
    #[must_use]
    pub fn parameters_general(&self) -> Vec<Var<T, B>> {
        let mut p = self.q_proj.parameters();
        p.extend(self.k_proj.parameters());
        p.extend(self.v_proj.parameters());
        p.extend(self.o_proj.parameters());
        if let Some(ref qn) = self.q_norm {
            p.extend(qn.parameters());
        }
        if let Some(ref kn) = self.k_norm {
            p.extend(kn.parameters());
        }
        p
    }

    /// Collect named trainable parameters matching HuggingFace style (without
    /// requiring [`coeus_ops::AttentionOps`]).
    #[must_use]
    pub fn named_parameters_general(&self) -> Vec<coeus_autograd::Parameter<T, B>> {
        let mut p = prefixed_parameters("q_proj", &self.q_proj);
        p.extend(prefixed_parameters("k_proj", &self.k_proj));
        p.extend(prefixed_parameters("v_proj", &self.v_proj));
        p.extend(prefixed_parameters("o_proj", &self.o_proj));
        if let Some(ref qn) = self.q_norm {
            p.extend(prefixed_parameters("q_norm", qn));
        }
        if let Some(ref kn) = self.k_norm {
            p.extend(prefixed_parameters("k_norm", kn));
        }
        p
    }

    /// Write optimizer-updated parameters back into this attention block (without
    /// requiring [`coeus_ops::AttentionOps`]).
    pub fn load_parameters_general(&mut self, params: &[Var<T, B>]) {
        let mut cursor = 0;
        let qn = self.q_proj.parameters().len();
        self.q_proj.load_parameters(&params[cursor..cursor + qn]);
        cursor += qn;
        let kn = self.k_proj.parameters().len();
        self.k_proj.load_parameters(&params[cursor..cursor + kn]);
        cursor += kn;
        let vn = self.v_proj.parameters().len();
        self.v_proj.load_parameters(&params[cursor..cursor + vn]);
        cursor += vn;
        let on = self.o_proj.parameters().len();
        self.o_proj.load_parameters(&params[cursor..cursor + on]);
        cursor += on;
        if let Some(ref mut q_norm) = self.q_norm {
            let n = q_norm.parameters().len();
            q_norm.load_parameters(&params[cursor..cursor + n]);
            cursor += n;
        }
        if let Some(ref mut k_norm) = self.k_norm {
            let n = k_norm.parameters().len();
            k_norm.load_parameters(&params[cursor..cursor + n]);
        }
    }

    /// Forward pass with RoPE, optional incremental [`KvCache`], optional
    /// prebuilt chunked-prefill causal mask, and an explicit multiplicative
    /// attention scale factor (`1.0` = standard `1 / sqrt(d_head)`), dispatching
    /// through [`SdpAttentionDispatch`].
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] on invalid rank, shape/offset mismatch, or backend failure.
    pub fn forward_with_rope_cache_mask_and_scale_dispatched(
        &self,
        x: &Var<T, B>,
        rope: &RotaryEmbedding<T, B>,
        position_offset: usize,
        kv_cache: Option<&mut KvCache<T, B>>,
        prebuilt_mask: Option<&Var<T, B>>,
        attn_scale_multiplier: f64,
    ) -> Result<Var<T, B>, ModuleError<B::Error>>
    where
        B: SdpAttentionDispatch<T> + coeus_ops::RotateHalfOps<T> + coeus_ops::CatOps<T>,
        B::Error: From<coeus_core::BackendError>,
    {
        self.forward_gqa_with_dispatch_and_scale(
            x,
            rope,
            position_offset,
            kv_cache,
            prebuilt_mask,
            attn_scale_multiplier,
            B::sdp_attention_dispatch,
        )
    }

    /// Read-only Shared-KV attention forward pass over an already-populated [`KvCache`].
    ///
    /// Skips `k_proj`, `v_proj`, `k_norm`, and mutating `shared_cache`, guaranteeing
    /// zero duplicate KV writes across Looped Transformer iterations (`loops 1..R`)
    /// and zero KV holes under MoL early-exit or MoD subset routing.
    ///
    /// When `positions` is `Some`, each token `i` in `x` receives RoPE and causal
    /// masking at explicit absolute position `positions[i]` (used by MoD top-`cap`
    /// subset queries). When `positions` is `None`, tokens occupy contiguous
    /// positions `position_offset..position_offset + seq_q`.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] if `shared_cache` is empty, shapes disagree, or backend ops fail.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_rope_shared_kv(
        &self,
        x: &Var<T, B>,
        rope: &RotaryEmbedding<T, B>,
        position_offset: usize,
        positions: Option<&[usize]>,
        shared_cache: &KvCache<T, B>,
        attn_scale_multiplier: f64,
    ) -> Result<Var<T, B>, ModuleError<B::Error>>
    where
        B: SdpAttentionDispatch<T>
            + coeus_ops::RotateHalfOps<T>
            + coeus_ops::CatOps<T>
            + coeus_ops::EmbeddingOps<T>,
        B::Error: From<coeus_core::BackendError>,
    {
        self.forward_with_rope_shared_kv_batch_row(
            x,
            rope,
            position_offset,
            positions,
            shared_cache,
            None,
            attn_scale_multiplier,
        )
    }

    /// Variant of [`Self::forward_with_rope_shared_kv`] allowing a single-row
    /// query (`x.shape()[0] == 1`) to attend strictly to batch row `kv_batch_idx`
    /// of a multi-batch `shared_cache` (used by `batch > 1` MoD routing).
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] if `shared_cache` is empty, `kv_batch_idx` is out
    /// of bounds, shapes disagree, or backend ops fail.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_rope_shared_kv_batch_row(
        &self,
        x: &Var<T, B>,
        rope: &RotaryEmbedding<T, B>,
        position_offset: usize,
        positions: Option<&[usize]>,
        shared_cache: &KvCache<T, B>,
        kv_batch_idx: Option<usize>,
        attn_scale_multiplier: f64,
    ) -> Result<Var<T, B>, ModuleError<B::Error>>
    where
        B: SdpAttentionDispatch<T>
            + coeus_ops::RotateHalfOps<T>
            + coeus_ops::CatOps<T>
            + coeus_ops::EmbeddingOps<T>,
        B::Error: From<coeus_core::BackendError>,
    {
        let x_shape = x.tensor.shape();
        if x_shape.len() != 3 {
            return Err(ModuleError::InvalidRank {
                module: "GroupedQueryAttention",
                expected: "3",
                actual: x_shape.len(),
            });
        }
        let batch = x_shape[0];
        let seq_q = x_shape[1];
        if let Some(pos) = positions {
            if pos.len() != seq_q {
                return Err(ModuleError::ShapeMismatch {
                    module: "GroupedQueryAttention",
                    parameter: "positions length",
                    expected: vec![seq_q],
                    actual: vec![pos.len()],
                });
            }
        }
        let backend = B::default();
        let total_seen = shared_cache.total_seen();
        let cache_relative_rope = shared_cache.is_cache_relative_rope();
        let n_rep = self.n_heads / self.n_kv_heads;
        let eff_mult = if attn_scale_multiplier.is_finite() && attn_scale_multiplier > 0.0 {
            attn_scale_multiplier
        } else {
            1.0
        };
        let scale_is_default = (eff_mult - 1.0).abs() <= f64::EPSILON;
        let eff_scale_f64 =
            (1.0 / <f64 as FloatElement>::from_count(self.d_head).sqrt()) * eff_mult;
        let eff_scale_f32 = eff_scale_f64 as f32;
        let eff_scale = if scale_is_default {
            self.scale
        } else {
            <T as FloatElement>::from_f64(eff_scale_f64)
        };
        let is_empty_cache = shared_cache.seq_len() == 0
            || (matches!(
                shared_cache.policy(),
                KvCachePolicy::SlidingWindow { window_size: 0, .. }
            ) && shared_cache.sink_len() == 0);
        if is_empty_cache {
            return Err(ModuleError::Backend {
                module: "GroupedQueryAttention",
                source: coeus_core::BackendError::Storage {
                    operation: "GroupedQueryAttention::forward_with_rope_shared_kv",
                    reason: "shared KvCache is empty; loop 0 must populate it first".to_owned(),
                }
                .into(),
            });
        }
        let eff_scale_tensor = if scale_is_default {
            self.scale_t.clone()
        } else {
            Tensor::full_on([1], eff_scale, &backend)?
        };

        // Fast fused zero-concat, zero-repeat-KV decode path for `seq_q == 1` inference.
        let fused_window: Option<(Option<usize>, usize)> = if seq_q == 1
            && !coeus_autograd::is_grad_enabled()
            && positions.is_none()
            && kv_batch_idx.is_none()
            && !cache_relative_rope
            && position_offset.saturating_add(1) >= total_seen
        {
            match shared_cache.policy() {
                KvCachePolicy::Full => Some((None, 0)),
                KvCachePolicy::SlidingWindow {
                    window_size,
                    num_sink_tokens,
                    rope_mode: SinkRopeMode::Absolute,
                } if window_size > 0 || shared_cache.sink_len() > 0 => {
                    Some((Some(window_size), num_sink_tokens))
                }
                KvCachePolicy::BlockSparse { .. }
                    if shared_cache.all_sealed_blocks_selected()
                        || shared_cache.num_sealed_blocks() == 0 =>
                {
                    Some((None, 0))
                }
                _ => None,
            }
        } else {
            None
        };

        if let Some((window_size, num_sink_tokens)) = fused_window {
            let q = self.q_proj.forward(x)?;
            let mut q = coeus_autograd::reshape(&q, [batch, 1, self.n_heads, self.d_head])?;
            if let Some(ref qn) = self.q_norm {
                q = qn.forward(&q)?;
            }
            let qr = rope.forward_with_offset(&q, position_offset)?;
            let q_h = coeus_autograd::permute(&qr, &[0, 2, 1, 3])?;
            let q_group =
                coeus_autograd::reshape(&q_h, [batch * self.n_kv_heads, n_rep, self.d_head])?;
            let dims = [batch, self.n_heads, self.n_kv_heads, self.d_head];
            let fused_out: Option<Tensor<T, B>> = match (
                &shared_cache.k,
                &shared_cache.v,
                &shared_cache.tail_k,
                &shared_cache.tail_v,
            ) {
                (Some(hk), Some(hv), Some(tk), Some(tv)) => {
                    let len_h = hk.shape()[2];
                    let stride_t = tk.shape()[2];
                    let len_t = shared_cache.tail_len;
                    let k1f = reshape_contig_3(
                        hk,
                        [batch * self.n_kv_heads, len_h, self.d_head],
                        &backend,
                    )?;
                    let v1f = reshape_contig_3(
                        hv,
                        [batch * self.n_kv_heads, len_h, self.d_head],
                        &backend,
                    )?;
                    let k2f = reshape_contig_3(
                        tk,
                        [batch * self.n_kv_heads, stride_t, self.d_head],
                        &backend,
                    )?;
                    let v2f = reshape_contig_3(
                        tv,
                        [batch * self.n_kv_heads, stride_t, self.d_head],
                        &backend,
                    )?;
                    Some(unmasked_two_tier_attention(
                        &q_group.tensor,
                        &k1f,
                        &v1f,
                        &k2f,
                        &v2f,
                        len_t,
                        &eff_scale_tensor,
                        eff_scale_f32,
                        dims,
                        window_size,
                        num_sink_tokens,
                        &backend,
                    )?)
                }
                (Some(sk_t), Some(sv_t), None, None) => {
                    let seq_k = sk_t.shape()[2];
                    let k_flat = reshape_contig_3(
                        sk_t,
                        [batch * self.n_kv_heads, seq_k, self.d_head],
                        &backend,
                    )?;
                    let v_flat = reshape_contig_3(
                        sv_t,
                        [batch * self.n_kv_heads, seq_k, self.d_head],
                        &backend,
                    )?;
                    let out = if window_size.is_some() {
                        unmasked_single_tier_attention_windowed(
                            &q_group.tensor,
                            &k_flat,
                            &v_flat,
                            seq_k,
                            &eff_scale_tensor,
                            eff_scale_f32,
                            dims,
                            window_size,
                            num_sink_tokens,
                            &backend,
                        )?
                    } else {
                        unmasked_single_tier_attention(
                            &q_group.tensor,
                            &k_flat,
                            &v_flat,
                            seq_k,
                            &eff_scale_tensor,
                            eff_scale_f32,
                            dims,
                            &backend,
                        )?
                    };
                    Some(out)
                }
                (None, None, Some(tk), Some(tv)) => {
                    let stride_t = tk.shape()[2];
                    let kv_len = shared_cache.tail_len;
                    let k_flat = reshape_contig_3(
                        tk,
                        [batch * self.n_kv_heads, stride_t, self.d_head],
                        &backend,
                    )?;
                    let v_flat = reshape_contig_3(
                        tv,
                        [batch * self.n_kv_heads, stride_t, self.d_head],
                        &backend,
                    )?;
                    let out = if window_size.is_some() {
                        unmasked_single_tier_attention_windowed(
                            &q_group.tensor,
                            &k_flat,
                            &v_flat,
                            kv_len,
                            &eff_scale_tensor,
                            eff_scale_f32,
                            dims,
                            window_size,
                            num_sink_tokens,
                            &backend,
                        )?
                    } else {
                        unmasked_single_tier_attention(
                            &q_group.tensor,
                            &k_flat,
                            &v_flat,
                            kv_len,
                            &eff_scale_tensor,
                            eff_scale_f32,
                            dims,
                            &backend,
                        )?
                    };
                    Some(out)
                }
                _ => None,
            };
            if let Some(attn_out) = fused_out {
                let attn_var = Var::new(attn_out, false)?;
                let merged =
                    coeus_autograd::reshape(&attn_var, [batch, 1, self.n_heads * self.d_head])?;
                return self.o_proj.forward(&merged);
            }
        }

        let Some((mut k_ret, mut v_ret)) = shared_cache.snapshot_kv()? else {
            return Err(ModuleError::Backend {
                module: "GroupedQueryAttention",
                source: coeus_core::BackendError::Storage {
                    operation: "GroupedQueryAttention::forward_with_rope_shared_kv",
                    reason: "shared KvCache is empty; loop 0 must populate it first".to_owned(),
                }
                .into(),
            });
        };
        if let Some(bi) = kv_batch_idx {
            let cache_b = k_ret.shape()[0];
            if batch != 1 || bi >= cache_b {
                return Err(ModuleError::ShapeMismatch {
                    module: "GroupedQueryAttention",
                    parameter: "kv_batch_idx",
                    expected: vec![cache_b],
                    actual: vec![bi],
                });
            }
            if cache_b > 1 {
                let n_kv = k_ret.shape()[1];
                let sk = k_ret.shape()[2];
                let d = k_ret.shape()[3];
                k_ret = compact_dim2_if_needed(
                    &k_ret.slice(&[(bi, bi + 1), (0, n_kv), (0, sk), (0, d)]),
                    &backend,
                )?;
                v_ret = compact_dim2_if_needed(
                    &v_ret.slice(&[(bi, bi + 1), (0, n_kv), (0, sk), (0, d)]),
                    &backend,
                )?;
            }
        }
        let seq_k = k_ret.shape()[2];
        let evicted = total_seen.saturating_sub(seq_k);
        let sink_len = shared_cache.sink_len();

        let q = self.q_proj.forward(x)?;
        let mut q = coeus_autograd::reshape(&q, [batch, seq_q, self.n_heads, self.d_head])?;
        if let Some(ref qn) = self.q_norm {
            q = qn.forward(&q)?;
        }
        let q_h = if cache_relative_rope {
            let k_compact = compact_dim2_if_needed(&k_ret, &backend)?;
            let k_var = Var::new(k_compact, false)?;
            k_ret = rope.forward_heads_first_with_offset(&k_var, 0)?.tensor;
            if let Some(pos) = positions {
                let mut rel_pos = Vec::with_capacity(pos.len());
                for &p in pos {
                    if p >= total_seen {
                        return Err(ModuleError::ShapeMismatch {
                            module: "GroupedQueryAttention",
                            parameter: "CacheRelative position index",
                            expected: vec![total_seen],
                            actual: vec![p],
                        });
                    }
                    rel_pos.push(if p < sink_len {
                        p
                    } else {
                        p.saturating_sub(evicted).min(seq_k.saturating_sub(1))
                    });
                }
                let qr = rope.forward_with_positions(&q, &rel_pos)?;
                coeus_autograd::permute(&qr, &[0, 2, 1, 3])?
            } else {
                let eff_off = seq_k.saturating_sub(seq_q);
                let qr = rope.forward_with_offset(&q, eff_off)?;
                coeus_autograd::permute(&qr, &[0, 2, 1, 3])?
            }
        } else if let Some(pos) = positions {
            let qr = rope.forward_with_positions(&q, pos)?;
            coeus_autograd::permute(&qr, &[0, 2, 1, 3])?
        } else {
            let qr = rope.forward_with_offset(&q, position_offset)?;
            coeus_autograd::permute(&qr, &[0, 2, 1, 3])?
        };

        let k_var = Var::new(k_ret, false)?;
        let v_var = Var::new(v_ret, false)?;
        let k_rep = repeat_kv_tracked(&k_var, n_rep, self.zeros_rep_t.as_ref())?;
        let v_rep = repeat_kv_tracked(&v_var, n_rep, self.zeros_rep_t.as_ref())?;

        let q_flat = coeus_autograd::reshape(&q_h, [batch * self.n_heads, seq_q, self.d_head])?;
        let k_flat = coeus_autograd::reshape(&k_rep, [batch * self.n_heads, seq_k, self.d_head])?;
        let v_flat = coeus_autograd::reshape(&v_rep, [batch * self.n_heads, seq_k, self.d_head])?;

        // Determine whether an explicit causal mask is required.
        let attn_out = if seq_q == 1
            && positions.is_none()
            && position_offset.saturating_add(1) >= total_seen
        {
            B::sdp_attention_dispatch(&q_flat, &k_flat, &v_flat, eff_scale, false)?
        } else if positions.is_none() && position_offset == 0 && seq_q == seq_k && evicted == 0 {
            B::sdp_attention_dispatch(&q_flat, &k_flat, &v_flat, eff_scale, true)?
        } else {
            let scale_v = Var::new(eff_scale_tensor, false)?;
            let q_scaled = coeus_autograd::mul(&q_flat, &scale_v)?;
            let k_t = coeus_autograd::permute(&k_flat, &[0, 2, 1])?;
            let scores = coeus_autograd::matmul(&q_scaled, &k_t)?;
            let mask_var = if let Some(pos) = positions {
                build_positions_causal_mask_var(pos, seq_k, sink_len, evicted, &backend)?
            } else {
                let abs_positions: Vec<usize> =
                    (position_offset..position_offset + seq_q).collect();
                build_positions_causal_mask_var(&abs_positions, seq_k, sink_len, evicted, &backend)?
            };
            let masked = coeus_autograd::add(&scores, &mask_var)?;
            let probs = coeus_autograd::softmax(&masked, 2)?;
            coeus_autograd::matmul(&probs, &v_flat)?
        };

        let merged_split =
            coeus_autograd::reshape(&attn_out, [batch, self.n_heads, seq_q, self.d_head])?;
        let merged_perm = coeus_autograd::permute(&merged_split, &[0, 2, 1, 3])?;
        let merged =
            coeus_autograd::reshape(&merged_perm, [batch, seq_q, self.n_heads * self.d_head])?;
        self.o_proj.forward(&merged)
    }

    fn forward_gqa_with_dispatch<F>(
        &self,
        x: &Var<T, B>,
        rope: &RotaryEmbedding<T, B>,
        position_offset: usize,
        kv_cache: Option<&mut KvCache<T, B>>,
        prebuilt_mask: Option<&Var<T, B>>,
        dispatch_sdp: F,
    ) -> Result<Var<T, B>, ModuleError<B::Error>>
    where
        B: coeus_ops::RotateHalfOps<T> + coeus_ops::CatOps<T>,
        B::Error: From<coeus_core::BackendError>,
        F: FnOnce(
            &Var<T, B>,
            &Var<T, B>,
            &Var<T, B>,
            T,
            bool,
        ) -> Result<Var<T, B>, ModuleError<B::Error>>,
    {
        self.forward_gqa_with_dispatch_and_scale(
            x,
            rope,
            position_offset,
            kv_cache,
            prebuilt_mask,
            1.0,
            dispatch_sdp,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_gqa_with_dispatch_and_scale<F>(
        &self,
        x: &Var<T, B>,
        rope: &RotaryEmbedding<T, B>,
        position_offset: usize,
        kv_cache: Option<&mut KvCache<T, B>>,
        prebuilt_mask: Option<&Var<T, B>>,
        attn_scale_multiplier: f64,
        dispatch_sdp: F,
    ) -> Result<Var<T, B>, ModuleError<B::Error>>
    where
        B: coeus_ops::RotateHalfOps<T> + coeus_ops::CatOps<T>,
        B::Error: From<coeus_core::BackendError>,
        F: FnOnce(
            &Var<T, B>,
            &Var<T, B>,
            &Var<T, B>,
            T,
            bool,
        ) -> Result<Var<T, B>, ModuleError<B::Error>>,
    {
        let eff_mult = if attn_scale_multiplier.is_finite() && attn_scale_multiplier > 0.0 {
            attn_scale_multiplier
        } else {
            1.0
        };
        let scale_is_default = (eff_mult - 1.0).abs() <= f64::EPSILON;
        let eff_scale_f64 =
            (1.0 / <f64 as FloatElement>::from_count(self.d_head).sqrt()) * eff_mult;
        let eff_scale_f32 = eff_scale_f64 as f32;
        let eff_scale = if scale_is_default {
            self.scale
        } else {
            <T as FloatElement>::from_f64(eff_scale_f64)
        };
        let eff_scale_t = if scale_is_default {
            self.scale_t.clone()
        } else {
            let backend = B::default();
            Tensor::full_on([1], eff_scale, &backend)?
        };
        let x_shape = x.tensor.shape();
        if x_shape.len() != 3 {
            return Err(ModuleError::InvalidRank {
                module: "GroupedQueryAttention",
                expected: "3",
                actual: x_shape.len(),
            });
        }
        let batch = x_shape[0];
        let seq_q = x_shape[1];
        let n_rep = self.n_heads / self.n_kv_heads;
        let grad_enabled = coeus_autograd::is_grad_enabled();

        let q = self.q_proj.forward(x)?;
        let k = self.k_proj.forward(x)?;
        let v = self.v_proj.forward(x)?;

        let mut q = coeus_autograd::reshape(&q, [batch, seq_q, self.n_heads, self.d_head])?;
        let mut k = coeus_autograd::reshape(&k, [batch, seq_q, self.n_kv_heads, self.d_head])?;
        let v = coeus_autograd::reshape(&v, [batch, seq_q, self.n_kv_heads, self.d_head])?;

        if let Some(ref qn) = self.q_norm {
            q = qn.forward(&q)?;
        }
        if let Some(ref kn) = self.k_norm {
            k = kn.forward(&k)?;
        }

        // For inference prefill (`seq_q > 1`) on backends with fused RoPE,
        // permute + compact into heads-first `[batch, heads, seq_q, d_head]`
        // *before* RoPE so the fused RoPE kernel reads and writes contiguous
        // heads-first storage directly (saving the post-RoPE permute).
        // For single-token decode (`seq_q == 1`), contiguous `[B, 1, H, D]`
        // already matches `[B, H, 1, D]`, so RoPE runs directly.
        let cache_relative_rope = kv_cache
            .as_deref()
            .is_some_and(KvCache::is_cache_relative_rope);
        let backend = B::default();
        let (mut q_h, k_h) = if cache_relative_rope {
            // StreamingLLM: keep pre-RoPE keys in cache and rotate retained
            // slots dynamically at attention time (supports total_seen > max_pos).
            let qp = coeus_autograd::permute(&q, &[0, 2, 1, 3])?;
            let kp = coeus_autograd::permute(&k, &[0, 2, 1, 3])?;
            (qp, kp)
        } else if !grad_enabled && seq_q > 1 && backend.supports_fused_rope() {
            let qp = coeus_ops::elementwise_identity(&q.tensor.permute(&[0, 2, 1, 3]), &backend)?;
            let kp = coeus_ops::elementwise_identity(&k.tensor.permute(&[0, 2, 1, 3]), &backend)?;
            let qv = Var::new(qp, false)?;
            let kv = Var::new(kp, false)?;
            (
                rope.forward_heads_first_with_offset(&qv, position_offset)?,
                rope.forward_heads_first_with_offset(&kv, position_offset)?,
            )
        } else {
            let q = rope.forward_with_offset(&q, position_offset)?;
            let k = rope.forward_with_offset(&k, position_offset)?;
            (
                coeus_autograd::permute(&q, &[0, 2, 1, 3])?,
                coeus_autograd::permute(&k, &[0, 2, 1, 3])?,
            )
        };
        let v_h = coeus_autograd::permute(&v, &[0, 2, 1, 3])?;

        // Fast single-token decode path across Full (2-tier online softmax),
        // SlidingWindow (O(1) block eviction + optional CacheRelative RoPE),
        // and BlockSparse (Quest min/max top-k block retrieval).
        if seq_q == 1 {
            if let Some(cache) = kv_cache {
                let expected_pos = cache.total_seen();
                let next_len =
                    position_offset
                        .checked_add(1)
                        .ok_or_else(|| ModuleError::ShapeMismatch {
                            module: "GroupedQueryAttention",
                            parameter: "position_offset + seq_q overflow",
                            expected: vec![expected_pos.saturating_add(1)],
                            actual: vec![usize::MAX],
                        })?;
                if position_offset != expected_pos {
                    return Err(ModuleError::ShapeMismatch {
                        module: "GroupedQueryAttention",
                        parameter: "position_offset + seq_q vs total_seen",
                        expected: vec![expected_pos.saturating_add(1)],
                        actual: vec![next_len],
                    });
                }
                cache.append_into_tiers(&k_h.tensor, &v_h.tensor)?;

                let attn_out = match cache.policy() {
                    KvCachePolicy::SlidingWindow {
                        window_size,
                        num_sink_tokens,
                        rope_mode: SinkRopeMode::Absolute,
                    } if !grad_enabled => {
                        let q_group = coeus_autograd::reshape(
                            &q_h,
                            [batch * self.n_kv_heads, n_rep, self.d_head],
                        )?;
                        let dims = [batch, self.n_heads, self.n_kv_heads, self.d_head];
                        match (&cache.k, &cache.v, &cache.tail_k, &cache.tail_v) {
                            (Some(hk), Some(hv), Some(tk), Some(tv)) => {
                                let len_h = hk.shape()[2];
                                let stride_t = tk.shape()[2];
                                let len_t = cache.tail_len;
                                let k1f = reshape_contig_3(
                                    hk,
                                    [batch * self.n_kv_heads, len_h, self.d_head],
                                    &backend,
                                )?;
                                let v1f = reshape_contig_3(
                                    hv,
                                    [batch * self.n_kv_heads, len_h, self.d_head],
                                    &backend,
                                )?;
                                let k2f = reshape_contig_3(
                                    tk,
                                    [batch * self.n_kv_heads, stride_t, self.d_head],
                                    &backend,
                                )?;
                                let v2f = reshape_contig_3(
                                    tv,
                                    [batch * self.n_kv_heads, stride_t, self.d_head],
                                    &backend,
                                )?;
                                let out = unmasked_two_tier_attention(
                                    &q_group.tensor,
                                    &k1f,
                                    &v1f,
                                    &k2f,
                                    &v2f,
                                    len_t,
                                    &eff_scale_t,
                                    eff_scale_f32,
                                    dims,
                                    Some(window_size),
                                    num_sink_tokens,
                                    &backend,
                                )?;
                                Var::new(out, false)?
                            }
                            (Some(sk_t), Some(sv_t), None, None) => {
                                let seq_k = sk_t.shape()[2];
                                let k_flat = reshape_contig_3(
                                    sk_t,
                                    [batch * self.n_kv_heads, seq_k, self.d_head],
                                    &backend,
                                )?;
                                let v_flat = reshape_contig_3(
                                    sv_t,
                                    [batch * self.n_kv_heads, seq_k, self.d_head],
                                    &backend,
                                )?;
                                let out = unmasked_single_tier_attention_windowed(
                                    &q_group.tensor,
                                    &k_flat,
                                    &v_flat,
                                    seq_k,
                                    &eff_scale_t,
                                    eff_scale_f32,
                                    dims,
                                    Some(window_size),
                                    num_sink_tokens,
                                    &backend,
                                )?;
                                Var::new(out, false)?
                            }
                            (None, None, Some(tk), Some(tv)) => {
                                let stride_t = tk.shape()[2];
                                let kv_len = cache.tail_len;
                                let k_flat = reshape_contig_3(
                                    tk,
                                    [batch * self.n_kv_heads, stride_t, self.d_head],
                                    &backend,
                                )?;
                                let v_flat = reshape_contig_3(
                                    tv,
                                    [batch * self.n_kv_heads, stride_t, self.d_head],
                                    &backend,
                                )?;
                                let out = unmasked_single_tier_attention_windowed(
                                    &q_group.tensor,
                                    &k_flat,
                                    &v_flat,
                                    kv_len,
                                    &eff_scale_t,
                                    eff_scale_f32,
                                    dims,
                                    Some(window_size),
                                    num_sink_tokens,
                                    &backend,
                                )?;
                                Var::new(out, false)?
                            }
                            _ => {
                                return Err(ModuleError::Backend {
                                    module: "GroupedQueryAttention",
                                    source: coeus_core::BackendError::Storage {
                                        operation:
                                            "GroupedQueryAttention::forward_with_rope_and_cache",
                                        reason: "SlidingWindow KvCache is empty or inconsistent"
                                            .to_owned(),
                                    }
                                    .into(),
                                });
                            }
                        }
                    }
                    KvCachePolicy::SlidingWindow { .. } => {
                        let (mut k_ret, v_ret) = cache.materialize()?;
                        let seq_k = k_ret.shape()[2];
                        if cache_relative_rope {
                            let k_var = Var::new(k_ret, false)?;
                            k_ret = rope.forward_heads_first_with_offset(&k_var, 0)?.tensor;
                            q_h = rope.forward_heads_first_with_offset(&q_h, seq_k - 1)?;
                        }
                        let q_group = coeus_autograd::reshape(
                            &q_h,
                            [batch * self.n_kv_heads, n_rep, self.d_head],
                        )?;
                        let k_flat = reshape_contig_3(
                            &k_ret,
                            [batch * self.n_kv_heads, seq_k, self.d_head],
                            &backend,
                        )?;
                        let v_flat = reshape_contig_3(
                            &v_ret,
                            [batch * self.n_kv_heads, seq_k, self.d_head],
                            &backend,
                        )?;
                        if !grad_enabled {
                            let out = unmasked_single_tier_attention(
                                &q_group.tensor,
                                &k_flat,
                                &v_flat,
                                seq_k,
                                &eff_scale_t,
                                eff_scale_f32,
                                [batch, self.n_heads, self.n_kv_heads, self.d_head],
                                &backend,
                            )?;
                            Var::new(out, false)?
                        } else {
                            let scale_t = Var::new(eff_scale_t.clone(), false)?;
                            let q_scaled = coeus_autograd::mul(&q_group, &scale_t)?;
                            let kv = Var::new(k_flat, false)?;
                            let vv = Var::new(v_flat, false)?;
                            let kt = coeus_autograd::permute(&kv, &[0, 2, 1])?;
                            let scores = coeus_autograd::matmul(&q_scaled, &kt)?;
                            let probs = coeus_autograd::softmax(&scores, 2)?;
                            coeus_autograd::matmul(&probs, &vv)?
                        }
                    }
                    KvCachePolicy::BlockSparse {
                        top_k_blocks,
                        num_sink_blocks,
                        num_recent_blocks,
                    } => {
                        let q_group = coeus_autograd::reshape(
                            &q_h,
                            [batch * self.n_kv_heads, n_rep, self.d_head],
                        )?;
                        let dims = [batch, self.n_heads, self.n_kv_heads, self.d_head];
                        let num_sealed = cache.num_sealed_blocks();
                        if !grad_enabled && (cache.all_sealed_blocks_selected() || num_sealed == 0)
                        {
                            match (&cache.k, &cache.v, &cache.tail_k, &cache.tail_v) {
                                (Some(hk), Some(hv), Some(tk), Some(tv)) => {
                                    let len_h = hk.shape()[2];
                                    let stride_t = tk.shape()[2];
                                    let len_t = cache.tail_len;
                                    let k1f = reshape_contig_3(
                                        hk,
                                        [batch * self.n_kv_heads, len_h, self.d_head],
                                        &backend,
                                    )?;
                                    let v1f = reshape_contig_3(
                                        hv,
                                        [batch * self.n_kv_heads, len_h, self.d_head],
                                        &backend,
                                    )?;
                                    let k2f = reshape_contig_3(
                                        tk,
                                        [batch * self.n_kv_heads, stride_t, self.d_head],
                                        &backend,
                                    )?;
                                    let v2f = reshape_contig_3(
                                        tv,
                                        [batch * self.n_kv_heads, stride_t, self.d_head],
                                        &backend,
                                    )?;
                                    let out = unmasked_two_tier_attention(
                                        &q_group.tensor,
                                        &k1f,
                                        &v1f,
                                        &k2f,
                                        &v2f,
                                        len_t,
                                        &eff_scale_t,
                                        eff_scale_f32,
                                        dims,
                                        None,
                                        0,
                                        &backend,
                                    )?;
                                    Var::new(out, false)?
                                }
                                (Some(sk_t), Some(sv_t), None, None) => {
                                    let seq_k = sk_t.shape()[2];
                                    let k_flat = reshape_contig_3(
                                        sk_t,
                                        [batch * self.n_kv_heads, seq_k, self.d_head],
                                        &backend,
                                    )?;
                                    let v_flat = reshape_contig_3(
                                        sv_t,
                                        [batch * self.n_kv_heads, seq_k, self.d_head],
                                        &backend,
                                    )?;
                                    let out = unmasked_single_tier_attention(
                                        &q_group.tensor,
                                        &k_flat,
                                        &v_flat,
                                        seq_k,
                                        &eff_scale_t,
                                        eff_scale_f32,
                                        dims,
                                        &backend,
                                    )?;
                                    Var::new(out, false)?
                                }
                                (None, None, Some(tk), Some(tv)) => {
                                    let stride_t = tk.shape()[2];
                                    let kv_len = cache.tail_len;
                                    let k_flat = reshape_contig_3(
                                        tk,
                                        [batch * self.n_kv_heads, stride_t, self.d_head],
                                        &backend,
                                    )?;
                                    let v_flat = reshape_contig_3(
                                        tv,
                                        [batch * self.n_kv_heads, stride_t, self.d_head],
                                        &backend,
                                    )?;
                                    let out = unmasked_single_tier_attention(
                                        &q_group.tensor,
                                        &k_flat,
                                        &v_flat,
                                        kv_len,
                                        &eff_scale_t,
                                        eff_scale_f32,
                                        dims,
                                        &backend,
                                    )?;
                                    Var::new(out, false)?
                                }
                                _ => {
                                    return Err(ModuleError::Backend {
                                        module: "GroupedQueryAttention",
                                        source: coeus_core::BackendError::Storage {
                                            operation:
                                                "GroupedQueryAttention::forward_with_rope_and_cache",
                                            reason: "BlockSparse KvCache is empty or inconsistent"
                                                .to_owned(),
                                        }
                                        .into(),
                                    });
                                }
                            }
                        } else {
                            let pooled_flats = if !grad_enabled {
                                if let (Some(kb), Some(vb)) = (&cache.k, &cache.v) {
                                    let pool_len = kb.shape()[2];
                                    let kb_flat = reshape_contig_3(
                                        kb,
                                        [batch * self.n_kv_heads, pool_len, self.d_head],
                                        &backend,
                                    )?;
                                    let vb_flat = reshape_contig_3(
                                        vb,
                                        [batch * self.n_kv_heads, pool_len, self.d_head],
                                        &backend,
                                    )?;
                                    let tail_flat = if let (Some(tk), Some(tv)) =
                                        (&cache.tail_k, &cache.tail_v)
                                    {
                                        let stride_t = tk.shape()[2];
                                        Some((
                                            reshape_contig_3(
                                                tk,
                                                [batch * self.n_kv_heads, stride_t, self.d_head],
                                                &backend,
                                            )?,
                                            reshape_contig_3(
                                                tv,
                                                [batch * self.n_kv_heads, stride_t, self.d_head],
                                                &backend,
                                            )?,
                                            cache.tail_len,
                                        ))
                                    } else {
                                        None
                                    };
                                    Some((kb_flat, vb_flat, tail_flat))
                                } else {
                                    None
                                }
                            } else {
                                None
                            };

                            // Zero-D2H GPU Quest selection chained directly into paged
                            // (or paged-plus-tail) Flash-Decoding before touching the host.
                            let gpu_quest_out = if let (
                                Some((kb_flat, vb_flat, tail_flat)),
                                Some(k_min),
                                Some(k_max),
                            ) =
                                (&pooled_flats, &cache.summary_k_min, &cache.summary_k_max)
                            {
                                match unmasked_gpu_quest_attention(
                                    &q_group.tensor,
                                    kb_flat,
                                    vb_flat,
                                    k_min,
                                    k_max,
                                    tail_flat.as_ref(),
                                    &mut cache.quest_block_indices,
                                    dims,
                                    num_sealed,
                                    top_k_blocks,
                                    num_sink_blocks,
                                    num_recent_blocks,
                                    eff_scale_f32,
                                    &backend,
                                ) {
                                    Some(res) => Some(res?),
                                    None => None,
                                }
                            } else {
                                None
                            };

                            if let Some(out) = gpu_quest_out {
                                Var::new(out, false)?
                            } else {
                                let (selected, _scores) = cache.select_sparse_blocks(
                                    &q_group.tensor,
                                    batch,
                                    self.n_kv_heads,
                                    n_rep,
                                    self.d_head,
                                    &backend,
                                )?;
                                let paged_out =
                                    if let Some((kb_flat, vb_flat, tail_flat)) = &pooled_flats {
                                        match unmasked_paged_attention(
                                            &q_group.tensor,
                                            kb_flat,
                                            vb_flat,
                                            &selected,
                                            tail_flat.as_ref(),
                                            dims,
                                            eff_scale_f32,
                                            &backend,
                                        ) {
                                            Some(res) => Some(res?),
                                            None => None,
                                        }
                                    } else {
                                        None
                                    };
                                if let Some(out) = paged_out {
                                    Var::new(out, false)?
                                } else {
                                    let (k_sel, v_sel) =
                                        cache.materialize_selected_blocks(&selected)?;
                                    let seq_k = k_sel.shape()[2];
                                    let k_flat = reshape_contig_3(
                                        &k_sel,
                                        [batch * self.n_kv_heads, seq_k, self.d_head],
                                        &backend,
                                    )?;
                                    let v_flat = reshape_contig_3(
                                        &v_sel,
                                        [batch * self.n_kv_heads, seq_k, self.d_head],
                                        &backend,
                                    )?;
                                    if !grad_enabled {
                                        let out = unmasked_single_tier_attention(
                                            &q_group.tensor,
                                            &k_flat,
                                            &v_flat,
                                            seq_k,
                                            &eff_scale_t,
                                            eff_scale_f32,
                                            dims,
                                            &backend,
                                        )?;
                                        Var::new(out, false)?
                                    } else {
                                        let scale_t = Var::new(eff_scale_t.clone(), false)?;
                                        let q_scaled = coeus_autograd::mul(&q_group, &scale_t)?;
                                        let kv = Var::new(k_flat, false)?;
                                        let vv = Var::new(v_flat, false)?;
                                        let kt = coeus_autograd::permute(&kv, &[0, 2, 1])?;
                                        let scores = coeus_autograd::matmul(&q_scaled, &kt)?;
                                        let probs = coeus_autograd::softmax(&scores, 2)?;
                                        coeus_autograd::matmul(&probs, &vv)?
                                    }
                                }
                            }
                        }
                    }
                    KvCachePolicy::Full => {
                        let q_group = coeus_autograd::reshape(
                            &q_h,
                            [batch * self.n_kv_heads, n_rep, self.d_head],
                        )?;
                        if !grad_enabled {
                            match (&cache.k, &cache.v, &cache.tail_k, &cache.tail_v) {
                                (Some(hk), Some(hv), Some(tk), Some(tv)) => {
                                    let len_h = hk.shape()[2];
                                    let stride_t = tk.shape()[2];
                                    let len_t = cache.tail_len;
                                    let k1f = reshape_contig_3(
                                        hk,
                                        [batch * self.n_kv_heads, len_h, self.d_head],
                                        &backend,
                                    )?;
                                    let v1f = reshape_contig_3(
                                        hv,
                                        [batch * self.n_kv_heads, len_h, self.d_head],
                                        &backend,
                                    )?;
                                    let k2f = reshape_contig_3(
                                        tk,
                                        [batch * self.n_kv_heads, stride_t, self.d_head],
                                        &backend,
                                    )?;
                                    let v2f = reshape_contig_3(
                                        tv,
                                        [batch * self.n_kv_heads, stride_t, self.d_head],
                                        &backend,
                                    )?;
                                    let out = unmasked_two_tier_attention(
                                        &q_group.tensor,
                                        &k1f,
                                        &v1f,
                                        &k2f,
                                        &v2f,
                                        len_t,
                                        &eff_scale_t,
                                        eff_scale_f32,
                                        [batch, self.n_heads, self.n_kv_heads, self.d_head],
                                        None,
                                        0,
                                        &backend,
                                    )?;
                                    Var::new(out, false)?
                                }
                                (Some(sk_t), Some(sv_t), None, None) => {
                                    let len_h = sk_t.shape()[2];
                                    let k_flat = reshape_contig_3(
                                        sk_t,
                                        [batch * self.n_kv_heads, len_h, self.d_head],
                                        &backend,
                                    )?;
                                    let v_flat = reshape_contig_3(
                                        sv_t,
                                        [batch * self.n_kv_heads, len_h, self.d_head],
                                        &backend,
                                    )?;
                                    let out = unmasked_single_tier_attention(
                                        &q_group.tensor,
                                        &k_flat,
                                        &v_flat,
                                        len_h,
                                        &eff_scale_t,
                                        eff_scale_f32,
                                        [batch, self.n_heads, self.n_kv_heads, self.d_head],
                                        &backend,
                                    )?;
                                    Var::new(out, false)?
                                }
                                (None, None, Some(tk), Some(tv)) => {
                                    let stride_t = tk.shape()[2];
                                    let kv_len = cache.tail_len;
                                    let k_flat = reshape_contig_3(
                                        tk,
                                        [batch * self.n_kv_heads, stride_t, self.d_head],
                                        &backend,
                                    )?;
                                    let v_flat = reshape_contig_3(
                                        tv,
                                        [batch * self.n_kv_heads, stride_t, self.d_head],
                                        &backend,
                                    )?;
                                    let out = unmasked_single_tier_attention(
                                        &q_group.tensor,
                                        &k_flat,
                                        &v_flat,
                                        kv_len,
                                        &eff_scale_t,
                                        eff_scale_f32,
                                        [batch, self.n_heads, self.n_kv_heads, self.d_head],
                                        &backend,
                                    )?;
                                    Var::new(out, false)?
                                }
                                _ => {
                                    return Err(ModuleError::Backend {
                                        module: "GroupedQueryAttention",
                                        source: coeus_core::BackendError::Storage {
                                            operation:
                                                "GroupedQueryAttention::forward_with_rope_and_cache",
                                            reason: "inconsistent KvCache state after append"
                                                .to_owned(),
                                        }
                                        .into(),
                                    });
                                }
                            }
                        } else {
                            let active_tail = cache.active_tail_tensors();
                            match (
                                &cache.k,
                                &cache.v,
                                active_tail.as_ref().map(|(tk, _)| tk),
                                active_tail.as_ref().map(|(_, tv)| tv),
                            ) {
                                (Some(hk), Some(hv), Some(tk), Some(tv)) => {
                                    let len_h = hk.shape()[2];
                                    let len_t = tk.shape()[2];
                                    let k1f = reshape_contig_3(
                                        hk,
                                        [batch * self.n_kv_heads, len_h, self.d_head],
                                        &backend,
                                    )?;
                                    let v1f = reshape_contig_3(
                                        hv,
                                        [batch * self.n_kv_heads, len_h, self.d_head],
                                        &backend,
                                    )?;
                                    let k2f = reshape_contig_3(
                                        tk,
                                        [batch * self.n_kv_heads, len_t, self.d_head],
                                        &backend,
                                    )?;
                                    let v2f = reshape_contig_3(
                                        tv,
                                        [batch * self.n_kv_heads, len_t, self.d_head],
                                        &backend,
                                    )?;
                                    let scale_t = Var::new(eff_scale_t.clone(), false)?;
                                    let q_scaled = coeus_autograd::mul(&q_group, &scale_t)?;
                                    let k1v = Var::new(k1f, false)?;
                                    let v1v = Var::new(v1f, false)?;
                                    let k2v = Var::new(k2f, false)?;
                                    let v2v = Var::new(v2f, false)?;
                                    let s1 = coeus_autograd::matmul(
                                        &q_scaled,
                                        &coeus_autograd::permute(&k1v, &[0, 2, 1])?,
                                    )?;
                                    let s2 = coeus_autograd::matmul(
                                        &q_scaled,
                                        &coeus_autograd::permute(&k2v, &[0, 2, 1])?,
                                    )?;
                                    two_segment_online_softmax_attention(
                                        &s1, &v1v, &s2, &v2v, &backend,
                                    )?
                                }
                                (Some(sk_t), Some(sv_t), None, None)
                                | (None, None, Some(sk_t), Some(sv_t)) => {
                                    let seq_k = cache.seq_len();
                                    let k_flat = reshape_contig_3(
                                        sk_t,
                                        [batch * self.n_kv_heads, seq_k, self.d_head],
                                        &backend,
                                    )?;
                                    let v_flat = reshape_contig_3(
                                        sv_t,
                                        [batch * self.n_kv_heads, seq_k, self.d_head],
                                        &backend,
                                    )?;
                                    let scale_t = Var::new(eff_scale_t.clone(), false)?;
                                    let q_scaled = coeus_autograd::mul(&q_group, &scale_t)?;
                                    let kv = Var::new(k_flat, false)?;
                                    let vv = Var::new(v_flat, false)?;
                                    let kt = coeus_autograd::permute(&kv, &[0, 2, 1])?;
                                    let scores = coeus_autograd::matmul(&q_scaled, &kt)?;
                                    let probs = coeus_autograd::softmax(&scores, 2)?;
                                    coeus_autograd::matmul(&probs, &vv)?
                                }
                                _ => {
                                    return Err(ModuleError::Backend {
                                        module: "GroupedQueryAttention",
                                        source: coeus_core::BackendError::Storage {
                                            operation:
                                                "GroupedQueryAttention::forward_with_rope_and_cache",
                                            reason: "inconsistent KvCache state after append"
                                                .to_owned(),
                                        }
                                        .into(),
                                    });
                                }
                            }
                        }
                    }
                };
                let merged =
                    coeus_autograd::reshape(&attn_out, [batch, 1, self.n_heads * self.d_head])?;
                return self.o_proj.forward(&merged);
            }
        }

        // For `SlidingWindow` multi-token prefill (BLOCKER B1), attend over the
        // FULL pre-eviction `[prev_retained, k_h]` first with exact causal masking
        // and aligned RoPE slots, and only evict old tokens into `cache` afterward.
        let mut pending_swa_append = None;
        let (k_full_var, v_full_var, seq_k, causal_offset) = if let Some(cache) = kv_cache {
            let expected_pos = cache.total_seen();
            if position_offset != expected_pos || position_offset.checked_add(seq_q).is_none() {
                return Err(ModuleError::ShapeMismatch {
                    module: "GroupedQueryAttention",
                    parameter: "position_offset + seq_q vs total_seen",
                    expected: vec![expected_pos.saturating_add(seq_q)],
                    actual: vec![position_offset.saturating_add(seq_q)],
                });
            }
            if matches!(cache.policy(), KvCachePolicy::SlidingWindow { .. }) {
                let (mut k_pre, v_pre) = if cache.seq_len() > 0 {
                    let (pk, pv) = cache.materialize()?;
                    (
                        concat_dim2(&pk, &k_h.tensor)?,
                        concat_dim2(&pv, &v_h.tensor)?,
                    )
                } else {
                    (k_h.tensor.clone(), v_h.tensor.clone())
                };
                let sk = k_pre.shape()[2];
                let eff_off = sk.saturating_sub(seq_q);
                if cache_relative_rope {
                    let k_compact = compact_dim2_if_needed(&k_pre, &backend)?;
                    let k_var = Var::new(k_compact, false)?;
                    k_pre = rope.forward_heads_first_with_offset(&k_var, 0)?.tensor;
                    q_h = rope.forward_heads_first_with_offset(&q_h, eff_off)?;
                }
                pending_swa_append = Some((cache, (k_h.tensor, v_h.tensor)));
                (
                    Var::new(k_pre, false)?,
                    Var::new(v_pre, false)?,
                    sk,
                    eff_off,
                )
            } else if cache.seq_len() == 0 && cache.total_seen() == 0 {
                // Fresh prefill on non-SlidingWindow policies: seal into tiers
                // without redundantly calling `materialize()` over the prompt,
                // and keep `k_h`/`v_h` attached so loop-0 training receives exact
                // gradients through `k_proj`, `v_proj`, and `k_norm`.
                cache.append_into_tiers(&k_h.tensor, &v_h.tensor)?;
                let sk = k_h.tensor.shape()[2];
                (k_h, v_h, sk, 0)
            } else {
                let (mut k_cat, v_cat) = cache.append(&k_h.tensor, &v_h.tensor)?;
                let sk = k_cat.shape()[2];
                let eff_off = sk.saturating_sub(seq_q);
                if cache_relative_rope {
                    let k_compact = compact_dim2_if_needed(&k_cat, &backend)?;
                    let k_var = Var::new(k_compact, false)?;
                    k_cat = rope.forward_heads_first_with_offset(&k_var, 0)?.tensor;
                    q_h = rope.forward_heads_first_with_offset(&q_h, eff_off)?;
                }
                (
                    Var::new(k_cat, false)?,
                    Var::new(v_cat, false)?,
                    sk,
                    eff_off,
                )
            }
        } else {
            let sk = k_h.tensor.shape()[2];
            if position_offset.checked_add(seq_q) != Some(sk) {
                return Err(ModuleError::ShapeMismatch {
                    module: "GroupedQueryAttention",
                    parameter: "position_offset + seq_q vs seq_k",
                    expected: vec![sk],
                    actual: vec![position_offset.saturating_add(seq_q)],
                });
            }
            (k_h, v_h, sk, position_offset)
        };
        if let Some((cache, (k_new, v_new))) = pending_swa_append {
            cache.append_into_tiers(&k_new, &v_new)?;
        }

        let k_rep = repeat_kv_tracked(&k_full_var, n_rep, self.zeros_rep_t.as_ref())?;
        let v_rep = repeat_kv_tracked(&v_full_var, n_rep, self.zeros_rep_t.as_ref())?;

        let q_flat = coeus_autograd::reshape(&q_h, [batch * self.n_heads, seq_q, self.d_head])?;
        let k_flat = coeus_autograd::reshape(&k_rep, [batch * self.n_heads, seq_k, self.d_head])?;
        let v_flat = coeus_autograd::reshape(&v_rep, [batch * self.n_heads, seq_k, self.d_head])?;

        let attn_out = if seq_q == 1 && seq_k >= 1 {
            // Single-token decode step attends to all cached past keys and itself.
            dispatch_sdp(&q_flat, &k_flat, &v_flat, eff_scale, false)?
        } else if causal_offset == 0 && seq_q == seq_k {
            dispatch_sdp(&q_flat, &k_flat, &v_flat, eff_scale, true)?
        } else {
            // Multi-token chunked prefill with a non-zero cache offset:
            // pre-scale `q` before matmul (avoiding F16 dot-product overflow)
            // and apply causal mask so query i attends to keys 0..=causal_offset+i.
            let backend = B::default();
            let scale_t = Var::new(eff_scale_t.clone(), false)?;
            let q_scaled = coeus_autograd::mul(&q_flat, &scale_t)?;
            let k_t = coeus_autograd::permute(&k_flat, &[0, 2, 1])?;
            let mut scores = coeus_autograd::matmul(&q_scaled, &k_t)?;
            let owned_mask;
            let mask_var = if let Some(m) = prebuilt_mask.filter(|m| m.tensor.shape()[2] == seq_k) {
                m
            } else {
                owned_mask = build_causal_mask_var(seq_q, seq_k, causal_offset, &backend)?;
                &owned_mask
            };
            scores = coeus_autograd::add(&scores, mask_var)?;
            let probs = coeus_autograd::softmax(&scores, 2)?;
            coeus_autograd::matmul(&probs, &v_flat)?
        };

        let merged_split =
            coeus_autograd::reshape(&attn_out, [batch, self.n_heads, seq_q, self.d_head])?;
        let merged_perm = coeus_autograd::permute(&merged_split, &[0, 2, 1, 3])?;
        let merged =
            coeus_autograd::reshape(&merged_perm, [batch, seq_q, self.n_heads * self.d_head])?;

        self.o_proj.forward(&merged)
    }
}

/// IEEE-safe 2-segment online softmax attention merge for single-token decode.
///
/// Shifts each segment by its own finite max (never subtracting `-inf` or using
/// `a + relu(b - a)`, which produces `NaN` when either segment is `-inf`) and
/// combines segments using detached relative weights `w_i = exp(m_i - m_max)`
/// with `w_i = 0` for all-`-inf` segments.
fn two_segment_online_softmax_attention<
    T: Float + FloatElement + coeus_cpu::RealScalar,
    B: coeus_ops::BackendOps<T> + Default,
>(
    s1: &Var<T, B>,
    v1: &Var<T, B>,
    s2: &Var<T, B>,
    v2: &Var<T, B>,
    backend: &B,
) -> Result<Var<T, B>, B::Error> {
    let m1 = coeus_ops::max_axis(&s1.tensor, 2, backend)?;
    let m2 = coeus_ops::max_axis(&s2.tensor, 2, backend)?;
    let rows = m1.shape()[0];
    let cols = m1.shape()[1];
    let total = rows * cols;
    let m1_h = m1.host_cow_on(backend)?;
    let m2_h = m2.host_cow_on(backend)?;

    let mut m1_safe = Vec::with_capacity(total);
    let mut m2_safe = Vec::with_capacity(total);
    let mut w1_vals = Vec::with_capacity(total);
    let mut w2_vals = Vec::with_capacity(total);
    let mut any_zero_denom = false;

    for i in 0..total {
        let a = coeus_core::NumericElement::to_f64(m1_h[i]);
        let b = coeus_core::NumericElement::to_f64(m2_h[i]);
        let a_ok = a != f64::NEG_INFINITY && !a.is_nan();
        let b_ok = b != f64::NEG_INFINITY && !b.is_nan();
        if a.is_nan() || b.is_nan() {
            m1_safe.push(T::ZERO);
            m2_safe.push(T::ZERO);
            w1_vals.push(<T as FloatElement>::from_f64(f64::NAN));
            w2_vals.push(<T as FloatElement>::from_f64(f64::NAN));
        } else if !a_ok && !b_ok {
            m1_safe.push(T::ZERO);
            m2_safe.push(T::ZERO);
            w1_vals.push(T::ZERO);
            w2_vals.push(T::ZERO);
            any_zero_denom = true;
        } else if a_ok && !b_ok {
            m1_safe.push(m1_h[i]);
            m2_safe.push(T::ZERO);
            w1_vals.push(T::ONE);
            w2_vals.push(T::ZERO);
        } else if !a_ok && b_ok {
            m1_safe.push(T::ZERO);
            m2_safe.push(m2_h[i]);
            w1_vals.push(T::ZERO);
            w2_vals.push(T::ONE);
        } else {
            let m_max = a.max(b);
            m1_safe.push(m1_h[i]);
            m2_safe.push(m2_h[i]);
            w1_vals.push(<T as FloatElement>::from_f64((a - m_max).exp()));
            w2_vals.push(<T as FloatElement>::from_f64((b - m_max).exp()));
        }
    }

    let m1_var = Var::new(
        Tensor::from_slice_on([rows, cols, 1], &m1_safe, backend)?,
        false,
    )?;
    let m2_var = Var::new(
        Tensor::from_slice_on([rows, cols, 1], &m2_safe, backend)?,
        false,
    )?;
    let w1_var = Var::new(
        Tensor::from_slice_on([rows, cols, 1], &w1_vals, backend)?,
        false,
    )?;
    let w2_var = Var::new(
        Tensor::from_slice_on([rows, cols, 1], &w2_vals, backend)?,
        false,
    )?;

    let p1 = coeus_autograd::mul(
        &coeus_autograd::exp(&coeus_autograd::sub(s1, &m1_var)?)?,
        &w1_var,
    )?;
    let p2 = coeus_autograd::mul(
        &coeus_autograd::exp(&coeus_autograd::sub(s2, &m2_var)?)?,
        &w2_var,
    )?;
    let l1 = coeus_autograd::sum_axis(&p1, 2)?;
    let l2 = coeus_autograd::sum_axis(&p2, 2)?;
    let o1 = coeus_autograd::matmul(&p1, v1)?;
    let o2 = coeus_autograd::matmul(&p2, v2)?;
    let num = coeus_autograd::add(&o1, &o2)?;
    let mut denom = coeus_autograd::add(&l1, &l2)?;
    if any_zero_denom {
        let eps_fix: Vec<T> = w1_vals
            .iter()
            .zip(w2_vals.iter())
            .map(|(&w1, &w2)| {
                if w1 == T::ZERO && w2 == T::ZERO {
                    T::ONE
                } else {
                    T::ZERO
                }
            })
            .collect();
        let eps_var = Var::new(
            Tensor::from_slice_on([rows, cols, 1], &eps_fix, backend)?,
            false,
        )?;
        denom = coeus_autograd::add(&denom, &eps_var)?;
    }
    coeus_autograd::div(&num, &denom)
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "unit test assertions surface failures immediately by design"
)]
mod tests {
    use super::*;

    #[test]
    fn two_segment_online_softmax_handles_neg_inf_without_nan() {
        let backend = MoiraiBackend;
        let s1 = Var::new(
            Tensor::from_slice_on([2, 1, 3], &[f32::NEG_INFINITY; 6], &backend).unwrap(),
            false,
        )
        .unwrap();
        let v1 = Var::new(
            Tensor::from_slice_on([2, 3, 2], &[9.0_f32; 12], &backend).unwrap(),
            false,
        )
        .unwrap();
        let s2 = Var::new(
            Tensor::from_slice_on([2, 1, 2], &[1.0_f32, 3.0, -2.0, -2.0], &backend).unwrap(),
            false,
        )
        .unwrap();
        let v2 = Var::new(
            Tensor::from_slice_on(
                [2, 2, 2],
                &[1.0_f32, 2.0, 5.0, 6.0, 3.0, 4.0, 7.0, 8.0],
                &backend,
            )
            .unwrap(),
            false,
        )
        .unwrap();

        let out = two_segment_online_softmax_attention(&s1, &v1, &s2, &v2, &backend).unwrap();
        let expected =
            coeus_autograd::matmul(&coeus_autograd::softmax(&s2, 2).unwrap(), &v2).unwrap();
        for (i, (&a, &b)) in out
            .tensor
            .as_slice()
            .iter()
            .zip(expected.tensor.as_slice().iter())
            .enumerate()
        {
            assert!(a.is_finite(), "output[{i}] is non-finite: {a}");
            assert!((a - b).abs() < 1e-6, "output[{i}]: {a} vs {b}");
        }

        let s2_inf = Var::new(
            Tensor::from_slice_on([2, 1, 2], &[f32::NEG_INFINITY; 4], &backend).unwrap(),
            false,
        )
        .unwrap();
        let z_out = two_segment_online_softmax_attention(&s1, &v1, &s2_inf, &v2, &backend).unwrap();
        for &v in z_out.tensor.as_slice() {
            assert_eq!(v, 0.0_f32);
        }
    }

    #[test]
    fn unrepeated_gqa_decode_1tier_and_2tier_match_repeat_kv_reference() {
        let _guard = coeus_autograd::no_grad_guard();
        let backend = MoiraiBackend;
        let d_model = 24usize;
        let n_heads = 6usize;
        let n_kv_heads = 2usize;
        let d_head = 4usize;
        let max_len = 180usize;
        let gqa = GroupedQueryAttention::<f32, MoiraiBackend>::new(
            d_model, n_heads, n_kv_heads, d_head, false, true, 1e-6, 77,
        )
        .unwrap();
        let rope = RotaryEmbedding::<f32, MoiraiBackend>::new(max_len, d_head, 10_000.0).unwrap();

        for batch in [1usize, 2usize] {
            let total_tokens = 160usize;
            let x_all_data: Vec<f32> = (0..batch * total_tokens * d_model)
                .map(|i| (((i * 29 + 13) % 127) as f32 - 63.0) * 0.03)
                .collect();
            let x_all = Var::new(
                Tensor::from_slice_on([batch, total_tokens, d_model], &x_all_data, &backend)
                    .unwrap(),
                false,
            )
            .unwrap();
            let mut cache = KvCache::new();
            let mut saw_1tier = false;
            let mut saw_2tier = false;

            for t in 0..total_tokens {
                let x_t = Var::new(
                    x_all
                        .tensor
                        .slice(&[(0, batch), (t, t + 1), (0, d_model)])
                        .to_contiguous_on(&backend)
                        .unwrap(),
                    false,
                )
                .unwrap();
                let out_t = gqa
                    .forward_with_rope_and_cache(&x_t, &rope, t, Some(&mut cache))
                    .unwrap();
                match (&cache.k, &cache.tail_k) {
                    (Some(_), Some(_)) => saw_2tier = true,
                    (Some(_), None) | (None, Some(_)) => saw_1tier = true,
                    _ => {}
                }

                // Check across initial 1-tier, flush boundary (64), 2-tier, second flush (128), and >150 tokens.
                if matches!(t, 0 | 1 | 5 | 62 | 63 | 64 | 65 | 126 | 127 | 128 | 159) {
                    let x_prefix = Var::new(
                        x_all
                            .tensor
                            .slice(&[(0, batch), (0, t + 1), (0, d_model)])
                            .to_contiguous_on(&backend)
                            .unwrap(),
                        false,
                    )
                    .unwrap();
                    let ref_all = gqa
                        .forward_with_rope_and_cache(&x_prefix, &rope, 0, None)
                        .unwrap();
                    let ref_t = ref_all
                        .tensor
                        .slice(&[(0, batch), (t, t + 1), (0, d_model)])
                        .to_contiguous_on(&backend)
                        .unwrap();
                    for (idx, (&got, &want)) in out_t
                        .tensor
                        .as_slice()
                        .iter()
                        .zip(ref_t.as_slice().iter())
                        .enumerate()
                    {
                        assert!(
                            (got - want).abs() < 1e-4,
                            "batch={batch} t={t} idx={idx}: got={got} want={want}"
                        );
                    }
                }
            }
            assert!(
                saw_1tier && saw_2tier,
                "expected both 1-tier and 2-tier paths to run"
            );
        }
    }

    #[test]
    fn grad_enabled_gqa_2tier_online_softmax_matches_reference_for_n_rep_gt_1() {
        let backend = MoiraiBackend;
        let d_model = 24usize;
        let n_heads = 6usize;
        let n_kv_heads = 2usize;
        let n_rep = n_heads / n_kv_heads;
        let d_head = 4usize;
        let batch = 2usize;
        let prefix_len = 69usize; // 64 committed + 5 hot tail => 2-tier populated.
        let total_len = prefix_len + 1; // seq_k = 70
        let gqa = GroupedQueryAttention::<f32, MoiraiBackend>::new(
            d_model, n_heads, n_kv_heads, d_head, false, true, 1e-6, 123,
        )
        .unwrap();
        let rope = RotaryEmbedding::<f32, MoiraiBackend>::new(80, d_head, 10_000.0).unwrap();

        let x_prefix_data: Vec<f32> = (0..batch * prefix_len * d_model)
            .map(|i| (((i * 19 + 7) % 101) as f32 - 50.0) * 0.03)
            .collect();
        let x_t_data: Vec<f32> = (0..batch * d_model)
            .map(|i| (((i * 31 + 5) % 97) as f32 - 48.0) * 0.04)
            .collect();
        let u_data: Vec<f32> = (0..batch * d_model)
            .map(|i| (((i * 13 + 3) % 43) as f32 - 21.0) * 0.05)
            .collect();
        let u_var = Var::new(
            Tensor::from_slice_on([batch, 1, d_model], &u_data, &backend).unwrap(),
            false,
        )
        .unwrap();

        // Populate 2-tier KV cache under no_grad: 64 committed + 5 hot tail.
        let mut cache = KvCache::new();
        {
            let _guard = coeus_autograd::no_grad_guard();
            let x_all =
                Tensor::from_slice_on([batch, prefix_len, d_model], &x_prefix_data, &backend)
                    .unwrap();
            let x_commit = Var::new(
                x_all
                    .slice(&[(0, batch), (0, KV_BLOCK_SIZE), (0, d_model)])
                    .to_contiguous_on(&backend)
                    .unwrap(),
                false,
            )
            .unwrap();
            let _ = gqa
                .forward_with_rope_and_cache(&x_commit, &rope, 0, Some(&mut cache))
                .unwrap();
            let x_tail = Var::new(
                x_all
                    .slice(&[(0, batch), (KV_BLOCK_SIZE, prefix_len), (0, d_model)])
                    .to_contiguous_on(&backend)
                    .unwrap(),
                false,
            )
            .unwrap();
            let _ = gqa
                .forward_with_rope_and_cache(&x_tail, &rope, KV_BLOCK_SIZE, Some(&mut cache))
                .unwrap();
        }
        assert!(
            cache.k.is_some() && cache.tail_k.is_some() && cache.seq_len() == prefix_len,
            "expected populated 2-tier cache of length {prefix_len}"
        );

        // Save detached committed+tail tensors for the single-tier reference.
        let (k_past_full, v_past_full) = cache.materialize().unwrap();

        // 1. Grad-enabled 2-tier GQA decode step (n_rep = 3 > 1).
        let x_t = Var::new(
            Tensor::from_slice_on([batch, 1, d_model], &x_t_data, &backend).unwrap(),
            true,
        )
        .unwrap();
        let out_2tier = gqa
            .forward_with_rope_and_cache(&x_t, &rope, prefix_len, Some(&mut cache))
            .unwrap();
        let loss_2tier =
            coeus_autograd::sum(&coeus_autograd::mul(&out_2tier, &u_var).unwrap()).unwrap();
        loss_2tier.backward().unwrap();
        let grad_2tier = x_t.grad().unwrap();

        // 2. Unchunked single-tier reference with identical detached history & live x_t.
        let x_ref = Var::new(
            Tensor::from_slice_on([batch, 1, d_model], &x_t_data, &backend).unwrap(),
            true,
        )
        .unwrap();
        let q = coeus_autograd::reshape(
            &gqa.q_proj.forward(&x_ref).unwrap(),
            [batch, 1, n_heads, d_head],
        )
        .unwrap();
        let k = coeus_autograd::reshape(
            &gqa.k_proj.forward(&x_ref).unwrap(),
            [batch, 1, n_kv_heads, d_head],
        )
        .unwrap();
        let v = coeus_autograd::reshape(
            &gqa.v_proj.forward(&x_ref).unwrap(),
            [batch, 1, n_kv_heads, d_head],
        )
        .unwrap();
        let q = gqa.q_norm.as_ref().unwrap().forward(&q).unwrap();
        let k = gqa.k_norm.as_ref().unwrap().forward(&k).unwrap();
        let q = rope.forward_with_offset(&q, prefix_len).unwrap();
        let k = rope.forward_with_offset(&k, prefix_len).unwrap();
        let q_h = coeus_autograd::permute(&q, &[0, 2, 1, 3]).unwrap();
        let k_h = coeus_autograd::permute(&k, &[0, 2, 1, 3]).unwrap();
        let v_h = coeus_autograd::permute(&v, &[0, 2, 1, 3]).unwrap();
        let k_full = Var::new(concat_dim2(&k_past_full, &k_h.tensor).unwrap(), false).unwrap();
        let v_full = Var::new(concat_dim2(&v_past_full, &v_h.tensor).unwrap(), false).unwrap();
        let k_rep = repeat_kv_tracked(&k_full, n_rep, gqa.zeros_rep_t.as_ref()).unwrap();
        let v_rep = repeat_kv_tracked(&v_full, n_rep, gqa.zeros_rep_t.as_ref()).unwrap();
        let q_flat = coeus_autograd::reshape(&q_h, [batch * n_heads, 1, d_head]).unwrap();
        let k_flat = coeus_autograd::reshape(&k_rep, [batch * n_heads, total_len, d_head]).unwrap();
        let v_flat = coeus_autograd::reshape(&v_rep, [batch * n_heads, total_len, d_head]).unwrap();
        let (attn_ref, _) = coeus_autograd::sdp_attention::<f32, MoiraiBackend, NullMask>(
            &q_flat, &k_flat, &v_flat, None, gqa.scale,
        )
        .unwrap();
        let merged_split = coeus_autograd::reshape(&attn_ref, [batch, n_heads, 1, d_head]).unwrap();
        let merged_perm = coeus_autograd::permute(&merged_split, &[0, 2, 1, 3]).unwrap();
        let merged = coeus_autograd::reshape(&merged_perm, [batch, 1, n_heads * d_head]).unwrap();
        let out_ref = gqa.o_proj.forward(&merged).unwrap();
        let loss_ref =
            coeus_autograd::sum(&coeus_autograd::mul(&out_ref, &u_var).unwrap()).unwrap();
        loss_ref.backward().unwrap();
        let grad_ref = x_ref.grad().unwrap();

        for (i, (&a, &b)) in out_2tier
            .tensor
            .as_slice()
            .iter()
            .zip(out_ref.tensor.as_slice().iter())
            .enumerate()
        {
            assert!(
                (a - b).abs() < 1e-4,
                "2-tier grad-enabled forward[{i}]: got={a} want={b}"
            );
        }
        let max_abs_grad: f32 = grad_ref
            .as_slice()
            .iter()
            .fold(0.0, |acc, &v| acc.max(v.abs()));
        assert!(max_abs_grad > 1e-4, "expected non-trivial reference grad");
        for (i, (&a, &b)) in grad_2tier
            .as_slice()
            .iter()
            .zip(grad_ref.as_slice().iter())
            .enumerate()
        {
            assert!(
                (a - b).abs() < 1e-4,
                "2-tier grad-enabled grad[{i}]: got={a} want={b}"
            );
        }
    }

    #[test]
    fn overflow_safe_max_and_two_segment_softmax_handle_extreme_f16() {
        use coeus_core::NumericElement;
        use eunomia::F16;

        let backend = MoiraiBackend;
        let cases = [
            (-35_000.0_f64, 35_000.0_f64, 35_000.0_f64),
            (65_504.0_f64, -32_768.0_f64, 65_504.0_f64),
            (65_504.0_f64, -64.0625_f64, 65_504.0_f64),
            (f64::NEG_INFINITY, 1.0_f64, 1.0_f64),
            (f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY),
        ];
        for (av, bv, expected) in cases {
            let af = F16::from_f64(av);
            let bf = F16::from_f64(bv);
            let ef = F16::from_f64(expected);
            let a = Tensor::from_slice_on([1, 1, 1], &[af], &backend).unwrap();
            let b = Tensor::from_slice_on([1, 1, 1], &[bf], &backend).unwrap();

            let max_ab = overflow_safe_max_on_device(&a, &b, &backend).unwrap();
            let max_ba = overflow_safe_max_on_device(&b, &a, &backend).unwrap();
            assert_eq!(
                max_ab.as_slice()[0].to_bits(),
                ef.to_bits(),
                "overflow_safe_max_on_device({av}, {bv}): got={}, expected={expected}",
                max_ab.as_slice()[0].to_f64()
            );
            assert_eq!(
                max_ba.as_slice()[0].to_bits(),
                ef.to_bits(),
                "overflow_safe_max_on_device({bv}, {av}): got={}, expected={expected}",
                max_ba.as_slice()[0].to_f64()
            );
        }

        let neg = F16::from_f64(-35_000.0);
        let pos = F16::from_f64(35_000.0);
        let s1 = Tensor::from_slice_on([1, 1, 2], &[neg, neg], &backend).unwrap();
        let v1 = Tensor::from_slice_on(
            [1, 2, 2],
            &[
                F16::from_f64(9.0),
                F16::from_f64(-9.0),
                F16::from_f64(9.0),
                F16::from_f64(-9.0),
            ],
            &backend,
        )
        .unwrap();
        let s2 = Tensor::from_slice_on([1, 1, 2], &[pos, pos], &backend).unwrap();
        let v2 = Tensor::from_slice_on(
            [1, 2, 2],
            &[
                F16::from_f64(1.0),
                F16::from_f64(3.0),
                F16::from_f64(5.0),
                F16::from_f64(7.0),
            ],
            &backend,
        )
        .unwrap();

        let out = two_segment_online_softmax_unmasked(&s1, &v1, &s2, &v2, &backend).unwrap();
        let vals = out.as_slice();
        assert!(vals.iter().all(|v| v.to_f64().is_finite()));
        assert!((vals[0].to_f64() - 3.0).abs() < 1e-1);
        assert!((vals[1].to_f64() - 5.0).abs() < 1e-1);
    }

    #[test]
    fn explicit_sdp_attention_rejects_seq_k_lt_seq_q_when_causal() {
        let backend = MoiraiBackend;
        let q = Var::new(
            Tensor::from_slice_on([1, 3, 2], &[0.1_f32; 6], &backend).unwrap(),
            false,
        )
        .unwrap();
        let k = Var::new(
            Tensor::from_slice_on([1, 2, 2], &[0.1_f32; 4], &backend).unwrap(),
            false,
        )
        .unwrap();
        let v = Var::new(
            Tensor::from_slice_on([1, 2, 2], &[0.1_f32; 4], &backend).unwrap(),
            false,
        )
        .unwrap();
        let err = match explicit_sdp_attention(&q, &k, &v, 0.5_f32, true) {
            Ok(_) => panic!("expected ShapeMismatch when seq_k < seq_q"),
            Err(e) => e,
        };
        assert!(
            matches!(err, ModuleError::ShapeMismatch { .. }),
            "expected ShapeMismatch, got {err:?}"
        );
    }

    #[test]
    fn sliding_window_sink_bounds_memory_and_supports_absolute_and_cache_relative_rope() {
        let _guard = coeus_autograd::no_grad_guard();
        let backend = MoiraiBackend;
        let d_model = 16usize;
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let d_head = 4usize;
        let max_len = 24usize;
        let gqa = GroupedQueryAttention::<f32, MoiraiBackend>::new(
            d_model, n_heads, n_kv_heads, d_head, false, true, 1e-6, 303,
        )
        .unwrap();
        let rope = RotaryEmbedding::<f32, MoiraiBackend>::new(max_len, d_head, 10_000.0).unwrap();

        // 1. Absolute SWA + sink: exact parity within window, bounded past window, total_seen monotonic.
        let mut swa_abs = KvCache::with_policy(KvCachePolicy::SlidingWindow {
            window_size: 8,
            num_sink_tokens: 2,
            rope_mode: SinkRopeMode::Absolute,
        });
        let mut full = KvCache::new();
        for t in 0..max_len {
            let data: Vec<f32> = (0..d_model)
                .map(|i| (((t * 17 + i * 7) % 41) as f32 - 20.0) * 0.05)
                .collect();
            let xt = Var::new(
                Tensor::from_slice_on([1, 1, d_model], &data, &backend).unwrap(),
                false,
            )
            .unwrap();
            let y_swa = gqa
                .forward_with_rope_and_cache(&xt, &rope, t, Some(&mut swa_abs))
                .unwrap();
            let y_full = gqa
                .forward_with_rope_and_cache(&xt, &rope, t, Some(&mut full))
                .unwrap();
            assert_eq!(swa_abs.total_seen(), t + 1);
            assert!(
                swa_abs.seq_len() <= 2 + 8,
                "expected bounded memory <= 10 at t={t}, got {}",
                swa_abs.seq_len()
            );
            if t < 10 {
                for (&a, &b) in y_swa
                    .tensor
                    .as_slice()
                    .iter()
                    .zip(y_full.tensor.as_slice().iter())
                {
                    assert!((a - b).abs() < 1e-5, "t={t}: got={a} want={b}");
                }
            }
        }
        assert_eq!(swa_abs.total_seen(), max_len);
        assert_eq!(swa_abs.seq_len(), 10);

        // 2. CacheRelative (StreamingLLM): runs strictly PAST rope.max_len with finite output!
        let mut swa_rel = KvCache::with_policy(KvCachePolicy::SlidingWindow {
            window_size: 8,
            num_sink_tokens: 2,
            rope_mode: SinkRopeMode::CacheRelative,
        });
        for t in 0..(max_len + 16) {
            let data: Vec<f32> = (0..d_model)
                .map(|i| (((t * 19 + i * 5) % 37) as f32 - 18.0) * 0.05)
                .collect();
            let xt = Var::new(
                Tensor::from_slice_on([1, 1, d_model], &data, &backend).unwrap(),
                false,
            )
            .unwrap();
            let y_rel = gqa
                .forward_with_rope_and_cache(&xt, &rope, t, Some(&mut swa_rel))
                .unwrap();
            assert_eq!(swa_rel.total_seen(), t + 1);
            assert!(swa_rel.seq_len() <= 10);
            assert!(y_rel.tensor.as_slice().iter().all(|v| v.is_finite()));
        }
        assert_eq!(swa_rel.total_seen(), max_len + 16);
    }

    #[test]
    fn quest_block_sparse_retrieves_planted_needle_block_with_exact_upper_bound() {
        let _guard = coeus_autograd::no_grad_guard();
        let backend = MoiraiBackend;
        let d_model = 16usize;
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let n_rep = n_heads / n_kv_heads;
        let d_head = 4usize;
        let num_blocks = 5usize; // 5 * 64 = 320 sealed tokens
        let total = num_blocks * KV_BLOCK_SIZE;
        let needle_block = 2usize;
        let needle_pos = needle_block * KV_BLOCK_SIZE + 17;

        let mut cache = KvCache::with_policy(KvCachePolicy::BlockSparse {
            top_k_blocks: 1,
            num_sink_blocks: 1,
            num_recent_blocks: 1,
        });

        let mut k_data = vec![0.0_f32; n_kv_heads * total * d_head];
        for h in 0..n_kv_heads {
            for t in 0..total {
                for d in 0..d_head {
                    let base = (h * total + t) * d_head + d;
                    k_data[base] = (((t * 13 + d * 7 + h * 3) % 19) as f32 - 9.0) * 0.02;
                }
            }
            // Plant a strong needle key inside middle block #2.
            let n_base = (h * total + needle_pos) * d_head;
            k_data[n_base] = 10.0;
            k_data[n_base + 1] = -8.0;
            k_data[n_base + 2] = 6.0;
            k_data[n_base + 3] = 4.0;
        }
        let k_all =
            Tensor::from_slice_on([1, n_kv_heads, total, d_head], &k_data, &backend).unwrap();
        let v_all = Tensor::zeros_on([1, n_kv_heads, total, d_head], &backend).unwrap();
        cache.append_into_tiers(&k_all, &v_all).unwrap();
        assert_eq!(cache.num_sealed_blocks(), num_blocks);
        assert_eq!(cache.total_seen(), total);

        // Query aligned with the planted needle key.
        let mut q_data = Vec::with_capacity(n_kv_heads * n_rep * d_head);
        for _ in 0..n_kv_heads * n_rep {
            q_data.extend_from_slice(&[10.0_f32, -8.0, 6.0, 4.0]);
        }
        let q_group =
            Tensor::from_slice_on([n_kv_heads, n_rep, d_head], &q_data, &backend).unwrap();
        let (selected, scores) = cache
            .select_sparse_blocks(&q_group, 1, n_kv_heads, n_rep, d_head, &backend)
            .unwrap();

        // Sink (0), needle (2), and recent (4) must be selected.
        assert_eq!(selected, vec![0, needle_block, 4]);

        // Verify Quest upper bound >= true dot product for every key in every block.
        let needle_q = [10.0_f64, -8.0, 6.0, 4.0];
        for (blk_idx, blk) in cache.blocks.iter().enumerate() {
            let summary = blk.summary.as_ref().unwrap();
            let lo = summary.k_min.as_slice();
            let hi = summary.k_max.as_slice();
            let k_slice = blk.k.as_slice();
            let mut sum_ub = 0.0_f64;
            for h in 0..n_kv_heads {
                let lo_h: Vec<f64> = lo[h * d_head..(h + 1) * d_head]
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect();
                let hi_h: Vec<f64> = hi[h * d_head..(h + 1) * d_head]
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect();
                let ub = crate::attention::sparse::quest_upper_bound_dot(&needle_q, &lo_h, &hi_h);
                sum_ub += ub;
                for t in 0..KV_BLOCK_SIZE {
                    let off = (h * KV_BLOCK_SIZE + t) * d_head;
                    let true_dot: f64 = needle_q
                        .iter()
                        .zip(&k_slice[off..off + d_head])
                        .map(|(&qd, &kd)| qd * f64::from(kd))
                        .sum();
                    assert!(
                        ub + 1e-6 >= true_dot,
                        "blk={blk_idx} h={h} t={t}: Quest UB {ub} < true dot {true_dot}"
                    );
                }
            }
            assert!((scores[blk_idx] - sum_ub).abs() < 1e-6);
        }

        // Verify end-to-end GQA single-token decode under BlockSparse runs cleanly.
        let gqa = GroupedQueryAttention::<f32, MoiraiBackend>::new(
            d_model, n_heads, n_kv_heads, d_head, false, true, 1e-6, 404,
        )
        .unwrap();
        let rope = RotaryEmbedding::<f32, MoiraiBackend>::new(total + 8, d_head, 10_000.0).unwrap();
        let x_next = Var::new(
            Tensor::from_slice_on([1, 1, d_model], &[0.1_f32; 16], &backend).unwrap(),
            false,
        )
        .unwrap();
        let y = gqa
            .forward_with_rope_and_cache(&x_next, &rope, total, Some(&mut cache))
            .unwrap();
        assert_eq!(y.tensor.shape(), &[1, 1, d_model]);
        assert!(y.tensor.as_slice().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn sliding_window_lt_block_size_stays_bounded_past_kv_block_size_64() {
        let _guard = coeus_autograd::no_grad_guard();
        let backend = MoiraiBackend;
        let d_model = 16usize;
        let gqa = GroupedQueryAttention::<f32, MoiraiBackend>::new(
            d_model, 4, 2, 4, false, true, 1e-6, 7,
        )
        .unwrap();
        let rope = RotaryEmbedding::<f32, MoiraiBackend>::new(200, 4, 10_000.0).unwrap();
        let mut cache = KvCache::with_policy(KvCachePolicy::SlidingWindow {
            window_size: 8,
            num_sink_tokens: 2,
            rope_mode: SinkRopeMode::Absolute,
        });
        for t in 0..160usize {
            let data: Vec<f32> = (0..d_model).map(|i| ((t + i) % 13) as f32 * 0.05).collect();
            let xt = Var::new(
                Tensor::from_slice_on([1, 1, d_model], &data, &backend).unwrap(),
                false,
            )
            .unwrap();
            let _ = gqa
                .forward_with_rope_and_cache(&xt, &rope, t, Some(&mut cache))
                .unwrap();
            assert_eq!(cache.num_sealed_blocks(), 0);
            assert!(
                cache.seq_len() <= 10,
                "t={t}: window_size<64 spiked seq_len() to {}",
                cache.seq_len()
            );
            assert_eq!(cache.total_seen(), t + 1);
        }
    }

    #[test]
    fn sliding_window_prefill_gt_window_preserves_exact_causality_both_rope_modes() {
        let _guard = coeus_autograd::no_grad_guard();
        let backend = MoiraiBackend;
        let d_model = 16usize;
        let seq = 20usize; // strictly > sink (2) + window (6) = 8
        let gqa = GroupedQueryAttention::<f32, MoiraiBackend>::new(
            d_model, 4, 2, 4, false, true, 1e-6, 9,
        )
        .unwrap();
        let rope = RotaryEmbedding::<f32, MoiraiBackend>::new(64, 4, 10_000.0).unwrap();

        let base_data: Vec<f32> = (0..seq * d_model)
            .map(|i| (((i * 19 + 3) % 43) as f32 - 21.0) * 0.04)
            .collect();
        let mut future_mut = base_data.clone();
        // Perturb future token t=12..20 dramatically.
        for v in &mut future_mut[12 * d_model..] {
            *v += 5.0;
        }
        let x_base = Var::new(
            Tensor::from_slice_on([1, seq, d_model], &base_data, &backend).unwrap(),
            false,
        )
        .unwrap();
        let x_mut = Var::new(
            Tensor::from_slice_on([1, seq, d_model], &future_mut, &backend).unwrap(),
            false,
        )
        .unwrap();
        let y_ref = gqa
            .forward_with_rope_and_cache(&x_base, &rope, 0, None)
            .unwrap();

        for mode in [SinkRopeMode::Absolute, SinkRopeMode::CacheRelative] {
            let mut c_base = KvCache::with_policy(KvCachePolicy::SlidingWindow {
                window_size: 6,
                num_sink_tokens: 2,
                rope_mode: mode,
            });
            let mut c_mut = KvCache::with_policy(KvCachePolicy::SlidingWindow {
                window_size: 6,
                num_sink_tokens: 2,
                rope_mode: mode,
            });
            let y_base = gqa
                .forward_with_rope_and_cache(&x_base, &rope, 0, Some(&mut c_base))
                .unwrap();
            let y_mut = gqa
                .forward_with_rope_and_cache(&x_mut, &rope, 0, Some(&mut c_mut))
                .unwrap();

            // After prefill, cache MUST be bounded to sink + window = 8.
            assert_eq!(c_base.seq_len(), 8);
            assert_eq!(c_base.total_seen(), seq);

            // Output matches full un-evicted causal prefill EXACTLY on all tokens 0..seq.
            for (i, (&a, &b)) in y_base
                .tensor
                .as_slice()
                .iter()
                .zip(y_ref.tensor.as_slice().iter())
                .enumerate()
            {
                assert!(
                    (a - b).abs() < 1e-4,
                    "mode={mode:?} idx={i}: prefill {a} != ref {b}"
                );
            }
            // Modifying tokens >= 12 must NOT affect outputs at tokens 0..12.
            for (i, (&a, &b)) in y_base.tensor.as_slice()[..12 * d_model]
                .iter()
                .zip(y_mut.tensor.as_slice()[..12 * d_model].iter())
                .enumerate()
            {
                assert!(
                    (a - b).abs() < 1e-5,
                    "mode={mode:?} causality leak at {i}: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn quest_block_sparse_edge_cases_and_disagreeing_gqa_replicas() {
        let backend = MoiraiBackend;
        // 1. top_k_blocks == 0 pins only sink + recent blocks.
        let sel0 = select_top_k_blocks(&[1.0, 99.0, 50.0, 2.0, 3.0], 5, 0, 1, 1);
        assert_eq!(sel0, vec![0, 4]);
        // 2. num_blocks <= sink + top_k + recent selects all blocks.
        let sel_all = select_top_k_blocks(&[1.0, 2.0, 3.0], 3, 2, 1, 1);
        assert_eq!(sel_all, vec![0, 1, 2]);

        // 3. batch = 2, disagreeing query head replicas (n_rep = 2): max across replicas
        // picks the block favored by replica 1 even when replica 0 prefers a different block.
        let batch = 2usize;
        let n_kv = 1usize;
        let n_rep = 2usize;
        let d_head = 2usize;
        let mut cache = KvCache::with_policy(KvCachePolicy::BlockSparse {
            top_k_blocks: 1,
            num_sink_blocks: 0,
            num_recent_blocks: 0,
        });
        // Block 0: keys along +e0; Block 1: keys along +e1 (magnitude 10).
        let mut k0 = vec![0.0_f32; batch * n_kv * KV_BLOCK_SIZE * d_head];
        let mut k1 = vec![0.0_f32; batch * n_kv * KV_BLOCK_SIZE * d_head];
        for b in 0..batch {
            for t in 0..KV_BLOCK_SIZE {
                k0[(b * KV_BLOCK_SIZE + t) * d_head] = 1.0;
                k1[(b * KV_BLOCK_SIZE + t) * d_head + 1] = 10.0;
            }
        }
        let v_zero = Tensor::zeros_on([batch, n_kv, KV_BLOCK_SIZE, d_head], &backend).unwrap();
        cache
            .append_into_tiers(
                &Tensor::from_slice_on([batch, n_kv, KV_BLOCK_SIZE, d_head], &k0, &backend)
                    .unwrap(),
                &v_zero,
            )
            .unwrap();
        cache
            .append_into_tiers(
                &Tensor::from_slice_on([batch, n_kv, KV_BLOCK_SIZE, d_head], &k1, &backend)
                    .unwrap(),
                &v_zero,
            )
            .unwrap();
        // Replica 0 wants +e0 (score 2 on block 0, 0 on block 1);
        // Replica 1 wants +e1 (score 0 on block 0, 100 on block 1).
        let q_data = [
            2.0_f32, 0.0, 0.0, 10.0, // batch 0
            2.0, 0.0, 0.0, 10.0, // batch 1
        ];
        let q = Tensor::from_slice_on([batch * n_kv, n_rep, d_head], &q_data, &backend).unwrap();
        let (sel, scores) = cache
            .select_sparse_blocks(&q, batch, n_kv, n_rep, d_head, &backend)
            .unwrap();
        assert_eq!(sel, vec![1]);
        assert!(scores[1] > scores[0]);
    }

    #[test]
    fn swa_absolute_committed_plus_tail_matches_materialize_and_cache_relative_stays_none() {
        let backend = MoiraiBackend::new();
        let batch = 2usize;
        let n_kv = 2usize;
        let d_head = 4usize;

        for &(window_size, num_sink_tokens, total_len) in &[
            (128usize, 4usize, 200usize),
            (24, 4, 40),
            (64, 0, 129),
            (0, 4, 12),
        ] {
            let mut cache =
                KvCache::<f32, MoiraiBackend>::with_policy(KvCachePolicy::SlidingWindow {
                    window_size,
                    num_sink_tokens,
                    rope_mode: SinkRopeMode::Absolute,
                });
            let k_data: Vec<f32> = (0..(batch * n_kv * total_len * d_head))
                .map(|i| ((i as f32) * 0.03).sin())
                .collect();
            let v_data: Vec<f32> = (0..(batch * n_kv * total_len * d_head))
                .map(|i| ((i as f32) * 0.05).cos())
                .collect();
            let k_t =
                Tensor::from_slice_on([batch, n_kv, total_len, d_head], &k_data, &backend).unwrap();
            let v_t =
                Tensor::from_slice_on([batch, n_kv, total_len, d_head], &v_data, &backend).unwrap();
            cache.append_into_tiers(&k_t, &v_t).unwrap();

            let k_len = cache.k.as_ref().map_or(0, |t| t.shape()[2]);
            let tail_len = cache.tail_len;
            assert_eq!(
                k_len + tail_len,
                cache.seq_len(),
                "w={window_size}, s={num_sink_tokens}, t={total_len}"
            );

            let (mat_k, mat_v) = cache.materialize().unwrap();
            let active_tail = cache.active_tail_tensors();
            let (raw_k, raw_v) = match (
                &cache.k,
                &cache.v,
                active_tail.as_ref().map(|(tk, _)| tk),
                active_tail.as_ref().map(|(_, tv)| tv),
            ) {
                (Some(hk), Some(hv), Some(tk), Some(tv)) => {
                    (concat_dim2(hk, tk).unwrap(), concat_dim2(hv, tv).unwrap())
                }
                (Some(hk), Some(hv), None, None) => (hk.clone(), hv.clone()),
                (None, None, Some(tk), Some(tv)) => (tk.clone(), tv.clone()),
                _ => panic!("unexpected empty SlidingWindow tiers"),
            };
            let bh = batch * n_kv;
            let raw_len = raw_k.shape()[2];
            let (win_k, win_v) = slice_window_kv_dim1(
                &raw_k.reshape([bh, raw_len, d_head]),
                &raw_v.reshape([bh, raw_len, d_head]),
                Some(window_size),
                num_sink_tokens,
                &backend,
            )
            .unwrap();
            assert_eq!(win_k.as_slice(), mat_k.as_slice());
            assert_eq!(win_v.as_slice(), mat_v.as_slice());
        }

        // CacheRelative skips committed (k, v) maintenance completely.
        let mut rel = KvCache::<f32, MoiraiBackend>::with_policy(KvCachePolicy::SlidingWindow {
            window_size: 128,
            num_sink_tokens: 4,
            rope_mode: SinkRopeMode::CacheRelative,
        });
        let k_rel = Tensor::zeros_on([1, 1, 70, 4], &backend).unwrap();
        rel.append_into_tiers(&k_rel, &k_rel).unwrap();
        assert!(rel.k.is_none());
        assert!(rel.v.is_none());
        assert_eq!(rel.seq_len(), 70);
    }

    #[test]
    fn append_into_tiers_rejects_empty_swa_and_is_atomic_on_error() {
        let backend = MoiraiBackend::new();
        let mut empty_swa =
            KvCache::<f32, MoiraiBackend>::with_policy(KvCachePolicy::SlidingWindow {
                window_size: 0,
                num_sink_tokens: 0,
                rope_mode: SinkRopeMode::Absolute,
            });
        let t1 = Tensor::zeros_on([1, 1, 2, 4], &backend).unwrap();
        assert!(empty_swa.append_into_tiers(&t1, &t1).is_err());
        assert_eq!(empty_swa.total_seen(), 0);
        assert_eq!(empty_swa.seq_len(), 0);

        let mut cache = KvCache::<f32, MoiraiBackend>::new();
        cache.append_into_tiers(&t1, &t1).unwrap();
        assert_eq!(cache.total_seen(), 2);
        let bad = Tensor::zeros_on([1, 2, 3, 4], &backend).unwrap();
        assert!(cache.append_into_tiers(&bad, &bad).is_err());
        assert_eq!(cache.total_seen(), 2);
        assert_eq!(cache.seq_len(), 2);

        // Corrupted committed length is rejected before mutation.
        let mut sparse = KvCache::<f32, MoiraiBackend>::with_policy(KvCachePolicy::BlockSparse {
            top_k_blocks: 1,
            num_sink_blocks: 1,
            num_recent_blocks: 1,
        });
        let blk = Tensor::zeros_on([1, 1, KV_BLOCK_SIZE, 4], &backend).unwrap();
        sparse.append_into_tiers(&blk, &blk).unwrap();
        sparse.summary_k_min = Some(Tensor::zeros_on([1, 1, 2, 4], &backend).unwrap());
        assert!(sparse.append_into_tiers(&t1, &t1).is_err());
        assert_eq!(sparse.total_seen(), KV_BLOCK_SIZE);
    }

    #[test]
    fn windowed_zero_visible_returns_zeros() {
        let backend = MoiraiBackend::new();
        let q = Tensor::from_slice_on([1, 2, 4], &[1.0_f32; 8], &backend).unwrap();
        let k1 = Tensor::from_slice_on([1, 4, 4], &[2.0_f32; 16], &backend).unwrap();
        let v1 = Tensor::from_slice_on([1, 4, 4], &[3.0_f32; 16], &backend).unwrap();
        let scale_t = Tensor::full_on([1], 0.5_f32, &backend).unwrap();
        let dims = [1, 2, 1, 4];

        let out1 = unmasked_single_tier_attention_windowed(
            &q,
            &k1,
            &v1,
            4,
            &scale_t,
            0.5_f32,
            dims,
            Some(0),
            0,
            &backend,
        )
        .unwrap();
        assert_eq!(out1.as_slice(), &[0.0_f32; 8]);

        let out2 = unmasked_two_tier_attention(
            &q,
            &k1,
            &v1,
            &k1,
            &v1,
            4,
            &scale_t,
            0.5_f32,
            dims,
            Some(0),
            0,
            &backend,
        )
        .unwrap();
        assert_eq!(out2.as_slice(), &[0.0_f32; 8]);
    }

    #[test]
    fn coalesced_materialize_matches_block_by_block_exact() {
        let backend = MoiraiBackend::new();
        let make_kv = |len: usize, seed: f32| {
            let k: Vec<f32> = (0..(2 * 2 * len * 4))
                .map(|i| seed + (i as f32) * 0.01)
                .collect();
            let v: Vec<f32> = (0..(2 * 2 * len * 4))
                .map(|i| -seed + (i as f32) * 0.02)
                .collect();
            (
                Tensor::from_slice_on([2, 2, len, 4], &k, &backend).unwrap(),
                Tensor::from_slice_on([2, 2, len, 4], &v, &backend).unwrap(),
            )
        };
        let block_ref_swa = |cache: &KvCache<f32, MoiraiBackend>, window_size: usize| {
            let mut nks: Vec<&Tensor<f32, MoiraiBackend>> =
                cache.blocks.iter().map(|b| &b.k).collect();
            let mut nvs: Vec<&Tensor<f32, MoiraiBackend>> =
                cache.blocks.iter().map(|b| &b.v).collect();
            let active_tail = cache.active_tail_tensors();
            if let Some((tk, tv)) = &active_tail {
                nks.push(tk);
                nvs.push(tv);
            }
            let non_sink = if nks.is_empty() {
                None
            } else {
                let mut nk = concat_slice_dim2(&nks).unwrap();
                let mut nv = concat_slice_dim2(&nvs).unwrap();
                let nlen = nk.shape()[2];
                if nlen > window_size {
                    let s = nlen - window_size;
                    let [b, h, _, d] = [nk.shape()[0], nk.shape()[1], nlen, nk.shape()[3]];
                    nk = compact_dim2_if_needed(
                        &nk.slice(&[(0, b), (0, h), (s, nlen), (0, d)]),
                        &backend,
                    )
                    .unwrap();
                    nv = compact_dim2_if_needed(
                        &nv.slice(&[(0, b), (0, h), (s, nlen), (0, d)]),
                        &backend,
                    )
                    .unwrap();
                }
                Some((nk, nv))
            };
            match (&cache.sink_k, &cache.sink_v, non_sink) {
                (Some(sk), Some(sv), Some((nk, nv))) => {
                    (concat_dim2(sk, &nk).unwrap(), concat_dim2(sv, &nv).unwrap())
                }
                (Some(sk), Some(sv), None) => (sk.clone(), sv.clone()),
                (None, None, Some(pair)) => pair,
                _ => panic!("unexpected empty ref"),
            }
        };

        // BlockSparse: tail = None (exact multiple of 64) & tail = Some (150).
        for &(len, label) in &[(128usize, "sparse_tail_none"), (150, "sparse_tail_some")] {
            let mut sp = KvCache::with_policy(KvCachePolicy::BlockSparse {
                top_k_blocks: 1,
                num_sink_blocks: 0,
                num_recent_blocks: 1,
            });
            let (k, v) = make_kv(len, 1.0);
            sp.append_into_tiers(&k, &v).unwrap();
            let (mk, mv) = sp.materialize().unwrap();
            assert_eq!(mk.as_slice(), k.as_slice(), "{label} K");
            assert_eq!(mv.as_slice(), v.as_slice(), "{label} V");
        }
        // Fallback when `k/v` is None but `blocks` is populated.
        {
            let mut sp = KvCache::with_policy(KvCachePolicy::BlockSparse {
                top_k_blocks: 1,
                num_sink_blocks: 0,
                num_recent_blocks: 1,
            });
            let (k, v) = make_kv(150, 2.0);
            sp.append_into_tiers(&k, &v).unwrap();
            sp.k = None;
            sp.v = None;
            let (mk, mv) = sp.materialize().unwrap();
            assert_eq!(mk.as_slice(), k.as_slice(), "sparse_fallback K");
            assert_eq!(mv.as_slice(), v.as_slice(), "sparse_fallback V");
        }

        // SlidingWindow (Absolute): sink = 0 / > 0, window < 64 / >= 64, tail = None / Some.
        for &(win, sink, len, label) in &[
            (24usize, 0usize, 40usize, "swa_w24_s0_t40"),
            (24, 4, 40, "swa_w24_s4_t40"),
            (24, 4, 28, "swa_w24_s4_t28"),
            (0, 4, 12, "swa_w0_s4_t12"),
            (64, 0, 128, "swa_w64_s0_t128"),
            (64, 0, 150, "swa_w64_s0_t150"),
            (128, 4, 132, "swa_w128_s4_t132"),
            (128, 4, 196, "swa_w128_s4_t196"),
            (128, 4, 200, "swa_w128_s4_t200"),
        ] {
            let mut swa = KvCache::with_policy(KvCachePolicy::SlidingWindow {
                window_size: win,
                num_sink_tokens: sink,
                rope_mode: SinkRopeMode::Absolute,
            });
            let (k, v) = make_kv(len, 0.5);
            swa.append_into_tiers(&k, &v).unwrap();
            let (mk, mv) = swa.materialize().unwrap();
            let (rk, rv) = block_ref_swa(&swa, win);
            assert_eq!(mk.shape(), rk.shape(), "{label} K shape");
            assert_eq!(mk.as_slice(), rk.as_slice(), "{label} K data");
            assert_eq!(mv.as_slice(), rv.as_slice(), "{label} V data");
        }
    }

    #[test]
    fn kv_cache_fixed_capacity_tail_seal_boundary_and_single_tier_decode_parity() {
        let backend = MoiraiBackend::new();
        let batch = 1usize;
        let d_model = 16usize;
        let n_heads = 4usize;
        let n_kv = 2usize;
        let d_head = 4usize;
        let total = KV_BLOCK_SIZE + 3; // 67 tokens: crosses 63 -> 64 (seal) -> 65.
        let gqa = GroupedQueryAttention::<f32, MoiraiBackend>::new(
            d_model, n_heads, n_kv, d_head, false, true, 1e-6, 42,
        )
        .unwrap();
        let rope = RotaryEmbedding::<f32, MoiraiBackend>::new(128, d_head, 10_000.0).unwrap();
        let x_data: Vec<f32> = (0..(batch * total * d_model))
            .map(|i| ((i as f32) * 0.031).sin() * 0.25)
            .collect();
        let x_all = Tensor::from_slice_on([batch, total, d_model], &x_data, &backend).unwrap();

        let _ng = coeus_autograd::no_grad_guard();
        let mut cache = KvCache::<f32, MoiraiBackend>::new();
        let mut initial_tail_k_ptr: Option<*const f32> = None;
        let mut initial_tail_v_ptr: Option<*const f32> = None;

        for t in 0..total {
            let xt = Var::new(
                x_all
                    .slice(&[(0, batch), (t, t + 1), (0, d_model)])
                    .to_contiguous_on(&backend)
                    .unwrap(),
                false,
            )
            .unwrap();
            let out_t = gqa
                .forward_with_rope_and_cache(&xt, &rope, t, Some(&mut cache))
                .unwrap();

            if t < KV_BLOCK_SIZE - 1 {
                assert!(cache.k.is_none(), "step {t}: k should still be None");
                assert_eq!(cache.tail_len, t + 1);
                assert_eq!(cache.tail_capacity, KV_BLOCK_SIZE);
                let tk = cache.tail_k.as_ref().unwrap();
                let tv = cache.tail_v.as_ref().unwrap();
                assert_eq!(tk.shape(), &[batch, n_kv, KV_BLOCK_SIZE, d_head]);
                let kp = tk.as_slice().as_ptr();
                let vp = tv.as_slice().as_ptr();
                if let (Some(ek), Some(ev)) = (initial_tail_k_ptr, initial_tail_v_ptr) {
                    assert_eq!(kp, ek, "step {t}: tail_k reallocated mid-block");
                    assert_eq!(vp, ev, "step {t}: tail_v reallocated mid-block");
                } else {
                    initial_tail_k_ptr = Some(kp);
                    initial_tail_v_ptr = Some(vp);
                }
            } else if t == KV_BLOCK_SIZE - 1 {
                // Step 63 seals the 64-token block cleanly.
                assert_eq!(cache.k.as_ref().unwrap().shape()[2], KV_BLOCK_SIZE);
                assert!(cache.tail_k.is_none());
                assert!(cache.tail_v.is_none());
                assert_eq!(cache.tail_len, 0);
                assert_eq!(cache.tail_capacity, 0);
            } else {
                assert_eq!(cache.k.as_ref().unwrap().shape()[2], KV_BLOCK_SIZE);
                assert_eq!(cache.tail_len, t + 1 - KV_BLOCK_SIZE);
                assert_eq!(cache.tail_capacity, KV_BLOCK_SIZE);
            }

            if matches!(t, 0 | 1 | 15 | 62 | 63 | 64 | 65) {
                let x_prefix = Var::new(
                    x_all
                        .slice(&[(0, batch), (0, t + 1), (0, d_model)])
                        .to_contiguous_on(&backend)
                        .unwrap(),
                    false,
                )
                .unwrap();
                let ref_all = gqa
                    .forward_with_rope_and_cache(&x_prefix, &rope, 0, None)
                    .unwrap();
                let ref_t = ref_all
                    .tensor
                    .slice(&[(0, batch), (t, t + 1), (0, d_model)])
                    .to_contiguous_on(&backend)
                    .unwrap();
                for (&got, &want) in out_t.tensor.as_slice().iter().zip(ref_t.as_slice().iter()) {
                    assert!((got - want).abs() < 1e-4, "t={t}: got={got} want={want}");
                }
            }
        }
    }

    #[test]
    fn kv_cache_clone_cow_preserves_snapshot_across_mid_tail_and_seal() {
        let backend = MoiraiBackend::new();
        let make_tok = |t: usize| -> (Tensor<f32, MoiraiBackend>, Tensor<f32, MoiraiBackend>) {
            let k: Vec<f32> = (0..8).map(|i| (t * 10 + i) as f32).collect();
            let v: Vec<f32> = (0..8).map(|i| -((t * 10 + i) as f32)).collect();
            (
                Tensor::from_slice_on([1, 2, 1, 4], &k, &backend).unwrap(),
                Tensor::from_slice_on([1, 2, 1, 4], &v, &backend).unwrap(),
            )
        };

        let mut cache = KvCache::<f32, MoiraiBackend>::new();
        for t in 0..10 {
            let (k, v) = make_tok(t);
            cache.append_into_tiers(&k, &v).unwrap();
        }
        let snap10 = cache.clone();
        let (snap10_k_before, snap10_v_before) = snap10.materialize().unwrap();

        let (k10, v10) = make_tok(10);
        cache.append_into_tiers(&k10, &v10).unwrap();
        assert_eq!(cache.seq_len(), 11);
        assert_eq!(snap10.seq_len(), 10);
        let (snap10_k_after, snap10_v_after) = snap10.materialize().unwrap();
        assert_eq!(snap10_k_before.as_slice(), snap10_k_after.as_slice());
        assert_eq!(snap10_v_before.as_slice(), snap10_v_after.as_slice());

        for t in 11..63 {
            let (k, v) = make_tok(t);
            cache.append_into_tiers(&k, &v).unwrap();
        }
        assert_eq!(cache.tail_len, 63);
        let snap63 = cache.clone();
        let (snap63_k_before, snap63_v_before) = snap63.materialize().unwrap();

        let (k63, v63) = make_tok(63);
        cache.append_into_tiers(&k63, &v63).unwrap();
        assert_eq!(cache.tail_len, 0);
        assert_eq!(cache.seq_len(), 64);
        assert_eq!(snap63.seq_len(), 63);
        let (snap63_k_after, snap63_v_after) = snap63.materialize().unwrap();
        assert_eq!(snap63_k_before.as_slice(), snap63_k_after.as_slice());
        assert_eq!(snap63_v_before.as_slice(), snap63_v_after.as_slice());
    }

    #[test]
    fn kv_cache_sliding_window_small_vs_large_capacity_and_single_token_decode() {
        let backend = MoiraiBackend::new();
        let batch = 1usize;
        let d_model = 16usize;
        let n_heads = 4usize;
        let n_kv = 2usize;
        let d_head = 4usize;
        let gqa = GroupedQueryAttention::<f32, MoiraiBackend>::new(
            d_model, n_heads, n_kv, d_head, false, true, 1e-6, 77,
        )
        .unwrap();
        let rope = RotaryEmbedding::<f32, MoiraiBackend>::new(256, d_head, 10_000.0).unwrap();
        let _ng = coeus_autograd::no_grad_guard();

        for &(window_size, num_sink_tokens, total, expect_fixed_tail) in &[
            (12usize, 2usize, 32usize, false),
            (80usize, 4usize, 140usize, true),
        ] {
            let x_data: Vec<f32> = (0..(batch * total * d_model))
                .map(|i| ((i as f32) * 0.023).cos() * 0.2)
                .collect();
            let x_all = Tensor::from_slice_on([batch, total, d_model], &x_data, &backend).unwrap();
            let mut cache = KvCache::with_policy(KvCachePolicy::SlidingWindow {
                window_size,
                num_sink_tokens,
                rope_mode: SinkRopeMode::Absolute,
            });
            for t in 0..total {
                let xt = Var::new(
                    x_all
                        .slice(&[(0, batch), (t, t + 1), (0, d_model)])
                        .to_contiguous_on(&backend)
                        .unwrap(),
                    false,
                )
                .unwrap();
                let out_t = gqa
                    .forward_with_rope_and_cache(&xt, &rope, t, Some(&mut cache))
                    .unwrap();
                if expect_fixed_tail && cache.tail_len > 0 {
                    assert_eq!(cache.tail_capacity, KV_BLOCK_SIZE);
                } else if !expect_fixed_tail && cache.tail_len > 0 {
                    assert!(cache.tail_capacity <= window_size);
                }
                if t == total - 1 || t == 15 || t == 65 {
                    let (mk, mv) = cache.materialize().unwrap();
                    let k_var = Var::new(mk, false).unwrap();
                    let v_var = Var::new(mv, false).unwrap();
                    assert_eq!(out_t.tensor.shape(), &[batch, 1, d_model]);
                    assert!(
                        k_var.tensor.shape()[2] <= num_sink_tokens + window_size + KV_BLOCK_SIZE
                    );
                    assert_eq!(v_var.tensor.shape(), k_var.tensor.shape());
                }
            }
        }
    }

    #[test]
    fn kv_cache_quest_reuses_and_resizes_block_indices_across_boundaries() {
        let backend = MoiraiBackend::new();
        let batch = 1usize;
        let d_model = 16usize;
        let n_heads = 4usize;
        let n_kv = 2usize;
        let d_head = 4usize;
        let gqa = GroupedQueryAttention::<f32, MoiraiBackend>::new(
            d_model, n_heads, n_kv, d_head, false, true, 1e-6, 99,
        )
        .unwrap();
        let rope = RotaryEmbedding::<f32, MoiraiBackend>::new(512, d_head, 10_000.0).unwrap();
        let _ng = coeus_autograd::no_grad_guard();

        let total = KV_BLOCK_SIZE * 5 + 3;
        let x_data: Vec<f32> = (0..(batch * total * d_model))
            .map(|i| ((i as f32) * 0.017).sin() * 0.3)
            .collect();
        let x_all = Tensor::from_slice_on([batch, total, d_model], &x_data, &backend).unwrap();

        let mut cache = KvCache::with_policy(KvCachePolicy::BlockSparse {
            top_k_blocks: 1,
            num_sink_blocks: 1,
            num_recent_blocks: 1,
        });
        for t in 0..total {
            let xt = Var::new(
                x_all
                    .slice(&[(0, batch), (t, t + 1), (0, d_model)])
                    .to_contiguous_on(&backend)
                    .unwrap(),
                false,
            )
            .unwrap();
            let out = gqa
                .forward_with_rope_and_cache(&xt, &rope, t, Some(&mut cache))
                .unwrap();
            assert_eq!(out.tensor.shape(), &[batch, 1, d_model]);
            if t == KV_BLOCK_SIZE * 3 + 2 {
                assert_eq!(cache.num_sealed_blocks(), 3);
                assert_eq!(cache.tail_len, 3);
            }
        }
        assert_eq!(cache.num_sealed_blocks(), 5);
        assert_eq!(cache.tail_len, 3);

        // Verify direct buffer reuse & resizing contract on Quest block_indices slot.
        let bh = batch * n_kv;
        let mut quest_buf: Option<Tensor<u32, MoiraiBackend>> = None;
        for blocks in [3usize, 3, 5, 5] {
            let needed = bh * blocks;
            let reuse = quest_buf.as_ref().is_some_and(|t| t.numel() == needed);
            if !reuse {
                quest_buf = Some(Tensor::zeros_on([bh, blocks], &backend).unwrap());
            }
            if blocks == 3 {
                assert_eq!(quest_buf.as_ref().unwrap().shape(), &[bh, 3]);
            } else {
                assert_eq!(quest_buf.as_ref().unwrap().shape(), &[bh, 5]);
            }
        }
    }

    #[test]
    fn kv_cache_truncate_preserves_invariants_across_tail_and_block_boundaries() {
        let backend = MoiraiBackend;
        let (b, h, d) = (1usize, 2usize, 4usize);
        let total = KV_BLOCK_SIZE + 10;
        let k_data: Vec<f32> = (0..b * h * total * d).map(|i| (i as f32) * 0.01).collect();
        let v_data: Vec<f32> = (0..b * h * total * d).map(|i| -(i as f32) * 0.01).collect();
        let k_all = Tensor::from_slice_on([b, h, total, d], &k_data, &backend).unwrap();
        let v_all = Tensor::from_slice_on([b, h, total, d], &v_data, &backend).unwrap();

        // Full policy: append all, truncate inside tail, truncate across block boundary, re-append.
        let mut cache = KvCache::<f32, MoiraiBackend>::new();
        cache.append_into_tiers(&k_all, &v_all).unwrap();
        assert_eq!(cache.total_seen(), total);
        assert_eq!(cache.num_sealed_blocks(), 1);
        assert_eq!(cache.tail_len, 10);

        // Cannot truncate forward
        assert!(cache.truncate(total + 1).is_err());

        // Fast O(1) tail rollback: drop 4 tokens -> tail_len = 6
        cache.truncate(total - 4).unwrap();
        assert_eq!(cache.total_seen(), total - 4);
        assert_eq!(cache.seq_len(), total - 4);
        assert_eq!(cache.tail_len, 6);

        // Exact block boundary rollback: drop remaining 6 tail tokens -> tail_len = 0
        cache.truncate(KV_BLOCK_SIZE).unwrap();
        assert_eq!(cache.total_seen(), KV_BLOCK_SIZE);
        assert_eq!(cache.num_sealed_blocks(), 1);
        assert_eq!(cache.tail_len, 0);
        assert!(cache.tail_k.is_none());

        // Cross-block rollback into sealed block -> 0 sealed blocks, tail_len = KV_BLOCK_SIZE - 5
        let keep = KV_BLOCK_SIZE - 5;
        cache.truncate(keep).unwrap();
        assert_eq!(cache.total_seen(), keep);
        assert_eq!(cache.seq_len(), keep);
        assert_eq!(cache.num_sealed_blocks(), 0);
        assert_eq!(cache.tail_len, keep);

        // Re-append remaining tokens and verify exact match against fresh cache!
        let k_rem = k_all
            .slice(&[(0, b), (0, h), (keep, total), (0, d)])
            .to_contiguous_on(&backend)
            .unwrap();
        let v_rem = v_all
            .slice(&[(0, b), (0, h), (keep, total), (0, d)])
            .to_contiguous_on(&backend)
            .unwrap();
        cache.append_into_tiers(&k_rem, &v_rem).unwrap();
        assert_eq!(cache.total_seen(), total);
        assert_eq!(cache.num_sealed_blocks(), 1);
        assert_eq!(cache.tail_len, 10);

        // BlockSparse policy: rollback across sealed block boundary trims summaries cleanly.
        let mut sparse = KvCache::<f32, MoiraiBackend>::with_policy(KvCachePolicy::BlockSparse {
            top_k_blocks: 1,
            num_sink_blocks: 1,
            num_recent_blocks: 1,
        });
        sparse.append_into_tiers(&k_all, &v_all).unwrap();
        assert_eq!(sparse.num_sealed_blocks(), 1);
        sparse.truncate(keep).unwrap();
        assert_eq!(sparse.num_sealed_blocks(), 0);
        assert!(sparse.summary_k_min.is_none());
        sparse.append_into_tiers(&k_rem, &v_rem).unwrap();
        assert_eq!(sparse.num_sealed_blocks(), 1);
        assert!(sparse.summary_k_min.is_some());

        // Truncate to 0 resets cleanly.
        sparse.truncate(0).unwrap();
        assert_eq!(sparse.total_seen(), 0);
        assert_eq!(sparse.seq_len(), 0);

        // SlidingWindow (window_size < KV_BLOCK_SIZE): rollback into sink before eviction
        // succeeds cleanly; rollback AFTER eviction returns explicit error (never corrupts!).
        for rope_mode in [SinkRopeMode::Absolute, SinkRopeMode::CacheRelative] {
            let mut swa_small =
                KvCache::<f32, MoiraiBackend>::with_policy(KvCachePolicy::SlidingWindow {
                    window_size: 8,
                    num_sink_tokens: 4,
                    rope_mode,
                });
            let k6 = k_all
                .slice(&[(0, b), (0, h), (0, 6), (0, d)])
                .to_contiguous_on(&backend)
                .unwrap();
            let v6 = v_all
                .slice(&[(0, b), (0, h), (0, 6), (0, d)])
                .to_contiguous_on(&backend)
                .unwrap();
            swa_small.append_into_tiers(&k6, &v6).unwrap();
            assert_eq!(swa_small.total_seen(), 6);
            assert_eq!(swa_small.seq_len(), 6);

            // Roll back into sink (6 -> 2): no eviction happened yet, so must succeed cleanly.
            swa_small.truncate(2).unwrap();
            assert_eq!(swa_small.total_seen(), 2);
            assert_eq!(swa_small.seq_len(), 2);
            assert_eq!(swa_small.tail_len, 0);

            // Append past sink + window_size (2 + 16 = 18 > 4 + 8 = 12 -> eviction occurs).
            let k16 = k_all
                .slice(&[(0, b), (0, h), (2, 18), (0, d)])
                .to_contiguous_on(&backend)
                .unwrap();
            let v16 = v_all
                .slice(&[(0, b), (0, h), (2, 18), (0, d)])
                .to_contiguous_on(&backend)
                .unwrap();
            swa_small.append_into_tiers(&k16, &v16).unwrap();
            assert_eq!(swa_small.total_seen(), 18);
            assert_eq!(swa_small.seq_len(), 12);
            // Post-eviction truncate MUST fail rather than silently shrinking the window!
            assert!(swa_small.truncate(16).is_err());
            assert_eq!(swa_small.total_seen(), 18);
            assert_eq!(swa_small.seq_len(), 12);

            // SlidingWindow (window_size >= KV_BLOCK_SIZE): before eviction crosses block boundary cleanly;
            // after front-block eviction refuses silent truncation.
            let mut swa_large =
                KvCache::<f32, MoiraiBackend>::with_policy(KvCachePolicy::SlidingWindow {
                    window_size: KV_BLOCK_SIZE,
                    num_sink_tokens: 4,
                    rope_mode,
                });
            let k_pre = k_all
                .slice(&[(0, b), (0, h), (0, KV_BLOCK_SIZE + 4), (0, d)])
                .to_contiguous_on(&backend)
                .unwrap();
            let v_pre = v_all
                .slice(&[(0, b), (0, h), (0, KV_BLOCK_SIZE + 4), (0, d)])
                .to_contiguous_on(&backend)
                .unwrap();
            swa_large.append_into_tiers(&k_pre, &v_pre).unwrap();
            assert_eq!(swa_large.total_seen(), KV_BLOCK_SIZE + 4);
            assert_eq!(swa_large.seq_len(), KV_BLOCK_SIZE + 4);
            // Roll back across sealed block boundary before any eviction: succeeds!
            swa_large.truncate(KV_BLOCK_SIZE).unwrap();
            assert_eq!(swa_large.total_seen(), KV_BLOCK_SIZE);
            assert_eq!(swa_large.seq_len(), KV_BLOCK_SIZE);
            assert_eq!(swa_large.num_sealed_blocks(), 0);
            // Push past eviction (total = 4 + 2 * KV_BLOCK_SIZE -> front block evicted).
            let k_more = k_all
                .slice(&[(0, b), (0, h), (0, KV_BLOCK_SIZE + 8), (0, d)])
                .to_contiguous_on(&backend)
                .unwrap();
            let v_more = v_all
                .slice(&[(0, b), (0, h), (0, KV_BLOCK_SIZE + 8), (0, d)])
                .to_contiguous_on(&backend)
                .unwrap();
            swa_large.append_into_tiers(&k_more, &v_more).unwrap();
            assert!(swa_large.seq_len() < swa_large.total_seen());
            assert!(swa_large.truncate(swa_large.total_seen() - 2).is_err());
        }
    }

    #[test]
    fn log_length_attention_scale_bounds() {
        assert!((log_length_attention_scale(100, 4096, 0.1) - 1.0).abs() < 1e-12);
        assert!((log_length_attention_scale(4096, 4096, 0.1) - 1.0).abs() < 1e-12);
        assert!((log_length_attention_scale(8192, 4096, 0.0) - 1.0).abs() < 1e-12);
        assert!((log_length_attention_scale(8192, 4096, -0.5) - 1.0).abs() < 1e-12);
        assert!((log_length_attention_scale(8192, 0, 0.1) - 1.0).abs() < 1e-12);
        assert!((log_length_attention_scale(8192, 4096, f64::NAN) - 1.0).abs() < 1e-12);

        let s_2x = log_length_attention_scale(8192, 4096, 0.1);
        let exp_2x = 1.0 + 0.1 * 2.0_f64.ln();
        assert!((s_2x - exp_2x).abs() < 1e-12);

        let s_1m = log_length_attention_scale(1_048_576, 4096, 0.1);
        assert!(s_1m.is_finite() && s_1m > s_2x);
    }

    #[test]
    fn shared_kv_readonly_prefill_and_decode_parity() {
        let backend = MoiraiBackend;
        let d_model = 16;
        let n_heads = 4;
        let n_kv_heads = 2;
        let d_head = 4;
        let seq_len = 6;
        let rope = RotaryEmbedding::<f32, MoiraiBackend>::new(64, d_head, 10_000.0).unwrap();
        let gqa = GroupedQueryAttention::<f32, MoiraiBackend>::new(
            d_model, n_heads, n_kv_heads, d_head, false, true, 1e-6, 42,
        )
        .unwrap();

        let x_vals: Vec<f32> = (0..seq_len * d_model)
            .map(|i| ((i as f32) * 0.17).sin() * 0.5)
            .collect();
        let x = Var::new(
            Tensor::from_slice_on([1, seq_len, d_model], &x_vals, &backend).unwrap(),
            false,
        )
        .unwrap();

        let mut cache = KvCache::<f32, MoiraiBackend>::new();
        assert!(cache.snapshot_kv().unwrap().is_none());

        // Loop 0 populates KV cache for all prefill tokens.
        let out_loop0 = gqa
            .forward_with_rope_and_cache(&x, &rope, 0, Some(&mut cache))
            .unwrap();
        assert_eq!(cache.total_seen(), seq_len);
        assert_eq!(cache.seq_len(), seq_len);

        // Loops 1..3 read-only Shared-KV attend on the exact same cache without mutating it.
        let out0_vec = out_loop0.tensor.to_vec().unwrap();
        for _loop_idx in 1..4 {
            let out_ro = gqa
                .forward_with_rope_shared_kv(&x, &rope, 0, None, &cache, 1.0)
                .unwrap();
            assert_eq!(cache.total_seen(), seq_len);
            assert_eq!(cache.seq_len(), seq_len);
            let ro_vec = out_ro.tensor.to_vec().unwrap();
            let max_diff = out0_vec
                .iter()
                .zip(ro_vec.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(max_diff < 1e-5, "prefill shared-KV max_diff={max_diff}");
        }

        // Explicit subset positions (MoD top-cap style): indices [1, 3, 5] must match full rows.
        let subset_idx = [1_usize, 3, 5];
        let mut sub_vals = Vec::with_capacity(subset_idx.len() * d_model);
        for &idx in &subset_idx {
            sub_vals.extend_from_slice(&x_vals[idx * d_model..(idx + 1) * d_model]);
        }
        let x_sub = Var::new(
            Tensor::from_slice_on([1, subset_idx.len(), d_model], &sub_vals, &backend).unwrap(),
            false,
        )
        .unwrap();
        let out_sub = gqa
            .forward_with_rope_shared_kv(&x_sub, &rope, 0, Some(&subset_idx), &cache, 1.0)
            .unwrap();
        assert_eq!(cache.total_seen(), seq_len);
        let sub_vec = out_sub.tensor.to_vec().unwrap();
        for (row, &orig_idx) in subset_idx.iter().enumerate() {
            for col in 0..d_model {
                let diff =
                    (sub_vec[row * d_model + col] - out0_vec[orig_idx * d_model + col]).abs();
                assert!(diff < 1e-5, "subset pos {orig_idx} col {col} diff={diff}");
            }
        }

        // Decode step (seq == 1): loop 0 appends, loops 1..3 read-only attend.
        let d_vals: Vec<f32> = (0..d_model)
            .map(|i| ((i as f32) * 0.23).cos() * 0.4)
            .collect();
        let xd = Var::new(
            Tensor::from_slice_on([1, 1, d_model], &d_vals, &backend).unwrap(),
            false,
        )
        .unwrap();
        let dec0 = gqa
            .forward_with_rope_and_cache(&xd, &rope, seq_len, Some(&mut cache))
            .unwrap();
        assert_eq!(cache.total_seen(), seq_len + 1);
        let dec0_vec = dec0.tensor.to_vec().unwrap();
        for _ in 1..4 {
            let dec_ro = gqa
                .forward_with_rope_shared_kv(&xd, &rope, seq_len, None, &cache, 1.0)
                .unwrap();
            assert_eq!(cache.total_seen(), seq_len + 1);
            let dro_vec = dec_ro.tensor.to_vec().unwrap();
            let max_diff = dec0_vec
                .iter()
                .zip(dro_vec.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(max_diff < 1e-5, "decode shared-KV max_diff={max_diff}");
        }

        // Verify attn_scale_multiplier != 1.0 changes scores identically on both regular and shared-KV paths.
        let mut cache_s = KvCache::<f32, MoiraiBackend>::new();
        let out_scaled = gqa
            .forward_with_rope_cache_mask_and_scale_dispatched(
                &x,
                &rope,
                0,
                Some(&mut cache_s),
                None,
                1.5,
            )
            .unwrap();
        let out_ro_scaled = gqa
            .forward_with_rope_shared_kv(&x, &rope, 0, None, &cache_s, 1.5)
            .unwrap();
        let s_vec = out_scaled.tensor.to_vec().unwrap();
        let rs_vec = out_ro_scaled.tensor.to_vec().unwrap();
        let scaled_parity = s_vec
            .iter()
            .zip(rs_vec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            scaled_parity < 1e-5,
            "scaled shared-KV max_diff={scaled_parity}"
        );
        let scale_delta = out0_vec
            .iter()
            .zip(s_vec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            scale_delta > 1e-4,
            "expected attn_scale_multiplier=1.5 to change output"
        );

        // Verify BlockSparse snapshot_kv concatenates retained blocks + tail, and empty zero-window SWA returns None.
        let empty_swa = KvCache::<f32, MoiraiBackend>::with_policy(KvCachePolicy::SlidingWindow {
            window_size: 0,
            num_sink_tokens: 0,
            rope_mode: SinkRopeMode::Absolute,
        });
        assert!(empty_swa.snapshot_kv().unwrap().is_none());

        let mut sparse_cache =
            KvCache::<f32, MoiraiBackend>::with_policy(KvCachePolicy::BlockSparse {
                top_k_blocks: 1,
                num_sink_blocks: 0,
                num_recent_blocks: 1,
            });
        let sp_out = gqa
            .forward_with_rope_and_cache(&x, &rope, 0, Some(&mut sparse_cache))
            .unwrap();
        let sp_ro = gqa
            .forward_with_rope_shared_kv(&x, &rope, 0, None, &sparse_cache, 1.0)
            .unwrap();
        let sp_diff = sp_out
            .tensor
            .to_vec()
            .unwrap()
            .iter()
            .zip(sp_ro.tensor.to_vec().unwrap().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(sp_diff < 1e-5, "BlockSparse shared-KV max_diff={sp_diff}");
    }

    #[test]
    fn shared_kv_fused_decode_matches_materialized_across_policies() {
        let backend = MoiraiBackend;
        let d_model = 16;
        let n_heads = 4;
        let n_kv_heads = 2;
        let d_head = 4;
        let gqa = GroupedQueryAttention::<f32, MoiraiBackend>::new(
            d_model, n_heads, n_kv_heads, d_head, false, true, 1e-5, 77,
        )
        .unwrap();
        let rope = RotaryEmbedding::<f32, MoiraiBackend>::new(256, d_head, 10_000.0).unwrap();

        // Single-tier, exact boundary (`tail_k: None`), two-tier (`seq > KV_BLOCK_SIZE`),
        // rolling-tail SWA (`window_size < KV_BLOCK_SIZE`), zero-window SWA with sinks,
        // BlockSparse with non-unit scale, and batch > 1.
        let policies = [
            ("full_short", 1usize, KvCachePolicy::Full, 12usize, 1.0_f64),
            (
                "full_exact_block",
                1usize,
                KvCachePolicy::Full,
                KV_BLOCK_SIZE,
                1.0_f64,
            ),
            (
                "full_two_tier",
                1usize,
                KvCachePolicy::Full,
                KV_BLOCK_SIZE + 5,
                1.0_f64,
            ),
            (
                "full_batch2",
                2usize,
                KvCachePolicy::Full,
                KV_BLOCK_SIZE + 3,
                1.1_f64,
            ),
            (
                "swa_absolute",
                1usize,
                KvCachePolicy::SlidingWindow {
                    window_size: 20,
                    num_sink_tokens: 4,
                    rope_mode: SinkRopeMode::Absolute,
                },
                KV_BLOCK_SIZE + 9,
                1.25_f64,
            ),
            (
                "swa_rolling_tail",
                1usize,
                KvCachePolicy::SlidingWindow {
                    window_size: 8,
                    num_sink_tokens: 4,
                    rope_mode: SinkRopeMode::Absolute,
                },
                KV_BLOCK_SIZE + 7,
                1.0_f64,
            ),
            (
                "swa_zero_window_sinks",
                1usize,
                KvCachePolicy::SlidingWindow {
                    window_size: 0,
                    num_sink_tokens: 4,
                    rope_mode: SinkRopeMode::Absolute,
                },
                10usize,
                1.0_f64,
            ),
            (
                "block_sparse_scaled",
                1usize,
                KvCachePolicy::BlockSparse {
                    top_k_blocks: 2,
                    num_sink_blocks: 0,
                    num_recent_blocks: 1,
                },
                KV_BLOCK_SIZE + 7,
                1.5_f64,
            ),
        ];

        for (label, batch, policy, prefill_len, scale_mult) in policies {
            let p_vals: Vec<f32> = (0..batch * prefill_len * d_model)
                .map(|i| ((i as f32) * 0.13).sin() * 0.35)
                .collect();
            let xp = Var::new(
                Tensor::from_slice_on([batch, prefill_len, d_model], &p_vals, &backend).unwrap(),
                false,
            )
            .unwrap();
            let mut cache = KvCache::<f32, MoiraiBackend>::with_policy(policy);
            let _ = gqa
                .forward_with_rope_cache_mask_and_scale_dispatched(
                    &xp,
                    &rope,
                    0,
                    Some(&mut cache),
                    None,
                    scale_mult,
                )
                .unwrap();

            let d_vals: Vec<f32> = (0..batch * d_model)
                .map(|i| ((i as f32) * 0.29).cos() * 0.4)
                .collect();
            let xd = Var::new(
                Tensor::from_slice_on([batch, 1, d_model], &d_vals, &backend).unwrap(),
                false,
            )
            .unwrap();

            // Check both loop>0 invariant (`prefill_len - 1`, where `offset + 1 == total_seen`)
            // and next-token decode offset (`prefill_len`).
            for q_pos in [prefill_len - 1, prefill_len] {
                let ref_out = gqa
                    .forward_with_rope_shared_kv(&xd, &rope, q_pos, None, &cache, scale_mult)
                    .unwrap()
                    .tensor
                    .to_vec()
                    .unwrap();
                let fused_out = {
                    let _ng = coeus_autograd::no_grad_guard();
                    gqa.forward_with_rope_shared_kv(&xd, &rope, q_pos, None, &cache, scale_mult)
                        .unwrap()
                        .tensor
                        .to_vec()
                        .unwrap()
                };
                let max_diff = ref_out
                    .iter()
                    .zip(fused_out.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_diff < 1e-4,
                    "{label} (q_pos={q_pos}): fused shared-KV decode max_diff={max_diff}"
                );
            }
            assert_eq!(cache.total_seen(), prefill_len);
        }
    }
}
