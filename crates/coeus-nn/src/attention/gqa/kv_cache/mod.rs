mod append;
mod append_slow;
mod materialize;
pub(crate) mod ops;
mod truncate;

use crate::attention::sparse::{
    score_blocks_quest_host, score_blocks_quest_stacked_host, select_top_k_blocks, BlockSummary,
    KvBlock, KvCachePolicy, SinkRopeMode,
};
use coeus_core::{MoiraiBackend, Scalar};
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
    pub(crate) policy: KvCachePolicy,
    /// Committed key history `[batch, n_kv_heads, committed_len, d_head]`.
    pub k: Option<Tensor<T, B>>,
    /// Committed value history `[batch, n_kv_heads, committed_len, d_head]`.
    pub v: Option<Tensor<T, B>>,
    /// Pinned leading sink keys `[batch, n_kv_heads, sink_len, d_head]` (`SlidingWindow` policy).
    pub(super) sink_k: Option<Tensor<T, B>>,
    /// Pinned leading sink values `[batch, n_kv_heads, sink_len, d_head]` (`SlidingWindow` policy).
    pub(super) sink_v: Option<Tensor<T, B>>,
    /// Sealed fixed-size blocks (`KV_BLOCK_SIZE` tokens each) in chronological order.
    pub(crate) blocks: VecDeque<KvBlock<T, B>>,
    /// Pre-stacked Quest minimum key summaries `[batch, n_kv_heads, num_sealed, d_head]` (`BlockSparse` policy).
    pub(crate) summary_k_min: Option<Tensor<T, B>>,
    /// Pre-stacked Quest maximum key summaries `[batch, n_kv_heads, num_sealed, d_head]` (`BlockSparse` policy).
    pub(crate) summary_k_max: Option<Tensor<T, B>>,
    /// Hot tail keys `[batch, n_kv_heads, tail_capacity, d_head]` (`tail_len` valid leading tokens).
    pub(crate) tail_k: Option<Tensor<T, B>>,
    /// Hot tail values `[batch, n_kv_heads, tail_capacity, d_head]` (`tail_len` valid leading tokens).
    pub(crate) tail_v: Option<Tensor<T, B>>,
    /// Number of valid leading tokens currently populated in `tail_k`/`tail_v`.
    pub(crate) tail_len: usize,
    /// Physical sequence capacity of `tail_k`/`tail_v` (`KV_BLOCK_SIZE` for fixed-capacity tiers,
    /// or exact `tail_len` for `SlidingWindow` with `window_size < KV_BLOCK_SIZE`).
    pub(super) tail_capacity: usize,
    /// Reusable device-resident `u32` Quest block-index selection buffer (`BlockSparse` policy).
    pub(crate) quest_block_indices: Option<Tensor<u32, B>>,
    /// Total logical tokens appended since creation/reset (monotonic even after eviction).
    pub(super) total_seen: usize,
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
