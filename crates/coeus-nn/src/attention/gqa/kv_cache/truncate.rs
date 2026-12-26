use super::ops::{alloc_padded_tail, compact_dim2_if_needed};
use super::{KvCache, KV_BLOCK_SIZE};
use crate::attention::sparse::{KvBlock, KvCachePolicy, SinkRopeMode};
use coeus_core::Scalar;
use coeus_tensor::Tensor;

impl<T: Scalar, B: coeus_ops::BackendOps<T> + Default> KvCache<T, B> {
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
}
