use super::ops::{
    alloc_padded_tail, concat_dim2, concat_slice_dim2, rebuild_swa_committed, write_tail_slot,
};
use super::{KvCache, KV_BLOCK_SIZE};
use crate::attention::sparse::{BlockSummary, KvBlock, KvCachePolicy, SinkRopeMode};
use coeus_core::Scalar;
use coeus_tensor::Tensor;

impl<T: Scalar, B: coeus_ops::BackendOps<T> + Default> KvCache<T, B> {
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


        self.append_into_tiers_slow(k_new, v_new, new_len, sink_len, next_total_seen)
    }
}
