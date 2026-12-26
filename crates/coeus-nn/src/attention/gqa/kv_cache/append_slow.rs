use super::ops::{
    alloc_padded_tail, compact_dim2_if_needed, concat_dim2, concat_slice_dim2,
    rebuild_swa_committed,
};
use super::{KvCache, KV_BLOCK_SIZE};
use crate::attention::sparse::{BlockSummary, KvBlock, KvCachePolicy, SinkRopeMode};
use coeus_core::Scalar;
use coeus_tensor::Tensor;

impl<T: Scalar, B: coeus_ops::BackendOps<T> + Default> KvCache<T, B> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn append_into_tiers_slow(
        &mut self,
        k_new: &Tensor<T, B>,
        v_new: &Tensor<T, B>,
        new_len: usize,
        sink_len: usize,
        next_total_seen: usize,
    ) -> Result<(), B::Error>
    where
        B: coeus_ops::CatOps<T>,
        B::Error: From<coeus_core::BackendError>,
    {
        let backend = B::default();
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

}
