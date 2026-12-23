//! Blocked KV-cache policies, Quest block summaries, and zero-shot sparse /
//! sliding-window-with-sink block selection helpers.

use coeus_core::Scalar;
use coeus_tensor::Tensor;

/// Positional encoding strategy used when [`KvCachePolicy::SlidingWindow`]
/// evicts old blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SinkRopeMode {
    /// Store post-RoPE keys at their original absolute sequence positions
    /// (Mistral / Qwen sliding-window semantics).
    #[default]
    Absolute,
    /// Store pre-RoPE keys and re-apply RoPE by active cache slot index
    /// `0..(sink + window)` at attention time (StreamingLLM unbounded context
    /// past `max_position_embeddings`).
    CacheRelative,
}

/// Eviction and sparse-retrieval policy governing [`super::gqa::KvCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvCachePolicy {
    /// Retain all sealed 64-token blocks and attend over the full history.
    #[default]
    Full,
    /// Retain pinned sink tokens plus the most recent `window_size` tokens via
    /// $O(1)$ front-block eviction.
    SlidingWindow {
        /// Maximum number of non-sink recent tokens retained in cache.
        window_size: usize,
        /// Number of initial sink tokens pinned at the front of the cache.
        num_sink_tokens: usize,
        /// RoPE mode (`Absolute` vs StreamingLLM `CacheRelative`).
        rope_mode: SinkRopeMode,
    },
    /// Retain all sealed blocks with lightweight `k_min`/`k_max` summaries and
    /// attend at decode only over sink blocks, recent blocks, the active tail,
    /// and the top-`top_k_blocks` middle blocks scored by the Quest upper bound.
    BlockSparse {
        /// Number of non-pinned sealed blocks retrieved per decode step.
        top_k_blocks: usize,
        /// Number of leading sealed blocks always pinned.
        num_sink_blocks: usize,
        /// Number of trailing sealed blocks always pinned.
        num_recent_blocks: usize,
    },
}

/// Per-block min/max key summary (`3.125%` memory overhead for block size 64)
/// used by Quest block-sparse attention to compute exact inner-product upper
/// bounds without reading full key blocks.
#[derive(Clone)]
pub struct BlockSummary<T: Scalar, B: coeus_ops::BackendOps<T> + Default> {
    /// Elementwise minimum key per KV head across the block: `[batch, n_kv, 1, d_head]`.
    pub k_min: Tensor<T, B>,
    /// Elementwise maximum key per KV head across the block: `[batch, n_kv, 1, d_head]`.
    pub k_max: Tensor<T, B>,
    /// Optional elementwise mean key per KV head across the block: `[batch, n_kv, 1, d_head]`.
    pub k_mean: Option<Tensor<T, B>>,
}

impl<T: Scalar, B: coeus_ops::BackendOps<T> + Default> BlockSummary<T, B> {
    /// Build a Quest `(k_min, k_max)` summary from a sealed key block
    /// `[batch, n_kv, block_len, d_head]` on-device.
    ///
    /// # Errors
    ///
    /// Returns a backend error if `min_axis` or `max_axis` fails.
    pub fn from_keys(k_block: &Tensor<T, B>, backend: &B) -> Result<Self, B::Error> {
        let k_min = coeus_ops::min_axis(k_block, 2, backend)?;
        let k_max = coeus_ops::max_axis(k_block, 2, backend)?;
        Ok(Self {
            k_min,
            k_max,
            k_mean: None,
        })
    }

    /// Build a Quest `(k_min, k_max, k_mean)` summary from a sealed key block
    /// `[batch, n_kv, block_len, d_head]` on-device.
    ///
    /// # Errors
    ///
    /// Returns a backend error if `min_axis`, `max_axis`, or `mean_axis` fails.
    pub fn from_keys_with_mean(k_block: &Tensor<T, B>, backend: &B) -> Result<Self, B::Error>
    where
        T: coeus_core::FloatElement,
    {
        let k_min = coeus_ops::min_axis(k_block, 2, backend)?;
        let k_max = coeus_ops::max_axis(k_block, 2, backend)?;
        let k_mean = coeus_ops::mean_axis(k_block, 2, backend)?;
        Ok(Self {
            k_min,
            k_max,
            k_mean: Some(k_mean),
        })
    }
}

/// One sealed fixed-length block of cached keys and values plus its optional
/// Quest summary.
#[derive(Clone)]
pub struct KvBlock<T: Scalar, B: coeus_ops::BackendOps<T> + Default> {
    /// Sealed keys `[batch, n_kv, block_len, d_head]`.
    pub k: Tensor<T, B>,
    /// Sealed values `[batch, n_kv, block_len, d_head]`.
    pub v: Tensor<T, B>,
    /// Optional Quest bounding-box summary for `BlockSparse` retrieval.
    pub summary: Option<BlockSummary<T, B>>,
}

impl<T: Scalar, B: coeus_ops::BackendOps<T> + Default> KvBlock<T, B> {
    /// Sequence length (number of tokens) stored in this sealed block.
    #[must_use]
    pub fn len(&self) -> usize {
        self.k.shape()[2]
    }

    /// Whether this block contains zero tokens.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Compute the exact Quest inner-product upper-bound score for one query vector
/// `q` against one key bounding box `(k_min, k_max)`:
///
/// ```text
/// score(q, [k_min, k_max]) = sum_d max(q_d * k_min_d, q_d * k_max_d)
/// ```
///
/// Because linear functions attain their maximum over a hyperrectangle at one
/// of its corners independently per coordinate, this strictly upper-bounds
/// `q · k` for every key `k` inside the block.
#[must_use]
pub fn quest_upper_bound_dot(q: &[f64], k_min: &[f64], k_max: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    for ((&qd, &lo), &hi) in q.iter().zip(k_min.iter()).zip(k_max.iter()) {
        sum += (qd * lo).max(qd * hi);
    }
    sum
}

/// Compute per-block Quest upper-bound scores **on-device** against pre-stacked
/// `[batch, n_kv, num_blocks, d_head]` summary tensors (zero per-token
/// concatenation), performing only a single device-to-host readback of the
/// scalar `[batch * n_kv, num_blocks]` scores per layer.
///
/// Expects `q_group` shaped `[batch * n_kv, n_rep, d_head]` and both stacked
/// summary tensors containing `batch * n_kv * num_blocks * d_head` elements.
///
/// # Errors
///
/// Returns a [`coeus_core::BackendError::ShapeMismatch`] if buffer lengths do
/// not match the declared GQA dimensions, or a backend dispatch error.
#[allow(clippy::too_many_arguments)]
pub fn score_blocks_quest_stacked_host<T, B>(
    q_group: &Tensor<T, B>,
    k_min_stacked: &Tensor<T, B>,
    k_max_stacked: &Tensor<T, B>,
    num_blocks: usize,
    batch: usize,
    n_kv: usize,
    n_rep: usize,
    d_head: usize,
    backend: &B,
) -> Result<Vec<f64>, B::Error>
where
    T: coeus_core::Float + coeus_core::NumericElement,
    B: coeus_ops::BackendOps<T> + coeus_ops::CatOps<T> + Default,
    B::Error: From<coeus_core::BackendError>,
{
    if num_blocks == 0 {
        return Ok(Vec::new());
    }
    let bh = batch
        .checked_mul(n_kv)
        .ok_or_else(|| coeus_core::BackendError::ShapeMismatch {
            operation: "score_blocks_quest_stacked_host",
            lhs: vec![batch, n_kv],
            rhs: vec![usize::MAX],
        })?;
    let expected_q = bh
        .checked_mul(n_rep)
        .and_then(|v| v.checked_mul(d_head))
        .ok_or_else(|| coeus_core::BackendError::ShapeMismatch {
            operation: "score_blocks_quest_stacked_host",
            lhs: vec![batch, n_kv, n_rep, d_head],
            rhs: vec![q_group.numel()],
        })?;
    if q_group.numel() != expected_q {
        return Err(coeus_core::BackendError::ShapeMismatch {
            operation: "score_blocks_quest_stacked_host",
            lhs: vec![expected_q],
            rhs: vec![q_group.numel()],
        }
        .into());
    }
    let expected_k = bh
        .checked_mul(num_blocks)
        .and_then(|v| v.checked_mul(d_head))
        .ok_or_else(|| coeus_core::BackendError::ShapeMismatch {
            operation: "score_blocks_quest_stacked_host",
            lhs: vec![batch, n_kv, num_blocks, d_head],
            rhs: vec![k_min_stacked.numel()],
        })?;
    if k_min_stacked.numel() != expected_k {
        return Err(coeus_core::BackendError::ShapeMismatch {
            operation: "score_blocks_quest_stacked_host",
            lhs: vec![expected_k],
            rhs: vec![k_min_stacked.numel()],
        }
        .into());
    }
    if k_max_stacked.numel() != expected_k {
        return Err(coeus_core::BackendError::ShapeMismatch {
            operation: "score_blocks_quest_stacked_host",
            lhs: vec![expected_k],
            rhs: vec![k_max_stacked.numel()],
        }
        .into());
    }
    if expected_q == 0 || expected_k == 0 {
        return Ok(vec![0.0_f64; num_blocks]);
    }
    if !q_group.is_contiguous() || !k_min_stacked.is_contiguous() || !k_max_stacked.is_contiguous()
    {
        return Err(coeus_core::BackendError::Storage {
            operation: "score_blocks_quest_stacked_host",
            reason: "q_group, k_min_stacked, and k_max_stacked must be contiguous".to_owned(),
        }
        .into());
    }

    let q_4d = q_group.reshape([bh, n_rep, 1, d_head]);
    let kmin_4d = k_min_stacked.reshape([bh, 1, num_blocks, d_head]);
    let kmax_4d = k_max_stacked.reshape([bh, 1, num_blocks, d_head]);
    let prod_min = coeus_ops::mul(&q_4d, &kmin_4d, backend)?;
    let prod_max = coeus_ops::mul(&q_4d, &kmax_4d, backend)?;
    let corner_max = if std::mem::size_of::<T>() == 2 {
        let stacked = coeus_ops::cat_on_device(&[&prod_min, &prod_max], 3)?;
        // Note: cat along dim 3 yields `[bh, n_rep, num_blocks, 2*d_head]`;
        // split via reshape to pair each coordinate before reducing!
        let paired = stacked.reshape([bh, n_rep, num_blocks, 2, d_head]);
        coeus_ops::max_axis(&paired, 3, backend)?.reshape([bh, n_rep, num_blocks, d_head])
    } else {
        coeus_ops::maximum(&prod_min, &prod_max, backend)?
    };
    // Sum over d_head -> [bh, n_rep, num_blocks, 1], then max over n_rep -> [bh, 1, num_blocks, 1].
    let per_rep = coeus_ops::sum_axis(&corner_max, 3, backend)?;
    let per_group = coeus_ops::max_axis(&per_rep, 1, backend)?;

    // Single D2H readback of `[bh * num_blocks]` scalar scores per layer.
    let host_scores = per_group.host_cow_on(backend)?;
    let mut scores = vec![0.0_f64; num_blocks];
    for g in 0..bh {
        let off = g * num_blocks;
        for b in 0..num_blocks {
            scores[b] += coeus_core::NumericElement::to_f64(host_scores[off + b]);
        }
    }
    Ok(scores)
}

/// Compute per-block Quest upper-bound scores **on-device** aggregated over
/// batch, KV heads, and query head replicas (`max` across `n_rep` per KV head
/// so the bound holds for every query head in the group, summed across KV heads
/// and batch), performing only a single device-to-host readback of the scalar
/// `[batch * n_kv, num_blocks]` scores per layer.
///
/// Expects `q_group` shaped `[batch * n_kv, n_rep, d_head]` and each summary
/// tensor shaped `[batch, n_kv, 1, d_head]`.
///
/// # Errors
///
/// Returns a [`coeus_core::BackendError::ShapeMismatch`] if buffer lengths do
/// not match the declared GQA dimensions, or a backend dispatch error.
pub fn score_blocks_quest_host<T, B>(
    q_group: &Tensor<T, B>,
    summaries: &[&BlockSummary<T, B>],
    batch: usize,
    n_kv: usize,
    n_rep: usize,
    d_head: usize,
    backend: &B,
) -> Result<Vec<f64>, B::Error>
where
    T: coeus_core::Float + coeus_core::NumericElement,
    B: coeus_ops::BackendOps<T> + coeus_ops::CatOps<T> + Default,
    B::Error: From<coeus_core::BackendError>,
{
    let num_blocks = summaries.len();
    if num_blocks == 0 {
        return Ok(Vec::new());
    }
    let bh = batch
        .checked_mul(n_kv)
        .ok_or_else(|| coeus_core::BackendError::ShapeMismatch {
            operation: "score_blocks_quest_host",
            lhs: vec![batch, n_kv],
            rhs: vec![usize::MAX],
        })?;
    let expected_q = bh
        .checked_mul(n_rep)
        .and_then(|v| v.checked_mul(d_head))
        .ok_or_else(|| coeus_core::BackendError::ShapeMismatch {
            operation: "score_blocks_quest_host",
            lhs: vec![batch, n_kv, n_rep, d_head],
            rhs: vec![q_group.numel()],
        })?;
    if q_group.numel() != expected_q {
        return Err(coeus_core::BackendError::ShapeMismatch {
            operation: "score_blocks_quest_host",
            lhs: vec![expected_q],
            rhs: vec![q_group.numel()],
        }
        .into());
    }
    let expected_k =
        bh.checked_mul(d_head)
            .ok_or_else(|| coeus_core::BackendError::ShapeMismatch {
                operation: "score_blocks_quest_host",
                lhs: vec![batch, n_kv, 1, d_head],
                rhs: vec![usize::MAX],
            })?;
    let mut mins: Vec<&Tensor<T, B>> = Vec::with_capacity(num_blocks);
    let mut maxs: Vec<&Tensor<T, B>> = Vec::with_capacity(num_blocks);
    for summary in summaries {
        if summary.k_min.numel() != expected_k {
            return Err(coeus_core::BackendError::ShapeMismatch {
                operation: "score_blocks_quest_host",
                lhs: vec![expected_k],
                rhs: vec![summary.k_min.numel()],
            }
            .into());
        }
        if summary.k_max.numel() != expected_k {
            return Err(coeus_core::BackendError::ShapeMismatch {
                operation: "score_blocks_quest_host",
                lhs: vec![expected_k],
                rhs: vec![summary.k_max.numel()],
            }
            .into());
        }
        mins.push(&summary.k_min);
        maxs.push(&summary.k_max);
    }

    let k_min_stacked = if num_blocks == 1 {
        mins[0].clone()
    } else {
        coeus_ops::cat_on_device(&mins, 2)?
    };
    let k_max_stacked = if num_blocks == 1 {
        maxs[0].clone()
    } else {
        coeus_ops::cat_on_device(&maxs, 2)?
    };

    score_blocks_quest_stacked_host(
        q_group,
        &k_min_stacked,
        &k_max_stacked,
        num_blocks,
        batch,
        n_kv,
        n_rep,
        d_head,
        backend,
    )
}

/// Select sorted unique sealed-block indices to attend over under
/// [`KvCachePolicy::BlockSparse`].
///
/// Always pins the first `num_sink_blocks` and last `num_recent_blocks`, then
/// picks up to `top_k_blocks` from the remaining middle blocks by descending
/// Quest score (breaking ties deterministically by ascending block index).
#[must_use]
pub fn select_top_k_blocks(
    scores: &[f64],
    num_blocks: usize,
    top_k_blocks: usize,
    num_sink_blocks: usize,
    num_recent_blocks: usize,
) -> Vec<usize> {
    if num_blocks == 0 {
        return Vec::new();
    }
    let sink_end = num_sink_blocks.min(num_blocks);
    let recent_start = num_blocks.saturating_sub(num_recent_blocks).max(sink_end);

    if recent_start <= sink_end || top_k_blocks >= recent_start - sink_end {
        return (0..num_blocks).collect();
    }

    let mut selected = Vec::with_capacity(sink_end + top_k_blocks + (num_blocks - recent_start));
    selected.extend(0..sink_end);

    if top_k_blocks > 0 {
        let mut candidates: Vec<(usize, f64)> = (sink_end..recent_start)
            .map(|idx| (idx, scores.get(idx).copied().unwrap_or(f64::NEG_INFINITY)))
            .collect();
        candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        selected.extend(
            candidates
                .into_iter()
                .take(top_k_blocks)
                .map(|(idx, _)| idx),
        );
    }

    selected.extend(recent_start..num_blocks);
    selected.sort_unstable();
    selected.dedup();
    selected
}
