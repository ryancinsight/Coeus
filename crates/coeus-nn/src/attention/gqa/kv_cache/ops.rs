use crate::attention::sparse::{KvBlock, KvCachePolicy, SinkRopeMode};
use coeus_core::Scalar;
use coeus_tensor::Tensor;
use std::collections::VecDeque;

pub(crate) fn concat_slice_dim2<
    T: Scalar,
    B: coeus_ops::BackendOps<T> + coeus_ops::CatOps<T> + Default,
>(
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
pub(crate) fn write_tail_slot<T: Scalar, B: coeus_ops::BackendOps<T> + Default>(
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
pub(crate) type TailAllocation<T, B> = (Tensor<T, B>, Tensor<T, B>, usize);
type OptTensorPair<T, B> = (Option<Tensor<T, B>>, Option<Tensor<T, B>>);

pub(crate) fn alloc_padded_tail<T: Scalar, B: coeus_ops::BackendOps<T> + Default>(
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
pub(crate) fn rebuild_swa_committed<
    T: Scalar,
    B: coeus_ops::BackendOps<T> + coeus_ops::CatOps<T> + Default,
>(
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
pub(crate) fn compact_dim2_if_needed<T: Scalar, B: coeus_ops::BackendOps<T> + Default>(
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
pub(crate) fn concat_dim2<T: Scalar, B: coeus_ops::BackendOps<T> + coeus_ops::CatOps<T> + Default>(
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
