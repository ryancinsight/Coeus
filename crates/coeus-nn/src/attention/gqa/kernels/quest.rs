use super::super::dispatch::is_compact_zero_offset;
use super::super::kv_cache::ops::TailAllocation;
use super::super::kv_cache::KV_BLOCK_SIZE;
use coeus_core::{Float, FloatElement};
use coeus_tensor::Tensor;

#[allow(clippy::too_many_arguments)]
pub(in super::super) fn unmasked_gpu_quest_attention<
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
pub(in super::super) fn unmasked_paged_attention<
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
