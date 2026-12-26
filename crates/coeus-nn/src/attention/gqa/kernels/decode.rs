use super::super::dispatch::{is_compact_zero_offset, slice_active_kv_dim1, slice_window_kv_dim1};
use super::softmax::two_segment_online_softmax_unmasked;
use coeus_autograd::Var;
use coeus_core::{Float, FloatElement, Scalar};
use coeus_tensor::Tensor;

/// Pure on-device single-tier unmasked scaled dot-product attention for
/// `seq_q == 1` decode, with optional sliding-window + sink masking.
///
/// Supports padded `kv_len <= kv_stride` (`kv_stride = k.shape()[1]`) so
/// fixed-capacity tail buffers execute directly via Split-K Flash-Decoding
/// without host sync or copy-materialization.
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn unmasked_single_tier_attention_windowed<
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
pub(in super::super) fn unmasked_single_tier_attention<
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
pub(in super::super) fn unmasked_two_tier_attention<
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
pub(in super::super) fn repeat_kv_tracked<
    T: Scalar + coeus_cpu::RealScalar,
    B: coeus_ops::BackendOps<T> + Default,
>(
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
