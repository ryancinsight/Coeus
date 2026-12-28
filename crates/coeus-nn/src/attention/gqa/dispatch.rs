use super::kv_cache::ops::compact_dim2_if_needed;
use super::kv_cache::KvPair;
use crate::module::ModuleError;
use coeus_autograd::{CausalMask, NullMask, Var};
use coeus_core::{Float, FloatElement, Scalar};
use coeus_tensor::Tensor;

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
pub(crate) fn build_causal_mask_var<
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + Default,
>(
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

/// Build a head-tiered causal additive mask `[1, n_heads, seq_q, seq_k]` matching
/// Hephaestus `HeadMaskedFlashDecodeConfig`, accounting for evicted KV caches
/// via `sink_len` and `evicted`.
///
/// Shared KV groups (`kv_head < num_shared_kv_heads`) attend causally to all
/// keys with logical `key_pos <= q_pos`. Routed KV groups attend only to
/// the leading `routed_sink_tokens` positions plus the trailing
/// `routed_window_size` logical positions up to `q_pos`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_head_tiered_causal_mask_var<
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + Default,
>(
    n_heads: usize,
    n_kv_heads: usize,
    seq_k: usize,
    q_positions: &[usize],
    sink_len: usize,
    evicted: usize,
    num_shared_kv_heads: usize,
    routed_window_size: usize,
    routed_sink_tokens: usize,
    block_bidir: Option<(usize, usize)>,
    backend: &B,
) -> Result<Var<T, B>, ModuleError<B::Error>>
where
    B::Error: From<coeus_core::BackendError>,
{
    if routed_window_size == 0 {
        return Err(ModuleError::Backend {
            module: "GroupedQueryAttention",
            source: coeus_core::BackendError::Storage {
                operation: "build_head_tiered_causal_mask_var",
                reason: "routed_window_size must be > 0".to_owned(),
            }
            .into(),
        });
    }
    let seq_q = q_positions.len();
    let n_rep = (n_heads / n_kv_heads.max(1)).max(1);
    let mut mask_vals = vec![T::ZERO; n_heads * seq_q * seq_k];
    let neg_inf = <T as FloatElement>::from_f64(f64::NEG_INFINITY);
    for h in 0..n_heads {
        let kv_head = h / n_rep;
        let is_shared = kv_head < num_shared_kv_heads;
        let h_base = h * seq_q * seq_k;
        for (qi, &q_pos) in q_positions.iter().enumerate() {
            // Clamp to the actual cache span so partial trailing blocks match
            // Hephaestus `flash_decode_multi_query_head_masked_bidirectional_into`
            // (which uses `end_pos = kv_len`).
            let max_end_pos = if seq_k > sink_len {
                seq_k.saturating_add(evicted)
            } else {
                seq_k
            };
            let end_pos = block_bidir_end_pos(q_pos, block_bidir).min(max_end_pos);
            let sink_end = routed_sink_tokens.min(end_pos);
            let win_start = end_pos.saturating_sub(routed_window_size).max(sink_end);
            let row_base = h_base + qi * seq_k;
            for ki in 0..seq_k {
                let key_pos = if ki < sink_len {
                    ki
                } else {
                    ki.saturating_add(evicted)
                };
                let visible = if key_pos >= end_pos {
                    false
                } else if is_shared {
                    true
                } else {
                    key_pos < sink_end || key_pos >= win_start
                };
                if !visible {
                    mask_vals[row_base + ki] = neg_inf;
                }
            }
        }
    }
    Ok(Var::new(
        Tensor::from_slice_on([1, n_heads, seq_q, seq_k], &mask_vals, backend)?,
        false,
    )?)
}

/// Exclusive upper bound on visible key positions for query at absolute position `q_pos`.
///
/// When `block_bidir = Some((prefix_len, block_size))`:
/// - `q_pos < prefix_len`: causal (`q_pos + 1`).
/// - `q_pos >= prefix_len`: causal across blocks, bidirectional inside the active block.
#[inline]
pub(crate) fn block_bidir_end_pos(q_pos: usize, block_bidir: Option<(usize, usize)>) -> usize {
    match block_bidir {
        Some((prefix_len, block_size)) if q_pos >= prefix_len => {
            let k = block_size.max(1);
            let blk = (q_pos - prefix_len) / k;
            prefix_len.saturating_add(blk.saturating_add(1).saturating_mul(k))
        }
        _ => q_pos.saturating_add(1),
    }
}

/// Build an additive block-causal / intra-block bidirectional mask `[1, seq_q, seq_k]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_block_bidirectional_mask_var<
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + Default,
>(
    q_positions: &[usize],
    seq_k: usize,
    sink_len: usize,
    evicted: usize,
    prefix_len: usize,
    block_size: usize,
    backend: &B,
) -> Result<Var<T, B>, ModuleError<B::Error>> {
    let seq_q = q_positions.len();
    let mut mask_vals = vec![T::ZERO; seq_q * seq_k];
    let neg_inf = <T as FloatElement>::from_f64(f64::NEG_INFINITY);
    let block_bidir = Some((prefix_len, block_size));
    for (qi, &q_pos) in q_positions.iter().enumerate() {
        let end_pos = block_bidir_end_pos(q_pos, block_bidir);
        let row = qi * seq_k;
        for ki in 0..seq_k {
            let key_pos = if ki < sink_len {
                ki
            } else {
                ki.saturating_add(evicted)
            };
            if key_pos >= end_pos {
                mask_vals[row + ki] = neg_inf;
            }
        }
    }
    Ok(Var::new(
        Tensor::from_slice_on([1, seq_q, seq_k], &mask_vals, backend)?,
        false,
    )?)
}

/// Build a reusable head-tiered additive attention mask `[1, n_heads, seq_q, seq_k]`
/// matching Hephaestus `HeadMaskedFlashDecodeConfig` (with optional intra-block
/// bidirectional masking `block_bidir = Some((prefix_len, block_size))`).
///
/// # Errors
///
/// Returns [`ModuleError`] if `routed_window_size == 0` or tensor upload fails.
#[allow(clippy::too_many_arguments)]
pub fn build_head_tiered_attention_mask<
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + Default,
>(
    n_heads: usize,
    n_kv_heads: usize,
    seq_k: usize,
    q_positions: &[usize],
    sink_len: usize,
    evicted: usize,
    num_shared_kv_heads: usize,
    routed_window_size: usize,
    routed_sink_tokens: usize,
    block_bidir: Option<(usize, usize)>,
    backend: &B,
) -> Result<Var<T, B>, ModuleError<B::Error>>
where
    B::Error: From<coeus_core::BackendError>,
{
    build_head_tiered_causal_mask_var(
        n_heads,
        n_kv_heads,
        seq_k,
        q_positions,
        sink_len,
        evicted,
        num_shared_kv_heads,
        routed_window_size,
        routed_sink_tokens,
        block_bidir,
        backend,
    )
}

/// Build a reusable additive block-causal / intra-block bidirectional mask
/// `[1, seq_q, seq_k]` for block-diffusion training and evaluation.
///
/// # Errors
///
/// Returns [`ModuleError`] on tensor creation/upload failure.
#[allow(clippy::too_many_arguments)]
pub fn build_block_bidirectional_attention_mask<
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + Default,
>(
    q_positions: &[usize],
    seq_k: usize,
    sink_len: usize,
    evicted: usize,
    prefix_len: usize,
    block_size: usize,
    backend: &B,
) -> Result<Var<T, B>, ModuleError<B::Error>> {
    build_block_bidirectional_mask_var(
        q_positions,
        seq_k,
        sink_len,
        evicted,
        prefix_len,
        block_size,
        backend,
    )
}

/// Explicit scaled dot-product attention with a head-tiered causal additive mask.
#[allow(clippy::too_many_arguments)]
pub(crate) fn explicit_head_tiered_attention<
    T: Float + FloatElement + coeus_cpu::RealScalar,
    B: coeus_ops::BackendOps<T> + Default,
>(
    q_flat: &Var<T, B>,
    k_flat: &Var<T, B>,
    v_flat: &Var<T, B>,
    scale_t: &Tensor<T, B>,
    batch: usize,
    n_heads: usize,
    n_kv_heads: usize,
    seq_q: usize,
    seq_k: usize,
    q_positions: &[usize],
    sink_len: usize,
    evicted: usize,
    routed_tier: (usize, usize, usize),
    block_bidir: Option<(usize, usize)>,
    prebuilt_mask: Option<&Var<T, B>>,
    backend: &B,
) -> Result<Var<T, B>, ModuleError<B::Error>>
where
    B::Error: From<coeus_core::BackendError>,
{
    let (num_shared_kv, r_win, r_sink) = routed_tier;
    let scale_v = Var::new(scale_t.clone(), false)?;
    let q_scaled = coeus_autograd::mul(q_flat, &scale_v)?;
    let k_t = coeus_autograd::permute(k_flat, &[0, 2, 1])?;
    let scores = coeus_autograd::matmul(&q_scaled, &k_t)?;
    let owned_mask;
    let mask_4d =
        if let Some(m) = prebuilt_mask.filter(|m| m.tensor.shape() == [1, n_heads, seq_q, seq_k]) {
            m
        } else {
            owned_mask = build_head_tiered_causal_mask_var(
                n_heads,
                n_kv_heads,
                seq_k,
                q_positions,
                sink_len,
                evicted,
                num_shared_kv,
                r_win,
                r_sink,
                block_bidir,
                backend,
            )?;
            &owned_mask
        };
    let scores_4d = coeus_autograd::reshape(&scores, [batch, n_heads, seq_q, seq_k])?;
    let masked_4d = coeus_autograd::add(&scores_4d, mask_4d)?;
    let masked = coeus_autograd::reshape(&masked_4d, [batch * n_heads, seq_q, seq_k])?;
    let probs = coeus_autograd::softmax(&masked, 2)?;
    Ok(coeus_autograd::matmul(&probs, v_flat)?)
}

/// Build a causal additive mask `[1, seq_q, seq_k]` for arbitrary query positions
/// `q_positions` attending to a possibly evicted KV cache (`sink_len`, `evicted`).
pub(crate) fn build_positions_causal_mask_var<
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
pub(crate) fn explicit_sdp_attention<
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
pub(crate) fn reshape_contig_3<T: Scalar, B: coeus_ops::BackendOps<T> + Default>(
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
pub(crate) fn is_compact_zero_offset<T: Scalar, B: coeus_ops::BackendOps<T>>(
    t: &Tensor<T, B>,
) -> bool {
    use coeus_core::Storage;
    t.is_contiguous() && t.layout().offset() == 0 && t.storage().len() == t.numel()
}

/// Trim a rank-3 `[bh, stride, d_head]` tensor to active `[0..valid_len]` when padded.
pub(crate) fn slice_active_kv_dim1<T: Scalar, B: coeus_ops::BackendOps<T> + Default>(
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
pub(crate) fn slice_window_kv_dim1<
    T: Scalar,
    B: coeus_ops::BackendOps<T> + coeus_ops::CatOps<T> + Default,
>(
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
