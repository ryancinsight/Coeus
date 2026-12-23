//! Runtime-configurable Grouped-Query Attention (GQA) with optional QK-Norm,
//! integrated RoPE, and incremental [`KvCache`].
//!
//! Designed for modern decoder-only LLM architectures (Llama-3, Qwen2.5, Qwen3,
//! Mistral, Gemma) without const-generic head count rigidity.

use crate::linear::Linear;
use crate::module::{prefixed_parameters, Module, ModuleError};
use crate::normalization::RMSNorm;
use crate::positional::RotaryEmbedding;
use coeus_autograd::{CausalMask, NullMask, Var};
use coeus_core::{Float, FloatElement, MoiraiBackend, Scalar};
use coeus_tensor::Tensor;

/// Block size (tokens) for the hot tail of the 2-tier chunked [`KvCache`].
///
/// Appending single decode tokens concatenates only against the hot tail (up
/// to `KV_BLOCK_SIZE - 1` tokens) and flushes into the committed history once
/// every `KV_BLOCK_SIZE` tokens, cutting `O(T^2)` copy volume by ~64×.
pub const KV_BLOCK_SIZE: usize = 64;

/// Pair of cached `(key, value)` tensors `[batch, n_kv_heads, seq_len, d_head]`.
pub type KvPair<T, B> = (Tensor<T, B>, Tensor<T, B>);

/// Per-layer 2-tier chunked Key/Value cache for incremental autoregressive decoding.
///
/// Committed history lives in `(k, v)` while incoming tokens accumulate in a
/// small hot tail `(tail_k, tail_v)` up to [`KV_BLOCK_SIZE`] tokens before
/// flushing into history. Single-token decode in [`GroupedQueryAttention`]
/// attends across both tiers directly via exact online softmax without
/// copying committed history.
#[derive(Clone)]
pub struct KvCache<T: Scalar, B: coeus_ops::BackendOps<T> + Default = MoiraiBackend> {
    /// Committed key history `[batch, n_kv_heads, committed_len, d_head]`.
    pub k: Option<Tensor<T, B>>,
    /// Committed value history `[batch, n_kv_heads, committed_len, d_head]`.
    pub v: Option<Tensor<T, B>>,
    /// Hot tail keys `[batch, n_kv_heads, tail_len, d_head]` (`tail_len < KV_BLOCK_SIZE`).
    tail_k: Option<Tensor<T, B>>,
    /// Hot tail values `[batch, n_kv_heads, tail_len, d_head]` (`tail_len < KV_BLOCK_SIZE`).
    tail_v: Option<Tensor<T, B>>,
}

impl<T: Scalar, B: coeus_ops::BackendOps<T> + Default> Default for KvCache<T, B> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Scalar, B: coeus_ops::BackendOps<T> + Default> KvCache<T, B> {
    /// Create an empty KV cache.
    #[must_use]
    pub fn new() -> Self {
        Self {
            k: None,
            v: None,
            tail_k: None,
            tail_v: None,
        }
    }

    /// Current cached sequence length (`0` when empty).
    #[must_use]
    pub fn seq_len(&self) -> usize {
        let committed = self.k.as_ref().map_or(0, |t| t.shape()[2]);
        let tail = self.tail_k.as_ref().map_or(0, |t| t.shape()[2]);
        committed + tail
    }

    /// Drop all cached keys and values.
    pub fn reset(&mut self) {
        self.k = None;
        self.v = None;
        self.tail_k = None;
        self.tail_v = None;
    }

    /// Append new K and V slices into the 2-tier cache without forcing a
    /// committed-history concatenation on every decode step.
    ///
    /// Flushes the hot tail into `(self.k, self.v)` once the tail reaches
    /// [`KV_BLOCK_SIZE`] tokens.
    ///
    /// # Errors
    ///
    /// Returns a backend error on inconsistent cache state, rank/shape mismatch,
    /// or tensor concatenation failure.
    pub fn append_into_tiers(
        &mut self,
        k_new: &Tensor<T, B>,
        v_new: &Tensor<T, B>,
    ) -> Result<(), B::Error>
    where
        B: coeus_ops::CatOps<T>,
        B::Error: From<coeus_core::BackendError>,
    {
        if self.k.is_some() != self.v.is_some() || self.tail_k.is_some() != self.tail_v.is_some() {
            return Err(coeus_core::BackendError::Storage {
                operation: "KvCache::append_into_tiers",
                reason: "inconsistent KvCache state: k/v tier presence mismatch".to_owned(),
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
        if let Some(ref k_hist) = self.k {
            let sh = k_hist.shape();
            let sn = k_new.shape();
            if sh[0] != sn[0] || sh[1] != sn[1] || sh[3] != sn[3] {
                return Err(coeus_core::BackendError::ShapeMismatch {
                    operation: "KvCache::append_into_tiers",
                    lhs: sh.to_vec(),
                    rhs: sn.to_vec(),
                }
                .into());
            }
        }

        let (tail_k, tail_v) = match (&self.tail_k, &self.tail_v) {
            (Some(tk), Some(tv)) => (concat_dim2(tk, k_new)?, concat_dim2(tv, v_new)?),
            _ => (k_new.clone(), v_new.clone()),
        };

        if tail_k.shape()[2] >= KV_BLOCK_SIZE {
            let (hist_k, hist_v) = match (&self.k, &self.v) {
                (Some(hk), Some(hv)) => (concat_dim2(hk, &tail_k)?, concat_dim2(hv, &tail_v)?),
                _ => (tail_k, tail_v),
            };
            self.k = Some(hist_k);
            self.v = Some(hist_v);
            self.tail_k = None;
            self.tail_v = None;
        } else {
            self.tail_k = Some(tail_k);
            self.tail_v = Some(tail_v);
        }
        Ok(())
    }

    /// Return the contiguous committed + tail `(K, V)` tensors, concatenating
    /// only if both tiers are populated.
    ///
    /// # Errors
    ///
    /// Returns a backend error if cache is empty or concatenation fails.
    fn materialize(&self) -> Result<KvPair<T, B>, B::Error>
    where
        B: coeus_ops::CatOps<T>,
        B::Error: From<coeus_core::BackendError>,
    {
        match (&self.k, &self.v, &self.tail_k, &self.tail_v) {
            (Some(hk), Some(hv), Some(tk), Some(tv)) => {
                Ok((concat_dim2(hk, tk)?, concat_dim2(hv, tv)?))
            }
            (Some(hk), Some(hv), None, None) => Ok((hk.clone(), hv.clone())),
            (None, None, Some(tk), Some(tv)) => Ok((tk.clone(), tv.clone())),
            _ => Err(coeus_core::BackendError::Storage {
                operation: "KvCache::materialize",
                reason: "KvCache is empty or has inconsistent tiers".to_owned(),
            }
            .into()),
        }
    }

    /// Append new K and V slices (`[batch, n_kv_heads, seq_new, d_head]`) along
    /// axis 2 and return the concatenated full `(K, V)` tensors.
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
    one_t: &Tensor<T, B>,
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
        coeus_ops::mul(t, one_t, backend)?
    } else {
        t.to_contiguous_on(backend)?
    };
    Ok(contig.reshape(shape))
}

/// Pure on-device single-tier unmasked scaled dot-product attention for
/// `seq_q == 1` decode (pre-scales `q` to prevent `F16` dot-product overflow).
fn unmasked_single_tier_attention<
    T: Float + FloatElement + coeus_cpu::RealScalar,
    B: coeus_ops::BackendOps<T> + Default,
>(
    q: &Tensor<T, B>,
    k: &Tensor<T, B>,
    v: &Tensor<T, B>,
    scale_t: &Tensor<T, B>,
    backend: &B,
) -> Result<Tensor<T, B>, B::Error> {
    let q_scaled = coeus_ops::mul(q, scale_t, backend)?;
    let k_t = k.permute(&[0, 2, 1]);
    let scores = coeus_ops::matmul(&q_scaled, &k_t, backend)?;
    let max_s = coeus_ops::max_axis(&scores, 2, backend)?;
    let shifted = coeus_ops::sub(&scores, &max_s, backend)?;
    let exp_s = coeus_ops::exp(&shifted, backend)?;
    let sum_s = coeus_ops::sum_axis(&exp_s, 2, backend)?;
    let probs = coeus_ops::div(&exp_s, &sum_s, backend)?;
    coeus_ops::matmul(&probs, v, backend)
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
        let backend = B::default();
        let (q_h, k_h) = if !grad_enabled && seq_q > 1 && backend.supports_fused_rope() {
            let qp = coeus_ops::mul(&q.tensor.permute(&[0, 2, 1, 3]), &self.one_t, &backend)?;
            let kp = coeus_ops::mul(&k.tensor.permute(&[0, 2, 1, 3]), &self.one_t, &backend)?;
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

        // Fast 2-tier single-token decode: attend over committed history and hot
        // tail via exact online softmax without concatenating committed history.
        if seq_q == 1 {
            if let Some(cache) = kv_cache {
                let expected_pos = cache.seq_len();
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
                        parameter: "position_offset + seq_q vs seq_k",
                        expected: vec![expected_pos.saturating_add(1)],
                        actual: vec![next_len],
                    });
                }
                cache.append_into_tiers(&k_h.tensor, &v_h.tensor)?;
                let seq_k = cache.seq_len();
                let q_group =
                    coeus_autograd::reshape(&q_h, [batch * self.n_kv_heads, n_rep, self.d_head])?;
                let attn_out = match (&cache.k, &cache.v, &cache.tail_k, &cache.tail_v) {
                    (Some(hk), Some(hv), Some(tk), Some(tv)) => {
                        let backend = B::default();
                        let len_h = hk.shape()[2];
                        let len_t = tk.shape()[2];
                        let k1f = reshape_contig_3(
                            hk,
                            [batch * self.n_kv_heads, len_h, self.d_head],
                            &self.one_t,
                            &backend,
                        )?;
                        let v1f = reshape_contig_3(
                            hv,
                            [batch * self.n_kv_heads, len_h, self.d_head],
                            &self.one_t,
                            &backend,
                        )?;
                        let k2f = reshape_contig_3(
                            tk,
                            [batch * self.n_kv_heads, len_t, self.d_head],
                            &self.one_t,
                            &backend,
                        )?;
                        let v2f = reshape_contig_3(
                            tv,
                            [batch * self.n_kv_heads, len_t, self.d_head],
                            &self.one_t,
                            &backend,
                        )?;
                        if !grad_enabled {
                            let q_scaled =
                                coeus_ops::mul(&q_group.tensor, &self.scale_t, &backend)?;
                            let k1t = k1f.permute(&[0, 2, 1]);
                            let k2t = k2f.permute(&[0, 2, 1]);
                            let s1 = coeus_ops::matmul(&q_scaled, &k1t, &backend)?;
                            let s2 = coeus_ops::matmul(&q_scaled, &k2t, &backend)?;
                            let out = two_segment_online_softmax_unmasked(
                                &s1, &v1f, &s2, &v2f, &backend,
                            )?;
                            Var::new(out, false)?
                        } else {
                            let scale_t = Var::new(self.scale_t.clone(), false)?;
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
                            two_segment_online_softmax_attention(&s1, &v1v, &s2, &v2v, &backend)?
                        }
                    }
                    (Some(sk_t), Some(sv_t), None, None) | (None, None, Some(sk_t), Some(sv_t)) => {
                        let backend = B::default();
                        let k_flat = reshape_contig_3(
                            sk_t,
                            [batch * self.n_kv_heads, seq_k, self.d_head],
                            &self.one_t,
                            &backend,
                        )?;
                        let v_flat = reshape_contig_3(
                            sv_t,
                            [batch * self.n_kv_heads, seq_k, self.d_head],
                            &self.one_t,
                            &backend,
                        )?;
                        if !grad_enabled {
                            let out = unmasked_single_tier_attention(
                                &q_group.tensor,
                                &k_flat,
                                &v_flat,
                                &self.scale_t,
                                &backend,
                            )?;
                            Var::new(out, false)?
                        } else {
                            let scale_t = Var::new(self.scale_t.clone(), false)?;
                            let q_scaled = coeus_autograd::mul(&q_group, &scale_t)?;
                            let kv = Var::new(k_flat, false)?;
                            let vv = Var::new(v_flat, false)?;
                            let kt = coeus_autograd::permute(&kv, &[0, 2, 1])?;
                            let scores = coeus_autograd::matmul(&q_scaled, &kt)?;
                            let probs = coeus_autograd::softmax(&scores, 2)?;
                            coeus_autograd::matmul(&probs, &vv)?
                        }
                    }
                    _ => {
                        return Err(ModuleError::Backend {
                            module: "GroupedQueryAttention",
                            source: coeus_core::BackendError::Storage {
                                operation: "GroupedQueryAttention::forward_with_rope_and_cache",
                                reason: "inconsistent KvCache state after append".to_owned(),
                            }
                            .into(),
                        });
                    }
                };
                let merged =
                    coeus_autograd::reshape(&attn_out, [batch, 1, self.n_heads * self.d_head])?;
                return self.o_proj.forward(&merged);
            }
        }

        let (k_full_var, v_full_var, seq_k) = if let Some(cache) = kv_cache {
            let expected_pos = cache.seq_len();
            if position_offset != expected_pos || position_offset.checked_add(seq_q).is_none() {
                return Err(ModuleError::ShapeMismatch {
                    module: "GroupedQueryAttention",
                    parameter: "position_offset + seq_q vs seq_k",
                    expected: vec![expected_pos.saturating_add(seq_q)],
                    actual: vec![position_offset.saturating_add(seq_q)],
                });
            }
            let (k_cat, v_cat) = cache.append(&k_h.tensor, &v_h.tensor)?;
            let sk = k_cat.shape()[2];
            (Var::new(k_cat, false)?, Var::new(v_cat, false)?, sk)
        } else {
            let sk = k_h.tensor.shape()[2];
            (k_h, v_h, sk)
        };
        if position_offset.checked_add(seq_q) != Some(seq_k) {
            return Err(ModuleError::ShapeMismatch {
                module: "GroupedQueryAttention",
                parameter: "position_offset + seq_q vs seq_k",
                expected: vec![seq_k],
                actual: vec![position_offset.saturating_add(seq_q)],
            });
        }

        let k_rep = repeat_kv_tracked(&k_full_var, n_rep, self.zeros_rep_t.as_ref())?;
        let v_rep = repeat_kv_tracked(&v_full_var, n_rep, self.zeros_rep_t.as_ref())?;

        let q_flat = coeus_autograd::reshape(&q_h, [batch * self.n_heads, seq_q, self.d_head])?;
        let k_flat = coeus_autograd::reshape(&k_rep, [batch * self.n_heads, seq_k, self.d_head])?;
        let v_flat = coeus_autograd::reshape(&v_rep, [batch * self.n_heads, seq_k, self.d_head])?;

        let attn_out = if seq_q == 1 && seq_k >= 1 {
            // Single-token decode step attends to all cached past keys and itself.
            dispatch_sdp(&q_flat, &k_flat, &v_flat, self.scale, false)?
        } else if position_offset == 0 && seq_q == seq_k {
            dispatch_sdp(&q_flat, &k_flat, &v_flat, self.scale, true)?
        } else {
            // Multi-token chunked prefill with a non-zero cache offset:
            // pre-scale `q` before matmul (avoiding F16 dot-product overflow)
            // and apply causal mask so query i attends to keys 0..=position_offset+i.
            let backend = B::default();
            let scale_t = Var::new(self.scale_t.clone(), false)?;
            let q_scaled = coeus_autograd::mul(&q_flat, &scale_t)?;
            let k_t = coeus_autograd::permute(&k_flat, &[0, 2, 1])?;
            let mut scores = coeus_autograd::matmul(&q_scaled, &k_t)?;
            let owned_mask;
            let mask_var = if let Some(m) = prebuilt_mask {
                m
            } else {
                owned_mask = build_causal_mask_var(seq_q, seq_k, position_offset, &backend)?;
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
}
