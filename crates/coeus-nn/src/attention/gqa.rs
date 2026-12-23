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

/// Pair of cached `(key, value)` tensors `[batch, n_kv_heads, seq_len, d_head]`.
pub type KvPair<T, B> = (Tensor<T, B>, Tensor<T, B>);

/// Per-layer Key/Value cache for incremental autoregressive decoding.
///
/// Stores tensors of shape `[batch, n_kv_heads, cached_seq_len, d_head]`.
#[derive(Clone)]
pub struct KvCache<T: Scalar, B: coeus_ops::BackendOps<T> + Default = MoiraiBackend> {
    /// Cached keys `[batch, n_kv_heads, seq_k, d_head]`.
    pub k: Option<Tensor<T, B>>,
    /// Cached values `[batch, n_kv_heads, seq_k, d_head]`.
    pub v: Option<Tensor<T, B>>,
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
        Self { k: None, v: None }
    }

    /// Current cached sequence length (`0` when empty).
    #[must_use]
    pub fn seq_len(&self) -> usize {
        self.k.as_ref().map_or(0, |t| t.shape()[2])
    }

    /// Drop all cached keys and values.
    pub fn reset(&mut self) {
        self.k = None;
        self.v = None;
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
        if self.k.is_some() != self.v.is_some() {
            return Err(coeus_core::BackendError::Storage {
                operation: "KvCache::append",
                reason: "inconsistent KvCache state: one of k/v is Some while the other is None"
                    .to_owned(),
            }
            .into());
        }
        let (k_full, v_full) = match (&self.k, &self.v) {
            (Some(k_prev), Some(v_prev)) => {
                (concat_dim2(k_prev, k_new)?, concat_dim2(v_prev, v_new)?)
            }
            _ => {
                if k_new.shape().len() != 4 || v_new.shape().len() != 4 {
                    return Err(coeus_core::BackendError::UnsupportedRank {
                        operation: "KvCache::append",
                        rank: k_new.shape().len(),
                        max_rank: 4,
                    }
                    .into());
                }
                if k_new.shape() != v_new.shape() {
                    return Err(coeus_core::BackendError::ShapeMismatch {
                        operation: "KvCache::append",
                        lhs: k_new.shape().to_vec(),
                        rhs: v_new.shape().to_vec(),
                    }
                    .into());
                }
                (k_new.clone(), v_new.clone())
            }
        };
        self.k = Some(k_full.clone());
        self.v = Some(v_full.clone());
        Ok((k_full, v_full))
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

/// Repeat key/value heads `n_rep` times along axis 1 (`[B, n_kv, S, D] -> [B, n_kv * n_rep, S, D]`)
/// using purely tracked, backend-generic reshape + broadcast-add operations.
fn repeat_kv_tracked<T: Scalar + coeus_cpu::RealScalar, B: coeus_ops::BackendOps<T> + Default>(
    kv: &Var<T, B>,
    n_rep: usize,
) -> Result<Var<T, B>, B::Error> {
    if n_rep == 1 {
        return Ok(kv.clone());
    }
    let shape = kv.tensor.shape();
    let batch = shape[0];
    let n_kv = shape[1];
    let seq = shape[2];
    let d_head = shape[3];
    let backend = B::default();

    let expanded = coeus_autograd::reshape(kv, [batch, n_kv, 1, seq, d_head])?;
    let zeros = Var::new(
        Tensor::zeros_on([batch, n_kv, n_rep, seq, d_head], &backend)?,
        false,
    )?;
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
        let scale = T::ONE / <T as FloatElement>::from_f64((d_head as f64).sqrt());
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

        // RoPE expects [batch, seq_len, num_heads, d_head].
        let q = rope.forward_with_offset(&q, position_offset)?;
        let k = rope.forward_with_offset(&k, position_offset)?;

        // Permute to [batch, heads, seq, d_head].
        let q_h = coeus_autograd::permute(&q, &[0, 2, 1, 3])?;
        let k_h = coeus_autograd::permute(&k, &[0, 2, 1, 3])?;
        let v_h = coeus_autograd::permute(&v, &[0, 2, 1, 3])?;

        let (k_full_var, v_full_var, seq_k) = if let Some(cache) = kv_cache {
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

        let k_rep = repeat_kv_tracked(&k_full_var, n_rep)?;
        let v_rep = repeat_kv_tracked(&v_full_var, n_rep)?;

        let q_flat = coeus_autograd::reshape(&q_h, [batch * self.n_heads, seq_q, self.d_head])?;
        let k_flat = coeus_autograd::reshape(&k_rep, [batch * self.n_heads, seq_k, self.d_head])?;
        let v_flat = coeus_autograd::reshape(&v_rep, [batch * self.n_heads, seq_k, self.d_head])?;

        let (attn_out, _aw) = if seq_q == 1 && seq_k >= 1 {
            // Single-token decode step attends to all cached past keys and itself.
            coeus_autograd::sdp_attention::<T, B, NullMask>(
                &q_flat, &k_flat, &v_flat, None, self.scale,
            )
            .map_err(|source| ModuleError::Backend {
                module: "GroupedQueryAttention",
                source,
            })?
        } else if position_offset == 0 && seq_q == seq_k {
            coeus_autograd::sdp_attention::<T, B, CausalMask>(
                &q_flat, &k_flat, &v_flat, None, self.scale,
            )
            .map_err(|source| ModuleError::Backend {
                module: "GroupedQueryAttention",
                source,
            })?
        } else {
            // Multi-token chunked prefill with a non-zero cache offset:
            // compute explicit masked attention so query i attends to keys 0..=position_offset+i.
            let k_t = coeus_autograd::permute(&k_flat, &[0, 2, 1])?;
            let scores = coeus_autograd::matmul(&q_flat, &k_t)?;
            let backend = B::default();
            let scale_t = Var::new(Tensor::full_on([1], self.scale, &backend)?, false)?;
            let mut scores = coeus_autograd::mul(&scores, &scale_t)?;
            let mut mask_vals = vec![T::ZERO; seq_q * seq_k];
            let neg_inf = <T as FloatElement>::from_f64(f64::NEG_INFINITY);
            for qi in 0..seq_q {
                let max_key = position_offset + qi;
                for ki in 0..seq_k {
                    if ki > max_key {
                        mask_vals[qi * seq_k + ki] = neg_inf;
                    }
                }
            }
            let mask_var = Var::new(
                Tensor::from_slice_on([1, seq_q, seq_k], &mask_vals, &backend)?,
                false,
            )?;
            scores = coeus_autograd::add(&scores, &mask_var)?;
            let probs = coeus_autograd::softmax(&scores, 2)?;
            let out = coeus_autograd::matmul(&probs, &v_flat)?;
            (out, probs.tensor)
        };

        let merged_split =
            coeus_autograd::reshape(&attn_out, [batch, self.n_heads, seq_q, self.d_head])?;
        let merged_perm = coeus_autograd::permute(&merged_split, &[0, 2, 1, 3])?;
        let merged =
            coeus_autograd::reshape(&merged_perm, [batch, seq_q, self.n_heads * self.d_head])?;

        self.o_proj.forward(&merged)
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
