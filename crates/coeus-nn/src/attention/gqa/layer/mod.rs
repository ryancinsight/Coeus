mod fast_decode;
mod fast_decode_sparse;
mod forward;
mod general;
mod shared_kv;

use super::kv_cache::KvCache;
use crate::linear::Linear;
use crate::module::{prefixed_parameters, Module, ModuleError};
use crate::normalization::RMSNorm;
use crate::positional::RotaryEmbedding;
use coeus_autograd::{CausalMask, NullMask, Var};
use coeus_core::{Float, FloatElement, MoiraiBackend};
use coeus_tensor::Tensor;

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
    pub(super) scale: T,
    /// Cached immutable 1-element device tensor holding `scale` to avoid
    /// per-layer `Tensor::full_on` uploads and batch flushes during decode/prefill.
    pub(super) scale_t: Tensor<T, B>,
    /// Cached immutable 1-element device tensor holding `T::ONE` to avoid
    /// per-layer `Tensor::full_on` uploads when compacting non-contiguous views.
    pub(super) one_t: Tensor<T, B>,
    /// Cached immutable `[1, 1, n_heads / n_kv_heads, 1, 1]` zero tensor for
    /// broadcast-expanding K/V heads without allocating a full zeroed tensor.
    pub(super) zeros_rep_t: Option<Tensor<T, B>>,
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


