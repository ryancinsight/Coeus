use super::super::dispatch::SdpAttentionDispatch;
use super::super::kv_cache::KvCache;
use super::GroupedQueryAttention;
use crate::linear::Linear;
use crate::module::{prefixed_parameters, Module, ModuleError};
use crate::normalization::RMSNorm;
use crate::positional::RotaryEmbedding;
use coeus_autograd::Var;
use coeus_core::{Float, FloatElement};
use coeus_tensor::Tensor;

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

    /// Forward pass with RoPE, optional incremental [`KvCache`], optional
    /// prebuilt chunked-prefill causal mask, and an explicit multiplicative
    /// attention scale factor (`1.0` = standard `1 / sqrt(d_head)`), dispatching
    /// through [`SdpAttentionDispatch`].
    ///
    /// Run GQA with RoPE, optional [`KvCache`], optional prebuilt causal mask,
    /// multiplicative attention scale, and optional per-head routing weights
    /// `[batch, seq_q, n_heads, 1]` (used by Mixture of Heads).
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] on invalid rank, shape/offset mismatch, or backend failure.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_rope_cache_mask_scale_and_head_weights(
        &self,
        x: &Var<T, B>,
        rope: &RotaryEmbedding<T, B>,
        position_offset: usize,
        kv_cache: Option<&mut KvCache<T, B>>,
        prebuilt_mask: Option<&Var<T, B>>,
        attn_scale_multiplier: f64,
        head_weights: Option<&Var<T, B>>,
    ) -> Result<Var<T, B>, ModuleError<B::Error>>
    where
        B: SdpAttentionDispatch<T> + coeus_ops::RotateHalfOps<T> + coeus_ops::CatOps<T>,
        B::Error: From<coeus_core::BackendError>,
    {
        self.forward_gqa_with_dispatch_scale_and_head_weights(
            x,
            rope,
            position_offset,
            kv_cache,
            prebuilt_mask,
            attn_scale_multiplier,
            head_weights,
            None,
            None,
            B::sdp_attention_dispatch,
        )
    }

    /// Run GQA with RoPE, optional [`KvCache`], optional prebuilt causal mask,
    /// multiplicative attention scale, optional per-head routing weights, and
    /// optional head-tiered SparseMoH KV window `(num_shared_kv_heads,
    /// routed_window_size, routed_sink_tokens)`.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] on invalid rank, shape/offset mismatch, or backend failure.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_rope_cache_mask_scale_head_weights_and_tier(
        &self,
        x: &Var<T, B>,
        rope: &RotaryEmbedding<T, B>,
        position_offset: usize,
        kv_cache: Option<&mut KvCache<T, B>>,
        prebuilt_mask: Option<&Var<T, B>>,
        attn_scale_multiplier: f64,
        head_weights: Option<&Var<T, B>>,
        routed_tier: Option<(usize, usize, usize)>,
    ) -> Result<Var<T, B>, ModuleError<B::Error>>
    where
        B: SdpAttentionDispatch<T> + coeus_ops::RotateHalfOps<T> + coeus_ops::CatOps<T>,
        B::Error: From<coeus_core::BackendError>,
    {
        self.forward_with_rope_cache_mask_scale_head_weights_tier_and_block_bidir(
            x,
            rope,
            position_offset,
            kv_cache,
            prebuilt_mask,
            attn_scale_multiplier,
            head_weights,
            routed_tier,
            None,
        )
    }

    /// Variant of [`Self::forward_with_rope_cache_mask_scale_head_weights_and_tier`]
    /// supporting optional block-causal / intra-block bidirectional masking
    /// `Some((prefix_len, block_size))` for block-diffusion training.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] on invalid rank, shape/offset mismatch, or backend failure.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_rope_cache_mask_scale_head_weights_tier_and_block_bidir(
        &self,
        x: &Var<T, B>,
        rope: &RotaryEmbedding<T, B>,
        position_offset: usize,
        kv_cache: Option<&mut KvCache<T, B>>,
        prebuilt_mask: Option<&Var<T, B>>,
        attn_scale_multiplier: f64,
        head_weights: Option<&Var<T, B>>,
        routed_tier: Option<(usize, usize, usize)>,
        block_bidir: Option<(usize, usize)>,
    ) -> Result<Var<T, B>, ModuleError<B::Error>>
    where
        B: SdpAttentionDispatch<T> + coeus_ops::RotateHalfOps<T> + coeus_ops::CatOps<T>,
        B::Error: From<coeus_core::BackendError>,
    {
        self.forward_gqa_with_dispatch_scale_and_head_weights(
            x,
            rope,
            position_offset,
            kv_cache,
            prebuilt_mask,
            attn_scale_multiplier,
            head_weights,
            routed_tier,
            block_bidir,
            B::sdp_attention_dispatch,
        )
    }

    /// Run GQA with RoPE, optional [`KvCache`], optional prebuilt causal mask,
    /// and multiplicative attention scale.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] on invalid rank, shape/offset mismatch, or backend failure.
    pub fn forward_with_rope_cache_mask_and_scale_dispatched(
        &self,
        x: &Var<T, B>,
        rope: &RotaryEmbedding<T, B>,
        position_offset: usize,
        kv_cache: Option<&mut KvCache<T, B>>,
        prebuilt_mask: Option<&Var<T, B>>,
        attn_scale_multiplier: f64,
    ) -> Result<Var<T, B>, ModuleError<B::Error>>
    where
        B: SdpAttentionDispatch<T> + coeus_ops::RotateHalfOps<T> + coeus_ops::CatOps<T>,
        B::Error: From<coeus_core::BackendError>,
    {
        self.forward_gqa_with_dispatch_scale_and_head_weights(
            x,
            rope,
            position_offset,
            kv_cache,
            prebuilt_mask,
            attn_scale_multiplier,
            None,
            None,
            None,
            B::sdp_attention_dispatch,
        )
    }
}
