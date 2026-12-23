//! Hybrid sequence-mixing causal language model combining $O(N)$
//! [`GatedDeltaNet`] layers with periodic [`GroupedQueryAttention`] layers
//! (e.g. Qwen3.5 / Jamba style **3:1 hybrid**: `3 × GDN + 1 × GQA`), wired
//! directly to intermediate hidden-state distillation taps.

use crate::model::SwiGluMlp;
use coeus_autograd::Var;
use coeus_core::{Float, FloatElement, MoiraiBackend};
use coeus_nn::{
    Embedding, GatedDeltaNet, GroupedQueryAttention, KvCache, KvCachePolicy, Linear, Module,
    ModuleError, RMSNorm, RecurrentState, RotaryEmbedding, SdpAttentionDispatch, SinkRopeMode,
    LINEAR_ATTN_CHUNK_SIZE,
};
use coeus_tensor::Tensor;
use serde::{Deserialize, Serialize};

/// Sequence-mixing layer kind in a [`HybridCausalLm`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerKind {
    /// Full causal Grouped-Query Attention with RoPE.
    FullAttention,
    /// Sliding-window Grouped-Query Attention with pinned sink tokens.
    SlidingWindow,
    /// True $O(N)$ Gated DeltaNet recurrence (zero growing KV cache).
    GatedDeltaNet,
}

/// Configuration for a [`HybridCausalLm`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HybridConfig {
    /// Vocabulary size `V`.
    pub vocab_size: usize,
    /// Residual hidden width `D`.
    pub hidden_size: usize,
    /// SwiGLU MLP intermediate width.
    pub intermediate_size: usize,
    /// Ordered per-layer mixing schedule (`layer_kinds.len()` = depth).
    pub layer_kinds: Vec<LayerKind>,
    /// Number of query attention heads (used by attention and GDN layers).
    pub num_attention_heads: usize,
    /// Number of KV attention heads (used by GQA layers).
    pub num_key_value_heads: usize,
    /// Head dimension for GQA and GDN layers.
    pub head_dim: usize,
    /// RMSNorm epsilon.
    pub rms_norm_eps: f64,
    /// RoPE base frequency `theta`.
    pub rope_theta: f64,
    /// Maximum position embeddings for RoPE attention layers.
    pub max_position_embeddings: usize,
    /// Sliding-window size for [`LayerKind::SlidingWindow`] layers.
    pub sliding_window: usize,
    /// Pinned leading sink tokens for [`LayerKind::SlidingWindow`] layers.
    pub num_sink_tokens: usize,
    /// Chunk size for chunkwise-parallel [`GatedDeltaNet`] execution.
    pub linear_chunk_size: usize,
}

impl HybridConfig {
    /// Build a **3:1 hybrid** schedule (`3 × GatedDeltaNet + 1 × FullAttention`
    /// repeating for `num_blocks` groups, yielding `4 * num_blocks` total layers).
    #[must_use]
    pub fn three_to_one(
        vocab_size: usize,
        hidden_size: usize,
        intermediate_size: usize,
        num_blocks: usize,
        num_attention_heads: usize,
        num_key_value_heads: usize,
        head_dim: usize,
    ) -> Self {
        let mut layer_kinds = Vec::with_capacity(num_blocks * 4);
        for _ in 0..num_blocks {
            layer_kinds.push(LayerKind::GatedDeltaNet);
            layer_kinds.push(LayerKind::GatedDeltaNet);
            layer_kinds.push(LayerKind::GatedDeltaNet);
            layer_kinds.push(LayerKind::FullAttention);
        }
        Self {
            vocab_size,
            hidden_size,
            intermediate_size,
            layer_kinds,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            max_position_embeddings: 256,
            sliding_window: 64,
            num_sink_tokens: 4,
            linear_chunk_size: LINEAR_ATTN_CHUNK_SIZE,
        }
    }
}

/// Per-layer inference cache holding either a [`KvCache`] (attention layers) or
/// a constant-memory [`RecurrentState`] (`GatedDeltaNet` layers).
#[derive(Clone)]
pub enum HybridLayerState<T: Float + FloatElement, B: coeus_ops::BackendOps<T> + Default> {
    /// KV cache for [`LayerKind::FullAttention`] or [`LayerKind::SlidingWindow`].
    Kv(Box<KvCache<T, B>>),
    /// Constant-memory recurrent state for [`LayerKind::GatedDeltaNet`].
    Recurrent(RecurrentState<T, B>),
}

/// Sequence mixer inside one [`HybridLayer`].
#[derive(Clone)]
pub enum HybridMixer<T: Float + FloatElement, B: coeus_ops::BackendOps<T> + Default> {
    /// Full or sliding-window GQA mixer.
    Attention(Box<GroupedQueryAttention<T, B>>),
    /// True $O(N)$ Gated DeltaNet mixer.
    DeltaNet(Box<GatedDeltaNet<T, B>>),
}

/// One pre-RMSNorm hybrid decoder block (`Mixer -> Residual -> SwiGLU MLP -> Residual`).
#[derive(Clone)]
pub struct HybridLayer<
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + Default = MoiraiBackend,
> {
    /// Declared mixing kind.
    pub kind: LayerKind,
    /// Pre-mixer RMSNorm.
    pub input_layernorm: RMSNorm<T, B>,
    /// Sequence mixer (`Attention` or `DeltaNet`).
    pub mixer: HybridMixer<T, B>,
    /// Pre-MLP RMSNorm.
    pub post_attention_layernorm: RMSNorm<T, B>,
    /// SwiGLU feed-forward block.
    pub mlp: SwiGluMlp<T, B>,
}

impl<
        T: coeus_ops::AttentionScalar + FloatElement + coeus_cpu::RealScalar,
        B: coeus_ops::BackendOps<T> + coeus_ops::AttentionOps<T> + Default,
    > HybridLayer<T, B>
{
    /// Forward pass through this hybrid layer.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] on state-kind mismatch, invalid shape, or backend error.
    pub fn forward(
        &self,
        x: &Var<T, B>,
        rope: &RotaryEmbedding<T, B>,
        position_offset: usize,
        state: Option<&mut HybridLayerState<T, B>>,
    ) -> Result<Var<T, B>, ModuleError<B::Error>>
    where
        B: SdpAttentionDispatch<T> + coeus_ops::RotateHalfOps<T> + coeus_ops::CatOps<T>,
        B::Error: From<coeus_core::BackendError>,
    {
        let h_norm = self.input_layernorm.forward(x)?;
        let mixed = match (&self.mixer, state) {
            (HybridMixer::Attention(attn), Some(HybridLayerState::Kv(kv))) => attn
                .forward_with_rope_cache_and_mask_dispatched(
                    &h_norm,
                    rope,
                    position_offset,
                    Some(kv),
                    None,
                )?,
            (HybridMixer::Attention(attn), None) => attn
                .forward_with_rope_cache_and_mask_dispatched(
                    &h_norm,
                    rope,
                    position_offset,
                    None,
                    None,
                )?,
            (HybridMixer::DeltaNet(gdn), Some(HybridLayerState::Recurrent(rs))) => {
                gdn.forward_chunkwise(&h_norm, Some(rs))?
            }
            (HybridMixer::DeltaNet(gdn), None) => gdn.forward_chunkwise(&h_norm, None)?,
            _ => {
                return Err(ModuleError::Backend {
                    module: "HybridLayer",
                    source: coeus_core::BackendError::Storage {
                        operation: "HybridLayer::forward",
                        reason: "layer state variant does not match layer mixer kind".to_owned(),
                    }
                    .into(),
                });
            }
        };
        let h1 = coeus_autograd::add(x, &mixed)?;
        let h1_norm = self.post_attention_layernorm.forward(&h1)?;
        let mlp_out = self.mlp.forward(&h1_norm)?;
        Ok(coeus_autograd::add(&h1, &mlp_out)?)
    }

    /// Collect all trainable parameters of this hybrid block.
    #[must_use]
    pub fn parameters(&self) -> Vec<Var<T, B>> {
        let mut p = self.input_layernorm.parameters();
        match &self.mixer {
            HybridMixer::Attention(a) => p.extend(a.parameters_general()),
            HybridMixer::DeltaNet(g) => p.extend(g.parameters()),
        }
        p.extend(self.post_attention_layernorm.parameters());
        p.extend(self.mlp.parameters());
        p
    }
}

/// Hybrid decoder-only causal language model supporting arbitrary mixtures of
/// [`LayerKind::GatedDeltaNet`], [`LayerKind::FullAttention`], and
/// [`LayerKind::SlidingWindow`] blocks.
#[derive(Clone)]
pub struct HybridCausalLm<
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + Default = MoiraiBackend,
> {
    /// Model configuration.
    pub config: HybridConfig,
    /// Token embedding matrix `[vocab_size, hidden_size]`.
    pub embed_tokens: Embedding<T, B>,
    /// Ordered hybrid decoder layers.
    pub layers: Vec<HybridLayer<T, B>>,
    /// Final RMSNorm before LM head.
    pub norm: RMSNorm<T, B>,
    /// Output projection `[hidden_size -> vocab_size]`.
    pub lm_head: Linear<T, B>,
    /// Shared rotary embedding table used by attention layers.
    pub rope: RotaryEmbedding<T, B>,
}

impl<
        T: coeus_ops::AttentionScalar + FloatElement + coeus_cpu::RealScalar,
        B: coeus_ops::BackendOps<T> + coeus_ops::AttentionOps<T> + Default,
    > HybridCausalLm<T, B>
{
    /// Construct a randomly initialized [`HybridCausalLm`] from `config`.
    ///
    /// # Errors
    ///
    /// Returns an error string if config validation or backend init fails.
    pub fn new(config: HybridConfig, seed: u64) -> Result<Self, String>
    where
        B: coeus_ops::RandomInitOps<T>,
    {
        if config.layer_kinds.is_empty() {
            return Err("HybridConfig::layer_kinds must be non-empty".to_owned());
        }
        let embed_tokens =
            Embedding::new(config.vocab_size, config.hidden_size).map_err(|e| e.to_string())?;
        let mut layers = Vec::with_capacity(config.layer_kinds.len());
        for (i, &kind) in config.layer_kinds.iter().enumerate() {
            let l_seed = seed.wrapping_add((i as u64).wrapping_mul(17));
            let mixer = match kind {
                LayerKind::FullAttention | LayerKind::SlidingWindow => {
                    HybridMixer::Attention(Box::new(
                        GroupedQueryAttention::new(
                            config.hidden_size,
                            config.num_attention_heads,
                            config.num_key_value_heads,
                            config.head_dim,
                            false,
                            true,
                            config.rms_norm_eps,
                            l_seed,
                        )
                        .map_err(|e| e.to_string())?,
                    ))
                }
                LayerKind::GatedDeltaNet => HybridMixer::DeltaNet(Box::new(
                    GatedDeltaNet::new(
                        config.hidden_size,
                        config.num_attention_heads,
                        config.head_dim,
                        config.head_dim,
                        config.linear_chunk_size,
                        config.rms_norm_eps,
                        l_seed,
                    )
                    .map_err(|e| e.to_string())?,
                )),
            };
            layers.push(HybridLayer {
                kind,
                input_layernorm: RMSNorm::<T, B>::new(config.hidden_size, config.rms_norm_eps)
                    .map_err(|e| e.to_string())?,
                mixer,
                post_attention_layernorm: RMSNorm::<T, B>::new(
                    config.hidden_size,
                    config.rms_norm_eps,
                )
                .map_err(|e| e.to_string())?,
                mlp: SwiGluMlp::new(
                    config.hidden_size,
                    config.intermediate_size,
                    l_seed.wrapping_add(10),
                )
                .map_err(|e| e.to_string())?,
            });
        }
        let norm = RMSNorm::<T, B>::new(config.hidden_size, config.rms_norm_eps)
            .map_err(|e| e.to_string())?;
        let lm_head = Linear::with_seed(
            config.hidden_size,
            config.vocab_size,
            false,
            seed.wrapping_add(999),
        )
        .map_err(|e| e.to_string())?;
        let rope = RotaryEmbedding::new(
            config.max_position_embeddings,
            config.head_dim,
            config.rope_theta,
        )
        .map_err(|e| e.to_string())?;
        Ok(Self {
            config,
            embed_tokens,
            layers,
            norm,
            lm_head,
            rope,
        })
    }

    /// Allocate fresh per-layer states (`RecurrentState` for GDN layers,
    /// `KvCache` with matching policy for attention layers).
    #[must_use]
    pub fn new_layer_states(&self) -> Vec<HybridLayerState<T, B>> {
        self.layers
            .iter()
            .map(|layer| match layer.kind {
                LayerKind::FullAttention => {
                    HybridLayerState::Kv(Box::new(KvCache::with_policy(KvCachePolicy::Full)))
                }
                LayerKind::SlidingWindow => HybridLayerState::Kv(Box::new(KvCache::with_policy(
                    KvCachePolicy::SlidingWindow {
                        window_size: self.config.sliding_window,
                        num_sink_tokens: self.config.num_sink_tokens,
                        rope_mode: SinkRopeMode::Absolute,
                    },
                ))),
                LayerKind::GatedDeltaNet => HybridLayerState::Recurrent(RecurrentState::new()),
            })
            .collect()
    }

    /// Forward pass returning `(final_hidden, tapped_layer_outputs)` suitable
    /// for feeding directly into [`crate::distill::hidden::compute_hidden_distill_loss`].
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] on invalid tap indices, shape errors, or backend failures.
    #[allow(clippy::type_complexity)]
    pub fn forward_hidden_with_taps(
        &self,
        input_ids: &Tensor<u32, B>,
        position_offset: usize,
        mut states: Option<&mut [HybridLayerState<T, B>]>,
        tap_layers: &[usize],
    ) -> Result<(Var<T, B>, Vec<Var<T, B>>), ModuleError<B::Error>>
    where
        B: SdpAttentionDispatch<T>
            + coeus_ops::RotateHalfOps<T>
            + coeus_ops::CatOps<T>
            + coeus_ops::EmbeddingOps<T>,
        B::Error: From<coeus_core::BackendError>,
    {
        for &idx in tap_layers {
            if idx >= self.layers.len() {
                return Err(ModuleError::ShapeMismatch {
                    module: "HybridCausalLm",
                    parameter: "tap_layer index",
                    expected: vec![self.layers.len()],
                    actual: vec![idx],
                });
            }
        }
        let mut h = self.embed_tokens.forward_u32_device(input_ids)?;
        let mut taps: Vec<Option<Var<T, B>>> = vec![None; tap_layers.len()];
        for (i, layer) in self.layers.iter().enumerate() {
            let st = states.as_deref_mut().map(|s| &mut s[i]);
            h = layer.forward(&h, &self.rope, position_offset, st)?;
            for (slot, &tap_idx) in tap_layers.iter().enumerate() {
                if tap_idx == i {
                    taps[slot] = Some(h.clone());
                }
            }
        }
        let final_h = self.norm.forward(&h)?;
        Ok((final_h, taps.into_iter().flatten().collect()))
    }

    /// Forward pass returning vocabulary logits `[batch, seq, vocab_size]`.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] on forward or projection failure.
    pub fn forward_logits(
        &self,
        input_ids: &Tensor<u32, B>,
        position_offset: usize,
        states: Option<&mut [HybridLayerState<T, B>]>,
    ) -> Result<Var<T, B>, ModuleError<B::Error>>
    where
        B: SdpAttentionDispatch<T>
            + coeus_ops::RotateHalfOps<T>
            + coeus_ops::CatOps<T>
            + coeus_ops::EmbeddingOps<T>,
        B::Error: From<coeus_core::BackendError>,
    {
        let (h, _) = self.forward_hidden_with_taps(input_ids, position_offset, states, &[])?;
        self.lm_head.forward(&h)
    }

    /// Collect all trainable parameters of this hybrid model.
    #[must_use]
    pub fn parameters(&self) -> Vec<Var<T, B>> {
        let mut p = self.embed_tokens.parameters();
        for layer in &self.layers {
            p.extend(layer.parameters());
        }
        p.extend(self.norm.parameters());
        p.extend(self.lm_head.parameters());
        p
    }
}
