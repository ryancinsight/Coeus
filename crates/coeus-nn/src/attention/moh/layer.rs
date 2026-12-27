use super::{MixtureOfHeadsConfig, MohHeadGate};
use crate::attention::gqa::{
    slice_window_kv_dim1, GroupedQueryAttention, KvCache, SdpAttentionDispatch,
};
use crate::attention::sparse::KvCachePolicy;
use crate::module::{Module, ModuleError};
use crate::positional::RotaryEmbedding;
use crate::routing::RouterStabilityMetrics;
use coeus_autograd::{Parameter, Var};
use coeus_core::{BackendError, Float, FloatElement, MoiraiBackend, NumericElement};
use coeus_tensor::Tensor;

/// Output returned by [`MixtureOfHeadsAttention`] forward calls.
pub struct MohOutput<T: Float + FloatElement, B: coeus_ops::BackendOps<T> + Default> {
    /// Attention output tensor `[batch, seq_len, d_model]`.
    pub output: Var<T, B>,
    /// Differentiable router Z-loss (`[1]`).
    pub z_loss: Var<T, B>,
    /// Differentiable Switch load-balancing loss (`[1]`).
    pub balance_loss: Var<T, B>,
    /// Active head fraction (`(shared + top_k) / total`).
    pub active_head_ratio: f64,
    /// Stability and load-balance telemetry.
    pub metrics: RouterStabilityMetrics,
}

/// Standalone **Mixture of Heads (MoH)** attention module composing
/// [`GroupedQueryAttention`] with [`MohHeadGate`].
#[derive(Clone)]
pub struct MixtureOfHeadsAttention<
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + Default = MoiraiBackend,
> {
    /// Underlying Grouped-Query Attention projections and QK-Norm.
    pub attn: GroupedQueryAttention<T, B>,
    /// Stabilized head router and shared/routed weighting gate.
    pub head_gate: MohHeadGate<T, B>,
}

impl<
        T: Float + FloatElement + coeus_cpu::RealScalar,
        B: SdpAttentionDispatch<T> + coeus_ops::RotateHalfOps<T> + coeus_ops::CatOps<T> + Default,
    > MixtureOfHeadsAttention<T, B>
where
    B::Error: From<BackendError>,
{
    /// Wrap an existing [`GroupedQueryAttention`] layer with a [`MohHeadGate`].
    ///
    /// # Errors
    ///
    /// Returns an error string if `config` is incompatible with `attn`.
    pub fn from_gqa(
        attn: GroupedQueryAttention<T, B>,
        config: MixtureOfHeadsConfig,
        seed: u64,
    ) -> Result<Self, String> {
        let d_model = attn.q_proj.weight.tensor.shape()[1];
        let head_gate = MohHeadGate::new(d_model, attn.n_heads, attn.n_kv_heads, config, seed)?;
        Ok(Self { attn, head_gate })
    }

    /// Forward pass with RoPE, optional [`KvCache`], optional mask, and attention scale.
    ///
    /// Preserves exact full-head KV cache population so future tokens can freely
    /// route to any head without cache holes.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] on shape mismatch or backend failure.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_rope_and_cache(
        &self,
        x: &Var<T, B>,
        rope: &RotaryEmbedding<T, B>,
        position_offset: usize,
        kv_cache: Option<&mut KvCache<T, B>>,
        prebuilt_mask: Option<&Var<T, B>>,
        attn_scale_multiplier: f64,
    ) -> Result<MohOutput<T, B>, ModuleError<B::Error>> {
        let dec = self.head_gate.compute_head_weights(x)?;
        let shared_kv_groups = if self.head_gate.config.route_by_kv_group {
            self.head_gate.config.num_shared_heads
        } else {
            let n_rep = (self.attn.n_heads / self.attn.n_kv_heads.max(1)).max(1);
            self.head_gate
                .config
                .num_shared_heads
                .div_ceil(n_rep)
                .min(self.attn.n_kv_heads)
        };
        let routed_tier = self
            .head_gate
            .config
            .routed_window_size
            .map(|w| (shared_kv_groups, w, self.head_gate.config.routed_sink_tokens));
        let output = self
            .attn
            .forward_with_rope_cache_mask_scale_head_weights_and_tier(
                x,
                rope,
                position_offset,
                kv_cache,
                prebuilt_mask,
                attn_scale_multiplier,
                Some(&dec.head_weights),
                routed_tier,
            )?;
        Ok(MohOutput {
            output,
            z_loss: dec.z_loss,
            balance_loss: dec.balance_loss,
            active_head_ratio: dec.active_head_ratio,
            metrics: dec.metrics,
        })
    }

    /// Read-only Shared-KV forward pass with MoH head gating (and sparse KV-head
    /// read skipping during single-token inference when `active_kv_groups < n_kv_heads`).
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] if `shared_cache` is empty or backend ops fail.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_rope_shared_kv(
        &self,
        x: &Var<T, B>,
        rope: &RotaryEmbedding<T, B>,
        position_offset: usize,
        positions: Option<&[usize]>,
        shared_cache: &KvCache<T, B>,
        kv_batch_idx: Option<usize>,
        attn_scale_multiplier: f64,
    ) -> Result<MohOutput<T, B>, ModuleError<B::Error>>
    where
        B: coeus_ops::EmbeddingOps<T>,
    {
        let dec = self.head_gate.compute_head_weights(x)?;
        let shape = x.tensor.shape();
        let output = if !coeus_autograd::is_grad_enabled()
            && shape.len() == 3
            && shape[0] == 1
            && shape[1] == 1
            && positions.is_none()
            && kv_batch_idx.is_none()
            && matches!(shared_cache.policy(), KvCachePolicy::Full)
            && !shared_cache.is_cache_relative_rope()
            && position_offset.saturating_add(1) >= shared_cache.total_seen()
            && dec.active_kv_groups.len() < self.attn.n_kv_heads
            && !dec.active_kv_groups.is_empty()
        {
            let shared_kv_groups = if self.head_gate.config.route_by_kv_group {
                self.head_gate.config.num_shared_heads
            } else {
                let n_rep = (self.attn.n_heads / self.attn.n_kv_heads.max(1)).max(1);
                self.head_gate
                    .config
                    .num_shared_heads
                    .div_ceil(n_rep)
                    .min(self.attn.n_kv_heads)
            };
            sparse_shared_kv_single_token_decode_tiered(
                &self.attn,
                x,
                rope,
                position_offset,
                shared_cache,
                attn_scale_multiplier,
                &dec.active_kv_groups,
                &dec.single_token_head_weights,
                self.head_gate
                    .config
                    .routed_window_size
                    .map(|w| (shared_kv_groups, w, self.head_gate.config.routed_sink_tokens)),
            )?
        } else {
            self.attn
                .forward_with_rope_shared_kv_batch_row_head_weights_and_tier(
                    x,
                    rope,
                    position_offset,
                    positions,
                    shared_cache,
                    kv_batch_idx,
                    attn_scale_multiplier,
                    Some(&dec.head_weights),
                    {
                        let shared_kv_groups = if self.head_gate.config.route_by_kv_group {
                            self.head_gate.config.num_shared_heads
                        } else {
                            let n_rep = (self.attn.n_heads / self.attn.n_kv_heads.max(1)).max(1);
                            self.head_gate
                                .config
                                .num_shared_heads
                                .div_ceil(n_rep)
                                .min(self.attn.n_kv_heads)
                        };
                        self.head_gate.config.routed_window_size.map(|w| {
                            (
                                shared_kv_groups,
                                w,
                                self.head_gate.config.routed_sink_tokens,
                            )
                        })
                    },
                )?
        };
        Ok(MohOutput {
            output,
            z_loss: dec.z_loss,
            balance_loss: dec.balance_loss,
            active_head_ratio: dec.active_head_ratio,
            metrics: dec.metrics,
        })
    }

    /// Collect trainable parameters across GQA and the MoH head gate.
    #[must_use]
    pub fn parameters(&self) -> Vec<Var<T, B>> {
        let mut p = self.attn.parameters_general();
        p.extend(self.head_gate.parameters());
        p
    }

    /// Collect named trainable parameters.
    #[must_use]
    pub fn named_parameters(&self, prefix: &str) -> Vec<Parameter<T, B>> {
        let mut p: Vec<Parameter<T, B>> = self
            .attn
            .named_parameters_general()
            .into_iter()
            .map(|param| param.with_prefix(prefix))
            .collect();
        p.extend(self.head_gate.named_parameters(&format!("{prefix}.moh")));
        p
    }
}

/// True sparse single-token Shared-KV decode reading ONLY the `active_kv_groups`
/// slices from `shared_cache`, skipping inactive KV heads completely.
///
/// Exposed for reuse by `DecoderBlock` so sparse MoH Shared-KV decode lives in one place.
///
/// # Errors
///
/// Returns [`ModuleError`] if `shared_cache` is empty or backend ops fail.
#[allow(clippy::too_many_arguments)]
pub fn sparse_shared_kv_single_token_decode<T, B>(
    attn: &GroupedQueryAttention<T, B>,
    x: &Var<T, B>,
    rope: &RotaryEmbedding<T, B>,
    position_offset: usize,
    shared_cache: &KvCache<T, B>,
    attn_scale_multiplier: f64,
    active_kv_groups: &[usize],
    head_weights: &[f64],
) -> Result<Var<T, B>, ModuleError<B::Error>>
where
    T: Float + FloatElement + coeus_cpu::RealScalar,
    B: SdpAttentionDispatch<T> + coeus_ops::RotateHalfOps<T> + coeus_ops::CatOps<T> + Default,
    B::Error: From<BackendError>,
{
    sparse_shared_kv_single_token_decode_tiered(
        attn,
        x,
        rope,
        position_offset,
        shared_cache,
        attn_scale_multiplier,
        active_kv_groups,
        head_weights,
        None,
    )
}

/// Variant of [`sparse_shared_kv_single_token_decode`] with optional head-tiered
/// routed KV windowing: `Some((num_shared_kv_heads, routed_window_size, routed_sink_tokens))`.
///
/// Routed KV groups (`g >= num_shared_kv_heads`) attend only to `[0..sink_end]` plus
/// the trailing `routed_window_size` positions while shared KV groups keep full context.
///
/// # Errors
///
/// Returns [`ModuleError`] if `shared_cache` is empty or backend ops fail.
#[allow(clippy::too_many_arguments)]
pub fn sparse_shared_kv_single_token_decode_tiered<T, B>(
    attn: &GroupedQueryAttention<T, B>,
    x: &Var<T, B>,
    rope: &RotaryEmbedding<T, B>,
    position_offset: usize,
    shared_cache: &KvCache<T, B>,
    attn_scale_multiplier: f64,
    active_kv_groups: &[usize],
    head_weights: &[f64],
    routed_tier: Option<(usize, usize, usize)>,
) -> Result<Var<T, B>, ModuleError<B::Error>>
where
    T: Float + FloatElement + coeus_cpu::RealScalar,
    B: SdpAttentionDispatch<T> + coeus_ops::RotateHalfOps<T> + coeus_ops::CatOps<T> + Default,
    B::Error: From<BackendError>,
{
    let Some((k_ret, v_ret)) = shared_cache.snapshot_kv()? else {
        return Err(ModuleError::Backend {
            module: "MixtureOfHeadsAttention",
            source: BackendError::Storage {
                operation: "sparse_shared_kv_single_token_decode",
                reason: "shared KvCache is empty".to_owned(),
            }
            .into(),
        });
    };
    if k_ret.shape()[0] != 1 {
        return Err(ModuleError::ShapeMismatch {
            module: "MixtureOfHeadsAttention",
            parameter: "shared_cache batch",
            expected: vec![1],
            actual: vec![k_ret.shape()[0]],
        });
    }
    let backend = B::default();
    let n_heads = attn.n_heads;
    let n_kv = attn.n_kv_heads;
    let n_rep = n_heads / n_kv;
    let d_head = attn.d_head;
    let seq_k = k_ret.shape()[2];
    let eff_mult = if attn_scale_multiplier.is_finite() && attn_scale_multiplier > 0.0 {
        attn_scale_multiplier
    } else {
        1.0
    };
    let eff_scale = <T as FloatElement>::from_f64(
        (1.0 / <f64 as FloatElement>::from_count(d_head).sqrt()) * eff_mult,
    );

    let q = attn.q_proj.forward(x)?;
    let mut q = coeus_autograd::reshape(&q, [1, 1, n_heads, d_head])?;
    if let Some(ref qn) = attn.q_norm {
        q = qn.forward(&q)?;
    }
    let qr = rope.forward_with_offset(&q, position_offset)?;

    let mut merged_host = vec![T::ZERO; n_heads * d_head];
    for &g in active_kv_groups {
        let k_contig = k_ret
            .slice(&[(0, 1), (g, g + 1), (0, seq_k), (0, d_head)])
            .to_contiguous_on(&backend)?;
        let v_contig = v_ret
            .slice(&[(0, 1), (g, g + 1), (0, seq_k), (0, d_head)])
            .to_contiguous_on(&backend)?;
        let k_full = k_contig.reshape([1, seq_k, d_head]);
        let v_full = v_contig.reshape([1, seq_k, d_head]);
        let (k_eff, v_eff) = if let Some((num_shared_kv, r_win, r_sink)) = routed_tier {
            if g >= num_shared_kv {
                slice_window_kv_dim1(&k_full, &v_full, Some(r_win), r_sink, &backend)?
            } else {
                (k_full, v_full)
            }
        } else {
            (k_full, v_full)
        };
        let k_2d = Var::new(k_eff, false)?;
        let v_2d = Var::new(v_eff, false)?;

        for r in 0..n_rep {
            let h = g * n_rep + r;
            let w = head_weights[h];
            if w.abs() <= 1e-12 {
                continue;
            }
            let q_slice = qr.tensor.slice(&[(0, 1), (0, 1), (h, h + 1), (0, d_head)]);
            let q_contig = q_slice.to_contiguous_on(&backend)?;
            let q_var = Var::new(q_contig, false)?;
            let q_2d = coeus_autograd::reshape(&q_var, [1, 1, d_head])?;
            let out_h = B::sdp_attention_dispatch(&q_2d, &k_2d, &v_2d, eff_scale, false)?;
            let out_vals = out_h.tensor.to_vec()?;
            let dst = h * d_head;
            for c in 0..d_head {
                let v = <T as NumericElement>::to_f64(out_vals[c]) * w;
                merged_host[dst + c] = <T as FloatElement>::from_f64(v);
            }
        }
    }
    let merged = Var::new(
        Tensor::from_slice_on([1, 1, n_heads * d_head], &merged_host, &backend)?,
        false,
    )?;
    attn.o_proj.forward(&merged)
}
