use super::super::dispatch::{
    build_block_bidirectional_mask_var, build_causal_mask_var, explicit_head_tiered_attention,
};
use super::super::kernels::repeat_kv_tracked;
use super::super::kv_cache::ops::{compact_dim2_if_needed, concat_dim2};
use super::super::kv_cache::KvCache;
use super::GroupedQueryAttention;
use crate::attention::sparse::KvCachePolicy;
use crate::module::{Module, ModuleError};
use crate::positional::RotaryEmbedding;
use coeus_autograd::Var;
use coeus_core::{Float, FloatElement};
use coeus_tensor::Tensor;

impl<T: Float + FloatElement + coeus_cpu::RealScalar, B: coeus_ops::BackendOps<T> + Default>
    GroupedQueryAttention<T, B>
{
    pub(super) fn forward_gqa_with_dispatch<F>(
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
        self.forward_gqa_with_dispatch_scale_and_head_weights(
            x,
            rope,
            position_offset,
            kv_cache,
            prebuilt_mask,
            1.0,
            None,
            None,
            None,
            dispatch_sdp,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_gqa_with_dispatch_scale_and_head_weights<F>(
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
        let eff_mult = if attn_scale_multiplier.is_finite() && attn_scale_multiplier > 0.0 {
            attn_scale_multiplier
        } else {
            1.0
        };
        let scale_is_default = (eff_mult - 1.0).abs() <= f64::EPSILON;
        let eff_scale_f64 =
            (1.0 / <f64 as FloatElement>::from_count(self.d_head).sqrt()) * eff_mult;
        let eff_scale_f32 = eff_scale_f64 as f32;
        let eff_scale = if scale_is_default {
            self.scale
        } else {
            <T as FloatElement>::from_f64(eff_scale_f64)
        };
        let eff_scale_t = if scale_is_default {
            self.scale_t.clone()
        } else {
            let backend = B::default();
            Tensor::full_on([1], eff_scale, &backend)?
        };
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
        let cache_relative_rope = kv_cache
            .as_deref()
            .is_some_and(KvCache::is_cache_relative_rope);
        let backend = B::default();
        let (mut q_h, k_h) = if cache_relative_rope {
            // StreamingLLM: keep pre-RoPE keys in cache and rotate retained
            // slots dynamically at attention time (supports total_seen > max_pos).
            let qp = coeus_autograd::permute(&q, &[0, 2, 1, 3])?;
            let kp = coeus_autograd::permute(&k, &[0, 2, 1, 3])?;
            (qp, kp)
        } else if !grad_enabled && seq_q > 1 && backend.supports_fused_rope() {
            let qp = coeus_ops::elementwise_identity(&q.tensor.permute(&[0, 2, 1, 3]), &backend)?;
            let kp = coeus_ops::elementwise_identity(&k.tensor.permute(&[0, 2, 1, 3]), &backend)?;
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

        // Fast single-token decode path across Full (2-tier online softmax),
        // SlidingWindow (O(1) block eviction + optional CacheRelative RoPE),
        // and BlockSparse (Quest min/max top-k block retrieval).
        if seq_q == 1 && routed_tier.is_none() {
            if let Some(cache) = kv_cache {
                return self.forward_single_token_decode_fast(
                    &mut q_h,
                    &k_h,
                    &v_h,
                    rope,
                    position_offset,
                    cache,
                    head_weights,
                    batch,
                    n_rep,
                    grad_enabled,
                    cache_relative_rope,
                    &eff_scale_t,
                    eff_scale_f32,
                );
            }
        }

        // For `SlidingWindow` multi-token prefill (BLOCKER B1), attend over the
        // FULL pre-eviction `[prev_retained, k_h]` first with exact causal masking
        // and aligned RoPE slots, and only evict old tokens into `cache` afterward.
        let mut pending_swa_append = None;
        let (k_full_var, v_full_var, seq_k, causal_offset) = if let Some(cache) = kv_cache {
            let expected_pos = cache.total_seen();
            if position_offset != expected_pos || position_offset.checked_add(seq_q).is_none() {
                return Err(ModuleError::ShapeMismatch {
                    module: "GroupedQueryAttention",
                    parameter: "position_offset + seq_q vs total_seen",
                    expected: vec![expected_pos.saturating_add(seq_q)],
                    actual: vec![position_offset.saturating_add(seq_q)],
                });
            }
            if matches!(cache.policy(), KvCachePolicy::SlidingWindow { .. }) {
                let (mut k_pre, v_pre) = if cache.seq_len() > 0 {
                    let (pk, pv) = cache.materialize()?;
                    (
                        concat_dim2(&pk, &k_h.tensor)?,
                        concat_dim2(&pv, &v_h.tensor)?,
                    )
                } else {
                    (k_h.tensor.clone(), v_h.tensor.clone())
                };
                let sk = k_pre.shape()[2];
                let eff_off = sk.saturating_sub(seq_q);
                if cache_relative_rope {
                    let k_compact = compact_dim2_if_needed(&k_pre, &backend)?;
                    let k_var = Var::new(k_compact, false)?;
                    k_pre = rope.forward_heads_first_with_offset(&k_var, 0)?.tensor;
                    q_h = rope.forward_heads_first_with_offset(&q_h, eff_off)?;
                }
                pending_swa_append = Some((cache, (k_h.tensor, v_h.tensor)));
                (
                    Var::new(k_pre, false)?,
                    Var::new(v_pre, false)?,
                    sk,
                    eff_off,
                )
            } else if cache.seq_len() == 0 && cache.total_seen() == 0 {
                // Fresh prefill on non-SlidingWindow policies: seal into tiers
                // without redundantly calling `materialize()` over the prompt,
                // and keep `k_h`/`v_h` attached so loop-0 training receives exact
                // gradients through `k_proj`, `v_proj`, and `k_norm`.
                cache.append_into_tiers(&k_h.tensor, &v_h.tensor)?;
                let sk = k_h.tensor.shape()[2];
                (k_h, v_h, sk, 0)
            } else {
                let (mut k_cat, v_cat) = cache.append(&k_h.tensor, &v_h.tensor)?;
                let sk = k_cat.shape()[2];
                let eff_off = sk.saturating_sub(seq_q);
                if cache_relative_rope {
                    let k_compact = compact_dim2_if_needed(&k_cat, &backend)?;
                    let k_var = Var::new(k_compact, false)?;
                    k_cat = rope.forward_heads_first_with_offset(&k_var, 0)?.tensor;
                    q_h = rope.forward_heads_first_with_offset(&q_h, eff_off)?;
                }
                (
                    Var::new(k_cat, false)?,
                    Var::new(v_cat, false)?,
                    sk,
                    eff_off,
                )
            }
        } else {
            let sk = k_h.tensor.shape()[2];
            if position_offset.checked_add(seq_q) != Some(sk) {
                return Err(ModuleError::ShapeMismatch {
                    module: "GroupedQueryAttention",
                    parameter: "position_offset + seq_q vs seq_k",
                    expected: vec![sk],
                    actual: vec![position_offset.saturating_add(seq_q)],
                });
            }
            (k_h, v_h, sk, position_offset)
        };
        if let Some((cache, (k_new, v_new))) = pending_swa_append {
            cache.append_into_tiers(&k_new, &v_new)?;
        }

        let k_rep = repeat_kv_tracked(&k_full_var, n_rep, self.zeros_rep_t.as_ref())?;
        let v_rep = repeat_kv_tracked(&v_full_var, n_rep, self.zeros_rep_t.as_ref())?;

        let q_flat = coeus_autograd::reshape(&q_h, [batch * self.n_heads, seq_q, self.d_head])?;
        let k_flat = coeus_autograd::reshape(&k_rep, [batch * self.n_heads, seq_k, self.d_head])?;
        let v_flat = coeus_autograd::reshape(&v_rep, [batch * self.n_heads, seq_k, self.d_head])?;

        let attn_out = if let Some(tier) = routed_tier {
            let backend = B::default();
            let q_positions: Vec<usize> =
                (causal_offset..causal_offset.saturating_add(seq_q)).collect();
            explicit_head_tiered_attention(
                &q_flat,
                &k_flat,
                &v_flat,
                &eff_scale_t,
                batch,
                self.n_heads,
                self.n_kv_heads,
                seq_q,
                seq_k,
                &q_positions,
                0,
                0,
                tier,
                block_bidir,
                prebuilt_mask,
                &backend,
            )?
        } else if seq_q == 1 && seq_k >= 1 && block_bidir.is_none() && prebuilt_mask.is_none() {
            // Single-token decode step attends to all cached past keys and itself.
            dispatch_sdp(&q_flat, &k_flat, &v_flat, eff_scale, false)?
        } else if causal_offset == 0
            && seq_q == seq_k
            && block_bidir.is_none()
            && prebuilt_mask.is_none()
        {
            dispatch_sdp(&q_flat, &k_flat, &v_flat, eff_scale, true)?
        } else {
            // Multi-token chunked prefill with a non-zero cache offset, explicit
            // prebuilt mask, or block-causal intra-block bidirectional training:
            // pre-scale `q` before matmul (avoiding F16 dot-product overflow).
            let backend = B::default();
            let scale_t = Var::new(eff_scale_t.clone(), false)?;
            let q_scaled = coeus_autograd::mul(&q_flat, &scale_t)?;
            let k_t = coeus_autograd::permute(&k_flat, &[0, 2, 1])?;
            let mut scores = coeus_autograd::matmul(&q_scaled, &k_t)?;
            let owned_mask;
            let mask_var =
                if let Some(m) = prebuilt_mask.filter(|m| m.tensor.shape() == [1, seq_q, seq_k]) {
                    m
                } else if let Some((prefix_len, block_size)) = block_bidir {
                    let q_positions: Vec<usize> =
                        (causal_offset..causal_offset.saturating_add(seq_q)).collect();
                    owned_mask = build_block_bidirectional_mask_var(
                        &q_positions,
                        seq_k,
                        0,
                        0,
                        prefix_len,
                        block_size,
                        &backend,
                    )?;
                    &owned_mask
                } else {
                    owned_mask = build_causal_mask_var(seq_q, seq_k, causal_offset, &backend)?;
                    &owned_mask
                };
            scores = coeus_autograd::add(&scores, mask_var)?;
            let probs = coeus_autograd::softmax(&scores, 2)?;
            coeus_autograd::matmul(&probs, &v_flat)?
        };

        let merged_split =
            coeus_autograd::reshape(&attn_out, [batch, self.n_heads, seq_q, self.d_head])?;
        let merged_perm = coeus_autograd::permute(&merged_split, &[0, 2, 1, 3])?;
        self.project_heads_with_weights(&merged_perm, head_weights, batch, seq_q)
    }
}
