use super::super::dispatch::{
    build_block_bidirectional_mask_var, build_positions_causal_mask_var,
    explicit_head_tiered_attention, reshape_contig_3, SdpAttentionDispatch,
};
use super::super::kernels::{
    repeat_kv_tracked, unmasked_single_tier_attention, unmasked_single_tier_attention_windowed,
    unmasked_two_tier_attention,
};
use super::super::kv_cache::ops::compact_dim2_if_needed;
use super::super::kv_cache::KvCache;
use super::GroupedQueryAttention;
use crate::attention::sparse::{KvCachePolicy, SinkRopeMode};
use crate::module::{Module, ModuleError};
use crate::positional::RotaryEmbedding;
use coeus_autograd::Var;
use coeus_core::{Float, FloatElement};
use coeus_tensor::Tensor;

impl<T: Float + FloatElement + coeus_cpu::RealScalar, B: coeus_ops::BackendOps<T> + Default>
    GroupedQueryAttention<T, B>
{
    /// Read-only Shared-KV attention forward pass over an already-populated [`KvCache`].
    ///
    /// Skips `k_proj`, `v_proj`, `k_norm`, and mutating `shared_cache`, guaranteeing
    /// zero duplicate KV writes across Looped Transformer iterations (`loops 1..R`)
    /// and zero KV holes under MoL early-exit or MoD subset routing.
    ///
    /// When `positions` is `Some`, each token `i` in `x` receives RoPE and causal
    /// masking at explicit absolute position `positions[i]` (used by MoD top-`cap`
    /// subset queries). When `positions` is `None`, tokens occupy contiguous
    /// positions `position_offset..position_offset + seq_q`.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] if `shared_cache` is empty, shapes disagree, or backend ops fail.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_rope_shared_kv(
        &self,
        x: &Var<T, B>,
        rope: &RotaryEmbedding<T, B>,
        position_offset: usize,
        positions: Option<&[usize]>,
        shared_cache: &KvCache<T, B>,
        attn_scale_multiplier: f64,
    ) -> Result<Var<T, B>, ModuleError<B::Error>>
    where
        B: SdpAttentionDispatch<T>
            + coeus_ops::RotateHalfOps<T>
            + coeus_ops::CatOps<T>
            + coeus_ops::EmbeddingOps<T>,
        B::Error: From<coeus_core::BackendError>,
    {
        self.forward_with_rope_shared_kv_batch_row(
            x,
            rope,
            position_offset,
            positions,
            shared_cache,
            None,
            attn_scale_multiplier,
        )
    }

    /// Variant of [`Self::forward_with_rope_shared_kv`] allowing a single-row
    /// query (`x.shape()[0] == 1`) to attend strictly to batch row `kv_batch_idx`
    /// of a multi-batch `shared_cache` (used by `batch > 1` MoD routing).
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] if `shared_cache` is empty, `kv_batch_idx` is out
    /// of bounds, shapes disagree, or backend ops fail.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_rope_shared_kv_batch_row(
        &self,
        x: &Var<T, B>,
        rope: &RotaryEmbedding<T, B>,
        position_offset: usize,
        positions: Option<&[usize]>,
        shared_cache: &KvCache<T, B>,
        kv_batch_idx: Option<usize>,
        attn_scale_multiplier: f64,
    ) -> Result<Var<T, B>, ModuleError<B::Error>>
    where
        B: SdpAttentionDispatch<T>
            + coeus_ops::RotateHalfOps<T>
            + coeus_ops::CatOps<T>
            + coeus_ops::EmbeddingOps<T>,
        B::Error: From<coeus_core::BackendError>,
    {
        self.forward_with_rope_shared_kv_batch_row_and_head_weights(
            x,
            rope,
            position_offset,
            positions,
            shared_cache,
            kv_batch_idx,
            attn_scale_multiplier,
            None,
        )
    }

    /// Variant of [`Self::forward_with_rope_shared_kv_batch_row`] supporting
    /// optional per-head routing weights `[batch, seq_q, n_heads, 1]` (MoH).
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] if `shared_cache` is empty, `kv_batch_idx` is out
    /// of bounds, shapes disagree, or backend ops fail.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_rope_shared_kv_batch_row_and_head_weights(
        &self,
        x: &Var<T, B>,
        rope: &RotaryEmbedding<T, B>,
        position_offset: usize,
        positions: Option<&[usize]>,
        shared_cache: &KvCache<T, B>,
        kv_batch_idx: Option<usize>,
        attn_scale_multiplier: f64,
        head_weights: Option<&Var<T, B>>,
    ) -> Result<Var<T, B>, ModuleError<B::Error>>
    where
        B: SdpAttentionDispatch<T>
            + coeus_ops::RotateHalfOps<T>
            + coeus_ops::CatOps<T>
            + coeus_ops::EmbeddingOps<T>,
        B::Error: From<coeus_core::BackendError>,
    {
        self.forward_with_rope_shared_kv_batch_row_head_weights_and_tier(
            x,
            rope,
            position_offset,
            positions,
            shared_cache,
            kv_batch_idx,
            attn_scale_multiplier,
            head_weights,
            None,
        )
    }

    /// Variant of [`Self::forward_with_rope_shared_kv_batch_row_and_head_weights`]
    /// with optional head-tiered SparseMoH KV windowing `(num_shared_kv_heads,
    /// routed_window_size, routed_sink_tokens)`.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] if `shared_cache` is empty, `kv_batch_idx` is out
    /// of bounds, shapes disagree, or backend ops fail.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_rope_shared_kv_batch_row_head_weights_and_tier(
        &self,
        x: &Var<T, B>,
        rope: &RotaryEmbedding<T, B>,
        position_offset: usize,
        positions: Option<&[usize]>,
        shared_cache: &KvCache<T, B>,
        kv_batch_idx: Option<usize>,
        attn_scale_multiplier: f64,
        head_weights: Option<&Var<T, B>>,
        routed_tier: Option<(usize, usize, usize)>,
    ) -> Result<Var<T, B>, ModuleError<B::Error>>
    where
        B: SdpAttentionDispatch<T>
            + coeus_ops::RotateHalfOps<T>
            + coeus_ops::CatOps<T>
            + coeus_ops::EmbeddingOps<T>,
        B::Error: From<coeus_core::BackendError>,
    {
        self.forward_with_rope_shared_kv_batch_row_head_weights_tier_and_block_bidir(
            x,
            rope,
            position_offset,
            positions,
            shared_cache,
            kv_batch_idx,
            attn_scale_multiplier,
            head_weights,
            routed_tier,
            None,
        )
    }

    /// Variant of [`Self::forward_with_rope_shared_kv_batch_row_head_weights_and_tier`]
    /// supporting optional block-causal / intra-block bidirectional masking
    /// `Some((prefix_len, block_size))` for block-diffusion training.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] if `shared_cache` is empty, `kv_batch_idx` is out
    /// of bounds, shapes disagree, or backend ops fail.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_rope_shared_kv_batch_row_head_weights_tier_and_block_bidir(
        &self,
        x: &Var<T, B>,
        rope: &RotaryEmbedding<T, B>,
        position_offset: usize,
        positions: Option<&[usize]>,
        shared_cache: &KvCache<T, B>,
        kv_batch_idx: Option<usize>,
        attn_scale_multiplier: f64,
        head_weights: Option<&Var<T, B>>,
        routed_tier: Option<(usize, usize, usize)>,
        block_bidir: Option<(usize, usize)>,
    ) -> Result<Var<T, B>, ModuleError<B::Error>>
    where
        B: SdpAttentionDispatch<T>
            + coeus_ops::RotateHalfOps<T>
            + coeus_ops::CatOps<T>
            + coeus_ops::EmbeddingOps<T>,
        B::Error: From<coeus_core::BackendError>,
    {
        self.forward_with_rope_shared_kv_batch_row_head_weights_tier_block_bidir_and_mask(
            x,
            rope,
            position_offset,
            positions,
            shared_cache,
            kv_batch_idx,
            attn_scale_multiplier,
            head_weights,
            routed_tier,
            block_bidir,
            None,
        )
    }

    /// Variant of [`Self::forward_with_rope_shared_kv_batch_row_head_weights_tier_and_block_bidir`]
    /// accepting an optional reusable `prebuilt_mask` (`[1, n_heads, seq_q, seq_k]` for
    /// head-tiered MoH or `[1, seq_q, seq_k]` for dense/block-bidirectional attention).
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] if `shared_cache` is empty, `kv_batch_idx` is out
    /// of bounds, shapes disagree, or backend ops fail.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_rope_shared_kv_batch_row_head_weights_tier_block_bidir_and_mask(
        &self,
        x: &Var<T, B>,
        rope: &RotaryEmbedding<T, B>,
        position_offset: usize,
        positions: Option<&[usize]>,
        shared_cache: &KvCache<T, B>,
        kv_batch_idx: Option<usize>,
        attn_scale_multiplier: f64,
        head_weights: Option<&Var<T, B>>,
        routed_tier: Option<(usize, usize, usize)>,
        block_bidir: Option<(usize, usize)>,
        prebuilt_mask: Option<&Var<T, B>>,
    ) -> Result<Var<T, B>, ModuleError<B::Error>>
    where
        B: SdpAttentionDispatch<T>
            + coeus_ops::RotateHalfOps<T>
            + coeus_ops::CatOps<T>
            + coeus_ops::EmbeddingOps<T>,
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
        if let Some(pos) = positions {
            if pos.len() != seq_q {
                return Err(ModuleError::ShapeMismatch {
                    module: "GroupedQueryAttention",
                    parameter: "positions length",
                    expected: vec![seq_q],
                    actual: vec![pos.len()],
                });
            }
        }
        let backend = B::default();
        let total_seen = shared_cache.total_seen();
        let cache_relative_rope = shared_cache.is_cache_relative_rope();
        let n_rep = self.n_heads / self.n_kv_heads;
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
        let is_empty_cache = shared_cache.seq_len() == 0
            || (matches!(
                shared_cache.policy(),
                KvCachePolicy::SlidingWindow { window_size: 0, .. }
            ) && shared_cache.sink_len() == 0);
        if is_empty_cache {
            return Err(ModuleError::Backend {
                module: "GroupedQueryAttention",
                source: coeus_core::BackendError::Storage {
                    operation: "GroupedQueryAttention::forward_with_rope_shared_kv",
                    reason: "shared KvCache is empty; loop 0 must populate it first".to_owned(),
                }
                .into(),
            });
        }
        let eff_scale_tensor = if scale_is_default {
            self.scale_t.clone()
        } else {
            Tensor::full_on([1], eff_scale, &backend)?
        };

        // Fast fused zero-concat, zero-repeat-KV decode path for `seq_q == 1` inference.
        let fused_window: Option<(Option<usize>, usize)> = if routed_tier.is_none()
            && seq_q == 1
            && !coeus_autograd::is_grad_enabled()
            && positions.is_none()
            && kv_batch_idx.is_none()
            && !cache_relative_rope
            && position_offset.saturating_add(1) >= total_seen
        {
            match shared_cache.policy() {
                KvCachePolicy::Full => Some((None, 0)),
                KvCachePolicy::SlidingWindow {
                    window_size,
                    num_sink_tokens,
                    rope_mode: SinkRopeMode::Absolute,
                } if window_size > 0 || shared_cache.sink_len() > 0 => {
                    Some((Some(window_size), num_sink_tokens))
                }
                KvCachePolicy::BlockSparse { .. }
                    if shared_cache.all_sealed_blocks_selected()
                        || shared_cache.num_sealed_blocks() == 0 =>
                {
                    Some((None, 0))
                }
                _ => None,
            }
        } else {
            None
        };

        if let Some((window_size, num_sink_tokens)) = fused_window {
            let q = self.q_proj.forward(x)?;
            let mut q = coeus_autograd::reshape(&q, [batch, 1, self.n_heads, self.d_head])?;
            if let Some(ref qn) = self.q_norm {
                q = qn.forward(&q)?;
            }
            let qr = rope.forward_with_offset(&q, position_offset)?;
            let q_h = coeus_autograd::permute(&qr, &[0, 2, 1, 3])?;
            let q_group =
                coeus_autograd::reshape(&q_h, [batch * self.n_kv_heads, n_rep, self.d_head])?;
            let dims = [batch, self.n_heads, self.n_kv_heads, self.d_head];
            let fused_out: Option<Tensor<T, B>> = match (
                &shared_cache.k,
                &shared_cache.v,
                &shared_cache.tail_k,
                &shared_cache.tail_v,
            ) {
                (Some(hk), Some(hv), Some(tk), Some(tv)) => {
                    let len_h = hk.shape()[2];
                    let stride_t = tk.shape()[2];
                    let len_t = shared_cache.tail_len;
                    let k1f = reshape_contig_3(
                        hk,
                        [batch * self.n_kv_heads, len_h, self.d_head],
                        &backend,
                    )?;
                    let v1f = reshape_contig_3(
                        hv,
                        [batch * self.n_kv_heads, len_h, self.d_head],
                        &backend,
                    )?;
                    let k2f = reshape_contig_3(
                        tk,
                        [batch * self.n_kv_heads, stride_t, self.d_head],
                        &backend,
                    )?;
                    let v2f = reshape_contig_3(
                        tv,
                        [batch * self.n_kv_heads, stride_t, self.d_head],
                        &backend,
                    )?;
                    Some(unmasked_two_tier_attention(
                        &q_group.tensor,
                        &k1f,
                        &v1f,
                        &k2f,
                        &v2f,
                        len_t,
                        &eff_scale_tensor,
                        eff_scale_f32,
                        dims,
                        window_size,
                        num_sink_tokens,
                        &backend,
                    )?)
                }
                (Some(sk_t), Some(sv_t), None, None) => {
                    let seq_k = sk_t.shape()[2];
                    let k_flat = reshape_contig_3(
                        sk_t,
                        [batch * self.n_kv_heads, seq_k, self.d_head],
                        &backend,
                    )?;
                    let v_flat = reshape_contig_3(
                        sv_t,
                        [batch * self.n_kv_heads, seq_k, self.d_head],
                        &backend,
                    )?;
                    let out = if window_size.is_some() {
                        unmasked_single_tier_attention_windowed(
                            &q_group.tensor,
                            &k_flat,
                            &v_flat,
                            seq_k,
                            &eff_scale_tensor,
                            eff_scale_f32,
                            dims,
                            window_size,
                            num_sink_tokens,
                            &backend,
                        )?
                    } else {
                        unmasked_single_tier_attention(
                            &q_group.tensor,
                            &k_flat,
                            &v_flat,
                            seq_k,
                            &eff_scale_tensor,
                            eff_scale_f32,
                            dims,
                            &backend,
                        )?
                    };
                    Some(out)
                }
                (None, None, Some(tk), Some(tv)) => {
                    let stride_t = tk.shape()[2];
                    let kv_len = shared_cache.tail_len;
                    let k_flat = reshape_contig_3(
                        tk,
                        [batch * self.n_kv_heads, stride_t, self.d_head],
                        &backend,
                    )?;
                    let v_flat = reshape_contig_3(
                        tv,
                        [batch * self.n_kv_heads, stride_t, self.d_head],
                        &backend,
                    )?;
                    let out = if window_size.is_some() {
                        unmasked_single_tier_attention_windowed(
                            &q_group.tensor,
                            &k_flat,
                            &v_flat,
                            kv_len,
                            &eff_scale_tensor,
                            eff_scale_f32,
                            dims,
                            window_size,
                            num_sink_tokens,
                            &backend,
                        )?
                    } else {
                        unmasked_single_tier_attention(
                            &q_group.tensor,
                            &k_flat,
                            &v_flat,
                            kv_len,
                            &eff_scale_tensor,
                            eff_scale_f32,
                            dims,
                            &backend,
                        )?
                    };
                    Some(out)
                }
                _ => None,
            };
            if let Some(attn_out) = fused_out {
                let attn_var = Var::new(attn_out, false)?;
                let heads =
                    coeus_autograd::reshape(&attn_var, [batch, 1, self.n_heads, self.d_head])?;
                return self.project_heads_with_weights(&heads, head_weights, batch, 1);
            }
        }

        let Some((mut k_ret, mut v_ret)) = shared_cache.snapshot_kv()? else {
            return Err(ModuleError::Backend {
                module: "GroupedQueryAttention",
                source: coeus_core::BackendError::Storage {
                    operation: "GroupedQueryAttention::forward_with_rope_shared_kv",
                    reason: "shared KvCache is empty; loop 0 must populate it first".to_owned(),
                }
                .into(),
            });
        };
        if let Some(bi) = kv_batch_idx {
            let cache_b = k_ret.shape()[0];
            if batch != 1 || bi >= cache_b {
                return Err(ModuleError::ShapeMismatch {
                    module: "GroupedQueryAttention",
                    parameter: "kv_batch_idx",
                    expected: vec![cache_b],
                    actual: vec![bi],
                });
            }
            if cache_b > 1 {
                let n_kv = k_ret.shape()[1];
                let sk = k_ret.shape()[2];
                let d = k_ret.shape()[3];
                k_ret = compact_dim2_if_needed(
                    &k_ret.slice(&[(bi, bi + 1), (0, n_kv), (0, sk), (0, d)]),
                    &backend,
                )?;
                v_ret = compact_dim2_if_needed(
                    &v_ret.slice(&[(bi, bi + 1), (0, n_kv), (0, sk), (0, d)]),
                    &backend,
                )?;
            }
        }
        let seq_k = k_ret.shape()[2];
        let evicted = total_seen.saturating_sub(seq_k);
        let sink_len = shared_cache.sink_len();

        let q = self.q_proj.forward(x)?;
        let mut q = coeus_autograd::reshape(&q, [batch, seq_q, self.n_heads, self.d_head])?;
        if let Some(ref qn) = self.q_norm {
            q = qn.forward(&q)?;
        }
        let q_h = if cache_relative_rope {
            let k_compact = compact_dim2_if_needed(&k_ret, &backend)?;
            let k_var = Var::new(k_compact, false)?;
            k_ret = rope.forward_heads_first_with_offset(&k_var, 0)?.tensor;
            if let Some(pos) = positions {
                let mut rel_pos = Vec::with_capacity(pos.len());
                for &p in pos {
                    if p >= total_seen {
                        return Err(ModuleError::ShapeMismatch {
                            module: "GroupedQueryAttention",
                            parameter: "CacheRelative position index",
                            expected: vec![total_seen],
                            actual: vec![p],
                        });
                    }
                    rel_pos.push(if p < sink_len {
                        p
                    } else {
                        p.saturating_sub(evicted).min(seq_k.saturating_sub(1))
                    });
                }
                let qr = rope.forward_with_positions(&q, &rel_pos)?;
                coeus_autograd::permute(&qr, &[0, 2, 1, 3])?
            } else {
                let eff_off = seq_k.saturating_sub(seq_q);
                let qr = rope.forward_with_offset(&q, eff_off)?;
                coeus_autograd::permute(&qr, &[0, 2, 1, 3])?
            }
        } else if let Some(pos) = positions {
            let qr = rope.forward_with_positions(&q, pos)?;
            coeus_autograd::permute(&qr, &[0, 2, 1, 3])?
        } else {
            let qr = rope.forward_with_offset(&q, position_offset)?;
            coeus_autograd::permute(&qr, &[0, 2, 1, 3])?
        };

        let k_var = Var::new(k_ret, false)?;
        let v_var = Var::new(v_ret, false)?;
        let k_rep = repeat_kv_tracked(&k_var, n_rep, self.zeros_rep_t.as_ref())?;
        let v_rep = repeat_kv_tracked(&v_var, n_rep, self.zeros_rep_t.as_ref())?;

        let q_flat = coeus_autograd::reshape(&q_h, [batch * self.n_heads, seq_q, self.d_head])?;
        let k_flat = coeus_autograd::reshape(&k_rep, [batch * self.n_heads, seq_k, self.d_head])?;
        let v_flat = coeus_autograd::reshape(&v_rep, [batch * self.n_heads, seq_k, self.d_head])?;

        // Determine whether an explicit causal mask is required.
        let attn_out = if let Some(tier) = routed_tier {
            let owned_pos;
            let q_pos = if let Some(pos) = positions {
                pos
            } else {
                owned_pos =
                    (position_offset..position_offset.saturating_add(seq_q)).collect::<Vec<_>>();
                &owned_pos
            };
            explicit_head_tiered_attention(
                &q_flat,
                &k_flat,
                &v_flat,
                &eff_scale_tensor,
                batch,
                self.n_heads,
                self.n_kv_heads,
                seq_q,
                seq_k,
                q_pos,
                sink_len,
                evicted,
                tier,
                block_bidir,
                prebuilt_mask,
                &backend,
            )?
        } else if seq_q == 1
            && positions.is_none()
            && block_bidir.is_none()
            && prebuilt_mask.is_none()
            && position_offset.saturating_add(1) >= total_seen
        {
            B::sdp_attention_dispatch(&q_flat, &k_flat, &v_flat, eff_scale, false)?
        } else if positions.is_none()
            && block_bidir.is_none()
            && prebuilt_mask.is_none()
            && position_offset == 0
            && seq_q == seq_k
            && evicted == 0
        {
            B::sdp_attention_dispatch(&q_flat, &k_flat, &v_flat, eff_scale, true)?
        } else {
            let scale_v = Var::new(eff_scale_tensor, false)?;
            let q_scaled = coeus_autograd::mul(&q_flat, &scale_v)?;
            let k_t = coeus_autograd::permute(&k_flat, &[0, 2, 1])?;
            let scores = coeus_autograd::matmul(&q_scaled, &k_t)?;
            let owned_pos;
            let abs_positions = if let Some(pos) = positions {
                pos
            } else {
                owned_pos =
                    (position_offset..position_offset.saturating_add(seq_q)).collect::<Vec<_>>();
                &owned_pos
            };
            let owned_mask;
            let mask_var =
                if let Some(m) = prebuilt_mask.filter(|m| m.tensor.shape() == [1, seq_q, seq_k]) {
                    m
                } else if let Some((prefix_len, block_size)) = block_bidir {
                    owned_mask = build_block_bidirectional_mask_var(
                        abs_positions,
                        seq_k,
                        sink_len,
                        evicted,
                        prefix_len,
                        block_size,
                        &backend,
                    )?;
                    &owned_mask
                } else {
                    owned_mask = build_positions_causal_mask_var(
                        abs_positions,
                        seq_k,
                        sink_len,
                        evicted,
                        &backend,
                    )?;
                    &owned_mask
                };
            let masked = coeus_autograd::add(&scores, mask_var)?;
            let probs = coeus_autograd::softmax(&masked, 2)?;
            coeus_autograd::matmul(&probs, &v_flat)?
        };

        let merged_split =
            coeus_autograd::reshape(&attn_out, [batch, self.n_heads, seq_q, self.d_head])?;
        let merged_perm = coeus_autograd::permute(&merged_split, &[0, 2, 1, 3])?;
        self.project_heads_with_weights(&merged_perm, head_weights, batch, seq_q)
    }

    pub(super) fn project_heads_with_weights(
        &self,
        heads_bshd: &Var<T, B>,
        head_weights: Option<&Var<T, B>>,
        batch: usize,
        seq_q: usize,
    ) -> Result<Var<T, B>, ModuleError<B::Error>> {
        let weighted_opt;
        let to_merge = if let Some(hw) = head_weights {
            weighted_opt = coeus_autograd::mul(heads_bshd, hw)?;
            &weighted_opt
        } else {
            heads_bshd
        };
        let merged = coeus_autograd::reshape(to_merge, [batch, seq_q, self.n_heads * self.d_head])?;
        self.o_proj.forward(&merged)
    }
}
