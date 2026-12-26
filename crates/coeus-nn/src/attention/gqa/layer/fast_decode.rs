use super::GroupedQueryAttention;
use super::super::dispatch::reshape_contig_3;
use super::super::kernels::{
    two_segment_online_softmax_attention,
    unmasked_single_tier_attention, unmasked_single_tier_attention_windowed,
    unmasked_two_tier_attention,
};
use super::super::kv_cache::KvCache;
use crate::attention::sparse::{KvCachePolicy, SinkRopeMode};
use crate::module::ModuleError;
use crate::positional::RotaryEmbedding;
use coeus_autograd::Var;
use coeus_core::{Float, FloatElement};
use coeus_tensor::Tensor;

impl<T: Float + FloatElement + coeus_cpu::RealScalar, B: coeus_ops::BackendOps<T> + Default>
    GroupedQueryAttention<T, B>
{
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(super) fn forward_single_token_decode_fast(
        &self,
        q_h: &mut Var<T, B>,
        k_h: &Var<T, B>,
        v_h: &Var<T, B>,
        rope: &RotaryEmbedding<T, B>,
        position_offset: usize,
        cache: &mut KvCache<T, B>,
        head_weights: Option<&Var<T, B>>,
        batch: usize,
        n_rep: usize,
        grad_enabled: bool,
        cache_relative_rope: bool,
        eff_scale_t: &Tensor<T, B>,
        eff_scale_f32: f32,
    ) -> Result<Var<T, B>, ModuleError<B::Error>>
    where
        B: coeus_ops::RotateHalfOps<T> + coeus_ops::CatOps<T>,
        B::Error: From<coeus_core::BackendError>,
    {
        let backend = B::default();
                let expected_pos = cache.total_seen();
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
                        parameter: "position_offset + seq_q vs total_seen",
                        expected: vec![expected_pos.saturating_add(1)],
                        actual: vec![next_len],
                    });
                }
                cache.append_into_tiers(&k_h.tensor, &v_h.tensor)?;

                let attn_out = match cache.policy() {
                    KvCachePolicy::SlidingWindow {
                        window_size,
                        num_sink_tokens,
                        rope_mode: SinkRopeMode::Absolute,
                    } if !grad_enabled => {
                        let q_group = coeus_autograd::reshape(
                            &q_h,
                            [batch * self.n_kv_heads, n_rep, self.d_head],
                        )?;
                        let dims = [batch, self.n_heads, self.n_kv_heads, self.d_head];
                        match (&cache.k, &cache.v, &cache.tail_k, &cache.tail_v) {
                            (Some(hk), Some(hv), Some(tk), Some(tv)) => {
                                let len_h = hk.shape()[2];
                                let stride_t = tk.shape()[2];
                                let len_t = cache.tail_len;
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
                                let out = unmasked_two_tier_attention(
                                    &q_group.tensor,
                                    &k1f,
                                    &v1f,
                                    &k2f,
                                    &v2f,
                                    len_t,
                                    &eff_scale_t,
                                    eff_scale_f32,
                                    dims,
                                    Some(window_size),
                                    num_sink_tokens,
                                    &backend,
                                )?;
                                Var::new(out, false)?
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
                                let out = unmasked_single_tier_attention_windowed(
                                    &q_group.tensor,
                                    &k_flat,
                                    &v_flat,
                                    seq_k,
                                    &eff_scale_t,
                                    eff_scale_f32,
                                    dims,
                                    Some(window_size),
                                    num_sink_tokens,
                                    &backend,
                                )?;
                                Var::new(out, false)?
                            }
                            (None, None, Some(tk), Some(tv)) => {
                                let stride_t = tk.shape()[2];
                                let kv_len = cache.tail_len;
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
                                let out = unmasked_single_tier_attention_windowed(
                                    &q_group.tensor,
                                    &k_flat,
                                    &v_flat,
                                    kv_len,
                                    &eff_scale_t,
                                    eff_scale_f32,
                                    dims,
                                    Some(window_size),
                                    num_sink_tokens,
                                    &backend,
                                )?;
                                Var::new(out, false)?
                            }
                            _ => {
                                return Err(ModuleError::Backend {
                                    module: "GroupedQueryAttention",
                                    source: coeus_core::BackendError::Storage {
                                        operation:
                                            "GroupedQueryAttention::forward_with_rope_and_cache",
                                        reason: "SlidingWindow KvCache is empty or inconsistent"
                                            .to_owned(),
                                    }
                                    .into(),
                                });
                            }
                        }
                    }
                    KvCachePolicy::SlidingWindow { .. } => {
                        let (mut k_ret, v_ret) = cache.materialize()?;
                        let seq_k = k_ret.shape()[2];
                        if cache_relative_rope {
                            let k_var = Var::new(k_ret, false)?;
                            k_ret = rope.forward_heads_first_with_offset(&k_var, 0)?.tensor;
                            *q_h = rope.forward_heads_first_with_offset(q_h, seq_k - 1)?;
                        }
                        let q_group = coeus_autograd::reshape(
                            &q_h,
                            [batch * self.n_kv_heads, n_rep, self.d_head],
                        )?;
                        let k_flat = reshape_contig_3(
                            &k_ret,
                            [batch * self.n_kv_heads, seq_k, self.d_head],
                            &backend,
                        )?;
                        let v_flat = reshape_contig_3(
                            &v_ret,
                            [batch * self.n_kv_heads, seq_k, self.d_head],
                            &backend,
                        )?;
                        if !grad_enabled {
                            let out = unmasked_single_tier_attention(
                                &q_group.tensor,
                                &k_flat,
                                &v_flat,
                                seq_k,
                                &eff_scale_t,
                                eff_scale_f32,
                                [batch, self.n_heads, self.n_kv_heads, self.d_head],
                                &backend,
                            )?;
                            Var::new(out, false)?
                        } else {
                            let scale_t = Var::new(eff_scale_t.clone(), false)?;
                            let q_scaled = coeus_autograd::mul(&q_group, &scale_t)?;
                            let kv = Var::new(k_flat, false)?;
                            let vv = Var::new(v_flat, false)?;
                            let kt = coeus_autograd::permute(&kv, &[0, 2, 1])?;
                            let scores = coeus_autograd::matmul(&q_scaled, &kt)?;
                            let probs = coeus_autograd::softmax(&scores, 2)?;
                            coeus_autograd::matmul(&probs, &vv)?
                        }
                    }
                    KvCachePolicy::BlockSparse {
                        top_k_blocks,
                        num_sink_blocks,
                        num_recent_blocks,
                    } => {
                        self.forward_single_token_decode_block_sparse(
                            q_h,
                            cache,
                            batch,
                            n_rep,
                            grad_enabled,
                            eff_scale_t,
                            eff_scale_f32,
                            top_k_blocks,
                            num_sink_blocks,
                            num_recent_blocks,
                        )?
                    }
                    KvCachePolicy::Full => {
                        let q_group = coeus_autograd::reshape(
                            &q_h,
                            [batch * self.n_kv_heads, n_rep, self.d_head],
                        )?;
                        if !grad_enabled {
                            match (&cache.k, &cache.v, &cache.tail_k, &cache.tail_v) {
                                (Some(hk), Some(hv), Some(tk), Some(tv)) => {
                                    let len_h = hk.shape()[2];
                                    let stride_t = tk.shape()[2];
                                    let len_t = cache.tail_len;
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
                                    let out = unmasked_two_tier_attention(
                                        &q_group.tensor,
                                        &k1f,
                                        &v1f,
                                        &k2f,
                                        &v2f,
                                        len_t,
                                        &eff_scale_t,
                                        eff_scale_f32,
                                        [batch, self.n_heads, self.n_kv_heads, self.d_head],
                                        None,
                                        0,
                                        &backend,
                                    )?;
                                    Var::new(out, false)?
                                }
                                (Some(sk_t), Some(sv_t), None, None) => {
                                    let len_h = sk_t.shape()[2];
                                    let k_flat = reshape_contig_3(
                                        sk_t,
                                        [batch * self.n_kv_heads, len_h, self.d_head],
                                        &backend,
                                    )?;
                                    let v_flat = reshape_contig_3(
                                        sv_t,
                                        [batch * self.n_kv_heads, len_h, self.d_head],
                                        &backend,
                                    )?;
                                    let out = unmasked_single_tier_attention(
                                        &q_group.tensor,
                                        &k_flat,
                                        &v_flat,
                                        len_h,
                                        &eff_scale_t,
                                        eff_scale_f32,
                                        [batch, self.n_heads, self.n_kv_heads, self.d_head],
                                        &backend,
                                    )?;
                                    Var::new(out, false)?
                                }
                                (None, None, Some(tk), Some(tv)) => {
                                    let stride_t = tk.shape()[2];
                                    let kv_len = cache.tail_len;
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
                                    let out = unmasked_single_tier_attention(
                                        &q_group.tensor,
                                        &k_flat,
                                        &v_flat,
                                        kv_len,
                                        &eff_scale_t,
                                        eff_scale_f32,
                                        [batch, self.n_heads, self.n_kv_heads, self.d_head],
                                        &backend,
                                    )?;
                                    Var::new(out, false)?
                                }
                                _ => {
                                    return Err(ModuleError::Backend {
                                        module: "GroupedQueryAttention",
                                        source: coeus_core::BackendError::Storage {
                                            operation:
                                                "GroupedQueryAttention::forward_with_rope_and_cache",
                                            reason: "inconsistent KvCache state after append"
                                                .to_owned(),
                                        }
                                        .into(),
                                    });
                                }
                            }
                        } else {
                            let active_tail = cache.active_tail_tensors();
                            match (
                                &cache.k,
                                &cache.v,
                                active_tail.as_ref().map(|(tk, _)| tk),
                                active_tail.as_ref().map(|(_, tv)| tv),
                            ) {
                                (Some(hk), Some(hv), Some(tk), Some(tv)) => {
                                    let len_h = hk.shape()[2];
                                    let len_t = tk.shape()[2];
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
                                        [batch * self.n_kv_heads, len_t, self.d_head],
                                        &backend,
                                    )?;
                                    let v2f = reshape_contig_3(
                                        tv,
                                        [batch * self.n_kv_heads, len_t, self.d_head],
                                        &backend,
                                    )?;
                                    let scale_t = Var::new(eff_scale_t.clone(), false)?;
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
                                    two_segment_online_softmax_attention(
                                        &s1, &v1v, &s2, &v2v, &backend,
                                    )?
                                }
                                (Some(sk_t), Some(sv_t), None, None)
                                | (None, None, Some(sk_t), Some(sv_t)) => {
                                    let seq_k = cache.seq_len();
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
                                    let scale_t = Var::new(eff_scale_t.clone(), false)?;
                                    let q_scaled = coeus_autograd::mul(&q_group, &scale_t)?;
                                    let kv = Var::new(k_flat, false)?;
                                    let vv = Var::new(v_flat, false)?;
                                    let kt = coeus_autograd::permute(&kv, &[0, 2, 1])?;
                                    let scores = coeus_autograd::matmul(&q_scaled, &kt)?;
                                    let probs = coeus_autograd::softmax(&scores, 2)?;
                                    coeus_autograd::matmul(&probs, &vv)?
                                }
                                _ => {
                                    return Err(ModuleError::Backend {
                                        module: "GroupedQueryAttention",
                                        source: coeus_core::BackendError::Storage {
                                            operation:
                                                "GroupedQueryAttention::forward_with_rope_and_cache",
                                            reason: "inconsistent KvCache state after append"
                                                .to_owned(),
                                        }
                                        .into(),
                                    });
                                }
                            }
                        }
                    }
                };
                let heads =
                    coeus_autograd::reshape(&attn_out, [batch, 1, self.n_heads, self.d_head])?;
                self.project_heads_with_weights(&heads, head_weights, batch, 1)
    }
}
