use super::GroupedQueryAttention;
use super::super::dispatch::reshape_contig_3;
use super::super::kernels::{
    unmasked_gpu_quest_attention, unmasked_paged_attention, unmasked_single_tier_attention,
    unmasked_two_tier_attention,
};
use super::super::kv_cache::KvCache;
use crate::module::ModuleError;
use coeus_autograd::Var;
use coeus_core::{Float, FloatElement};
use coeus_tensor::Tensor;

impl<T: Float + FloatElement + coeus_cpu::RealScalar, B: coeus_ops::BackendOps<T> + Default>
    GroupedQueryAttention<T, B>
{
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(super) fn forward_single_token_decode_block_sparse(
        &self,
        q_h: &Var<T, B>,
        cache: &mut KvCache<T, B>,
        batch: usize,
        n_rep: usize,
        grad_enabled: bool,
        eff_scale_t: &Tensor<T, B>,
        eff_scale_f32: f32,
        top_k_blocks: usize,
        num_sink_blocks: usize,
        num_recent_blocks: usize,
    ) -> Result<Var<T, B>, ModuleError<B::Error>>
    where
        B: coeus_ops::CatOps<T>,
        B::Error: From<coeus_core::BackendError>,
    {
        let backend = B::default();
        let out = {
                        let q_group = coeus_autograd::reshape(
                            &q_h,
                            [batch * self.n_kv_heads, n_rep, self.d_head],
                        )?;
                        let dims = [batch, self.n_heads, self.n_kv_heads, self.d_head];
                        let num_sealed = cache.num_sealed_blocks();
                        if !grad_enabled && (cache.all_sealed_blocks_selected() || num_sealed == 0)
                        {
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
                                        None,
                                        0,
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
                                    let out = unmasked_single_tier_attention(
                                        &q_group.tensor,
                                        &k_flat,
                                        &v_flat,
                                        seq_k,
                                        &eff_scale_t,
                                        eff_scale_f32,
                                        dims,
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
                                        dims,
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
                                            reason: "BlockSparse KvCache is empty or inconsistent"
                                                .to_owned(),
                                        }
                                        .into(),
                                    });
                                }
                            }
                        } else {
                            let pooled_flats = if !grad_enabled {
                                if let (Some(kb), Some(vb)) = (&cache.k, &cache.v) {
                                    let pool_len = kb.shape()[2];
                                    let kb_flat = reshape_contig_3(
                                        kb,
                                        [batch * self.n_kv_heads, pool_len, self.d_head],
                                        &backend,
                                    )?;
                                    let vb_flat = reshape_contig_3(
                                        vb,
                                        [batch * self.n_kv_heads, pool_len, self.d_head],
                                        &backend,
                                    )?;
                                    let tail_flat = if let (Some(tk), Some(tv)) =
                                        (&cache.tail_k, &cache.tail_v)
                                    {
                                        let stride_t = tk.shape()[2];
                                        Some((
                                            reshape_contig_3(
                                                tk,
                                                [batch * self.n_kv_heads, stride_t, self.d_head],
                                                &backend,
                                            )?,
                                            reshape_contig_3(
                                                tv,
                                                [batch * self.n_kv_heads, stride_t, self.d_head],
                                                &backend,
                                            )?,
                                            cache.tail_len,
                                        ))
                                    } else {
                                        None
                                    };
                                    Some((kb_flat, vb_flat, tail_flat))
                                } else {
                                    None
                                }
                            } else {
                                None
                            };

                            // Zero-D2H GPU Quest selection chained directly into paged
                            // (or paged-plus-tail) Flash-Decoding before touching the host.
                            let gpu_quest_out = if let (
                                Some((kb_flat, vb_flat, tail_flat)),
                                Some(k_min),
                                Some(k_max),
                            ) =
                                (&pooled_flats, &cache.summary_k_min, &cache.summary_k_max)
                            {
                                match unmasked_gpu_quest_attention(
                                    &q_group.tensor,
                                    kb_flat,
                                    vb_flat,
                                    k_min,
                                    k_max,
                                    tail_flat.as_ref(),
                                    &mut cache.quest_block_indices,
                                    dims,
                                    num_sealed,
                                    top_k_blocks,
                                    num_sink_blocks,
                                    num_recent_blocks,
                                    eff_scale_f32,
                                    &backend,
                                ) {
                                    Some(res) => Some(res?),
                                    None => None,
                                }
                            } else {
                                None
                            };

                            if let Some(out) = gpu_quest_out {
                                Var::new(out, false)?
                            } else {
                                let (selected, _scores) = cache.select_sparse_blocks(
                                    &q_group.tensor,
                                    batch,
                                    self.n_kv_heads,
                                    n_rep,
                                    self.d_head,
                                    &backend,
                                )?;
                                let paged_out =
                                    if let Some((kb_flat, vb_flat, tail_flat)) = &pooled_flats {
                                        match unmasked_paged_attention(
                                            &q_group.tensor,
                                            kb_flat,
                                            vb_flat,
                                            &selected,
                                            tail_flat.as_ref(),
                                            dims,
                                            eff_scale_f32,
                                            &backend,
                                        ) {
                                            Some(res) => Some(res?),
                                            None => None,
                                        }
                                    } else {
                                        None
                                    };
                                if let Some(out) = paged_out {
                                    Var::new(out, false)?
                                } else {
                                    let (k_sel, v_sel) =
                                        cache.materialize_selected_blocks(&selected)?;
                                    let seq_k = k_sel.shape()[2];
                                    let k_flat = reshape_contig_3(
                                        &k_sel,
                                        [batch * self.n_kv_heads, seq_k, self.d_head],
                                        &backend,
                                    )?;
                                    let v_flat = reshape_contig_3(
                                        &v_sel,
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
                                            dims,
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
                            }
                        }
        };
        Ok(out)
    }
}
