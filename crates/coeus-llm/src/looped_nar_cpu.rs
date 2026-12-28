//! CPU reference bidirectional intra-block forward pass for [`LoopedCausalLm`],
//! used to verify Metal `BlockDiffusion` parity and host-side tests.

use crate::looped::LoopedCausalLm;
use crate::model::{DecoderBlock, MaybeLoraLinear};
use coeus_core::{Float, FloatElement, NumericElement};
use coeus_nn::{log_length_attention_scale, RotaryEmbedding, SdpAttentionDispatch};

fn rms_norm_rows(x: &[f32], w: &[f32], rows: usize, d: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * d];
    for r in 0..rows {
        let xr = &x[r * d..(r + 1) * d];
        let mut ss = 0.0_f64;
        for &v in xr {
            ss += (v as f64) * (v as f64);
        }
        let inv = 1.0_f32 / ((ss / d.max(1) as f64) as f32 + eps).sqrt();
        for c in 0..d {
            out[r * d + c] = xr[c] * inv * w[c];
        }
    }
    out
}

fn matmul_wt(x: &[f32], w: &[f32], rows: usize, in_d: usize, out_d: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * out_d];
    for r in 0..rows {
        let xr = &x[r * in_d..(r + 1) * in_d];
        for o in 0..out_d {
            let wo = &w[o * in_d..(o + 1) * in_d];
            let mut acc = 0.0_f64;
            for c in 0..in_d {
                acc += (xr[c] as f64) * (wo[c] as f64);
            }
            out[r * out_d + o] = acc as f32;
        }
    }
    out
}

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

fn tensor_f32<T, B>(t: &coeus_tensor::Tensor<T, B>) -> Result<Vec<f32>, String>
where
    T: Float + FloatElement + NumericElement,
    B: coeus_ops::BackendOps<T> + Default,
{
    Ok(t.to_vec()
        .map_err(|e| e.to_string())?
        .into_iter()
        .map(|v| <T as NumericElement>::to_f64(v) as f32)
        .collect())
}

fn apply_rope_neox_rows(
    x: &mut [f32],
    cos_half: &[f32],
    sin_half: &[f32],
    rows: usize,
    n_heads: usize,
    d_head: usize,
    pos_offset: usize,
) {
    let half = d_head / 2;
    for r in 0..rows {
        let cs_base = (pos_offset + r) * half;
        for h in 0..n_heads {
            let base = (r * n_heads + h) * d_head;
            for i in 0..half {
                let c = cos_half[cs_base + i];
                let s = sin_half[cs_base + i];
                let x0 = x[base + i];
                let x1 = x[base + i + half];
                x[base + i] = x0 * c - x1 * s;
                x[base + i + half] = x1 * c + x0 * s;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_block_ref<T, B>(
    h: &mut [f32],
    blk: &DecoderBlock<T, B>,
    cfg: &crate::config::CausalLmConfig,
    cos_half: &[f32],
    sin_half: &[f32],
    prefix_len: usize,
    seq: usize,
    attn_scale_mult: f32,
    shared_kv: Option<&mut Option<(Vec<f32>, Vec<f32>)>>,
) -> Result<(), String>
where
    T: Float + FloatElement + NumericElement + coeus_cpu::RealScalar,
    B: SdpAttentionDispatch<T> + coeus_ops::RotateHalfOps<T> + coeus_ops::CatOps<T> + Default,
{
    let d = cfg.hidden_size;
    let n_q = cfg.num_attention_heads;
    let n_kv = cfg.num_key_value_heads;
    let d_head = cfg.head_dim;
    let eps = cfg.rms_norm_eps as f32;
    let in_norm = tensor_f32(&blk.input_layernorm.weight.tensor)?;
    let normed = rms_norm_rows(h, &in_norm, seq, d, eps);

    let qw = tensor_f32(&blk.self_attn.q_proj.weight.tensor)?;
    let ow = tensor_f32(&blk.self_attn.o_proj.weight.tensor)?;

    let mut q = matmul_wt(&normed, &qw, seq, d, n_q * d_head);
    if cfg.qk_norm {
        if let Some(ref qn) = blk.self_attn.q_norm {
            q = rms_norm_rows(&q, &tensor_f32(&qn.weight.tensor)?, seq * n_q, d_head, eps);
        }
    }
    apply_rope_neox_rows(&mut q, cos_half, sin_half, seq, n_q, d_head, 0);

    let computed_kv: (Vec<f32>, Vec<f32>);
    let (k, v): (&[f32], &[f32]) = match shared_kv {
        Some(slot) if slot.is_some() => {
            let (ref kc, ref vc) = slot.as_ref().expect("checked");
            (kc.as_slice(), vc.as_slice())
        }
        other => {
            let kw = tensor_f32(&blk.self_attn.k_proj.weight.tensor)?;
            let vw = tensor_f32(&blk.self_attn.v_proj.weight.tensor)?;
            let mut k_new = matmul_wt(&normed, &kw, seq, d, n_kv * d_head);
            let v_new = matmul_wt(&normed, &vw, seq, d, n_kv * d_head);
            if cfg.qk_norm {
                if let Some(ref kn) = blk.self_attn.k_norm {
                    k_new = rms_norm_rows(
                        &k_new,
                        &tensor_f32(&kn.weight.tensor)?,
                        seq * n_kv,
                        d_head,
                        eps,
                    );
                }
            }
            apply_rope_neox_rows(&mut k_new, cos_half, sin_half, seq, n_kv, d_head, 0);
            if let Some(slot) = other {
                *slot = Some((k_new, v_new));
                let (ref kc, ref vc) = slot.as_ref().expect("just stored");
                (kc.as_slice(), vc.as_slice())
            } else {
                computed_kv = (k_new, v_new);
                (computed_kv.0.as_slice(), computed_kv.1.as_slice())
            }
        }
    };

    let scale = (1.0_f32 / (d_head as f32).sqrt()) * attn_scale_mult;
    let n_rep = n_q / n_kv;
    let mut attn = vec![0.0_f32; seq * n_q * d_head];
    let mut scores = vec![0.0_f64; seq];
    for qi in 0..seq {
        // Causal inside prefix (`0..prefix_len`), bidirectional inside active block (`prefix_len..seq`).
        let end_pos = if qi < prefix_len { qi + 1 } else { seq };
        let (sink_end, win_start) = match cfg.sliding_window {
            None => (0, 0),
            Some(ws) => {
                let s = cfg.num_sink_tokens.min(end_pos);
                let w = end_pos.saturating_sub(ws).max(s);
                (s, w)
            }
        };
        for qh in 0..n_q {
            let kvh = qh / n_rep;
            let q_base = (qi * n_q + qh) * d_head;
            let mut max_s = f64::NEG_INFINITY;
            let mut count = 0usize;
            for (pos, slot) in scores.iter_mut().enumerate().take(end_pos) {
                if cfg.sliding_window.is_some() && !(pos < sink_end || pos >= win_start) {
                    continue;
                }
                let k_base = (pos * n_kv + kvh) * d_head;
                let mut dot = 0.0_f64;
                for c in 0..d_head {
                    dot += (q[q_base + c] as f64) * (k[k_base + c] as f64);
                }
                let s = dot * (scale as f64);
                *slot = s;
                if s > max_s {
                    max_s = s;
                }
                count += 1;
            }
            if count == 0 {
                continue;
            }
            let mut denom = 0.0_f64;
            for (pos, &score) in scores.iter().enumerate().take(end_pos) {
                if cfg.sliding_window.is_some() && !(pos < sink_end || pos >= win_start) {
                    continue;
                }
                denom += (score - max_s).exp();
            }
            let inv_denom = 1.0_f64 / denom;
            for c in 0..d_head {
                let mut acc = 0.0_f64;
                for pos in 0..end_pos {
                    if cfg.sliding_window.is_some() && !(pos < sink_end || pos >= win_start) {
                        continue;
                    }
                    let w = (scores[pos] - max_s).exp() * inv_denom;
                    acc += w * (v[(pos * n_kv + kvh) * d_head + c] as f64);
                }
                attn[q_base + c] = acc as f32;
            }
        }
    }
    let attn_out = matmul_wt(&attn, &ow, seq, n_q * d_head, d);
    for i in 0..(seq * d) {
        h[i] += attn_out[i];
    }

    let post_norm = tensor_f32(&blk.post_attention_layernorm.weight.tensor)?;
    let ffn_in = rms_norm_rows(h, &post_norm, seq, d, eps);
    let extract = |lin: &MaybeLoraLinear<T, B>| -> Result<Vec<f32>, String> {
        match lin {
            MaybeLoraLinear::Base(b) => tensor_f32(&b.weight.tensor),
            MaybeLoraLinear::Lora(_) => Err("merge LoRA before CPU block-bidirectional ref".into()),
        }
    };
    let inter = cfg.intermediate_size;
    let gw = extract(&blk.mlp.gate_proj)?;
    let uw = extract(&blk.mlp.up_proj)?;
    let dw = extract(&blk.mlp.down_proj)?;
    let gate = matmul_wt(&ffn_in, &gw, seq, d, inter);
    let up = matmul_wt(&ffn_in, &uw, seq, d, inter);
    let act: Vec<f32> = gate
        .iter()
        .zip(up.iter())
        .map(|(&g, &u)| silu(g) * u)
        .collect();
    let ffn_out = matmul_wt(&act, &dw, seq, inter, d);
    for i in 0..(seq * d) {
        h[i] += ffn_out[i];
    }
    Ok(())
}

impl<T, B> LoopedCausalLm<T, B>
where
    T: Float + FloatElement + NumericElement + coeus_cpu::RealScalar + 'static,
    B: SdpAttentionDispatch<T>
        + coeus_ops::RotateHalfOps<T>
        + coeus_ops::CatOps<T>
        + coeus_ops::EmbeddingOps<T>
        + Default
        + 'static,
{
    /// CPU reference forward pass returning `[block_ids.len() * vocab_size]` logits
    /// where `prefix_ids` attend causally and `block_ids` attend bidirectionally over
    /// all `prefix_ids` + `block_ids` (matching Metal `BlockDiffusion` for dense looped models).
    ///
    /// # Errors
    ///
    /// Returns an error if `block_ids` is empty or the model uses unsupported MoH/MoE/LoRA adapters.
    pub fn forward_logits_block_bidirectional(
        &self,
        prefix_ids: &[usize],
        block_ids: &[usize],
    ) -> Result<Vec<f32>, String> {
        if block_ids.is_empty() {
            return Err("block_ids must be non-empty".to_owned());
        }
        if self.config.moh.is_some()
            || self.config.moe.is_some()
            || self.config.mol.enabled
            || self.config.mod_cfg.enabled
            || self.config.use_prelude_injection
            || self.config.base.attention_bias
        {
            return Err(
                "forward_logits_block_bidirectional supports dense looped models without MoH/MoE/MoL/MoD/prelude_injection/attention_bias"
                    .to_owned(),
            );
        }
        for row in &self.loop_adapters {
            for ad in row {
                let has_gate = match ad.prelude_gate {
                    Some(ref g) => tensor_f32(&g.tensor)?
                        .first()
                        .is_some_and(|&v| v.abs() >= 1e-7),
                    None => false,
                };
                let has_lora = match ad.loop_lora {
                    Some((_, ref b)) => tensor_f32(&b.tensor)?.iter().any(|&v| v.abs() >= 1e-7),
                    None => false,
                };
                let has_scale = match ad.norm_bias_scale {
                    Some(ref s) => tensor_f32(&s.tensor)?
                        .iter()
                        .any(|&v| (v - 1.0).abs() >= 1e-6),
                    None => false,
                };
                if has_gate || has_lora || has_scale {
                    return Err(
                        "forward_logits_block_bidirectional does not support non-identity prelude_gate, loop_lora, or norm_bias_scale adapters"
                            .to_owned(),
                    );
                }
            }
        }
        let cfg = &self.config.base;
        let d = cfg.hidden_size;
        let vocab = cfg.vocab_size;
        let prefix_len = prefix_ids.len();
        let block_len = block_ids.len();
        let seq = prefix_len + block_len;
        let embed_w = tensor_f32(&self.embed_tokens.weight.tensor)?;
        let nar_mask_override = match self.nar_mask_embed {
            Some((mid, ref var)) => Some((mid, tensor_f32(&var.tensor)?)),
            None => None,
        };
        let mut h = vec![0.0_f32; seq * d];
        for (pos, &tid) in prefix_ids.iter().chain(block_ids.iter()).enumerate() {
            if tid >= vocab {
                return Err(format!("token id {tid} out of range (vocab={vocab})"));
            }
            if let Some((mid, ref mvec)) = nar_mask_override {
                if tid == mid {
                    h[pos * d..(pos + 1) * d].copy_from_slice(mvec);
                    continue;
                }
            }
            h[pos * d..(pos + 1) * d].copy_from_slice(&embed_w[tid * d..(tid + 1) * d]);
        }
        let rope = RotaryEmbedding::<f32, coeus_core::MoiraiBackend>::with_scaling_capped(
            cfg.max_position_embeddings,
            self.config.rope_table_cap.max(seq),
            cfg.head_dim,
            cfg.rope_theta,
            cfg.rope_scaling,
        )
        .map_err(|e| e.to_string())?;
        let attn_scale = log_length_attention_scale(
            seq,
            self.config.rope_table_cap,
            self.config.log_length_scale_alpha,
        ) as f32;
        let cos_h = rope.cos_half.as_slice();
        let sin_h = rope.sin_half.as_slice();

        for blk in &self.prelude {
            run_block_ref(
                &mut h, blk, cfg, cos_h, sin_h, prefix_len, seq, attn_scale, None,
            )?;
        }
        let mut core_kv_cache: Vec<Option<(Vec<f32>, Vec<f32>)>> =
            if self.config.shared_kv_across_loops {
                vec![None; self.core.len()]
            } else {
                Vec::new()
            };
        for r in 0..self.config.num_loops {
            for (b, blk) in self.core.iter().enumerate() {
                let prev = h.clone();
                let skv = core_kv_cache.get_mut(b);
                run_block_ref(
                    &mut h, blk, cfg, cos_h, sin_h, prefix_len, seq, attn_scale, skv,
                )?;
                let rs = tensor_f32(&self.loop_adapters[r][b].residual_scale.tensor)?
                    .first()
                    .copied()
                    .unwrap_or(1.0);
                if (rs - 1.0).abs() > 1e-6 {
                    for i in 0..h.len() {
                        h[i] = prev[i] + rs * (h[i] - prev[i]);
                    }
                }
            }
        }
        for blk in &self.coda {
            run_block_ref(
                &mut h, blk, cfg, cos_h, sin_h, prefix_len, seq, attn_scale, None,
            )?;
        }
        let fn_w = tensor_f32(&self.norm.weight.tensor)?;
        let block_h = &h[prefix_len * d..seq * d];
        let normed = rms_norm_rows(block_h, &fn_w, block_len, d, cfg.rms_norm_eps as f32);
        let head_w = match self.lm_head {
            Some(ref head) => tensor_f32(&head.weight.tensor)?,
            None => embed_w,
        };
        Ok(matmul_wt(&normed, &head_w, block_len, d, vocab))
    }
}
