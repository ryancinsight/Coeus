use super::kernels::{execute_quantized_swiglu_into, StepLayouts};
use super::weights::{HostRouterRaw, MetalMoeFfn, MetalMohGate};
use super::workspace::Q4StepScratch;
use super::QuantKernel;
use coeus_metal::fused_q4::{
    AddOp, ComputeDevice, ElementwiseOps, MetalDevice, MetalElementwiseOps, MulOp, StridedView,
};
use coeus_nn::{select_top_k_slots_host, RouterScoreKind};
use eunomia::F16;

/// Evaluate stabilized router affinities + top-K slots on `[m, d]` host activations
/// reusing [`select_top_k_slots_host`] from `coeus-nn::routing`.
pub(crate) fn eval_router_host(
    router: &HostRouterRaw,
    x_f32: &[f32],
    m: usize,
    d: usize,
) -> (Vec<Vec<usize>>, Vec<Vec<f64>>) {
    let num_slots = router.config.num_slots;
    let mut probs = vec![0.0_f64; m * num_slots];
    let mut normed_row = vec![0.0_f64; d];
    let mut logits_row = vec![0.0_f64; num_slots];

    for t in 0..m {
        let src = &x_f32[t * d..(t + 1) * d];
        if let Some(ref nw) = router.pre_norm {
            let mut sum_sq = 0.0_f64;
            for &v in src {
                let vf = f64::from(v);
                sum_sq += vf * vf;
            }
            let inv_rms = 1.0 / (sum_sq / (d as f64) + router.config.norm_eps).sqrt();
            for c in 0..d {
                normed_row[c] = f64::from(src[c]) * inv_rms * f64::from(nw[c]);
            }
        } else {
            for c in 0..d {
                normed_row[c] = f64::from(src[c]);
            }
        }

        let mut max_l = f64::NEG_INFINITY;
        for (s, logit_slot) in logits_row.iter_mut().enumerate().take(num_slots) {
            let w_row = &router.gate_w[s * d..(s + 1) * d];
            let mut acc = 0.0_f64;
            for c in 0..d {
                acc += normed_row[c] * f64::from(w_row[c]);
            }
            if let Some(cap) = router.config.logit_softcap {
                acc = cap * (acc / cap).tanh();
            }
            *logit_slot = acc;
            if acc > max_l {
                max_l = acc;
            }
        }

        match router.config.score_kind {
            RouterScoreKind::Softmax => {
                let mut sum_e = 0.0_f64;
                for logit_slot in logits_row.iter_mut().take(num_slots) {
                    let e = (*logit_slot - max_l).exp();
                    *logit_slot = e;
                    sum_e += e;
                }
                let inv = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
                for s in 0..num_slots {
                    probs[t * num_slots + s] = logits_row[s] * inv;
                }
            }
            RouterScoreKind::Sigmoid => {
                for s in 0..num_slots {
                    probs[t * num_slots + s] = 1.0 / (1.0 + (-logits_row[s]).exp());
                }
            }
        }
    }

    let (slots, weights, _, _, _) = select_top_k_slots_host(
        &probs,
        &router.load_balance_bias,
        m,
        num_slots,
        router.config.top_k,
        router.config.norm_topk_prob,
    );
    (slots, weights)
}

/// Evaluate MoH per-head `F16` weights `[m * n_heads]` on host from normed hidden states.
pub(crate) fn eval_moh_weights_f16(
    moh: &MetalMohGate,
    x_f32: &[f32],
    m: usize,
    d: usize,
) -> Vec<F16> {
    let (active_slots, active_weights) = eval_router_host(&moh.router, x_f32, m, d);
    let n_heads = moh.n_heads;
    let n_kv = moh.n_kv_heads;
    let n_rep = n_heads / n_kv;
    let shared_slots = moh.config.num_shared_heads;
    let s_val = F16::from_f32(moh.config.shared_weight_scale as f32);
    let r_scale = f64::from(moh.routed_scale);
    let mut out = vec![F16::from_f32(0.0); m * n_heads];

    for t in 0..m {
        let base = t * n_heads;
        if moh.config.route_by_kv_group {
            for g in 0..shared_slots {
                for r in 0..n_rep {
                    out[base + g * n_rep + r] = s_val;
                }
            }
            for (&slot, &wt) in active_slots[t].iter().zip(active_weights[t].iter()) {
                let g = shared_slots + slot;
                let w_f16 = F16::from_f32((wt * r_scale) as f32);
                for r in 0..n_rep {
                    out[base + g * n_rep + r] = w_f16;
                }
            }
        } else {
            for h in 0..shared_slots {
                out[base + h] = s_val;
            }
            for (&slot, &wt) in active_slots[t].iter().zip(active_weights[t].iter()) {
                out[base + shared_slots + slot] = F16::from_f32((wt * r_scale) as f32);
            }
        }
    }
    out
}

/// Execute sparse top-K quantized MoE FFN (`shared_experts + active top_k routed_experts`),
/// writing the combined `[m, d]` delta into `scratch.proj_buf`.
///
/// Only active routed experts' quantized weights are read from memory!
/// For `m == 1` (single-token decode), all shared + active routed experts execute
/// inside a single fused Metal command buffer with zero intermediate host roundtrips.
#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_moe_ffn_sparse<K: QuantKernel>(
    device: &MetalDevice,
    moe: &MetalMoeFfn,
    scratch: &Q4StepScratch,
    l: &StepLayouts,
) -> Result<(), String> {
    let mut normed_f16 = vec![F16::from_f32(0.0); l.m * l.d];
    device
        .download(&scratch.normed_buf, &mut normed_f16)
        .map_err(|e| e.to_string())?;
    let mut normed_f32 = vec![0.0_f32; l.m * l.d];
    F16::widen_slice(&normed_f16, &mut normed_f32);

    let (active_slots, active_weights) = eval_router_host(&moe.router, &normed_f32, l.m, l.d);
    let moe_acc = scratch
        .moe_acc_buf
        .as_ref()
        .ok_or_else(|| "missing moe_acc_buf for quantized MoE".to_owned())?;
    let moe_tmp = scratch
        .moe_tmp_buf
        .as_ref()
        .ok_or_else(|| "missing moe_tmp_buf for quantized MoE".to_owned())?;
    let r_scale = f64::from(moe.routed_scale);

    // Fast path for single-token decode (`m == 1`): accumulate shared + active top-K
    // routed experts directly into `scratch.proj_buf` in ONE Metal command buffer!
    if l.m == 1 {
        let mut has_any = false;
        let run_routed = r_scale.abs() > 1e-12 && !active_slots[0].is_empty();
        if moe.shared_experts.is_empty() && !run_routed {
            let zeros = vec![F16::from_f32(0.0); l.d];
            return device
                .write_buffer(&scratch.proj_buf, &zeros)
                .map_err(|e| e.to_string());
        }
        return device
            .with_batch(|dev| {
                for se in &moe.shared_experts {
                    let dst = if !has_any { &scratch.proj_buf } else { moe_tmp };
                    let mlp_buf = scratch.mlp_buf_for(se.inter)?;
                    execute_quantized_swiglu_into::<K>(
                        dev,
                        se,
                        &scratch.normed_buf,
                        mlp_buf,
                        dst,
                        1,
                        l.d,
                    )?;
                    if has_any {
                        MetalElementwiseOps::default().binary_update_inplace_into::<AddOp, 2>(
                            dev,
                            StridedView::new(&scratch.proj_buf, &l.md_2d),
                            StridedView::new(moe_tmp, &l.md_2d),
                        )?;
                    }
                    has_any = true;
                }
                if run_routed {
                    for (&slot, &wt) in active_slots[0].iter().zip(active_weights[0].iter()) {
                        let coeff = F16::from_f32((wt * r_scale) as f32);
                        let exp = &moe.routed_experts[slot];
                        let mlp_buf = scratch.mlp_buf_for(exp.inter)?;
                        execute_quantized_swiglu_into::<K>(
                            dev,
                            exp,
                            &scratch.normed_buf,
                            mlp_buf,
                            moe_tmp,
                            1,
                            l.d,
                        )?;
                        if !has_any {
                            MetalElementwiseOps::default().scalar_into::<MulOp, 2>(
                                dev,
                                StridedView::new(moe_tmp, &l.md_2d),
                                coeff,
                                StridedView::new(&scratch.proj_buf, &l.md_2d),
                            )?;
                            has_any = true;
                        } else {
                            MetalElementwiseOps::default().scalar_into::<MulOp, 2>(
                                dev,
                                StridedView::new(moe_tmp, &l.md_2d),
                                coeff,
                                StridedView::new(moe_acc, &l.md_2d),
                            )?;
                            MetalElementwiseOps::default().binary_update_inplace_into::<AddOp, 2>(
                                dev,
                                StridedView::new(&scratch.proj_buf, &l.md_2d),
                                StridedView::new(moe_acc, &l.md_2d),
                            )?;
                        }
                    }
                }
                Ok(())
            })
            .map_err(|e| e.to_string());
    }

    // General multi-token path (`m > 1`): dispatch only union of active routed experts.
    let mut active_expert_ids: Vec<usize> = Vec::new();
    for slots in &active_slots {
        for &e in slots {
            if !active_expert_ids.contains(&e) {
                active_expert_ids.push(e);
            }
        }
    }

    let mut combined_f64 = vec![0.0_f64; l.m * l.d];
    let mut tmp_f16 = vec![F16::from_f32(0.0); l.m * l.d];
    let mut tmp_f32 = vec![0.0_f32; l.m * l.d];

    if !moe.shared_experts.is_empty() {
        device
            .with_batch(|dev| {
                for (si, se) in moe.shared_experts.iter().enumerate() {
                    let dst = if si == 0 { moe_acc } else { moe_tmp };
                    let mlp_buf = scratch.mlp_buf_for(se.inter)?;
                    execute_quantized_swiglu_into::<K>(
                        dev,
                        se,
                        &scratch.normed_buf,
                        mlp_buf,
                        dst,
                        l.m,
                        l.d,
                    )?;
                    if si > 0 {
                        MetalElementwiseOps::default().binary_update_inplace_into::<AddOp, 2>(
                            dev,
                            StridedView::new(moe_acc, &l.md_2d),
                            StridedView::new(moe_tmp, &l.md_2d),
                        )?;
                    }
                }
                Ok(())
            })
            .map_err(|e| e.to_string())?;
        device
            .download(moe_acc, &mut tmp_f16)
            .map_err(|e| e.to_string())?;
        F16::widen_slice(&tmp_f16, &mut tmp_f32);
        for (dst, &v) in combined_f64.iter_mut().zip(tmp_f32.iter()) {
            *dst += f64::from(v);
        }
    }

    if r_scale.abs() > 1e-12 {
        for e in active_expert_ids {
            device
                .with_batch(|dev| {
                    let exp = &moe.routed_experts[e];
                    let mlp_buf = scratch.mlp_buf_for(exp.inter)?;
                    execute_quantized_swiglu_into::<K>(
                        dev,
                        exp,
                        &scratch.normed_buf,
                        mlp_buf,
                        moe_tmp,
                        l.m,
                        l.d,
                    )
                })
                .map_err(|err| err.to_string())?;
            device
                .download(moe_tmp, &mut tmp_f16)
                .map_err(|err| err.to_string())?;
            F16::widen_slice(&tmp_f16, &mut tmp_f32);
            for t in 0..l.m {
                for (&slot, &wt) in active_slots[t].iter().zip(active_weights[t].iter()) {
                    if slot == e {
                        let coeff = wt * r_scale;
                        let off = t * l.d;
                        for c in 0..l.d {
                            combined_f64[off + c] += coeff * f64::from(tmp_f32[off + c]);
                        }
                    }
                }
            }
        }
    }

    let out_f16: Vec<F16> = combined_f64
        .into_iter()
        .map(|v| F16::from_f32(v as f32))
        .collect();
    device
        .write_buffer(&scratch.proj_buf, &out_f16)
        .map_err(|e| e.to_string())
}
