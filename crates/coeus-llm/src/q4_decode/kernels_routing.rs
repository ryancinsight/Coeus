use super::kernels::{execute_quantized_swiglu_into, StepLayouts};
use super::weights::{MetalMoeFfn, MetalMohGate};
use super::workspace::{hephaestus_core_err, Q4StepScratch};
use super::QuantKernel;
use coeus_metal::fused_q4::{
    AddOp, ElementwiseOps, HephaestusError, MetalBuffer, MetalDevice, MetalElementwiseOps,
    MetalSparseRouterMlpOps, MetalSparseRouterOps, SparseRouterMlpOps, SparseRouterOps,
    StridedView,
};
use eunomia::F16;

/// Encode fused on-device MoH head-weight gating (`[m, n_heads]`, `F16`) into
/// `out_head_weights` inside an active `dev.with_batch` closure (zero host sync).
pub(crate) fn encode_moh_router_into(
    dev: &MetalDevice,
    moh: &MetalMohGate,
    normed_buf: &MetalBuffer<F16>,
    out_head_weights: &MetalBuffer<F16>,
    rows: usize,
    hidden: usize,
) -> Result<(), HephaestusError> {
    if let Some(mlp_cfg) = moh.router.router_mlp_cfg(rows, hidden, moh.routed_scale) {
        MetalSparseRouterMlpOps::default().moh_router_mlp_weights_into(
            dev,
            normed_buf,
            &moh.router.pre_norm_buf,
            &moh.router.mlp_w1,
            &moh.router.mlp_b1,
            &moh.router.gate_w,
            &moh.router.gate_b,
            &moh.router.load_balance_bias,
            out_head_weights,
            mlp_cfg,
            moh.moh_expand_cfg(),
        )
    } else {
        MetalSparseRouterOps::default().moh_router_weights_into(
            dev,
            normed_buf,
            &moh.router.pre_norm_buf,
            &moh.router.gate_w,
            &moh.router.load_balance_bias,
            out_head_weights,
            moh.router.router_cfg(rows, hidden, moh.routed_scale),
            moh.moh_expand_cfg(),
        )
    }
}

/// Shared MoE top-K router dispatch (auto-selects bottleneck MLP vs linear kernel).
pub(crate) fn encode_moe_router_into(
    dev: &MetalDevice,
    moe: &MetalMoeFfn,
    normed_buf: &MetalBuffer<F16>,
    moe_indices: &MetalBuffer<u32>,
    moe_weights: &MetalBuffer<f32>,
    rows: usize,
    hidden: usize,
) -> Result<(), HephaestusError> {
    if let Some(mlp_cfg) = moe.router.router_mlp_cfg(rows, hidden, moe.routed_scale) {
        MetalSparseRouterMlpOps::default().sparse_router_mlp_topk_into(
            dev,
            normed_buf,
            &moe.router.pre_norm_buf,
            &moe.router.mlp_w1,
            &moe.router.mlp_b1,
            &moe.router.gate_w,
            &moe.router.gate_b,
            &moe.router.load_balance_bias,
            moe_indices,
            moe_weights,
            mlp_cfg,
        )
    } else {
        MetalSparseRouterOps::default().sparse_router_topk_into(
            dev,
            normed_buf,
            &moe.router.pre_norm_buf,
            &moe.router.gate_w,
            &moe.router.load_balance_bias,
            moe_indices,
            moe_weights,
            moe.router.router_cfg(rows, hidden, moe.routed_scale),
        )
    }
}

/// Encode sparse top-K quantized MoE FFN (`shared_experts + indexed top_k routed_experts`)
/// inside an active `dev.with_batch` closure with **zero host synchronization**.
///
/// Only the top-K selected routed experts' quantized weight slabs are read from GPU memory.
/// Leaves the combined `[m, d]` delta in `scratch.proj_buf`.
pub(crate) fn encode_moe_ffn_sparse_into<K: QuantKernel>(
    dev: &MetalDevice,
    moe: &MetalMoeFfn,
    scratch: &Q4StepScratch,
    l: &StepLayouts,
) -> Result<(), HephaestusError> {
    let mut has_shared = false;
    if !moe.shared_experts.is_empty() {
        for se in &moe.shared_experts {
            let mlp_buf = scratch.mlp_buf_for(se.inter)?;
            if !has_shared {
                execute_quantized_swiglu_into::<K>(
                    dev,
                    se,
                    &scratch.normed_buf,
                    mlp_buf,
                    &scratch.proj_buf,
                    l.m,
                    l.d,
                )?;
            } else {
                let moe_tmp = scratch
                    .moe_tmp_buf
                    .as_ref()
                    .ok_or_else(|| hephaestus_core_err("missing moe_tmp_buf for quantized MoE"))?;
                execute_quantized_swiglu_into::<K>(
                    dev,
                    se,
                    &scratch.normed_buf,
                    mlp_buf,
                    moe_tmp,
                    l.m,
                    l.d,
                )?;
                MetalElementwiseOps::default().binary_update_inplace_into::<AddOp, 2>(
                    dev,
                    StridedView::new(&scratch.proj_buf, &l.md_2d),
                    StridedView::new(moe_tmp, &l.md_2d),
                )?;
            }
            has_shared = true;
        }
    }

    let mut wrote_out = has_shared;
    if let Some(ref packed) = moe.routed_experts {
        let top_k = moe.router.config.top_k;
        if top_k > 0 {
            let (moe_indices, moe_weights, moe_mlp) =
                scratch.moe_buffers_for(top_k, packed.inter)?;

            encode_moe_router_into(
                dev,
                moe,
                &scratch.normed_buf,
                moe_indices,
                moe_weights,
                l.m,
                l.d,
            )?;
            K::moe_gate_up_swiglu_indexed_into(
                dev,
                &scratch.normed_buf,
                moe_indices,
                &packed.gate_q,
                &packed.gate_sb,
                &packed.up_q,
                &packed.up_sb,
                moe_mlp,
                l.m,
                packed.num_experts,
                top_k,
                packed.inter,
                l.d,
            )?;
            K::moe_down_reduce_indexed_into(
                dev,
                moe_mlp,
                moe_indices,
                moe_weights,
                &packed.down_q,
                &packed.down_sb,
                &scratch.proj_buf,
                l.m,
                packed.num_experts,
                top_k,
                l.d,
                packed.inter,
                has_shared,
            )?;
            wrote_out = true;
        }
    }
    if !wrote_out {
        return Err(hephaestus_core_err(
            "quantized MoE layer produced no output (no shared experts and top_k == 0)",
        ));
    }
    Ok(())
}
