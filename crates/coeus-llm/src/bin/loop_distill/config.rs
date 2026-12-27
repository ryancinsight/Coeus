use super::args::LoopDistillArgs;
use crate::DtypeKind;
use coeus_llm::CausalLmConfig;
use coeus_nn::{MixtureOfHeadsConfig, MoeConfig, MoeUpcycleStrategy};

const QUANT_GROUP_SIZE: usize = 64;

pub(crate) fn build_moh_config(
    args: &LoopDistillArgs,
    base_cfg: &CausalLmConfig,
) -> Result<Option<MixtureOfHeadsConfig>, String> {
    if !args.moh_enabled {
        return Ok(None);
    }
    let total_slots = if args.moh_per_head {
        base_cfg.num_attention_heads
    } else {
        base_cfg.num_key_value_heads
    };
    let num_shared = args
        .moh_shared
        .unwrap_or_else(|| (total_slots / 4).max(1).min(total_slots.saturating_sub(1)));
    if num_shared >= total_slots {
        return Err(format!(
            "--moh-shared ({num_shared}) must be < total routable {} ({total_slots})",
            if args.moh_per_head {
                "query heads"
            } else {
                "KV groups"
            }
        ));
    }
    let routed_slots = total_slots - num_shared;
    let top_k = args.moh_top_k.unwrap_or_else(|| (routed_slots / 2).max(1));
    let mut cfg = if args.moh_per_head {
        MixtureOfHeadsConfig::per_query_head(base_cfg.num_attention_heads, num_shared, top_k)
    } else {
        MixtureOfHeadsConfig::kv_grouped(base_cfg.num_key_value_heads, num_shared, top_k)
    };
    if args.moh_rezero {
        cfg.routed_weight_scale = 0.0;
    }
    if let Some(win) = args.moh_routed_window {
        cfg.routed_window_size = Some(win);
        cfg.routed_sink_tokens = 4;
    }
    if let Some(h) = args.router_mlp_hidden {
        cfg.router.mlp_hidden = Some(h);
        cfg.router.use_bias = true;
    } else if args.moe_upcycle == MoeUpcycleStrategy::ClusteredSplit {
        cfg.router.use_bias = true;
    }
    cfg.validate(base_cfg.num_attention_heads, base_cfg.num_key_value_heads)?;
    Ok(Some(cfg))
}

pub(crate) fn build_moe_config(
    args: &LoopDistillArgs,
    base_cfg: &CausalLmConfig,
) -> Result<Option<MoeConfig>, String> {
    if !args.moe_enabled {
        return Ok(None);
    }
    let num_routed = args.moe_experts.unwrap_or(4);
    let top_k = args.moe_top_k.unwrap_or(1);
    let num_shared = args.moe_shared.unwrap_or(1);
    let quant_align = matches!(args.dtype, DtypeKind::Q4 | DtypeKind::Q8);

    let default_half = if quant_align {
        let half = (base_cfg.intermediate_size / 2).max(QUANT_GROUP_SIZE);
        (half / QUANT_GROUP_SIZE).max(1) * QUANT_GROUP_SIZE
    } else {
        (base_cfg.intermediate_size / 2).max(16)
    };
    let expert_inter = args.moe_inter.unwrap_or(default_half);
    let shared_inter = if num_shared == 0 {
        0
    } else if args.moe_upcycle == MoeUpcycleStrategy::ReZeroShared {
        base_cfg.intermediate_size
    } else {
        args.moe_inter.unwrap_or(default_half)
    };
    if quant_align {
        if !expert_inter.is_multiple_of(QUANT_GROUP_SIZE) {
            return Err(format!(
                "--moe-inter ({expert_inter}) must be a multiple of {QUANT_GROUP_SIZE} when using --dtype q4/q8"
            ));
        }
        if num_shared > 0 && !shared_inter.is_multiple_of(QUANT_GROUP_SIZE) {
            return Err(format!(
                "MoE shared intermediate size ({shared_inter}) must be a multiple of {QUANT_GROUP_SIZE} when using --dtype q4/q8"
            ));
        }
    }
    let mut cfg = MoeConfig::with_shared_expert(num_routed, top_k, shared_inter, expert_inter);
    cfg.num_shared_experts = num_shared;
    if args.moe_upcycle == MoeUpcycleStrategy::ReZeroShared {
        cfg.routed_scale_init = 0.0;
    }
    if let Some(h) = args.router_mlp_hidden {
        cfg.router.mlp_hidden = Some(h);
        cfg.router.use_bias = true;
    } else if args.moe_upcycle == MoeUpcycleStrategy::ClusteredSplit {
        cfg.router.use_bias = true;
    }
    cfg.validate()?;
    Ok(Some(cfg))
}
