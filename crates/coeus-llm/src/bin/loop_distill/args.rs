use crate::{
    parse_device_value, parse_dtype_value, parse_f64_with, parse_pos_usize, parse_template_value,
    set_once, split_flag, take_flag_value, DeviceKind, DtypeKind,
};
use coeus_llm::{CausalLmConfig, ChatTemplate, LoopInitStrategy};
use coeus_nn::{MixtureOfHeadsConfig, MoeConfig, MoeUpcycleStrategy};
use std::path::PathBuf;

pub(crate) const LOOP_DISTILL_USAGE: &str = "loop-distill [--model-dir <dir> | --scratch] [--device cpu|metal] [--dtype f32|q4|q8] [--batch-size <1..=8>] [--prelude 2] [--core-blocks 4] [--loops 6] [--coda 2] [--init strided|average|middle] [--shared-kv | --no-shared-kv] [--no-mol] [--lora-rank 8] [--mol-target 3.5] [--mol-exit-threshold 0.85] [--mod-capacity 0.5] [--moh] [--moh-shared <n>] [--moh-top-k <k>] [--moh-per-head] [--moh-rezero] [--moe] [--moe-experts <n>] [--moe-top-k <k>] [--moe-shared <n>] [--moe-inter <d>] [--moe-upcycle rezero|split] [--replay <jsonl>] [--distill-steps 24] [--adapter-warmup-steps 0] [--kd-weight 0.5] [--hidden-weight 0.5] [--grpo-steps 4] [--group-size 2] [--lr 3e-4] [--eval-answers] [--prompt <text>] [--max-new-tokens 256] [--template chatml|plain|llama3]";

const QUANT_GROUP_SIZE: usize = 64;

#[derive(Debug, Clone)]
pub(crate) struct LoopDistillArgs {
    pub(crate) model_dir: Option<PathBuf>,
    pub(crate) replay: Option<PathBuf>,
    pub(crate) scratch: bool,
    pub(crate) device: DeviceKind,
    pub(crate) dtype: DtypeKind,
    pub(crate) batch_size: usize,
    pub(crate) prelude: usize,
    pub(crate) core_blocks: usize,
    pub(crate) loops: usize,
    pub(crate) coda: usize,
    pub(crate) init: LoopInitStrategy,
    pub(crate) shared_kv: bool,
    pub(crate) mol_enabled: bool,
    pub(crate) lora_rank: usize,
    pub(crate) mol_target: f64,
    pub(crate) mol_exit_threshold: f64,
    pub(crate) mod_capacity: f64,
    pub(crate) moh_enabled: bool,
    pub(crate) moh_shared: Option<usize>,
    pub(crate) moh_top_k: Option<usize>,
    pub(crate) moh_per_head: bool,
    pub(crate) moh_rezero: bool,
    pub(crate) moe_enabled: bool,
    pub(crate) moe_experts: Option<usize>,
    pub(crate) moe_top_k: Option<usize>,
    pub(crate) moe_shared: Option<usize>,
    pub(crate) moe_inter: Option<usize>,
    pub(crate) moe_upcycle: MoeUpcycleStrategy,
    pub(crate) distill_steps: usize,
    pub(crate) adapter_warmup_steps: usize,
    pub(crate) kd_weight: Option<f64>,
    pub(crate) hidden_weight: Option<f64>,
    pub(crate) grpo_steps: usize,
    pub(crate) group_size: usize,
    pub(crate) lr: f64,
    pub(crate) eval_answers: bool,
    pub(crate) prompt: String,
    pub(crate) max_new_tokens: Option<usize>,
    pub(crate) template: Option<ChatTemplate>,
}

fn parse_loop_init_value(val: &str) -> Result<LoopInitStrategy, String> {
    match val {
        "strided" | "strided_first" => Ok(LoopInitStrategy::StridedFirst),
        "average" | "layer_average" => Ok(LoopInitStrategy::LayerAverage),
        "middle" | "middle_slice" => Ok(LoopInitStrategy::MiddleSlice),
        other => Err(format!(
            "unsupported --init value '{other}' (expected 'strided', 'average', or 'middle')"
        )),
    }
}

fn parse_moe_upcycle_value(val: &str) -> Result<MoeUpcycleStrategy, String> {
    match val {
        "rezero" | "rezero_shared" => Ok(MoeUpcycleStrategy::ReZeroShared),
        "split" | "split_width" => Ok(MoeUpcycleStrategy::SplitWidth),
        other => Err(format!(
            "unsupported --moe-upcycle value '{other}' (expected 'rezero' or 'split')"
        )),
    }
}

fn parse_usize_flag(raw: &str, flag: &str) -> Result<usize, String> {
    raw.parse::<usize>()
        .map_err(|_| format!("invalid usize for {flag}: '{raw}'"))
}

fn reject_inline_value(inline: Option<&str>, flag: &str) -> Result<(), String> {
    if inline.is_some() {
        Err(format!("{flag} does not take a value"))
    } else {
        Ok(())
    }
}

#[allow(clippy::too_many_lines)]
pub(crate) fn parse_loop_distill_args(args: &[String]) -> Result<Option<LoopDistillArgs>, String> {
    let mut model_dir = None;
    let mut replay = None;
    let mut scratch = false;
    let mut device = None;
    let mut dtype = None;
    let mut batch_size = None;
    let mut prelude = None;
    let mut core_blocks = None;
    let mut loops = None;
    let mut coda = None;
    let mut init = None;
    let mut shared_kv = true;
    let mut mol_enabled = true;
    let mut lora_rank = None;
    let mut mol_target = None;
    let mut mol_exit_threshold = None;
    let mut mod_capacity = None;
    let mut moh_enabled = false;
    let mut moh_shared = None;
    let mut moh_top_k = None;
    let mut moh_per_head = false;
    let mut moh_rezero = false;
    let mut moe_enabled = false;
    let mut moe_experts = None;
    let mut moe_top_k = None;
    let mut moe_shared = None;
    let mut moe_inter = None;
    let mut moe_upcycle = None;
    let mut distill_steps = None;
    let mut adapter_warmup_steps = None;
    let mut kd_weight = None;
    let mut hidden_weight = None;
    let mut grpo_steps = None;
    let mut group_size = None;
    let mut lr = None;
    let mut eval_answers = false;
    let mut prompt = None;
    let mut max_new_tokens = None;
    let mut template = None;

    let mut i = 0;
    while i < args.len() {
        let (flag, inline) = split_flag(args[i].as_str());
        match flag {
            "--help" | "-h" => return Ok(None),
            "--model-dir" => {
                set_once(
                    &mut model_dir,
                    PathBuf::from(take_flag_value(args, &mut i, flag, inline)?),
                    flag,
                )?;
            }
            "--replay" => {
                set_once(
                    &mut replay,
                    PathBuf::from(take_flag_value(args, &mut i, flag, inline)?),
                    flag,
                )?;
            }
            "--init" => {
                set_once(
                    &mut init,
                    parse_loop_init_value(take_flag_value(args, &mut i, flag, inline)?)?,
                    flag,
                )?;
            }
            "--scratch" => {
                reject_inline_value(inline, flag)?;
                scratch = true;
                i += 1;
            }
            "--shared-kv" => {
                reject_inline_value(inline, flag)?;
                shared_kv = true;
                i += 1;
            }
            "--no-shared-kv" => {
                reject_inline_value(inline, flag)?;
                shared_kv = false;
                i += 1;
            }
            "--no-mol" => {
                reject_inline_value(inline, flag)?;
                mol_enabled = false;
                i += 1;
            }
            "--eval-answers" => {
                reject_inline_value(inline, flag)?;
                eval_answers = true;
                i += 1;
            }
            "--device" => {
                set_once(
                    &mut device,
                    parse_device_value(take_flag_value(args, &mut i, flag, inline)?)?,
                    flag,
                )?;
            }
            "--dtype" => {
                let d = parse_dtype_value(take_flag_value(args, &mut i, flag, inline)?)?;
                if matches!(d, DtypeKind::F16) {
                    return Err("loop-distill supports --dtype f32, q4, or q8 (not f16)".to_owned());
                }
                set_once(&mut dtype, d, flag)?;
            }
            "--batch-size" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                let v = parse_pos_usize(raw, flag)?;
                if v > 8 {
                    return Err(format!("--batch-size must be in 1..=8, got {v}"));
                }
                set_once(&mut batch_size, v, flag)?;
            }
            "--prelude" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(&mut prelude, parse_usize_flag(raw, flag)?, flag)?;
            }
            "--core-blocks" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(&mut core_blocks, parse_pos_usize(raw, flag)?, flag)?;
            }
            "--loops" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(&mut loops, parse_pos_usize(raw, flag)?, flag)?;
            }
            "--coda" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(&mut coda, parse_usize_flag(raw, flag)?, flag)?;
            }
            "--lora-rank" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(&mut lora_rank, parse_usize_flag(raw, flag)?, flag)?;
            }
            "--mol-target" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(
                    &mut mol_target,
                    parse_f64_with(raw, flag, ">= 0", |v| v >= 0.0)?,
                    flag,
                )?;
            }
            "--mol-exit-threshold" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(
                    &mut mol_exit_threshold,
                    parse_f64_with(raw, flag, ">= 0", |v| v >= 0.0)?,
                    flag,
                )?;
            }
            "--mod-capacity" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(
                    &mut mod_capacity,
                    parse_f64_with(raw, flag, ">= 0", |v| v >= 0.0)?,
                    flag,
                )?;
            }
            "--moh" => {
                reject_inline_value(inline, flag)?;
                moh_enabled = true;
                i += 1;
            }
            "--moh-shared" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                moh_enabled = true;
                set_once(&mut moh_shared, parse_usize_flag(raw, flag)?, flag)?;
            }
            "--moh-top-k" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                moh_enabled = true;
                set_once(&mut moh_top_k, parse_pos_usize(raw, flag)?, flag)?;
            }
            "--moh-per-head" => {
                reject_inline_value(inline, flag)?;
                moh_enabled = true;
                moh_per_head = true;
                i += 1;
            }
            "--moh-rezero" => {
                reject_inline_value(inline, flag)?;
                moh_enabled = true;
                moh_rezero = true;
                i += 1;
            }
            "--moe" => {
                reject_inline_value(inline, flag)?;
                moe_enabled = true;
                i += 1;
            }
            "--moe-experts" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                moe_enabled = true;
                set_once(&mut moe_experts, parse_pos_usize(raw, flag)?, flag)?;
            }
            "--moe-top-k" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                moe_enabled = true;
                set_once(&mut moe_top_k, parse_pos_usize(raw, flag)?, flag)?;
            }
            "--moe-shared" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                moe_enabled = true;
                set_once(&mut moe_shared, parse_usize_flag(raw, flag)?, flag)?;
            }
            "--moe-inter" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                moe_enabled = true;
                set_once(&mut moe_inter, parse_pos_usize(raw, flag)?, flag)?;
            }
            "--moe-upcycle" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                moe_enabled = true;
                set_once(&mut moe_upcycle, parse_moe_upcycle_value(raw)?, flag)?;
            }
            "--distill-steps" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(&mut distill_steps, parse_usize_flag(raw, flag)?, flag)?;
            }
            "--adapter-warmup-steps" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(
                    &mut adapter_warmup_steps,
                    parse_usize_flag(raw, flag)?,
                    flag,
                )?;
            }
            "--kd-weight" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(
                    &mut kd_weight,
                    parse_f64_with(raw, flag, ">= 0", |v| v >= 0.0)?,
                    flag,
                )?;
            }
            "--hidden-weight" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(
                    &mut hidden_weight,
                    parse_f64_with(raw, flag, ">= 0", |v| v >= 0.0)?,
                    flag,
                )?;
            }
            "--grpo-steps" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(&mut grpo_steps, parse_usize_flag(raw, flag)?, flag)?;
            }
            "--group-size" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(&mut group_size, parse_pos_usize(raw, flag)?, flag)?;
            }
            "--lr" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(
                    &mut lr,
                    parse_f64_with(raw, flag, "> 0", |v| v > 0.0)?,
                    flag,
                )?;
            }
            "--prompt" => {
                set_once(
                    &mut prompt,
                    take_flag_value(args, &mut i, flag, inline)?.to_owned(),
                    flag,
                )?;
            }
            "--max-new-tokens" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(&mut max_new_tokens, parse_pos_usize(raw, flag)?, flag)?;
            }
            "--template" => {
                set_once(
                    &mut template,
                    parse_template_value(take_flag_value(args, &mut i, flag, inline)?)?,
                    flag,
                )?;
            }
            other => return Err(format!("unknown loop-distill flag '{other}'")),
        }
    }

    if model_dir.is_some() && scratch {
        return Err("--model-dir and --scratch are mutually exclusive".to_owned());
    }
    let eff_device = device.unwrap_or(DeviceKind::Cpu);
    let eff_dtype = dtype.unwrap_or(DtypeKind::F32);
    let eff_batch = batch_size.unwrap_or(1);
    if matches!(eff_dtype, DtypeKind::Q4 | DtypeKind::Q8) && eff_device != DeviceKind::Metal {
        return Err("--dtype q4/q8 in loop-distill requires --device metal".to_owned());
    }
    if eff_batch > 1 && !matches!(eff_dtype, DtypeKind::Q4 | DtypeKind::Q8) {
        return Err(
            "--batch-size > 1 in loop-distill requires --dtype q4 or q8 on --device metal"
                .to_owned(),
        );
    }

    let eff_loops = loops.unwrap_or(6);
    let eff_mol_target = mol_target.unwrap_or((3.5_f64).min(eff_loops as f64));
    if !eff_mol_target.is_finite() || eff_mol_target < 1.0 || eff_mol_target > eff_loops as f64 {
        return Err(format!(
            "--mol-target ({eff_mol_target}) must be in [1.0, {eff_loops}]"
        ));
    }
    let eff_mol_exit = mol_exit_threshold.unwrap_or(0.85);
    if !eff_mol_exit.is_finite() || eff_mol_exit <= 0.0 || eff_mol_exit > 1.0 {
        return Err(format!(
            "--mol-exit-threshold ({eff_mol_exit}) must be in (0.0, 1.0]"
        ));
    }
    let eff_mod_cap = mod_capacity.unwrap_or(0.5);
    if !eff_mod_cap.is_finite() || eff_mod_cap <= 0.0 || eff_mod_cap > 1.0 {
        return Err(format!(
            "--mod-capacity ({eff_mod_cap}) must be in (0.0, 1.0]"
        ));
    }
    let eff_upcycle = moe_upcycle.unwrap_or(MoeUpcycleStrategy::ReZeroShared);
    if moe_enabled && moe_shared == Some(0) && eff_upcycle == MoeUpcycleStrategy::ReZeroShared {
        return Err(
            "--moe-shared 0 is incompatible with --moe-upcycle rezero (use --moe-upcycle split)"
                .to_owned(),
        );
    }
    if let (Some(n_exp), Some(top_k)) = (moe_experts, moe_top_k) {
        if top_k > n_exp {
            return Err(format!(
                "--moe-top-k ({top_k}) cannot exceed --moe-experts ({n_exp})"
            ));
        }
    }

    Ok(Some(LoopDistillArgs {
        scratch: scratch || model_dir.is_none(),
        model_dir,
        replay,
        device: eff_device,
        dtype: eff_dtype,
        batch_size: eff_batch,
        prelude: prelude.unwrap_or(2),
        core_blocks: core_blocks.unwrap_or(4),
        loops: eff_loops,
        coda: coda.unwrap_or(2),
        init: init.unwrap_or(LoopInitStrategy::StridedFirst),
        shared_kv,
        mol_enabled,
        lora_rank: lora_rank.unwrap_or(8),
        mol_target: eff_mol_target,
        mol_exit_threshold: eff_mol_exit,
        mod_capacity: eff_mod_cap,
        moh_enabled,
        moh_shared,
        moh_top_k,
        moh_per_head,
        moh_rezero,
        moe_enabled,
        moe_experts,
        moe_top_k,
        moe_shared,
        moe_inter,
        moe_upcycle: eff_upcycle,
        distill_steps: distill_steps.unwrap_or(24),
        adapter_warmup_steps: adapter_warmup_steps.unwrap_or(0),
        kd_weight,
        hidden_weight,
        grpo_steps: grpo_steps.unwrap_or(4),
        group_size: group_size.unwrap_or(2),
        lr: lr.unwrap_or(3e-4),
        eval_answers,
        prompt: prompt.unwrap_or_else(|| {
            "State the formula for specific acoustic impedance Z in terms of density and sound speed, and give its SI unit."
                .to_owned()
        }),
        max_new_tokens,
        template,
    }))
}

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
    let shared_inter = if args.moe_upcycle == MoeUpcycleStrategy::ReZeroShared {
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
    cfg.validate()?;
    Ok(Some(cfg))
}
