use crate::{
    parse_device_value, parse_dtype_value, parse_f64_with, parse_pos_usize, parse_template_value,
    set_once, split_flag, take_flag_value, DeviceKind, DtypeKind,
};
use coeus_llm::{ChatTemplate, LoopInitStrategy};
use coeus_nn::MoeUpcycleStrategy;
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum NarCliMode {
    #[default]
    None,
    Jacobi,
    BlockDiffusion,
    DiffusionExact,
}

pub(crate) const LOOP_DISTILL_USAGE: &str = "loop-distill [--model-dir <dir> | --scratch] [--device cpu|metal] [--dtype f32|q4|q4-q8|q8] [--batch-size <1..=32>] [--prelude 2] [--core-blocks 4] [--loops 6] [--coda 2] [--init strided|average|middle] [--shared-kv | --no-shared-kv] [--no-mol] [--lora-rank 8] [--mol-target 3.5] [--mol-exit-threshold 0.85] [--mod-capacity 0.5] [--mod-decode-threshold 0.5] [--sparse-mol] [--sparse-mod] [--moh] [--moh-shared <n>] [--moh-top-k <k>] [--moh-per-head] [--moh-rezero] [--moh-routed-window <w>] [--moh-skip-first <n>] [--moh-skip-last <n>] [--moe] [--moe-experts <n>] [--moe-top-k <k>] [--moe-shared <n>] [--moe-inter <d>] [--moe-upcycle rezero|split|clustered] [--router-mlp-hidden <r>] [--router-oracle-weight <w>] [--router-warmup-steps <n>] [--router-warmup-lr <lr>] [--soft-to-sparse] [--retention-eval] [--replay <jsonl>] [--distill-steps 24] [--adapter-warmup-steps 0] [--freeze-backbone] [--freeze-routed-experts] [--ce-weight 0.5] [--kd-weight 0.5] [--anchor-kl 0.0] [--general-anchor-every <n>] [--general-anchor-weight 0.5] [--hidden-weight 0.5] [--unlikelihood-weight 0.0] [--unlikelihood-window 32] [--grpo-steps 4] [--group-size 2] [--lr 3e-4] [--routing-lr-mult 1.0] [--nar-mode none|jacobi|block-diffusion|diffusion-exact] [--nar-block-size <2..=8>] [--nar-confidence <f32>] [--nar-mask-prob <f32>] [--nar-mask-token-id <id>] [--nar-refinement-steps <n>] [--eval-answers] [--prompt <text>] [--max-new-tokens 256] [--template chatml|plain|llama3]";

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
    pub(crate) mod_decode_threshold: f64,
    pub(crate) sparse_mol: bool,
    pub(crate) sparse_mod: bool,
    pub(crate) moh_enabled: bool,
    pub(crate) moh_shared: Option<usize>,
    pub(crate) moh_top_k: Option<usize>,
    pub(crate) moh_per_head: bool,
    pub(crate) moh_rezero: bool,
    pub(crate) moh_routed_window: Option<usize>,
    pub(crate) moh_skip_first: usize,
    pub(crate) moh_skip_last: usize,
    pub(crate) moe_enabled: bool,
    pub(crate) moe_experts: Option<usize>,
    pub(crate) moe_top_k: Option<usize>,
    pub(crate) moe_shared: Option<usize>,
    pub(crate) moe_inter: Option<usize>,
    pub(crate) moe_upcycle: MoeUpcycleStrategy,
    pub(crate) router_mlp_hidden: Option<usize>,
    pub(crate) router_oracle_weight: f64,
    pub(crate) router_warmup_steps: usize,
    pub(crate) router_warmup_lr: Option<f64>,
    pub(crate) soft_to_sparse: bool,
    pub(crate) retention_eval: bool,
    pub(crate) distill_steps: usize,
    pub(crate) adapter_warmup_steps: usize,
    pub(crate) freeze_backbone: bool,
    pub(crate) freeze_routed_experts: bool,
    pub(crate) ce_weight: Option<f64>,
    pub(crate) kd_weight: Option<f64>,
    pub(crate) anchor_kl: Option<f64>,
    pub(crate) general_anchor_every: usize,
    pub(crate) general_anchor_weight: f64,
    pub(crate) hidden_weight: Option<f64>,
    pub(crate) unlikelihood_weight: f64,
    pub(crate) unlikelihood_window: usize,
    pub(crate) grpo_steps: usize,
    pub(crate) group_size: usize,
    pub(crate) lr: f64,
    pub(crate) routing_lr_mult: f64,
    pub(crate) eval_answers: bool,
    pub(crate) prompt: String,
    pub(crate) max_new_tokens: Option<usize>,
    pub(crate) template: Option<ChatTemplate>,
    #[cfg_attr(not(feature = "metal"), allow(dead_code))]
    pub(crate) nar_mode: NarCliMode,
    #[cfg_attr(not(feature = "metal"), allow(dead_code))]
    pub(crate) nar_block_size: usize,
    #[cfg_attr(not(feature = "metal"), allow(dead_code))]
    pub(crate) nar_confidence: f32,
    pub(crate) nar_mask_prob: f32,
    pub(crate) nar_mask_token_id: Option<usize>,
    #[cfg_attr(not(feature = "metal"), allow(dead_code))]
    pub(crate) nar_refinement_steps: usize,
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
        "clustered" | "clustered_split" => Ok(MoeUpcycleStrategy::ClusteredSplit),
        other => Err(format!(
            "unsupported --moe-upcycle value '{other}' (expected 'rezero', 'split', or 'clustered')"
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
    let mut shared_kv: Option<bool> = None;
    let mut mol_enabled = true;
    let mut lora_rank = None;
    let mut mol_target = None;
    let mut mol_exit_threshold = None;
    let mut mod_capacity = None;
    let mut mod_decode_threshold = None;
    let mut sparse_mol = false;
    let mut sparse_mod = false;
    let mut moh_enabled = false;
    let mut moh_shared = None;
    let mut moh_top_k = None;
    let mut moh_per_head = false;
    let mut moh_rezero = false;
    let mut moh_routed_window = None;
    let mut moh_skip_first = None;
    let mut moh_skip_last = None;
    let mut moe_enabled = false;
    let mut moe_experts = None;
    let mut moe_top_k = None;
    let mut moe_shared = None;
    let mut moe_inter = None;
    let mut moe_upcycle = None;
    let mut router_mlp_hidden = None;
    let mut router_oracle_weight = None;
    let mut router_warmup_steps = None;
    let mut router_warmup_lr = None;
    let mut soft_to_sparse = false;
    let mut retention_eval = false;
    let mut distill_steps = None;
    let mut adapter_warmup_steps = None;
    let mut freeze_backbone = false;
    let mut freeze_routed_experts = false;
    let mut ce_weight = None;
    let mut kd_weight = None;
    let mut anchor_kl = None;
    let mut general_anchor_every = None;
    let mut general_anchor_weight = None;
    let mut hidden_weight = None;
    let mut unlikelihood_weight = None;
    let mut unlikelihood_window = None;
    let mut grpo_steps = None;
    let mut group_size = None;
    let mut lr = None;
    let mut routing_lr_mult = None;
    let mut eval_answers = false;
    let mut prompt = None;
    let mut max_new_tokens = None;
    let mut template = None;
    let mut nar_mode = None;
    let mut nar_block_size = None;
    let mut nar_confidence = None;
    let mut nar_mask_prob = None;
    let mut nar_mask_token_id = None;
    let mut nar_refinement_steps = None;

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
                if shared_kv == Some(false) {
                    return Err("--shared-kv and --no-shared-kv are mutually exclusive".to_owned());
                }
                shared_kv = Some(true);
                i += 1;
            }
            "--no-shared-kv" => {
                reject_inline_value(inline, flag)?;
                if shared_kv == Some(true) {
                    return Err("--shared-kv and --no-shared-kv are mutually exclusive".to_owned());
                }
                shared_kv = Some(false);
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
                    return Err(
                        "loop-distill supports --dtype f32, q4, q4-q8, or q8 (not f16)".to_owned(),
                    );
                }
                set_once(&mut dtype, d, flag)?;
            }
            "--batch-size" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                let v = parse_pos_usize(raw, flag)?;
                if v > 32 {
                    return Err(format!("--batch-size must be in 1..=32, got {v}"));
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
            "--mod-decode-threshold" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(
                    &mut mod_decode_threshold,
                    parse_f64_with(raw, flag, "in (0, 1]", |v| v > 0.0 && v <= 1.0)?,
                    flag,
                )?;
            }
            "--sparse-mol" => {
                reject_inline_value(inline, flag)?;
                sparse_mol = true;
                i += 1;
            }
            "--sparse-mod" => {
                reject_inline_value(inline, flag)?;
                sparse_mod = true;
                i += 1;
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
            "--moh-routed-window" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                moh_enabled = true;
                set_once(&mut moh_routed_window, parse_pos_usize(raw, flag)?, flag)?;
            }
            "--moh-skip-first" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                let n = parse_usize_flag(raw, flag)?;
                if n > 0 {
                    moh_enabled = true;
                }
                set_once(&mut moh_skip_first, n, flag)?;
            }
            "--moh-skip-last" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                let n = parse_usize_flag(raw, flag)?;
                if n > 0 {
                    moh_enabled = true;
                }
                set_once(&mut moh_skip_last, n, flag)?;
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
            "--router-mlp-hidden" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(&mut router_mlp_hidden, parse_pos_usize(raw, flag)?, flag)?;
            }
            "--router-oracle-weight" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(
                    &mut router_oracle_weight,
                    parse_f64_with(raw, flag, ">= 0", |v| v >= 0.0)?,
                    flag,
                )?;
            }
            "--router-warmup-steps" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(&mut router_warmup_steps, parse_usize_flag(raw, flag)?, flag)?;
            }
            "--router-warmup-lr" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(
                    &mut router_warmup_lr,
                    parse_f64_with(raw, flag, "> 0", |v| v > 0.0)?,
                    flag,
                )?;
            }
            "--soft-to-sparse" => {
                reject_inline_value(inline, flag)?;
                soft_to_sparse = true;
                i += 1;
            }
            "--retention-eval" => {
                reject_inline_value(inline, flag)?;
                retention_eval = true;
                i += 1;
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
            "--freeze-backbone" => {
                reject_inline_value(inline, flag)?;
                freeze_backbone = true;
                i += 1;
            }
            "--freeze-routed-experts" => {
                reject_inline_value(inline, flag)?;
                freeze_routed_experts = true;
                i += 1;
            }
            "--ce-weight" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(
                    &mut ce_weight,
                    parse_f64_with(raw, flag, ">= 0", |v| v >= 0.0)?,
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
            "--anchor-kl" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(
                    &mut anchor_kl,
                    parse_f64_with(raw, flag, ">= 0", |v| v >= 0.0)?,
                    flag,
                )?;
            }
            "--general-anchor-every" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(
                    &mut general_anchor_every,
                    parse_usize_flag(raw, flag)?,
                    flag,
                )?;
            }
            "--general-anchor-weight" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(
                    &mut general_anchor_weight,
                    parse_f64_with(raw, flag, "> 0", |v| v > 0.0)?,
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
            "--unlikelihood-weight" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(
                    &mut unlikelihood_weight,
                    parse_f64_with(raw, flag, ">= 0", |v| v >= 0.0)?,
                    flag,
                )?;
            }
            "--unlikelihood-window" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(&mut unlikelihood_window, parse_pos_usize(raw, flag)?, flag)?;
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
            "--routing-lr-mult" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(
                    &mut routing_lr_mult,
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
            "--nar-mode" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                let mode = match raw {
                    "none" => NarCliMode::None,
                    "jacobi" | "jacobi-exact" => NarCliMode::Jacobi,
                    "block-diffusion" | "diffusion" => NarCliMode::BlockDiffusion,
                    "diffusion-exact" | "block-diffusion-exact" => NarCliMode::DiffusionExact,
                    other => {
                        return Err(format!(
                            "unsupported --nar-mode '{other}' (expected 'none', 'jacobi', 'block-diffusion', or 'diffusion-exact')"
                        ))
                    }
                };
                set_once(&mut nar_mode, mode, flag)?;
            }
            "--nar-block-size" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(&mut nar_block_size, parse_usize_flag(raw, flag)?, flag)?;
            }
            "--nar-confidence" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                let val = parse_f64_with(raw, flag, "in [0.0, 1.0]", |v| (0.0..=1.0).contains(&v))?;
                set_once(&mut nar_confidence, val as f32, flag)?;
            }
            "--nar-mask-prob" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                let val = parse_f64_with(raw, flag, "in [0.0, 1.0)", |v| (0.0..1.0).contains(&v))?;
                set_once(&mut nar_mask_prob, val as f32, flag)?;
            }
            "--nar-mask-token-id" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(&mut nar_mask_token_id, parse_usize_flag(raw, flag)?, flag)?;
            }
            "--nar-refinement-steps" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(&mut nar_refinement_steps, parse_pos_usize(raw, flag)?, flag)?;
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
    if eff_dtype.is_quant() && eff_device != DeviceKind::Metal {
        return Err("--dtype q4/q4-q8/q8 in loop-distill requires --device metal".to_owned());
    }
    if eff_batch > 1 && !eff_dtype.is_quant() {
        return Err(
            "--batch-size > 1 in loop-distill requires --dtype q4, q4-q8, or q8 on --device metal"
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

    let eff_nar_block_size = nar_block_size.unwrap_or(8);
    if !(2..=8).contains(&eff_nar_block_size) {
        return Err(format!(
            "--nar-block-size ({eff_nar_block_size}) must be in 2..=8"
        ));
    }
    let eff_nar_conf = nar_confidence.unwrap_or(0.85);
    if !eff_nar_conf.is_finite() || !(0.0..=1.0).contains(&eff_nar_conf) {
        return Err(format!(
            "--nar-confidence ({eff_nar_conf}) must be in [0.0, 1.0]"
        ));
    }
    let eff_nar_mask = nar_mask_prob.unwrap_or(0.0);
    if !eff_nar_mask.is_finite() || !(0.0..1.0).contains(&eff_nar_mask) {
        return Err(format!(
            "--nar-mask-prob ({eff_nar_mask}) must be in [0.0, 1.0)"
        ));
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
        shared_kv: shared_kv.unwrap_or(true),
        mol_enabled,
        lora_rank: lora_rank.unwrap_or(8),
        mol_target: eff_mol_target,
        mol_exit_threshold: eff_mol_exit,
        mod_capacity: eff_mod_cap,
        mod_decode_threshold: mod_decode_threshold.unwrap_or(0.5),
        sparse_mol,
        sparse_mod,
        moh_enabled,
        moh_shared,
        moh_top_k,
        moh_per_head,
        moh_rezero,
        moh_routed_window,
        moh_skip_first: moh_skip_first.unwrap_or(0),
        moh_skip_last: moh_skip_last.unwrap_or(0),
        moe_enabled,
        moe_experts,
        moe_top_k,
        moe_shared,
        moe_inter,
        moe_upcycle: eff_upcycle,
        router_mlp_hidden,
        router_oracle_weight: router_oracle_weight.unwrap_or(0.25),
        router_warmup_steps: router_warmup_steps.unwrap_or(0),
        router_warmup_lr,
        soft_to_sparse,
        retention_eval,
        distill_steps: distill_steps.unwrap_or(24),
        adapter_warmup_steps: adapter_warmup_steps.unwrap_or(0),
        freeze_backbone,
        freeze_routed_experts,
        ce_weight,
        kd_weight,
        anchor_kl,
        general_anchor_every: general_anchor_every.unwrap_or(0),
        general_anchor_weight: general_anchor_weight.unwrap_or(0.5),
        hidden_weight,
        unlikelihood_weight: unlikelihood_weight.unwrap_or(0.0),
        unlikelihood_window: unlikelihood_window.unwrap_or(32),
        grpo_steps: grpo_steps.unwrap_or(4),
        group_size: group_size.unwrap_or(2),
        lr: lr.unwrap_or(3e-4),
        routing_lr_mult: routing_lr_mult.unwrap_or(1.0),
        eval_answers,
        prompt: prompt.unwrap_or_else(|| {
            "State the formula for specific acoustic impedance Z in terms of density and sound speed, and give its SI unit."
                .to_owned()
        }),
        max_new_tokens,
        template,
        nar_mode: nar_mode.unwrap_or(NarCliMode::None),
        nar_block_size: eff_nar_block_size,
        nar_confidence: eff_nar_conf,
        nar_mask_prob: eff_nar_mask,
        nar_mask_token_id,
        nar_refinement_steps: nar_refinement_steps.unwrap_or(4),
    }))
}
