use super::args::parse_loop_distill_args;
use super::config::{build_moe_config, build_moh_config};
use crate::{DeviceKind, DtypeKind};
use coeus_llm::CausalLmConfig;
use coeus_nn::MoeUpcycleStrategy;

fn to_vec(slice: &[&str]) -> Vec<String> {
    slice.iter().map(|s| (*s).to_owned()).collect()
}

#[test]
fn parse_loop_distill_accepts_moh_moe_q4_q8_and_batch_flags() {
    let args = to_vec(&[
        "--model-dir",
        "/tmp/qwen",
        "--device",
        "metal",
        "--dtype",
        "q8",
        "--batch-size",
        "8",
        "--moh",
        "--moh-shared",
        "2",
        "--moh-top-k",
        "2",
        "--moh-rezero",
        "--moe",
        "--moe-experts",
        "4",
        "--moe-top-k",
        "1",
        "--moe-shared",
        "1",
        "--moe-inter",
        "1536",
        "--moe-upcycle",
        "rezero",
    ]);
    let parsed = parse_loop_distill_args(&args)
        .expect("valid moh+moe+q8+batch flags")
        .expect("not help");
    assert_eq!(parsed.device, DeviceKind::Metal);
    assert_eq!(parsed.dtype, DtypeKind::Q8);
    assert_eq!(parsed.batch_size, 8);
    assert!(parsed.moh_enabled);
    assert_eq!(parsed.moh_shared, Some(2));
    assert_eq!(parsed.moh_top_k, Some(2));
    assert!(parsed.moh_rezero);
    assert!(parsed.moe_enabled);
    assert_eq!(parsed.moe_experts, Some(4));
    assert_eq!(parsed.moe_top_k, Some(1));
    assert_eq!(parsed.moe_shared, Some(1));
    assert_eq!(parsed.moe_inter, Some(1536));
    assert_eq!(parsed.moe_upcycle, MoeUpcycleStrategy::ReZeroShared);

    let mut base = CausalLmConfig::tiny_scratch(259);
    base.num_attention_heads = 16;
    base.num_key_value_heads = 8;
    base.hidden_size = 1024;
    base.intermediate_size = 3072;
    base.head_dim = 128;

    let moh = build_moh_config(&parsed, &base)
        .expect("valid moh config")
        .expect("moh enabled");
    assert_eq!(moh.num_shared_heads, 2);
    assert_eq!(moh.top_k_routed, 2);
    assert_eq!(moh.routed_weight_scale, 0.0);
    assert!(moh.route_by_kv_group);

    let moe = build_moe_config(&parsed, &base)
        .expect("valid moe config")
        .expect("moe enabled");
    assert_eq!(moe.num_shared_experts, 1);
    assert_eq!(moe.num_routed_experts, 4);
    assert_eq!(moe.top_k_experts, 1);
    assert_eq!(moe.shared_intermediate_size, 3072);
    assert_eq!(moe.expert_intermediate_size, 1536);
    assert_eq!(moe.routed_scale_init, 0.0);
}

#[test]
fn parse_loop_distill_rejects_invalid_dtype_batch_moh_and_moe() {
    assert!(
        parse_loop_distill_args(&to_vec(&["--shared-kv", "--no-shared-kv"]))
            .expect_err("conflicting shared-kv flags must fail")
            .contains("mutually exclusive")
    );
    assert!(parse_loop_distill_args(&to_vec(&["--dtype", "q4"]))
        .expect_err("q4 on cpu must fail")
        .contains("--device metal"));
    assert!(parse_loop_distill_args(&to_vec(&["--dtype", "f16"]))
        .expect_err("f16 must be rejected")
        .contains("f32, q4, q4-q8, or q8"));
    assert!(
        parse_loop_distill_args(&to_vec(&["--device", "metal", "--batch-size", "4"]))
            .expect_err("batch-size > 1 with f32 must fail")
            .contains("--dtype q4, q4-q8, or q8")
    );
    assert!(parse_loop_distill_args(&to_vec(&[
        "--device",
        "metal",
        "--dtype",
        "q4",
        "--batch-size",
        "33"
    ]))
    .expect_err("batch-size 33 must fail")
    .contains("1..=32"));
    assert!(
        parse_loop_distill_args(&to_vec(&["--moe-shared", "0", "--moe-upcycle", "rezero"]))
            .expect_err("rezero with 0 shared experts must fail")
            .contains("incompatible")
    );
    assert!(
        parse_loop_distill_args(&to_vec(&["--moe-experts", "2", "--moe-top-k", "3"]))
            .expect_err("top-k > experts must fail")
            .contains("cannot exceed")
    );

    // Non-64-aligned --moe-inter rejected for q4/q8.
    let bad_align = parse_loop_distill_args(&to_vec(&[
        "--device",
        "metal",
        "--dtype",
        "q4",
        "--moe-inter",
        "100",
    ]))
    .expect("parses args")
    .expect("not help");
    let mut scratch_cfg = CausalLmConfig::tiny_scratch(259);
    scratch_cfg.intermediate_size = 128;
    assert!(build_moe_config(&bad_align, &scratch_cfg)
        .expect_err("non-multiple of 64 must fail for q4")
        .contains("multiple of 64"));
}

#[test]
fn parse_loop_distill_accepts_q4_q8_mixed_scheme() {
    let parsed = parse_loop_distill_args(&to_vec(&[
        "--scratch",
        "--device",
        "metal",
        "--dtype",
        "q4-q8",
        "--batch-size",
        "8",
    ]))
    .expect("valid q4-q8 flags")
    .expect("not help");
    assert_eq!(parsed.dtype, DtypeKind::Q4Q8);
    assert_eq!(parsed.device, DeviceKind::Metal);
    assert_eq!(parsed.batch_size, 8);
}

#[test]
fn parse_loop_distill_defaults_and_split_upcycle() {
    let parsed = parse_loop_distill_args(&to_vec(&[
        "--scratch",
        "--moh-per-head",
        "--moe-upcycle",
        "split",
        "--moe-shared",
        "0",
    ]))
    .expect("split upcycle with 0 shared experts allowed")
    .expect("not help");
    assert!(parsed.moh_enabled);
    assert!(parsed.moh_per_head);
    assert!(parsed.moe_enabled);
    assert_eq!(parsed.moe_upcycle, MoeUpcycleStrategy::SplitWidth);

    let cfg = CausalLmConfig::tiny_scratch(259);
    let moh = build_moh_config(&parsed, &cfg)
        .expect("valid per-head moh config")
        .expect("moh enabled");
    assert!(!moh.route_by_kv_group);
    assert_eq!(moh.num_shared_heads, 1);
    assert_eq!(moh.top_k_routed, 1);
    let moe = build_moe_config(&parsed, &cfg)
        .expect("valid split moe config")
        .expect("moe enabled");
    assert_eq!(moe.num_shared_experts, 0);
    assert_eq!(moe.shared_intermediate_size, 0);
    assert_eq!(moe.num_routed_experts, 4);
}

#[test]
fn parse_loop_distill_accepts_cycle16_anchor_kl_freeze_and_routed_window() {
    let args = to_vec(&[
        "--model-dir",
        "/tmp/qwen",
        "--freeze-backbone",
        "--anchor-kl",
        "0.3",
        "--moh-routed-window",
        "128",
    ]);
    let parsed = parse_loop_distill_args(&args)
        .expect("valid cycle16 flags")
        .expect("not help");
    assert!(parsed.freeze_backbone);
    assert_eq!(parsed.anchor_kl, Some(0.3));
    assert!(parsed.moh_enabled);
    assert_eq!(parsed.moh_routed_window, Some(128));

    let mut base = CausalLmConfig::tiny_scratch(259);
    base.num_attention_heads = 16;
    base.num_key_value_heads = 8;
    let moh = build_moh_config(&parsed, &base)
        .expect("valid moh config")
        .expect("moh enabled");
    assert_eq!(moh.routed_window_size, Some(128));
    assert_eq!(moh.routed_sink_tokens, 4);

    assert!(
        parse_loop_distill_args(&to_vec(&["--moh-routed-window", "0"]))
            .expect_err("zero routed window must fail")
            .contains(">= 1")
    );
    assert!(parse_loop_distill_args(&to_vec(&["--anchor-kl", "-0.1"]))
        .expect_err("negative anchor-kl must fail")
        .contains(">= 0"));
}

#[test]
fn parse_loop_distill_accepts_cycle17_router_oracle_and_sparse_depth_flags() {
    let args = to_vec(&[
        "--model-dir",
        "/tmp/qwen",
        "--moh",
        "--moe-upcycle",
        "clustered",
        "--moe-shared",
        "0",
        "--router-mlp-hidden",
        "64",
        "--router-oracle-weight",
        "0.3",
        "--router-warmup-steps",
        "12",
        "--soft-to-sparse",
        "--mod-decode-threshold",
        "0.6",
        "--sparse-mol",
        "--sparse-mod",
        "--retention-eval",
    ]);
    let parsed = parse_loop_distill_args(&args)
        .expect("valid cycle17 flags")
        .expect("not help");
    assert_eq!(parsed.moe_upcycle, MoeUpcycleStrategy::ClusteredSplit);
    assert_eq!(parsed.moe_shared, Some(0));
    assert_eq!(parsed.router_mlp_hidden, Some(64));
    assert_eq!(parsed.router_oracle_weight, 0.3);
    assert_eq!(parsed.router_warmup_steps, 12);
    assert!(parsed.soft_to_sparse);
    assert_eq!(parsed.mod_decode_threshold, 0.6);
    assert!(parsed.sparse_mol);
    assert!(parsed.sparse_mod);
    assert!(parsed.retention_eval);

    let mut base = CausalLmConfig::tiny_scratch(259);
    base.num_attention_heads = 16;
    base.num_key_value_heads = 8;
    base.intermediate_size = 512;
    let moh = build_moh_config(&parsed, &base)
        .expect("moh")
        .expect("enabled");
    assert_eq!(moh.router.mlp_hidden, Some(64));
    assert!(moh.router.use_bias);
    let moe = build_moe_config(&parsed, &base)
        .expect("moe")
        .expect("enabled");
    assert_eq!(moe.router.mlp_hidden, Some(64));
    assert!(moe.router.use_bias);
    assert_eq!(moe.num_shared_experts, 0);

    assert!(
        parse_loop_distill_args(&to_vec(&["--mod-decode-threshold", "0.0"]))
            .expect_err("zero threshold must fail")
            .contains("(0, 1]")
    );
    assert!(
        parse_loop_distill_args(&to_vec(&["--router-mlp-hidden", "0"]))
            .expect_err("zero mlp hidden must fail")
            .contains(">= 1")
    );
    assert!(
        parse_loop_distill_args(&to_vec(&["--moe-upcycle", "bogus"]))
            .expect_err("invalid upcycle must fail")
            .contains("clustered")
    );
}

#[test]
fn parse_loop_distill_accepts_ce_weight_and_rejects_negative() {
    let args = to_vec(&["--scratch", "--ce-weight", "1.25"]);
    let parsed = parse_loop_distill_args(&args)
        .expect("valid ce-weight")
        .expect("not help");
    assert_eq!(parsed.ce_weight, Some(1.25));
    let zero = parse_loop_distill_args(&to_vec(&["--scratch", "--ce-weight", "0.0"]))
        .expect("zero ce-weight allowed")
        .expect("not help");
    assert_eq!(zero.ce_weight, Some(0.0));
    for bad in ["-0.5", "NaN", "inf"] {
        assert!(parse_loop_distill_args(&to_vec(&["--ce-weight", bad]))
            .expect_err(&format!("invalid ce-weight '{bad}' must fail"))
            .contains(">= 0"));
    }
}

#[test]
fn parse_and_resolve_router_warmup_lr() {
    let explicit = parse_loop_distill_args(&to_vec(&["--scratch", "--router-warmup-lr", "1.5e-3"]))
        .expect("valid router-warmup-lr")
        .expect("not help");
    assert_eq!(explicit.router_warmup_lr, Some(1.5e-3));
    assert_eq!(
        super::router_warmup::resolve_router_warmup_lr(&explicit),
        1.5e-3
    );

    let floor = parse_loop_distill_args(&to_vec(&["--scratch", "--lr", "1e-6"]))
        .expect("floor lr")
        .expect("not help");
    assert!((super::router_warmup::resolve_router_warmup_lr(&floor) - 5e-4).abs() < 1e-12);

    let low = parse_loop_distill_args(&to_vec(&["--scratch", "--lr", "2.5e-5"]))
        .expect("low lr")
        .expect("not help");
    assert!((super::router_warmup::resolve_router_warmup_lr(&low) - 1e-3).abs() < 1e-12);

    let high = parse_loop_distill_args(&to_vec(&["--scratch", "--lr", "3e-4"]))
        .expect("high lr")
        .expect("not help");
    assert!((super::router_warmup::resolve_router_warmup_lr(&high) - 2e-3).abs() < 1e-12);

    for bad in ["0", "-1e-3", "NaN"] {
        assert!(
            parse_loop_distill_args(&to_vec(&["--router-warmup-lr", bad]))
                .expect_err(&format!("invalid router-warmup-lr '{bad}' must fail"))
                .contains("> 0")
        );
    }
}

#[test]
fn ar_nar_schedule_covers_every_record_for_even_and_odd_corpora() {
    use super::run::is_nar_distill_step;

    assert!(!is_nar_distill_step(1, 10, 4, 0.0));
    assert!(is_nar_distill_step(0, 1, 4, 0.35));

    for &n in &[1usize, 2, 3, 4, 10, 48] {
        let mut saw_ar = vec![false; n];
        let mut saw_nar = vec![false; n];
        let total = 2 * n;
        for local in 0..total {
            if is_nar_distill_step(local, total, n, 0.35) {
                saw_nar[local % n] = true;
            } else {
                saw_ar[local % n] = true;
            }
        }
        assert!(
            saw_ar.iter().all(|&v| v),
            "every record must see AR step for n={n}"
        );
        assert!(
            saw_nar.iter().all(|&v| v),
            "every record must see NAR step for n={n}"
        );
    }
}

#[test]
fn build_block_diffusion_sample_keeps_anchors_clean_and_cleans_boundary_loss() {
    use super::run::build_block_diffusion_sample;
    use coeus_llm::LoopedDistillSample;

    let mask_id = 999usize;
    let base = LoopedDistillSample {
        input_ids: (10..26).collect(),
        target_ids: (11..27).collect(),
        assistant_mask: (0..16).map(|i| i >= 3).collect(),
        teacher_top_ids: Some(vec![1; 16]),
        teacher_top_logprobs: Some(vec![-1.0; 16]),
        top_k: 1,
        anchor_top_ids: Some(vec![2; 16]),
        anchor_top_logprobs: Some(vec![-0.5; 16]),
        anchor_top_k: 1,
    };
    let last_asst = base.assistant_mask.iter().rposition(|&m| m);
    let mut saw_full = false;
    let mut saw_prefix = false;
    let mut saw_partial = false;
    for step in 0..64 {
        let (masked, bidir) = build_block_diffusion_sample(&base, step, 4, 0.35, mask_id);
        assert_eq!(bidir, Some((4, 4)));
        // Mode-matched KL: causal teacher/anchor top-K must be cleared on NAR samples.
        assert!(masked.teacher_top_ids.is_none());
        assert!(masked.teacher_top_logprobs.is_none());
        assert_eq!(masked.top_k, 0);
        assert!(masked.anchor_top_ids.is_none());
        assert!(masked.anchor_top_logprobs.is_none());
        assert_eq!(masked.anchor_top_k, 0);
        assert!(
            masked.assistant_mask.iter().any(|&m| m),
            "at least one active assistant target must remain at step={step}"
        );
        // Check each block [4,8), [8,12), [12,16).
        for blk_start in (4..16).step_by(4) {
            let blk_end = (blk_start + 4).min(16);
            // Slot 0 stays clean.
            assert_eq!(masked.input_ids[blk_start], base.input_ids[blk_start]);
            // Zero intra-block target leakage: active slot `idx` must not see unmasked `idx + 1`.
            for idx in blk_start..(blk_end - 1) {
                if masked.assistant_mask[idx] {
                    assert_eq!(
                        masked.input_ids[idx + 1],
                        mask_id,
                        "intra-block leakage at step={step}, idx={idx}"
                    );
                }
            }
            // EOS anti-leakage when EOS input lies in a non-anchor slot.
            if let Some(eos_pos) = last_asst {
                let eos_in = eos_pos + 1;
                if eos_in > blk_start && eos_in < blk_end {
                    assert_eq!(masked.input_ids[eos_in], mask_id);
                }
            }
            // Masked boundary slot before a following block has target disabled.
            if blk_end < 16 && masked.input_ids[blk_end - 1] == mask_id {
                assert!(!masked.assistant_mask[blk_end - 1]);
            }
            let flags: Vec<bool> = (blk_start + 1..blk_end)
                .map(|idx| masked.input_ids[idx] == mask_id)
                .collect();
            if flags.iter().all(|&m| m) {
                saw_full = true;
            } else if flags.iter().any(|&m| m) {
                let first_m = flags
                    .iter()
                    .position(|&m| m)
                    .expect("prefix-revealed block must contain mask token");
                if flags[first_m..].iter().all(|&m| m) {
                    saw_prefix = true;
                } else {
                    saw_partial = true;
                }
            }
        }
    }
    assert!(
        saw_full && saw_prefix && saw_partial,
        "expected full={saw_full}, prefix={saw_prefix}, partial={saw_partial}"
    );
}

#[test]
fn parse_loop_distill_unlikelihood_flags_and_validation() {
    let parsed = parse_loop_distill_args(&to_vec(&[
        "--scratch",
        "--unlikelihood-weight",
        "0.25",
        "--unlikelihood-window",
        "16",
    ]))
    .expect("valid unlikelihood flags")
    .expect("not help");
    assert!((parsed.unlikelihood_weight - 0.25).abs() < 1e-12);
    assert_eq!(parsed.unlikelihood_window, 16);

    assert!(
        parse_loop_distill_args(&to_vec(&["--scratch", "--unlikelihood-weight", "-0.1"])).is_err()
    );
    assert!(
        parse_loop_distill_args(&to_vec(&["--scratch", "--unlikelihood-window", "0"])).is_err()
    );
}

#[test]
fn parse_loop_distill_accepts_diffusion_exact_nar_mode() {
    let parsed = parse_loop_distill_args(&to_vec(&["--scratch", "--nar-mode", "diffusion-exact"]))
        .expect("valid diffusion-exact flag")
        .expect("not help");
    assert_eq!(parsed.nar_mode, super::args::NarCliMode::DiffusionExact);
    let alias = parse_loop_distill_args(&to_vec(&[
        "--scratch",
        "--nar-mode",
        "block-diffusion-exact",
    ]))
    .expect("valid alias")
    .expect("not help");
    assert_eq!(alias.nar_mode, super::args::NarCliMode::DiffusionExact);
}

#[test]
fn parse_loop_distill_routing_lr_mult_and_validation() {
    let default = parse_loop_distill_args(&to_vec(&["--scratch"]))
        .expect("default")
        .expect("not help");
    assert!((default.routing_lr_mult - 1.0).abs() < 1e-12);

    let custom = parse_loop_distill_args(&to_vec(&["--scratch", "--routing-lr-mult", "5.0"]))
        .expect("valid routing-lr-mult")
        .expect("not help");
    assert!((custom.routing_lr_mult - 5.0).abs() < 1e-12);

    for bad in ["0", "-1.5", "NaN", "inf"] {
        assert!(
            parse_loop_distill_args(&to_vec(&["--scratch", "--routing-lr-mult", bad]))
                .expect_err(&format!("invalid routing-lr-mult '{bad}' must fail"))
                .contains("> 0")
        );
    }
}

#[test]
fn parse_loop_distill_freeze_routed_experts_and_general_anchor_flags() {
    let default = parse_loop_distill_args(&to_vec(&["--scratch"]))
        .expect("default")
        .expect("not help");
    assert!(!default.freeze_routed_experts);
    assert_eq!(default.general_anchor_every, 0);
    assert!((default.general_anchor_weight - 0.5).abs() < 1e-12);

    let custom = parse_loop_distill_args(&to_vec(&[
        "--scratch",
        "--freeze-routed-experts",
        "--general-anchor-every",
        "3",
        "--general-anchor-weight",
        "1.25",
    ]))
    .expect("valid flags")
    .expect("not help");
    assert!(custom.freeze_routed_experts);
    assert_eq!(custom.general_anchor_every, 3);
    assert!((custom.general_anchor_weight - 1.25).abs() < 1e-12);

    for bad in ["0", "-0.5", "NaN", "inf"] {
        assert!(
            parse_loop_distill_args(&to_vec(&["--scratch", "--general-anchor-weight", bad]))
                .expect_err(&format!("invalid general-anchor-weight '{bad}' must fail"))
                .contains("> 0")
        );
    }
    assert!(
        parse_loop_distill_args(&to_vec(&["--scratch", "--general-anchor-every", "-1"])).is_err()
    );
}

#[test]
fn parse_loop_distill_moh_skip_first_and_last() {
    let default = parse_loop_distill_args(&to_vec(&["--scratch"]))
        .expect("default")
        .expect("not help");
    assert_eq!(default.moh_skip_first, 0);
    assert_eq!(default.moh_skip_last, 0);

    let custom = parse_loop_distill_args(&to_vec(&[
        "--scratch",
        "--moh-skip-first",
        "2",
        "--moh-skip-last",
        "3",
    ]))
    .expect("valid skip flags")
    .expect("not help");
    assert!(custom.moh_enabled);
    assert_eq!(custom.moh_skip_first, 2);
    assert_eq!(custom.moh_skip_last, 3);

    let mut base = CausalLmConfig::tiny_scratch(259);
    base.num_attention_heads = 16;
    base.num_key_value_heads = 8;
    let moh = build_moh_config(&custom, &base)
        .expect("valid moh config")
        .expect("moh enabled");
    assert_eq!(moh.skip_first_layers, 2);
    assert_eq!(moh.skip_last_layers, 3);

    assert!(parse_loop_distill_args(&to_vec(&["--scratch", "--moh-skip-first", "-1"])).is_err());
    assert!(parse_loop_distill_args(&to_vec(&["--scratch", "--moh-skip-last", "abc"])).is_err());
    assert!(parse_loop_distill_args(&to_vec(&[
        "--scratch",
        "--moh-skip-first",
        "1",
        "--moh-skip-first=2"
    ]))
    .is_err());
    let zero_skip = parse_loop_distill_args(&to_vec(&[
        "--scratch",
        "--moh-skip-first",
        "0",
        "--moh-skip-last",
        "0",
    ]))
    .expect("zero skip")
    .expect("not help");
    assert!(
        !zero_skip.moh_enabled,
        "0 skip must not implicitly enable MoH"
    );
}
