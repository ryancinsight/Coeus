use crate::{prepare_generate_inputs, write_line};
use coeus_llm::continual::AnswerEvalSuite;
use coeus_llm::distill::{GrpoPrompt, GrpoVerifierKind};
use coeus_llm::pipeline::LoadedTokenizer;
#[cfg(feature = "metal")]
use coeus_llm::{BlockNarConfig, GenerationConfig, LoopedQ4FusedMetalLm, QuantScheme};
use coeus_llm::{ChatRole, ChatTemplate, ChatTurn, LoopedCausalLm, Tokenizer};

pub(crate) fn loop_distill_domain_corpus() -> Vec<Vec<ChatTurn>> {
    // Non-leaked multi-domain curriculum: NONE of these 10 prompts overlap with
    // the 6 held-out probes in `AnswerEvalSuite::atlas_default()`.
    let pairs: &[(&str, &str)] = &[
        (
            "Give the normal-incidence acoustic intensity reflection coefficient R between media of impedances Z1 and Z2.",
            "At normal incidence, the intensity reflection coefficient is R = ((Z2 - Z1) / (Z2 + Z1))², and the intensity transmission coefficient is T = 1 - R.",
        ),
        (
            "How does ultrasonic attenuation in soft tissue vary with frequency f?",
            "Attenuation follows a power law α(f) = α_0 * f^y (typically y ≈ 1.0 to 1.3 in soft tissue), commonly approximated linearly as roughly 0.5 dB/(cm·MHz) for diagnostic ultrasound.",
        ),
        (
            "What thickness d gives the fundamental thickness-mode resonance of a piezoelectric ultrasound transducer element at frequency f_0?",
            "A half-wavelength piezoelectric plate resonates at d = λ / 2 = c / (2 * f_0), where c is the longitudinal sound speed inside the piezoelectric material.",
        ),
        (
            "Write the Westervelt equation governing finite-amplitude nonlinear ultrasound propagation.",
            "∇²p - (1 / c_0²) ∂²p/∂t² + (δ / c_0⁴) ∂³p/∂t³ + (β / (ρ_0 c_0⁴)) ∂²(p²)/∂t² = 0, where δ is acoustic diffusivity and β is the nonlinearity coefficient.",
        ),
        (
            "State Snell's law for acoustic wave refraction at an interface between media with sound speeds c_1 and c_2.",
            "sin(θ_i) / c_1 = sin(θ_t) / c_2, where θ_i is the incident angle and θ_t is the transmitted angle measured from the interface normal.",
        ),
        (
            "What is the ultrasound Doppler frequency shift Δf for a scatterer moving at velocity v at angle θ to the beam?",
            "Δf = (2 * f_0 * v * cos(θ)) / c, where f_0 is the transmit frequency and c is the speed of sound in tissue.",
        ),
        (
            "What physical quantity does the ultrasound Thermal Index (TI) estimate?",
            "TI is the ratio of emitted acoustic power to the power required to raise tissue temperature by 1 °C under steady-state exposure, estimating thermal heating risk.",
        ),
        (
            "Summarize Pennes' bioheat equation for modeling temperature evolution during focused ultrasound therapy.",
            "ρ c_t ∂T/∂t = ∇·(k ∇T) - w_b c_b (T - T_a) + Q_ac, balancing conduction, blood perfusion cooling, and deposited acoustic heat Q_ac.",
        ),
        (
            "What is the difference between `Send` and `Sync` marker traits in Rust?",
            "`Send` permits transferring ownership of a value across threads, while `Sync` permits sharing immutable references `&T` across threads concurrently (`T: Sync` iff `&T: Send`).",
        ),
        (
            "Write a standalone Rust function `pub fn sum_squares(xs: &[f32]) -> f32` using iterators with no external crates.",
            "```rust\npub fn sum_squares(xs: &[f32]) -> f32 {\n    xs.iter().map(|&x| x * x).sum()\n}\n```",
        ),
    ];
    pairs
        .iter()
        .map(|&(u, a)| {
            vec![
                ChatTurn {
                    role: ChatRole::User,
                    content: u.to_owned(),
                    reasoning: None,
                },
                ChatTurn {
                    role: ChatRole::Assistant,
                    content: a.to_owned(),
                    reasoning: None,
                },
            ]
        })
        .collect()
}

pub(crate) fn loop_distill_grpo_prompts() -> Vec<GrpoPrompt> {
    // Non-leaked verifiable-reward RL prompts distinct from `AnswerEvalSuite::atlas_default()`.
    let specs: &[(&str, &str, &str, &str)] = &[
        (
            "ultrasound_reflection",
            "ultrasound",
            "Give the normal-incidence acoustic intensity reflection coefficient R between impedances Z1 and Z2.",
            "z2",
        ),
        (
            "ultrasound_attenuation",
            "ultrasound",
            "What approximate linear attenuation coefficient in soft tissue is commonly quoted in dB/(cm*MHz)?",
            "db",
        ),
        (
            "ultrasound_piezo_thickness",
            "ultrasound",
            "What thickness d in terms of wavelength lambda gives fundamental piezoelectric resonance?",
            "lambda",
        ),
        (
            "physics_doppler_shift",
            "physics",
            "Name the effect and formula for the frequency shift of ultrasound reflected from moving blood.",
            "doppler",
        ),
        (
            "rust_send_sync",
            "rust",
            "Which Rust marker trait permits transferring ownership of a value across threads?",
            "send",
        ),
        (
            "rust_slice_borrow",
            "rust",
            "What borrowed view type `&[T]` lets a Rust function read contiguous elements without allocating?",
            "slice",
        ),
    ];
    specs
        .iter()
        .map(|&(id, domain, prompt, needle)| GrpoPrompt {
            id: id.to_owned(),
            prompt: prompt.to_owned(),
            domain: domain.to_owned(),
            verifier: GrpoVerifierKind::ExactSubstring(needle.to_owned()),
        })
        .collect()
}

pub(crate) fn run_looped_eval_answers<B>(
    label: &str,
    model: &LoopedCausalLm<f32, B>,
    tokenizer: &LoadedTokenizer,
    template: ChatTemplate,
    max_new_tokens_override: Option<usize>,
    scratch: bool,
) -> Result<usize, String>
where
    B: coeus_ops::BackendOps<f32>
        + coeus_nn::SdpAttentionDispatch<f32>
        + coeus_ops::AttentionOps<f32>
        + coeus_ops::RotateHalfOps<f32>
        + coeus_ops::RandomInitOps<f32>
        + coeus_ops::CatOps<f32>
        + coeus_ops::EmbeddingOps<f32>
        + coeus_ops::BatchControlOps
        + Default
        + 'static,
{
    let suites = [
        ("domain", AnswerEvalSuite::atlas_default()),
        ("non-reinforced", AnswerEvalSuite::general_retention()),
    ];
    let mut domain_passed = 0usize;
    for (suite_name, suite) in &suites {
        let mut passed_count = 0usize;
        let mut sum_tok_s = 0.0_f64;
        let mut sum_loops = 0.0_f64;
        let mut sum_skip = 0.0_f64;
        write_line(&format!(
            "--- {label} eval-answers [{suite_name}] (f32) ---"
        ))
        .map_err(|e| e.to_string())?;
        for probe in &suite.probes {
            let cap = if scratch {
                16
            } else {
                max_new_tokens_override.unwrap_or(probe.max_new_tokens)
            };
            let (p_ids, g_cfg) =
                prepare_generate_inputs(tokenizer, &probe.prompt, cap, 0.0, 1.0, template);
            let g = model.generate_with_metrics(&p_ids, &g_cfg, 256)?;
            let txt = tokenizer.decode(&g.token_ids);
            let (passed, _final_ans, failures) =
                coeus_llm::continual::eval::score_answer_probe(probe, &txt);
            if passed {
                passed_count += 1;
            }
            sum_tok_s += g.tok_per_sec;
            sum_loops += g.avg_loops_per_token;
            sum_skip += g.mod_tokens_skipped_pct;
            let status = if passed { "PASS" } else { "FAIL" };
            let detail = if passed {
                String::new()
            } else {
                format!(" | why: {}", failures.join("; "))
            };
            write_line(&format!(
                "  [{status}] {} ({:?}) | {:.1} tok/s | loops={:.2} hist={:?} mod_skip={:.1}%{detail}\n    output: {:?}",
                probe.id,
                probe.domain,
                g.tok_per_sec,
                g.avg_loops_per_token,
                g.loop_exit_histogram,
                g.mod_tokens_skipped_pct,
                txt
            ))
            .map_err(|e| e.to_string())?;
        }
        let n = suite.probes.len().max(1) as f64;
        write_line(&format!(
            "{label} eval-answers [{suite_name}] (f32): {passed_count}/{} | mean_tok/s={:.1} mean_loops={:.2} mean_mod_skip={:.1}%",
            suite.probes.len(),
            sum_tok_s / n,
            sum_loops / n,
            sum_skip / n
        ))
        .map_err(|e| e.to_string())?;
        if *suite_name == "domain" {
            domain_passed = passed_count;
        }
    }
    Ok(domain_passed)
}

#[cfg(feature = "metal")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_looped_quant_eval_and_bench<B>(
    label: &str,
    model: &LoopedCausalLm<f32, B>,
    scheme: QuantScheme,
    tokenizer: &LoadedTokenizer,
    prompt_ids: &[usize],
    gen_cfg: &GenerationConfig,
    batch_size: usize,
    eval_answers: bool,
    template: ChatTemplate,
    max_new_tokens_override: Option<usize>,
    scratch: bool,
    nar_spec: Option<(BlockNarConfig, bool)>,
) -> Result<(), String>
where
    B: coeus_nn::SdpAttentionDispatch<f32>
        + coeus_ops::RotateHalfOps<f32>
        + coeus_ops::CatOps<f32>
        + coeus_ops::EmbeddingOps<f32>
        + Default
        + 'static,
{
    let dtype_label = match scheme {
        QuantScheme::Q4Group64 => "q4",
        QuantScheme::Q4MixedQ8 => "q4-q8",
        QuantScheme::Q8Group64 => "q8",
    };
    coeus_metal::clear_metal_bind_group_cache().map_err(|e| e.to_string())?;
    let q_model = LoopedQ4FusedMetalLm::from_looped_causal_lm_with_scheme(model, scheme, false)?;
    let ws = q_model.weight_stats();
    write_line(&format!(
        "=== {label} LoopedQ4FusedMetalLm ({dtype_label}, kv_caches={}) ===\n  {dtype_label}_linear={:.1}MB ({:.2}x vs {:.1}MB F16, {:.2} bpw), total_gpu={:.1}MB",
        q_model.num_kv_caches(),
        (ws.linear_q4_bytes as f64) / 1e6,
        ws.linear_compression_ratio,
        (ws.linear_f16_bytes as f64) / 1e6,
        ws.bits_per_linear_weight,
        (ws.total_device_bytes as f64) / 1e6,
    ))
    .map_err(|e| e.to_string())?;

    let b1 = q_model.generate_with_metrics(prompt_ids, gen_cfg)?;
    let b1_text = tokenizer.decode(&b1.generation.tokens);
    let b1_tele = crate::format_quant_telemetry(dtype_label, &b1.telemetry);
    write_line(&format!(
        "{label} ({dtype_label}, B=1): tok/s={:.1} prefill_ms={:.1} decode_ms={:.1} tokens={} avg_loops={:.2} hist={:?} | {b1_tele}\n  output: {:?}",
        b1.generation.tok_per_sec,
        b1.generation.prefill_ms,
        b1.generation.decode_ms,
        b1.generation.tokens.len(),
        b1.avg_loops_per_token,
        b1.loop_exit_histogram,
        b1_text
    ))
    .map_err(|e| e.to_string())?;

    if batch_size > 1 {
        let prompts: Vec<&[usize]> = vec![prompt_ids; batch_size];
        // Warm up workspace + bind-group cache once so steady-state metrics reflect
        // sustained serving throughput.
        let _ = q_model.generate_batched_with_metrics(&prompts, gen_cfg)?;
        let out = q_model.generate_batched_with_metrics(&prompts, gen_cfg)?;
        let tele = crate::format_quant_telemetry(dtype_label, &out.telemetry);
        write_line(&format!(
            "{label} ({dtype_label}, B={batch_size}): agg_tok/s={:.1} step_ms={:.2} prefill_ms={:.1} decode_ms={:.1} total_decode_tokens={} avg_loops={:.2} | {tele}",
            out.aggregate_tok_per_sec,
            out.step_ms,
            out.prefill_ms,
            out.decode_ms,
            out.total_decode_tokens,
            out.avg_loops_per_step,
        ))
        .map_err(|e| e.to_string())?;
    }

    if eval_answers {
        let suites = [
            ("domain", AnswerEvalSuite::atlas_default()),
            ("non-reinforced", AnswerEvalSuite::general_retention()),
        ];
        for (suite_name, suite) in &suites {
            let mut passed_count = 0usize;
            let mut sum_tok_s = 0.0_f64;
            let mut sum_loops = 0.0_f64;
            write_line(&format!(
                "--- {label} eval-answers [{suite_name}] ({dtype_label}, LoopedQ4FusedMetalLm) ---"
            ))
            .map_err(|e| e.to_string())?;
            for probe in &suite.probes {
                let cap = if scratch {
                    16
                } else {
                    max_new_tokens_override.unwrap_or(probe.max_new_tokens)
                };
                let (p_ids, g_cfg) =
                    prepare_generate_inputs(tokenizer, &probe.prompt, cap, 0.0, 1.0, template);
                let g = q_model.generate_with_metrics(&p_ids, &g_cfg)?;
                let txt = tokenizer.decode(&g.generation.tokens);
                let (passed, _final_ans, failures) =
                    coeus_llm::continual::eval::score_answer_probe(probe, &txt);
                if passed {
                    passed_count += 1;
                }
                sum_tok_s += g.generation.tok_per_sec;
                sum_loops += g.avg_loops_per_token;
                let status = if passed { "PASS" } else { "FAIL" };
                let detail = if passed {
                    String::new()
                } else {
                    format!(" | why: {}", failures.join("; "))
                };
                write_line(&format!(
                    "  [{status}] {} ({:?}) | {:.1} tok/s | tokens={} loops={:.2} hist={:?}{detail}\n    output: {:?}",
                    probe.id,
                    probe.domain,
                    g.generation.tok_per_sec,
                    g.generation.tokens.len(),
                    g.avg_loops_per_token,
                    g.loop_exit_histogram,
                    txt
                ))
                .map_err(|e| e.to_string())?;
            }
            let n = suite.probes.len().max(1) as f64;
            write_line(&format!(
                "{label} eval-answers [{suite_name}] ({dtype_label}): {passed_count}/{} | mean_tok/s={:.1} mean_loops={:.2}",
                suite.probes.len(),
                sum_tok_s / n,
                sum_loops / n
            ))
            .map_err(|e| e.to_string())?;
        }
    }

    if let Some((nc, verified_diffusion)) = nar_spec {
        let is_exact_mode = verified_diffusion || nc.mode == coeus_llm::BlockNarMode::JacobiExact;
        let run_nar = |p: &[usize], gc: &GenerationConfig| {
            if verified_diffusion {
                q_model.generate_block_diffusion_verified_with_metrics(p, gc, &nc)
            } else {
                q_model.generate_block_nar_with_metrics(p, gc, &nc)
            }
        };
        let nar = run_nar(prompt_ids, gen_cfg)?;
        let nar_txt = tokenizer.decode(&nar.generation.tokens);
        let nar_tele = crate::format_quant_telemetry(dtype_label, &nar.telemetry);
        let mode_lbl = if verified_diffusion {
            "diffusion-exact"
        } else {
            match nc.mode {
                coeus_llm::BlockNarMode::JacobiExact => "jacobi",
                coeus_llm::BlockNarMode::BlockDiffusion => "block-diffusion",
            }
        };
        write_line(&format!(
            "{label} NAR ({mode_lbl}, K={}, {dtype_label}, B=1): tok/s={:.1} prefill_ms={:.1} decode_ms={:.1} tokens={} steps={} tok/step={:.2} accept={:.1}% avg_loops={:.2} | {nar_tele}\n  output: {:?}",
            nc.block_size,
            nar.generation.tok_per_sec,
            nar.generation.prefill_ms,
            nar.generation.decode_ms,
            nar.generation.tokens.len(),
            nar.block_steps,
            nar.mean_tokens_per_step,
            nar.acceptance_rate * 100.0,
            nar.avg_loops_per_step,
            nar_txt
        ))
        .map_err(|e| e.to_string())?;
        if eval_answers {
            let suites = [
                ("domain", AnswerEvalSuite::atlas_default()),
                ("non-reinforced", AnswerEvalSuite::general_retention()),
            ];
            for (suite_name, suite) in &suites {
                let mut nar_passed = 0usize;
                let mut sum_tps = 0.0_f64;
                let mut sum_tok_step = 0.0_f64;
                let mut sum_accept = 0.0_f64;
                let mut exact_parity = 0usize;
                write_line(&format!(
                    "--- {label} eval-answers [{suite_name}] NAR ({mode_lbl}, K={}, {dtype_label}) ---",
                    nc.block_size
                ))
                .map_err(|e| e.to_string())?;
                for probe in &suite.probes {
                    let cap = if scratch {
                        16
                    } else {
                        max_new_tokens_override.unwrap_or(probe.max_new_tokens)
                    };
                    let (p_ids, g_cfg) =
                        prepare_generate_inputs(tokenizer, &probe.prompt, cap, 0.0, 1.0, template);
                    let ar_ref = if is_exact_mode {
                        Some(q_model.generate_with_metrics(&p_ids, &g_cfg)?)
                    } else {
                        None
                    };
                    let g = run_nar(&p_ids, &g_cfg)?;
                    if let Some(ref ar) = ar_ref {
                        if ar.generation.tokens == g.generation.tokens {
                            exact_parity += 1;
                        }
                    }
                    let txt = tokenizer.decode(&g.generation.tokens);
                    let (passed, _final_ans, failures) =
                        coeus_llm::continual::eval::score_answer_probe(probe, &txt);
                    if passed {
                        nar_passed += 1;
                    }
                    sum_tps += g.generation.tok_per_sec;
                    sum_tok_step += g.mean_tokens_per_step;
                    sum_accept += g.acceptance_rate;
                    let status = if passed { "PASS" } else { "FAIL" };
                    let detail = if passed {
                        String::new()
                    } else {
                        format!(" | why: {}", failures.join("; "))
                    };
                    let parity_tag = ar_ref
                        .as_ref()
                        .map(|ar| {
                            if ar.generation.tokens == g.generation.tokens {
                                " | parity=EXACT"
                            } else {
                                " | parity=DIFF"
                            }
                        })
                        .unwrap_or("");
                    write_line(&format!(
                        "  [{status}] {} ({:?}) | {:.1} tok/s | tokens={} steps={} tok/step={:.2} accept={:.1}%{parity_tag}{detail}\n    output: {:?}",
                        probe.id,
                        probe.domain,
                        g.generation.tok_per_sec,
                        g.generation.tokens.len(),
                        g.block_steps,
                        g.mean_tokens_per_step,
                        g.acceptance_rate * 100.0,
                        txt
                    ))
                    .map_err(|e| e.to_string())?;
                }
                let n = suite.probes.len().max(1) as f64;
                let parity_summary = if is_exact_mode {
                    format!(" exact_parity={exact_parity}/{}", suite.probes.len())
                } else {
                    String::new()
                };
                write_line(&format!(
                    "{label} eval-answers [{suite_name}] NAR ({mode_lbl}, K={}, {dtype_label}): {nar_passed}/{} | mean_tok/s={:.1} mean_tok/step={:.2} mean_accept={:.1}%{parity_summary}",
                    nc.block_size,
                    suite.probes.len(),
                    sum_tps / n,
                    sum_tok_step / n,
                    (sum_accept / n) * 100.0,
                ))
                .map_err(|e| e.to_string())?;
            }
        }
    }

    Ok(())
}
