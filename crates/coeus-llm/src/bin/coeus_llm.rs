//! Command-line interface for Coeus LLM inspection, conversation ingestion,
//! verification, scratch distillation demos, and generation.

use coeus_autograd::DivergenceKind;
use coeus_core::MoiraiBackend;
use coeus_llm::continual::ingest::import_antigravity_transcript_with_limit;
use coeus_llm::continual::{
    evaluate_answer_suite, import_chatgpt_export, import_claude_export, import_gemini_export,
    import_markdown_log, mine_atlas_corpus, verify_conversation_record, AnswerEvalReport,
    AnswerEvalSuite, BenchmarkSuite, ConversationRecord, PromotionDecision, PromotionGate,
    ReplayBuffer,
};
use coeus_llm::distill::{
    extract_teacher_topk_logits, extract_teacher_topk_logits_chunked_with_lskd,
    DistillationTrainer, DivergenceSchedule, GrpoConfig, GrpoPrompt, GrpoTrainer, GrpoVerifierKind,
    HiddenDistillProjectors, HybridDistillationConfig, TeacherExampleRecord, TeacherShardReader,
    TeacherShardWriter, TrainerConfig, TrainingSample,
};
use coeus_llm::pipeline::{
    load_tokenizer, run_continual_distillation_cycle, split_train_and_benchmark,
    ContinualRunConfig, ContinualRunOutcome, LoadedTokenizer,
};
use coeus_llm::{
    generate, generate_speculative_with_metrics, generate_with_metrics, ByteTokenizer, CausalLm,
    CausalLmConfig, ChatRole, ChatTemplate, ChatTurn, GenerationConfig, GenerationOutput,
    LoopInitStrategy, LoopedCausalLm, LoopedConfig, LoopedDistillSample, LoopedDistillTrainer,
    ModConfig, MolConfig, SpeculativeConfig, Tokenizer,
};
use coeus_nn::LoraConfig;
use coeus_tensor::{inspect_safetensors, StateLimits};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

fn write_line(msg: &str) -> std::io::Result<()> {
    let mut out = std::io::stdout().lock();
    out.write_all(msg.as_bytes())?;
    out.write_all(b"\n")?;
    out.flush()
}

fn run_inspect_safetensors(path: &Path) -> Result<(), String> {
    let header =
        inspect_safetensors(path, StateLimits::large_model()).map_err(|e| e.to_string())?;
    write_line(&format!(
        "Safetensors: {} tensors | header={} bytes | data={} bytes",
        header.tensors.len(),
        header.header_len,
        header.data_len
    ))
    .map_err(|e| e.to_string())?;
    for (name, entry) in header.tensors.iter().take(20) {
        write_line(&format!("  {name}: {} {:?}", entry.dtype, entry.shape))
            .map_err(|e| e.to_string())?;
    }
    if header.tensors.len() > 20 {
        write_line(&format!(
            "  ... (showing 20 of {} tensors)",
            header.tensors.len()
        ))
        .map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn run_ingest(
    format: &str,
    input: &Path,
    output_jsonl: &Path,
    check_rustc: bool,
    max_files: usize,
) -> Result<(), String> {
    let mut records = match format {
        "antigravity" => import_antigravity_transcript_with_limit(input, max_files),
        "markdown" => import_markdown_log(input),
        "claude" => import_claude_export(input),
        "chatgpt" => import_chatgpt_export(input),
        "gemini" => import_gemini_export(input),
        "atlas" => {
            let repo_name = input
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("atlas");
            mine_atlas_corpus(input, repo_name, max_files)
        }
        other => return Err(format!("unknown ingest format '{other}'")),
    }
    .map_err(|e| e.to_string())?;

    let mut buffer = if output_jsonl.exists() {
        ReplayBuffer::load_jsonl(output_jsonl).map_err(|e| e.to_string())?
    } else {
        ReplayBuffer::new()
    };
    let before = buffer.len();
    let imported = records.len();
    let mut failed = 0usize;
    for rec in &mut records {
        verify_conversation_record(rec, check_rustc);
        if matches!(
            rec.verification,
            coeus_llm::continual::VerificationStatus::Failed { .. }
        ) {
            failed += 1;
        }
        buffer.push(rec.clone());
    }
    let added = buffer.len().saturating_sub(before);
    buffer.save_jsonl(output_jsonl).map_err(|e| e.to_string())?;
    write_line(&format!(
        "Processed {imported} records from {} (added={added}, rejected={failed}, skipped_dup={}) -> replay buffer ({} total, domains={:?})",
        input.display(),
        imported.saturating_sub(added + failed),
        buffer.len(),
        buffer.domain_counts()
    ))
    .map_err(|e| e.to_string())
}

fn scratch_demo_turns() -> Vec<ChatTurn> {
    vec![
        ChatTurn {
            role: ChatRole::User,
            content: "State the Westervelt equation in nonlinear ultrasound.".to_owned(),
            reasoning: None,
        },
        ChatTurn {
            role: ChatRole::Assistant,
            content: "del^2 p - (1/c0^2) d^2p/dt^2 + (delta/c0^4) d^3p/dt^3 + (beta/(rho0 c0^4)) d^2(p^2)/dt^2 = 0".to_owned(),
            reasoning: None,
        },
    ]
}

fn scratch_demo_trainer_config() -> TrainerConfig {
    TrainerConfig {
        learning_rate: 5e-3,
        min_learning_rate: 5e-4,
        warmup_steps: 2,
        total_steps: 10,
        loss: HybridDistillationConfig {
            ce_weight: 0.4,
            kd_weight: 0.6,
            anchor_kl_weight: 0.05,
            temperature: 2.0,
            divergence: DivergenceKind::ForwardKl,
            chunk_tokens: 64,
            ..HybridDistillationConfig::default()
        },
        ..TrainerConfig::default()
    }
}

fn build_scratch_demo_sample(
    enc: coeus_llm::EncodedConversation,
    top_ids: Vec<u32>,
    top_lps: Vec<f32>,
) -> TrainingSample {
    TrainingSample {
        input_ids: enc.input_ids,
        target_ids: enc.target_ids,
        assistant_mask: enc.assistant_mask,
        teacher_top_ids: Some(top_ids),
        teacher_top_logprobs: Some(top_lps),
        top_k: 16,
        teacher_temperature: Some(2.0),
        teacher_logit_standardized: Some(false),
    }
}

fn build_scratch_demo_prompt(tok: &ByteTokenizer) -> Vec<usize> {
    let mut prompt = vec![ByteTokenizer::BOS];
    prompt.extend(tok.encode("USR: State the Westervelt equation.\nAST: "));
    prompt
}

fn run_scratch_demo_on<B>(device_label: &str) -> Result<(), String>
where
    B: coeus_ops::BackendOps<f32>
        + coeus_ops::AttentionOps<f32>
        + coeus_ops::RotateHalfOps<f32>
        + coeus_ops::RandomInitOps<f32>
        + coeus_ops::OptimizerOps<f32>
        + coeus_ops::CatOps<f32>
        + coeus_ops::EmbeddingOps<f32>
        + coeus_ops::BatchControlOps
        + Default
        + 'static,
{
    let tok = ByteTokenizer;
    let cfg = CausalLmConfig::tiny_scratch(tok.vocab_size());
    let teacher = CausalLm::<f32, B>::new(cfg.clone(), 101)?;
    let mut student = CausalLm::<f32, B>::new(cfg, 202)?;
    student.inject_lora(
        &LoraConfig {
            rank: 8,
            alpha: 16.0,
            dropout: 0.0,
            ..LoraConfig::default()
        },
        303,
    )?;

    let turns = scratch_demo_turns();
    let enc = ChatTemplate::Plain.encode_conversation(&turns, &tok);
    let (top_ids, top_lps) = extract_teacher_topk_logits(&teacher, &enc.input_ids, 16, 2.0)?;
    let sample = build_scratch_demo_sample(enc, top_ids, top_lps);

    let mut trainer = DistillationTrainer::new(&student, scratch_demo_trainer_config())?;

    write_line(&format!(
        "Scratch LoRA distillation demo (device={device_label}): trainable_params={}",
        student.trainable_param_count()
    ))
    .map_err(|e| e.to_string())?;

    for _ in 0..8 {
        let m = trainer.train_step(&mut student, std::slice::from_ref(&sample))?;
        write_line(&format!(
            "  step {:02} | loss={:.4} | grad_norm={:.4} | lr={:.5}",
            m.step, m.loss, m.grad_norm, m.learning_rate
        ))
        .map_err(|e| e.to_string())?;
    }

    let prompt = build_scratch_demo_prompt(&tok);
    let out_ids = generate(
        &student,
        &prompt,
        &GenerationConfig {
            max_new_tokens: 16,
            temperature: 0.0,
            ..GenerationConfig::default()
        },
    )?;
    write_line(&format!("Sample greedy output: {:?}", tok.decode(&out_ids)))
        .map_err(|e| e.to_string())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DeviceKind {
    Cpu,
    Metal,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DtypeKind {
    F32,
    F16,
    Q4,
    Q8,
}

fn parse_dtype_value(val: &str) -> Result<DtypeKind, String> {
    match val {
        "f32" => Ok(DtypeKind::F32),
        "f16" => Ok(DtypeKind::F16),
        "q4" => Ok(DtypeKind::Q4),
        "q8" => Ok(DtypeKind::Q8),
        "" => Err("missing value for --dtype (expected 'f32', 'f16', 'q4', or 'q8')".to_owned()),
        other => Err(format!(
            "unsupported dtype '{other}' (expected 'f32', 'f16', 'q4', or 'q8')"
        )),
    }
}

fn parse_device_value(val: &str) -> Result<DeviceKind, String> {
    match val {
        "cpu" => Ok(DeviceKind::Cpu),
        "metal" => Ok(DeviceKind::Metal),
        "" => Err("missing value for --device (expected 'cpu' or 'metal')".to_owned()),
        other => Err(format!(
            "unsupported device '{other}' (expected 'cpu' or 'metal')"
        )),
    }
}

fn parse_device_flag(extra_args: &[String]) -> Result<Option<DeviceKind>, String> {
    let mut device: Option<DeviceKind> = None;
    let mut i = 0;
    while i < extra_args.len() {
        let arg = extra_args[i].as_str();
        if arg == "--help" || arg == "-h" {
            return Ok(None);
        }
        if arg == "--device" {
            let val = extra_args.get(i + 1).ok_or_else(|| {
                "missing value after --device (expected 'cpu' or 'metal')".to_owned()
            })?;
            if val.starts_with('-') {
                return Err(format!(
                    "missing value after --device before flag '{val}' (expected 'cpu' or 'metal')"
                ));
            }
            if device.is_some() {
                return Err("duplicate --device flag".to_owned());
            }
            device = Some(parse_device_value(val)?);
            i += 2;
        } else if let Some(val) = arg.strip_prefix("--device=") {
            if device.is_some() {
                return Err("duplicate --device flag".to_owned());
            }
            device = Some(parse_device_value(val)?);
            i += 1;
        } else {
            return Err(format!("unknown distill-scratch-demo flag '{arg}'"));
        }
    }
    Ok(Some(device.unwrap_or(DeviceKind::Cpu)))
}

fn run_scratch_demo(device: DeviceKind) -> Result<(), String> {
    match device {
        DeviceKind::Cpu => run_scratch_demo_on::<MoiraiBackend>("cpu"),
        DeviceKind::Metal => {
            #[cfg(feature = "metal")]
            {
                run_scratch_demo_on::<coeus_metal::MetalBackend>("metal")
            }
            #[cfg(not(feature = "metal"))]
            {
                Err("Metal backend not compiled in; rebuild with `--features metal`".to_owned())
            }
        }
    }
}

fn parse_template_value(val: &str) -> Result<ChatTemplate, String> {
    match val {
        "plain" => Ok(ChatTemplate::Plain),
        "chatml" => Ok(ChatTemplate::ChatMl),
        "llama3" => Ok(ChatTemplate::Llama3),
        other => Err(format!(
            "unsupported template '{other}' (expected 'plain', 'chatml', or 'llama3')"
        )),
    }
}

fn split_flag(arg: &str) -> (&str, Option<&str>) {
    match arg.split_once('=') {
        Some((k, v)) => (k, Some(v)),
        None => (arg, None),
    }
}

fn take_raw_value<'a>(
    args: &'a [String],
    i: &mut usize,
    flag: &str,
    inline: Option<&'a str>,
) -> Result<&'a str, String> {
    if let Some(val) = inline {
        if val.is_empty() {
            return Err(format!("missing value for {flag}"));
        }
        *i += 1;
        return Ok(val);
    }
    let val = args
        .get(*i + 1)
        .ok_or_else(|| format!("missing value after {flag}"))?;
    *i += 2;
    Ok(val.as_str())
}

fn take_flag_value<'a>(
    args: &'a [String],
    i: &mut usize,
    flag: &str,
    inline: Option<&'a str>,
) -> Result<&'a str, String> {
    let val = take_raw_value(args, i, flag, inline)?;
    if inline.is_none() && val.starts_with("--") {
        return Err(format!("missing value after {flag} before flag '{val}'"));
    }
    Ok(val)
}

fn parse_pos_usize(raw: &str, flag: &str) -> Result<usize, String> {
    let v: usize = raw
        .parse()
        .map_err(|_| format!("invalid {flag} integer '{raw}'"))?;
    if v == 0 {
        return Err(format!("{flag} must be >= 1, got 0"));
    }
    Ok(v)
}

fn parse_f64_with(
    raw: &str,
    flag: &str,
    constraint: &str,
    predicate: impl FnOnce(f64) -> bool,
) -> Result<f64, String> {
    let v: f64 = raw
        .parse()
        .map_err(|_| format!("invalid {flag} float '{raw}'"))?;
    if !v.is_finite() || !predicate(v) {
        return Err(format!("{flag} must be finite and {constraint}, got {v}"));
    }
    Ok(v)
}

fn set_once<T>(slot: &mut Option<T>, val: T, flag: &str) -> Result<(), String> {
    if slot.is_some() {
        return Err(format!("duplicate {flag} flag"));
    }
    *slot = Some(val);
    Ok(())
}

fn load_jsonl_records(path: &Path) -> Result<Vec<ConversationRecord>, String> {
    let file = std::fs::File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let reader = BufReader::new(file);
    let mut out = Vec::new();
    for (line_no, line) in reader.lines().enumerate() {
        let line = line.map_err(|e| format!("read {}:{}: {e}", path.display(), line_no + 1))?;
        if line.trim().is_empty() {
            continue;
        }
        let rec: ConversationRecord = serde_json::from_str(&line)
            .map_err(|e| format!("parse {}:{}: {e}", path.display(), line_no + 1))?;
        out.push(rec);
    }
    Ok(out)
}

struct PreparedTeacherItem {
    example_id: String,
    input_ids_usize: Vec<usize>,
    input_ids_u32: Vec<u32>,
    target_ids_u32: Vec<u32>,
    assistant_mask: Vec<bool>,
}

fn prepare_teacher_items(
    model_dir: &Path,
    input: &Path,
    seq_cap: usize,
    template: ChatTemplate,
) -> Result<Vec<PreparedTeacherItem>, String> {
    let tokenizer = load_tokenizer(Some(model_dir))?;
    let records = load_jsonl_records(input)?;
    let mut items = Vec::new();
    for rec in &records {
        let enc = template.encode_conversation(&rec.turns, &tokenizer);
        if enc.input_ids.is_empty() {
            continue;
        }
        let take = enc.input_ids.len().min(seq_cap);
        if !enc.assistant_mask[..take].iter().any(|&m| m) {
            continue;
        }
        let inp_u32: Vec<u32> = enc.input_ids[..take]
            .iter()
            .map(|&id| u32::try_from(id).map_err(|_| format!("token id {id} overflows u32")))
            .collect::<Result<_, _>>()?;
        let tgt_u32: Vec<u32> = enc.target_ids[..take]
            .iter()
            .map(|&id| u32::try_from(id).map_err(|_| format!("token id {id} overflows u32")))
            .collect::<Result<_, _>>()?;
        items.push(PreparedTeacherItem {
            example_id: rec.conversation_id.clone(),
            input_ids_usize: enc.input_ids[..take].to_vec(),
            input_ids_u32: inp_u32,
            target_ids_u32: tgt_u32,
            assistant_mask: enc.assistant_mask[..take].to_vec(),
        });
    }
    Ok(items)
}

#[allow(clippy::too_many_arguments)]
fn write_teacher_shards(
    output: &Path,
    items: Vec<PreparedTeacherItem>,
    extracted: Vec<(Vec<u32>, Vec<f32>)>,
    top_k: usize,
    temperature: f64,
    lskd: bool,
    device_label: &str,
) -> Result<(), String> {
    let mut writer = TeacherShardWriter::create(output).map_err(|e| e.to_string())?;
    let mut written = 0usize;
    for (item, (top_ids, top_lps)) in items.into_iter().zip(extracted) {
        writer
            .write_record(&TeacherExampleRecord {
                example_id: item.example_id,
                input_ids: item.input_ids_u32,
                target_ids: item.target_ids_u32,
                assistant_mask: item.assistant_mask,
                temperature,
                top_k,
                top_k_ids: top_ids,
                top_k_logprobs: top_lps,
                logit_standardized: lskd,
            })
            .map_err(|e| e.to_string())?;
        written += 1;
    }
    writer.finish().map_err(|e| e.to_string())?;
    write_line(&format!(
        "Cached {written} teacher examples (device={device_label}, top_k={top_k}, temp={temperature}, lskd={lskd}) -> {}",
        output.display()
    ))
    .map_err(|e| e.to_string())
}

#[allow(clippy::too_many_arguments)]
fn run_cache_teacher_on<B>(
    model_dir: &Path,
    input: &Path,
    output: &Path,
    top_k: usize,
    temperature: f64,
    chunk_tokens: usize,
    max_seq_len: Option<usize>,
    template: Option<ChatTemplate>,
    lskd: bool,
    device_label: &str,
) -> Result<(), String>
where
    B: coeus_ops::BackendOps<f32>
        + coeus_ops::AttentionOps<f32>
        + coeus_ops::RotateHalfOps<f32>
        + coeus_ops::RandomInitOps<f32>
        + coeus_ops::CatOps<f32>
        + coeus_ops::EmbeddingOps<f32>
        + coeus_ops::BatchControlOps
        + Default
        + 'static,
{
    let tokenizer = load_tokenizer(Some(model_dir))?;
    let resolved_template = template.unwrap_or_else(|| tokenizer.suggested_chat_template());
    let teacher = CausalLm::<f32, B>::from_safetensors_dir_inference(model_dir)?;
    let seq_cap = max_seq_len
        .unwrap_or(1024)
        .min(teacher.config.max_position_embeddings)
        .max(1);
    let items = prepare_teacher_items(model_dir, input, seq_cap, resolved_template)?;
    let mut extracted = Vec::with_capacity(items.len());
    for item in &items {
        let pair = extract_teacher_topk_logits_chunked_with_lskd(
            &teacher,
            &item.input_ids_usize,
            top_k,
            temperature,
            chunk_tokens,
            lskd,
            1e-6,
        )?;
        extracted.push(pair);
    }
    write_teacher_shards(
        output,
        items,
        extracted,
        top_k,
        temperature,
        lskd,
        device_label,
    )
}

struct DistillArgs {
    output_dir: PathBuf,
    replay: PathBuf,
    model_dir: Option<PathBuf>,
    teacher_cache: Option<PathBuf>,
    resume_adapter: Option<PathBuf>,
    resume_optim: Option<PathBuf>,
    steps: usize,
    samples_per_step: usize,
    max_seq_len: Option<usize>,
    chunk_tokens: usize,
    gradient_checkpointing: bool,
    use_dora: bool,
    use_lskd: bool,
    jsd_anneal: bool,
    lr: f64,
    rank: usize,
    anchor_kl: f64,
    eval_per_domain: usize,
    template: Option<ChatTemplate>,
    device: DeviceKind,
}

fn parse_distill_args(args: &[String]) -> Result<Option<DistillArgs>, String> {
    let mut output_dir = None;
    let mut replay = None;
    let mut model_dir = None;
    let mut scratch = false;
    let mut teacher_cache = None;
    let mut resume_adapter = None;
    let mut resume_optim = None;
    let mut steps = None;
    let mut samples_per_step = None;
    let mut max_seq_len = None;
    let mut chunk_tokens = None;
    let mut gradient_checkpointing = false;
    let mut use_dora = false;
    let mut use_lskd = false;
    let mut jsd_anneal = false;
    let mut lr = None;
    let mut rank = None;
    let mut anchor_kl = None;
    let mut eval_per_domain = None;
    let mut template = None;
    let mut device = None;

    let mut i = 0;
    while i < args.len() {
        let (flag, inline) = split_flag(args[i].as_str());
        match flag {
            "--help" | "-h" => return Ok(None),
            "--scratch" => {
                if inline.is_some() {
                    return Err("--scratch does not take a value".to_owned());
                }
                if scratch {
                    return Err("duplicate --scratch flag".to_owned());
                }
                scratch = true;
                i += 1;
            }
            "--gradient-checkpointing" => {
                if inline.is_some() {
                    return Err("--gradient-checkpointing does not take a value".to_owned());
                }
                if gradient_checkpointing {
                    return Err("duplicate --gradient-checkpointing flag".to_owned());
                }
                gradient_checkpointing = true;
                i += 1;
            }
            "--dora" => {
                if inline.is_some() {
                    return Err("--dora does not take a value".to_owned());
                }
                if use_dora {
                    return Err("duplicate --dora flag".to_owned());
                }
                use_dora = true;
                i += 1;
            }
            "--lskd" => {
                if inline.is_some() {
                    return Err("--lskd does not take a value".to_owned());
                }
                if use_lskd {
                    return Err("duplicate --lskd flag".to_owned());
                }
                use_lskd = true;
                i += 1;
            }
            "--jsd-anneal" => {
                if inline.is_some() {
                    return Err("--jsd-anneal does not take a value".to_owned());
                }
                if jsd_anneal {
                    return Err("duplicate --jsd-anneal flag".to_owned());
                }
                jsd_anneal = true;
                i += 1;
            }
            "--output-dir" => {
                set_once(
                    &mut output_dir,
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
            "--model-dir" => {
                set_once(
                    &mut model_dir,
                    PathBuf::from(take_flag_value(args, &mut i, flag, inline)?),
                    flag,
                )?;
            }
            "--teacher-cache" => {
                set_once(
                    &mut teacher_cache,
                    PathBuf::from(take_flag_value(args, &mut i, flag, inline)?),
                    flag,
                )?;
            }
            "--resume-adapter" => {
                set_once(
                    &mut resume_adapter,
                    PathBuf::from(take_flag_value(args, &mut i, flag, inline)?),
                    flag,
                )?;
            }
            "--resume-optim" => {
                set_once(
                    &mut resume_optim,
                    PathBuf::from(take_flag_value(args, &mut i, flag, inline)?),
                    flag,
                )?;
            }
            "--steps" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(&mut steps, parse_pos_usize(raw, flag)?, flag)?;
            }
            "--samples-per-step" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(&mut samples_per_step, parse_pos_usize(raw, flag)?, flag)?;
            }
            "--max-seq-len" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(&mut max_seq_len, parse_pos_usize(raw, flag)?, flag)?;
            }
            "--chunk-tokens" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(&mut chunk_tokens, parse_pos_usize(raw, flag)?, flag)?;
            }
            "--lr" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(
                    &mut lr,
                    parse_f64_with(raw, flag, "> 0", |v| v > 0.0)?,
                    flag,
                )?;
            }
            "--rank" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(&mut rank, parse_pos_usize(raw, flag)?, flag)?;
            }
            "--anchor-kl" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(
                    &mut anchor_kl,
                    parse_f64_with(raw, flag, ">= 0", |v| v >= 0.0)?,
                    flag,
                )?;
            }
            "--eval-per-domain" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(&mut eval_per_domain, parse_pos_usize(raw, flag)?, flag)?;
            }
            "--template" => {
                set_once(
                    &mut template,
                    parse_template_value(take_flag_value(args, &mut i, flag, inline)?)?,
                    flag,
                )?;
            }
            "--device" => {
                set_once(
                    &mut device,
                    parse_device_value(take_flag_value(args, &mut i, flag, inline)?)?,
                    flag,
                )?;
            }
            other => return Err(format!("unknown distill flag '{other}'")),
        }
    }
    if model_dir.is_some() && scratch {
        return Err("cannot specify both --model-dir and --scratch".to_owned());
    }
    if model_dir.is_none() && !scratch {
        return Err("distill requires either --model-dir <dir> or --scratch".to_owned());
    }
    if resume_optim.is_some() && resume_adapter.is_none() {
        return Err("--resume-optim requires --resume-adapter".to_owned());
    }
    Ok(Some(DistillArgs {
        output_dir: output_dir.ok_or("missing required --output-dir <dir>")?,
        replay: replay.ok_or("missing required --replay <replay.jsonl>")?,
        model_dir,
        teacher_cache,
        resume_adapter,
        resume_optim,
        steps: steps.unwrap_or(8),
        samples_per_step: samples_per_step.unwrap_or(2),
        max_seq_len,
        chunk_tokens: chunk_tokens.unwrap_or(128),
        gradient_checkpointing,
        use_dora,
        use_lskd,
        jsd_anneal,
        lr: lr.unwrap_or(2e-4),
        rank: rank.unwrap_or(8),
        anchor_kl: anchor_kl.unwrap_or(0.05),
        eval_per_domain: eval_per_domain.unwrap_or(2),
        template,
        device: device.unwrap_or(DeviceKind::Cpu),
    }))
}

struct PreparedDistillInputs {
    train: ReplayBuffer,
    benchmark: BenchmarkSuite,
    teacher_recs: Option<Vec<TeacherExampleRecord>>,
    run_cfg: ContinualRunConfig,
}

fn prepare_distill_inputs(
    args: &DistillArgs,
    resolved_template: ChatTemplate,
    model_max_pos: usize,
) -> Result<PreparedDistillInputs, String> {
    let effective_max_seq_len = args.max_seq_len.unwrap_or(1024).min(model_max_pos).max(1);
    let records = load_jsonl_records(&args.replay)?;
    let split = split_train_and_benchmark(&records, args.eval_per_domain);
    let teacher_recs = match args.teacher_cache {
        Some(ref p) => Some(
            TeacherShardReader::open(p)
                .map_err(|e| e.to_string())?
                .into_records(),
        ),
        None => None,
    };
    let has_teacher = teacher_recs.as_ref().is_some_and(|r| !r.is_empty());
    let run_cfg = ContinualRunConfig {
        output_dir: args.output_dir.clone(),
        template: resolved_template,
        lora: Some(LoraConfig {
            rank: args.rank,
            alpha: (args.rank as f64) * 2.0,
            dropout: 0.0,
            use_dora: args.use_dora,
            ..LoraConfig::default()
        }),
        trainer: TrainerConfig {
            learning_rate: args.lr,
            min_learning_rate: args.lr * 0.1,
            warmup_steps: 1.min(args.steps),
            total_steps: args.steps.max(1),
            loss: HybridDistillationConfig {
                ce_weight: if has_teacher { 0.4 } else { 1.0 },
                kd_weight: if has_teacher { 0.6 } else { 0.0 },
                anchor_kl_weight: args.anchor_kl,
                chunk_tokens: args.chunk_tokens,
                logit_standardize: args.use_lskd,
                ..HybridDistillationConfig::default()
            },
            divergence_schedule: args
                .jsd_anneal
                .then_some(DivergenceSchedule::JsdBetaCosine {
                    start_beta: 0.9,
                    end_beta: 0.1,
                }),
            ..TrainerConfig::default()
        },
        gate: PromotionGate::default(),
        steps: args.steps,
        samples_per_step: args.samples_per_step,
        max_seq_len: effective_max_seq_len,
        seed: 42,
        resume_adapter: args.resume_adapter.clone(),
        resume_optimizer: args.resume_optim.clone(),
    };
    Ok(PreparedDistillInputs {
        train: split.train,
        benchmark: split.benchmark,
        teacher_recs,
        run_cfg,
    })
}

fn report_distill_outcome(outcome: &ContinualRunOutcome, device_label: &str) -> Result<(), String> {
    let status = match outcome.decision {
        PromotionDecision::Promote { mean_nll_delta } => {
            format!("PROMOTED (mean_nll_delta={mean_nll_delta:+.4})")
        }
        PromotionDecision::Reject { ref reasons } => format!("REJECTED ({})", reasons.join("; ")),
    };
    write_line(&format!(
        "Distill complete (device={device_label}, steps={}, base_nll={:.4}, cand_nll={:.4}) -> {status} | manifest={}",
        outcome.metrics.len(),
        outcome.baseline.mean_nll,
        outcome.candidate.mean_nll,
        outcome.manifest_path.display()
    ))
    .map_err(|e| e.to_string())
}

fn run_distill_on<B>(args: &DistillArgs, device_label: &str) -> Result<(), String>
where
    B: coeus_ops::BackendOps<f32>
        + coeus_ops::AttentionOps<f32>
        + coeus_ops::RotateHalfOps<f32>
        + coeus_ops::RandomInitOps<f32>
        + coeus_ops::OptimizerOps<f32>
        + coeus_ops::CatOps<f32>
        + coeus_ops::EmbeddingOps<f32>
        + coeus_ops::BatchControlOps
        + Default
        + 'static,
{
    let tokenizer = load_tokenizer(args.model_dir.as_deref())?;
    let (mut model, base_label) = match args.model_dir {
        Some(ref dir) => (
            // LoRA/DoRA is always active in `run_distill_on`, so load frozen base
            // weights without allocating wasted base GradBuffers.
            CausalLm::<f32, B>::from_safetensors_dir_with_grad(dir, false)?,
            dir.display().to_string(),
        ),
        None => {
            let mut cfg = CausalLmConfig::tiny_scratch(tokenizer.vocab_size());
            cfg.max_position_embeddings = cfg.max_position_embeddings.max(256);
            (CausalLm::<f32, B>::new(cfg, 42)?, "scratch".to_owned())
        }
    };
    if args.gradient_checkpointing {
        model.config.gradient_checkpointing = true;
    }
    let resolved_template = args
        .template
        .unwrap_or_else(|| tokenizer.suggested_chat_template());
    let prepared = prepare_distill_inputs(
        args,
        resolved_template,
        model.config.max_position_embeddings,
    )?;
    let outcome = run_continual_distillation_cycle(
        &mut model,
        &prepared.train,
        &prepared.benchmark,
        prepared.teacher_recs.as_deref(),
        &tokenizer,
        &base_label,
        &prepared.run_cfg,
    )?;
    report_distill_outcome(&outcome, device_label)
}

fn apply_kv_overrides(
    cfg: &mut CausalLmConfig,
    sliding_window: Option<usize>,
    sink_tokens: usize,
    kv_sparse_top_k: Option<usize>,
) {
    if sliding_window.is_some() {
        cfg.sliding_window = sliding_window;
    }
    if sink_tokens > 0 {
        cfg.num_sink_tokens = sink_tokens;
    }
    if kv_sparse_top_k.is_some() {
        cfg.kv_sparse_top_k = kv_sparse_top_k;
    }
}

fn prepare_generate_inputs(
    tokenizer: &LoadedTokenizer,
    prompt_text: &str,
    max_new_tokens: usize,
    temperature: f64,
    repetition_penalty: f64,
    template: ChatTemplate,
) -> (Vec<usize>, GenerationConfig) {
    let mut prompt_ids = Vec::new();
    match template {
        ChatTemplate::Plain => {
            if let Some(bos) = tokenizer.bos_token_id() {
                prompt_ids.push(bos);
            }
            prompt_ids.extend(tokenizer.encode("USR: "));
            prompt_ids.extend(tokenizer.encode(prompt_text));
            prompt_ids.extend(tokenizer.encode("\nAST: "));
        }
        ChatTemplate::ChatMl => {
            prompt_ids.extend(tokenizer.encode("<|im_start|>user\n"));
            prompt_ids.extend(tokenizer.encode(prompt_text));
            prompt_ids.extend(tokenizer.encode("<|im_end|>\n<|im_start|>assistant\n"));
        }
        ChatTemplate::Llama3 => {
            if let Some(bos) = tokenizer.bos_token_id() {
                prompt_ids.push(bos);
            }
            prompt_ids.extend(tokenizer.encode("<|start_header_id|>user<|end_header_id|>\n\n"));
            prompt_ids.extend(tokenizer.encode(prompt_text));
            prompt_ids.extend(
                tokenizer.encode("<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"),
            );
        }
    }
    let mut stop_token_ids = Vec::new();
    if let Some(eos) = tokenizer.eos_token_id() {
        stop_token_ids.push(eos);
    }
    let cfg = GenerationConfig {
        max_new_tokens,
        temperature,
        repetition_penalty,
        stop_token_ids,
        ..GenerationConfig::default()
    };
    (prompt_ids, cfg)
}

fn report_generate_output(
    tokenizer: &LoadedTokenizer,
    out: &GenerationOutput,
    device_label: &str,
    dtype_label: &str,
) -> Result<(), String> {
    write_line(&format!(
        "Generated (device={device_label}, dtype={dtype_label}, tokens={}, prefill_ms={:.1}, decode_tokens={}, decode_ms={:.1}, tok_per_sec={:.2}): {:?}",
        out.tokens.len(),
        out.prefill_ms,
        out.decode_tokens,
        out.decode_ms,
        out.tok_per_sec,
        tokenizer.decode(&out.tokens)
    ))
    .map_err(|e| e.to_string())
}

#[allow(clippy::too_many_arguments)]
fn run_generate_with_model<T, B>(
    model: &CausalLm<T, B>,
    tokenizer: &LoadedTokenizer,
    prompt_text: &str,
    max_new_tokens: usize,
    temperature: f64,
    repetition_penalty: f64,
    template: ChatTemplate,
    speculative_draft: Option<usize>,
    device_label: &str,
    dtype_label: &str,
) -> Result<(), String>
where
    T: coeus_core::Float + coeus_core::FloatElement + coeus_cpu::RealScalar + 'static,
    B: coeus_nn::SdpAttentionDispatch<T>
        + coeus_ops::RotateHalfOps<T>
        + coeus_ops::CatOps<T>
        + coeus_ops::EmbeddingOps<T>
        + coeus_ops::BatchControlOps
        + Default
        + 'static,
{
    let (prompt_ids, gen_cfg) = prepare_generate_inputs(
        tokenizer,
        prompt_text,
        max_new_tokens,
        temperature,
        repetition_penalty,
        template,
    );
    if let Some(draft_k) = speculative_draft {
        let sc = SpeculativeConfig {
            draft_tokens: draft_k,
            ..SpeculativeConfig::default()
        };
        let spec = generate_speculative_with_metrics(model, None, &prompt_ids, &gen_cfg, &sc)?;
        write_line(&format!(
            "Generated (device={device_label}, dtype={dtype_label}, spec_draft={draft_k}, accept={}/{} [{:.1}%], tokens={}, prefill_ms={:.1}, decode_tokens={}, decode_ms={:.1}, tok_per_sec={:.2}): {:?}",
            spec.draft_accepted,
            spec.draft_proposed,
            spec.acceptance_rate * 100.0,
            spec.generation.tokens.len(),
            spec.generation.prefill_ms,
            spec.generation.decode_tokens,
            spec.generation.decode_ms,
            spec.generation.tok_per_sec,
            tokenizer.decode(&spec.generation.tokens)
        ))
        .map_err(|e| e.to_string())
    } else {
        let out = generate_with_metrics(model, &prompt_ids, &gen_cfg)?;
        report_generate_output(tokenizer, &out, device_label, dtype_label)
    }
}

#[allow(clippy::too_many_arguments)]
fn run_generate_f32_on<B>(
    prompt_text: &str,
    model_dir: Option<&Path>,
    adapter: Option<&Path>,
    merge_adapter: bool,
    max_new_tokens: usize,
    temperature: f64,
    repetition_penalty: f64,
    template: Option<ChatTemplate>,
    sliding_window: Option<usize>,
    sink_tokens: usize,
    kv_sparse_top_k: Option<usize>,
    speculative_draft: Option<usize>,
    device_label: &str,
) -> Result<(), String>
where
    B: coeus_nn::SdpAttentionDispatch<f32>
        + coeus_ops::AttentionOps<f32>
        + coeus_ops::RotateHalfOps<f32>
        + coeus_ops::RandomInitOps<f32>
        + coeus_ops::CatOps<f32>
        + coeus_ops::EmbeddingOps<f32>
        + coeus_ops::BatchControlOps
        + Default
        + 'static,
{
    let tokenizer = load_tokenizer(model_dir)?;
    let resolved_template = template.unwrap_or_else(|| tokenizer.suggested_chat_template());
    let mut model = match model_dir {
        Some(dir) => CausalLm::<f32, B>::from_safetensors_dir_inference(dir)?,
        None => CausalLm::<f32, B>::new(CausalLmConfig::tiny_scratch(tokenizer.vocab_size()), 42)?,
    };
    apply_kv_overrides(
        &mut model.config,
        sliding_window,
        sink_tokens,
        kv_sparse_top_k,
    );
    if let Some(ad_path) = adapter {
        model.load_adapter_safetensors_with_grad(ad_path, false)?;
        if merge_adapter {
            model.merge_adapters().map_err(|e| e.to_string())?;
        }
    }
    if !model.lora_active {
        model.pack_inference_weights().map_err(|e| e.to_string())?;
    }
    run_generate_with_model(
        &model,
        &tokenizer,
        prompt_text,
        max_new_tokens,
        temperature,
        repetition_penalty,
        resolved_template,
        speculative_draft,
        device_label,
        "f32",
    )
}

#[cfg(feature = "metal")]
#[allow(clippy::too_many_arguments)]
fn load_f16_metal_model(
    model_dir: &Path,
    adapter: Option<&Path>,
    sliding_window: Option<usize>,
    sink_tokens: usize,
    kv_sparse_top_k: Option<usize>,
) -> Result<CausalLm<eunomia::F16, coeus_metal::MetalBackend>, String> {
    let mut model = if let Some(ad_path) = adapter {
        let mut f32_model =
            CausalLm::<f32, MoiraiBackend>::from_safetensors_dir_inference(model_dir)?;
        f32_model.load_adapter_safetensors_with_grad(ad_path, false)?;
        f32_model.merge_adapters().map_err(|e| e.to_string())?;
        f32_model.cast_to_f16_on::<coeus_metal::MetalBackend>()?
    } else {
        CausalLm::<eunomia::F16, coeus_metal::MetalBackend>::from_safetensors_dir_inference(
            model_dir,
        )?
    };
    apply_kv_overrides(
        &mut model.config,
        sliding_window,
        sink_tokens,
        kv_sparse_top_k,
    );
    model.pack_inference_weights().map_err(|e| e.to_string())?;
    Ok(model)
}

#[cfg(feature = "metal")]
#[allow(clippy::too_many_arguments)]
fn run_generate_f16_metal(
    prompt_text: &str,
    model_dir: &Path,
    adapter: Option<&Path>,
    max_new_tokens: usize,
    temperature: f64,
    repetition_penalty: f64,
    template: Option<ChatTemplate>,
    sliding_window: Option<usize>,
    sink_tokens: usize,
    kv_sparse_top_k: Option<usize>,
    speculative_draft: Option<usize>,
) -> Result<(), String> {
    let tokenizer = load_tokenizer(Some(model_dir))?;
    let resolved_template = template.unwrap_or_else(|| tokenizer.suggested_chat_template());
    let model = load_f16_metal_model(
        model_dir,
        adapter,
        sliding_window,
        sink_tokens,
        kv_sparse_top_k,
    )?;
    run_generate_with_model(
        &model,
        &tokenizer,
        prompt_text,
        max_new_tokens,
        temperature,
        repetition_penalty,
        resolved_template,
        speculative_draft,
        "metal",
        "f16",
    )
}

#[cfg(feature = "metal")]
fn format_quant_telemetry(label: &str, t: &coeus_llm::Q4DecodeTelemetry) -> String {
    format!(
        "{label}_linear={:.1}MB ({:.2}x vs {:.1}MB F16, {:.2} bpw), total_gpu={:.1}MB, eff_bw={:.1}GB/s, bg_cache=+{}/+{} (steady_misses=+{}), pool_misses=+{}",
        (t.weights.linear_q4_bytes as f64) / 1e6,
        t.weights.linear_compression_ratio,
        (t.weights.linear_f16_bytes as f64) / 1e6,
        t.weights.bits_per_linear_weight,
        (t.weights.total_device_bytes as f64) / 1e6,
        t.effective_weight_gb_per_sec,
        t.decode_bind_group_hits,
        t.decode_bind_group_misses,
        t.steady_bind_group_misses,
        t.decode_storage_pool_misses,
    )
}

#[cfg(feature = "metal")]
#[allow(clippy::too_many_arguments)]
fn run_generate_quant_metal(
    prompt_text: &str,
    model_dir: &Path,
    adapter: Option<&Path>,
    scheme: coeus_llm::QuantScheme,
    max_new_tokens: usize,
    temperature: f64,
    repetition_penalty: f64,
    template: Option<ChatTemplate>,
    sliding_window: Option<usize>,
    sink_tokens: usize,
    kv_sparse_top_k: Option<usize>,
    speculative_draft: Option<usize>,
    batch_size: usize,
) -> Result<(), String> {
    let dtype_label = match scheme {
        coeus_llm::QuantScheme::Q4Group64 => "q4",
        coeus_llm::QuantScheme::Q8Group64 => "q8",
    };
    if kv_sparse_top_k.is_some() {
        return Err(format!(
            "--kv-sparse-top-k is not supported with --dtype {dtype_label} yet; use --dtype f16 or f32"
        ));
    }
    let tokenizer = load_tokenizer(Some(model_dir))?;
    let resolved_template = template.unwrap_or_else(|| tokenizer.suggested_chat_template());
    let mut model = coeus_llm::Q4FusedMetalLm::from_safetensors_dir_with_scheme(
        model_dir, adapter, scheme, false,
    )?;
    apply_kv_overrides(&mut model.config, sliding_window, sink_tokens, None);
    let (prompt_ids, gen_cfg) = prepare_generate_inputs(
        &tokenizer,
        prompt_text,
        max_new_tokens,
        temperature,
        repetition_penalty,
        resolved_template,
    );
    if batch_size > 1 {
        let prompts: Vec<&[usize]> = vec![prompt_ids.as_slice(); batch_size];
        let out = model.generate_batched_with_metrics(&prompts, &gen_cfg)?;
        let tele = format_quant_telemetry(dtype_label, &out.telemetry);
        write_line(&format!(
            "Generated (device=metal, dtype={dtype_label}, batch={batch_size}, total_decode_tokens={}, prefill_ms={:.1}, decode_ms={:.1}, step_ms={:.2}, agg_tok_per_sec={:.2}, {tele}): {:?}",
            out.total_decode_tokens,
            out.prefill_ms,
            out.decode_ms,
            out.step_ms,
            out.aggregate_tok_per_sec,
            tokenizer.decode(&out.sequences[0])
        ))
        .map_err(|e| e.to_string())
    } else if let Some(draft_k) = speculative_draft {
        let sc = SpeculativeConfig {
            draft_tokens: draft_k,
            ..SpeculativeConfig::default()
        };
        let out = model.generate_speculative_with_metrics(&prompt_ids, &gen_cfg, &sc)?;
        let spec = &out.speculative;
        let tele = format_quant_telemetry(dtype_label, &out.telemetry);
        write_line(&format!(
            "Generated (device=metal, dtype={dtype_label}, spec_draft={draft_k}, accept={}/{} [{:.1}%], tokens={}, prefill_ms={:.1}, decode_tokens={}, decode_ms={:.1}, tok_per_sec={:.2}, {tele}): {:?}",
            spec.draft_accepted,
            spec.draft_proposed,
            spec.acceptance_rate * 100.0,
            spec.generation.tokens.len(),
            spec.generation.prefill_ms,
            spec.generation.decode_tokens,
            spec.generation.decode_ms,
            spec.generation.tok_per_sec,
            tokenizer.decode(&spec.generation.tokens)
        ))
        .map_err(|e| e.to_string())
    } else {
        let out = model.generate_with_metrics(&prompt_ids, &gen_cfg)?;
        let g = &out.generation;
        let tele = format_quant_telemetry(dtype_label, &out.telemetry);
        write_line(&format!(
            "Generated (device=metal, dtype={dtype_label}, tokens={}, prefill_ms={:.1}, decode_tokens={}, decode_ms={:.1}, tok_per_sec={:.2}, {tele}): {:?}",
            g.tokens.len(),
            g.prefill_ms,
            g.decode_tokens,
            g.decode_ms,
            g.tok_per_sec,
            tokenizer.decode(&g.tokens)
        ))
        .map_err(|e| e.to_string())
    }
}

fn validate_f16_generate_dir(
    model_dir: Option<&Path>,
    no_merge_adapter: bool,
) -> Result<&Path, String> {
    if no_merge_adapter {
        return Err(
            "--no-merge-adapter requires --dtype f32; F16/Q4/Q8 adapter inference always merges in f32 before casting/quantizing"
                .to_owned(),
        );
    }
    model_dir.ok_or_else(|| {
        "--scratch requires --dtype f32; pass --model-dir <dir> for --dtype f16, q4, or q8"
            .to_owned()
    })
}

fn run_merge_adapter(
    model_dir: &Path,
    adapter: &Path,
    output_dir: &Path,
    dtype: DtypeKind,
) -> Result<(), String> {
    if matches!(dtype, DtypeKind::Q4 | DtypeKind::Q8) {
        return Err(
            "merge-adapter exports safetensors weights in --dtype f32 or f16 (pass --dtype q4 or q8 at generate/eval-answers time)"
                .to_owned(),
        );
    }
    let mut model = CausalLm::<f32, MoiraiBackend>::from_safetensors_dir_inference(model_dir)?;
    model.load_adapter_safetensors_with_grad(adapter, false)?;
    model.merge_adapters().map_err(|e| e.to_string())?;
    let save_f16 = matches!(dtype, DtypeKind::F16);
    model.save_merged_checkpoint_dir(Some(model_dir), output_dir, save_f16)?;
    write_line(&format!(
        "Merged adapter {} into {} (dtype={}) -> {}",
        adapter.display(),
        model_dir.display(),
        if save_f16 { "f16" } else { "f32" },
        output_dir.display()
    ))
    .map_err(|e| e.to_string())
}

fn report_answer_eval(
    report: &AnswerEvalReport,
    device_label: &str,
    dtype_label: &str,
    as_json: bool,
) -> Result<(), String> {
    if as_json {
        let json = serde_json::to_string_pretty(report).map_err(|e| e.to_string())?;
        return write_line(&json).map_err(|e| e.to_string());
    }
    write_line(&format!(
        "AnswerEval (device={device_label}, dtype={dtype_label}): {}/{} passed ({:.1}%) | mean_tok_per_sec={:.1}",
        report.total_passed,
        report.total_probes,
        report.overall_pass_rate * 100.0,
        report.mean_tok_per_sec
    ))
    .map_err(|e| e.to_string())?;
    for (domain, rate) in &report.domain_pass_rates {
        write_line(&format!("  domain {domain:?}: {:.1}%", rate * 100.0))
            .map_err(|e| e.to_string())?;
    }
    for o in &report.outcomes {
        let status = if o.passed { "PASS" } else { "FAIL" };
        if o.passed {
            write_line(&format!(
                "  [{status}] {} ({:?}, {} tok, {:.1} tok/s)",
                o.id, o.domain, o.tokens_generated, o.tok_per_sec
            ))
            .map_err(|e| e.to_string())?;
        } else {
            write_line(&format!(
                "  [{status}] {} ({:?}, {} tok): {}",
                o.id,
                o.domain,
                o.tokens_generated,
                o.failures.join("; ")
            ))
            .map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_eval_answers_f32_on<B>(
    model_dir: Option<&Path>,
    adapter: Option<&Path>,
    merge_adapter: bool,
    suite_path: Option<&Path>,
    max_new_tokens: Option<usize>,
    temperature: f64,
    template: Option<ChatTemplate>,
    speculative_draft: Option<usize>,
    as_json: bool,
    device_label: &str,
) -> Result<(), String>
where
    B: coeus_nn::SdpAttentionDispatch<f32>
        + coeus_ops::AttentionOps<f32>
        + coeus_ops::RotateHalfOps<f32>
        + coeus_ops::RandomInitOps<f32>
        + coeus_ops::CatOps<f32>
        + coeus_ops::EmbeddingOps<f32>
        + coeus_ops::BatchControlOps
        + Default
        + 'static,
{
    let tokenizer = load_tokenizer(model_dir)?;
    let resolved_template = template.unwrap_or_else(|| tokenizer.suggested_chat_template());
    let suite = match suite_path {
        Some(p) => AnswerEvalSuite::from_jsonl_file(p)?,
        None => AnswerEvalSuite::atlas_default(),
    };
    let mut model = match model_dir {
        Some(dir) => CausalLm::<f32, B>::from_safetensors_dir_inference(dir)?,
        None => CausalLm::<f32, B>::new(CausalLmConfig::tiny_scratch(tokenizer.vocab_size()), 42)?,
    };
    if let Some(ad_path) = adapter {
        model.load_adapter_safetensors_with_grad(ad_path, false)?;
        if merge_adapter {
            model.merge_adapters().map_err(|e| e.to_string())?;
        }
    }
    if !model.lora_active {
        model.pack_inference_weights().map_err(|e| e.to_string())?;
    }
    let spec_cfg = speculative_draft.map(|k| SpeculativeConfig {
        draft_tokens: k,
        ..SpeculativeConfig::default()
    });
    let report = evaluate_answer_suite(
        &model,
        &tokenizer,
        resolved_template,
        &suite,
        max_new_tokens,
        temperature,
        spec_cfg.as_ref(),
    )?;
    report_answer_eval(&report, device_label, "f32", as_json)
}

#[cfg(feature = "metal")]
#[allow(clippy::too_many_arguments)]
fn run_eval_answers_f16_metal(
    model_dir: &Path,
    adapter: Option<&Path>,
    suite_path: Option<&Path>,
    max_new_tokens: Option<usize>,
    temperature: f64,
    template: Option<ChatTemplate>,
    speculative_draft: Option<usize>,
    as_json: bool,
) -> Result<(), String> {
    let tokenizer = load_tokenizer(Some(model_dir))?;
    let resolved_template = template.unwrap_or_else(|| tokenizer.suggested_chat_template());
    let suite = match suite_path {
        Some(p) => AnswerEvalSuite::from_jsonl_file(p)?,
        None => AnswerEvalSuite::atlas_default(),
    };
    let model = load_f16_metal_model(model_dir, adapter, None, 0, None)?;
    let spec_cfg = speculative_draft.map(|k| SpeculativeConfig {
        draft_tokens: k,
        ..SpeculativeConfig::default()
    });
    let report = evaluate_answer_suite(
        &model,
        &tokenizer,
        resolved_template,
        &suite,
        max_new_tokens,
        temperature,
        spec_cfg.as_ref(),
    )?;
    report_answer_eval(&report, "metal", "f16", as_json)
}

#[cfg(feature = "metal")]
#[allow(clippy::too_many_arguments)]
fn run_eval_answers_quant_metal(
    model_dir: &Path,
    adapter: Option<&Path>,
    scheme: coeus_llm::QuantScheme,
    suite_path: Option<&Path>,
    max_new_tokens: Option<usize>,
    temperature: f64,
    template: Option<ChatTemplate>,
    speculative_draft: Option<usize>,
    as_json: bool,
) -> Result<(), String> {
    let dtype_label = match scheme {
        coeus_llm::QuantScheme::Q4Group64 => "q4",
        coeus_llm::QuantScheme::Q8Group64 => "q8",
    };
    let tokenizer = load_tokenizer(Some(model_dir))?;
    let resolved_template = template.unwrap_or_else(|| tokenizer.suggested_chat_template());
    let suite = match suite_path {
        Some(p) => AnswerEvalSuite::from_jsonl_file(p)?,
        None => AnswerEvalSuite::atlas_default(),
    };
    let model = coeus_llm::Q4FusedMetalLm::from_safetensors_dir_with_scheme(
        model_dir, adapter, scheme, false,
    )?;
    let spec_cfg = speculative_draft.map(|k| SpeculativeConfig {
        draft_tokens: k,
        ..SpeculativeConfig::default()
    });
    let report = coeus_llm::evaluate_answer_suite_q4(
        &model,
        &tokenizer,
        resolved_template,
        &suite,
        max_new_tokens,
        temperature,
        spec_cfg.as_ref(),
    )?;
    report_answer_eval(&report, "metal", dtype_label, as_json)
}

macro_rules! dispatch_device {
    ($device:expr, $fn_ident:ident $(, $arg:expr)* $(,)?) => {
        match $device {
            DeviceKind::Cpu => $fn_ident::<MoiraiBackend>($($arg,)* "cpu"),
            DeviceKind::Metal => {
                #[cfg(feature = "metal")]
                {
                    $fn_ident::<coeus_metal::MetalBackend>($($arg,)* "metal")
                }
                #[cfg(not(feature = "metal"))]
                {
                    Err("Metal backend not compiled in; rebuild with `--features metal`".to_owned())
                }
            }
        }
    };
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map_or("help", String::as_str);
    let result = match cmd {
        "inspect-safetensors" => {
            if args.len() > 3 {
                return Err("usage: coeus-llm inspect-safetensors <path>".into());
            }
            let path = args
                .get(2)
                .ok_or("usage: coeus-llm inspect-safetensors <path>")?;
            run_inspect_safetensors(Path::new(path))
        }
        "ingest" => {
            if matches!(args.get(2).map(String::as_str), Some("--help" | "-h")) {
                write_line("usage: coeus-llm ingest <antigravity|markdown|claude|chatgpt|gemini|atlas> <input> <output.jsonl> [--rustc] [--max-files 200]")
                    .map_err(|e| e.to_string())
            } else {
                let format = args
                    .get(2)
                    .ok_or("usage: coeus-llm ingest <format> <input> <output.jsonl> [--rustc] [--max-files 200]")?;
                let input = args.get(3).ok_or("missing <input>")?;
                let output = args.get(4).ok_or("missing <output.jsonl>")?;
                let mut check_rustc = false;
                let mut max_files = None;
                let mut i = 5;
                while i < args.len() {
                    let (flag, inline) = split_flag(args[i].as_str());
                    match flag {
                        "--rustc" => {
                            if inline.is_some() {
                                return Err("--rustc does not take a value".into());
                            }
                            if check_rustc {
                                return Err("duplicate --rustc flag".into());
                            }
                            check_rustc = true;
                            i += 1;
                        }
                        "--max-files" => {
                            let raw = take_flag_value(&args, &mut i, flag, inline)?;
                            set_once(&mut max_files, parse_pos_usize(raw, flag)?, flag)?;
                        }
                        other => return Err(format!("unknown ingest flag '{other}'").into()),
                    }
                }
                if max_files.is_some() && !matches!(format.as_str(), "atlas" | "antigravity") {
                    return Err("--max-files is only supported with `ingest atlas` or `ingest antigravity`".into());
                }
                run_ingest(
                    format,
                    Path::new(input),
                    Path::new(output),
                    check_rustc,
                    max_files.unwrap_or(200),
                )
            }
        }
        "cache-teacher" => {
            let mut model_dir = None;
            let mut input = None;
            let mut output = None;
            let mut top_k = None;
            let mut temperature = None;
            let mut chunk_tokens = None;
            let mut max_seq_len = None;
            let mut template = None;
            let mut lskd = false;
            let mut device = None;
            let mut i = 2;
            let mut show_help = false;
            while i < args.len() {
                let (flag, inline) = split_flag(args[i].as_str());
                match flag {
                    "--help" | "-h" => {
                        show_help = true;
                        break;
                    }
                    "--model-dir" => {
                        set_once(
                            &mut model_dir,
                            PathBuf::from(take_flag_value(&args, &mut i, flag, inline)?),
                            flag,
                        )?;
                    }
                    "--input" => {
                        set_once(
                            &mut input,
                            PathBuf::from(take_flag_value(&args, &mut i, flag, inline)?),
                            flag,
                        )?;
                    }
                    "--output" => {
                        set_once(
                            &mut output,
                            PathBuf::from(take_flag_value(&args, &mut i, flag, inline)?),
                            flag,
                        )?;
                    }
                    "--top-k" => {
                        let raw = take_flag_value(&args, &mut i, flag, inline)?;
                        set_once(&mut top_k, parse_pos_usize(raw, flag)?, flag)?;
                    }
                    "--temperature" => {
                        let raw = take_flag_value(&args, &mut i, flag, inline)?;
                        set_once(
                            &mut temperature,
                            parse_f64_with(raw, flag, "> 0", |v| v > 0.0)?,
                            flag,
                        )?;
                    }
                    "--chunk-tokens" => {
                        let raw = take_flag_value(&args, &mut i, flag, inline)?;
                        set_once(&mut chunk_tokens, parse_pos_usize(raw, flag)?, flag)?;
                    }
                    "--max-seq-len" => {
                        let raw = take_flag_value(&args, &mut i, flag, inline)?;
                        set_once(&mut max_seq_len, parse_pos_usize(raw, flag)?, flag)?;
                    }
                    "--template" => {
                        set_once(
                            &mut template,
                            parse_template_value(take_flag_value(&args, &mut i, flag, inline)?)?,
                            flag,
                        )?;
                    }
                    "--lskd" => {
                        if inline.is_some() {
                            return Err("--lskd does not take a value".into());
                        }
                        if lskd {
                            return Err("duplicate --lskd flag".into());
                        }
                        lskd = true;
                        i += 1;
                    }
                    "--device" => {
                        set_once(
                            &mut device,
                            parse_device_value(take_flag_value(&args, &mut i, flag, inline)?)?,
                            flag,
                        )?;
                    }
                    other => return Err(format!("unknown cache-teacher flag '{other}'").into()),
                }
            }
            if show_help {
                write_line("usage: coeus-llm cache-teacher --model-dir <dir> --input <replay.jsonl> --output <teacher.ckd> [--top-k 32] [--temperature 2.0] [--chunk-tokens 128] [--max-seq-len 1024] [--template plain|chatml|llama3] [--lskd] [--device cpu|metal]")
                    .map_err(|e| e.to_string())
            } else {
                let model_dir = model_dir.ok_or("missing required --model-dir <dir>")?;
                let input = input.ok_or("missing required --input <replay.jsonl>")?;
                let output = output.ok_or("missing required --output <teacher.ckd>")?;
                dispatch_device!(
                    device.unwrap_or(DeviceKind::Cpu),
                    run_cache_teacher_on,
                    &model_dir,
                    &input,
                    &output,
                    top_k.unwrap_or(32),
                    temperature.unwrap_or(2.0),
                    chunk_tokens.unwrap_or(128),
                    max_seq_len,
                    template,
                    lskd,
                )
            }
        }
        "distill" => match parse_distill_args(&args[2..]) {
            Ok(Some(d_args)) => dispatch_device!(d_args.device, run_distill_on, &d_args),
            Ok(None) => write_line("usage: coeus-llm distill --output-dir <dir> --replay <replay.jsonl> [--model-dir <dir> | --scratch] [--teacher-cache <teacher.ckd>] [--resume-adapter <path>] [--resume-optim <path>] [--steps 8] [--samples-per-step 2] [--max-seq-len 1024] [--chunk-tokens 128] [--gradient-checkpointing] [--dora] [--lskd] [--jsd-anneal] [--lr 2e-4] [--rank 8] [--anchor-kl 0.05] [--eval-per-domain 2] [--template plain|chatml|llama3] [--device cpu|metal]")
                .map_err(|e| e.to_string()),
            Err(err) => Err(err),
        },
        "merge-adapter" => match parse_merge_adapter_args(&args[2..]) {
            Ok(None) => write_line("usage: coeus-llm merge-adapter --model-dir <dir> --adapter <path> --output-dir <dir> [--dtype f32|f16]")
                .map_err(|e| e.to_string()),
            Ok(Some(m)) => run_merge_adapter(&m.model_dir, &m.adapter, &m.output_dir, m.dtype),
            Err(err) => Err(err),
        },
        "eval-answers" => match parse_eval_answers_args(&args[2..]) {
            Ok(None) => write_line("usage: coeus-llm eval-answers [--model-dir <dir> | --scratch] [--adapter <path>] [--no-merge-adapter] [--suite <probes.jsonl>] [--max-new-tokens <usize>] [--temperature 0.0] [--speculative-draft <usize>] [--template plain|chatml|llama3] [--dtype f32|f16|q4|q8] [--device cpu|metal] [--json]")
                .map_err(|e| e.to_string()),
            Ok(Some(e)) => match e.dtype {
                DtypeKind::F32 => dispatch_device!(
                    e.device,
                    run_eval_answers_f32_on,
                    e.model_dir.as_deref(),
                    e.adapter.as_deref(),
                    !e.no_merge_adapter,
                    e.suite.as_deref(),
                    e.max_new_tokens,
                    e.temperature,
                    e.template,
                    e.speculative_draft,
                    e.as_json,
                ),
                DtypeKind::F16 => {
                    let model_dir =
                        validate_f16_generate_dir(e.model_dir.as_deref(), e.no_merge_adapter)?;
                    match e.device {
                        DeviceKind::Cpu => Err(
                            "F16 evaluation requires --device metal; use --dtype f32 on cpu"
                                .to_owned(),
                        ),
                        DeviceKind::Metal => {
                            #[cfg(feature = "metal")]
                            {
                                match coeus_metal::metal_supports_f16() {
                                    Ok(true) => {}
                                    Ok(false) => {
                                        return Err(
                                            "Metal device does not support ShaderF16; use --dtype f32"
                                                .to_owned()
                                                .into(),
                                        );
                                    }
                                    Err(err) => {
                                        return Err(format!(
                                            "failed to query Metal ShaderF16 capability: {err}"
                                        )
                                        .into());
                                    }
                                }
                                run_eval_answers_f16_metal(
                                    model_dir,
                                    e.adapter.as_deref(),
                                    e.suite.as_deref(),
                                    e.max_new_tokens,
                                    e.temperature,
                                    e.template,
                                    e.speculative_draft,
                                    e.as_json,
                                )
                            }
                            #[cfg(not(feature = "metal"))]
                            {
                                let _ = model_dir;
                                Err(
                                    "Metal backend not compiled in; rebuild with `--features metal`"
                                        .to_owned(),
                                )
                            }
                        }
                    }
                }
                DtypeKind::Q4 | DtypeKind::Q8 => {
                    let model_dir =
                        validate_f16_generate_dir(e.model_dir.as_deref(), e.no_merge_adapter)?;
                    let label = if matches!(e.dtype, DtypeKind::Q8) {
                        "Q8"
                    } else {
                        "Q4"
                    };
                    match e.device {
                        DeviceKind::Cpu => Err(format!(
                            "{label} fused evaluation requires --device metal; use --dtype f32 on cpu"
                        )),
                        DeviceKind::Metal => {
                            #[cfg(feature = "metal")]
                            {
                                let scheme = if matches!(e.dtype, DtypeKind::Q8) {
                                    coeus_llm::QuantScheme::Q8Group64
                                } else {
                                    coeus_llm::QuantScheme::Q4Group64
                                };
                                run_eval_answers_quant_metal(
                                    model_dir,
                                    e.adapter.as_deref(),
                                    scheme,
                                    e.suite.as_deref(),
                                    e.max_new_tokens,
                                    e.temperature,
                                    e.template,
                                    e.speculative_draft,
                                    e.as_json,
                                )
                            }
                            #[cfg(not(feature = "metal"))]
                            {
                                let _ = (model_dir, label);
                                Err(
                                    "Metal backend not compiled in; rebuild with `--features metal`"
                                        .to_owned(),
                                )
                            }
                        }
                    }
                }
            },
            Err(err) => Err(err),
        },
        "generate" => match parse_generate_args(&args[2..]) {
            Ok(None) => write_line("usage: coeus-llm generate --prompt <text> [--model-dir <dir> | --scratch] [--adapter <path>] [--no-merge-adapter] [--max-new-tokens 32] [--temperature 0.0] [--repetition-penalty <f64>] [--sliding-window <usize>] [--sink-tokens <usize>] [--kv-sparse-top-k <usize>] [--speculative-draft <usize>] [--batch-size <1..=8>] [--template plain|chatml|llama3] [--dtype f32|f16|q4|q8] [--device cpu|metal]")
                .map_err(|e| e.to_string()),
            Ok(Some(g)) => {
                // Default to 1.0 for greedy decoding so the zero-readback GPU argmax fast path runs.
                let rep_pen = g
                    .repetition_penalty
                    .unwrap_or(if g.temperature <= 1e-6 { 1.0 } else { 1.05 });
                if g.batch_size > 1
                    && (!matches!(g.dtype, DtypeKind::Q4 | DtypeKind::Q8)
                        || !matches!(g.device, DeviceKind::Metal))
                {
                    return Err(
                        "--batch-size > 1 requires --dtype q4|q8 --device metal"
                            .to_owned()
                            .into(),
                    );
                }
                match g.dtype {
                    DtypeKind::F32 => dispatch_device!(
                        g.device,
                        run_generate_f32_on,
                        &g.prompt,
                        g.model_dir.as_deref(),
                        g.adapter.as_deref(),
                        !g.no_merge_adapter,
                        g.max_new_tokens,
                        g.temperature,
                        rep_pen,
                        g.template,
                        g.sliding_window,
                        g.sink_tokens,
                        g.kv_sparse_top_k,
                        g.speculative_draft,
                    ),
                    DtypeKind::F16 => {
                        let model_dir =
                            validate_f16_generate_dir(g.model_dir.as_deref(), g.no_merge_adapter)?;
                        match g.device {
                            DeviceKind::Cpu => Err(
                                "F16 inference requires --device metal; use --dtype f32 on cpu"
                                    .to_owned(),
                            ),
                            DeviceKind::Metal => {
                                #[cfg(feature = "metal")]
                                {
                                    match coeus_metal::metal_supports_f16() {
                                        Ok(true) => {}
                                        Ok(false) => {
                                            return Err(
                                                "Metal device does not support ShaderF16; use --dtype f32"
                                                    .to_owned()
                                                    .into(),
                                            );
                                        }
                                        Err(err) => {
                                            return Err(format!(
                                                "failed to query Metal ShaderF16 capability: {err}"
                                            )
                                            .into());
                                        }
                                    }
                                    run_generate_f16_metal(
                                        &g.prompt,
                                        model_dir,
                                        g.adapter.as_deref(),
                                        g.max_new_tokens,
                                        g.temperature,
                                        rep_pen,
                                        g.template,
                                        g.sliding_window,
                                        g.sink_tokens,
                                        g.kv_sparse_top_k,
                                        g.speculative_draft,
                                    )
                                }
                                #[cfg(not(feature = "metal"))]
                                {
                                    let _ = model_dir;
                                    Err(
                                        "Metal backend not compiled in; rebuild with `--features metal`"
                                            .to_owned(),
                                    )
                                }
                            }
                        }
                    }
                    DtypeKind::Q4 | DtypeKind::Q8 => {
                        let model_dir =
                            validate_f16_generate_dir(g.model_dir.as_deref(), g.no_merge_adapter)?;
                        let label = if matches!(g.dtype, DtypeKind::Q8) {
                            "Q8"
                        } else {
                            "Q4"
                        };
                        match g.device {
                            DeviceKind::Cpu => Err(format!(
                                "{label} fused inference requires --device metal; use --dtype f32 on cpu"
                            )),
                            DeviceKind::Metal => {
                                #[cfg(feature = "metal")]
                                {
                                    let scheme = if matches!(g.dtype, DtypeKind::Q8) {
                                        coeus_llm::QuantScheme::Q8Group64
                                    } else {
                                        coeus_llm::QuantScheme::Q4Group64
                                    };
                                    run_generate_quant_metal(
                                        &g.prompt,
                                        model_dir,
                                        g.adapter.as_deref(),
                                        scheme,
                                        g.max_new_tokens,
                                        g.temperature,
                                        rep_pen,
                                        g.template,
                                        g.sliding_window,
                                        g.sink_tokens,
                                        g.kv_sparse_top_k,
                                        g.speculative_draft,
                                        g.batch_size,
                                    )
                                }
                                #[cfg(not(feature = "metal"))]
                                {
                                    let _ = (model_dir, label);
                                    Err(
                                        "Metal backend not compiled in; rebuild with `--features metal`"
                                            .to_owned(),
                                    )
                                }
                            }
                        }
                    }
                }
            }
            Err(err) => Err(err),
        },
        "loop-distill" => match parse_loop_distill_args(&args[2..]) {
            Ok(Some(la)) => match la.device {
                DeviceKind::Cpu => run_loop_distill_on::<MoiraiBackend>(&la, "cpu"),
                DeviceKind::Metal => {
                    #[cfg(feature = "metal")]
                    {
                        run_loop_distill_on::<coeus_metal::MetalBackend>(&la, "metal")
                    }
                    #[cfg(not(feature = "metal"))]
                    {
                        Err(
                            "Metal backend not compiled in; rebuild with `--features metal`"
                                .to_owned(),
                        )
                    }
                }
            },
            Ok(None) => write_line(
                "usage: coeus-llm loop-distill [--model-dir <dir> | --scratch] [--device cpu|metal] [--prelude 2] [--core-blocks 4] [--loops 6] [--coda 2] [--init strided|average|middle] [--shared-kv | --no-shared-kv] [--no-mol] [--lora-rank 8] [--mol-target 3.5] [--mol-exit-threshold 0.85] [--mod-capacity 0.5] [--replay <jsonl>] [--distill-steps 24] [--adapter-warmup-steps 0] [--kd-weight 0.5] [--hidden-weight 0.5] [--grpo-steps 4] [--group-size 2] [--lr 3e-4] [--eval-answers] [--prompt <text>] [--max-new-tokens 256] [--template chatml|plain|llama3]",
            )
            .map_err(|e| e.to_string()),
            Err(err) => Err(err),
        },
        "distill-scratch-demo" => match parse_device_flag(&args[2..]) {
            Ok(Some(device)) => run_scratch_demo(device),
            Ok(None) => write_line("usage: coeus-llm distill-scratch-demo [--device cpu|metal]")
                .map_err(|e| e.to_string()),
            Err(err) => Err(err),
        },
        "help" | "--help" | "-h" => write_line(
            "coeus-llm commands:\n  distill-scratch-demo [--device cpu|metal]\n  loop-distill [--model-dir <dir> | --scratch] [--device cpu|metal] [--prelude 2] [--core-blocks 4] [--loops 6] [--coda 2] [--init strided|average|middle] [--shared-kv | --no-shared-kv] [--no-mol] [--lora-rank 8] [--mol-target 3.5] [--mol-exit-threshold 0.85] [--mod-capacity 0.5] [--replay <jsonl>] [--distill-steps 24] [--adapter-warmup-steps 0] [--kd-weight 0.5] [--hidden-weight 0.5] [--grpo-steps 4] [--group-size 2] [--lr 3e-4] [--eval-answers] [--prompt <text>] [--max-new-tokens 256] [--template chatml|plain|llama3]\n  inspect-safetensors <path>\n  ingest <antigravity|markdown|claude|chatgpt|gemini|atlas> <input> <output.jsonl> [--rustc] [--max-files 200]\n  cache-teacher --model-dir <dir> --input <replay.jsonl> --output <teacher.ckd> [--top-k 32] [--temperature 2.0] [--chunk-tokens 128] [--max-seq-len 1024] [--template plain|chatml|llama3] [--lskd] [--device cpu|metal]\n  distill --output-dir <dir> --replay <replay.jsonl> [--model-dir <dir> | --scratch] [--teacher-cache <teacher.ckd>] [--resume-adapter <path>] [--resume-optim <path>] [--steps 8] [--samples-per-step 2] [--max-seq-len 1024] [--chunk-tokens 128] [--gradient-checkpointing] [--dora] [--lskd] [--jsd-anneal] [--lr 2e-4] [--rank 8] [--anchor-kl 0.05] [--eval-per-domain 2] [--template plain|chatml|llama3] [--device cpu|metal]\n  merge-adapter --model-dir <dir> --adapter <path> --output-dir <dir> [--dtype f32|f16]\n  eval-answers [--model-dir <dir> | --scratch] [--adapter <path>] [--no-merge-adapter] [--suite <probes.jsonl>] [--max-new-tokens <usize>] [--temperature 0.0] [--speculative-draft <usize>] [--template plain|chatml|llama3] [--dtype f32|f16|q4|q8] [--device cpu|metal] [--json]\n  generate --prompt <text> [--model-dir <dir> | --scratch] [--adapter <path>] [--no-merge-adapter] [--max-new-tokens 32] [--temperature 0.0] [--repetition-penalty <f64>] [--sliding-window <usize>] [--sink-tokens <usize>] [--kv-sparse-top-k <usize>] [--speculative-draft <usize>] [--batch-size <1..=8>] [--template plain|chatml|llama3] [--dtype f32|f16|q4|q8] [--device cpu|metal]",
        )
        .map_err(|e| e.to_string()),
        other => Err(format!(
            "unknown command '{other}' (try `coeus-llm --help`)"
        )),
    };
    if let Err(err) = result {
        let _ = writeln!(std::io::stderr().lock(), "error: {err}");
        std::process::exit(1);
    }
    Ok(())
}

#[derive(Debug, Clone)]
struct LoopDistillArgs {
    model_dir: Option<PathBuf>,
    replay: Option<PathBuf>,
    scratch: bool,
    device: DeviceKind,
    prelude: usize,
    core_blocks: usize,
    loops: usize,
    coda: usize,
    init: LoopInitStrategy,
    shared_kv: bool,
    mol_enabled: bool,
    lora_rank: usize,
    mol_target: f64,
    mol_exit_threshold: f64,
    mod_capacity: f64,
    distill_steps: usize,
    adapter_warmup_steps: usize,
    kd_weight: Option<f64>,
    hidden_weight: Option<f64>,
    grpo_steps: usize,
    group_size: usize,
    lr: f64,
    eval_answers: bool,
    prompt: String,
    max_new_tokens: Option<usize>,
    template: Option<ChatTemplate>,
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

fn parse_loop_distill_args(args: &[String]) -> Result<Option<LoopDistillArgs>, String> {
    let mut model_dir = None;
    let mut replay = None;
    let mut scratch = false;
    let mut device = None;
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
                if inline.is_some() {
                    return Err("--scratch does not take a value".to_owned());
                }
                scratch = true;
                i += 1;
            }
            "--shared-kv" => {
                if inline.is_some() {
                    return Err("--shared-kv does not take a value".to_owned());
                }
                shared_kv = true;
                i += 1;
            }
            "--no-shared-kv" => {
                if inline.is_some() {
                    return Err("--no-shared-kv does not take a value".to_owned());
                }
                shared_kv = false;
                i += 1;
            }
            "--no-mol" => {
                if inline.is_some() {
                    return Err("--no-mol does not take a value".to_owned());
                }
                mol_enabled = false;
                i += 1;
            }
            "--eval-answers" => {
                if inline.is_some() {
                    return Err("--eval-answers does not take a value".to_owned());
                }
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
            "--prelude" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                let v = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid usize for {flag}: '{raw}'"))?;
                set_once(&mut prelude, v, flag)?;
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
                let v = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid usize for {flag}: '{raw}'"))?;
                set_once(&mut coda, v, flag)?;
            }
            "--lora-rank" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                let v = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid usize for {flag}: '{raw}'"))?;
                set_once(&mut lora_rank, v, flag)?;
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
            "--distill-steps" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                let v = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid usize for {flag}: '{raw}'"))?;
                set_once(&mut distill_steps, v, flag)?;
            }
            "--adapter-warmup-steps" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                let v = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid usize for {flag}: '{raw}'"))?;
                set_once(&mut adapter_warmup_steps, v, flag)?;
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
                let v = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid usize for {flag}: '{raw}'"))?;
                set_once(&mut grpo_steps, v, flag)?;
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
    Ok(Some(LoopDistillArgs {
        scratch: scratch || model_dir.is_none(),
        model_dir,
        replay,
        device: device.unwrap_or(DeviceKind::Cpu),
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

fn loop_distill_domain_corpus() -> Vec<Vec<ChatTurn>> {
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

fn loop_distill_grpo_prompts() -> Vec<GrpoPrompt> {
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

type TeacherTargets<B> = (
    Option<Vec<coeus_tensor::Tensor<f32, B>>>,
    Option<Vec<u32>>,
    Option<Vec<f32>>,
    usize,
);

#[allow(clippy::too_many_arguments)]
fn extract_teacher_taps_and_topk<B>(
    teacher: &CausalLm<f32, B>,
    input_ids: &[usize],
    tap_layers: &[usize],
    top_k: usize,
    temperature: f64,
    chunk_tokens: usize,
    need_taps: bool,
    need_topk: bool,
) -> Result<TeacherTargets<B>, String>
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
    let _guard = coeus_autograd::no_grad_guard();
    let backend = B::default();
    let n = input_ids.len();
    let ids_u32: Vec<u32> = input_ids
        .iter()
        .map(|&id| u32::try_from(id).map_err(|_| format!("token id {id} overflows u32")))
        .collect::<Result<_, _>>()?;
    let inp = coeus_tensor::Tensor::from_slice_on([1, n], &ids_u32, &backend)
        .map_err(|e| e.to_string())?;
    let active_taps = if need_taps { tap_layers } else { &[] };

    let mut inner_err: Option<String> = None;
    let res = backend.with_batch(|_| {
        match (|| -> Result<TeacherTargets<B>, String> {
            let (hidden, taps_v) = teacher
                .forward_hidden_with_taps_u32(&inp, 0, active_taps)
                .map_err(|e| e.to_string())?;
            let taps_out = if need_taps {
                Some(taps_v.into_iter().map(|v| v.tensor).collect())
            } else {
                None
            };
            if !need_topk || top_k == 0 {
                return Ok((taps_out, None, None, 0));
            }
            let v = teacher.config.vocab_size;
            let k = top_k.min(v);
            let inv_t = 1.0 / temperature.max(1e-6);
            let d = teacher.config.hidden_size;
            let hidden_flat = hidden
                .tensor
                .to_contiguous_on(&backend)
                .map_err(|e| e.to_string())?
                .reshape([n, d]);
            let mut out_ids = Vec::with_capacity(n * k);
            let mut out_lps = Vec::with_capacity(n * k);
            let mut row_scaled = Vec::with_capacity(v);
            let mut row_pairs: Vec<(u32, f64)> = Vec::with_capacity(v);
            let mut start = 0usize;
            while start < n {
                let end = (start + chunk_tokens.max(1)).min(n);
                let h_slice = hidden_flat.slice(&[(start, end), (0, d)]);
                let h_var = coeus_autograd::Var::new(h_slice, false).map_err(|e| e.to_string())?;
                let chunk_logits = teacher.project_lm_head(&h_var).map_err(|e| e.to_string())?;
                let host = chunk_logits
                    .tensor
                    .host_cow_on(&backend)
                    .map_err(|e| e.to_string())?;
                for local_row in 0..(end - start) {
                    let base = local_row * v;
                    row_scaled.clear();
                    let mut max_u = f64::NEG_INFINITY;
                    for c in 0..v {
                        let u = f64::from(host[base + c]) * inv_t;
                        if u > max_u {
                            max_u = u;
                        }
                        row_scaled.push(u);
                    }
                    let mut sum_exp = 0.0_f64;
                    for &u in &row_scaled {
                        sum_exp += (u - max_u).exp();
                    }
                    let lse = max_u + sum_exp.ln();
                    row_pairs.clear();
                    for (c, &u) in row_scaled.iter().enumerate() {
                        row_pairs.push((
                            u32::try_from(c)
                                .map_err(|_| format!("vocab index {c} overflows u32"))?,
                            u - lse,
                        ));
                    }
                    if k < v {
                        row_pairs.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
                        row_pairs.truncate(k);
                    }
                    row_pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
                    for &(id, lp) in &row_pairs {
                        out_ids.push(id);
                        out_lps.push(lp as f32);
                    }
                }
                start = end;
            }
            Ok((taps_out, Some(out_ids), Some(out_lps), k))
        })() {
            Ok(v) => Ok(Some(v)),
            Err(e) => {
                inner_err = Some(e);
                Ok(None)
            }
        }
    });
    match (inner_err, res) {
        (Some(err), _) => Err(err),
        (None, Err(e)) => Err(e.to_string()),
        (None, Ok(Some(v))) => Ok(v),
        (None, Ok(None)) => Err("teacher extraction batch returned no result".to_owned()),
    }
}

fn run_looped_eval_answers<B>(
    label: &str,
    model: &LoopedCausalLm<f32, B>,
    tokenizer: &LoadedTokenizer,
    template: ChatTemplate,
    max_new_tokens_cap: Option<usize>,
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
    let suite = AnswerEvalSuite::atlas_default();
    let mut passed_count = 0usize;
    let mut sum_tok_s = 0.0_f64;
    let mut sum_loops = 0.0_f64;
    let mut sum_skip = 0.0_f64;
    write_line(&format!("--- {label} eval-answers ---")).map_err(|e| e.to_string())?;
    for probe in &suite.probes {
        let cap = if scratch {
            16
        } else {
            max_new_tokens_cap.map_or(probe.max_new_tokens, |m| probe.max_new_tokens.min(m))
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
        "{label} eval-answers: {passed_count}/{} | mean_tok/s={:.1} mean_loops={:.2} mean_mod_skip={:.1}%",
        suite.probes.len(),
        sum_tok_s / n,
        sum_loops / n,
        sum_skip / n
    ))
    .map_err(|e| e.to_string())?;
    Ok(passed_count)
}

#[allow(clippy::too_many_lines)]
fn run_loop_distill_on<B>(args: &LoopDistillArgs, device_label: &str) -> Result<(), String>
where
    B: coeus_ops::BackendOps<f32>
        + coeus_nn::SdpAttentionDispatch<f32>
        + coeus_ops::AttentionOps<f32>
        + coeus_ops::RotateHalfOps<f32>
        + coeus_ops::RandomInitOps<f32>
        + coeus_ops::OptimizerOps<f32>
        + coeus_ops::CatOps<f32>
        + coeus_ops::EmbeddingOps<f32>
        + coeus_ops::BatchControlOps
        + Default
        + 'static,
{
    let (teacher_opt, tokenizer, base_cfg) = if args.scratch {
        let tok = ByteTokenizer;
        let mut cfg = CausalLmConfig::tiny_scratch(tok.vocab_size());
        cfg.num_hidden_layers = args.prelude + args.core_blocks * 2 + args.coda;
        cfg.max_position_embeddings = 1_048_576;
        let teacher = CausalLm::<f32, B>::new(cfg.clone(), 42)?;
        (Some(teacher), LoadedTokenizer::Byte(tok), cfg)
    } else {
        let dir = args
            .model_dir
            .as_ref()
            .ok_or("missing --model-dir when --scratch is false")?;
        let teacher = CausalLm::<f32, B>::from_safetensors_dir(dir)?;
        let cfg = teacher.config.clone();
        let tok = load_tokenizer(Some(dir))?;
        (Some(teacher), tok, cfg)
    };
    let resolved_template = args
        .template
        .unwrap_or_else(|| tokenizer.suggested_chat_template());

    let looped_cfg = LoopedConfig {
        base: base_cfg,
        prelude_layers: args.prelude,
        core_blocks: args.core_blocks,
        num_loops: args.loops,
        coda_layers: args.coda,
        shared_kv_across_loops: args.shared_kv,
        use_prelude_injection: true,
        log_length_scale_alpha: 0.1,
        rope_table_cap: 4096,
        mol: MolConfig {
            enabled: args.mol_enabled,
            target_avg_loops: args.mol_target,
            budget_loss_weight: 0.05,
            exit_threshold: args.mol_exit_threshold,
            min_loops: 1,
        },
        mod_cfg: ModConfig {
            enabled: args.mod_capacity < 1.0,
            capacity_ratio: args.mod_capacity,
            min_seq_len: 8,
            aux_loss_weight: 0.02,
        },
        moh: None,
        moe: None,
        moe_upcycle: coeus_nn::MoeUpcycleStrategy::ReZeroShared,
    };

    let mut model = if let Some(ref teacher) = teacher_opt {
        LoopedCausalLm::<f32, B>::from_causal_lm(teacher, looped_cfg, args.init, args.lora_rank, 7)?
    } else {
        LoopedCausalLm::<f32, B>::new(looped_cfg, args.lora_rank, 7)?
    };
    if !args.scratch {
        model.freeze_embeddings()?;
    }
    let stats = model.memory_stats(teacher_opt.as_ref().map(CausalLm::total_parameters));
    write_line(&format!(
        "=== LoopedCausalLm ({device_label}) [init={:?}, template={resolved_template:?}] ===\n  unique_blocks={} effective_layers={} | params: {} -> {} ({:.2}x)\n  kv_caches: {} -> {} ({:.2}x) | rope_table={:.2} MiB | mol_exit={:.2} mod_cap={:.2}",
        args.init,
        stats.unique_blocks,
        stats.effective_layers,
        stats.teacher_params,
        stats.looped_params,
        stats.param_compression_ratio,
        stats.teacher_kv_caches,
        stats.unique_kv_caches,
        stats.kv_compression_ratio,
        (stats.rope_table_bytes as f64) / (1024.0 * 1024.0),
        args.mol_exit_threshold,
        args.mod_capacity,
    ))
    .map_err(|e| e.to_string())?;

    let default_gen_max = args.max_new_tokens.unwrap_or(256);
    let (prompt_ids, gen_cfg) = prepare_generate_inputs(
        &tokenizer,
        &args.prompt,
        if args.scratch {
            default_gen_max.min(16)
        } else {
            default_gen_max
        },
        0.0,
        1.0,
        resolved_template,
    );

    let pre_gen = model.generate_with_metrics(&prompt_ids, &gen_cfg, 256)?;
    let pre_text = tokenizer.decode(&pre_gen.token_ids);
    write_line(&format!(
        "Pre-distill: tok/s={:.1} avg_loops={:.2} hist={:?} mod_skip={:.1}%\n  output: {:?}",
        pre_gen.tok_per_sec,
        pre_gen.avg_loops_per_token,
        pre_gen.loop_exit_histogram,
        pre_gen.mod_tokens_skipped_pct,
        pre_text
    ))
    .map_err(|e| e.to_string())?;

    if args.eval_answers {
        let _ = run_looped_eval_answers(
            "Pre-distill",
            &model,
            &tokenizer,
            resolved_template,
            args.max_new_tokens,
            args.scratch,
        )?;
    }

    // Stage 1: Distillation loop with real frozen-teacher hidden taps + top-K KL.
    let eff_kd_w = args
        .kd_weight
        .unwrap_or(if args.scratch { 0.0 } else { 0.5 });
    let eff_hid_w = args
        .hidden_weight
        .unwrap_or(if args.scratch { 0.0 } else { 0.5 });
    let eff_ce_w = if args.scratch { 1.0 } else { 0.5 };
    let need_teacher_targets = !args.scratch && (eff_kd_w > 0.0 || eff_hid_w > 0.0);

    type PreparedSample<Bk> = (
        LoopedDistillSample,
        Option<Vec<coeus_tensor::Tensor<f32, Bk>>>,
    );
    let mut prepared: Vec<PreparedSample<B>> = Vec::new();
    let mut teacher_tap_count = 0usize;
    let mut teacher_dim = model.config.base.hidden_size;

    if args.distill_steps > 0 {
        let turn_sets: Vec<Vec<ChatTurn>> = if args.scratch {
            vec![scratch_demo_turns()]
        } else if let Some(ref replay_path) = args.replay {
            let buf = ReplayBuffer::load_jsonl(replay_path).map_err(|e| e.to_string())?;
            if buf.is_empty() {
                return Err(format!(
                    "replay buffer at {} is empty",
                    replay_path.display()
                ));
            }
            // Cap extracted samples to avoid holding unbounded GPU teacher taps in VRAM.
            let sample_cap = args.distill_steps.min(buf.len()).min(64);
            let rcfg = coeus_llm::continual::ReplayConfig {
                new_ratio: 0.0,
                ..coeus_llm::continual::ReplayConfig::default()
            };
            buf.sample_batch(&[], sample_cap, &rcfg)
                .into_iter()
                .map(|r| r.turns)
                .collect()
        } else {
            loop_distill_domain_corpus()
        };

        let tap_layers: Vec<usize> = if let Some(ref teacher) = teacher_opt {
            let t_layers = teacher.layers.len();
            teacher_dim = teacher.config.hidden_size;
            let mid_len = t_layers.saturating_sub(args.prelude + args.coda).max(1);
            let mut tl = Vec::with_capacity(1 + args.loops);
            tl.push(
                args.prelude
                    .saturating_sub(1)
                    .min(t_layers.saturating_sub(1)),
            );
            for r in 0..args.loops {
                let idx = (args.prelude + ((r + 1) * mid_len) / args.loops)
                    .saturating_sub(1)
                    .min(t_layers.saturating_sub(1));
                tl.push(idx);
            }
            tl
        } else {
            Vec::new()
        };
        teacher_tap_count = tap_layers.len();

        let max_seq = 256usize;
        for turns in &turn_sets {
            let enc = resolved_template.encode_conversation(turns, &tokenizer);
            let len = enc.input_ids.len().min(max_seq);
            if len < 2 || !enc.assistant_mask[..len].iter().any(|&m| m) {
                continue;
            }
            let input_ids = enc.input_ids[..len].to_vec();
            let target_ids = enc.target_ids[..len].to_vec();
            let assistant_mask = enc.assistant_mask[..len].to_vec();
            let (t_taps, t_ids, t_lps, top_k) = if need_teacher_targets {
                if let Some(ref teacher) = teacher_opt {
                    extract_teacher_taps_and_topk(
                        teacher,
                        &input_ids,
                        &tap_layers,
                        32,
                        2.0,
                        32,
                        eff_hid_w > 0.0,
                        eff_kd_w > 0.0,
                    )?
                } else {
                    (None, None, None, 0)
                }
            } else {
                (None, None, None, 0)
            };
            prepared.push((
                LoopedDistillSample {
                    input_ids,
                    target_ids,
                    assistant_mask,
                    teacher_top_ids: t_ids,
                    teacher_top_logprobs: t_lps,
                    top_k,
                },
                t_taps,
            ));
        }
        if prepared.is_empty() {
            return Err("no usable training conversations found for loop-distill".to_owned());
        }
    }

    // Reclaim teacher GPU memory (~2.4 GiB for Qwen3-0.6B f32) before AdamW allocates states.
    drop(teacher_opt);

    if args.distill_steps > 0 {
        let loss_cfg = HybridDistillationConfig {
            ce_weight: eff_ce_w,
            kd_weight: eff_kd_w,
            anchor_kl_weight: 0.0,
            temperature: 2.0,
            divergence: DivergenceKind::ForwardKl,
            ..HybridDistillationConfig::default()
        };
        let student_hidden = model.config.base.hidden_size;
        let make_projs = |hid_w: f64| -> Result<Option<HiddenDistillProjectors<f32, B>>, String> {
            if hid_w > 0.0 && need_teacher_targets && teacher_tap_count > 0 {
                Ok(Some(HiddenDistillProjectors::new(
                    teacher_tap_count,
                    student_hidden,
                    teacher_dim,
                    42,
                )?))
            } else {
                Ok(None)
            }
        };

        write_line(&format!(
            "--- Stage 1: Distillation ({} samples, ce={:.2}, kd={:.2}, hid={:.2}, warmup={}) ---",
            prepared.len(),
            eff_ce_w,
            eff_kd_w,
            eff_hid_w,
            args.adapter_warmup_steps
        ))
        .map_err(|e| e.to_string())?;

        let warmup = args.adapter_warmup_steps.min(args.distill_steps);
        let mut carried_projs: Option<HiddenDistillProjectors<f32, B>> = None;
        let mut global_step = 0usize;
        if warmup > 0 {
            model.freeze_core_for_adapter_stage()?;
            let mut wt = LoopedDistillTrainer::new_with_projectors(
                &model,
                args.lr * 3.0,
                0.0,
                1.0,
                1,
                warmup,
                loss_cfg.clone(),
                eff_hid_w,
                make_projs(eff_hid_w)?,
            )?;
            for _ in 0..warmup {
                let (sample, taps_opt) = &prepared[global_step % prepared.len()];
                let m = wt.train_step(&mut model, sample, None, taps_opt.as_deref(), None)?;
                global_step += 1;
                if global_step == 1 || global_step == warmup || global_step.is_multiple_of(4) {
                    write_line(&format!(
                        "  warmup {:>3}: loss={:.4} mol={:.4} mod={:.4} avg_loops={:.2} mod_skip={:.1}% gnorm={:.3}",
                        global_step, m.total_loss, m.mol_budget_loss, m.mod_aux_loss, m.avg_loops, m.mod_tokens_skipped_pct, m.grad_norm
                    ))
                    .map_err(|e| e.to_string())?;
                }
            }
            carried_projs = wt.projectors.take();
            drop(wt);
            model.unfreeze_transformer_blocks()?;
        }

        let remaining = args.distill_steps.saturating_sub(warmup);
        if remaining > 0 {
            if !args.scratch {
                model.freeze_embeddings()?;
            }
            let stage1b_projs = match carried_projs {
                Some(p) => Some(p),
                None => make_projs(eff_hid_w)?,
            };
            let mut trainer = LoopedDistillTrainer::new_with_projectors(
                &model,
                args.lr,
                0.0,
                1.0,
                (remaining / 10).max(1),
                remaining,
                loss_cfg,
                eff_hid_w,
                stage1b_projs,
            )?;
            for local in 0..remaining {
                let (sample, taps_opt) = &prepared[global_step % prepared.len()];
                let m = trainer.train_step(&mut model, sample, None, taps_opt.as_deref(), None)?;
                global_step += 1;
                if local == 0 || local + 1 == remaining || global_step.is_multiple_of(4) {
                    write_line(&format!(
                        "  step {:>3}: loss={:.4} mol={:.4} mod={:.4} avg_loops={:.2} mod_skip={:.1}% gnorm={:.3}",
                        global_step, m.total_loss, m.mol_budget_loss, m.mod_aux_loss, m.avg_loops, m.mod_tokens_skipped_pct, m.grad_norm
                    ))
                    .map_err(|e| e.to_string())?;
                }
            }
        }
    }

    // Stage 2: GRPO verifiable-reward RL.
    if args.grpo_steps > 0 {
        let grpo_cfg = GrpoConfig {
            group_size: args.group_size,
            kl_beta: 0.04,
            clip_eps: 0.2,
            max_new_tokens: if args.scratch { 12 } else { 96 },
            temperature: 0.8,
            mol_budget_weight: 0.02,
            loop_efficiency_bonus: 0.15,
            lr: args.lr * 0.25,
            grad_clip: 1.0,
            top_k_cap: 32,
        };
        let mut grpo = GrpoTrainer::new(&model, grpo_cfg, 123)?;
        type GrpoStageBundle<Bk> = (
            Option<LoopedCausalLm<f32, Bk>>,
            Vec<(GrpoPrompt, Vec<usize>)>,
            Vec<usize>,
        );
        let (ref_model_opt, prompts, stop_ids): GrpoStageBundle<B> = if args.scratch {
            let gp = GrpoPrompt {
                id: "ultrasound_acoustic_impedance".to_owned(),
                prompt: args.prompt.clone(),
                domain: "ultrasound".to_owned(),
                verifier: GrpoVerifierKind::BalancedThink,
            };
            let (p_ids, _gcfg) =
                prepare_generate_inputs(&tokenizer, &gp.prompt, 12, 0.8, 1.0, resolved_template);
            (None, vec![(gp, p_ids)], Vec::new())
        } else {
            let ps = loop_distill_grpo_prompts()
                .into_iter()
                .map(|gp| {
                    let (p_ids, _gcfg) = prepare_generate_inputs(
                        &tokenizer,
                        &gp.prompt,
                        96,
                        0.8,
                        1.0,
                        resolved_template,
                    );
                    (gp, p_ids)
                })
                .collect();
            (Some(model.clone()), ps, gen_cfg.stop_token_ids.clone())
        };
        write_line(&format!(
            "--- Stage 2: GRPO ({} non-leaked prompts, ref={}) ---",
            prompts.len(),
            ref_model_opt.is_some()
        ))
        .map_err(|e| e.to_string())?;
        for step_idx in 0..args.grpo_steps {
            let (prompt, p_ids) = &prompts[step_idx % prompts.len()];
            let (m, _rollouts) = grpo.train_step_with_prompt_ids(
                &mut model,
                ref_model_opt.as_ref(),
                &tokenizer,
                prompt,
                p_ids,
                &stop_ids,
            )?;
            write_line(&format!(
                "  grpo {:>3} [{}]: reward={:.3} (max={:.3}) pass={:.2} kl={:.4} loops={:.2} loss={:.4} gnorm={:.3}",
                m.step, prompt.id, m.mean_reward, m.max_reward, m.pass_rate, m.mean_kl, m.mean_loops, m.policy_loss, m.grad_norm
            ))
            .map_err(|e| e.to_string())?;
        }
    }

    let post_gen = model.generate_with_metrics(&prompt_ids, &gen_cfg, 256)?;
    let post_text = tokenizer.decode(&post_gen.token_ids);
    write_line(&format!(
        "Post-distill: tok/s={:.1} avg_loops={:.2} hist={:?} mod_skip={:.1}%\n  output: {:?}",
        post_gen.tok_per_sec,
        post_gen.avg_loops_per_token,
        post_gen.loop_exit_histogram,
        post_gen.mod_tokens_skipped_pct,
        post_text
    ))
    .map_err(|e| e.to_string())?;

    if args.eval_answers {
        let _ = run_looped_eval_answers(
            "Post-distill",
            &model,
            &tokenizer,
            resolved_template,
            args.max_new_tokens,
            args.scratch,
        )?;
    }

    #[cfg(feature = "metal")]
    if device_label == "metal" {
        if let Ok(bg) = coeus_metal::metal_bind_group_cache_stats() {
            write_line(&format!(
                "Metal BindGroupCacheStats: hits={} misses={} evictions={} entries={}",
                bg.hits, bg.misses, bg.evictions, bg.entries
            ))
            .map_err(|e| e.to_string())?;
        }
        if let Ok(sp) = coeus_metal::metal_storage_pool_stats() {
            write_line(&format!(
                "Metal StoragePoolStats: hits={} misses={} evictions={} pooled_bytes={}",
                sp.hits, sp.misses, sp.evictions, sp.pooled_bytes
            ))
            .map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

#[derive(Debug, Clone)]
struct MergeAdapterArgs {
    model_dir: PathBuf,
    adapter: PathBuf,
    output_dir: PathBuf,
    dtype: DtypeKind,
}

fn parse_merge_adapter_args(args: &[String]) -> Result<Option<MergeAdapterArgs>, String> {
    let mut model_dir = None;
    let mut adapter = None;
    let mut output_dir = None;
    let mut dtype = None;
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
            "--adapter" => {
                set_once(
                    &mut adapter,
                    PathBuf::from(take_flag_value(args, &mut i, flag, inline)?),
                    flag,
                )?;
            }
            "--output-dir" => {
                set_once(
                    &mut output_dir,
                    PathBuf::from(take_flag_value(args, &mut i, flag, inline)?),
                    flag,
                )?;
            }
            "--dtype" => {
                set_once(
                    &mut dtype,
                    parse_dtype_value(take_flag_value(args, &mut i, flag, inline)?)?,
                    flag,
                )?;
            }
            other => return Err(format!("unknown merge-adapter flag '{other}'")),
        }
    }
    Ok(Some(MergeAdapterArgs {
        model_dir: model_dir.ok_or("missing required --model-dir <dir>")?,
        adapter: adapter.ok_or("missing required --adapter <path>")?,
        output_dir: output_dir.ok_or("missing required --output-dir <dir>")?,
        dtype: dtype.unwrap_or(DtypeKind::F16),
    }))
}

#[derive(Debug, Clone)]
struct EvalAnswersArgs {
    model_dir: Option<PathBuf>,
    adapter: Option<PathBuf>,
    no_merge_adapter: bool,
    suite: Option<PathBuf>,
    max_new_tokens: Option<usize>,
    temperature: f64,
    speculative_draft: Option<usize>,
    template: Option<ChatTemplate>,
    dtype: DtypeKind,
    device: DeviceKind,
    as_json: bool,
}

fn parse_eval_answers_args(args: &[String]) -> Result<Option<EvalAnswersArgs>, String> {
    let mut model_dir = None;
    let mut scratch = false;
    let mut adapter = None;
    let mut no_merge_adapter = false;
    let mut suite = None;
    let mut max_new_tokens = None;
    let mut temperature = None;
    let mut speculative_draft = None;
    let mut template = None;
    let mut dtype = None;
    let mut device = None;
    let mut as_json = false;
    let mut i = 0;
    while i < args.len() {
        let (flag, inline) = split_flag(args[i].as_str());
        match flag {
            "--help" | "-h" => return Ok(None),
            "--scratch" => {
                if inline.is_some() {
                    return Err("--scratch does not take a value".into());
                }
                if scratch {
                    return Err("duplicate --scratch flag".into());
                }
                scratch = true;
                i += 1;
            }
            "--model-dir" => {
                set_once(
                    &mut model_dir,
                    PathBuf::from(take_flag_value(args, &mut i, flag, inline)?),
                    flag,
                )?;
            }
            "--adapter" => {
                set_once(
                    &mut adapter,
                    PathBuf::from(take_flag_value(args, &mut i, flag, inline)?),
                    flag,
                )?;
            }
            "--no-merge-adapter" => {
                if inline.is_some() {
                    return Err("--no-merge-adapter does not take a value".into());
                }
                if no_merge_adapter {
                    return Err("duplicate --no-merge-adapter flag".into());
                }
                no_merge_adapter = true;
                i += 1;
            }
            "--suite" => {
                set_once(
                    &mut suite,
                    PathBuf::from(take_flag_value(args, &mut i, flag, inline)?),
                    flag,
                )?;
            }
            "--max-new-tokens" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(&mut max_new_tokens, parse_pos_usize(raw, flag)?, flag)?;
            }
            "--temperature" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(
                    &mut temperature,
                    parse_f64_with(raw, flag, ">= 0", |v| v >= 0.0)?,
                    flag,
                )?;
            }
            "--speculative-draft" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(&mut speculative_draft, parse_pos_usize(raw, flag)?, flag)?;
            }
            "--template" => {
                set_once(
                    &mut template,
                    parse_template_value(take_flag_value(args, &mut i, flag, inline)?)?,
                    flag,
                )?;
            }
            "--dtype" => {
                set_once(
                    &mut dtype,
                    parse_dtype_value(take_flag_value(args, &mut i, flag, inline)?)?,
                    flag,
                )?;
            }
            "--device" => {
                set_once(
                    &mut device,
                    parse_device_value(take_flag_value(args, &mut i, flag, inline)?)?,
                    flag,
                )?;
            }
            "--json" => {
                if inline.is_some() {
                    return Err("--json does not take a value".into());
                }
                if as_json {
                    return Err("duplicate --json flag".into());
                }
                as_json = true;
                i += 1;
            }
            other => return Err(format!("unknown eval-answers flag '{other}'")),
        }
    }
    if model_dir.is_some() && scratch {
        return Err("cannot specify both --model-dir and --scratch".to_owned());
    }
    if model_dir.is_none() && !scratch {
        return Err("eval-answers requires either --model-dir <dir> or --scratch".to_owned());
    }
    Ok(Some(EvalAnswersArgs {
        model_dir,
        adapter,
        no_merge_adapter,
        suite,
        max_new_tokens,
        temperature: temperature.unwrap_or(0.0),
        speculative_draft,
        template,
        dtype: dtype.unwrap_or(DtypeKind::F32),
        device: device.unwrap_or(DeviceKind::Cpu),
        as_json,
    }))
}

#[derive(Debug, Clone)]
struct GenerateArgs {
    prompt: String,
    model_dir: Option<PathBuf>,
    adapter: Option<PathBuf>,
    no_merge_adapter: bool,
    max_new_tokens: usize,
    temperature: f64,
    repetition_penalty: Option<f64>,
    sliding_window: Option<usize>,
    sink_tokens: usize,
    kv_sparse_top_k: Option<usize>,
    speculative_draft: Option<usize>,
    batch_size: usize,
    template: Option<ChatTemplate>,
    dtype: DtypeKind,
    device: DeviceKind,
}

fn parse_generate_args(args: &[String]) -> Result<Option<GenerateArgs>, String> {
    let mut prompt = None;
    let mut model_dir = None;
    let mut scratch = false;
    let mut adapter = None;
    let mut no_merge_adapter = false;
    let mut max_new_tokens = None;
    let mut temperature = None;
    let mut repetition_penalty = None;
    let mut sliding_window = None;
    let mut sink_tokens = None;
    let mut kv_sparse_top_k = None;
    let mut speculative_draft = None;
    let mut batch_size = None;
    let mut template = None;
    let mut dtype = None;
    let mut device = None;
    let mut i = 0;
    while i < args.len() {
        let (flag, inline) = split_flag(args[i].as_str());
        match flag {
            "--help" | "-h" => return Ok(None),
            "--scratch" => {
                if inline.is_some() {
                    return Err("--scratch does not take a value".into());
                }
                if scratch {
                    return Err("duplicate --scratch flag".into());
                }
                scratch = true;
                i += 1;
            }
            "--prompt" => {
                set_once(
                    &mut prompt,
                    take_raw_value(args, &mut i, flag, inline)?.to_owned(),
                    flag,
                )?;
            }
            "--model-dir" => {
                set_once(
                    &mut model_dir,
                    PathBuf::from(take_flag_value(args, &mut i, flag, inline)?),
                    flag,
                )?;
            }
            "--adapter" => {
                set_once(
                    &mut adapter,
                    PathBuf::from(take_flag_value(args, &mut i, flag, inline)?),
                    flag,
                )?;
            }
            "--no-merge-adapter" => {
                if inline.is_some() {
                    return Err("--no-merge-adapter does not take a value".into());
                }
                if no_merge_adapter {
                    return Err("duplicate --no-merge-adapter flag".into());
                }
                no_merge_adapter = true;
                i += 1;
            }
            "--max-new-tokens" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                let v: usize = raw
                    .parse()
                    .map_err(|_| format!("invalid --max-new-tokens integer '{raw}'"))?;
                set_once(&mut max_new_tokens, v, flag)?;
            }
            "--temperature" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(
                    &mut temperature,
                    parse_f64_with(raw, flag, ">= 0", |v| v >= 0.0)?,
                    flag,
                )?;
            }
            "--repetition-penalty" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(
                    &mut repetition_penalty,
                    parse_f64_with(raw, flag, "> 0", |v| v > 0.0)?,
                    flag,
                )?;
            }
            "--sliding-window" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                let v: usize = raw
                    .parse()
                    .map_err(|_| format!("invalid --sliding-window integer '{raw}'"))?;
                set_once(&mut sliding_window, v, flag)?;
            }
            "--sink-tokens" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                let v: usize = raw
                    .parse()
                    .map_err(|_| format!("invalid --sink-tokens integer '{raw}'"))?;
                set_once(&mut sink_tokens, v, flag)?;
            }
            "--kv-sparse-top-k" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                let v: usize = raw
                    .parse()
                    .map_err(|_| format!("invalid --kv-sparse-top-k integer '{raw}'"))?;
                set_once(&mut kv_sparse_top_k, v, flag)?;
            }
            "--speculative-draft" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                set_once(&mut speculative_draft, parse_pos_usize(raw, flag)?, flag)?;
            }
            "--batch-size" => {
                let raw = take_flag_value(args, &mut i, flag, inline)?;
                let v = parse_pos_usize(raw, flag)?;
                if v > 8 {
                    return Err(format!("--batch-size must be in 1..=8, got {v}"));
                }
                set_once(&mut batch_size, v, flag)?;
            }
            "--template" => {
                set_once(
                    &mut template,
                    parse_template_value(take_flag_value(args, &mut i, flag, inline)?)?,
                    flag,
                )?;
            }
            "--dtype" => {
                set_once(
                    &mut dtype,
                    parse_dtype_value(take_flag_value(args, &mut i, flag, inline)?)?,
                    flag,
                )?;
            }
            "--device" => {
                set_once(
                    &mut device,
                    parse_device_value(take_flag_value(args, &mut i, flag, inline)?)?,
                    flag,
                )?;
            }
            other => return Err(format!("unknown generate flag '{other}'")),
        }
    }
    if model_dir.is_some() && scratch {
        return Err("cannot specify both --model-dir and --scratch".to_owned());
    }
    if model_dir.is_none() && !scratch {
        return Err("generate requires either --model-dir <dir> or --scratch".to_owned());
    }
    if sliding_window == Some(0) {
        return Err("--sliding-window must be > 0".to_owned());
    }
    if sliding_window.is_some() && kv_sparse_top_k.is_some() {
        return Err("--sliding-window and --kv-sparse-top-k are mutually exclusive".to_owned());
    }
    let resolved_sink = sink_tokens.unwrap_or(0);
    if resolved_sink > 0 && sliding_window.is_none() && kv_sparse_top_k.is_none() {
        return Err("--sink-tokens > 0 requires --sliding-window or --kv-sparse-top-k".to_owned());
    }
    let resolved_batch = batch_size.unwrap_or(1);
    if resolved_batch > 1 && speculative_draft.is_some() {
        return Err("--batch-size > 1 and --speculative-draft are mutually exclusive".to_owned());
    }
    let prompt = prompt.ok_or("missing required --prompt <text>")?;
    Ok(Some(GenerateArgs {
        prompt,
        model_dir,
        adapter,
        no_merge_adapter,
        max_new_tokens: max_new_tokens.unwrap_or(32),
        temperature: temperature.unwrap_or(0.0),
        repetition_penalty,
        sliding_window,
        sink_tokens: resolved_sink,
        kv_sparse_top_k,
        speculative_draft,
        batch_size: resolved_batch,
        template,
        dtype: dtype.unwrap_or(DtypeKind::F32),
        device: device.unwrap_or(DeviceKind::Cpu),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_generate_args_accepts_subquadratic_kv_flags() {
        let raw_swa: Vec<String> = [
            "--scratch",
            "--prompt",
            "hello",
            "--sliding-window",
            "256",
            "--sink-tokens",
            "4",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        let parsed = parse_generate_args(&raw_swa)
            .expect("valid SWA flags must parse")
            .expect("not help");
        assert_eq!(parsed.prompt, "hello");
        assert_eq!(parsed.sliding_window, Some(256));
        assert_eq!(parsed.sink_tokens, 4);
        assert_eq!(parsed.kv_sparse_top_k, None);

        let raw_sparse: Vec<String> = ["--scratch", "--prompt", "hello", "--kv-sparse-top-k", "8"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let parsed_sp = parse_generate_args(&raw_sparse)
            .expect("valid sparse flags must parse")
            .expect("not help");
        assert_eq!(parsed_sp.kv_sparse_top_k, Some(8));
        assert_eq!(parsed_sp.sink_tokens, 0);
    }

    #[test]
    fn parse_generate_args_rejects_invalid_subquadratic_kv_flags() {
        let bad: Vec<String> = ["--scratch", "--prompt", "hi", "--sliding-window", "abc"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        assert!(parse_generate_args(&bad).is_err());

        let bad_k: Vec<String> = ["--scratch", "--prompt", "hi", "--kv-sparse-top-k", "-1"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        assert!(parse_generate_args(&bad_k).is_err());

        let conflict: Vec<String> = [
            "--scratch",
            "--prompt",
            "hi",
            "--sliding-window",
            "64",
            "--kv-sparse-top-k",
            "4",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        assert!(parse_generate_args(&conflict)
            .expect_err("expected mutual exclusion error")
            .contains("mutually exclusive"));

        let zero_win: Vec<String> = ["--scratch", "--prompt", "hi", "--sliding-window", "0"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        assert!(parse_generate_args(&zero_win)
            .expect_err("expected > 0 error")
            .contains("> 0"));

        let orphan_sink: Vec<String> = ["--scratch", "--prompt", "hi", "--sink-tokens", "4"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        assert!(parse_generate_args(&orphan_sink)
            .expect_err("expected requires error")
            .contains("requires"));
    }

    #[test]
    fn parse_generate_args_accepts_q4_and_batch_size_and_rejects_invalid() {
        let ok: Vec<String> = [
            "--model-dir",
            "/tmp/m",
            "--prompt",
            "hi",
            "--dtype",
            "q4",
            "--device",
            "metal",
            "--batch-size",
            "8",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        let parsed = parse_generate_args(&ok)
            .expect("valid q4 batch flags")
            .expect("not help");
        assert_eq!(parsed.dtype, DtypeKind::Q4);
        assert_eq!(parsed.device, DeviceKind::Metal);
        assert_eq!(parsed.batch_size, 8);

        let ok_q8: Vec<String> = [
            "--model-dir",
            "/tmp/m",
            "--prompt",
            "hi",
            "--dtype",
            "q8",
            "--device",
            "metal",
            "--batch-size",
            "4",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        let parsed_q8 = parse_generate_args(&ok_q8)
            .expect("valid q8 batch flags")
            .expect("not help");
        assert_eq!(parsed_q8.dtype, DtypeKind::Q8);
        assert_eq!(parsed_q8.batch_size, 4);

        let too_big: Vec<String> = ["--scratch", "--prompt", "hi", "--batch-size", "9"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        assert!(parse_generate_args(&too_big).is_err());

        let conflict: Vec<String> = [
            "--scratch",
            "--prompt",
            "hi",
            "--batch-size",
            "4",
            "--speculative-draft",
            "4",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        assert!(parse_generate_args(&conflict)
            .expect_err("expected mutual exclusion")
            .contains("mutually exclusive"));
    }
}
