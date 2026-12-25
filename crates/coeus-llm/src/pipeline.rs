//! Reusable continual distillation run pipelines, deterministic corpus
//! splitting, adapter/optimizer checkpointing, and lineage manifests.

use crate::continual::eval::{BenchmarkSuite, EvalResult, PromotionDecision, PromotionGate};
use crate::continual::replay::{ReplayBuffer, ReplayConfig};
use crate::continual::schema::{ConversationRecord, DomainTag, VerificationStatus};
use crate::distill::{
    DistillationTrainer, SequencePacker, StepMetrics, TeacherExampleRecord, TrainerConfig,
    TrainingSample,
};
use crate::model::CausalLm;
use crate::tokenizer::{BpeTokenizer, ByteTokenizer, ChatTemplate, Tokenizer};
use coeus_core::FloatElement;
use coeus_nn::LoraConfig;
use coeus_tensor::{load_safetensors, save_safetensors, StateLimits};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static MANIFEST_SAVE_NONCE: AtomicU64 = AtomicU64::new(0);

/// Lineage and promotion metadata written alongside candidate/promoted adapters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdapterManifest {
    /// Monotonic promoted version number (`0` for unpromoted candidates).
    pub version: u64,
    /// Base model path or identifier (e.g., `"scratch"` or checkpoint dir).
    pub base_model: String,
    /// Path to the saved trainable adapter `safetensors` file.
    pub adapter_path: String,
    /// Optional path to the saved optimizer state `safetensors` file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub optimizer_path: Option<String>,
    /// Cumulative completed optimizer step count.
    pub step: usize,
    /// Domain record counts present in the training buffer.
    pub domains: BTreeMap<DomainTag, usize>,
    /// Mean held-out NLL before this cycle.
    pub baseline_mean_nll: f64,
    /// Mean held-out NLL after this cycle.
    pub candidate_mean_nll: f64,
    /// Whether this candidate passed [`PromotionGate`] and was promoted.
    pub promoted: bool,
    /// Gate rejection reasons when `promoted == false`.
    #[serde(default)]
    pub rejection_reasons: Vec<String>,
    /// Unix epoch timestamp in seconds when this manifest was produced.
    pub timestamp_unix_secs: u64,
}

impl AdapterManifest {
    /// Persist this manifest atomically via a sibling temp file and rename.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if serialization, creation, sync, or rename fails.
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let tmp_name = format!(
            ".{}.tmp-{}-{}",
            path.file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("manifest"),
            std::process::id(),
            MANIFEST_SAVE_NONCE.fetch_add(1, Ordering::Relaxed)
        );
        let tmp_path = match path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.join(tmp_name),
            _ => PathBuf::from(tmp_name),
        };
        let write_res = (|| -> std::io::Result<()> {
            let bytes = serde_json::to_vec_pretty(self).map_err(std::io::Error::other)?;
            let mut file = File::create(&tmp_path)?;
            file.write_all(&bytes)?;
            file.write_all(b"\n")?;
            file.flush()?;
            file.sync_all()?;
            std::fs::rename(&tmp_path, path)
        })();
        if write_res.is_err() {
            let _ = std::fs::remove_file(&tmp_path);
        }
        write_res
    }

    /// Load an [`AdapterManifest`] from JSON on disk.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if reading or JSON parsing fails.
    pub fn load(path: &Path) -> std::io::Result<Self> {
        let bytes = std::fs::read(path)?;
        serde_json::from_slice(&bytes).map_err(std::io::Error::other)
    }
}

/// Deterministic train/eval partition derived from a slice of conversation records.
#[derive(Debug, Clone, Default)]
pub struct CorpusSplit {
    /// Training replay buffer (disjoint from `benchmark`).
    pub train: ReplayBuffer,
    /// Held-out per-domain benchmark suite.
    pub benchmark: BenchmarkSuite,
}

/// Partition verified records deterministically by primary [`DomainTag`] into
/// disjoint training and held-out benchmark sets.
///
/// Failed records are ignored. For each domain with at least 2 records,
/// `eval_per_domain.min(len / 2).max(1)` records are placed in `benchmark` and
/// the remainder in `train` (unless `eval_per_domain == 0`, in which case all
/// records go to `train`).
#[must_use]
pub fn split_train_and_benchmark(
    records: &[ConversationRecord],
    eval_per_domain: usize,
) -> CorpusSplit {
    let mut seen_ids: HashSet<&str> = HashSet::new();
    let mut by_domain: BTreeMap<DomainTag, Vec<ConversationRecord>> = BTreeMap::new();
    for rec in records {
        if matches!(rec.verification, VerificationStatus::Failed { .. }) {
            continue;
        }
        if !seen_ids.insert(rec.conversation_id.as_str()) {
            continue;
        }
        let primary = rec
            .domain_tags
            .first()
            .copied()
            .unwrap_or(DomainTag::General);
        by_domain.entry(primary).or_default().push(rec.clone());
    }

    let mut train = ReplayBuffer::new();
    let mut benchmark = BenchmarkSuite::default();
    for (domain, mut bucket) in by_domain {
        // Stable deterministic ordering by conversation ID.
        bucket.sort_by(|a, b| a.conversation_id.cmp(&b.conversation_id));
        let eval_count = if eval_per_domain == 0 || bucket.len() < 2 {
            0
        } else {
            eval_per_domain.min(bucket.len() / 2).max(1)
        };
        let eval_recs = bucket.split_off(bucket.len() - eval_count);
        for rec in bucket {
            train.push(rec);
        }
        if !eval_recs.is_empty() {
            benchmark.domain_sets.insert(domain, eval_recs);
        }
    }

    CorpusSplit { train, benchmark }
}

/// Concrete tokenizer loaded from a HuggingFace checkpoint directory or
/// defaulting to [`ByteTokenizer`].
#[derive(Clone)]
pub enum LoadedTokenizer {
    /// Built-in 262-token byte tokenizer for scratch models and demos.
    Byte(ByteTokenizer),
    /// HuggingFace `tokenizer.json` ByteLevel BPE tokenizer.
    Bpe(Box<BpeTokenizer>),
}

impl LoadedTokenizer {
    /// Return the recommended [`ChatTemplate`] for this tokenizer (`ChatMl` for
    /// Qwen, `Llama3` for Llama-3, `Plain` for byte/scratch tokenizers).
    #[must_use]
    pub fn suggested_chat_template(&self) -> ChatTemplate {
        match self {
            Self::Byte(_) => ChatTemplate::Plain,
            Self::Bpe(bpe) => bpe.suggested_chat_template().unwrap_or(ChatTemplate::Plain),
        }
    }
}

impl Tokenizer for LoadedTokenizer {
    fn encode(&self, text: &str) -> Vec<usize> {
        match self {
            Self::Byte(t) => t.encode(text),
            Self::Bpe(t) => t.encode(text),
        }
    }

    fn decode(&self, ids: &[usize]) -> String {
        match self {
            Self::Byte(t) => t.decode(ids),
            Self::Bpe(t) => t.decode(ids),
        }
    }

    fn vocab_size(&self) -> usize {
        match self {
            Self::Byte(t) => t.vocab_size(),
            Self::Bpe(t) => t.vocab_size(),
        }
    }

    fn bos_token_id(&self) -> Option<usize> {
        match self {
            Self::Byte(t) => t.bos_token_id(),
            Self::Bpe(t) => t.bos_token_id(),
        }
    }

    fn eos_token_id(&self) -> Option<usize> {
        match self {
            Self::Byte(t) => t.eos_token_id(),
            Self::Bpe(t) => t.eos_token_id(),
        }
    }
}

/// Load `tokenizer.json` from `model_dir` when specified, or return
/// [`LoadedTokenizer::Byte`] only when `model_dir` is `None` (scratch mode).
///
/// # Errors
///
/// Returns an error string if `model_dir` is `Some` and `tokenizer.json` is
/// missing, unreadable, or fails to parse.
pub fn load_tokenizer(model_dir: Option<&Path>) -> Result<LoadedTokenizer, String> {
    if let Some(dir) = model_dir {
        let tok_path = dir.join("tokenizer.json");
        let exists = tok_path
            .try_exists()
            .map_err(|e| format!("failed to check {}: {e}", tok_path.display()))?;
        if !exists {
            return Err(format!(
                "missing required tokenizer file '{}'",
                tok_path.display()
            ));
        }
        let bpe = BpeTokenizer::from_hf_json(&tok_path).map_err(|e| e.to_string())?;
        return Ok(LoadedTokenizer::Bpe(Box::new(bpe)));
    }
    Ok(LoadedTokenizer::Byte(ByteTokenizer))
}

/// Configuration for one continual distillation, evaluation, and promotion cycle.
#[derive(Debug, Clone)]
pub struct ContinualRunConfig {
    /// Root output directory holding `candidate/` and `promoted/` subdirectories.
    pub output_dir: PathBuf,
    /// Chat template used for encoding training and benchmark records.
    pub template: ChatTemplate,
    /// Optional LoRA configuration injected if the model does not already have LoRA active.
    pub lora: Option<LoraConfig>,
    /// Trainer hyperparameters and hybrid distillation loss config.
    pub trainer: TrainerConfig,
    /// Anti-forgetting promotion gate policy.
    pub gate: PromotionGate,
    /// Number of optimizer steps to run in this cycle.
    pub steps: usize,
    /// Number of micro-batches sampled per optimizer step.
    pub samples_per_step: usize,
    /// Maximum sequence length for [`SequencePacker`].
    pub max_seq_len: usize,
    /// Deterministic seed for LoRA init and stratified sampling.
    pub seed: u64,
    /// Optional adapter `safetensors` checkpoint to load before training.
    pub resume_adapter: Option<PathBuf>,
    /// Optional optimizer `safetensors` checkpoint to restore before training.
    pub resume_optimizer: Option<PathBuf>,
}

/// Artifacts and evaluation summary produced by [`run_continual_distillation_cycle`].
#[derive(Debug, Clone)]
pub struct ContinualRunOutcome {
    /// Pre-update held-out evaluation metrics.
    pub baseline: EvalResult,
    /// Post-update held-out evaluation metrics.
    pub candidate: EvalResult,
    /// Promotion gate verdict.
    pub decision: PromotionDecision,
    /// Per-step optimization diagnostics.
    pub metrics: Vec<StepMetrics>,
    /// Path to `candidate/adapter.safetensors`.
    pub candidate_adapter_path: PathBuf,
    /// Path to `candidate/optimizer.safetensors`.
    pub candidate_optimizer_path: PathBuf,
    /// Path to `promoted/adapter.safetensors` when promoted.
    pub promoted_adapter_path: Option<PathBuf>,
    /// Path to the manifest written for this cycle (`promoted/manifest.json` or `candidate/manifest.json`).
    pub manifest_path: PathBuf,
}

/// Select at most `max_samples` active training windows from `recs`, packing
/// each conversation lazily and advancing a per-conversation round-robin cursor
/// so long transcripts never explode a single optimizer step beyond `max_samples`.
pub(crate) fn select_replay_micro_batches(
    recs: &[ConversationRecord],
    max_samples: usize,
    template: ChatTemplate,
    tokenizer: &dyn Tokenizer,
    packer: &SequencePacker,
    window_cursors: &mut HashMap<String, usize>,
) -> Vec<TrainingSample> {
    let mut batch = Vec::with_capacity(max_samples);
    for rec in recs.iter().take(max_samples) {
        let raw = TrainingSample::from_encoded(template.encode_conversation(&rec.turns, tokenizer));
        let mut windows = packer.pack(std::slice::from_ref(&raw));
        windows.retain(|s| !s.input_ids.is_empty() && s.assistant_mask.iter().any(|&m| m));
        if windows.is_empty() {
            continue;
        }
        let cursor = window_cursors
            .entry(rec.conversation_id.clone())
            .or_insert(0);
        let idx = *cursor % windows.len();
        *cursor = cursor.wrapping_add(1);
        batch.push(windows.swap_remove(idx));
    }
    batch
}

fn unix_timestamp_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn sample_from_teacher_record(rec: &TeacherExampleRecord) -> TrainingSample {
    TrainingSample {
        input_ids: rec.input_ids.iter().map(|&id| id as usize).collect(),
        target_ids: rec.target_ids.iter().map(|&id| id as usize).collect(),
        assistant_mask: rec.assistant_mask.clone(),
        teacher_top_ids: if rec.top_k > 0 {
            Some(rec.top_k_ids.clone())
        } else {
            None
        },
        teacher_top_logprobs: if rec.top_k > 0 {
            Some(rec.top_k_logprobs.clone())
        } else {
            None
        },
        top_k: rec.top_k,
        teacher_temperature: (rec.top_k > 0).then_some(rec.temperature),
        teacher_logit_standardized: (rec.top_k > 0).then_some(rec.logit_standardized),
    }
}

/// Execute one continual distillation cycle with baseline eval, training,
/// atomic adapter+optimizer checkpointing, candidate eval, and gated promotion.
///
/// On [`PromotionDecision::Reject`], any existing `promoted/` checkpoint is left
/// strictly untouched and `candidate/manifest.json` records `promoted = false`.
///
/// # Errors
///
/// Returns an error string if setup, training, evaluation, or checkpoint I/O fails.
pub fn run_continual_distillation_cycle<T, B>(
    model: &mut CausalLm<T, B>,
    train_buffer: &ReplayBuffer,
    benchmark: &BenchmarkSuite,
    teacher_records: Option<&[TeacherExampleRecord]>,
    tokenizer: &dyn Tokenizer,
    base_model_label: &str,
    cfg: &ContinualRunConfig,
) -> Result<ContinualRunOutcome, String>
where
    T: coeus_ops::AttentionScalar + FloatElement + coeus_cpu::RealScalar + 'static,
    B: coeus_ops::BackendOps<T>
        + coeus_nn::SdpAttentionDispatch<T>
        + coeus_ops::AttentionOps<T>
        + coeus_ops::RotateHalfOps<T>
        + coeus_ops::RandomInitOps<T>
        + coeus_ops::OptimizerOps<T>
        + coeus_ops::CatOps<T>
        + coeus_ops::EmbeddingOps<T>
        + coeus_ops::BatchControlOps
        + Default
        + 'static,
{
    if cfg.steps == 0 {
        return Err("continual run requires steps >= 1".to_owned());
    }
    if cfg.samples_per_step == 0 {
        return Err("continual run requires samples_per_step >= 1".to_owned());
    }
    let has_teacher = teacher_records.is_some_and(|r| !r.is_empty());
    if !has_teacher && train_buffer.is_empty() {
        return Err("continual run has no training records or teacher cache entries".to_owned());
    }
    if benchmark.domain_sets.values().all(Vec::is_empty) {
        return Err("continual run requires a non-empty benchmark suite".to_owned());
    }
    if cfg.resume_optimizer.is_some() && cfg.resume_adapter.is_none() {
        return Err("resume_optimizer requires resume_adapter to be set".to_owned());
    }

    let pad_id = model.config.pad_token_id.unwrap_or(0);
    let packer = SequencePacker {
        max_seq_len: cfg
            .max_seq_len
            .min(model.config.max_position_embeddings)
            .max(1),
        pad_token_id: pad_id,
    };

    // Fail fast: filter benchmark leakage and deduplicate teacher records before
    // mutating model adapters or running the full baseline evaluation pass.
    let teacher_packed: Vec<TrainingSample> = match teacher_records {
        Some(recs) if !recs.is_empty() => {
            let benchmark_ids: HashSet<&str> = benchmark
                .domain_sets
                .values()
                .flat_map(|items| items.iter().map(|r| r.conversation_id.as_str()))
                .collect();
            let mut seen_example_ids: HashSet<&str> = HashSet::new();
            let raw: Vec<TrainingSample> = recs
                .iter()
                .filter(|r| !benchmark_ids.contains(r.example_id.as_str()))
                .filter(|r| seen_example_ids.insert(r.example_id.as_str()))
                .map(sample_from_teacher_record)
                .collect();
            if cfg.trainer.loss.kd_weight > 0.0 {
                for s in &raw {
                    if s.top_k > 0 {
                        if let Some(rec_lskd) = s.teacher_logit_standardized {
                            if rec_lskd != cfg.trainer.loss.logit_standardize {
                                return Err(format!(
                                    "teacher cache logit_standardized ({rec_lskd}) does not match trainer loss.logit_standardize ({})",
                                    cfg.trainer.loss.logit_standardize
                                ));
                            }
                        }
                        if let Some(ref sched) = cfg.trainer.temperature_schedule {
                            if !sched.is_constant() {
                                return Err(
                                    "cannot anneal temperature against fixed-temperature offline .ckd teacher shards"
                                        .to_owned(),
                                );
                            }
                            if let Some(rec_temp) = s.teacher_temperature {
                                let sched_temp = sched.at(1, cfg.steps.max(1));
                                if (rec_temp - sched_temp).abs() > 1e-6 {
                                    return Err(format!(
                                        "teacher cache temperature ({rec_temp}) does not match temperature schedule ({sched_temp})"
                                    ));
                                }
                            }
                        } else if let Some(rec_temp) = s.teacher_temperature {
                            if (rec_temp - cfg.trainer.loss.temperature).abs() > 1e-6 {
                                return Err(format!(
                                    "teacher cache temperature ({rec_temp}) does not match trainer loss.temperature ({})",
                                    cfg.trainer.loss.temperature
                                ));
                            }
                        }
                    }
                }
            }
            let mut packed = packer.pack(&raw);
            packed.retain(|s| !s.input_ids.is_empty() && s.assistant_mask.iter().any(|&m| m));
            if packed.is_empty() {
                return Err(
                    "teacher cache contained no non-benchmark examples with active assistant tokens"
                        .to_owned(),
                );
            }
            packed
        }
        _ => Vec::new(),
    };

    if let Some(ref adapter_path) = cfg.resume_adapter {
        model.load_adapter_safetensors_with_grad(adapter_path, true)?;
        if let (Some(ref requested), Some(ref loaded)) = (&cfg.lora, &model.lora_config) {
            if requested.use_dora != loaded.use_dora {
                return Err(format!(
                    "resumed adapter use_dora ({}) does not match requested config use_dora ({})",
                    loaded.use_dora, requested.use_dora
                ));
            }
        }
    } else if let Some(ref lora_cfg) = cfg.lora {
        if !model.lora_active {
            model.inject_lora(lora_cfg, cfg.seed)?;
        }
    }

    let baseline = benchmark.evaluate_model_with_limits(
        model,
        tokenizer,
        cfg.template,
        cfg.max_seq_len,
        cfg.trainer.loss.chunk_tokens,
    )?;

    let mut trainer = DistillationTrainer::new(model, cfg.trainer.clone())?;
    if let Some(ref opt_path) = cfg.resume_optimizer {
        let opt_state = load_safetensors::<T, B>(opt_path, StateLimits::large_model())
            .map_err(|e| e.to_string())?;
        trainer
            .optimizer
            .load_state_dict(&opt_state)
            .map_err(|e| e.to_string())?;
        trainer.step_count = trainer.optimizer.t;
        if trainer.step_count > 0 {
            let needed_t_max = trainer
                .step_count
                .saturating_add(cfg.steps)
                .saturating_sub(cfg.trainer.warmup_steps)
                .max(1);
            trainer.scheduler.t_max = trainer.scheduler.t_max.max(needed_t_max);
        }
    }
    let mut replay_draw = train_buffer.clone();
    let replay_cfg = ReplayConfig {
        new_ratio: 0.0,
        seed: cfg.seed,
        ..ReplayConfig::default()
    };

    let mut metrics = Vec::with_capacity(cfg.steps);
    let mut teacher_cursor = 0usize;
    let mut window_cursors: HashMap<String, usize> = HashMap::new();
    for _ in 0..cfg.steps {
        let active_batch: Vec<TrainingSample> = if !teacher_packed.is_empty() {
            let mut b = Vec::with_capacity(cfg.samples_per_step);
            for _ in 0..cfg.samples_per_step {
                let idx = teacher_cursor % teacher_packed.len();
                teacher_cursor = teacher_cursor.wrapping_add(1);
                b.push(teacher_packed[idx].clone());
            }
            b
        } else {
            let recs = replay_draw.next_batch(&[], cfg.samples_per_step, &replay_cfg);
            select_replay_micro_batches(
                &recs,
                cfg.samples_per_step,
                cfg.template,
                tokenizer,
                &packer,
                &mut window_cursors,
            )
        };
        if active_batch.is_empty() {
            continue;
        }
        let m = trainer.train_step(model, &active_batch)?;
        metrics.push(m);
    }

    if metrics.is_empty() {
        return Err("continual run executed zero valid training steps".to_owned());
    }

    let cand_dir = cfg.output_dir.join("candidate");
    std::fs::create_dir_all(&cand_dir).map_err(|e| e.to_string())?;
    let candidate_adapter_path = cand_dir.join("adapter.safetensors");
    let candidate_optimizer_path = cand_dir.join("optimizer.safetensors");
    model.save_trainable_safetensors(&candidate_adapter_path)?;
    let opt_state = trainer.optimizer.state_dict().map_err(|e| e.to_string())?;
    save_safetensors(&opt_state, &candidate_optimizer_path, None).map_err(|e| e.to_string())?;

    let candidate = benchmark.evaluate_model_with_limits(
        model,
        tokenizer,
        cfg.template,
        cfg.max_seq_len,
        cfg.trainer.loss.chunk_tokens,
    )?;
    let decision = cfg.gate.evaluate(&baseline, &candidate);

    let promo_dir = cfg.output_dir.join("promoted");
    let promo_manifest_path = promo_dir.join("manifest.json");
    let prev_version = if promo_manifest_path
        .try_exists()
        .map_err(|e| format!("failed to check {}: {e}", promo_manifest_path.display()))?
    {
        AdapterManifest::load(&promo_manifest_path)
            .map_err(|e| {
                format!(
                    "failed to read existing promoted manifest '{}': {e}",
                    promo_manifest_path.display()
                )
            })?
            .version
    } else {
        0
    };

    let (promoted_adapter_path, manifest_path) = match &decision {
        PromotionDecision::Promote { .. } => {
            let nonce = MANIFEST_SAVE_NONCE.fetch_add(1, Ordering::Relaxed);
            let pid = std::process::id();
            let stage_dir = cfg.output_dir.join(format!(".promoted.tmp-{pid}-{nonce}"));
            let backup_dir = cfg.output_dir.join(format!(".promoted.bak-{pid}-{nonce}"));
            let promo_adapter = promo_dir.join("adapter.safetensors");
            let promo_optim = promo_dir.join("optimizer.safetensors");
            let stage_res = (|| -> Result<(), String> {
                std::fs::create_dir_all(&stage_dir).map_err(|e| e.to_string())?;
                model.save_trainable_safetensors(&stage_dir.join("adapter.safetensors"))?;
                save_safetensors(&opt_state, &stage_dir.join("optimizer.safetensors"), None)
                    .map_err(|e| e.to_string())?;
                let m = AdapterManifest {
                    version: prev_version.saturating_add(1),
                    base_model: base_model_label.to_owned(),
                    adapter_path: promo_adapter.display().to_string(),
                    optimizer_path: Some(promo_optim.display().to_string()),
                    step: trainer.step_count,
                    domains: train_buffer.domain_counts(),
                    baseline_mean_nll: baseline.mean_nll,
                    candidate_mean_nll: candidate.mean_nll,
                    promoted: true,
                    rejection_reasons: Vec::new(),
                    timestamp_unix_secs: unix_timestamp_secs(),
                };
                m.save(&stage_dir.join("manifest.json"))
                    .map_err(|e| e.to_string())
            })();
            if let Err(err) = stage_res {
                let _ = std::fs::remove_dir_all(&stage_dir);
                return Err(err);
            }
            let had_existing = promo_dir.exists();
            if had_existing {
                std::fs::rename(&promo_dir, &backup_dir).map_err(|e| {
                    let _ = std::fs::remove_dir_all(&stage_dir);
                    format!("failed to back up existing promoted dir: {e}")
                })?;
            }
            if let Err(err) = std::fs::rename(&stage_dir, &promo_dir) {
                if had_existing {
                    let _ = std::fs::rename(&backup_dir, &promo_dir);
                }
                let _ = std::fs::remove_dir_all(&stage_dir);
                return Err(format!("failed to swap staged promotion dir: {err}"));
            }
            if had_existing {
                let _ = std::fs::remove_dir_all(&backup_dir);
            }
            (Some(promo_adapter), promo_manifest_path)
        }
        PromotionDecision::Reject { reasons } => {
            let cand_manifest_path = cand_dir.join("manifest.json");
            let m = AdapterManifest {
                version: 0,
                base_model: base_model_label.to_owned(),
                adapter_path: candidate_adapter_path.display().to_string(),
                optimizer_path: Some(candidate_optimizer_path.display().to_string()),
                step: trainer.step_count,
                domains: train_buffer.domain_counts(),
                baseline_mean_nll: baseline.mean_nll,
                candidate_mean_nll: candidate.mean_nll,
                promoted: false,
                rejection_reasons: reasons.clone(),
                timestamp_unix_secs: unix_timestamp_secs(),
            };
            m.save(&cand_manifest_path).map_err(|e| e.to_string())?;
            (None, cand_manifest_path)
        }
    };

    Ok(ContinualRunOutcome {
        baseline,
        candidate,
        decision,
        metrics,
        candidate_adapter_path,
        candidate_optimizer_path,
        promoted_adapter_path,
        manifest_path,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::ChatRole;

    #[test]
    fn replay_micro_batches_strictly_capped_for_long_conversation() {
        let tok = ByteTokenizer;
        let max_seq_len = 32usize;
        let packer = SequencePacker {
            max_seq_len,
            pad_token_id: 0,
        };
        // Single conversation > 10x max_seq_len (~500 bytes -> 15+ packed windows).
        let long_answer = "0123456789abcdef ".repeat(32);
        let rec = ConversationRecord {
            conversation_id: "long_transcript_1".to_owned(),
            source_model: "manual".to_owned(),
            timestamp: None,
            domain_tags: vec![DomainTag::Rust],
            turns: vec![
                crate::tokenizer::ChatTurn {
                    role: ChatRole::User,
                    content: "explain".to_owned(),
                    reasoning: None,
                },
                crate::tokenizer::ChatTurn {
                    role: ChatRole::Assistant,
                    content: long_answer,
                    reasoning: None,
                },
            ],
            quality_score: 1.0,
            verification: VerificationStatus::Passed {
                receipts: Vec::new(),
            },
        };
        let full_raw =
            TrainingSample::from_encoded(ChatTemplate::Plain.encode_conversation(&rec.turns, &tok));
        let total_windows = packer.pack(&[full_raw]).len();
        assert!(
            total_windows >= 10,
            "expected >= 10 windows from long conversation, got {total_windows}"
        );

        let mut cursors: HashMap<String, usize> = HashMap::new();
        let mut seen_first_tokens = HashSet::new();
        // Even if duplicate references to the long record appear in one draw,
        // micro-batches are strictly capped to `samples_per_step`.
        let recs_2 = vec![rec.clone(), rec.clone()];
        for _ in 0..5 {
            let batch = select_replay_micro_batches(
                &recs_2,
                2,
                ChatTemplate::Plain,
                &tok,
                &packer,
                &mut cursors,
            );
            assert_eq!(batch.len(), 2, "batch must be capped at samples_per_step=2");
            for s in &batch {
                assert!(s.input_ids.len() <= max_seq_len);
                assert!(s.assistant_mask.iter().any(|&m| m));
                seen_first_tokens.insert(s.input_ids.clone());
            }
        }
        assert!(
            seen_first_tokens.len() >= 2,
            "expected cursor to rotate across distinct windows"
        );

        let batch_1 = select_replay_micro_batches(
            &recs_2,
            1,
            ChatTemplate::Plain,
            &tok,
            &packer,
            &mut cursors,
        );
        assert_eq!(
            batch_1.len(),
            1,
            "batch must be capped at samples_per_step=1"
        );
    }
}
