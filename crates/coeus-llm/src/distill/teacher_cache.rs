//! Compact offline teacher top-K logit cache (`.ckd` JSONL shard format).
//!
//! Storing only the top-K (`K = 32..64`) teacher token IDs and temperature-scaled
//! log-probabilities per position reduces disk footprint by ~2,300× relative to
//! dense float logits for large vocabularies (e.g., Qwen3 `V = 152,064`).

use crate::model::CausalLm;
use coeus_autograd::no_grad_guard;
use coeus_core::{FloatElement, NumericElement};
use coeus_tensor::Tensor;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static TEACHER_SHARD_NONCE: AtomicU64 = AtomicU64::new(0);

/// One cached teacher distillation example with top-K log-probabilities per token.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TeacherExampleRecord {
    /// Source conversation or document identifier.
    pub example_id: String,
    /// Input token sequence `[0..L-1]`.
    pub input_ids: Vec<u32>,
    /// Shifted target token sequence `[1..L]`.
    pub target_ids: Vec<u32>,
    /// Assistant-only loss mask of length `L-1`.
    pub assistant_mask: Vec<bool>,
    /// Softmax temperature at which `top_k_logprobs` were computed.
    pub temperature: f64,
    /// Number of retained teacher logits per position.
    pub top_k: usize,
    /// Flattened `[len * top_k]` teacher token IDs.
    pub top_k_ids: Vec<u32>,
    /// Flattened `[len * top_k]` teacher log-probabilities at `temperature`.
    pub top_k_logprobs: Vec<f32>,
    /// Whether teacher logits were per-row z-score standardized (LSKD) before softmax.
    #[serde(default)]
    pub logit_standardized: bool,
}

/// Atomic streaming writer for offline teacher logit shards (JSONL).
///
/// Writes to a sibling temporary file and renames into place only when
/// [`Self::finish`] succeeds; dropping without calling `finish` cleans up the
/// temporary file so existing `.ckd` shards are never truncated on error.
pub struct TeacherShardWriter {
    final_path: PathBuf,
    tmp_path: PathBuf,
    writer: Option<BufWriter<File>>,
    finished: bool,
}

impl Drop for TeacherShardWriter {
    fn drop(&mut self) {
        if !self.finished {
            let _ = self.writer.take();
            let _ = std::fs::remove_file(&self.tmp_path);
        }
    }
}

impl TeacherShardWriter {
    /// Create a new shard writer targeting `path` via an atomic temp file.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if parent directories or the temp file cannot be created.
    pub fn create(path: &Path) -> std::io::Result<Self> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let tmp_name = format!(
            ".{}.tmp-{}-{}",
            path.file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("teacher_shard"),
            std::process::id(),
            TEACHER_SHARD_NONCE.fetch_add(1, Ordering::Relaxed)
        );
        let tmp_path = match path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.join(tmp_name),
            _ => PathBuf::from(tmp_name),
        };
        Ok(Self {
            final_path: path.to_path_buf(),
            tmp_path: tmp_path.clone(),
            writer: Some(BufWriter::new(File::create(&tmp_path)?)),
            finished: false,
        })
    }

    /// Append one [`TeacherExampleRecord`] to the shard.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if serialization or writing fails.
    pub fn write_record(&mut self, record: &TeacherExampleRecord) -> std::io::Result<()> {
        let writer = self
            .writer
            .as_mut()
            .ok_or_else(|| std::io::Error::other("teacher shard writer already finished"))?;
        let line = serde_json::to_string(record).map_err(std::io::Error::other)?;
        writer.write_all(line.as_bytes())?;
        writer.write_all(b"\n")?;
        Ok(())
    }

    /// Flush buffered records to the temporary shard file.
    ///
    /// # Errors
    ///
    /// Returns an I/O error on flush failure.
    pub fn flush(&mut self) -> std::io::Result<()> {
        let writer = self
            .writer
            .as_mut()
            .ok_or_else(|| std::io::Error::other("teacher shard writer already finished"))?;
        writer.flush()
    }

    /// Flush, fsync, and atomically rename the temporary shard into `path`.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if flushing, syncing, or renaming fails.
    pub fn finish(mut self) -> std::io::Result<()> {
        let mut writer = self
            .writer
            .take()
            .ok_or_else(|| std::io::Error::other("teacher shard writer already finished"))?;
        writer.flush()?;
        writer.get_ref().sync_all()?;
        drop(writer);
        std::fs::rename(&self.tmp_path, &self.final_path)?;
        self.finished = true;
        Ok(())
    }
}

/// Reader for offline teacher logit shards produced by [`TeacherShardWriter`].
pub struct TeacherShardReader {
    records: Vec<TeacherExampleRecord>,
}

impl TeacherShardReader {
    /// Load all records from a teacher shard file.
    ///
    /// # Errors
    ///
    /// Returns an I/O or JSON parse error if the shard is unreadable or malformed.
    pub fn open(path: &Path) -> std::io::Result<Self> {
        let file = File::open(path)?;
        let reader = BufReader::new(file);
        let mut records = Vec::new();
        for (line_no, line) in reader.lines().enumerate() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let rec: TeacherExampleRecord = serde_json::from_str(&line)
                .map_err(|e| std::io::Error::other(format!("line {}: {e}", line_no + 1)))?;
            let len = rec.input_ids.len();
            if rec.target_ids.len() != len || rec.assistant_mask.len() != len {
                return Err(std::io::Error::other(format!(
                    "line {}: target/mask length mismatch for '{}'",
                    line_no + 1,
                    rec.example_id
                )));
            }
            if !rec.temperature.is_finite() || rec.temperature <= 0.0 {
                return Err(std::io::Error::other(format!(
                    "line {}: invalid temperature {} for '{}'",
                    line_no + 1,
                    rec.temperature,
                    rec.example_id
                )));
            }
            let expected_topk = len.checked_mul(rec.top_k).ok_or_else(|| {
                std::io::Error::other(format!("line {}: top_k overflow", line_no + 1))
            })?;
            if rec.top_k_ids.len() != expected_topk || rec.top_k_logprobs.len() != expected_topk {
                return Err(std::io::Error::other(format!(
                    "line {}: top_k payload mismatch for '{}'",
                    line_no + 1,
                    rec.example_id
                )));
            }
            records.push(rec);
        }
        Ok(Self { records })
    }

    /// Borrow all loaded teacher records.
    #[must_use]
    pub fn records(&self) -> &[TeacherExampleRecord] {
        &self.records
    }

    /// Consume and return all loaded teacher records.
    #[must_use]
    pub fn into_records(self) -> Vec<TeacherExampleRecord> {
        self.records
    }
}

/// Run a teacher [`CausalLm`] in `no_grad` mode and extract its top-K
/// temperature-scaled `(token_ids, log_probs)` for each position in `input_ids`
/// using chunked LM-head projection so full `[1, N, V]` logits are never
/// materialized at once.
///
/// # Errors
///
/// Returns an error string on forward failure or invalid `top_k` / `temperature`.
pub fn extract_teacher_topk_logits_chunked<T, B>(
    teacher: &CausalLm<T, B>,
    input_ids: &[usize],
    top_k: usize,
    temperature: f64,
    chunk_tokens: usize,
) -> Result<(Vec<u32>, Vec<f32>), String>
where
    T: coeus_ops::AttentionScalar + FloatElement + coeus_cpu::RealScalar + 'static,
    B: coeus_ops::BackendOps<T>
        + coeus_nn::SdpAttentionDispatch<T>
        + coeus_ops::AttentionOps<T>
        + coeus_ops::RotateHalfOps<T>
        + coeus_ops::RandomInitOps<T>
        + coeus_ops::CatOps<T>
        + coeus_ops::EmbeddingOps<T>
        + Default
        + 'static,
{
    extract_teacher_topk_logits_chunked_with_lskd(
        teacher,
        input_ids,
        top_k,
        temperature,
        chunk_tokens,
        false,
        1e-6,
    )
}

/// Variant of [`extract_teacher_topk_logits_chunked`] with optional per-row
/// z-score logit standardization (LSKD) applied before temperature scaling.
///
/// # Errors
///
/// Returns an error string on forward failure or invalid `top_k` / `temperature` / `logit_std_eps`.
pub fn extract_teacher_topk_logits_chunked_with_lskd<T, B>(
    teacher: &CausalLm<T, B>,
    input_ids: &[usize],
    top_k: usize,
    temperature: f64,
    chunk_tokens: usize,
    logit_standardize: bool,
    logit_std_eps: f64,
) -> Result<(Vec<u32>, Vec<f32>), String>
where
    T: coeus_ops::AttentionScalar + FloatElement + coeus_cpu::RealScalar + 'static,
    B: coeus_ops::BackendOps<T>
        + coeus_nn::SdpAttentionDispatch<T>
        + coeus_ops::AttentionOps<T>
        + coeus_ops::RotateHalfOps<T>
        + coeus_ops::RandomInitOps<T>
        + coeus_ops::CatOps<T>
        + coeus_ops::EmbeddingOps<T>
        + Default
        + 'static,
{
    let v = teacher.config.vocab_size;
    if top_k == 0 || top_k > v {
        return Err(format!(
            "top_k ({top_k}) must satisfy 0 < top_k <= vocab_size ({v})"
        ));
    }
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(format!("temperature must be > 0, got {temperature}"));
    }
    if logit_standardize && (!logit_std_eps.is_finite() || logit_std_eps <= 0.0) {
        return Err(format!(
            "logit_std_eps must be finite and > 0, got {logit_std_eps}"
        ));
    }
    let inv_t = 1.0 / temperature;
    if !inv_t.is_finite() {
        return Err(format!(
            "temperature {temperature} is too small (1/T overflows)"
        ));
    }
    if chunk_tokens == 0 {
        return Err("chunk_tokens must be >= 1".to_owned());
    }
    if input_ids.len() > teacher.config.max_position_embeddings {
        return Err(format!(
            "input length {} exceeds max_position_embeddings {}",
            input_ids.len(),
            teacher.config.max_position_embeddings
        ));
    }
    let n = input_ids.len();
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let out_cap = n
        .checked_mul(top_k)
        .ok_or_else(|| "teacher top-K output length overflows usize".to_owned())?;

    let _guard = no_grad_guard();
    let backend = B::default();
    let ids_u32: Vec<u32> = input_ids
        .iter()
        .map(|&id| u32::try_from(id).map_err(|_| format!("token id {id} overflows u32")))
        .collect::<Result<_, _>>()?;
    let inp =
        Tensor::from_slice_on([1, ids_u32.len()], &ids_u32, &backend).map_err(|e| e.to_string())?;
    let hidden = teacher
        .forward_hidden_u32(&inp, 0, None)
        .map_err(|e| e.to_string())?;
    let d = teacher.config.hidden_size;
    let hidden_flat = hidden
        .tensor
        .to_contiguous_on(&backend)
        .map_err(|e| e.to_string())?
        .reshape([n, d]);

    let mut out_ids = Vec::with_capacity(out_cap);
    let mut out_lps = Vec::with_capacity(out_cap);
    let mut row_pairs: Vec<(u32, f64)> = Vec::with_capacity(v);
    let mut row_scaled: Vec<f64> = Vec::with_capacity(v);

    let mut start = 0usize;
    while start < n {
        let end = (start + chunk_tokens).min(n);
        let h_slice = hidden_flat.slice(&[(start, end), (0, d)]);
        let h_var = coeus_autograd::Var::new(h_slice, false).map_err(|e| e.to_string())?;
        let chunk_logits = teacher.project_lm_head(&h_var).map_err(|e| e.to_string())?;
        let host = chunk_logits
            .tensor
            .host_cow_on(&backend)
            .map_err(|e| e.to_string())?;

        for local_row in 0..(end - start) {
            let row = start + local_row;
            let base = local_row * v;
            let (mean, inv_std) = if logit_standardize {
                let mut sum_z = 0.0_f64;
                for c in 0..v {
                    let z = <T as NumericElement>::to_f64(host[base + c]);
                    if !z.is_finite() {
                        return Err(format!(
                            "non-finite teacher logit at row {row}, token {c}: {z}"
                        ));
                    }
                    sum_z += z;
                }
                let mean = sum_z / <f64 as FloatElement>::from_count(v);
                let mut sum_sq = 0.0_f64;
                for c in 0..v {
                    let d = <T as NumericElement>::to_f64(host[base + c]) - mean;
                    sum_sq += d * d;
                }
                let var = sum_sq / <f64 as FloatElement>::from_count(v);
                (mean, 1.0 / (var + logit_std_eps).sqrt())
            } else {
                (0.0_f64, 1.0_f64)
            };
            row_scaled.clear();
            let mut max_u = f64::NEG_INFINITY;
            for c in 0..v {
                let u = (<T as NumericElement>::to_f64(host[base + c]) - mean) * inv_std * inv_t;
                if !u.is_finite() {
                    return Err(format!(
                        "non-finite teacher logit at row {row}, token {c}: {u}"
                    ));
                }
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
                    u32::try_from(c).map_err(|_| format!("vocab index {c} overflows u32"))?,
                    u - lse,
                ));
            }
            row_pairs.select_nth_unstable_by(top_k - 1, |a, b| b.1.total_cmp(&a.1));
            row_pairs.truncate(top_k);
            row_pairs.sort_by(|a, b| b.1.total_cmp(&a.1));

            for &(id, lp) in &row_pairs {
                out_ids.push(id);
                out_lps.push(lp as f32);
            }
        }
        start = end;
    }

    Ok((out_ids, out_lps))
}

/// Run a teacher [`CausalLm`] in `no_grad` mode and extract its top-K
/// temperature-scaled `(token_ids, log_probs)` for each position in `input_ids`.
///
/// Delegates to [`extract_teacher_topk_logits_chunked`] with a chunk size
/// budgeted under 64 MiB (staying below WGPU's 128 MiB storage-buffer binding
/// cap even for Qwen3 `V = 152,064`).
///
/// # Errors
///
/// Returns an error string on forward failure or invalid `top_k` / `temperature`.
pub fn extract_teacher_topk_logits<T, B>(
    teacher: &CausalLm<T, B>,
    input_ids: &[usize],
    top_k: usize,
    temperature: f64,
) -> Result<(Vec<u32>, Vec<f32>), String>
where
    T: coeus_ops::AttentionScalar + FloatElement + coeus_cpu::RealScalar + 'static,
    B: coeus_ops::BackendOps<T>
        + coeus_nn::SdpAttentionDispatch<T>
        + coeus_ops::AttentionOps<T>
        + coeus_ops::RotateHalfOps<T>
        + coeus_ops::RandomInitOps<T>
        + coeus_ops::CatOps<T>
        + coeus_ops::EmbeddingOps<T>
        + Default
        + 'static,
{
    let row_bytes = teacher
        .config
        .vocab_size
        .max(1)
        .saturating_mul(std::mem::size_of::<T>())
        .max(1);
    let default_chunk = ((64_usize << 20) / row_bytes).clamp(1, 128);
    extract_teacher_topk_logits_chunked(teacher, input_ids, top_k, temperature, default_chunk)
}
