//! Persistent stratified experience replay buffer preventing catastrophic
//! forgetting across sequential multi-model conversation updates.

use crate::continual::schema::{ConversationRecord, DomainTag, VerificationStatus};
use std::collections::{BTreeMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use tyche_core::{Counter, Seed, SplitMix64, UserDomain};

const REPLAY_SHUFFLE_DOMAIN_TAG: u64 = u64::from_le_bytes(*b"cureply1");
type ReplayShuffleStream = Counter<UserDomain<REPLAY_SHUFFLE_DOMAIN_TAG>, SplitMix64>;

static REPLAY_SAVE_NONCE: AtomicU64 = AtomicU64::new(0);

/// Sampling weights and mix ratios for continual replay updates.
#[derive(Debug, Clone)]
pub struct ReplayConfig {
    /// Fraction of each sampled batch drawn from newly ingested records (`0.0..=1.0`).
    pub new_ratio: f64,
    /// Relative sampling weight per domain for historical replay anchors.
    pub domain_weights: BTreeMap<DomainTag, f64>,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for ReplayConfig {
    fn default() -> Self {
        let mut domain_weights = BTreeMap::new();
        domain_weights.insert(DomainTag::Ultrasound, 0.30);
        domain_weights.insert(DomainTag::Physics, 0.20);
        domain_weights.insert(DomainTag::Biology, 0.15);
        domain_weights.insert(DomainTag::Rust, 0.25);
        domain_weights.insert(DomainTag::General, 0.10);
        Self {
            new_ratio: 0.4,
            domain_weights,
            seed: 42,
        }
    }
}

/// Persistent JSONL-backed replay buffer partitioned by [`DomainTag`].
#[derive(Debug, Clone, Default)]
pub struct ReplayBuffer {
    buckets: BTreeMap<DomainTag, Vec<ConversationRecord>>,
    seen_ids: HashSet<String>,
    max_capacity: Option<usize>,
    draw_counter: u64,
}

impl ReplayBuffer {
    /// Create an empty replay buffer.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Create an empty replay buffer with an optional total capacity limit.
    #[must_use]
    pub fn with_capacity(max_capacity: usize) -> Self {
        Self {
            max_capacity: Some(max_capacity),
            ..Self::default()
        }
    }

    /// Insert a record into its primary domain bucket (skips `Failed` and duplicate IDs).
    pub fn push(&mut self, record: ConversationRecord) {
        if matches!(record.verification, VerificationStatus::Failed { .. }) {
            return;
        }
        if !self.seen_ids.insert(record.conversation_id.clone()) {
            return;
        }
        if let Some(cap) = self.max_capacity {
            if cap == 0 {
                self.seen_ids.remove(&record.conversation_id);
                return;
            }
            if self.len() >= cap {
                // Evict one entry from the largest bucket to preserve domain diversity.
                if let Some((&largest_tag, _)) = self.buckets.iter().max_by_key(|(_, v)| v.len()) {
                    if let Some(b) = self.buckets.get_mut(&largest_tag) {
                        if !b.is_empty() {
                            let removed = b.remove(0);
                            self.seen_ids.remove(&removed.conversation_id);
                        }
                    }
                }
            }
        }
        let primary = record
            .domain_tags
            .first()
            .copied()
            .unwrap_or(DomainTag::General);
        self.buckets.entry(primary).or_default().push(record);
    }

    /// Total number of records across all domain buckets.
    #[must_use]
    pub fn len(&self) -> usize {
        self.buckets.values().map(Vec::len).sum()
    }

    /// Whether the replay buffer contains no records.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Count of records in each domain bucket.
    #[must_use]
    pub fn domain_counts(&self) -> BTreeMap<DomainTag, usize> {
        self.buckets.iter().map(|(&k, v)| (k, v.len())).collect()
    }

    /// Sample a stratified continual-learning batch mixing `new_records` with
    /// historical anchors without replacement across populated domain buckets.
    #[must_use]
    pub fn sample_batch(
        &self,
        new_records: &[ConversationRecord],
        batch_size: usize,
        cfg: &ReplayConfig,
    ) -> Vec<ConversationRecord> {
        self.sample_batch_with_nonce(new_records, batch_size, cfg, self.draw_counter)
    }

    /// Mutable variant of [`Self::sample_batch`] that advances an internal draw
    /// counter so consecutive calls draw varied stratified batches.
    pub fn next_batch(
        &mut self,
        new_records: &[ConversationRecord],
        batch_size: usize,
        cfg: &ReplayConfig,
    ) -> Vec<ConversationRecord> {
        let nonce = self.draw_counter;
        self.draw_counter = self.draw_counter.wrapping_add(1);
        self.sample_batch_with_nonce(new_records, batch_size, cfg, nonce)
    }

    fn sample_batch_with_nonce(
        &self,
        new_records: &[ConversationRecord],
        batch_size: usize,
        cfg: &ReplayConfig,
        nonce: u64,
    ) -> Vec<ConversationRecord> {
        if batch_size == 0 {
            return Vec::new();
        }
        let seed = Seed::new(cfg.seed);
        let mut draw = 0_u64;
        let mut next_usize = |bound: usize| -> usize {
            let word = ReplayShuffleStream::word(seed, nonce, draw);
            draw = draw.wrapping_add(1);
            let bound_u64 = u64::try_from(bound).unwrap_or(u64::MAX);
            usize::try_from(word % bound_u64).unwrap_or(0)
        };

        let mut out = Vec::with_capacity(batch_size);
        let safe_ratio = if cfg.new_ratio.is_finite() {
            cfg.new_ratio.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let new_target = if self.is_empty() {
            batch_size
        } else {
            ((batch_size as f64) * safe_ratio).round() as usize
        };
        let mut valid_new: Vec<&ConversationRecord> = new_records
            .iter()
            .filter(|r| !matches!(r.verification, VerificationStatus::Failed { .. }))
            .collect();
        // Fisher-Yates partial shuffle for sampling without replacement.
        let take_new = new_target.min(valid_new.len());
        for i in 0..take_new {
            let j = i + next_usize(valid_new.len() - i);
            valid_new.swap(i, j);
            out.push(valid_new[i].clone());
        }

        let remaining = batch_size.saturating_sub(out.len());
        if remaining == 0 || self.is_empty() {
            return out;
        }

        // Exact integer floor quotas + golden-ratio Weyl systematic sampling over
        // fractional remainders so every populated domain is sampled in exact
        // long-run proportion to its weight and lower-weight domains (e.g.
        // Physics/Biology/General when batch_size=2) never starve.
        let populated: Vec<(DomainTag, f64)> = self
            .buckets
            .iter()
            .filter(|(_, v)| !v.is_empty())
            .map(|(&tag, _)| {
                let w = cfg.domain_weights.get(&tag).copied().unwrap_or(0.1);
                let safe_w = if w.is_finite() && w > 0.0 { w } else { 0.1 };
                (tag, safe_w)
            })
            .collect();
        let weight_sum: f64 = populated.iter().map(|(_, w)| w).sum();

        let mut quotas: Vec<(DomainTag, usize, f64)> = populated
            .iter()
            .map(|&(tag, w)| {
                let exact = (remaining as f64) * (w / weight_sum);
                let base = exact.floor() as usize;
                (tag, base, exact - (base as f64))
            })
            .collect();
        let assigned: usize = quotas.iter().map(|(_, q, _)| q).sum();
        let extra = remaining.saturating_sub(assigned);
        if extra > 0 {
            let rem_total: f64 = quotas.iter().map(|(_, _, r)| *r).sum();
            if rem_total > 0.0 {
                // Exact 64-bit golden-ratio Weyl sequence in [0, 1) with initial
                // phase keyed by `tyche-core`'s domain-separated stream.
                let seed_offset = ReplayShuffleStream::word(seed, 0, u64::MAX);
                let phase_bits = nonce
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(seed_offset);
                let phase = ((phase_bits >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64));
                let step = rem_total / (extra as f64);
                let mut picked = vec![false; quotas.len()];
                let mut assigned_extra = 0usize;
                for k in 0..extra {
                    let target = ((k as f64) + phase) * step;
                    let mut acc = 0.0_f64;
                    for (idx, &(_, _, r)) in quotas.iter().enumerate() {
                        acc += r;
                        if target < acc && !picked[idx] {
                            picked[idx] = true;
                            quotas[idx].1 += 1;
                            assigned_extra += 1;
                            break;
                        }
                    }
                }
                if assigned_extra < extra {
                    let mut rem_order: Vec<usize> =
                        (0..quotas.len()).filter(|&i| !picked[i]).collect();
                    rem_order.sort_by(|&a, &b| quotas[b].2.total_cmp(&quotas[a].2));
                    for idx in rem_order.into_iter().take(extra - assigned_extra) {
                        quotas[idx].1 += 1;
                    }
                }
            }
        }

        // Draw without replacement from each bucket according to quota.
        let mut leftover_pool: Vec<&ConversationRecord> = Vec::new();
        for (tag, quota, _) in quotas {
            let bucket = &self.buckets[&tag];
            let mut indices: Vec<usize> = (0..bucket.len()).collect();
            let take = quota.min(indices.len());
            for i in 0..take {
                let j = i + next_usize(indices.len() - i);
                indices.swap(i, j);
                out.push(bucket[indices[i]].clone());
            }
            for &idx in &indices[take..] {
                leftover_pool.push(&bucket[idx]);
            }
        }
        // If some bucket was smaller than its quota, top up from remaining unique records.
        let mut i = 0;
        while out.len() < batch_size && i < leftover_pool.len() {
            let j = i + next_usize(leftover_pool.len() - i);
            leftover_pool.swap(i, j);
            out.push(leftover_pool[i].clone());
            i += 1;
        }
        // Deterministically interleave domains so single-sample SGD/AdamW loops
        // do not train on long contiguous single-domain blocks.
        if out.len() > 1 {
            for idx in 0..(out.len() - 1) {
                let swap_idx = idx + next_usize(out.len() - idx);
                out.swap(idx, swap_idx);
            }
        }
        out
    }

    /// Persist all replay records to a JSONL file atomically via temp file + rename.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if writing or renaming fails.
    pub fn save_jsonl(&self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let tmp_name = format!(
            ".{}.tmp-{}-{}",
            path.file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("replay"),
            std::process::id(),
            REPLAY_SAVE_NONCE.fetch_add(1, Ordering::Relaxed)
        );
        let tmp_path = match path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.join(tmp_name),
            _ => Path::new(&tmp_name).to_path_buf(),
        };
        let write_res = (|| -> std::io::Result<()> {
            let mut writer = BufWriter::new(File::create(&tmp_path)?);
            for records in self.buckets.values() {
                for rec in records {
                    let line = serde_json::to_string(rec).map_err(std::io::Error::other)?;
                    writer.write_all(line.as_bytes())?;
                    writer.write_all(b"\n")?;
                }
            }
            writer.flush()?;
            writer.get_ref().sync_all()
        })();
        if let Err(e) = write_res {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(e);
        }
        if let Err(e) = std::fs::rename(&tmp_path, path) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(e);
        }
        Ok(())
    }

    /// Load replay records from a JSONL file with line-numbered diagnostics.
    ///
    /// # Errors
    ///
    /// Returns an I/O or JSON parse error if the file is unreadable or invalid.
    pub fn load_jsonl(path: &Path) -> std::io::Result<Self> {
        let mut buffer = Self::new();
        let reader = BufReader::new(File::open(path)?);
        for (line_no, line) in reader.lines().enumerate() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let rec: ConversationRecord = serde_json::from_str(&line).map_err(|e| {
                std::io::Error::other(format!("{}:{}: {e}", path.display(), line_no + 1))
            })?;
            buffer.push(rec);
        }
        Ok(buffer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::{ChatRole, ChatTurn};

    fn dummy_record(id: &str, domain: DomainTag) -> ConversationRecord {
        ConversationRecord {
            conversation_id: id.to_owned(),
            source_model: "unit_test".to_owned(),
            timestamp: None,
            domain_tags: vec![domain],
            turns: vec![
                ChatTurn {
                    role: ChatRole::User,
                    content: format!("q {id}"),
                    reasoning: None,
                },
                ChatTurn {
                    role: ChatRole::Assistant,
                    content: format!("a {id}"),
                    reasoning: None,
                },
            ],
            quality_score: 1.0,
            verification: VerificationStatus::Unverified,
        }
    }

    #[test]
    fn sample_batch_interleaves_domains_deterministically_preserving_quotas() {
        let mut buf = ReplayBuffer::new();
        let domains = [
            DomainTag::Ultrasound,
            DomainTag::Physics,
            DomainTag::Biology,
            DomainTag::Rust,
        ];
        for (d_idx, &dom) in domains.iter().enumerate() {
            for i in 0..8 {
                buf.push(dummy_record(&format!("d{d_idx}_{i}"), dom));
            }
        }
        let cfg = ReplayConfig {
            new_ratio: 0.0,
            seed: 42,
            ..ReplayConfig::default()
        };
        let b1 = buf.sample_batch(&[], 32, &cfg);
        let b2 = buf.sample_batch(&[], 32, &cfg);
        assert_eq!(b1.len(), 32);
        let ids1: Vec<&str> = b1.iter().map(|r| r.conversation_id.as_str()).collect();
        let ids2: Vec<&str> = b2.iter().map(|r| r.conversation_id.as_str()).collect();
        assert_eq!(
            ids1, ids2,
            "sample_batch must be deterministic for same seed/nonce"
        );

        // Exact stratified counts preserved.
        for &dom in &domains {
            let count = b1.iter().filter(|r| r.domain_tags[0] == dom).count();
            assert_eq!(count, 8, "expected 8 records for {dom:?}");
        }

        // Domains must be interleaved (not emitted as 4 contiguous 8-record blocks).
        let transitions = b1
            .windows(2)
            .filter(|w| w[0].domain_tags[0] != w[1].domain_tags[0])
            .count();
        assert!(
            transitions >= 12,
            "expected interleaved domain ordering, got only {transitions} transitions"
        );
    }
}
