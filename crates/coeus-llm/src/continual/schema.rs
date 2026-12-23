//! Canonical schema for curated multi-model conversation records.

use crate::tokenizer::ChatTurn;
use serde::{Deserialize, Serialize};

/// Research/engineering domain tag used for stratified replay and evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DomainTag {
    /// Acoustics, wave propagation, cavitation, beamforming, transducers, therapy.
    Ultrasound,
    /// Continuum mechanics, thermodynamics, optics, PDEs, SI dimensional analysis.
    Physics,
    /// Tissue response, bioheat, cellular biology, medical imaging.
    Biology,
    /// Rust programming, ownership, traits, SIMD, concurrency, Atlas crates.
    Rust,
    /// General reasoning, math, or instruction following (anti-forgetting anchor).
    General,
}

/// Automated verification outcome attached to a conversation record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(tag = "status", rename_all = "lowercase")]
pub enum VerificationStatus {
    /// Not yet run through domain verifiers.
    #[default]
    Unverified,
    /// Passed verification checks with concrete receipts.
    Passed {
        /// Human-readable verification receipts (e.g., `"rustc_ok:block_0"`).
        receipts: Vec<String>,
    },
    /// Rejected by sanity or code verification checks.
    Failed {
        /// Reason the record was rejected.
        reason: String,
    },
}

/// Unified training record imported from a model conversation or Atlas corpus file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConversationRecord {
    /// Stable unique conversation or snippet identifier.
    pub conversation_id: String,
    /// Source model or origin (e.g. `"claude"`, `"gemini"`, `"gpt"`, `"antigravity"`, `"atlas:kwavers"`).
    pub source_model: String,
    /// Optional ISO-8601 timestamp string.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timestamp: Option<String>,
    /// Assigned domain tags (at least one after tagging).
    #[serde(default)]
    pub domain_tags: Vec<DomainTag>,
    /// Multi-turn conversation content.
    pub turns: Vec<ChatTurn>,
    /// Quality weight in `[0.0, 2.0]` (boosted for verified code/physics examples).
    #[serde(default = "default_quality_score")]
    pub quality_score: f64,
    /// Verification status and receipts.
    #[serde(default)]
    pub verification: VerificationStatus,
}

const fn default_quality_score() -> f64 {
    1.0
}
