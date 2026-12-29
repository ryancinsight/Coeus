//! Continual learning pipeline for ingesting, scrubbing, deduplicating,
//! verifying, replaying, and promoting updates from future conversations with
//! other models and Atlas domain repositories.

/// Automated perplexity benchmark and regression-gated adapter promotion.
pub mod eval;
/// Multi-model conversation importers, Atlas corpus miner, SimHash dedup, and PII scrubber.
pub mod ingest;
/// Stratified persistent experience replay buffer.
pub mod replay;
/// Canonical conversation record and verification schemas.
pub mod schema;
/// Domain tagger, sanity filter, and isolated `rustc` code verifier.
pub mod verify;

pub use eval::{
    compute_dataset_perplexity, compute_dataset_perplexity_with_limits, evaluate_answer_suite,
    non_reinforced_retention_calibration_turns, score_answer_probe, strip_think_block,
    AnswerEvalReport, AnswerEvalSuite, AnswerProbe, BenchmarkSuite, EvalResult, ProbeOutcome,
    PromotionDecision, PromotionGate,
};
pub use ingest::{
    import_antigravity_transcript, import_chatgpt_export, import_claude_export,
    import_gemini_export, import_markdown_log, mine_atlas_corpus, scrub_secrets_and_pii, simhash64,
    SimHashDeduplicator,
};
pub use replay::{ReplayBuffer, ReplayConfig};
pub use schema::{ConversationRecord, DomainTag, VerificationStatus};
pub use verify::{
    extract_rust_blocks, tag_domains, verify_conversation_record, verify_rust_snippet,
};
