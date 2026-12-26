//! Decoder-only LLM architectures, HuggingFace `safetensors` / `tokenizer.json`
//! loading, LoRA distillation engine, and continual conversation learning pipeline.
//!
//! Designed to specialize a personal model for physics, biology (ultrasound
//! research), and Rust programming while continually learning from future
//! conversations with other models without catastrophic forgetting.

#![deny(missing_docs)]

/// Model architecture configuration and HuggingFace `config.json` parsing.
pub mod config;
/// Continual learning pipeline: ingestion, verification, replay, and promotion gates.
pub mod continual;
/// Knowledge-distillation losses, chunked LM head, teacher cache, and trainer.
pub mod distill;
/// KV-cached autoregressive text generation and sampling.
pub mod generate;
/// Hybrid causal language models combining GatedDeltaNet and GQA layers.
pub mod hybrid;
/// Decoder-only causal language model (`Llama`, `Qwen2.5`, `Qwen3`).
pub mod model;
/// Reusable continual distillation pipelines, checkpointing, and lineage manifests.
pub mod pipeline;
/// Zero-allocation fused `Q4Group64` / `Q8Group64` Metal decode engine for
/// decoder-only LLMs.
#[cfg(feature = "metal")]
pub mod q4_decode;
/// Tokenization (`ByteTokenizer`, HuggingFace `tokenizer.json` BPE) and chat templates.
pub mod tokenizer;

pub use config::{CausalLmConfig, ConfigError, ModelFamily};
pub use generate::{
    generate, generate_speculative_with_metrics, generate_with_metrics, prompt_lookup_draft,
    GenerationConfig, GenerationOutput, SpeculativeConfig, SpeculativeGenerationOutput,
};
pub use hybrid::{
    HybridCausalLm, HybridConfig, HybridLayer, HybridLayerState, HybridMixer, LayerKind,
};
pub use model::{CausalLm, DecoderBlock, MaybeLoraLinear, SwiGluMlp};
#[cfg(feature = "metal")]
pub use q4_decode::{
    evaluate_answer_suite_q4, Q4BatchedOutput, Q4DecodeTelemetry, Q4FusedMetalLm,
    Q4GenerationOutput, Q4SpeculativeOutput, Q4WeightStats, QuantScheme, Q4_MAX_BATCH_SIZE,
};
pub use tokenizer::{
    BpeTokenizer, ByteTokenizer, ChatRole, ChatTemplate, ChatTurn, EncodedConversation,
    PreTokenizerMode, Tokenizer, TokenizerError,
};
