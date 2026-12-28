//! Model configuration and HuggingFace `config.json` parsing for decoder-only LMs.

use coeus_nn::{KvCachePolicy, RopeScaling, SinkRopeMode};
use serde::{Deserialize, Serialize};
use std::path::Path;
use thiserror::Error;

mod rope_scaling_serde {
    use coeus_nn::RopeScaling;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[derive(Serialize, Deserialize)]
    #[serde(tag = "kind", rename_all = "lowercase")]
    enum Proxy {
        None,
        Linear {
            factor: f64,
        },
        NtkAware {
            factor: f64,
        },
        Yarn {
            factor: f64,
            original_max_position_embeddings: usize,
            beta_fast: f64,
            beta_slow: f64,
        },
        Llama3 {
            factor: f64,
            low_freq_factor: f64,
            high_freq_factor: f64,
            original_max_position_embeddings: usize,
        },
        DualChunkYarn {
            factor: f64,
            original_max_position_embeddings: usize,
            beta_fast: f64,
            beta_slow: f64,
            chunk_size: usize,
            local_window: usize,
        },
    }

    pub fn serialize<S: Serializer>(val: &RopeScaling, s: S) -> Result<S::Ok, S::Error> {
        let proxy = match *val {
            RopeScaling::None => Proxy::None,
            RopeScaling::Linear { factor } => Proxy::Linear { factor },
            RopeScaling::NtkAware { factor } => Proxy::NtkAware { factor },
            RopeScaling::Yarn {
                factor,
                original_max_position_embeddings,
                beta_fast,
                beta_slow,
            } => Proxy::Yarn {
                factor,
                original_max_position_embeddings,
                beta_fast,
                beta_slow,
            },
            RopeScaling::Llama3 {
                factor,
                low_freq_factor,
                high_freq_factor,
                original_max_position_embeddings,
            } => Proxy::Llama3 {
                factor,
                low_freq_factor,
                high_freq_factor,
                original_max_position_embeddings,
            },
            RopeScaling::DualChunkYarn {
                factor,
                original_max_position_embeddings,
                beta_fast,
                beta_slow,
                chunk_size,
                local_window,
            } => Proxy::DualChunkYarn {
                factor,
                original_max_position_embeddings,
                beta_fast,
                beta_slow,
                chunk_size,
                local_window,
            },
        };
        proxy.serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<RopeScaling, D::Error> {
        let proxy = Proxy::deserialize(d)?;
        Ok(match proxy {
            Proxy::None => RopeScaling::None,
            Proxy::Linear { factor } => RopeScaling::Linear { factor },
            Proxy::NtkAware { factor } => RopeScaling::NtkAware { factor },
            Proxy::Yarn {
                factor,
                original_max_position_embeddings,
                beta_fast,
                beta_slow,
            } => RopeScaling::Yarn {
                factor,
                original_max_position_embeddings,
                beta_fast,
                beta_slow,
            },
            Proxy::Llama3 {
                factor,
                low_freq_factor,
                high_freq_factor,
                original_max_position_embeddings,
            } => RopeScaling::Llama3 {
                factor,
                low_freq_factor,
                high_freq_factor,
                original_max_position_embeddings,
            },
            Proxy::DualChunkYarn {
                factor,
                original_max_position_embeddings,
                beta_fast,
                beta_slow,
                chunk_size,
                local_window,
            } => RopeScaling::DualChunkYarn {
                factor,
                original_max_position_embeddings,
                beta_fast,
                beta_slow,
                chunk_size,
                local_window,
            },
        })
    }
}

/// Supported decoder-only causal LM architecture families.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum ModelFamily {
    /// Llama / Llama-2 / Llama-3 style pre-RMSNorm GQA + SwiGLU.
    #[default]
    Llama,
    /// Qwen2 / Qwen2.5 style (bias on Q/K/V projections).
    Qwen2,
    /// Qwen3 style (per-head QK RMSNorm, bias-free Q/K/V).
    Qwen3,
}

/// Errors encountered while reading or validating a model configuration.
#[derive(Debug, Error)]
pub enum ConfigError {
    /// Filesystem I/O failure.
    #[error("config I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// Invalid JSON syntax or field type.
    #[error("invalid config JSON: {0}")]
    Json(#[from] serde_json::Error),
    /// Semantically invalid architecture hyperparameter.
    #[error("invalid model config: {0}")]
    Invalid(String),
}

/// Configuration for a decoder-only [`crate::CausalLm`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CausalLmConfig {
    /// Architecture family (`llama`, `qwen2`, `qwen3`).
    pub family: ModelFamily,
    /// Vocabulary size `V`.
    pub vocab_size: usize,
    /// Model residual hidden dimension `D`.
    pub hidden_size: usize,
    /// SwiGLU MLP intermediate dimension.
    pub intermediate_size: usize,
    /// Number of transformer decoder layers.
    pub num_hidden_layers: usize,
    /// Number of query attention heads.
    pub num_attention_heads: usize,
    /// Number of key/value attention heads (must divide `num_attention_heads`).
    pub num_key_value_heads: usize,
    /// Per-head dimension (defaults to `hidden_size / num_attention_heads`).
    pub head_dim: usize,
    /// RMSNorm epsilon.
    pub rms_norm_eps: f64,
    /// RoPE base frequency `theta`.
    pub rope_theta: f64,
    /// Optional RoPE context-scaling strategy.
    #[serde(default, with = "rope_scaling_serde")]
    pub rope_scaling: RopeScaling,
    /// Maximum supported context length.
    pub max_position_embeddings: usize,
    /// Whether Q/K/V projections carry trainable biases (`true` for Qwen2.5).
    pub attention_bias: bool,
    /// Whether per-head QK RMSNorm is enabled (`true` for Qwen3).
    pub qk_norm: bool,
    /// Whether `lm_head` shares weights with `embed_tokens`.
    pub tie_word_embeddings: bool,
    /// Optional BOS token ID.
    pub bos_token_id: Option<usize>,
    /// Optional primary EOS token ID.
    pub eos_token_id: Option<usize>,
    /// All EOS / stop token IDs declared by `config.json` (Llama-3.1, Qwen2.5 Instruct).
    #[serde(default)]
    pub eos_token_ids: Vec<usize>,
    /// Optional padding token ID.
    pub pad_token_id: Option<usize>,
    /// Enable activation checkpointing on each decoder block during training.
    #[serde(default)]
    pub gradient_checkpointing: bool,
    /// Optional sliding-window attention span (non-sink tokens retained in KV cache).
    #[serde(default)]
    pub sliding_window: Option<usize>,
    /// Number of leading attention-sink tokens pinned under sliding-window caching.
    #[serde(default)]
    pub num_sink_tokens: usize,
    /// Optional Quest block-sparse top-K sealed blocks retrieved per decode step.
    #[serde(default)]
    pub kv_sparse_top_k: Option<usize>,
    /// Use StreamingLLM cache-relative RoPE (keys stored pre-RoPE and rotated
    /// by active slot index) when `sliding_window` is active.
    #[serde(default)]
    pub cache_relative_rope: bool,
}

#[derive(Debug, Deserialize)]
struct HfConfigJson {
    #[serde(default)]
    model_type: String,
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    #[serde(default)]
    num_key_value_heads: Option<usize>,
    #[serde(default)]
    head_dim: Option<usize>,
    #[serde(default = "default_rms_eps")]
    rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    rope_theta: f64,
    #[serde(default = "default_max_pos")]
    max_position_embeddings: usize,
    #[serde(default)]
    attention_bias: Option<bool>,
    #[serde(default)]
    tie_word_embeddings: Option<bool>,
    #[serde(default)]
    bos_token_id: Option<TokenIdField>,
    #[serde(default)]
    eos_token_id: Option<TokenIdField>,
    #[serde(default)]
    pad_token_id: Option<TokenIdField>,
    #[serde(default)]
    rope_scaling: Option<serde_json::Value>,
    #[serde(default)]
    sliding_window: Option<usize>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum TokenIdField {
    Single(usize),
    Many(Vec<usize>),
}

impl TokenIdField {
    fn first(&self) -> Option<usize> {
        match self {
            Self::Single(id) => Some(*id),
            Self::Many(ids) => ids.first().copied(),
        }
    }

    fn all(&self) -> Vec<usize> {
        match self {
            Self::Single(id) => vec![*id],
            Self::Many(ids) => ids.clone(),
        }
    }
}

const fn default_rms_eps() -> f64 {
    1e-6
}

const fn default_rope_theta() -> f64 {
    10_000.0
}

const fn default_max_pos() -> usize {
    4096
}

impl CausalLmConfig {
    /// Compact scratch configuration suited for fast unit tests, gradchecks,
    /// and end-to-end distillation verification without external downloads.
    #[must_use]
    pub fn tiny_scratch(vocab_size: usize) -> Self {
        Self {
            family: ModelFamily::Qwen3,
            vocab_size,
            hidden_size: 64,
            intermediate_size: 160,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 16,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            rope_scaling: RopeScaling::None,
            max_position_embeddings: 256,
            attention_bias: false,
            qk_norm: true,
            tie_word_embeddings: true,
            bos_token_id: Some(256),
            eos_token_id: Some(257),
            eos_token_ids: vec![257],
            pad_token_id: Some(258),
            gradient_checkpointing: false,
            sliding_window: None,
            num_sink_tokens: 0,
            kv_sparse_top_k: None,
            cache_relative_rope: false,
        }
    }

    /// Resolve the [`KvCachePolicy`] implied by this configuration.
    ///
    /// Precedence:
    /// 1. `kv_sparse_top_k = Some(k)` -> [`KvCachePolicy::BlockSparse`] (0 sink blocks when `num_sink_tokens == 0`, 1 recent block).
    /// 2. `sliding_window = Some(w)` -> [`KvCachePolicy::SlidingWindow`] (`cache_relative_rope` selects `CacheRelative` vs `Absolute`).
    /// 3. Otherwise -> [`KvCachePolicy::Full`].
    #[must_use]
    pub fn kv_cache_policy(&self) -> KvCachePolicy {
        if let Some(top_k) = self.kv_sparse_top_k {
            let sink_blocks = if self.num_sink_tokens == 0 {
                0
            } else {
                self.num_sink_tokens.div_ceil(coeus_nn::KV_BLOCK_SIZE)
            };
            KvCachePolicy::BlockSparse {
                top_k_blocks: top_k,
                num_sink_blocks: sink_blocks,
                num_recent_blocks: 1,
            }
        } else if let Some(window_size) = self.sliding_window {
            KvCachePolicy::SlidingWindow {
                window_size,
                num_sink_tokens: self.num_sink_tokens,
                rope_mode: if self.cache_relative_rope {
                    SinkRopeMode::CacheRelative
                } else {
                    SinkRopeMode::Absolute
                },
            }
        } else {
            KvCachePolicy::Full
        }
    }

    /// Resolve a dedicated, non-reserved mask token ID for `BlockDiffusion` NAR
    /// decoding/training so masked slots never collide with EOS, BOS, or stop tokens.
    ///
    /// Preference order:
    /// 1. `pad_token_id` when present, `< vocab_size`, and not in `{bos, eos, eos_token_ids, extra_stops}`.
    /// 2. Highest unused token index in `(0..vocab_size).rev()` not in those reserved sets
    ///    (on `Qwen/Qwen3-0.6B`, where `pad == eos == 151643`, this picks `151935`).
    #[must_use]
    pub fn resolve_nar_mask_token_id(&self, extra_stops: &[usize]) -> usize {
        let is_reserved = |id: usize| {
            self.bos_token_id == Some(id)
                || self.eos_token_id == Some(id)
                || self.eos_token_ids.contains(&id)
                || extra_stops.contains(&id)
        };
        if let Some(pid) = self.pad_token_id {
            if pid < self.vocab_size && !is_reserved(pid) {
                return pid;
            }
        }
        (0..self.vocab_size)
            .rev()
            .find(|&id| !is_reserved(id))
            .unwrap_or(0)
    }

    /// Validate structural invariants of the configuration.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::Invalid`] if any dimension is zero, head counts
    /// are incompatible, or `head_dim` is odd.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.vocab_size == 0 || self.hidden_size == 0 || self.intermediate_size == 0 {
            return Err(ConfigError::Invalid(
                "vocab_size, hidden_size, and intermediate_size must be > 0".to_owned(),
            ));
        }
        if self.num_hidden_layers == 0 {
            return Err(ConfigError::Invalid(
                "num_hidden_layers must be > 0".to_owned(),
            ));
        }
        if self.num_attention_heads == 0 || self.num_key_value_heads == 0 {
            return Err(ConfigError::Invalid("head counts must be > 0".to_owned()));
        }
        if !self
            .num_attention_heads
            .is_multiple_of(self.num_key_value_heads)
        {
            return Err(ConfigError::Invalid(format!(
                "num_attention_heads ({}) must be divisible by num_key_value_heads ({})",
                self.num_attention_heads, self.num_key_value_heads
            )));
        }
        if self.head_dim == 0 || !self.head_dim.is_multiple_of(2) {
            return Err(ConfigError::Invalid(format!(
                "head_dim ({}) must be positive and even for RoPE",
                self.head_dim
            )));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(ConfigError::Invalid(format!(
                "rms_norm_eps ({}) must be finite and > 0",
                self.rms_norm_eps
            )));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 1.0 {
            return Err(ConfigError::Invalid(format!(
                "rope_theta ({}) must be finite and > 1",
                self.rope_theta
            )));
        }
        if self.max_position_embeddings == 0 {
            return Err(ConfigError::Invalid(
                "max_position_embeddings must be > 0".to_owned(),
            ));
        }
        if self.sliding_window == Some(0) {
            return Err(ConfigError::Invalid(
                "sliding_window must be > 0 when specified".to_owned(),
            ));
        }
        if self.sliding_window.is_some() && self.kv_sparse_top_k.is_some() {
            return Err(ConfigError::Invalid(
                "sliding_window and kv_sparse_top_k are mutually exclusive".to_owned(),
            ));
        }
        if self.num_sink_tokens > 0
            && self.sliding_window.is_none()
            && self.kv_sparse_top_k.is_none()
        {
            return Err(ConfigError::Invalid(
                "num_sink_tokens > 0 requires sliding_window or kv_sparse_top_k".to_owned(),
            ));
        }
        for (name, id) in [
            ("bos_token_id", self.bos_token_id),
            ("eos_token_id", self.eos_token_id),
            ("pad_token_id", self.pad_token_id),
        ] {
            if let Some(tok) = id {
                if tok >= self.vocab_size {
                    return Err(ConfigError::Invalid(format!(
                        "{name} ({tok}) must be < vocab_size ({})",
                        self.vocab_size
                    )));
                }
            }
        }
        for &tok in &self.eos_token_ids {
            if tok >= self.vocab_size {
                return Err(ConfigError::Invalid(format!(
                    "eos_token_ids entry ({tok}) must be < vocab_size ({})",
                    self.vocab_size
                )));
            }
        }
        Ok(())
    }

    /// Parse a HuggingFace `config.json` file (supports `llama`, `qwen2`, `qwen3`).
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] on I/O, JSON, or validation failure.
    pub fn from_hf_json(path: &Path) -> Result<Self, ConfigError> {
        let text = std::fs::read_to_string(path)?;
        let mut cfg = Self::from_hf_json_str(&text)?;
        // Merge any additional stop token IDs from a sibling `generation_config.json`
        // (e.g. Qwen3 lists `<|im_end|>` in `config.json` and `[151645, 151643]` in
        // `generation_config.json`).
        if let Some(dir) = path.parent() {
            let gen_cfg_path = dir.join("generation_config.json");
            if let Ok(gen_text) = std::fs::read_to_string(&gen_cfg_path) {
                #[derive(Deserialize)]
                struct HfGenConfigJson {
                    #[serde(default)]
                    eos_token_id: Option<TokenIdField>,
                }
                if let Ok(gen_cfg) = serde_json::from_str::<HfGenConfigJson>(&gen_text) {
                    if let Some(eos) = gen_cfg.eos_token_id {
                        for id in eos.all() {
                            if id < cfg.vocab_size && !cfg.eos_token_ids.contains(&id) {
                                cfg.eos_token_ids.push(id);
                            }
                        }
                        if cfg.eos_token_id.is_none() {
                            cfg.eos_token_id = cfg.eos_token_ids.first().copied();
                        }
                    }
                }
            }
        }
        Ok(cfg)
    }

    /// Parse a HuggingFace `config.json` payload from a string.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] on JSON or validation failure.
    pub fn from_hf_json_str(json: &str) -> Result<Self, ConfigError> {
        let raw: HfConfigJson = serde_json::from_str(json)?;
        let (family, default_bias, qk_norm, default_tie) = match raw
            .model_type
            .to_ascii_lowercase()
            .as_str()
        {
            "qwen3" => (ModelFamily::Qwen3, false, true, true),
            "qwen2" | "qwen2_vl" => (ModelFamily::Qwen2, true, false, false),
            "llama" => (ModelFamily::Llama, false, false, false),
            other => {
                return Err(ConfigError::Invalid(format!(
                        "unsupported HuggingFace model_type '{other}' (expected 'llama', 'qwen2', or 'qwen3')"
                    )));
            }
        };
        let n_kv = raw.num_key_value_heads.unwrap_or(raw.num_attention_heads);
        let head_dim = match raw.head_dim {
            Some(hd) => hd,
            None => {
                if raw.num_attention_heads == 0
                    || !raw.hidden_size.is_multiple_of(raw.num_attention_heads)
                {
                    return Err(ConfigError::Invalid(format!(
                        "hidden_size ({}) must be divisible by num_attention_heads ({})",
                        raw.hidden_size, raw.num_attention_heads
                    )));
                }
                raw.hidden_size / raw.num_attention_heads
            }
        };
        let rope_scaling = parse_rope_scaling(raw.rope_scaling.as_ref())?;
        let eos_token_ids = raw
            .eos_token_id
            .as_ref()
            .map(TokenIdField::all)
            .unwrap_or_default();

        let cfg = Self {
            family,
            vocab_size: raw.vocab_size,
            hidden_size: raw.hidden_size,
            intermediate_size: raw.intermediate_size,
            num_hidden_layers: raw.num_hidden_layers,
            num_attention_heads: raw.num_attention_heads,
            num_key_value_heads: n_kv,
            head_dim,
            rms_norm_eps: raw.rms_norm_eps,
            rope_theta: raw.rope_theta,
            rope_scaling,
            max_position_embeddings: raw.max_position_embeddings,
            attention_bias: raw.attention_bias.unwrap_or(default_bias),
            qk_norm,
            tie_word_embeddings: raw.tie_word_embeddings.unwrap_or(default_tie),
            bos_token_id: raw.bos_token_id.as_ref().and_then(TokenIdField::first),
            eos_token_id: eos_token_ids.first().copied(),
            eos_token_ids,
            pad_token_id: raw.pad_token_id.as_ref().and_then(TokenIdField::first),
            gradient_checkpointing: false,
            sliding_window: raw.sliding_window,
            num_sink_tokens: 0,
            kv_sparse_top_k: None,
            cache_relative_rope: false,
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

fn parse_rope_scaling(value: Option<&serde_json::Value>) -> Result<RopeScaling, ConfigError> {
    let Some(val) = value else {
        return Ok(RopeScaling::None);
    };
    if val.is_null() {
        return Ok(RopeScaling::None);
    }
    let obj = val
        .as_object()
        .ok_or_else(|| ConfigError::Invalid("rope_scaling must be an object or null".to_owned()))?;
    let kind = obj
        .get("rope_type")
        .or_else(|| obj.get("type"))
        .and_then(serde_json::Value::as_str)
        .unwrap_or("default");
    let factor = obj
        .get("factor")
        .and_then(serde_json::Value::as_f64)
        .unwrap_or(1.0);
    match kind {
        "default" => Ok(RopeScaling::None),
        "linear" => Ok(RopeScaling::Linear { factor }),
        "ntk" => Ok(RopeScaling::NtkAware { factor }),
        "llama3" => Ok(RopeScaling::Llama3 {
            factor,
            low_freq_factor: obj
                .get("low_freq_factor")
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(1.0),
            high_freq_factor: obj
                .get("high_freq_factor")
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(4.0),
            original_max_position_embeddings: obj
                .get("original_max_position_embeddings")
                .and_then(serde_json::Value::as_u64)
                .map_or(8192, |v| v as usize),
        }),
        "yarn" => Ok(RopeScaling::Yarn {
            factor,
            original_max_position_embeddings: obj
                .get("original_max_position_embeddings")
                .and_then(serde_json::Value::as_u64)
                .map_or(32_768, |v| v as usize),
            beta_fast: obj
                .get("beta_fast")
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(32.0),
            beta_slow: obj
                .get("beta_slow")
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(1.0),
        }),
        other => Err(ConfigError::Invalid(format!(
            "unsupported rope_scaling type '{other}'"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_nar_mask_token_id_avoids_eos_and_picks_unused_slot() {
        let mut qwen = CausalLmConfig::tiny_scratch(151_936);
        qwen.bos_token_id = None;
        qwen.eos_token_id = Some(151_645);
        qwen.eos_token_ids = vec![151_645, 151_643];
        qwen.pad_token_id = Some(151_643);
        assert_eq!(qwen.resolve_nar_mask_token_id(&[]), 151_935);
        assert_eq!(qwen.resolve_nar_mask_token_id(&[151_935]), 151_934);

        let mut tiny = CausalLmConfig::tiny_scratch(256);
        tiny.bos_token_id = Some(0);
        tiny.eos_token_id = Some(255);
        tiny.eos_token_ids = vec![255];
        tiny.pad_token_id = Some(254);
        assert_eq!(tiny.resolve_nar_mask_token_id(&[]), 254);
        assert_eq!(tiny.resolve_nar_mask_token_id(&[254]), 253);
    }
}
