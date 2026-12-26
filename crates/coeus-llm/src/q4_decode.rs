//! Zero-allocation fused `Q4Group64` / `Q8Group64` Metal decode engine for
//! decoder-only LLMs.
//!
//! Packs linear weights (`qkv`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`,
//! `lm_head`) into Hephaestus affine group-64 format (`Q4Group64` at `4.50`
//! bits/weight / `3.56x` smaller than `F16`, or `Q8Group64` at `8.50`
//! bits/weight / `1.88x` smaller than `F16` with near-`F16` fidelity), fuses
//! `[q_proj; k_proj; v_proj]` into a single quantized projection per layer, and
//! executes each decode step inside a single Metal command buffer
//! (`dev.with_batch`) over persistent pre-allocated scratch and KV-cache
//! buffers with selective bind-group cache eviction on workspace resize or
//! model drop.

use crate::config::CausalLmConfig;
use crate::continual::eval::{
    format_probe_prompt, score_answer_probe, AnswerEvalReport, AnswerEvalSuite, ProbeOutcome,
};
use crate::continual::schema::DomainTag;
use crate::generate::{
    prompt_lookup_draft, sample_next_token_f32, validate_generation_config, GenerationConfig,
    GenerationOutput, SpeculativeConfig, SpeculativeGenerationOutput, SplitMix64,
};
use crate::model::{CausalLm, MaybeLoraLinear};
use crate::tokenizer::{ChatTemplate, Tokenizer};
use coeus_core::{Float, FloatElement, MoiraiBackend, NumericElement};
use coeus_metal::fused_q4::{
    quantize_q4_group64_f32, quantize_q8_group64_f32, ArgReduceOps, ComputeDevice, DenseProductOps,
    ElementwiseOps, EmbeddingOps, FlashAttentionDecodeOps, FlashDecodeConfig, HephaestusError,
    LetoLayout, MetalArgReduceOps, MetalBuffer, MetalDenseProductOps, MetalDevice,
    MetalElementwiseOps, MetalEmbeddingOps, MetalFlashAttentionDecodeOps, MetalQuantizedMatmulOps,
    MetalRmsNormOps, MetalRotaryEmbeddingOps, QkNormRopeKvWriteConfig, QuantizedMatmulOps,
    RawWgpuBuffer, RmsNormOps, RotaryEmbeddingOps, StridedView, FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q,
    Q4_GROUP_SIZE, Q8_GROUP_SIZE,
};
use coeus_metal::{
    metal_bind_group_cache_stats, metal_device, metal_storage_pool_stats, metal_supports_f16,
    BindGroupCacheStats, StoragePoolStats,
};
use coeus_nn::RotaryEmbedding;
use coeus_tensor::{load_safetensors_sharded, StateDict, StateLimits};
use eunomia::F16;
use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

/// Maximum batch size supported by [`Q4FusedMetalLm::generate_batched_with_metrics`].
pub const Q4_MAX_BATCH_SIZE: usize = FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q;

/// Affine group-64 weight quantization scheme for [`Q4FusedMetalLm`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QuantScheme {
    /// Affine 4-bit group-64 (`4.50` bits/weight, `3.56x` smaller than `F16`).
    #[default]
    Q4Group64,
    /// Affine 8-bit group-64 (`8.50` bits/weight, `1.88x` smaller than `F16`, near-`F16` fidelity).
    Q8Group64,
}

impl QuantScheme {
    /// Short display label (`"Q4"` or `"Q8"`).
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Q4Group64 => "Q4",
            Self::Q8Group64 => "Q8",
        }
    }

    /// Required input-dimension group alignment (`64` for both schemes).
    #[must_use]
    pub const fn group_size(self) -> usize {
        match self {
            Self::Q4Group64 => Q4_GROUP_SIZE,
            Self::Q8Group64 => Q8_GROUP_SIZE,
        }
    }
}

/// Memory footprint and compression statistics for a quantized [`Q4FusedMetalLm`].
#[derive(Debug, Clone, Copy)]
pub struct Q4WeightStats {
    /// Total number of scalar weights stored in `Q4Group64` linear projections.
    pub linear_weight_count: u64,
    /// Equivalent `F16` byte size of all linear weights (`2.0` bytes/weight).
    pub linear_f16_bytes: u64,
    /// Packed `Q4Group64` byte size (`q_weights` + `scales_biases`, `0.5625` bytes/weight).
    pub linear_q4_bytes: u64,
    /// Device bytes for `F16` non-linear tensors (`embed_tokens`, RMSNorm weights, RoPE tables).
    pub non_linear_f16_bytes: u64,
    /// Total resident weight bytes on Metal (`linear_q4_bytes + non_linear_f16_bytes`).
    pub total_device_bytes: u64,
    /// Effective bits per quantized linear weight (`4.50` for `Q4Group64`).
    pub bits_per_linear_weight: f64,
    /// Linear weight compression ratio vs `F16` (`linear_f16_bytes / linear_q4_bytes`).
    pub linear_compression_ratio: f64,
}

/// Runtime allocation, caching, and effective bandwidth telemetry collected
/// during a [`Q4FusedMetalLm`] generation run.
#[derive(Debug, Clone, Copy)]
pub struct Q4DecodeTelemetry {
    /// Static weight packing and compression statistics.
    pub weights: Q4WeightStats,
    /// Bind-group cache hits accumulated during the entire decode loop.
    pub decode_bind_group_hits: u64,
    /// Bind-group cache misses accumulated during the entire decode loop.
    pub decode_bind_group_misses: u64,
    /// Bind-group cache evictions accumulated during the entire decode loop.
    pub decode_bind_group_evictions: u64,
    /// Bind-group cache hits during steady-state decode steps (after step 1).
    pub steady_bind_group_hits: u64,
    /// Bind-group cache misses during steady-state decode steps (after step 1).
    pub steady_bind_group_misses: u64,
    /// Slab-pool hits during the decode loop (`0` means zero temporary pool traffic).
    pub decode_storage_pool_hits: u64,
    /// Slab-pool misses (fresh Metal buffer allocations) during the decode loop.
    pub decode_storage_pool_misses: u64,
    /// Slab-pool evictions during the decode loop.
    pub decode_storage_pool_evictions: u64,
    /// Number of forward passes executed during incremental decode.
    pub decode_steps: usize,
    /// Effective Q4 linear-weight memory bandwidth during decode (GB/s).
    pub effective_weight_gb_per_sec: f64,
}

/// Single-stream Q4 generation output plus packing/cache/bandwidth telemetry.
#[derive(Debug, Clone)]
pub struct Q4GenerationOutput {
    /// Generated tokens and prefill/decode timings.
    pub generation: GenerationOutput,
    /// Packing, allocation, caching, and bandwidth telemetry.
    pub telemetry: Q4DecodeTelemetry,
}

/// Speculative Q4 generation output plus packing/cache/bandwidth telemetry.
#[derive(Debug, Clone)]
pub struct Q4SpeculativeOutput {
    /// Speculative decoding tokens, acceptance stats, and timings.
    pub speculative: SpeculativeGenerationOutput,
    /// Packing, allocation, caching, and bandwidth telemetry.
    pub telemetry: Q4DecodeTelemetry,
}

/// Lockstep batched Q4 generation output across `B` concurrent sequences (`1..=8`).
#[derive(Debug, Clone)]
pub struct Q4BatchedOutput {
    /// Generated token IDs for each sequence in the batch.
    pub sequences: Vec<Vec<usize>>,
    /// Wall-clock batched prefill duration (including first-token selection) in milliseconds.
    pub prefill_ms: f64,
    /// Total incremental decode tokens generated across all `B` sequences.
    pub total_decode_tokens: usize,
    /// Wall-clock batched decode duration in milliseconds.
    pub decode_ms: f64,
    /// Aggregate decode throughput across all `B` sequences (`total_decode_tokens / decode_s`).
    pub aggregate_tok_per_sec: f64,
    /// Mean per-sequence decode latency in milliseconds per step.
    pub step_ms: f64,
    /// Packing, allocation, caching, and bandwidth telemetry.
    pub telemetry: Q4DecodeTelemetry,
}

struct Q4Layer {
    in_norm: MetalBuffer<F16>,
    post_norm: MetalBuffer<F16>,
    q_norm: MetalBuffer<F16>,
    k_norm: MetalBuffer<F16>,
    qkv_q: MetalBuffer<u32>,
    qkv_sb: MetalBuffer<u32>,
    o_q: MetalBuffer<u32>,
    o_sb: MetalBuffer<u32>,
    gate_q: MetalBuffer<u32>,
    gate_sb: MetalBuffer<u32>,
    up_q: MetalBuffer<u32>,
    up_sb: MetalBuffer<u32>,
    down_q: MetalBuffer<u32>,
    down_sb: MetalBuffer<u32>,
}

struct Q4StepScratch {
    token_ids: MetalBuffer<u32>,
    h_buf: MetalBuffer<F16>,
    normed_buf: MetalBuffer<F16>,
    qkv_buf: MetalBuffer<F16>,
    q_rot_buf: MetalBuffer<F16>,
    attn_raw_buf: MetalBuffer<F16>,
    attn_merged_buf: Option<MetalBuffer<F16>>,
    proj_buf: MetalBuffer<F16>,
    mlp_buf: MetalBuffer<F16>,
    logits_buf: Option<MetalBuffer<F16>>,
    argmax_buf: Option<MetalBuffer<u32>>,
}

struct Q4Workspace {
    device: &'static MetalDevice,
    batch: usize,
    kv_stride: usize,
    k_caches: Vec<MetalBuffer<F16>>,
    v_caches: Vec<MetalBuffer<F16>>,
    /// Indexed by `seq_len` (`1..=8`); each entry is sized for `m = batch * seq_len`.
    scratch_by_seq: [Option<Q4StepScratch>; FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q + 1],
    /// Compact `[batch, d]` staging buffer for extracting the last prefill token row.
    last_normed_buf: MetalBuffer<F16>,
    /// Compact `[batch, vocab]` logits buffer for `LastTokenOnly` steps.
    last_logits_buf: MetalBuffer<F16>,
    /// Compact `[batch]` argmax output buffer for `LastTokenOnly` steps.
    last_argmax_buf: MetalBuffer<u32>,
}

impl Drop for Q4Workspace {
    fn drop(&mut self) {
        let mut victims = Vec::with_capacity(
            self.k_caches.len()
                + self.v_caches.len()
                + 3
                + (FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q + 1) * 11,
        );
        for b in &self.k_caches {
            victims.push(b.wgpu_buffer().raw());
        }
        for b in &self.v_caches {
            victims.push(b.wgpu_buffer().raw());
        }
        victims.push(self.last_normed_buf.wgpu_buffer().raw());
        victims.push(self.last_logits_buf.wgpu_buffer().raw());
        victims.push(self.last_argmax_buf.wgpu_buffer().raw());
        for s in self.scratch_by_seq.iter().flatten() {
            s.collect_raw_buffers(&mut victims);
        }
        self.device.evict_bind_group_cache_buffers(&victims);
    }
}

enum LmHeadStorage {
    Quantized {
        q: MetalBuffer<u32>,
        sb: MetalBuffer<u32>,
    },
    F16Tied,
    F16Separate(MetalBuffer<F16>),
}

/// Pre-packed fused `Q4Group64` / `Q8Group64` decoder-only causal language
/// model executing on Apple Silicon Metal via Hephaestus quantized + fused
/// decode kernels.
pub struct Q4FusedMetalLm {
    /// Model architecture configuration.
    pub config: CausalLmConfig,
    scheme: QuantScheme,
    device: &'static MetalDevice,
    embed_tokens: MetalBuffer<F16>,
    layers: Vec<Q4Layer>,
    final_norm: MetalBuffer<F16>,
    lm_head: LmHeadStorage,
    cos_half: MetalBuffer<F16>,
    sin_half: MetalBuffer<F16>,
    weight_stats: Q4WeightStats,
    workspace: Mutex<Option<Q4Workspace>>,
}

impl Drop for Q4FusedMetalLm {
    fn drop(&mut self) {
        // Drop workspace first so its KV/scratch entries are selectively evicted.
        if let Ok(mut guard) = self.workspace.lock() {
            *guard = None;
        }
        let mut victims = Vec::with_capacity(self.layers.len() * 14 + 6);
        victims.push(self.embed_tokens.wgpu_buffer().raw());
        victims.push(self.final_norm.wgpu_buffer().raw());
        victims.push(self.cos_half.wgpu_buffer().raw());
        victims.push(self.sin_half.wgpu_buffer().raw());
        match &self.lm_head {
            LmHeadStorage::Quantized { q, sb } => {
                victims.push(q.wgpu_buffer().raw());
                victims.push(sb.wgpu_buffer().raw());
            }
            LmHeadStorage::F16Tied => {}
            LmHeadStorage::F16Separate(b) => {
                victims.push(b.wgpu_buffer().raw());
            }
        }
        for l in &self.layers {
            victims.push(l.in_norm.wgpu_buffer().raw());
            victims.push(l.post_norm.wgpu_buffer().raw());
            victims.push(l.q_norm.wgpu_buffer().raw());
            victims.push(l.k_norm.wgpu_buffer().raw());
            victims.push(l.qkv_q.wgpu_buffer().raw());
            victims.push(l.qkv_sb.wgpu_buffer().raw());
            victims.push(l.o_q.wgpu_buffer().raw());
            victims.push(l.o_sb.wgpu_buffer().raw());
            victims.push(l.gate_q.wgpu_buffer().raw());
            victims.push(l.gate_sb.wgpu_buffer().raw());
            victims.push(l.up_q.wgpu_buffer().raw());
            victims.push(l.up_sb.wgpu_buffer().raw());
            victims.push(l.down_q.wgpu_buffer().raw());
            victims.push(l.down_sb.wgpu_buffer().raw());
        }
        self.device.evict_bind_group_cache_buffers(&victims);
    }
}

enum LogitMode {
    None,
    LastTokenOnly { greedy: bool },
    AllTokensGreedy,
}

enum StepOutput {
    None,
    Argmax(Vec<u32>),
    Logits(Vec<F16>),
}

struct HostLayerRaw {
    in_norm: Vec<f32>,
    post_norm: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    qkv: Vec<f32>,
    o: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
}

struct PackedWeights {
    q_weights: Vec<u32>,
    scales_biases: Vec<u32>,
}

fn quantize_matrix(
    src: &[f32],
    rows: usize,
    cols: usize,
    scheme: QuantScheme,
) -> Result<PackedWeights, String> {
    match scheme {
        QuantScheme::Q4Group64 => {
            let p = quantize_q4_group64_f32(src, rows, cols).map_err(|e| e.to_string())?;
            Ok(PackedWeights {
                q_weights: p.q_weights,
                scales_biases: p.scales_biases,
            })
        }
        QuantScheme::Q8Group64 => {
            let p = quantize_q8_group64_f32(src, rows, cols).map_err(|e| e.to_string())?;
            Ok(PackedWeights {
                q_weights: p.q_weights,
                scales_biases: p.scales_biases,
            })
        }
    }
}

struct HostLayerQuantized {
    in_norm: Vec<F16>,
    post_norm: Vec<F16>,
    q_norm: Vec<F16>,
    k_norm: Vec<F16>,
    qkv: PackedWeights,
    o: PackedWeights,
    gate: PackedWeights,
    up: PackedWeights,
    down: PackedWeights,
}

fn to_f16_vec(src: &[f32]) -> Vec<F16> {
    src.iter().map(|&v| F16::from_f32(v)).collect()
}

fn validate_q4_config(cfg: &CausalLmConfig, scheme: QuantScheme) -> Result<(), String> {
    cfg.validate().map_err(|e| e.to_string())?;
    let label = scheme.label();
    let group_size = scheme.group_size();
    let d = cfg.hidden_size;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let inter = cfg.intermediate_size;
    if !d.is_multiple_of(group_size) {
        return Err(format!(
            "{label} Metal decode requires hidden_size ({d}) to be a multiple of {group_size}"
        ));
    }
    if !q_dim.is_multiple_of(group_size) {
        return Err(format!(
            "{label} Metal decode requires num_attention_heads * head_dim ({q_dim}) to be a multiple of {group_size}"
        ));
    }
    if !inter.is_multiple_of(group_size) {
        return Err(format!(
            "{label} Metal decode requires intermediate_size ({inter}) to be a multiple of {group_size}"
        ));
    }
    if !cfg.head_dim.is_multiple_of(2) || cfg.head_dim > 256 {
        return Err(format!(
            "{label} Metal decode requires even head_dim <= 256, got {}",
            cfg.head_dim
        ));
    }
    if cfg.attention_bias {
        return Err(format!(
            "{label} fused Metal decode does not support attention_bias=true models yet; use --dtype f16 or f32"
        ));
    }
    match metal_supports_f16() {
        Ok(true) => Ok(()),
        Ok(false) => Err(format!(
            "Metal device does not support ShaderF16; {label} fused Metal decode requires ShaderF16"
        )),
        Err(err) => Err(format!("failed to query Metal ShaderF16 capability: {err}")),
    }
}

fn quantize_layer_host(
    raw: HostLayerRaw,
    qkv_dim: usize,
    q_dim: usize,
    d: usize,
    inter: usize,
    scheme: QuantScheme,
) -> Result<HostLayerQuantized, String> {
    let qkv = quantize_matrix(&raw.qkv, qkv_dim, d, scheme)?;
    let o = quantize_matrix(&raw.o, d, q_dim, scheme)?;
    let gate = quantize_matrix(&raw.gate, inter, d, scheme)?;
    let up = quantize_matrix(&raw.up, inter, d, scheme)?;
    let down = quantize_matrix(&raw.down, d, inter, scheme)?;
    Ok(HostLayerQuantized {
        in_norm: to_f16_vec(&raw.in_norm),
        post_norm: to_f16_vec(&raw.post_norm),
        q_norm: to_f16_vec(&raw.q_norm),
        k_norm: to_f16_vec(&raw.k_norm),
        qkv,
        o,
        gate,
        up,
        down,
    })
}

#[allow(clippy::too_many_arguments)]
fn quantize_all_parallel(
    raw_layers: Vec<HostLayerRaw>,
    lm_head_f32: Option<&[f32]>,
    vocab: usize,
    qkv_dim: usize,
    q_dim: usize,
    d: usize,
    inter: usize,
    scheme: QuantScheme,
) -> Result<(Vec<HostLayerQuantized>, Option<PackedWeights>), String> {
    let num_layers = raw_layers.len();
    let workers = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(4)
        .clamp(1, 16);

    let mut layer_slots: Vec<Option<HostLayerRaw>> = raw_layers.into_iter().map(Some).collect();
    let mut layer_results: Vec<Result<HostLayerQuantized, String>> = (0..num_layers)
        .map(|_| Err("layer quantization did not run".to_owned()))
        .collect();
    let mut lm_head_res: Result<Option<PackedWeights>, String> = Ok(None);

    std::thread::scope(|s| {
        let lm_handle = lm_head_f32.map(|w| s.spawn(move || quantize_matrix(w, vocab, d, scheme)));

        let layer_workers = workers
            .saturating_sub(usize::from(lm_head_f32.is_some()))
            .max(1)
            .min(num_layers.max(1));
        let chunk_size = num_layers.div_ceil(layer_workers).max(1);
        let mut handles = Vec::new();
        for (raw_chunk, out_chunk) in layer_slots
            .chunks_mut(chunk_size)
            .zip(layer_results.chunks_mut(chunk_size))
        {
            handles.push(s.spawn(move || {
                for (slot, dst) in raw_chunk.iter_mut().zip(out_chunk.iter_mut()) {
                    if let Some(raw) = slot.take() {
                        *dst = quantize_layer_host(raw, qkv_dim, q_dim, d, inter, scheme);
                    }
                }
            }));
        }

        for h in handles {
            let _ = h.join();
        }
        if let Some(lh) = lm_handle {
            lm_head_res = lh
                .join()
                .unwrap_or_else(|_| Err("lm_head quantization thread panicked".to_owned()))
                .map(Some);
        }
    });

    let mut quantized_layers = Vec::with_capacity(num_layers);
    for res in layer_results {
        quantized_layers.push(res?);
    }
    Ok((quantized_layers, lm_head_res?))
}

fn next_kv_stride(required: usize, max_pos: usize) -> usize {
    let min_stride = 512usize.min(max_pos.max(required));
    let target = required.max(min_stride);
    let pow2 = target.checked_next_power_of_two().unwrap_or(max_pos);
    pow2.min(max_pos.max(required))
}

fn snapshot_metal_stats() -> (BindGroupCacheStats, StoragePoolStats) {
    let bg = metal_bind_group_cache_stats().unwrap_or(BindGroupCacheStats {
        entries: 0,
        hits: 0,
        misses: 0,
        evictions: 0,
    });
    let sp = metal_storage_pool_stats().unwrap_or(StoragePoolStats {
        pooled_bytes: 0,
        peak_bytes: 0,
        hits: 0,
        misses: 0,
        evictions: 0,
    });
    (bg, sp)
}

impl Q4StepScratch {
    #[allow(clippy::too_many_arguments)]
    fn allocate(
        dev: &MetalDevice,
        batch: usize,
        seq_len: usize,
        d: usize,
        qkv_dim: usize,
        q_dim: usize,
        inter: usize,
        vocab: usize,
        need_full_logits: bool,
    ) -> Result<Self, String> {
        let m = batch * seq_len;
        let token_ids = dev
            .alloc_zeroed::<u32>(m)
            .map_err(|e| format!("Q4 scratch alloc token_ids({m}): {e}"))?;
        let h_buf = dev
            .alloc_uninitialized::<F16>(m * d)
            .map_err(|e| format!("Q4 scratch alloc h_buf: {e}"))?;
        let normed_buf = dev
            .alloc_uninitialized::<F16>(m * d)
            .map_err(|e| format!("Q4 scratch alloc normed_buf: {e}"))?;
        let qkv_buf = dev
            .alloc_uninitialized::<F16>(m * qkv_dim)
            .map_err(|e| format!("Q4 scratch alloc qkv_buf: {e}"))?;
        let q_rot_buf = dev
            .alloc_uninitialized::<F16>(m * q_dim)
            .map_err(|e| format!("Q4 scratch alloc q_rot_buf: {e}"))?;
        let attn_raw_buf = dev
            .alloc_uninitialized::<F16>(m * q_dim)
            .map_err(|e| format!("Q4 scratch alloc attn_raw_buf: {e}"))?;
        let attn_merged_buf = if seq_len > 1 {
            Some(
                dev.alloc_uninitialized::<F16>(m * q_dim)
                    .map_err(|e| format!("Q4 scratch alloc attn_merged_buf: {e}"))?,
            )
        } else {
            None
        };
        let proj_buf = dev
            .alloc_uninitialized::<F16>(m * d)
            .map_err(|e| format!("Q4 scratch alloc proj_buf: {e}"))?;
        let mlp_buf = dev
            .alloc_uninitialized::<F16>(m * inter)
            .map_err(|e| format!("Q4 scratch alloc mlp_buf: {e}"))?;
        let (logits_buf, argmax_buf) = if need_full_logits {
            (
                Some(
                    dev.alloc_uninitialized::<F16>(m * vocab)
                        .map_err(|e| format!("Q4 scratch alloc logits_buf: {e}"))?,
                ),
                Some(
                    dev.alloc_uninitialized::<u32>(m)
                        .map_err(|e| format!("Q4 scratch alloc argmax_buf: {e}"))?,
                ),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            token_ids,
            h_buf,
            normed_buf,
            qkv_buf,
            q_rot_buf,
            attn_raw_buf,
            attn_merged_buf,
            proj_buf,
            mlp_buf,
            logits_buf,
            argmax_buf,
        })
    }

    fn ensure_full_logits(
        &mut self,
        dev: &MetalDevice,
        m: usize,
        vocab: usize,
    ) -> Result<(), String> {
        if self.logits_buf.is_none() {
            self.logits_buf = Some(
                dev.alloc_uninitialized::<F16>(m * vocab)
                    .map_err(|e| format!("Q4 scratch alloc logits_buf({m}x{vocab}): {e}"))?,
            );
        }
        if self.argmax_buf.is_none() {
            self.argmax_buf = Some(
                dev.alloc_uninitialized::<u32>(m)
                    .map_err(|e| format!("Q4 scratch alloc argmax_buf({m}): {e}"))?,
            );
        }
        Ok(())
    }

    fn collect_raw_buffers<'a>(&'a self, out: &mut Vec<&'a RawWgpuBuffer>) {
        out.push(self.token_ids.wgpu_buffer().raw());
        out.push(self.h_buf.wgpu_buffer().raw());
        out.push(self.normed_buf.wgpu_buffer().raw());
        out.push(self.qkv_buf.wgpu_buffer().raw());
        out.push(self.q_rot_buf.wgpu_buffer().raw());
        out.push(self.attn_raw_buf.wgpu_buffer().raw());
        if let Some(ref b) = self.attn_merged_buf {
            out.push(b.wgpu_buffer().raw());
        }
        out.push(self.proj_buf.wgpu_buffer().raw());
        out.push(self.mlp_buf.wgpu_buffer().raw());
        if let Some(ref b) = self.logits_buf {
            out.push(b.wgpu_buffer().raw());
        }
        if let Some(ref b) = self.argmax_buf {
            out.push(b.wgpu_buffer().raw());
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_quant_matmul(
    dev: &MetalDevice,
    scheme: QuantScheme,
    a: &MetalBuffer<F16>,
    q: &MetalBuffer<u32>,
    sb: &MetalBuffer<u32>,
    out: &MetalBuffer<F16>,
    m: usize,
    n: usize,
    k: usize,
) -> Result<(), HephaestusError> {
    match scheme {
        QuantScheme::Q4Group64 => {
            MetalQuantizedMatmulOps::default().q4_matmul_into(dev, a, q, sb, out, m, n, k)
        }
        QuantScheme::Q8Group64 => {
            MetalQuantizedMatmulOps::default().q8_matmul_into(dev, a, q, sb, out, m, n, k)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_quant_gate_up_swiglu(
    dev: &MetalDevice,
    scheme: QuantScheme,
    a: &MetalBuffer<F16>,
    gate_q: &MetalBuffer<u32>,
    gate_sb: &MetalBuffer<u32>,
    up_q: &MetalBuffer<u32>,
    up_sb: &MetalBuffer<u32>,
    out: &MetalBuffer<F16>,
    m: usize,
    n: usize,
    k: usize,
) -> Result<(), HephaestusError> {
    match scheme {
        QuantScheme::Q4Group64 => MetalQuantizedMatmulOps::default()
            .q4_gate_up_swiglu_into(dev, a, gate_q, gate_sb, up_q, up_sb, out, m, n, k),
        QuantScheme::Q8Group64 => MetalQuantizedMatmulOps::default()
            .q8_gate_up_swiglu_into(dev, a, gate_q, gate_sb, up_q, up_sb, out, m, n, k),
    }
}

impl Q4FusedMetalLm {
    /// Return the affine group-64 quantization scheme (`Q4Group64` or `Q8Group64`).
    #[must_use]
    pub const fn scheme(&self) -> QuantScheme {
        self.scheme
    }

    /// Return static weight packing and compression statistics for this model.
    #[must_use]
    pub const fn weight_stats(&self) -> Q4WeightStats {
        self.weight_stats
    }

    /// Release any cached KV/scratch workspace buffers held by this model and
    /// selectively evict their entries from the Metal bind-group cache.
    pub fn clear_workspace(&self) {
        if let Ok(mut guard) = self.workspace.lock() {
            *guard = None;
        }
    }

    /// Quantize a merged (non-LoRA) [`CausalLm`] into a pre-packed fused
    /// `Q4Group64` Metal model (using `Q4Group64` for all linear layers and `lm_head`).
    ///
    /// # Errors
    ///
    /// Returns an error if LoRA adapters are still active, model dimensions are
    /// incompatible with `Q4Group64` (`k % 64 != 0` or `attention_bias`),
    /// Metal `ShaderF16` is unavailable, or quantization/upload fails.
    pub fn from_causal_lm<T, B>(model: &CausalLm<T, B>) -> Result<Self, String>
    where
        T: Float + FloatElement + NumericElement + coeus_cpu::RealScalar,
        B: coeus_ops::BackendOps<T> + Default,
    {
        Self::from_causal_lm_with_scheme(model, QuantScheme::Q4Group64, false)
    }

    /// Quantize a merged (non-LoRA) [`CausalLm`] into a pre-packed fused
    /// `Q4Group64` Metal model, optionally keeping `lm_head` in `F16` (reusing
    /// `embed_tokens` directly with zero extra GPU memory when weights are tied)
    /// for higher logit fidelity on narrow token-margin tasks.
    ///
    /// # Errors
    ///
    /// Returns an error if LoRA adapters are still active, model dimensions are
    /// incompatible with `Q4Group64` (`k % 64 != 0` or `attention_bias`),
    /// Metal `ShaderF16` is unavailable, or quantization/upload fails.
    pub fn from_causal_lm_with_options<T, B>(
        model: &CausalLm<T, B>,
        keep_lm_head_f16: bool,
    ) -> Result<Self, String>
    where
        T: Float + FloatElement + NumericElement + coeus_cpu::RealScalar,
        B: coeus_ops::BackendOps<T> + Default,
    {
        Self::from_causal_lm_with_scheme(model, QuantScheme::Q4Group64, keep_lm_head_f16)
    }

    /// Quantize a merged (non-LoRA) [`CausalLm`] into a pre-packed fused
    /// `Q4Group64` or `Q8Group64` Metal model, optionally keeping `lm_head` in
    /// `F16`.
    ///
    /// # Errors
    ///
    /// Returns an error if LoRA adapters are still active, model dimensions are
    /// incompatible with `scheme` (`k % 64 != 0` or `attention_bias`),
    /// Metal `ShaderF16` is unavailable, or quantization/upload fails.
    pub fn from_causal_lm_with_scheme<T, B>(
        model: &CausalLm<T, B>,
        scheme: QuantScheme,
        keep_lm_head_f16: bool,
    ) -> Result<Self, String>
    where
        T: Float + FloatElement + NumericElement + coeus_cpu::RealScalar,
        B: coeus_ops::BackendOps<T> + Default,
    {
        if model.lora_active {
            return Err(format!(
                "merge LoRA adapters with `merge_adapters()` before quantizing to {}",
                scheme.label()
            ));
        }
        validate_q4_config(&model.config, scheme)?;

        let cfg = &model.config;
        let d = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let qkv_dim = q_dim + 2 * kv_dim;
        let inter = cfg.intermediate_size;
        let vocab = cfg.vocab_size;

        let to_f32_vec = |t: &coeus_tensor::Tensor<T, B>| -> Result<Vec<f32>, String> {
            let host = t.to_vec().map_err(|e| e.to_string())?;
            Ok(host
                .into_iter()
                .map(|v| <T as NumericElement>::to_f64(v) as f32)
                .collect())
        };
        let extract_linear = |lin: &MaybeLoraLinear<T, B>| -> Result<Vec<f32>, String> {
            match lin {
                MaybeLoraLinear::Base(b) => to_f32_vec(&b.weight.tensor),
                MaybeLoraLinear::Lora(_) => Err("unmerged LoRA projection in CausalLm".to_owned()),
            }
        };

        let embed_f32 = to_f32_vec(&model.embed_tokens.weight.tensor)?;
        let final_norm_f32 = to_f32_vec(&model.norm.weight.tensor)?;
        let separate_lm_head_f32 = match model.lm_head {
            Some(ref head) => Some(to_f32_vec(&head.weight.tensor)?),
            None => None,
        };

        let ones_head = vec![1.0_f32; cfg.head_dim];
        let mut raw_layers = Vec::with_capacity(model.layers.len());
        for layer in &model.layers {
            let q = to_f32_vec(&layer.self_attn.q_proj.weight.tensor)?;
            let k = to_f32_vec(&layer.self_attn.k_proj.weight.tensor)?;
            let v = to_f32_vec(&layer.self_attn.v_proj.weight.tensor)?;
            let mut qkv = Vec::with_capacity(qkv_dim * d);
            qkv.extend_from_slice(&q);
            qkv.extend_from_slice(&k);
            qkv.extend_from_slice(&v);

            let q_norm = match layer.self_attn.q_norm {
                Some(ref n) => to_f32_vec(&n.weight.tensor)?,
                None => ones_head.clone(),
            };
            let k_norm = match layer.self_attn.k_norm {
                Some(ref n) => to_f32_vec(&n.weight.tensor)?,
                None => ones_head.clone(),
            };
            raw_layers.push(HostLayerRaw {
                in_norm: to_f32_vec(&layer.input_layernorm.weight.tensor)?,
                post_norm: to_f32_vec(&layer.post_attention_layernorm.weight.tensor)?,
                q_norm,
                k_norm,
                qkv,
                o: to_f32_vec(&layer.self_attn.o_proj.weight.tensor)?,
                gate: extract_linear(&layer.mlp.gate_proj)?,
                up: extract_linear(&layer.mlp.up_proj)?,
                down: extract_linear(&layer.mlp.down_proj)?,
            });
        }

        Self::upload_from_host(
            cfg.clone(),
            scheme,
            &embed_f32,
            &final_norm_f32,
            separate_lm_head_f32.as_deref(),
            keep_lm_head_f16,
            raw_layers,
            vocab,
            qkv_dim,
            q_dim,
            d,
            inter,
        )
    }

    /// Load a HuggingFace `safetensors` directory (single or sharded, `BF16` /
    /// `F16` / `F32`) directly into a fused `Q4Group64` Metal model, optionally
    /// merging a LoRA/DoRA adapter before quantization.
    ///
    /// # Errors
    ///
    /// Returns an error if config/weights/adapter cannot be loaded, dimensions
    /// are incompatible with `Q4Group64`, or Metal upload fails.
    pub fn from_safetensors_dir(dir: &Path, adapter: Option<&Path>) -> Result<Self, String> {
        Self::from_safetensors_dir_with_scheme(dir, adapter, QuantScheme::Q4Group64, false)
    }

    /// Load a HuggingFace `safetensors` directory directly into a fused
    /// `Q4Group64` Metal model with explicit control over `keep_lm_head_f16`.
    ///
    /// # Errors
    ///
    /// Returns an error if config/weights/adapter cannot be loaded, dimensions
    /// are incompatible with `Q4Group64`, or Metal upload fails.
    pub fn from_safetensors_dir_with_options(
        dir: &Path,
        adapter: Option<&Path>,
        keep_lm_head_f16: bool,
    ) -> Result<Self, String> {
        Self::from_safetensors_dir_with_scheme(
            dir,
            adapter,
            QuantScheme::Q4Group64,
            keep_lm_head_f16,
        )
    }

    /// Load a HuggingFace `safetensors` directory directly into a fused
    /// `Q4Group64` or `Q8Group64` Metal model with explicit control over
    /// `scheme` and `keep_lm_head_f16`.
    ///
    /// # Errors
    ///
    /// Returns an error if config/weights/adapter cannot be loaded, dimensions
    /// are incompatible with `scheme`, or Metal upload fails.
    pub fn from_safetensors_dir_with_scheme(
        dir: &Path,
        adapter: Option<&Path>,
        scheme: QuantScheme,
        keep_lm_head_f16: bool,
    ) -> Result<Self, String> {
        if let Some(ad_path) = adapter {
            let mut f32_model =
                CausalLm::<f32, MoiraiBackend>::from_safetensors_dir_inference(dir)?;
            f32_model.load_adapter_safetensors_with_grad(ad_path, false)?;
            f32_model.merge_adapters().map_err(|e| e.to_string())?;
            return Self::from_causal_lm_with_scheme(&f32_model, scheme, keep_lm_head_f16);
        }

        let cfg =
            CausalLmConfig::from_hf_json(&dir.join("config.json")).map_err(|e| e.to_string())?;
        validate_q4_config(&cfg, scheme)?;

        let mut state: StateDict<f32, MoiraiBackend> =
            load_safetensors_sharded(dir, StateLimits::large_model()).map_err(|e| e.to_string())?;

        let d = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let qkv_dim = q_dim + 2 * kv_dim;
        let inter = cfg.intermediate_size;
        let vocab = cfg.vocab_size;

        let take_vec = |st: &mut StateDict<f32, MoiraiBackend>,
                        key: &str,
                        expected: &[usize]|
         -> Result<Vec<f32>, String> {
            let t = st
                .tensors
                .remove(key)
                .ok_or_else(|| format!("missing required weight tensor '{key}'"))?;
            if t.shape() != expected {
                return Err(format!(
                    "weight '{key}' shape {:?} does not match expected {expected:?}",
                    t.shape()
                ));
            }
            t.to_vec().map_err(|e| e.to_string())
        };

        let embed_f32 = take_vec(&mut state, "model.embed_tokens.weight", &[vocab, d])?;
        let final_norm_f32 = take_vec(&mut state, "model.norm.weight", &[d])?;
        let separate_lm_head_f32 = if cfg.tie_word_embeddings {
            None
        } else {
            Some(take_vec(&mut state, "lm_head.weight", &[vocab, d])?)
        };

        let ones_head = vec![1.0_f32; cfg.head_dim];
        let mut raw_layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{i}");
            let in_norm = take_vec(&mut state, &format!("{p}.input_layernorm.weight"), &[d])?;
            let post_norm = take_vec(
                &mut state,
                &format!("{p}.post_attention_layernorm.weight"),
                &[d],
            )?;
            let q = take_vec(
                &mut state,
                &format!("{p}.self_attn.q_proj.weight"),
                &[q_dim, d],
            )?;
            let k = take_vec(
                &mut state,
                &format!("{p}.self_attn.k_proj.weight"),
                &[kv_dim, d],
            )?;
            let v = take_vec(
                &mut state,
                &format!("{p}.self_attn.v_proj.weight"),
                &[kv_dim, d],
            )?;
            let mut qkv = Vec::with_capacity(qkv_dim * d);
            qkv.extend_from_slice(&q);
            qkv.extend_from_slice(&k);
            qkv.extend_from_slice(&v);
            let o = take_vec(
                &mut state,
                &format!("{p}.self_attn.o_proj.weight"),
                &[d, q_dim],
            )?;
            let (q_norm, k_norm) = if cfg.qk_norm {
                (
                    take_vec(
                        &mut state,
                        &format!("{p}.self_attn.q_norm.weight"),
                        &[cfg.head_dim],
                    )?,
                    take_vec(
                        &mut state,
                        &format!("{p}.self_attn.k_norm.weight"),
                        &[cfg.head_dim],
                    )?,
                )
            } else {
                (ones_head.clone(), ones_head.clone())
            };
            let gate = take_vec(
                &mut state,
                &format!("{p}.mlp.gate_proj.weight"),
                &[inter, d],
            )?;
            let up = take_vec(&mut state, &format!("{p}.mlp.up_proj.weight"), &[inter, d])?;
            let down = take_vec(
                &mut state,
                &format!("{p}.mlp.down_proj.weight"),
                &[d, inter],
            )?;
            raw_layers.push(HostLayerRaw {
                in_norm,
                post_norm,
                q_norm,
                k_norm,
                qkv,
                o,
                gate,
                up,
                down,
            });
        }

        // Drop remaining state tensors before allocating GPU copies.
        drop(state);

        Self::upload_from_host(
            cfg,
            scheme,
            &embed_f32,
            &final_norm_f32,
            separate_lm_head_f32.as_deref(),
            keep_lm_head_f16,
            raw_layers,
            vocab,
            qkv_dim,
            q_dim,
            d,
            inter,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_from_host(
        cfg: CausalLmConfig,
        scheme: QuantScheme,
        embed_f32: &[f32],
        final_norm_f32: &[f32],
        separate_lm_head_f32: Option<&[f32]>,
        keep_lm_head_f16: bool,
        raw_layers: Vec<HostLayerRaw>,
        vocab: usize,
        qkv_dim: usize,
        q_dim: usize,
        d: usize,
        inter: usize,
    ) -> Result<Self, String> {
        let device = metal_device().map_err(|e| format!("failed to acquire Metal device: {e}"))?;
        let lm_head_src = separate_lm_head_f32.unwrap_or(embed_f32);
        let lm_quant_input = (!keep_lm_head_f16).then_some(lm_head_src);
        let (quantized_layers, lm_head_quant) = quantize_all_parallel(
            raw_layers,
            lm_quant_input,
            vocab,
            qkv_dim,
            q_dim,
            d,
            inter,
            scheme,
        )?;

        let rope = RotaryEmbedding::<f32, MoiraiBackend>::with_scaling(
            cfg.max_position_embeddings,
            cfg.head_dim,
            cfg.rope_theta,
            cfg.rope_scaling,
        )
        .map_err(|e| e.to_string())?;
        let cos_half_f16 = to_f16_vec(rope.cos_half.as_slice());
        let sin_half_f16 = to_f16_vec(rope.sin_half.as_slice());
        let embed_f16 = to_f16_vec(embed_f32);
        let final_norm_f16 = to_f16_vec(final_norm_f32);

        let embed_tokens = device.upload(&embed_f16).map_err(|e| e.to_string())?;
        let final_norm = device.upload(&final_norm_f16).map_err(|e| e.to_string())?;
        let cos_half = device.upload(&cos_half_f16).map_err(|e| e.to_string())?;
        let sin_half = device.upload(&sin_half_f16).map_err(|e| e.to_string())?;

        let mut linear_weight_count: u64 = 0;
        let mut linear_q4_bytes: u64 = 0;
        let mut non_linear_f16_bytes: u64 = ((embed_f16.len()
            + final_norm_f16.len()
            + cos_half_f16.len()
            + sin_half_f16.len())
            * 2) as u64;

        let lm_head = if let Some(q) = lm_head_quant {
            linear_weight_count += (vocab as u64) * (d as u64);
            linear_q4_bytes += ((q.q_weights.len() + q.scales_biases.len()) * 4) as u64;
            LmHeadStorage::Quantized {
                q: device.upload(&q.q_weights).map_err(|e| e.to_string())?,
                sb: device.upload(&q.scales_biases).map_err(|e| e.to_string())?,
            }
        } else if cfg.tie_word_embeddings {
            LmHeadStorage::F16Tied
        } else {
            let head_f16 = to_f16_vec(lm_head_src);
            non_linear_f16_bytes += (head_f16.len() * 2) as u64;
            LmHeadStorage::F16Separate(device.upload(&head_f16).map_err(|e| e.to_string())?)
        };

        let mut layers = Vec::with_capacity(quantized_layers.len());
        for ql in quantized_layers {
            linear_weight_count += (qkv_dim * d + d * q_dim + 2 * inter * d + d * inter) as u64;
            linear_q4_bytes += ((ql.qkv.q_weights.len()
                + ql.qkv.scales_biases.len()
                + ql.o.q_weights.len()
                + ql.o.scales_biases.len()
                + ql.gate.q_weights.len()
                + ql.gate.scales_biases.len()
                + ql.up.q_weights.len()
                + ql.up.scales_biases.len()
                + ql.down.q_weights.len()
                + ql.down.scales_biases.len())
                * 4) as u64;
            non_linear_f16_bytes +=
                ((ql.in_norm.len() + ql.post_norm.len() + ql.q_norm.len() + ql.k_norm.len()) * 2)
                    as u64;

            layers.push(Q4Layer {
                in_norm: device.upload(&ql.in_norm).map_err(|e| e.to_string())?,
                post_norm: device.upload(&ql.post_norm).map_err(|e| e.to_string())?,
                q_norm: device.upload(&ql.q_norm).map_err(|e| e.to_string())?,
                k_norm: device.upload(&ql.k_norm).map_err(|e| e.to_string())?,
                qkv_q: device
                    .upload(&ql.qkv.q_weights)
                    .map_err(|e| e.to_string())?,
                qkv_sb: device
                    .upload(&ql.qkv.scales_biases)
                    .map_err(|e| e.to_string())?,
                o_q: device.upload(&ql.o.q_weights).map_err(|e| e.to_string())?,
                o_sb: device
                    .upload(&ql.o.scales_biases)
                    .map_err(|e| e.to_string())?,
                gate_q: device
                    .upload(&ql.gate.q_weights)
                    .map_err(|e| e.to_string())?,
                gate_sb: device
                    .upload(&ql.gate.scales_biases)
                    .map_err(|e| e.to_string())?,
                up_q: device.upload(&ql.up.q_weights).map_err(|e| e.to_string())?,
                up_sb: device
                    .upload(&ql.up.scales_biases)
                    .map_err(|e| e.to_string())?,
                down_q: device
                    .upload(&ql.down.q_weights)
                    .map_err(|e| e.to_string())?,
                down_sb: device
                    .upload(&ql.down.scales_biases)
                    .map_err(|e| e.to_string())?,
            });
        }

        let linear_f16_bytes = linear_weight_count * 2;
        let weight_stats = Q4WeightStats {
            linear_weight_count,
            linear_f16_bytes,
            linear_q4_bytes,
            non_linear_f16_bytes,
            total_device_bytes: linear_q4_bytes + non_linear_f16_bytes,
            bits_per_linear_weight: if linear_weight_count > 0 {
                (linear_q4_bytes as f64) * 8.0 / (linear_weight_count as f64)
            } else {
                0.0
            },
            linear_compression_ratio: if linear_q4_bytes > 0 {
                (linear_f16_bytes as f64) / (linear_q4_bytes as f64)
            } else {
                0.0
            },
        };

        Ok(Self {
            config: cfg,
            scheme,
            device,
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            cos_half,
            sin_half,
            weight_stats,
            workspace: Mutex::new(None),
        })
    }

    fn ensure_workspace<'a>(
        &self,
        slot: &'a mut Option<Q4Workspace>,
        batch: usize,
        required_kv_len: usize,
    ) -> Result<&'a mut Q4Workspace, String> {
        let needs_alloc = match slot.as_ref() {
            Some(ws) => ws.batch != batch || ws.kv_stride < required_kv_len,
            None => true,
        };
        if needs_alloc {
            // Drop old workspace first so freed buffers return to pool / evict cleanly.
            *slot = None;
            let kv_stride = next_kv_stride(required_kv_len, self.config.max_position_embeddings);
            let n_kv = self.config.num_key_value_heads;
            let d_head = self.config.head_dim;
            let d = self.config.hidden_size;
            let vocab = self.config.vocab_size;
            let kv_elems = batch * n_kv * kv_stride * d_head;
            let mut k_caches = Vec::with_capacity(self.layers.len());
            let mut v_caches = Vec::with_capacity(self.layers.len());
            for _ in 0..self.layers.len() {
                k_caches.push(
                    self.device
                        .alloc_uninitialized::<F16>(kv_elems)
                        .map_err(|e| format!("Q4 KV cache K alloc({kv_elems}): {e}"))?,
                );
                v_caches.push(
                    self.device
                        .alloc_uninitialized::<F16>(kv_elems)
                        .map_err(|e| format!("Q4 KV cache V alloc({kv_elems}): {e}"))?,
                );
            }
            let last_normed_buf = self
                .device
                .alloc_uninitialized::<F16>(batch * d)
                .map_err(|e| format!("Q4 last_normed alloc: {e}"))?;
            let last_logits_buf = self
                .device
                .alloc_uninitialized::<F16>(batch * vocab)
                .map_err(|e| format!("Q4 last_logits alloc: {e}"))?;
            let last_argmax_buf = self
                .device
                .alloc_uninitialized::<u32>(batch)
                .map_err(|e| format!("Q4 last_argmax alloc: {e}"))?;
            *slot = Some(Q4Workspace {
                device: self.device,
                batch,
                kv_stride,
                k_caches,
                v_caches,
                scratch_by_seq: std::array::from_fn(|_| None),
                last_normed_buf,
                last_logits_buf,
                last_argmax_buf,
            });
        }
        slot.as_mut()
            .ok_or_else(|| "Q4 workspace initialization invariant violated".to_owned())
    }

    /// Execute one fused forward chunk `[batch, seq_len]` (`1 <= seq_len <= 8`)
    /// inside a single Metal command buffer (`device.with_batch`) with zero
    /// per-step allocations once the workspace slot for `seq_len` is initialized.
    #[allow(clippy::too_many_arguments)]
    fn forward_chunk(
        &self,
        ws: &mut Q4Workspace,
        tokens: &[u32],
        seq_len: usize,
        pos_offset: usize,
        kv_write_offset: usize,
        kv_len_after: usize,
        mode: LogitMode,
    ) -> Result<StepOutput, String> {
        let batch = ws.batch;
        let m = batch * seq_len;
        if tokens.len() != m {
            return Err(format!(
                "Q4 forward_chunk token length mismatch: expected {m}, got {}",
                tokens.len()
            ));
        }
        if seq_len == 0 || seq_len > FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q {
            return Err(format!(
                "Q4 forward_chunk seq_len ({seq_len}) must be in 1..={FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q}"
            ));
        }
        let d = self.config.hidden_size;
        let n_q = self.config.num_attention_heads;
        let n_kv = self.config.num_key_value_heads;
        let d_head = self.config.head_dim;
        let q_dim = n_q * d_head;
        let kv_dim = n_kv * d_head;
        let qkv_dim = q_dim + 2 * kv_dim;
        let inter = self.config.intermediate_size;
        let vocab = self.config.vocab_size;
        let eps = self.config.rms_norm_eps as f32;
        let scale = 1.0_f32 / (d_head as f32).sqrt();
        let kv_stride = ws.kv_stride;
        let need_full_logits = matches!(mode, LogitMode::AllTokensGreedy);

        let scratch = match ws.scratch_by_seq[seq_len] {
            Some(ref mut s) => {
                if need_full_logits {
                    s.ensure_full_logits(self.device, m, vocab)?;
                }
                s
            }
            ref mut slot => {
                *slot = Some(Q4StepScratch::allocate(
                    self.device,
                    batch,
                    seq_len,
                    d,
                    qkv_dim,
                    q_dim,
                    inter,
                    vocab,
                    need_full_logits,
                )?);
                slot.as_mut()
                    .ok_or_else(|| "Q4 step scratch allocation invariant violated".to_owned())?
            }
        };

        // Overwrite persistent token-ID buffer in-place (zero allocation, stable buffer_id).
        self.device
            .write_buffer(&scratch.token_ids, tokens)
            .map_err(|e| e.to_string())?;

        // Precompute lightweight host layout metadata (no GPU allocations).
        let transpose_layouts = if seq_len > 1 {
            let src = LetoLayout::try_new(
                [batch, seq_len, n_q, d_head],
                [
                    (n_q * seq_len * d_head) as isize,
                    d_head as isize,
                    (seq_len * d_head) as isize,
                    1,
                ],
                0,
            )
            .map_err(|e| e.to_string())?;
            let dst = LetoLayout::c_contiguous([batch, seq_len, n_q, d_head])
                .map_err(|e| e.to_string())?;
            Some((src, dst))
        } else {
            None
        };

        let last_row_layouts = if seq_len > 1 && matches!(mode, LogitMode::LastTokenOnly { .. }) {
            let src =
                LetoLayout::try_new([batch, d], [(seq_len * d) as isize, 1], (seq_len - 1) * d)
                    .map_err(|e| e.to_string())?;
            let dst = LetoLayout::c_contiguous([batch, d]).map_err(|e| e.to_string())?;
            Some((src, dst))
        } else {
            None
        };

        let last_logits_layout =
            LetoLayout::c_contiguous([batch, vocab]).map_err(|e| e.to_string())?;
        let last_argmax_layout = LetoLayout::c_contiguous([batch, 1]).map_err(|e| e.to_string())?;
        let all_logits_layout = LetoLayout::c_contiguous([m, vocab]).map_err(|e| e.to_string())?;
        let all_argmax_layout = LetoLayout::c_contiguous([m, 1]).map_err(|e| e.to_string())?;
        let head_in_batch_layout =
            LetoLayout::c_contiguous([batch, d]).map_err(|e| e.to_string())?;
        let head_in_all_layout = LetoLayout::c_contiguous([m, d]).map_err(|e| e.to_string())?;
        let head_w_t_layout =
            LetoLayout::try_new([d, vocab], [1, d as isize], 0).map_err(|e| e.to_string())?;

        let k_caches = &ws.k_caches;
        let v_caches = &ws.v_caches;
        let last_normed_buf = &ws.last_normed_buf;
        let last_logits_buf = &ws.last_logits_buf;
        let last_argmax_buf = &ws.last_argmax_buf;

        self.device
            .with_batch(|dev| {
                // 1. Token embedding gather -> h_buf [m, d]
                MetalEmbeddingOps::default().gather_into_unchecked(
                    dev,
                    &self.embed_tokens,
                    vocab,
                    d,
                    &scratch.token_ids,
                    &scratch.h_buf,
                )?;
                // 2. First layer input RMSNorm
                MetalRmsNormOps::default().rms_norm_into(
                    dev,
                    &scratch.h_buf,
                    &self.layers[0].in_norm,
                    &scratch.normed_buf,
                    m,
                    d,
                    eps,
                )?;

                // 3. All decoder layers (fused QKV Q4/Q8 + QK-Norm/RoPE/KV-write +
                //    Flash-Decode + O-proj Q4/Q8 + fused Residual+RMSNorm +
                //    fused Gate+Up SwiGLU Q4/Q8 + Down-proj Q4/Q8 + fused Residual+NextNorm).
                for (li, layer) in self.layers.iter().enumerate() {
                    dispatch_quant_matmul(
                        dev,
                        self.scheme,
                        &scratch.normed_buf,
                        &layer.qkv_q,
                        &layer.qkv_sb,
                        &scratch.qkv_buf,
                        m,
                        qkv_dim,
                        d,
                    )?;
                    MetalRotaryEmbeddingOps::default().qk_norm_rope_kv_write_into(
                        dev,
                        &scratch.qkv_buf,
                        &layer.q_norm,
                        &layer.k_norm,
                        &self.cos_half,
                        &self.sin_half,
                        &scratch.q_rot_buf,
                        &k_caches[li],
                        &v_caches[li],
                        QkNormRopeKvWriteConfig {
                            batch,
                            seq_len,
                            n_q,
                            n_kv,
                            d_head,
                            pos_offset,
                            kv_stride,
                            kv_write_offset,
                            eps,
                            apply_qk_norm: self.config.qk_norm,
                        },
                    )?;
                    let fd_cfg = FlashDecodeConfig {
                        batch,
                        n_q,
                        n_kv,
                        d_head,
                        kv_stride,
                        kv_len: kv_len_after,
                        scale,
                        window_size: self.config.sliding_window,
                        num_sink_tokens: self.config.num_sink_tokens,
                    };
                    if seq_len == 1 {
                        MetalFlashAttentionDecodeOps::default().flash_decode_into(
                            dev,
                            &scratch.q_rot_buf,
                            &k_caches[li],
                            &v_caches[li],
                            &scratch.attn_raw_buf,
                            fd_cfg,
                        )?;
                    } else {
                        MetalFlashAttentionDecodeOps::default().flash_decode_multi_query_into(
                            dev,
                            &scratch.q_rot_buf,
                            &k_caches[li],
                            &v_caches[li],
                            &scratch.attn_raw_buf,
                            fd_cfg,
                            seq_len,
                        )?;
                        if let (Some((ref src_l, ref dst_l)), Some(ref merged)) =
                            (&transpose_layouts, &scratch.attn_merged_buf)
                        {
                            MetalElementwiseOps::default().copy_strided_into::<4>(
                                dev,
                                StridedView::new(&scratch.attn_raw_buf, src_l),
                                StridedView::new(merged, dst_l),
                            )?;
                        }
                    }
                    let attn_for_o = match (&scratch.attn_merged_buf, seq_len > 1) {
                        (Some(ref merged), true) => merged,
                        _ => &scratch.attn_raw_buf,
                    };
                    dispatch_quant_matmul(
                        dev,
                        self.scheme,
                        attn_for_o,
                        &layer.o_q,
                        &layer.o_sb,
                        &scratch.proj_buf,
                        m,
                        d,
                        q_dim,
                    )?;
                    MetalRmsNormOps::default().rms_norm_residual_into(
                        dev,
                        &scratch.h_buf,
                        &scratch.proj_buf,
                        &layer.post_norm,
                        &scratch.h_buf,
                        &scratch.normed_buf,
                        m,
                        d,
                        eps,
                    )?;
                    dispatch_quant_gate_up_swiglu(
                        dev,
                        self.scheme,
                        &scratch.normed_buf,
                        &layer.gate_q,
                        &layer.gate_sb,
                        &layer.up_q,
                        &layer.up_sb,
                        &scratch.mlp_buf,
                        m,
                        inter,
                        d,
                    )?;
                    dispatch_quant_matmul(
                        dev,
                        self.scheme,
                        &scratch.mlp_buf,
                        &layer.down_q,
                        &layer.down_sb,
                        &scratch.proj_buf,
                        m,
                        d,
                        inter,
                    )?;
                    let next_norm = if li + 1 < self.layers.len() {
                        &self.layers[li + 1].in_norm
                    } else {
                        &self.final_norm
                    };
                    MetalRmsNormOps::default().rms_norm_residual_into(
                        dev,
                        &scratch.h_buf,
                        &scratch.proj_buf,
                        next_norm,
                        &scratch.h_buf,
                        &scratch.normed_buf,
                        m,
                        d,
                        eps,
                    )?;
                }

                // 4. Optional LM head + on-device greedy argmax
                match mode {
                    LogitMode::None => {}
                    LogitMode::LastTokenOnly { greedy } => {
                        let head_in = if let Some((ref src_l, ref dst_l)) = last_row_layouts {
                            MetalElementwiseOps::default().copy_strided_into::<2>(
                                dev,
                                StridedView::new(&scratch.normed_buf, src_l),
                                StridedView::new(last_normed_buf, dst_l),
                            )?;
                            last_normed_buf
                        } else {
                            &scratch.normed_buf
                        };
                        match &self.lm_head {
                            LmHeadStorage::Quantized { q, sb } => {
                                dispatch_quant_matmul(
                                    dev,
                                    self.scheme,
                                    head_in,
                                    q,
                                    sb,
                                    last_logits_buf,
                                    batch,
                                    vocab,
                                    d,
                                )?;
                            }
                            LmHeadStorage::F16Tied => {
                                MetalDenseProductOps::default().matmul_into(
                                    dev,
                                    StridedView::new(head_in, &head_in_batch_layout),
                                    StridedView::new(&self.embed_tokens, &head_w_t_layout),
                                    StridedView::new(last_logits_buf, &last_logits_layout),
                                )?;
                            }
                            LmHeadStorage::F16Separate(ref head_w) => {
                                MetalDenseProductOps::default().matmul_into(
                                    dev,
                                    StridedView::new(head_in, &head_in_batch_layout),
                                    StridedView::new(head_w, &head_w_t_layout),
                                    StridedView::new(last_logits_buf, &last_logits_layout),
                                )?;
                            }
                        }
                        if greedy {
                            MetalArgReduceOps::default().argmax_axis_into(
                                dev,
                                StridedView::new(last_logits_buf, &last_logits_layout),
                                1,
                                StridedView::new(last_argmax_buf, &last_argmax_layout),
                            )?;
                        }
                    }
                    LogitMode::AllTokensGreedy => {
                        let lbuf = scratch.logits_buf.as_ref().ok_or_else(|| {
                            hephaestus_core_err("missing logits_buf for AllTokensGreedy")
                        })?;
                        let abuf = scratch.argmax_buf.as_ref().ok_or_else(|| {
                            hephaestus_core_err("missing argmax_buf for AllTokensGreedy")
                        })?;
                        match &self.lm_head {
                            LmHeadStorage::Quantized { q, sb } => {
                                dispatch_quant_matmul(
                                    dev,
                                    self.scheme,
                                    &scratch.normed_buf,
                                    q,
                                    sb,
                                    lbuf,
                                    m,
                                    vocab,
                                    d,
                                )?;
                            }
                            LmHeadStorage::F16Tied => {
                                MetalDenseProductOps::default().matmul_into(
                                    dev,
                                    StridedView::new(&scratch.normed_buf, &head_in_all_layout),
                                    StridedView::new(&self.embed_tokens, &head_w_t_layout),
                                    StridedView::new(lbuf, &all_logits_layout),
                                )?;
                            }
                            LmHeadStorage::F16Separate(ref head_w) => {
                                MetalDenseProductOps::default().matmul_into(
                                    dev,
                                    StridedView::new(&scratch.normed_buf, &head_in_all_layout),
                                    StridedView::new(head_w, &head_w_t_layout),
                                    StridedView::new(lbuf, &all_logits_layout),
                                )?;
                            }
                        }
                        MetalArgReduceOps::default().argmax_axis_into(
                            dev,
                            StridedView::new(lbuf, &all_logits_layout),
                            1,
                            StridedView::new(abuf, &all_argmax_layout),
                        )?;
                    }
                }
                Ok(())
            })
            .map_err(|e| e.to_string())?;

        match mode {
            LogitMode::None => Ok(StepOutput::None),
            LogitMode::LastTokenOnly { greedy: true } => {
                let mut out = vec![0_u32; batch];
                self.device
                    .download(&ws.last_argmax_buf, &mut out)
                    .map_err(|e| e.to_string())?;
                Ok(StepOutput::Argmax(out))
            }
            LogitMode::LastTokenOnly { greedy: false } => {
                let mut out = vec![F16::from_f32(0.0); batch * vocab];
                self.device
                    .download(&ws.last_logits_buf, &mut out)
                    .map_err(|e| e.to_string())?;
                Ok(StepOutput::Logits(out))
            }
            LogitMode::AllTokensGreedy => {
                let abuf = ws.scratch_by_seq[seq_len]
                    .as_ref()
                    .and_then(|s| s.argmax_buf.as_ref())
                    .ok_or_else(|| "missing argmax_buf after AllTokensGreedy".to_owned())?;
                let mut out = vec![0_u32; m];
                self.device
                    .download(abuf, &mut out)
                    .map_err(|e| e.to_string())?;
                Ok(StepOutput::Argmax(out))
            }
        }
    }

    fn validate_prompt_u32(&self, prompt_ids: &[usize]) -> Result<Vec<u32>, String> {
        if prompt_ids.is_empty() {
            return Err("prompt_ids must be non-empty".to_owned());
        }
        if prompt_ids.len() > self.config.max_position_embeddings {
            return Err(format!(
                "prompt length {} exceeds max_position_embeddings {}",
                prompt_ids.len(),
                self.config.max_position_embeddings
            ));
        }
        let vocab = self.config.vocab_size;
        prompt_ids
            .iter()
            .map(|&id| {
                if id >= vocab {
                    return Err(format!(
                        "prompt token id {id} out of range for vocab size {vocab}"
                    ));
                }
                u32::try_from(id).map_err(|_| format!("prompt token id {id} exceeds u32::MAX"))
            })
            .collect()
    }

    fn is_stop_token(&self, cfg: &GenerationConfig, tok: usize) -> bool {
        cfg.stop_token_ids.contains(&tok)
            || self.config.eos_token_id == Some(tok)
            || self.config.eos_token_ids.contains(&tok)
    }

    /// Run a single-stream (`batch = 1`) forward pass over `prompt_ids` and
    /// return the final-token `f32` logit vector of length `vocab_size`.
    ///
    /// Useful for verifying numerical parity against full-precision [`CausalLm`].
    ///
    /// # Errors
    ///
    /// Returns an error if `prompt_ids` is empty/out of range or Metal dispatch fails.
    pub fn forward_last_logits_f32(&self, prompt_ids: &[usize]) -> Result<Vec<f32>, String> {
        let prompt_u32 = self.validate_prompt_u32(prompt_ids)?;
        let mut ws_guard = self
            .workspace
            .lock()
            .map_err(|_| "Q4 workspace mutex poisoned".to_owned())?;
        let ws = self.ensure_workspace(&mut ws_guard, 1, prompt_u32.len())?;

        let mut pos = 0usize;
        let total = prompt_u32.len();
        let mut out_f16 = Vec::new();
        while pos < total {
            let chunk = (total - pos).min(FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q);
            let is_last = pos + chunk == total;
            let mode = if is_last {
                LogitMode::LastTokenOnly { greedy: false }
            } else {
                LogitMode::None
            };
            let res = self.forward_chunk(
                ws,
                &prompt_u32[pos..pos + chunk],
                chunk,
                pos,
                pos,
                pos + chunk,
                mode,
            )?;
            if let StepOutput::Logits(v) = res {
                out_f16 = v;
            }
            pos += chunk;
        }
        let mut out_f32 = vec![0.0_f32; out_f16.len()];
        F16::widen_slice(&out_f16, &mut out_f32);
        Ok(out_f32)
    }

    /// Generate tokens autoregressively (`batch = 1`) using fused `Q4Group64`
    /// Metal kernels, returning both generated tokens and packing/cache/pool
    /// telemetry.
    ///
    /// # Errors
    ///
    /// Returns an error on invalid prompt/config or Metal dispatch failure.
    pub fn generate_with_metrics(
        &self,
        prompt_ids: &[usize],
        cfg: &GenerationConfig,
    ) -> Result<Q4GenerationOutput, String> {
        let prompt_u32 = self.validate_prompt_u32(prompt_ids)?;
        validate_generation_config(cfg)?;
        if cfg.max_new_tokens == 0 {
            return Ok(Q4GenerationOutput {
                generation: GenerationOutput {
                    tokens: Vec::new(),
                    prefill_ms: 0.0,
                    decode_tokens: 0,
                    decode_ms: 0.0,
                    tok_per_sec: 0.0,
                },
                telemetry: self.empty_telemetry(),
            });
        }

        let max_total = prompt_u32
            .len()
            .saturating_add(cfg.max_new_tokens)
            .min(self.config.max_position_embeddings);
        let mut ws_guard = self
            .workspace
            .lock()
            .map_err(|_| "Q4 workspace mutex poisoned".to_owned())?;
        let ws = self.ensure_workspace(&mut ws_guard, 1, max_total)?;

        let use_gpu_greedy =
            cfg.temperature <= 1e-6 && (cfg.repetition_penalty - 1.0).abs() <= 1e-9;
        let vocab = self.config.vocab_size;
        let mut rng = SplitMix64(cfg.seed);
        let mut seen_tokens: HashSet<usize> = prompt_ids.iter().copied().collect();
        let mut logit_buf = if use_gpu_greedy {
            Vec::new()
        } else {
            vec![0.0_f32; vocab]
        };
        let mut candidates = Vec::new();
        let mut generated = Vec::with_capacity(cfg.max_new_tokens);

        let resolve = |out: StepOutput,
                       seen: &HashSet<usize>,
                       lbuf: &mut Vec<f32>,
                       rng: &mut SplitMix64,
                       cands: &mut Vec<(usize, f32)>|
         -> Result<usize, String> {
            match out {
                StepOutput::Argmax(ids) => Ok(ids[0] as usize),
                StepOutput::Logits(f16s) => {
                    if lbuf.len() != vocab {
                        lbuf.resize(vocab, 0.0);
                    }
                    F16::widen_slice(&f16s[..vocab], lbuf);
                    sample_next_token_f32(lbuf, seen, cfg, rng, cands)
                }
                StepOutput::None => Err("unexpected empty step output".to_owned()),
            }
        };

        // Prefill in chunks of up to 8 tokens using multi-query flash_decode.
        let prefill_start = Instant::now();
        let mut pos = 0usize;
        let mut first_out = StepOutput::None;
        while pos < prompt_u32.len() {
            let chunk = (prompt_u32.len() - pos).min(FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q);
            let is_last = pos + chunk == prompt_u32.len();
            let mode = if is_last {
                LogitMode::LastTokenOnly {
                    greedy: use_gpu_greedy,
                }
            } else {
                LogitMode::None
            };
            let res = self.forward_chunk(
                ws,
                &prompt_u32[pos..pos + chunk],
                chunk,
                pos,
                pos,
                pos + chunk,
                mode,
            )?;
            if is_last {
                first_out = res;
            }
            pos += chunk;
        }
        let mut next_tok = resolve(
            first_out,
            &seen_tokens,
            &mut logit_buf,
            &mut rng,
            &mut candidates,
        )?;
        let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1e3;

        if self.is_stop_token(cfg, next_tok) {
            return Ok(Q4GenerationOutput {
                generation: GenerationOutput {
                    tokens: generated,
                    prefill_ms,
                    decode_tokens: 0,
                    decode_ms: 0.0,
                    tok_per_sec: 0.0,
                },
                telemetry: self.empty_telemetry(),
            });
        }
        generated.push(next_tok);
        seen_tokens.insert(next_tok);

        // Incremental single-token decode loop (zero allocations, 1 batch/step).
        let (bg_before, sp_before) = snapshot_metal_stats();
        let mut bg_after_step1 = bg_before;
        let decode_start = Instant::now();
        let mut decode_tokens = 0usize;
        let mut decode_steps = 0usize;

        for (kv_pos, step_idx) in (prompt_u32.len()..).zip(1..cfg.max_new_tokens) {
            if kv_pos >= self.config.max_position_embeddings || kv_pos >= ws.kv_stride {
                break;
            }
            let tok_u32 = [next_tok as u32];
            let out = self.forward_chunk(
                ws,
                &tok_u32,
                1,
                kv_pos,
                kv_pos,
                kv_pos + 1,
                LogitMode::LastTokenOnly {
                    greedy: use_gpu_greedy,
                },
            )?;
            decode_steps += 1;
            if step_idx == 1 {
                bg_after_step1 = snapshot_metal_stats().0;
            }
            next_tok = resolve(out, &seen_tokens, &mut logit_buf, &mut rng, &mut candidates)?;
            decode_tokens += 1;
            if self.is_stop_token(cfg, next_tok) {
                break;
            }
            generated.push(next_tok);
            seen_tokens.insert(next_tok);
        }

        let decode_s = decode_start.elapsed().as_secs_f64();
        let (bg_after, sp_after) = snapshot_metal_stats();
        let decode_ms = decode_s * 1e3;
        let tok_per_sec = if decode_s > 0.0 {
            (decode_tokens as f64) / decode_s
        } else {
            0.0
        };
        let telemetry = self.build_telemetry(
            bg_before,
            if decode_steps >= 1 {
                bg_after_step1
            } else {
                bg_after
            },
            bg_after,
            sp_before,
            sp_after,
            decode_steps,
            decode_s,
        );

        Ok(Q4GenerationOutput {
            generation: GenerationOutput {
                tokens: generated,
                prefill_ms,
                decode_tokens,
                decode_ms,
                tok_per_sec,
            },
            telemetry,
        })
    }

    /// Lossless prompt-lookup speculative decoding on fused `Q4Group64` Metal.
    ///
    /// Drafts up to `min(spec_cfg.draft_tokens, 7)` tokens via n-gram prompt
    /// lookup and verifies `[current_tok, draft_0..draft_{k-1}]` in a single
    /// multi-query `Q4Group64` + `flash_decode_multi_query_into` forward pass,
    /// rolling back rejected KV positions in `O(1)` time with zero buffer copies.
    ///
    /// When `cfg.temperature <= 1e-6` and `cfg.repetition_penalty == 1.0`,
    /// output tokens are **strictly identical** to [`Self::generate_with_metrics`].
    ///
    /// # Errors
    ///
    /// Returns an error on invalid config/prompt or Metal dispatch failure.
    pub fn generate_speculative_with_metrics(
        &self,
        prompt_ids: &[usize],
        cfg: &GenerationConfig,
        spec_cfg: &SpeculativeConfig,
    ) -> Result<Q4SpeculativeOutput, String> {
        if spec_cfg.draft_tokens == 0 {
            return Err("speculative draft_tokens must be >= 1".to_owned());
        }
        let is_greedy = cfg.temperature <= 1e-6 && (cfg.repetition_penalty - 1.0).abs() <= 1e-9;
        if !is_greedy {
            // Fall back cleanly to exact single-stream sampling for non-greedy configs.
            let single = self.generate_with_metrics(prompt_ids, cfg)?;
            return Ok(Q4SpeculativeOutput {
                speculative: SpeculativeGenerationOutput {
                    generation: single.generation,
                    draft_proposed: 0,
                    draft_accepted: 0,
                    verify_steps: 0,
                    acceptance_rate: 0.0,
                },
                telemetry: single.telemetry,
            });
        }

        let prompt_u32 = self.validate_prompt_u32(prompt_ids)?;
        validate_generation_config(cfg)?;
        if cfg.max_new_tokens == 0 {
            return Ok(Q4SpeculativeOutput {
                speculative: SpeculativeGenerationOutput {
                    generation: GenerationOutput {
                        tokens: Vec::new(),
                        prefill_ms: 0.0,
                        decode_tokens: 0,
                        decode_ms: 0.0,
                        tok_per_sec: 0.0,
                    },
                    draft_proposed: 0,
                    draft_accepted: 0,
                    verify_steps: 0,
                    acceptance_rate: 0.0,
                },
                telemetry: self.empty_telemetry(),
            });
        }

        let max_draft = spec_cfg
            .draft_tokens
            .min(FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q - 1);
        let max_total = prompt_u32
            .len()
            .saturating_add(cfg.max_new_tokens)
            .saturating_add(max_draft)
            .min(self.config.max_position_embeddings);
        let mut ws_guard = self
            .workspace
            .lock()
            .map_err(|_| "Q4 workspace mutex poisoned".to_owned())?;
        let ws = self.ensure_workspace(&mut ws_guard, 1, max_total)?;

        let prefill_start = Instant::now();
        let mut pos = 0usize;
        let mut first_tok = 0usize;
        while pos < prompt_u32.len() {
            let chunk = (prompt_u32.len() - pos).min(FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q);
            let is_last = pos + chunk == prompt_u32.len();
            let mode = if is_last {
                LogitMode::LastTokenOnly { greedy: true }
            } else {
                LogitMode::None
            };
            let res = self.forward_chunk(
                ws,
                &prompt_u32[pos..pos + chunk],
                chunk,
                pos,
                pos,
                pos + chunk,
                mode,
            )?;
            if let StepOutput::Argmax(ids) = res {
                first_tok = ids[0] as usize;
            }
            pos += chunk;
        }
        let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1e3;

        let mut generated = Vec::with_capacity(cfg.max_new_tokens);
        if self.is_stop_token(cfg, first_tok) {
            return Ok(Q4SpeculativeOutput {
                speculative: SpeculativeGenerationOutput {
                    generation: GenerationOutput {
                        tokens: generated,
                        prefill_ms,
                        decode_tokens: 0,
                        decode_ms: 0.0,
                        tok_per_sec: 0.0,
                    },
                    draft_proposed: 0,
                    draft_accepted: 0,
                    verify_steps: 0,
                    acceptance_rate: 0.0,
                },
                telemetry: self.empty_telemetry(),
            });
        }
        generated.push(first_tok);
        let mut history: Vec<usize> = Vec::with_capacity(prompt_ids.len() + cfg.max_new_tokens);
        history.extend_from_slice(prompt_ids);
        history.push(first_tok);

        let (bg_before, sp_before) = snapshot_metal_stats();
        let mut bg_after_step1 = bg_before;
        let decode_start = Instant::now();
        let mut kv_pos = prompt_u32.len();
        let mut current_tok = first_tok;
        let mut decode_tokens = 0usize;
        let mut decode_steps = 0usize;
        let mut draft_proposed = 0usize;
        let mut draft_accepted = 0usize;
        let mut verify_steps = 0usize;
        let mut verify_buf = Vec::with_capacity(FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q);

        while generated.len() < cfg.max_new_tokens {
            let max_kv_room = self
                .config
                .max_position_embeddings
                .min(ws.kv_stride)
                .saturating_sub(kv_pos);
            if max_kv_room == 0 {
                break;
            }
            let remaining = cfg.max_new_tokens - generated.len();
            let allowed_draft = max_draft
                .min(remaining.saturating_sub(1))
                .min(max_kv_room.saturating_sub(1));
            let draft = if allowed_draft > 0 {
                prompt_lookup_draft(&history, spec_cfg.ngram_size, allowed_draft)
            } else {
                Vec::new()
            };

            if draft.is_empty() {
                let tok_u32 = [current_tok as u32];
                let out = self.forward_chunk(
                    ws,
                    &tok_u32,
                    1,
                    kv_pos,
                    kv_pos,
                    kv_pos + 1,
                    LogitMode::LastTokenOnly { greedy: true },
                )?;
                kv_pos += 1;
                decode_steps += 1;
                if decode_steps == 1 {
                    bg_after_step1 = snapshot_metal_stats().0;
                }
                let next_tok = match out {
                    StepOutput::Argmax(ids) => ids[0] as usize,
                    _ => return Err("unexpected non-argmax output in speculative step".to_owned()),
                };
                decode_tokens += 1;
                if self.is_stop_token(cfg, next_tok) {
                    break;
                }
                generated.push(next_tok);
                history.push(next_tok);
                current_tok = next_tok;
                continue;
            }

            let k = draft.len();
            let m = 1 + k;
            draft_proposed += k;
            verify_steps += 1;
            verify_buf.clear();
            verify_buf.push(current_tok as u32);
            for &d_tok in &draft {
                verify_buf.push(d_tok as u32);
            }

            let out = self.forward_chunk(
                ws,
                &verify_buf,
                m,
                kv_pos,
                kv_pos,
                kv_pos + m,
                LogitMode::AllTokensGreedy,
            )?;
            decode_steps += 1;
            if decode_steps == 1 {
                bg_after_step1 = snapshot_metal_stats().0;
            }
            let preds = match out {
                StepOutput::Argmax(ids) => ids,
                _ => return Err("unexpected non-argmax output in speculative verify".to_owned()),
            };

            let mut matched_all = true;
            let mut stopped = false;
            for (j, &d_tok) in draft.iter().enumerate() {
                let p_j = preds[j] as usize;
                decode_tokens += 1;
                if self.is_stop_token(cfg, p_j) {
                    // Reject remaining draft slots in O(1); halt cleanly without emitting EOS.
                    kv_pos += 1 + j;
                    stopped = true;
                    matched_all = false;
                    break;
                }
                generated.push(p_j);
                history.push(p_j);
                if p_j == d_tok {
                    draft_accepted += 1;
                    if generated.len() >= cfg.max_new_tokens {
                        kv_pos += 1 + j;
                        stopped = true;
                        matched_all = false;
                        break;
                    }
                } else {
                    // O(1) KV rollback: only `[current_tok, d_0..d_{j-1}]` (`1 + j` tokens) are valid.
                    kv_pos += 1 + j;
                    current_tok = p_j;
                    matched_all = false;
                    break;
                }
            }
            if stopped {
                break;
            }
            if matched_all {
                kv_pos += m;
                if generated.len() >= cfg.max_new_tokens {
                    break;
                }
                let bonus = preds[k] as usize;
                decode_tokens += 1;
                if self.is_stop_token(cfg, bonus) {
                    break;
                }
                generated.push(bonus);
                history.push(bonus);
                current_tok = bonus;
            }
        }

        let decode_s = decode_start.elapsed().as_secs_f64();
        let (bg_after, sp_after) = snapshot_metal_stats();
        let decode_ms = decode_s * 1e3;
        let tok_per_sec = if decode_s > 0.0 {
            (decode_tokens as f64) / decode_s
        } else {
            0.0
        };
        let acceptance_rate = if draft_proposed > 0 {
            (draft_accepted as f64) / (draft_proposed as f64)
        } else {
            0.0
        };
        let telemetry = self.build_telemetry(
            bg_before,
            if decode_steps >= 1 {
                bg_after_step1
            } else {
                bg_after
            },
            bg_after,
            sp_before,
            sp_after,
            decode_steps,
            decode_s,
        );

        Ok(Q4SpeculativeOutput {
            speculative: SpeculativeGenerationOutput {
                generation: GenerationOutput {
                    tokens: generated,
                    prefill_ms,
                    decode_tokens,
                    decode_ms,
                    tok_per_sec,
                },
                draft_proposed,
                draft_accepted,
                verify_steps,
                acceptance_rate,
            },
            telemetry,
        })
    }

    /// Generate `B` (`1 <= B <= 8`) equal-length prompts in lockstep, sharing
    /// every `Q4Group64` weight read across all `B` sequences in a single
    /// fused Metal command buffer per decode step.
    ///
    /// This amortizes memory bandwidth across the batch (`M = B` multi-column
    /// Q4 GEMV/SwiGLU + batched 8-simdgroup `flash_decode_into`), reaching
    /// `1,000-2,000 tok/s` aggregate throughput on Apple M4 Max at `0.6B` scale.
    ///
    /// # Errors
    ///
    /// Returns an error if `prompts.is_empty()`, `prompts.len() > 8`, prompts
    /// have unequal lengths, any token is out of range, or Metal dispatch fails.
    pub fn generate_batched_with_metrics(
        &self,
        prompts: &[&[usize]],
        cfg: &GenerationConfig,
    ) -> Result<Q4BatchedOutput, String> {
        let batch = prompts.len();
        if batch == 0 || batch > Q4_MAX_BATCH_SIZE {
            return Err(format!(
                "Q4 batched decode requires 1 <= batch <= {Q4_MAX_BATCH_SIZE}, got {batch}"
            ));
        }
        validate_generation_config(cfg)?;
        let prompt_len = prompts[0].len();
        if prompt_len == 0 {
            return Err("prompt_ids must be non-empty".to_owned());
        }
        for (b, p) in prompts.iter().enumerate() {
            if p.len() != prompt_len {
                return Err(format!(
                    "Q4 lockstep batched decode requires equal prompt lengths (prompt[0]={prompt_len}, prompt[{b}]={})",
                    p.len()
                ));
            }
        }
        let prompts_u32: Vec<Vec<u32>> = prompts
            .iter()
            .map(|p| self.validate_prompt_u32(p))
            .collect::<Result<_, _>>()?;

        if cfg.max_new_tokens == 0 {
            return Ok(Q4BatchedOutput {
                sequences: vec![Vec::new(); batch],
                prefill_ms: 0.0,
                total_decode_tokens: 0,
                decode_ms: 0.0,
                aggregate_tok_per_sec: 0.0,
                step_ms: 0.0,
                telemetry: self.empty_telemetry(),
            });
        }

        let max_total = prompt_len
            .saturating_add(cfg.max_new_tokens)
            .min(self.config.max_position_embeddings);
        let mut ws_guard = self
            .workspace
            .lock()
            .map_err(|_| "Q4 workspace mutex poisoned".to_owned())?;
        let ws = self.ensure_workspace(&mut ws_guard, batch, max_total)?;

        let use_gpu_greedy =
            cfg.temperature <= 1e-6 && (cfg.repetition_penalty - 1.0).abs() <= 1e-9;
        let vocab = self.config.vocab_size;
        let mut rngs: Vec<SplitMix64> = (0..batch)
            .map(|b| SplitMix64(cfg.seed.wrapping_add((b as u64).wrapping_mul(0x9E37_79B9))))
            .collect();
        let mut seen: Vec<HashSet<usize>> = prompts
            .iter()
            .map(|p| p.iter().copied().collect())
            .collect();
        let mut logit_buf = if use_gpu_greedy {
            Vec::new()
        } else {
            vec![0.0_f32; vocab]
        };
        let mut candidates = Vec::new();
        let mut sequences: Vec<Vec<usize>> = (0..batch)
            .map(|_| Vec::with_capacity(cfg.max_new_tokens))
            .collect();
        let mut finished = vec![false; batch];

        let resolve_batch = |out: StepOutput,
                             seen: &[HashSet<usize>],
                             lbuf: &mut Vec<f32>,
                             rngs: &mut [SplitMix64],
                             cands: &mut Vec<(usize, f32)>|
         -> Result<Vec<usize>, String> {
            match out {
                StepOutput::Argmax(ids) => Ok(ids.into_iter().map(|v| v as usize).collect()),
                StepOutput::Logits(f16s) => {
                    if lbuf.len() != vocab {
                        lbuf.resize(vocab, 0.0);
                    }
                    let mut picked = Vec::with_capacity(batch);
                    for b in 0..batch {
                        F16::widen_slice(&f16s[b * vocab..(b + 1) * vocab], lbuf);
                        picked.push(sample_next_token_f32(
                            lbuf,
                            &seen[b],
                            cfg,
                            &mut rngs[b],
                            cands,
                        )?);
                    }
                    Ok(picked)
                }
                StepOutput::None => {
                    Err("unexpected empty step output in batched decode".to_owned())
                }
            }
        };

        // Batched prefill in chunks of up to 8 tokens (`m = batch * chunk`).
        let prefill_start = Instant::now();
        let mut pos = 0usize;
        let mut chunk_tokens = Vec::with_capacity(batch * FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q);
        let mut first_out = StepOutput::None;
        while pos < prompt_len {
            let chunk = (prompt_len - pos).min(FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q);
            let is_last = pos + chunk == prompt_len;
            chunk_tokens.clear();
            for p in &prompts_u32 {
                chunk_tokens.extend_from_slice(&p[pos..pos + chunk]);
            }
            let mode = if is_last {
                LogitMode::LastTokenOnly {
                    greedy: use_gpu_greedy,
                }
            } else {
                LogitMode::None
            };
            let res = self.forward_chunk(ws, &chunk_tokens, chunk, pos, pos, pos + chunk, mode)?;
            if is_last {
                first_out = res;
            }
            pos += chunk;
        }
        let mut next_toks =
            resolve_batch(first_out, &seen, &mut logit_buf, &mut rngs, &mut candidates)?;
        let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1e3;

        for b in 0..batch {
            let tok = next_toks[b];
            if self.is_stop_token(cfg, tok) {
                finished[b] = true;
            } else {
                sequences[b].push(tok);
                seen[b].insert(tok);
            }
        }

        // Batched decode loop (`seq_len = 1, m = batch`).
        let (bg_before, sp_before) = snapshot_metal_stats();
        let mut bg_after_step1 = bg_before;
        let decode_start = Instant::now();
        let mut total_decode_tokens = 0usize;
        let mut decode_steps = 0usize;
        let mut step_u32 = vec![0_u32; batch];

        for (kv_pos, step_idx) in (prompt_len..).zip(1..cfg.max_new_tokens) {
            if finished.iter().all(|&f| f) {
                break;
            }
            if kv_pos >= self.config.max_position_embeddings || kv_pos >= ws.kv_stride {
                break;
            }
            for b in 0..batch {
                step_u32[b] = if finished[b] { 0 } else { next_toks[b] as u32 };
            }
            let out = self.forward_chunk(
                ws,
                &step_u32,
                1,
                kv_pos,
                kv_pos,
                kv_pos + 1,
                LogitMode::LastTokenOnly {
                    greedy: use_gpu_greedy,
                },
            )?;
            decode_steps += 1;
            if step_idx == 1 {
                bg_after_step1 = snapshot_metal_stats().0;
            }
            let picked = resolve_batch(out, &seen, &mut logit_buf, &mut rngs, &mut candidates)?;
            for b in 0..batch {
                if !finished[b] {
                    let tok = picked[b];
                    total_decode_tokens += 1;
                    if self.is_stop_token(cfg, tok) {
                        finished[b] = true;
                    } else {
                        sequences[b].push(tok);
                        seen[b].insert(tok);
                        next_toks[b] = tok;
                    }
                }
            }
        }

        let decode_s = decode_start.elapsed().as_secs_f64();
        let (bg_after, sp_after) = snapshot_metal_stats();
        let decode_ms = decode_s * 1e3;
        let aggregate_tok_per_sec = if decode_s > 0.0 {
            (total_decode_tokens as f64) / decode_s
        } else {
            0.0
        };
        let step_ms = if decode_steps > 0 {
            decode_ms / (decode_steps as f64)
        } else {
            0.0
        };
        let telemetry = self.build_telemetry(
            bg_before,
            if decode_steps >= 1 {
                bg_after_step1
            } else {
                bg_after
            },
            bg_after,
            sp_before,
            sp_after,
            decode_steps,
            decode_s,
        );

        Ok(Q4BatchedOutput {
            sequences,
            prefill_ms,
            total_decode_tokens,
            decode_ms,
            aggregate_tok_per_sec,
            step_ms,
            telemetry,
        })
    }

    const fn empty_telemetry(&self) -> Q4DecodeTelemetry {
        Q4DecodeTelemetry {
            weights: self.weight_stats,
            decode_bind_group_hits: 0,
            decode_bind_group_misses: 0,
            decode_bind_group_evictions: 0,
            steady_bind_group_hits: 0,
            steady_bind_group_misses: 0,
            decode_storage_pool_hits: 0,
            decode_storage_pool_misses: 0,
            decode_storage_pool_evictions: 0,
            decode_steps: 0,
            effective_weight_gb_per_sec: 0.0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_telemetry(
        &self,
        bg_before: BindGroupCacheStats,
        bg_after_step1: BindGroupCacheStats,
        bg_after: BindGroupCacheStats,
        sp_before: StoragePoolStats,
        sp_after: StoragePoolStats,
        decode_steps: usize,
        decode_s: f64,
    ) -> Q4DecodeTelemetry {
        let effective_weight_gb_per_sec = if decode_s > 0.0 && decode_steps > 0 {
            let lm_head_f16_bytes = match self.lm_head {
                LmHeadStorage::Quantized { .. } => 0.0,
                LmHeadStorage::F16Tied | LmHeadStorage::F16Separate(_) => {
                    (self.config.vocab_size as f64) * (self.config.hidden_size as f64) * 2.0
                }
            };
            let bytes_per_step = (self.weight_stats.linear_q4_bytes as f64) + lm_head_f16_bytes;
            (bytes_per_step * (decode_steps as f64)) / decode_s / 1e9
        } else {
            0.0
        };
        Q4DecodeTelemetry {
            weights: self.weight_stats,
            decode_bind_group_hits: bg_after.hits.saturating_sub(bg_before.hits),
            decode_bind_group_misses: bg_after.misses.saturating_sub(bg_before.misses),
            decode_bind_group_evictions: bg_after.evictions.saturating_sub(bg_before.evictions),
            steady_bind_group_hits: bg_after.hits.saturating_sub(bg_after_step1.hits),
            steady_bind_group_misses: bg_after.misses.saturating_sub(bg_after_step1.misses),
            decode_storage_pool_hits: sp_after.hits.saturating_sub(sp_before.hits),
            decode_storage_pool_misses: sp_after.misses.saturating_sub(sp_before.misses),
            decode_storage_pool_evictions: sp_after.evictions.saturating_sub(sp_before.evictions),
            decode_steps,
            effective_weight_gb_per_sec,
        }
    }
}

fn hephaestus_core_err(msg: &str) -> HephaestusError {
    HephaestusError::InvalidConfiguration {
        message: msg.to_owned(),
    }
}

/// Evaluate an [`AnswerEvalSuite`] directly on a fused [`Q4FusedMetalLm`],
/// reusing the pre-allocated workspace across every probe.
///
/// # Errors
///
/// Returns an error string if generation fails on any probe.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_answer_suite_q4(
    model: &Q4FusedMetalLm,
    tokenizer: &dyn Tokenizer,
    template: ChatTemplate,
    suite: &AnswerEvalSuite,
    max_tokens_override: Option<usize>,
    temperature: f64,
    speculative: Option<&SpeculativeConfig>,
) -> Result<AnswerEvalReport, String> {
    let mut stop_token_ids = Vec::new();
    if let Some(eos) = tokenizer.eos_token_id() {
        stop_token_ids.push(eos);
    }

    let mut outcomes = Vec::with_capacity(suite.probes.len());
    let mut domain_counts: BTreeMap<DomainTag, (usize, usize)> = BTreeMap::new();
    let mut total_passed = 0usize;
    let mut tps_sum = 0.0_f64;
    let mut tps_count = 0usize;

    for probe in &suite.probes {
        let prompt_ids = format_probe_prompt(tokenizer, &probe.prompt, template);
        let gen_cfg = GenerationConfig {
            max_new_tokens: max_tokens_override.unwrap_or(probe.max_new_tokens),
            temperature,
            repetition_penalty: 1.0,
            stop_token_ids: stop_token_ids.clone(),
            ..GenerationConfig::default()
        };
        let gen = if let Some(sc) = speculative {
            model
                .generate_speculative_with_metrics(&prompt_ids, &gen_cfg, sc)?
                .speculative
                .generation
        } else {
            model
                .generate_with_metrics(&prompt_ids, &gen_cfg)?
                .generation
        };
        let response = tokenizer.decode(&gen.tokens);
        let (passed, final_answer, failures) = score_answer_probe(probe, &response);
        if passed {
            total_passed += 1;
        }
        let entry = domain_counts.entry(probe.domain).or_insert((0, 0));
        if passed {
            entry.0 += 1;
        }
        entry.1 += 1;
        if gen.tok_per_sec > 0.0 {
            tps_sum += gen.tok_per_sec;
            tps_count += 1;
        }
        outcomes.push(ProbeOutcome {
            id: probe.id.clone(),
            domain: probe.domain,
            passed,
            failures,
            response,
            final_answer,
            tokens_generated: gen.tokens.len(),
            tok_per_sec: gen.tok_per_sec,
        });
    }

    let mut domain_pass_rates = BTreeMap::new();
    for (domain, (pass, total)) in domain_counts {
        let rate = if total == 0 {
            0.0
        } else {
            (pass as f64) / (total as f64)
        };
        domain_pass_rates.insert(domain, rate);
    }
    let total_probes = outcomes.len();
    let overall_pass_rate = if total_probes == 0 {
        0.0
    } else {
        (total_passed as f64) / (total_probes as f64)
    };
    let mean_tok_per_sec = if tps_count == 0 {
        0.0
    } else {
        tps_sum / (tps_count as f64)
    };

    Ok(AnswerEvalReport {
        outcomes,
        domain_pass_rates,
        total_passed,
        total_probes,
        overall_pass_rate,
        mean_tok_per_sec,
    })
}
