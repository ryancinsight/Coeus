//! Decoder-only causal language model (`Llama`, `Qwen2.5`, `Qwen3`) with
//! Grouped-Query Attention, optional QK-Norm, RoPE, SwiGLU MLP, KV cache,
//! activation checkpointing, HuggingFace `safetensors` loading, and LoRA adapters.

use crate::config::CausalLmConfig;
use coeus_autograd::{Parameter, Var};
use coeus_core::{Float, FloatElement, MoiraiBackend};
use coeus_nn::{
    silu, sparse_shared_kv_single_token_decode_tiered, swiglu_activate, Embedding,
    GroupedQueryAttention, KvCache, KvCachePolicy, Linear, LoraConfig, LoraLinear,
    MixtureOfHeadsConfig, Module, ModuleError, MoeConfig, MoeOutput, MoeUpcycleStrategy,
    MohHeadDecision, MohHeadGate, RMSNorm, RotaryEmbedding, SdpAttentionDispatch, SparseMoe,
};
use coeus_tensor::{
    load_safetensors, load_safetensors_sharded, save_safetensors, StateDict, StateLimits, Tensor,
};
use std::collections::BTreeMap;
use std::path::Path;

/// A linear projection that may be frozen and wrapped with a trainable [`LoraLinear`] adapter.
#[derive(Clone)]
pub enum MaybeLoraLinear<
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + Default = MoiraiBackend,
> {
    /// Standard full-rank linear layer.
    Base(Box<Linear<T, B>>),
    /// Frozen base weight with trainable LoRA matrices `A` and `B`.
    Lora(Box<LoraLinear<T, B>>),
}

impl<T: Float + FloatElement + coeus_cpu::RealScalar, B: coeus_ops::BackendOps<T> + Default>
    MaybeLoraLinear<T, B>
{
    /// Forward pass through the base or LoRA-wrapped linear layer.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] on shape mismatch or backend failure.
    pub fn forward(&self, input: &Var<T, B>) -> Result<Var<T, B>, ModuleError<B::Error>> {
        match self {
            Self::Base(l) => l.forward(input),
            Self::Lora(l) => l.forward(input),
        }
    }

    /// Collect trainable parameters (`W[, b]` for base, `[lora_a, lora_b]` for LoRA).
    #[must_use]
    pub fn parameters(&self) -> Vec<Var<T, B>> {
        match self {
            Self::Base(l) => l.parameters(),
            Self::Lora(l) => l.parameters(),
        }
    }

    /// Collect named trainable parameters.
    #[must_use]
    pub fn named_parameters(&self, prefix: &str) -> Vec<Parameter<T, B>> {
        let raw = match self {
            Self::Base(l) => l.named_parameters(),
            Self::Lora(l) => l.named_parameters(),
        };
        raw.into_iter().map(|p| p.with_prefix(prefix)).collect()
    }

    /// Collect mutable references to trainable [`Var`]s in canonical order.
    pub fn push_trainable_vars_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Var<T, B>>) {
        match self {
            Self::Base(l) => {
                out.push(&mut l.weight);
                if let Some(ref mut b) = l.bias {
                    out.push(b);
                }
            }
            Self::Lora(l) => {
                out.push(&mut l.lora_a);
                out.push(&mut l.lora_b);
                if let Some(ref mut mag) = l.lora_magnitude {
                    out.push(mag);
                }
            }
        }
    }

    /// Write updated trainable parameters back into this projection.
    pub fn load_parameters(&mut self, params: &[Var<T, B>]) {
        match self {
            Self::Base(l) => l.load_parameters(params),
            Self::Lora(l) => l.load_parameters(params),
        }
    }

    /// Inject a LoRA/DoRA adapter if not already wrapped.
    ///
    /// # Errors
    ///
    /// Returns [`coeus_nn::init::InitializationError`] if rank is zero or init fails.
    pub fn inject_lora(
        &mut self,
        cfg: &LoraConfig,
        seed: u64,
    ) -> Result<(), coeus_nn::init::InitializationError<B::Error>>
    where
        B: coeus_ops::RandomInitOps<T>,
    {
        if let Self::Base(base) = self {
            let wrapped = LoraLinear::from_linear_with_dora(
                (**base).clone(),
                cfg.rank,
                cfg.alpha,
                cfg.dropout,
                cfg.use_dora,
                seed,
            )?;
            *self = Self::Lora(Box::new(wrapped));
        }
        Ok(())
    }

    /// Enable or disable the LoRA adapter branch (no-op for plain `Base`).
    pub fn set_adapter_enabled(&mut self, enabled: bool) {
        if let Self::Lora(l) = self {
            l.set_enabled(enabled);
        }
    }

    /// Enable per-step DoRA denominator caching on this projection (no-op for plain `Base`).
    pub fn begin_dora_cache(&self) {
        if let Self::Lora(l) = self {
            l.begin_dora_cache();
        }
    }

    /// Disable per-step DoRA denominator caching and drop cached state (no-op for plain `Base`).
    pub fn end_dora_cache(&self) {
        if let Self::Lora(l) = self {
            l.end_dora_cache();
        }
    }

    /// Drop any cached DoRA denominator (no-op for plain `Base`).
    pub fn clear_dora_cache(&self) {
        if let Self::Lora(l) = self {
            l.clear_dora_cache();
        }
    }

    /// Fold LoRA delta into the base weight and unwrap back to `Base`.
    ///
    /// # Errors
    ///
    /// Returns a backend error if matrix multiply or add fails.
    pub fn merge_adapter(&mut self) -> Result<(), B::Error> {
        let replacement = if let Self::Lora(l) = self {
            l.merge_into_base()?;
            Some(l.base.clone())
        } else {
            None
        };
        if let Some(base) = replacement {
            *self = Self::Base(Box::new(base));
        }
        Ok(())
    }
}

/// Modern decoder-only SwiGLU MLP: `down_proj(silu(gate_proj(x)) * up_proj(x))`.
#[derive(Clone)]
pub struct SwiGluMlp<T: Float + FloatElement, B: coeus_ops::BackendOps<T> + Default = MoiraiBackend>
{
    /// Gate projection (`D -> I`).
    pub gate_proj: MaybeLoraLinear<T, B>,
    /// Up projection (`D -> I`).
    pub up_proj: MaybeLoraLinear<T, B>,
    /// Down projection (`I -> D`).
    pub down_proj: MaybeLoraLinear<T, B>,
    /// Optional inference-only fused `[2 * I, D]` weight packing `[gate_proj; up_proj]`.
    pub packed_gate_up: Option<Box<Linear<T, B>>>,
}

impl<T: Float + FloatElement + coeus_cpu::RealScalar, B: coeus_ops::BackendOps<T> + Default>
    SwiGluMlp<T, B>
{
    /// Construct a randomly initialized SwiGLU MLP.
    ///
    /// # Errors
    ///
    /// Returns [`coeus_nn::init::InitializationError`] if backend initialization fails.
    pub fn new(
        hidden_size: usize,
        intermediate_size: usize,
        seed: u64,
    ) -> Result<Self, coeus_nn::init::InitializationError<B::Error>>
    where
        B: coeus_ops::RandomInitOps<T>,
    {
        Ok(Self {
            gate_proj: MaybeLoraLinear::Base(Box::new(Linear::with_seed(
                hidden_size,
                intermediate_size,
                false,
                seed,
            )?)),
            up_proj: MaybeLoraLinear::Base(Box::new(Linear::with_seed(
                hidden_size,
                intermediate_size,
                false,
                seed.wrapping_add(1),
            )?)),
            down_proj: MaybeLoraLinear::Base(Box::new(Linear::with_seed(
                intermediate_size,
                hidden_size,
                false,
                seed.wrapping_add(2),
            )?)),
            packed_gate_up: None,
        })
    }

    /// Pack `gate_proj` and `up_proj` into a single `[2 * I, D]` inference projection
    /// when both are plain `Base` layers without bias.
    ///
    /// # Errors
    ///
    /// Returns a backend error if tensor concatenation fails.
    pub fn pack_inference_weights(&mut self) -> Result<(), B::Error>
    where
        B: coeus_ops::CatOps<T>,
    {
        if let (MaybeLoraLinear::Base(g), MaybeLoraLinear::Base(u)) =
            (&self.gate_proj, &self.up_proj)
        {
            if g.bias.is_none() && u.bias.is_none() {
                let cat_w = coeus_ops::cat_on_device(&[&g.weight.tensor, &u.weight.tensor], 0)?;
                let lin = Linear {
                    weight: Var::new(cat_w, false)?,
                    bias: None,
                };
                self.packed_gate_up = Some(Box::new(lin));
            }
        }
        Ok(())
    }

    /// Drop any packed inference projection (called when injecting LoRA or modifying weights).
    pub fn clear_packed_inference_weights(&mut self) {
        self.packed_gate_up = None;
    }

    /// Forward pass: `down_proj(silu(gate_proj(x)) * up_proj(x))`.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] on shape mismatch or backend failure.
    pub fn forward(&self, x: &Var<T, B>) -> Result<Var<T, B>, ModuleError<B::Error>> {
        if !coeus_autograd::is_grad_enabled() {
            if let Some(ref gu) = self.packed_gate_up {
                // Only use the packed `[2*I, D]` projection for single-row decode
                // where the `[0..I]` and `[I..2*I]` halves are contiguous; for
                // multi-row prefill/speculative verify, separate projections +
                // fused `try_swiglu_storage` avoid strided slice copies.
                let x_sh = x.tensor.shape();
                let rows: usize = x_sh[..x_sh.len().saturating_sub(1)].iter().product();
                if rows == 1 {
                    let gu_out = gu.forward(x)?;
                    let sh = gu_out.tensor.shape();
                    let inter = sh[sh.len() - 1] / 2;
                    let mut g_ranges: Vec<(usize, usize)> = sh.iter().map(|&d| (0, d)).collect();
                    let mut u_ranges = g_ranges.clone();
                    let last = sh.len() - 1;
                    g_ranges[last] = (0, inter);
                    u_ranges[last] = (inter, 2 * inter);
                    let gate_lin = Var::new(gu_out.tensor.slice(&g_ranges), false)?;
                    let up = Var::new(gu_out.tensor.slice(&u_ranges), false)?;
                    let gate = silu(&gate_lin)?;
                    let fused = coeus_autograd::mul(&gate, &up)?;
                    return self.down_proj.forward(&fused);
                }
            }
        }
        let gate_lin = self.gate_proj.forward(x)?;
        let up = self.up_proj.forward(x)?;
        let fused = swiglu_activate(&gate_lin, &up)?;
        self.down_proj.forward(&fused)
    }

    /// Collect trainable parameters.
    #[must_use]
    pub fn parameters(&self) -> Vec<Var<T, B>> {
        let mut p = self.gate_proj.parameters();
        p.extend(self.up_proj.parameters());
        p.extend(self.down_proj.parameters());
        p
    }

    /// Collect named trainable parameters.
    #[must_use]
    pub fn named_parameters(&self, prefix: &str) -> Vec<Parameter<T, B>> {
        let mut p = self
            .gate_proj
            .named_parameters(&format!("{prefix}.gate_proj"));
        p.extend(self.up_proj.named_parameters(&format!("{prefix}.up_proj")));
        p.extend(
            self.down_proj
                .named_parameters(&format!("{prefix}.down_proj")),
        );
        p
    }

    /// Write updated trainable parameters back into this MLP.
    pub fn load_parameters(&mut self, params: &[Var<T, B>]) {
        let mut cursor = 0;
        let g = self.gate_proj.parameters().len();
        self.gate_proj.load_parameters(&params[cursor..cursor + g]);
        cursor += g;
        let u = self.up_proj.parameters().len();
        self.up_proj.load_parameters(&params[cursor..cursor + u]);
        cursor += u;
        self.down_proj.load_parameters(&params[cursor..]);
    }
}

/// Consolidated routing auxiliary losses and stability metrics emitted by one
/// [`DecoderBlock`] when MoH and/or MoE are enabled.
pub struct BlockRoutingAux<T: Float + FloatElement, B: coeus_ops::BackendOps<T> + Default> {
    /// Differentiable MoH balance loss (`None` when MoH is disabled).
    pub moh_balance_loss: Option<Var<T, B>>,
    /// Differentiable MoE balance loss (`None` when MoE is disabled).
    pub moe_balance_loss: Option<Var<T, B>>,
    /// Differentiable ST-MoE / MoH router Z-loss (`None` when neither router ran).
    pub router_z_loss: Option<Var<T, B>>,
    /// Active attention head fraction when MoH is enabled.
    pub moh_active_head_ratio: Option<f64>,
    /// Observed MoH slot loads for DeepSeek-V3 dynamic bias updates.
    pub moh_slot_loads: Option<Vec<f64>>,
    /// Observed MoE slot loads for DeepSeek-V3 dynamic bias updates.
    pub moe_slot_loads: Option<Vec<f64>>,
    /// Observed MoE load coefficient of variation.
    pub moe_load_cv: Option<f64>,
    /// Observed MoE routing entropy in `[0, 1]`.
    pub moe_routing_entropy: Option<f64>,
}

impl<T: Float + FloatElement, B: coeus_ops::BackendOps<T> + Default> Default
    for BlockRoutingAux<T, B>
{
    fn default() -> Self {
        Self {
            moh_balance_loss: None,
            moe_balance_loss: None,
            router_z_loss: None,
            moh_active_head_ratio: None,
            moh_slot_loads: None,
            moe_slot_loads: None,
            moe_load_cv: None,
            moe_routing_entropy: None,
        }
    }
}

/// Shared token-ID embedding lookup helper consolidated across [`CausalLm`],
/// [`crate::HybridCausalLm`], and [`crate::LoopedCausalLm`].
///
/// # Errors
///
/// Returns an error string on shape mismatch, out-of-range token IDs, or backend failure.
pub(crate) fn embed_token_ids<T, B>(
    embed_tokens: &Embedding<T, B>,
    vocab_size: usize,
    input_ids: &[usize],
    batch_size: usize,
) -> Result<Var<T, B>, String>
where
    T: Float + FloatElement + coeus_cpu::RealScalar,
    B: coeus_ops::BackendOps<T> + coeus_ops::EmbeddingOps<T> + Default,
{
    if batch_size == 0 || !input_ids.len().is_multiple_of(batch_size) {
        return Err(format!(
            "input_ids length {} is not divisible by batch_size {batch_size}",
            input_ids.len()
        ));
    }
    let seq_len = input_ids.len() / batch_size;
    if seq_len == 0 {
        return Err("input_ids cannot be empty".to_owned());
    }
    let vocab_limit = vocab_size.min(embed_tokens.weight.tensor.shape()[0]);
    let mut ids_u32 = Vec::with_capacity(input_ids.len());
    for &id in input_ids {
        if id >= vocab_limit {
            return Err(format!(
                "token id {id} out of range for vocab_size {vocab_limit}"
            ));
        }
        ids_u32.push(u32::try_from(id).map_err(|_| format!("token id {id} overflows u32"))?);
    }
    let backend = B::default();
    let idx_t = Tensor::from_slice_on([batch_size, seq_len], &ids_u32, &backend)
        .map_err(|e| e.to_string())?;
    coeus_autograd::embedding_device(&embed_tokens.weight, &idx_t, None).map_err(|e| e.to_string())
}

/// Shared tied/untied LM head projection consolidated across all causal LM variants.
///
/// # Errors
///
/// Returns [`ModuleError`] on shape mismatch or backend failure.
pub(crate) fn project_lm_head_shared<T, B>(
    embed_tokens: &Embedding<T, B>,
    lm_head: Option<&Linear<T, B>>,
    hidden: &Var<T, B>,
) -> Result<Var<T, B>, ModuleError<B::Error>>
where
    T: Float + FloatElement + coeus_cpu::RealScalar,
    B: coeus_ops::BackendOps<T> + Default,
{
    match lm_head {
        Some(head) => head.forward(hidden),
        None => {
            let shape = hidden.tensor.shape();
            let d = shape[shape.len() - 1];
            let rows: usize = shape[..shape.len() - 1].iter().product();
            let flat = if shape.len() == 2 {
                hidden.clone()
            } else {
                coeus_autograd::reshape(hidden, [rows, d])?
            };
            let w_t = coeus_autograd::transpose_2d(&embed_tokens.weight)?;
            let logits_flat = coeus_autograd::matmul(&flat, &w_t)?;
            if shape.len() == 2 {
                Ok(logits_flat)
            } else {
                let mut out_shape = shape.to_vec();
                if let Some(last) = out_shape.last_mut() {
                    *last = embed_tokens.weight.tensor.shape()[0];
                }
                Ok(coeus_autograd::reshape(&logits_flat, out_shape)?)
            }
        }
    }
}

/// Pre-RMSNorm decoder block combining GQA self-attention (with optional MoH head
/// routing) and SwiGLU MLP (with optional Sparse MoE feed-forward replacement).
#[derive(Clone)]
pub struct DecoderBlock<
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + Default = MoiraiBackend,
> {
    /// Pre-attention RMSNorm.
    pub input_layernorm: RMSNorm<T, B>,
    /// Grouped-query self-attention sublayer.
    pub self_attn: GroupedQueryAttention<T, B>,
    /// Optional stability-focused Mixture-of-Heads router gating `self_attn` heads.
    pub moh_gate: Option<MohHeadGate<T, B>>,
    /// Optional LoRA wrapper overrides for attention projections (`q, k, v, o`).
    pub attn_q_lora: Option<LoraLinear<T, B>>,
    /// Optional LoRA override for `k_proj`.
    pub attn_k_lora: Option<LoraLinear<T, B>>,
    /// Optional LoRA override for `v_proj`.
    pub attn_v_lora: Option<LoraLinear<T, B>>,
    /// Optional LoRA override for `o_proj`.
    pub attn_o_lora: Option<LoraLinear<T, B>>,
    /// Pre-MLP RMSNorm.
    pub post_attention_layernorm: RMSNorm<T, B>,
    /// Dense SwiGLU feed-forward sublayer (used when `moe` is `None`).
    pub mlp: SwiGluMlp<T, B>,
    /// Optional stability-focused Sparse Mixture-of-Experts FFN (replaces `mlp` when `Some`).
    pub moe: Option<SparseMoe<T, B>>,
}

impl<
        T: Float + FloatElement + coeus_cpu::RealScalar,
        B: SdpAttentionDispatch<T> + coeus_ops::RotateHalfOps<T> + coeus_ops::CatOps<T> + Default,
    > DecoderBlock<T, B>
{
    /// Construct a new decoder block from `config`.
    ///
    /// # Errors
    ///
    /// Returns [`coeus_nn::init::InitializationError`] if backend init fails.
    pub fn new(
        config: &CausalLmConfig,
        layer_idx: usize,
        seed: u64,
    ) -> Result<Self, coeus_nn::init::InitializationError<B::Error>>
    where
        T: coeus_ops::AttentionScalar,
        B: coeus_ops::AttentionOps<T> + coeus_ops::RandomInitOps<T>,
    {
        let layer_seed = seed.wrapping_add((layer_idx as u64).wrapping_mul(101));
        Ok(Self {
            input_layernorm: RMSNorm::new(config.hidden_size, config.rms_norm_eps)?,
            self_attn: GroupedQueryAttention::new(
                config.hidden_size,
                config.num_attention_heads,
                config.num_key_value_heads,
                config.head_dim,
                config.attention_bias,
                config.qk_norm,
                config.rms_norm_eps,
                layer_seed,
            )?,
            moh_gate: None,
            attn_q_lora: None,
            attn_k_lora: None,
            attn_v_lora: None,
            attn_o_lora: None,
            post_attention_layernorm: RMSNorm::new(config.hidden_size, config.rms_norm_eps)?,
            mlp: SwiGluMlp::new(
                config.hidden_size,
                config.intermediate_size,
                layer_seed.wrapping_add(17),
            )?,
            moe: None,
        })
    }

    /// Permute KV head groups descending by importance `||W_{O,g}||_F * ||W_{V,g}||_F`
    /// so the strongest KV groups occupy `0..num_shared_heads` before attaching MoH.
    ///
    /// Because each KV group carries its own query heads (`n_rep` rows of `q_proj` and
    /// `n_rep` column blocks of `o_proj`), corresponding `k_proj`/`v_proj` rows, and
    /// `q_norm`/`k_norm` are shared `[d_head]` vectors, this is an exact mathematical
    /// identity on dense GQA outputs (`o_proj.bias` is untouched).
    ///
    /// Returns the applied permutation `perm` where new group `i` came from old group `perm[i]`.
    ///
    /// # Errors
    ///
    /// Returns an error string if LoRA or MoH is already attached, if attention shapes
    /// are inconsistent, or if tensor transfer fails.
    pub fn permute_kv_groups_by_importance(&mut self) -> Result<Vec<usize>, String> {
        if self.has_lora() {
            return Err("merge LoRA adapters before permuting KV groups".to_owned());
        }
        if self.moh_gate.is_some() {
            return Err("cannot permute KV groups after MoH gate is attached".to_owned());
        }
        let n_heads = self.self_attn.n_heads;
        let n_kv = self.self_attn.n_kv_heads;
        let d_head = self.self_attn.d_head;
        if n_kv == 0 || d_head == 0 || !n_heads.is_multiple_of(n_kv) {
            return Err(format!(
                "invalid GQA head geometry: n_heads={n_heads}, n_kv_heads={n_kv}, d_head={d_head}"
            ));
        }
        let n_rep = n_heads / n_kv;
        let q_dim = n_heads
            .checked_mul(d_head)
            .ok_or_else(|| "GQA q_dim overflows usize".to_owned())?;
        let kv_dim = n_kv
            .checked_mul(d_head)
            .ok_or_else(|| "GQA kv_dim overflows usize".to_owned())?;
        let q_grp = n_rep
            .checked_mul(d_head)
            .ok_or_else(|| "GQA q_grp overflows usize".to_owned())?;
        let q_sh = self.self_attn.q_proj.weight.tensor.shape().to_vec();
        let k_sh = self.self_attn.k_proj.weight.tensor.shape().to_vec();
        let v_sh = self.self_attn.v_proj.weight.tensor.shape().to_vec();
        let o_sh = self.self_attn.o_proj.weight.tensor.shape().to_vec();
        if q_sh.len() != 2 || q_sh[0] != q_dim {
            return Err(format!(
                "q_proj weight shape {q_sh:?} incompatible with q_dim={q_dim}"
            ));
        }
        let d_model = q_sh[1];
        if k_sh != [kv_dim, d_model] || v_sh != [kv_dim, d_model] || o_sh != [d_model, q_dim] {
            return Err(format!(
                "GQA projection shape mismatch: q={q_sh:?}, k={k_sh:?}, v={v_sh:?}, o={o_sh:?}"
            ));
        }
        // Validate all optional bias shapes up front so errors never leave partial mutations.
        if let Some(ref b) = self.self_attn.q_proj.bias {
            if b.tensor.shape() != [q_dim] {
                return Err(format!(
                    "q_proj bias shape mismatch: expected [{q_dim}], got {:?}",
                    b.tensor.shape()
                ));
            }
        }
        if let Some(ref b) = self.self_attn.k_proj.bias {
            if b.tensor.shape() != [kv_dim] {
                return Err(format!(
                    "k_proj bias shape mismatch: expected [{kv_dim}], got {:?}",
                    b.tensor.shape()
                ));
            }
        }
        if let Some(ref b) = self.self_attn.v_proj.bias {
            if b.tensor.shape() != [kv_dim] {
                return Err(format!(
                    "v_proj bias shape mismatch: expected [{kv_dim}], got {:?}",
                    b.tensor.shape()
                ));
            }
        }

        let v_w = self
            .self_attn
            .v_proj
            .weight
            .tensor
            .to_vec()
            .map_err(|e| e.to_string())?;
        let o_w = self
            .self_attn
            .o_proj
            .weight
            .tensor
            .to_vec()
            .map_err(|e| e.to_string())?;

        let mut scores = Vec::with_capacity(n_kv);
        for g in 0..n_kv {
            let v_start = g * d_head * d_model;
            let v_end = (g + 1) * d_head * d_model;
            let v_sq: f64 = v_w[v_start..v_end]
                .iter()
                .map(|&x| {
                    let fx = <T as coeus_core::NumericElement>::to_f64(x);
                    fx * fx
                })
                .sum();
            let c_start = g * q_grp;
            let c_end = (g + 1) * q_grp;
            let mut o_sq = 0.0_f64;
            for r in 0..d_model {
                let row = &o_w[r * q_dim + c_start..r * q_dim + c_end];
                for &x in row {
                    let fx = <T as coeus_core::NumericElement>::to_f64(x);
                    o_sq += fx * fx;
                }
            }
            let s = o_sq.sqrt() * v_sq.sqrt();
            if !v_sq.is_finite() || !o_sq.is_finite() || !s.is_finite() {
                return Err(format!(
                    "non-finite GQA weight norm in KV group {g} (v_sq={v_sq}, o_sq={o_sq})"
                ));
            }
            scores.push(s);
        }

        let mut perm: Vec<usize> = (0..n_kv).collect();
        perm.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b)));
        if perm.iter().enumerate().all(|(i, &p)| i == p) {
            return Ok(perm);
        }

        let backend = B::default();
        let build_permuted_rows =
            |var: &Var<T, B>, rows_per_group: usize| -> Result<Var<T, B>, String> {
                let sh = var.tensor.shape().to_vec();
                let cols = sh[1];
                let src = var.tensor.to_vec().map_err(|e| e.to_string())?;
                let chunk = rows_per_group * cols;
                let mut dst = Vec::with_capacity(src.len());
                for &old_g in &perm {
                    dst.extend_from_slice(&src[old_g * chunk..(old_g + 1) * chunk]);
                }
                let req_grad = var.grad.is_some();
                Var::new(
                    Tensor::from_slice_on(sh, &dst, &backend).map_err(|e| e.to_string())?,
                    req_grad,
                )
                .map_err(|e| e.to_string())
            };
        let build_permuted_bias = |bias: &Option<Var<T, B>>,
                                   elems_per_group: usize|
         -> Result<Option<Var<T, B>>, String> {
            let Some(ref b) = bias else {
                return Ok(None);
            };
            let src = b.tensor.to_vec().map_err(|e| e.to_string())?;
            let expected = n_kv * elems_per_group;
            let mut dst = Vec::with_capacity(src.len());
            for &old_g in &perm {
                dst.extend_from_slice(&src[old_g * elems_per_group..(old_g + 1) * elems_per_group]);
            }
            let req_grad = b.grad.is_some();
            Ok(Some(
                Var::new(
                    Tensor::from_slice_on([expected], &dst, &backend).map_err(|e| e.to_string())?,
                    req_grad,
                )
                .map_err(|e| e.to_string())?,
            ))
        };

        // Build all replacement Vars before mutating `self.self_attn` (error atomicity).
        let new_q_w = build_permuted_rows(&self.self_attn.q_proj.weight, q_grp)?;
        let new_q_b = build_permuted_bias(&self.self_attn.q_proj.bias, q_grp)?;
        let new_k_w = build_permuted_rows(&self.self_attn.k_proj.weight, d_head)?;
        let new_k_b = build_permuted_bias(&self.self_attn.k_proj.bias, d_head)?;
        let new_v_w = build_permuted_rows(&self.self_attn.v_proj.weight, d_head)?;
        let new_v_b = build_permuted_bias(&self.self_attn.v_proj.bias, d_head)?;

        // Permute columns of `o_proj.weight` (`[d_model, q_dim]`); `o_proj.bias` stays untouched.
        let mut o_dst = Vec::with_capacity(o_w.len());
        for r in 0..d_model {
            let row_base = r * q_dim;
            for &old_g in &perm {
                o_dst.extend_from_slice(
                    &o_w[row_base + old_g * q_grp..row_base + (old_g + 1) * q_grp],
                );
            }
        }
        let o_req_grad = self.self_attn.o_proj.weight.grad.is_some();
        let new_o_w = Var::new(
            Tensor::from_slice_on([d_model, q_dim], &o_dst, &backend).map_err(|e| e.to_string())?,
            o_req_grad,
        )
        .map_err(|e| e.to_string())?;

        self.self_attn.q_proj.weight = new_q_w;
        self.self_attn.q_proj.bias = new_q_b;
        self.self_attn.k_proj.weight = new_k_w;
        self.self_attn.k_proj.bias = new_k_b;
        self.self_attn.v_proj.weight = new_v_w;
        self.self_attn.v_proj.bias = new_v_b;
        self.self_attn.o_proj.weight = new_o_w;

        Ok(perm)
    }

    /// Attach a stability-focused **Mixture of Heads (MoH)** router to this block's attention.
    ///
    /// When `cfg.route_by_kv_group && cfg.num_shared_heads > 0`, KV groups are first
    /// permuted descending by `||W_{O,g}||_F * ||W_{V,g}||_F` so the most important
    /// groups remain always-active shared heads (exact identity on dense GQA).
    ///
    /// # Errors
    ///
    /// Returns an error string if LoRA is active on this block or `cfg` is incompatible
    /// with this block's head counts.
    pub fn enable_moh(&mut self, cfg: MixtureOfHeadsConfig, seed: u64) -> Result<(), String> {
        if self.has_lora() {
            return Err("merge LoRA adapters before enabling MoH".to_owned());
        }
        if cfg.route_by_kv_group && cfg.num_shared_heads > 0 {
            let _ = self.permute_kv_groups_by_importance()?;
        }
        let d_model = self.self_attn.q_proj.weight.tensor.shape()[1];
        let gate = MohHeadGate::from_gqa_weights(
            &self.self_attn.q_proj,
            &self.self_attn.o_proj,
            d_model,
            self.self_attn.n_heads,
            self.self_attn.n_kv_heads,
            cfg,
            seed,
        )?;
        self.moh_gate = Some(gate);
        Ok(())
    }

    /// Upcycle this block's dense [`SwiGluMlp`] into a stability-focused [`SparseMoe`] layer.
    ///
    /// Under [`MoeUpcycleStrategy::ReZeroShared`], step-0 output matches the dense MLP
    /// identically while enabling smooth routed-expert specialization.
    ///
    /// # Errors
    ///
    /// Returns an error string if LoRA is active on the MLP or `cfg` is invalid.
    pub fn upcycle_mlp_to_moe(
        &mut self,
        cfg: MoeConfig,
        strategy: MoeUpcycleStrategy,
        seed: u64,
    ) -> Result<(), String> {
        let (MaybeLoraLinear::Base(g), MaybeLoraLinear::Base(u), MaybeLoraLinear::Base(d)) =
            (&self.mlp.gate_proj, &self.mlp.up_proj, &self.mlp.down_proj)
        else {
            return Err("merge LoRA adapters before upcycling MLP to SparseMoe".to_owned());
        };
        let moe = SparseMoe::from_dense_swiglu(g, u, d, cfg, strategy, seed)?;
        self.moe = Some(moe);
        Ok(())
    }

    /// Update DeepSeek-V3 auxiliary-loss-free dynamic load-balance biases on any active
    /// MoH / MoE routers inside this block.
    pub fn update_load_balance_biases(
        &mut self,
        moh_loads: Option<&[f64]>,
        moe_loads: Option<&[f64]>,
    ) {
        if let (Some(ref mut gate), Some(loads)) = (&mut self.moh_gate, moh_loads) {
            gate.update_load_balance_bias(loads);
        }
        if let (Some(ref mut moe), Some(loads)) = (&mut self.moe, moe_loads) {
            moe.update_load_balance_bias(loads);
        }
    }

    /// Total scalar parameter count inside this decoder block (accounting for MoH & MoE).
    #[must_use]
    pub fn total_parameters(&self) -> usize {
        let mut n = self.input_layernorm.weight.tensor.numel()
            + self.post_attention_layernorm.weight.tensor.numel()
            + self.self_attn.q_proj.weight.tensor.numel()
            + self.self_attn.k_proj.weight.tensor.numel()
            + self.self_attn.v_proj.weight.tensor.numel()
            + self.self_attn.o_proj.weight.tensor.numel();
        for b in [
            &self.self_attn.q_proj.bias,
            &self.self_attn.k_proj.bias,
            &self.self_attn.v_proj.bias,
            &self.self_attn.o_proj.bias,
        ]
        .into_iter()
        .flatten()
        {
            n += b.tensor.numel();
        }
        if let Some(ref qn) = self.self_attn.q_norm {
            n += qn.weight.tensor.numel();
        }
        if let Some(ref kn) = self.self_attn.k_norm {
            n += kn.weight.tensor.numel();
        }
        if let Some(ref moh) = self.moh_gate {
            n += moh.numel();
        }
        if let Some(ref moe) = self.moe {
            n += moe.numel();
        } else {
            for proj in [&self.mlp.gate_proj, &self.mlp.up_proj, &self.mlp.down_proj] {
                n += proj
                    .parameters()
                    .iter()
                    .map(|v| v.tensor.numel())
                    .sum::<usize>();
            }
        }
        n
    }

    /// Whether this decoder block currently holds any active LoRA adapters.
    #[must_use]
    pub fn has_lora(&self) -> bool {
        self.attn_q_lora.is_some()
            || self.attn_k_lora.is_some()
            || self.attn_v_lora.is_some()
            || self.attn_o_lora.is_some()
            || matches!(self.mlp.gate_proj, MaybeLoraLinear::Lora(_))
            || matches!(self.mlp.up_proj, MaybeLoraLinear::Lora(_))
            || matches!(self.mlp.down_proj, MaybeLoraLinear::Lora(_))
    }

    /// Run self-attention + residual and MLP + residual.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] on shape mismatch or backend failure.
    pub fn forward(
        &self,
        x: &Var<T, B>,
        rope: &RotaryEmbedding<T, B>,
        position_offset: usize,
        kv_cache: Option<&mut KvCache<T, B>>,
    ) -> Result<Var<T, B>, ModuleError<B::Error>> {
        self.forward_with_mask(x, rope, position_offset, kv_cache, None)
    }

    pub(crate) fn forward_with_mask(
        &self,
        x: &Var<T, B>,
        rope: &RotaryEmbedding<T, B>,
        position_offset: usize,
        kv_cache: Option<&mut KvCache<T, B>>,
        prebuilt_mask: Option<&Var<T, B>>,
    ) -> Result<Var<T, B>, ModuleError<B::Error>> {
        self.forward_with_mask_and_scale(x, rope, position_offset, kv_cache, prebuilt_mask, 1.0)
    }

    /// Run self-attention + residual and MLP + residual with an explicit
    /// multiplicative attention scale factor (`1.0` = standard `1 / sqrt(d_head)`).
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] on shape mismatch or backend failure.
    pub fn forward_with_mask_and_scale(
        &self,
        x: &Var<T, B>,
        rope: &RotaryEmbedding<T, B>,
        position_offset: usize,
        kv_cache: Option<&mut KvCache<T, B>>,
        prebuilt_mask: Option<&Var<T, B>>,
        attn_scale_multiplier: f64,
    ) -> Result<Var<T, B>, ModuleError<B::Error>> {
        let attn_out = self.forward_attn_delta_with_scale(
            x,
            rope,
            position_offset,
            kv_cache,
            prebuilt_mask,
            attn_scale_multiplier,
        )?;
        let h = coeus_autograd::add(x, &attn_out)?;
        let mlp_out = self.forward_mlp_delta(&h)?;
        Ok(coeus_autograd::add(&h, &mlp_out)?)
    }

    /// Run self-attention + residual and MLP/MoE + residual with explicit attention scale,
    /// returning optional MoH/MoE auxiliary losses and stability metrics.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] on shape mismatch or backend failure.
    #[allow(clippy::type_complexity)]
    pub fn forward_with_mask_scale_and_aux(
        &self,
        x: &Var<T, B>,
        rope: &RotaryEmbedding<T, B>,
        position_offset: usize,
        kv_cache: Option<&mut KvCache<T, B>>,
        prebuilt_mask: Option<&Var<T, B>>,
        attn_scale_multiplier: f64,
    ) -> Result<(Var<T, B>, BlockRoutingAux<T, B>), ModuleError<B::Error>> {
        self.forward_with_mask_scale_bidir_and_aux(
            x,
            rope,
            position_offset,
            kv_cache,
            prebuilt_mask,
            attn_scale_multiplier,
            None,
        )
    }

    /// Variant of [`Self::forward_with_mask_scale_and_aux`] supporting optional
    /// block-causal / intra-block bidirectional masking `Some((prefix_len, block_size))`.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] on shape mismatch or backend failure.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn forward_with_mask_scale_bidir_and_aux(
        &self,
        x: &Var<T, B>,
        rope: &RotaryEmbedding<T, B>,
        position_offset: usize,
        kv_cache: Option<&mut KvCache<T, B>>,
        prebuilt_mask: Option<&Var<T, B>>,
        attn_scale_multiplier: f64,
        block_bidir: Option<(usize, usize)>,
    ) -> Result<(Var<T, B>, BlockRoutingAux<T, B>), ModuleError<B::Error>> {
        let (attn_out, moh_dec) = self.forward_attn_delta_with_scale_bidir_and_aux(
            x,
            rope,
            position_offset,
            kv_cache,
            prebuilt_mask,
            attn_scale_multiplier,
            block_bidir,
        )?;
        let h = coeus_autograd::add(x, &attn_out)?;
        let (mlp_out, moe_out) = self.forward_mlp_delta_with_aux(&h)?;
        let out = coeus_autograd::add(&h, &mlp_out)?;
        let aux = Self::combine_routing_aux(moh_dec, moe_out)?;
        Ok((out, aux))
    }

    pub(crate) fn combine_routing_aux(
        moh_dec: Option<MohHeadDecision<T, B>>,
        moe_out: Option<MoeOutput<T, B>>,
    ) -> Result<BlockRoutingAux<T, B>, ModuleError<B::Error>> {
        let mut aux = BlockRoutingAux::default();
        if let Some(m) = moh_dec {
            aux.moh_balance_loss = Some(m.balance_loss);
            aux.router_z_loss = Some(m.z_loss);
            aux.moh_active_head_ratio = Some(m.active_head_ratio);
            aux.moh_slot_loads = Some(m.metrics.slot_loads);
        }
        if let Some(e) = moe_out {
            aux.moe_balance_loss = Some(e.balance_loss);
            aux.router_z_loss = Some(match aux.router_z_loss.take() {
                Some(prev) => coeus_autograd::add(&prev, &e.z_loss)?,
                None => e.z_loss,
            });
            aux.moe_slot_loads = Some(e.metrics.slot_loads);
            aux.moe_load_cv = Some(e.metrics.load_cv);
            aux.moe_routing_entropy = Some(e.metrics.entropy);
        }
        Ok(aux)
    }

    /// Compute only the pre-normed self-attention delta `attn(input_layernorm(x))`
    /// with an explicit multiplicative attention scale factor and optional MoH routing.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] on shape mismatch or backend failure.
    #[allow(clippy::type_complexity)]
    pub fn forward_attn_delta_with_scale_and_aux(
        &self,
        x: &Var<T, B>,
        rope: &RotaryEmbedding<T, B>,
        position_offset: usize,
        kv_cache: Option<&mut KvCache<T, B>>,
        prebuilt_mask: Option<&Var<T, B>>,
        attn_scale_multiplier: f64,
    ) -> Result<(Var<T, B>, Option<MohHeadDecision<T, B>>), ModuleError<B::Error>> {
        self.forward_attn_delta_with_scale_bidir_and_aux(
            x,
            rope,
            position_offset,
            kv_cache,
            prebuilt_mask,
            attn_scale_multiplier,
            None,
        )
    }

    /// Variant of [`Self::forward_attn_delta_with_scale_and_aux`] supporting optional
    /// block-causal / intra-block bidirectional masking `Some((prefix_len, block_size))`.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] on shape mismatch or backend failure.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn forward_attn_delta_with_scale_bidir_and_aux(
        &self,
        x: &Var<T, B>,
        rope: &RotaryEmbedding<T, B>,
        position_offset: usize,
        kv_cache: Option<&mut KvCache<T, B>>,
        prebuilt_mask: Option<&Var<T, B>>,
        attn_scale_multiplier: f64,
        block_bidir: Option<(usize, usize)>,
    ) -> Result<(Var<T, B>, Option<MohHeadDecision<T, B>>), ModuleError<B::Error>> {
        let normed = self.input_layernorm.forward(x)?;
        if self.attn_q_lora.is_some()
            || self.attn_k_lora.is_some()
            || self.attn_v_lora.is_some()
            || self.attn_o_lora.is_some()
        {
            if block_bidir.is_some() {
                return Err(ModuleError::Backend {
                    module: "DecoderBlock",
                    source: coeus_core::BackendError::Storage {
                        operation: "forward_attn_delta_with_scale_bidir_and_aux",
                        reason: "block-bidirectional masking is not supported with LoRA attention"
                            .to_owned(),
                    }
                    .into(),
                });
            }
            let out = self.forward_attn_with_lora(
                &normed,
                rope,
                position_offset,
                kv_cache,
                prebuilt_mask,
            )?;
            Ok((out, None))
        } else if let Some(ref gate) = self.moh_gate {
            let dec = gate.compute_head_weights(&normed)?;
            let routed_tier = gate
                .config
                .routed_tier(self.self_attn.n_heads, self.self_attn.n_kv_heads);
            let out = self
                .self_attn
                .forward_with_rope_cache_mask_scale_head_weights_tier_and_block_bidir(
                    &normed,
                    rope,
                    position_offset,
                    kv_cache,
                    prebuilt_mask,
                    attn_scale_multiplier,
                    Some(&dec.head_weights),
                    routed_tier,
                    block_bidir,
                )?;
            Ok((out, Some(dec)))
        } else {
            let out = self
                .self_attn
                .forward_with_rope_cache_mask_scale_head_weights_tier_and_block_bidir(
                    &normed,
                    rope,
                    position_offset,
                    kv_cache,
                    prebuilt_mask,
                    attn_scale_multiplier,
                    None,
                    None,
                    block_bidir,
                )?;
            Ok((out, None))
        }
    }

    /// Compute only the pre-normed self-attention delta `attn(input_layernorm(x))`
    /// with an explicit multiplicative attention scale factor.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] on shape mismatch or backend failure.
    pub fn forward_attn_delta_with_scale(
        &self,
        x: &Var<T, B>,
        rope: &RotaryEmbedding<T, B>,
        position_offset: usize,
        kv_cache: Option<&mut KvCache<T, B>>,
        prebuilt_mask: Option<&Var<T, B>>,
        attn_scale_multiplier: f64,
    ) -> Result<Var<T, B>, ModuleError<B::Error>> {
        self.forward_attn_delta_with_scale_and_aux(
            x,
            rope,
            position_offset,
            kv_cache,
            prebuilt_mask,
            attn_scale_multiplier,
        )
        .map(|(out, _)| out)
    }

    /// Compute only the pre-normed SwiGLU MLP / Sparse MoE delta with optional MoE aux output.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] on shape mismatch or backend failure.
    #[allow(clippy::type_complexity)]
    pub fn forward_mlp_delta_with_aux(
        &self,
        h: &Var<T, B>,
    ) -> Result<(Var<T, B>, Option<MoeOutput<T, B>>), ModuleError<B::Error>> {
        let normed2 = self.post_attention_layernorm.forward(h)?;
        if let Some(ref moe) = self.moe {
            let out = moe.forward_with_aux(&normed2)?;
            let y = out.output.clone();
            Ok((y, Some(out)))
        } else {
            Ok((self.mlp.forward(&normed2)?, None))
        }
    }

    /// Compute only the pre-normed SwiGLU MLP / Sparse MoE delta.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] on shape mismatch or backend failure.
    pub fn forward_mlp_delta(&self, h: &Var<T, B>) -> Result<Var<T, B>, ModuleError<B::Error>> {
        self.forward_mlp_delta_with_aux(h).map(|(out, _)| out)
    }

    /// Compute the pre-normed read-only Shared-KV attention delta
    /// `attn_shared_kv(input_layernorm(x), shared_cache)` without mutating `shared_cache`.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] if `shared_cache` is empty, shapes disagree, or backend ops fail.
    pub fn forward_attn_shared_kv_delta(
        &self,
        x: &Var<T, B>,
        rope: &RotaryEmbedding<T, B>,
        position_offset: usize,
        positions: Option<&[usize]>,
        shared_cache: &KvCache<T, B>,
        attn_scale_multiplier: f64,
    ) -> Result<Var<T, B>, ModuleError<B::Error>>
    where
        B: coeus_ops::EmbeddingOps<T>,
    {
        self.forward_attn_shared_kv_delta_batch_row(
            x,
            rope,
            position_offset,
            positions,
            shared_cache,
            None,
            attn_scale_multiplier,
        )
    }

    /// Variant of [`Self::forward_attn_shared_kv_delta_batch_row`] returning optional
    /// MoH routing metadata and executing sparse KV-head skipping during single-token decode.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] if `shared_cache` is empty, `kv_batch_idx` is out
    /// of bounds, shapes disagree, or backend ops fail.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn forward_attn_shared_kv_delta_batch_row_and_aux(
        &self,
        x: &Var<T, B>,
        rope: &RotaryEmbedding<T, B>,
        position_offset: usize,
        positions: Option<&[usize]>,
        shared_cache: &KvCache<T, B>,
        kv_batch_idx: Option<usize>,
        attn_scale_multiplier: f64,
    ) -> Result<(Var<T, B>, Option<MohHeadDecision<T, B>>), ModuleError<B::Error>>
    where
        B: coeus_ops::EmbeddingOps<T>,
    {
        self.forward_attn_shared_kv_delta_batch_row_bidir_and_aux(
            x,
            rope,
            position_offset,
            positions,
            shared_cache,
            kv_batch_idx,
            attn_scale_multiplier,
            None,
        )
    }

    /// Variant of [`Self::forward_attn_shared_kv_delta_batch_row_and_aux`] supporting
    /// optional block-causal / intra-block bidirectional masking `Some((prefix_len, block_size))`.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] if `shared_cache` is empty, `kv_batch_idx` is out
    /// of bounds, shapes disagree, or backend ops fail.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn forward_attn_shared_kv_delta_batch_row_bidir_and_aux(
        &self,
        x: &Var<T, B>,
        rope: &RotaryEmbedding<T, B>,
        position_offset: usize,
        positions: Option<&[usize]>,
        shared_cache: &KvCache<T, B>,
        kv_batch_idx: Option<usize>,
        attn_scale_multiplier: f64,
        block_bidir: Option<(usize, usize)>,
    ) -> Result<(Var<T, B>, Option<MohHeadDecision<T, B>>), ModuleError<B::Error>>
    where
        B: coeus_ops::EmbeddingOps<T>,
    {
        self.forward_attn_shared_kv_delta_batch_row_bidir_mask_and_aux(
            x,
            rope,
            position_offset,
            positions,
            shared_cache,
            kv_batch_idx,
            attn_scale_multiplier,
            block_bidir,
            None,
        )
    }

    /// Variant of [`Self::forward_attn_shared_kv_delta_batch_row_bidir_and_aux`] accepting
    /// an optional reusable `prebuilt_mask` for per-forward mask sharing.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] if `shared_cache` is empty, `kv_batch_idx` is out
    /// of bounds, shapes disagree, or backend ops fail.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn forward_attn_shared_kv_delta_batch_row_bidir_mask_and_aux(
        &self,
        x: &Var<T, B>,
        rope: &RotaryEmbedding<T, B>,
        position_offset: usize,
        positions: Option<&[usize]>,
        shared_cache: &KvCache<T, B>,
        kv_batch_idx: Option<usize>,
        attn_scale_multiplier: f64,
        block_bidir: Option<(usize, usize)>,
        prebuilt_mask: Option<&Var<T, B>>,
    ) -> Result<(Var<T, B>, Option<MohHeadDecision<T, B>>), ModuleError<B::Error>>
    where
        B: coeus_ops::EmbeddingOps<T>,
    {
        let normed = self.input_layernorm.forward(x)?;
        if let Some(ref gate) = self.moh_gate {
            let dec = gate.compute_head_weights(&normed)?;
            let sh = normed.tensor.shape();
            let out = if !coeus_autograd::is_grad_enabled()
                && block_bidir.is_none()
                && sh.len() == 3
                && sh[0] == 1
                && sh[1] == 1
                && positions.is_none()
                && kv_batch_idx.is_none()
                && matches!(shared_cache.policy(), KvCachePolicy::Full)
                && !shared_cache.is_cache_relative_rope()
                && position_offset.saturating_add(1) >= shared_cache.total_seen()
                && dec.active_kv_groups.len() < self.self_attn.n_kv_heads
                && !dec.active_kv_groups.is_empty()
            {
                let routed_tier = gate
                    .config
                    .routed_tier(self.self_attn.n_heads, self.self_attn.n_kv_heads);
                sparse_shared_kv_single_token_decode_tiered(
                    &self.self_attn,
                    &normed,
                    rope,
                    position_offset,
                    shared_cache,
                    attn_scale_multiplier,
                    &dec.active_kv_groups,
                    &dec.single_token_head_weights,
                    routed_tier,
                )?
            } else {
                self.self_attn
                    .forward_with_rope_shared_kv_batch_row_head_weights_tier_block_bidir_and_mask(
                        &normed,
                        rope,
                        position_offset,
                        positions,
                        shared_cache,
                        kv_batch_idx,
                        attn_scale_multiplier,
                        Some(&dec.head_weights),
                        gate.config
                            .routed_tier(self.self_attn.n_heads, self.self_attn.n_kv_heads),
                        block_bidir,
                        prebuilt_mask,
                    )?
            };
            Ok((out, Some(dec)))
        } else {
            let out = self
                .self_attn
                .forward_with_rope_shared_kv_batch_row_head_weights_tier_block_bidir_and_mask(
                    &normed,
                    rope,
                    position_offset,
                    positions,
                    shared_cache,
                    kv_batch_idx,
                    attn_scale_multiplier,
                    None,
                    None,
                    block_bidir,
                    prebuilt_mask,
                )?;
            Ok((out, None))
        }
    }

    /// Variant of [`Self::forward_attn_shared_kv_delta`] restricting attention
    /// to batch row `kv_batch_idx` of a multi-batch `shared_cache`.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] if `shared_cache` is empty, `kv_batch_idx` is out
    /// of bounds, shapes disagree, or backend ops fail.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_attn_shared_kv_delta_batch_row(
        &self,
        x: &Var<T, B>,
        rope: &RotaryEmbedding<T, B>,
        position_offset: usize,
        positions: Option<&[usize]>,
        shared_cache: &KvCache<T, B>,
        kv_batch_idx: Option<usize>,
        attn_scale_multiplier: f64,
    ) -> Result<Var<T, B>, ModuleError<B::Error>>
    where
        B: coeus_ops::EmbeddingOps<T>,
    {
        self.forward_attn_shared_kv_delta_batch_row_and_aux(
            x,
            rope,
            position_offset,
            positions,
            shared_cache,
            kv_batch_idx,
            attn_scale_multiplier,
        )
        .map(|(out, _)| out)
    }

    /// Run a full decoder block using read-only Shared-KV attention and return MoH/MoE aux.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] if `shared_cache` is empty, shapes disagree, or backend ops fail.
    #[allow(clippy::type_complexity)]
    pub fn forward_with_shared_kv_and_aux(
        &self,
        x: &Var<T, B>,
        rope: &RotaryEmbedding<T, B>,
        position_offset: usize,
        positions: Option<&[usize]>,
        shared_cache: &KvCache<T, B>,
        attn_scale_multiplier: f64,
    ) -> Result<(Var<T, B>, BlockRoutingAux<T, B>), ModuleError<B::Error>>
    where
        B: coeus_ops::EmbeddingOps<T>,
    {
        self.forward_with_shared_kv_bidir_and_aux(
            x,
            rope,
            position_offset,
            positions,
            shared_cache,
            attn_scale_multiplier,
            None,
        )
    }

    /// Variant of [`Self::forward_with_shared_kv_and_aux`] supporting optional
    /// block-causal / intra-block bidirectional masking `Some((prefix_len, block_size))`.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] if `shared_cache` is empty, shapes disagree, or backend ops fail.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn forward_with_shared_kv_bidir_and_aux(
        &self,
        x: &Var<T, B>,
        rope: &RotaryEmbedding<T, B>,
        position_offset: usize,
        positions: Option<&[usize]>,
        shared_cache: &KvCache<T, B>,
        attn_scale_multiplier: f64,
        block_bidir: Option<(usize, usize)>,
    ) -> Result<(Var<T, B>, BlockRoutingAux<T, B>), ModuleError<B::Error>>
    where
        B: coeus_ops::EmbeddingOps<T>,
    {
        self.forward_with_shared_kv_bidir_mask_and_aux(
            x,
            rope,
            position_offset,
            positions,
            shared_cache,
            attn_scale_multiplier,
            block_bidir,
            None,
        )
    }

    /// Variant of [`Self::forward_with_shared_kv_bidir_and_aux`] accepting an
    /// optional reusable `prebuilt_mask` for per-forward mask sharing.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] if `shared_cache` is empty, shapes disagree, or backend ops fail.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn forward_with_shared_kv_bidir_mask_and_aux(
        &self,
        x: &Var<T, B>,
        rope: &RotaryEmbedding<T, B>,
        position_offset: usize,
        positions: Option<&[usize]>,
        shared_cache: &KvCache<T, B>,
        attn_scale_multiplier: f64,
        block_bidir: Option<(usize, usize)>,
        prebuilt_mask: Option<&Var<T, B>>,
    ) -> Result<(Var<T, B>, BlockRoutingAux<T, B>), ModuleError<B::Error>>
    where
        B: coeus_ops::EmbeddingOps<T>,
    {
        let (attn_out, moh_dec) = self.forward_attn_shared_kv_delta_batch_row_bidir_mask_and_aux(
            x,
            rope,
            position_offset,
            positions,
            shared_cache,
            None,
            attn_scale_multiplier,
            block_bidir,
            prebuilt_mask,
        )?;
        let h = coeus_autograd::add(x, &attn_out)?;
        let (mlp_out, moe_out) = self.forward_mlp_delta_with_aux(&h)?;
        let out = coeus_autograd::add(&h, &mlp_out)?;
        let aux = Self::combine_routing_aux(moh_dec, moe_out)?;
        Ok((out, aux))
    }

    /// Run a full decoder block using read-only Shared-KV attention (zero cache mutation).
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] if `shared_cache` is empty, shapes disagree, or backend ops fail.
    pub fn forward_with_shared_kv(
        &self,
        x: &Var<T, B>,
        rope: &RotaryEmbedding<T, B>,
        position_offset: usize,
        positions: Option<&[usize]>,
        shared_cache: &KvCache<T, B>,
        attn_scale_multiplier: f64,
    ) -> Result<Var<T, B>, ModuleError<B::Error>>
    where
        B: coeus_ops::EmbeddingOps<T>,
    {
        let attn_out = self.forward_attn_shared_kv_delta(
            x,
            rope,
            position_offset,
            positions,
            shared_cache,
            attn_scale_multiplier,
        )?;
        let h = coeus_autograd::add(x, &attn_out)?;
        let mlp_out = self.forward_mlp_delta(&h)?;
        Ok(coeus_autograd::add(&h, &mlp_out)?)
    }

    /// Set `requires_grad` on all base parameters in this decoder block
    /// (used for adapter-first recovery staging).
    ///
    /// # Errors
    ///
    /// Returns an error string if creating gradient buffers fails.
    pub fn set_base_requires_grad(&mut self, requires_grad: bool) -> Result<(), String> {
        self.set_backbone_inner(requires_grad, true)
    }

    /// Freeze or unfreeze dense/shared backbone weights inside this block while
    /// preserving `moh_gate` and MoE router + routed experts + `routed_scale`
    /// in their current `requires_grad` state.
    ///
    /// Assumes no block-level LoRA adapters are attached (e.g., `LoopedCausalLm`,
    /// whose `loop_adapters` live outside `DecoderBlock`).
    ///
    /// # Errors
    ///
    /// Returns an error string if updating gradient state fails.
    pub fn set_dense_backbone_requires_grad(&mut self, requires_grad: bool) -> Result<(), String> {
        self.set_backbone_inner(requires_grad, false)
    }

    fn set_backbone_inner(
        &mut self,
        requires_grad: bool,
        include_routing: bool,
    ) -> Result<(), String> {
        let set_var = |v: &mut Var<T, B>| -> Result<(), String> {
            *v = Var::new(v.tensor.clone(), requires_grad).map_err(|e| e.to_string())?;
            Ok(())
        };
        set_var(&mut self.input_layernorm.weight)?;
        for lin in [
            &mut self.self_attn.q_proj,
            &mut self.self_attn.k_proj,
            &mut self.self_attn.v_proj,
            &mut self.self_attn.o_proj,
        ] {
            set_var(&mut lin.weight)?;
            if let Some(ref mut b) = lin.bias {
                set_var(b)?;
            }
        }
        if let Some(ref mut qn) = self.self_attn.q_norm {
            set_var(&mut qn.weight)?;
        }
        if let Some(ref mut kn) = self.self_attn.k_norm {
            set_var(&mut kn.weight)?;
        }
        if include_routing {
            if let Some(ref mut moh) = self.moh_gate {
                moh.set_requires_grad(requires_grad)?;
            }
        }
        set_var(&mut self.post_attention_layernorm.weight)?;
        for l in [
            &mut self.attn_q_lora,
            &mut self.attn_k_lora,
            &mut self.attn_v_lora,
            &mut self.attn_o_lora,
        ]
        .into_iter()
        .flatten()
        {
            set_var(&mut l.lora_a)?;
            set_var(&mut l.lora_b)?;
            if let Some(ref mut mag) = l.lora_magnitude {
                set_var(mag)?;
            }
        }
        for proj in [
            &mut self.mlp.gate_proj,
            &mut self.mlp.up_proj,
            &mut self.mlp.down_proj,
        ] {
            match proj {
                MaybeLoraLinear::Base(ref mut lin) => {
                    set_var(&mut lin.weight)?;
                    if let Some(ref mut b) = lin.bias {
                        set_var(b)?;
                    }
                }
                MaybeLoraLinear::Lora(ref mut l) => {
                    set_var(&mut l.lora_a)?;
                    set_var(&mut l.lora_b)?;
                    if let Some(ref mut mag) = l.lora_magnitude {
                        set_var(mag)?;
                    }
                }
            }
        }
        if let Some(ref mut moe) = self.moe {
            if include_routing {
                moe.set_requires_grad(requires_grad)?;
            } else {
                moe.set_shared_requires_grad(requires_grad)?;
            }
        }
        Ok(())
    }

    fn forward_attn_with_lora(
        &self,
        x: &Var<T, B>,
        rope: &RotaryEmbedding<T, B>,
        position_offset: usize,
        kv_cache: Option<&mut KvCache<T, B>>,
        prebuilt_mask: Option<&Var<T, B>>,
    ) -> Result<Var<T, B>, ModuleError<B::Error>> {
        let shape = x.tensor.shape();
        let batch = shape[0];
        let seq_q = shape[1];
        let attn = &self.self_attn;
        let n_rep = attn.n_heads / attn.n_kv_heads;

        let q = match self.attn_q_lora {
            Some(ref l) => l.forward(x)?,
            None => attn.q_proj.forward(x)?,
        };
        let k = match self.attn_k_lora {
            Some(ref l) => l.forward(x)?,
            None => attn.k_proj.forward(x)?,
        };
        let v = match self.attn_v_lora {
            Some(ref l) => l.forward(x)?,
            None => attn.v_proj.forward(x)?,
        };

        let mut q = coeus_autograd::reshape(&q, [batch, seq_q, attn.n_heads, attn.d_head])?;
        let mut k = coeus_autograd::reshape(&k, [batch, seq_q, attn.n_kv_heads, attn.d_head])?;
        let v = coeus_autograd::reshape(&v, [batch, seq_q, attn.n_kv_heads, attn.d_head])?;
        if let Some(ref qn) = attn.q_norm {
            q = qn.forward(&q)?;
        }
        if let Some(ref kn) = attn.k_norm {
            k = kn.forward(&k)?;
        }

        let q = rope.forward_with_offset(&q, position_offset)?;
        let k = rope.forward_with_offset(&k, position_offset)?;

        let q_h = coeus_autograd::permute(&q, &[0, 2, 1, 3])?;
        let k_h = coeus_autograd::permute(&k, &[0, 2, 1, 3])?;
        let v_h = coeus_autograd::permute(&v, &[0, 2, 1, 3])?;

        let (k_full, v_full, seq_k) = if let Some(cache) = kv_cache {
            let (kc, vc) = cache.append(&k_h.tensor, &v_h.tensor)?;
            let sk = kc.shape()[2];
            (Var::new(kc, false)?, Var::new(vc, false)?, sk)
        } else {
            let sk = k_h.tensor.shape()[2];
            (k_h, v_h, sk)
        };

        let (k_rep, v_rep) = if n_rep == 1 {
            (k_full, v_full)
        } else {
            let owned_zeros;
            let zeros_t = if let Some(cached) = attn.repeat_zeros_tensor() {
                cached
            } else {
                let backend = B::default();
                owned_zeros = Tensor::zeros_on([1, 1, n_rep, 1, 1], &backend)?;
                &owned_zeros
            };
            let zeros = Var::new(zeros_t.clone(), false)?;
            let ke =
                coeus_autograd::reshape(&k_full, [batch, attn.n_kv_heads, 1, seq_k, attn.d_head])?;
            let ve =
                coeus_autograd::reshape(&v_full, [batch, attn.n_kv_heads, 1, seq_k, attn.d_head])?;
            let kr = coeus_autograd::reshape(
                &coeus_autograd::add(&ke, &zeros)?,
                [batch, attn.n_heads, seq_k, attn.d_head],
            )?;
            let vr = coeus_autograd::reshape(
                &coeus_autograd::add(&ve, &zeros)?,
                [batch, attn.n_heads, seq_k, attn.d_head],
            )?;
            (kr, vr)
        };

        let q_flat = coeus_autograd::reshape(&q_h, [batch * attn.n_heads, seq_q, attn.d_head])?;
        let k_flat = coeus_autograd::reshape(&k_rep, [batch * attn.n_heads, seq_k, attn.d_head])?;
        let v_flat = coeus_autograd::reshape(&v_rep, [batch * attn.n_heads, seq_k, attn.d_head])?;
        let scale = attn.scale();

        if position_offset.checked_add(seq_q) != Some(seq_k) {
            return Err(ModuleError::ShapeMismatch {
                module: "DecoderBlock",
                parameter: "position_offset + seq_q vs seq_k",
                expected: vec![seq_k],
                actual: vec![position_offset.saturating_add(seq_q)],
            });
        }

        let attn_out = if seq_q == 1 && seq_k >= 1 {
            B::sdp_attention_dispatch(&q_flat, &k_flat, &v_flat, scale, false)?
        } else if position_offset == 0 && seq_q == seq_k {
            B::sdp_attention_dispatch(&q_flat, &k_flat, &v_flat, scale, true)?
        } else {
            let backend = B::default();
            let scale_t = Var::new(attn.scale_tensor().clone(), false)?;
            let q_scaled = coeus_autograd::mul(&q_flat, &scale_t)?;
            let k_t = coeus_autograd::permute(&k_flat, &[0, 2, 1])?;
            let mut scores = coeus_autograd::matmul(&q_scaled, &k_t)?;
            let owned_mask;
            let mask_var = if let Some(m) = prebuilt_mask {
                m
            } else {
                let mut mask_vals = vec![T::ZERO; seq_q * seq_k];
                let neg_inf = <T as FloatElement>::from_f64(f64::NEG_INFINITY);
                for qi in 0..seq_q {
                    let max_key = position_offset + qi;
                    for ki in 0..seq_k {
                        if ki > max_key {
                            mask_vals[qi * seq_k + ki] = neg_inf;
                        }
                    }
                }
                owned_mask = Var::new(
                    Tensor::from_slice_on([1, seq_q, seq_k], &mask_vals, &backend)?,
                    false,
                )?;
                &owned_mask
            };
            scores = coeus_autograd::add(&scores, mask_var)?;
            let probs = coeus_autograd::softmax(&scores, 2)?;
            coeus_autograd::matmul(&probs, &v_flat)?
        };
        let merged_split =
            coeus_autograd::reshape(&attn_out, [batch, attn.n_heads, seq_q, attn.d_head])?;
        let merged_perm = coeus_autograd::permute(&merged_split, &[0, 2, 1, 3])?;
        let merged =
            coeus_autograd::reshape(&merged_perm, [batch, seq_q, attn.n_heads * attn.d_head])?;

        match self.attn_o_lora {
            Some(ref l) => l.forward(&merged),
            None => attn.o_proj.forward(&merged),
        }
    }

    /// Freeze base weights and inject LoRA adapters on configured target projections.
    ///
    /// # Errors
    ///
    /// Returns [`coeus_nn::init::InitializationError`] if LoRA rank is zero, MoH/MoE is
    /// already active on this block, or init fails.
    pub fn inject_lora(
        &mut self,
        cfg: &LoraConfig,
        layer_idx: usize,
        seed: u64,
    ) -> Result<(), coeus_nn::init::InitializationError<B::Error>>
    where
        B: coeus_ops::RandomInitOps<T>,
    {
        if self.moh_gate.is_some() || self.moe.is_some() {
            return Err(coeus_nn::init::InitializationError::InvalidFan {
                parameter: "lora_on_moh_or_moe_block",
                value: 0,
            });
        }
        let base_seed = seed.wrapping_add((layer_idx as u64).wrapping_mul(31));
        // Freeze norms when LoRA is injected.
        self.input_layernorm.weight = Var::new(self.input_layernorm.weight.tensor.clone(), false)?;
        self.post_attention_layernorm.weight =
            Var::new(self.post_attention_layernorm.weight.tensor.clone(), false)?;
        if let Some(ref mut qn) = self.self_attn.q_norm {
            qn.weight = Var::new(qn.weight.tensor.clone(), false)?;
        }
        if let Some(ref mut kn) = self.self_attn.k_norm {
            kn.weight = Var::new(kn.weight.tensor.clone(), false)?;
        }
        self.self_attn.q_proj.weight =
            Var::new(self.self_attn.q_proj.weight.tensor.clone(), false)?;
        self.self_attn.k_proj.weight =
            Var::new(self.self_attn.k_proj.weight.tensor.clone(), false)?;
        self.self_attn.v_proj.weight =
            Var::new(self.self_attn.v_proj.weight.tensor.clone(), false)?;
        self.self_attn.o_proj.weight =
            Var::new(self.self_attn.o_proj.weight.tensor.clone(), false)?;
        if let Some(ref b) = self.self_attn.q_proj.bias {
            self.self_attn.q_proj.bias = Some(Var::new(b.tensor.clone(), false)?);
        }
        if let Some(ref b) = self.self_attn.k_proj.bias {
            self.self_attn.k_proj.bias = Some(Var::new(b.tensor.clone(), false)?);
        }
        if let Some(ref b) = self.self_attn.v_proj.bias {
            self.self_attn.v_proj.bias = Some(Var::new(b.tensor.clone(), false)?);
        }
        // Freeze MLP base weights too so unwrapped projections never allocate grads.
        for proj in [
            &mut self.mlp.gate_proj,
            &mut self.mlp.up_proj,
            &mut self.mlp.down_proj,
        ] {
            if let MaybeLoraLinear::Base(ref mut lin) = proj {
                lin.weight = Var::new(lin.weight.tensor.clone(), false)?;
                if let Some(ref b) = lin.bias {
                    lin.bias = Some(Var::new(b.tensor.clone(), false)?);
                }
            }
        }
        if cfg.matches_target("q_proj") {
            self.attn_q_lora = Some(LoraLinear::from_linear_with_dora(
                self.self_attn.q_proj.clone(),
                cfg.rank,
                cfg.alpha,
                cfg.dropout,
                cfg.use_dora,
                base_seed,
            )?);
        }
        if cfg.matches_target("k_proj") {
            self.attn_k_lora = Some(LoraLinear::from_linear_with_dora(
                self.self_attn.k_proj.clone(),
                cfg.rank,
                cfg.alpha,
                cfg.dropout,
                cfg.use_dora,
                base_seed.wrapping_add(1),
            )?);
        }
        if cfg.matches_target("v_proj") {
            self.attn_v_lora = Some(LoraLinear::from_linear_with_dora(
                self.self_attn.v_proj.clone(),
                cfg.rank,
                cfg.alpha,
                cfg.dropout,
                cfg.use_dora,
                base_seed.wrapping_add(2),
            )?);
        }
        if cfg.matches_target("o_proj") {
            self.attn_o_lora = Some(LoraLinear::from_linear_with_dora(
                self.self_attn.o_proj.clone(),
                cfg.rank,
                cfg.alpha,
                cfg.dropout,
                cfg.use_dora,
                base_seed.wrapping_add(3),
            )?);
        }
        if cfg.matches_target("gate_proj") {
            self.mlp
                .gate_proj
                .inject_lora(cfg, base_seed.wrapping_add(4))?;
        }
        if cfg.matches_target("up_proj") {
            self.mlp
                .up_proj
                .inject_lora(cfg, base_seed.wrapping_add(5))?;
        }
        if cfg.matches_target("down_proj") {
            self.mlp
                .down_proj
                .inject_lora(cfg, base_seed.wrapping_add(6))?;
        }
        Ok(())
    }

    /// Enable or disable all LoRA adapters in this block.
    pub fn set_adapters_enabled(&mut self, enabled: bool) {
        if let Some(ref mut l) = self.attn_q_lora {
            l.set_enabled(enabled);
        }
        if let Some(ref mut l) = self.attn_k_lora {
            l.set_enabled(enabled);
        }
        if let Some(ref mut l) = self.attn_v_lora {
            l.set_enabled(enabled);
        }
        if let Some(ref mut l) = self.attn_o_lora {
            l.set_enabled(enabled);
        }
        self.mlp.gate_proj.set_adapter_enabled(enabled);
        self.mlp.up_proj.set_adapter_enabled(enabled);
        self.mlp.down_proj.set_adapter_enabled(enabled);
    }

    /// Enable per-step DoRA denominator caching across all adapters in this block.
    pub fn begin_dora_cache(&self) {
        for opt in [
            self.attn_q_lora.as_ref(),
            self.attn_k_lora.as_ref(),
            self.attn_v_lora.as_ref(),
            self.attn_o_lora.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            opt.begin_dora_cache();
        }
        self.mlp.gate_proj.begin_dora_cache();
        self.mlp.up_proj.begin_dora_cache();
        self.mlp.down_proj.begin_dora_cache();
    }

    /// Disable per-step DoRA denominator caching across all adapters in this block.
    pub fn end_dora_cache(&self) {
        for opt in [
            self.attn_q_lora.as_ref(),
            self.attn_k_lora.as_ref(),
            self.attn_v_lora.as_ref(),
            self.attn_o_lora.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            opt.end_dora_cache();
        }
        self.mlp.gate_proj.end_dora_cache();
        self.mlp.up_proj.end_dora_cache();
        self.mlp.down_proj.end_dora_cache();
    }

    /// Drop any cached DoRA denominators across all adapters in this block.
    pub fn clear_dora_cache(&self) {
        for opt in [
            self.attn_q_lora.as_ref(),
            self.attn_k_lora.as_ref(),
            self.attn_v_lora.as_ref(),
            self.attn_o_lora.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            opt.clear_dora_cache();
        }
        self.mlp.gate_proj.clear_dora_cache();
        self.mlp.up_proj.clear_dora_cache();
        self.mlp.down_proj.clear_dora_cache();
    }

    /// Merge all LoRA adapters in this block into their base weights.
    ///
    /// # Errors
    ///
    /// Returns a backend error if matmul or add fails.
    pub fn merge_adapters(&mut self) -> Result<(), B::Error> {
        if let Some(mut l) = self.attn_q_lora.take() {
            l.merge_into_base()?;
            self.self_attn.q_proj = l.base;
        }
        if let Some(mut l) = self.attn_k_lora.take() {
            l.merge_into_base()?;
            self.self_attn.k_proj = l.base;
        }
        if let Some(mut l) = self.attn_v_lora.take() {
            l.merge_into_base()?;
            self.self_attn.v_proj = l.base;
        }
        if let Some(mut l) = self.attn_o_lora.take() {
            l.merge_into_base()?;
            self.self_attn.o_proj = l.base;
        }
        self.mlp.gate_proj.merge_adapter()?;
        self.mlp.up_proj.merge_adapter()?;
        self.mlp.down_proj.merge_adapter()?;
        Ok(())
    }

    /// Collect trainable named parameters (only LoRA A/B if LoRA is active, else all params).
    #[must_use]
    pub fn trainable_named_parameters(&self, layer_idx: usize) -> Vec<Parameter<T, B>> {
        let prefix = format!("model.layers.{layer_idx}");
        if self.has_lora() {
            let mut out = Vec::new();
            for (name, opt) in [
                ("self_attn.q_proj", &self.attn_q_lora),
                ("self_attn.k_proj", &self.attn_k_lora),
                ("self_attn.v_proj", &self.attn_v_lora),
                ("self_attn.o_proj", &self.attn_o_lora),
            ] {
                if let Some(l) = opt {
                    for p in l.named_parameters() {
                        out.push(p.with_prefix(&format!("{prefix}.{name}")));
                    }
                }
            }
            for (name, proj) in [
                ("mlp.gate_proj", &self.mlp.gate_proj),
                ("mlp.up_proj", &self.mlp.up_proj),
                ("mlp.down_proj", &self.mlp.down_proj),
            ] {
                if matches!(proj, MaybeLoraLinear::Lora(_)) {
                    out.extend(proj.named_parameters(&format!("{prefix}.{name}")));
                }
            }
            out
        } else {
            let mut out: Vec<Parameter<T, B>> = self
                .input_layernorm
                .named_parameters()
                .into_iter()
                .map(|p| p.with_prefix(&format!("{prefix}.input_layernorm")))
                .collect();
            out.extend(
                self.self_attn
                    .named_parameters_general()
                    .into_iter()
                    .map(|p| p.with_prefix(&format!("{prefix}.self_attn"))),
            );
            if let Some(ref moh) = self.moh_gate {
                out.extend(moh.named_parameters(&format!("{prefix}.self_attn.moh")));
            }
            out.extend(
                self.post_attention_layernorm
                    .named_parameters()
                    .into_iter()
                    .map(|p| p.with_prefix(&format!("{prefix}.post_attention_layernorm"))),
            );
            if let Some(ref moe) = self.moe {
                out.extend(moe.named_parameters(&format!("{prefix}.moe")));
            } else {
                out.extend(self.mlp.named_parameters(&format!("{prefix}.mlp")));
            }
            out
        }
    }

    /// Push mutable references to trainable [`Var`]s in canonical order matching
    /// [`Self::trainable_named_parameters`].
    pub fn push_trainable_vars_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Var<T, B>>) {
        if self.has_lora() {
            for l in [
                &mut self.attn_q_lora,
                &mut self.attn_k_lora,
                &mut self.attn_v_lora,
                &mut self.attn_o_lora,
            ]
            .into_iter()
            .flatten()
            {
                out.push(&mut l.lora_a);
                out.push(&mut l.lora_b);
                if let Some(ref mut mag) = l.lora_magnitude {
                    out.push(mag);
                }
            }
            for proj in [
                &mut self.mlp.gate_proj,
                &mut self.mlp.up_proj,
                &mut self.mlp.down_proj,
            ] {
                if matches!(proj, MaybeLoraLinear::Lora(_)) {
                    proj.push_trainable_vars_mut(out);
                }
            }
        } else {
            out.push(&mut self.input_layernorm.weight);
            for lin in [
                &mut self.self_attn.q_proj,
                &mut self.self_attn.k_proj,
                &mut self.self_attn.v_proj,
                &mut self.self_attn.o_proj,
            ] {
                out.push(&mut lin.weight);
                if let Some(ref mut b) = lin.bias {
                    out.push(b);
                }
            }
            if let Some(ref mut qn) = self.self_attn.q_norm {
                out.push(&mut qn.weight);
            }
            if let Some(ref mut kn) = self.self_attn.k_norm {
                out.push(&mut kn.weight);
            }
            if let Some(ref mut moh) = self.moh_gate {
                moh.push_trainable_vars_mut(out);
            }
            out.push(&mut self.post_attention_layernorm.weight);
            if let Some(ref mut moe) = self.moe {
                moe.push_trainable_vars_mut(out);
            } else {
                self.mlp.gate_proj.push_trainable_vars_mut(out);
                self.mlp.up_proj.push_trainable_vars_mut(out);
                self.mlp.down_proj.push_trainable_vars_mut(out);
            }
        }
    }

    /// Write updated trainable parameters back into this block (matching `trainable_named_parameters`).
    pub fn load_trainable_parameters(&mut self, params: &[Var<T, B>]) {
        if self.has_lora() {
            let mut cursor = 0;
            for l in [
                &mut self.attn_q_lora,
                &mut self.attn_k_lora,
                &mut self.attn_v_lora,
                &mut self.attn_o_lora,
            ]
            .into_iter()
            .flatten()
            {
                let n = l.parameters().len();
                l.load_parameters(&params[cursor..cursor + n]);
                cursor += n;
            }
            for proj in [
                &mut self.mlp.gate_proj,
                &mut self.mlp.up_proj,
                &mut self.mlp.down_proj,
            ] {
                if matches!(proj, MaybeLoraLinear::Lora(_)) {
                    let n = proj.parameters().len();
                    proj.load_parameters(&params[cursor..cursor + n]);
                    cursor += n;
                }
            }
        } else {
            let mut cursor = 0;
            let n1 = self.input_layernorm.parameters().len();
            self.input_layernorm
                .load_parameters(&params[cursor..cursor + n1]);
            cursor += n1;
            let sa = self.self_attn.parameters_general().len();
            self.self_attn
                .load_parameters_general(&params[cursor..cursor + sa]);
            cursor += sa;
            if let Some(ref mut moh) = self.moh_gate {
                let mn = moh.parameters().len();
                moh.load_parameters(&params[cursor..cursor + mn]);
                cursor += mn;
            }
            let n2 = self.post_attention_layernorm.parameters().len();
            self.post_attention_layernorm
                .load_parameters(&params[cursor..cursor + n2]);
            cursor += n2;
            if let Some(ref mut moe) = self.moe {
                let mn = moe.parameters().len();
                moe.load_parameters(&params[cursor..cursor + mn]);
            } else {
                let m = self.mlp.parameters().len();
                self.mlp.load_parameters(&params[cursor..cursor + m]);
            }
        }
    }
}

/// Final normalized hidden states paired with tapped intermediate decoder block outputs.
pub type HiddenWithTaps<T, B> = (Var<T, B>, Vec<Var<T, B>>);

/// Complete decoder-only causal language model (`Llama`, `Qwen2.5`, `Qwen3`).
#[derive(Clone)]
pub struct CausalLm<T: Float + FloatElement, B: coeus_ops::BackendOps<T> + Default = MoiraiBackend>
{
    /// Model architecture configuration.
    pub config: CausalLmConfig,
    /// Token embedding table (`[vocab_size, hidden_size]`).
    pub embed_tokens: Embedding<T, B>,
    /// Stack of decoder blocks.
    pub layers: Vec<DecoderBlock<T, B>>,
    /// Final RMSNorm layer.
    pub norm: RMSNorm<T, B>,
    /// Optional untied LM head (`None` when `tie_word_embeddings == true`).
    pub lm_head: Option<Linear<T, B>>,
    /// Shared RoPE frequency tables.
    pub rope: RotaryEmbedding<T, B>,
    /// Whether LoRA adapters have been injected (freezes base embeddings/norm/head).
    pub lora_active: bool,
    /// Active LoRA configuration when `lora_active == true`.
    pub lora_config: Option<LoraConfig>,
}

impl<
        T: Float + FloatElement + coeus_cpu::RealScalar + 'static,
        B: SdpAttentionDispatch<T>
            + coeus_ops::RotateHalfOps<T>
            + coeus_ops::CatOps<T>
            + Default
            + 'static,
    > CausalLm<T, B>
{
    /// Construct a randomly initialized [`CausalLm`] from `config`.
    ///
    /// # Errors
    ///
    /// Returns an error string if config validation or backend initialization fails.
    pub fn new(config: CausalLmConfig, seed: u64) -> Result<Self, String>
    where
        T: coeus_ops::AttentionScalar,
        B: coeus_ops::AttentionOps<T> + coeus_ops::RandomInitOps<T>,
    {
        config.validate().map_err(|e| e.to_string())?;
        let embed_tokens = Embedding::new_normal(config.vocab_size, config.hidden_size, 0.02, seed)
            .map_err(|e| e.to_string())?;
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for idx in 0..config.num_hidden_layers {
            layers.push(
                DecoderBlock::new(&config, idx, seed.wrapping_add(1000))
                    .map_err(|e| e.to_string())?,
            );
        }
        let norm = RMSNorm::<T, B>::new(config.hidden_size, config.rms_norm_eps)
            .map_err(|e| e.to_string())?;
        let lm_head = if config.tie_word_embeddings {
            None
        } else {
            Some(
                Linear::with_seed(
                    config.hidden_size,
                    config.vocab_size,
                    false,
                    seed.wrapping_add(9999),
                )
                .map_err(|e| e.to_string())?,
            )
        };
        let rope = RotaryEmbedding::with_scaling(
            config.max_position_embeddings,
            config.head_dim,
            config.rope_theta,
            config.rope_scaling,
        )
        .map_err(|e| e.to_string())?;
        Ok(Self {
            config,
            embed_tokens,
            layers,
            norm,
            lm_head,
            rope,
            lora_active: false,
            lora_config: None,
        })
    }

    /// Construct a [`CausalLm`] directly by moving tensors out of `state`
    /// with zero random weight initialization and zero unused `GradBuffer`s
    /// when `requires_grad == false`.
    ///
    /// # Errors
    ///
    /// Returns a descriptive error string if config validation fails, a
    /// required tensor key is missing, or any tensor shape mismatches.
    pub fn from_state_dict(
        config: CausalLmConfig,
        state: &mut StateDict<T, B>,
        requires_grad: bool,
    ) -> Result<Self, String> {
        config.validate().map_err(|e| e.to_string())?;
        let take_var = |state: &mut StateDict<T, B>,
                        key: &str,
                        expected: &[usize]|
         -> Result<Var<T, B>, String> {
            let t = state
                .tensors
                .remove(key)
                .ok_or_else(|| format!("missing required weight tensor '{key}'"))?;
            if t.shape() != expected {
                return Err(format!(
                    "weight '{key}' shape {:?} does not match expected {expected:?}",
                    t.shape()
                ));
            }
            Var::new(t, requires_grad).map_err(|e| e.to_string())
        };
        let make_norm = |state: &mut StateDict<T, B>,
                         key: &str,
                         dim: usize,
                         eps: f64|
         -> Result<RMSNorm<T, B>, String> {
            let weight = take_var(state, key, &[dim])?;
            RMSNorm::<T, B>::from_parts(weight, eps).map_err(|e| e.to_string())
        };
        let make_linear = |state: &mut StateDict<T, B>,
                           w_key: &str,
                           b_key: Option<&str>,
                           out_dim: usize,
                           in_dim: usize|
         -> Result<Linear<T, B>, String> {
            let weight = take_var(state, w_key, &[out_dim, in_dim])?;
            let bias = match b_key {
                Some(bk) => Some(take_var(state, bk, &[out_dim])?),
                None => None,
            };
            Ok(Linear { weight, bias })
        };

        let emb_w = take_var(
            state,
            "model.embed_tokens.weight",
            &[config.vocab_size, config.hidden_size],
        )?;
        let embed_tokens = Embedding {
            weight: emb_w,
            num_embeddings: config.vocab_size,
            embedding_dim: config.hidden_size,
            padding_idx: None,
        };
        let norm = make_norm(
            state,
            "model.norm.weight",
            config.hidden_size,
            config.rms_norm_eps,
        )?;
        let lm_head = if config.tie_word_embeddings {
            None
        } else {
            Some(make_linear(
                state,
                "lm_head.weight",
                None,
                config.vocab_size,
                config.hidden_size,
            )?)
        };

        let q_dim = config.num_attention_heads * config.head_dim;
        let kv_dim = config.num_key_value_heads * config.head_dim;
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let p = format!("model.layers.{i}");
            let input_layernorm = make_norm(
                state,
                &format!("{p}.input_layernorm.weight"),
                config.hidden_size,
                config.rms_norm_eps,
            )?;
            let post_attention_layernorm = make_norm(
                state,
                &format!("{p}.post_attention_layernorm.weight"),
                config.hidden_size,
                config.rms_norm_eps,
            )?;
            let q_bias_key = config
                .attention_bias
                .then(|| format!("{p}.self_attn.q_proj.bias"));
            let k_bias_key = config
                .attention_bias
                .then(|| format!("{p}.self_attn.k_proj.bias"));
            let v_bias_key = config
                .attention_bias
                .then(|| format!("{p}.self_attn.v_proj.bias"));
            let q_proj = make_linear(
                state,
                &format!("{p}.self_attn.q_proj.weight"),
                q_bias_key.as_deref(),
                q_dim,
                config.hidden_size,
            )?;
            let k_proj = make_linear(
                state,
                &format!("{p}.self_attn.k_proj.weight"),
                k_bias_key.as_deref(),
                kv_dim,
                config.hidden_size,
            )?;
            let v_proj = make_linear(
                state,
                &format!("{p}.self_attn.v_proj.weight"),
                v_bias_key.as_deref(),
                kv_dim,
                config.hidden_size,
            )?;
            let o_proj = make_linear(
                state,
                &format!("{p}.self_attn.o_proj.weight"),
                None,
                config.hidden_size,
                q_dim,
            )?;
            let (q_norm, k_norm) = if config.qk_norm {
                (
                    Some(make_norm(
                        state,
                        &format!("{p}.self_attn.q_norm.weight"),
                        config.head_dim,
                        config.rms_norm_eps,
                    )?),
                    Some(make_norm(
                        state,
                        &format!("{p}.self_attn.k_norm.weight"),
                        config.head_dim,
                        config.rms_norm_eps,
                    )?),
                )
            } else {
                (None, None)
            };
            let self_attn = GroupedQueryAttention::from_parts_general(
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                q_norm,
                k_norm,
                config.hidden_size,
                config.num_attention_heads,
                config.num_key_value_heads,
                config.head_dim,
            )
            .map_err(|e| e.to_string())?;
            let gate_proj = MaybeLoraLinear::Base(Box::new(make_linear(
                state,
                &format!("{p}.mlp.gate_proj.weight"),
                None,
                config.intermediate_size,
                config.hidden_size,
            )?));
            let up_proj = MaybeLoraLinear::Base(Box::new(make_linear(
                state,
                &format!("{p}.mlp.up_proj.weight"),
                None,
                config.intermediate_size,
                config.hidden_size,
            )?));
            let down_proj = MaybeLoraLinear::Base(Box::new(make_linear(
                state,
                &format!("{p}.mlp.down_proj.weight"),
                None,
                config.hidden_size,
                config.intermediate_size,
            )?));
            layers.push(DecoderBlock {
                input_layernorm,
                self_attn,
                moh_gate: None,
                attn_q_lora: None,
                attn_k_lora: None,
                attn_v_lora: None,
                attn_o_lora: None,
                post_attention_layernorm,
                mlp: SwiGluMlp {
                    gate_proj,
                    up_proj,
                    down_proj,
                    packed_gate_up: None,
                },
                moe: None,
            });
        }

        let rope = RotaryEmbedding::with_scaling(
            config.max_position_embeddings,
            config.head_dim,
            config.rope_theta,
            config.rope_scaling,
        )
        .map_err(|e| e.to_string())?;

        Ok(Self {
            config,
            embed_tokens,
            layers,
            norm,
            lm_head,
            rope,
            lora_active: false,
            lora_config: None,
        })
    }

    /// Load a pretrained HuggingFace model directory with explicit `requires_grad`
    /// control, bypassing random weight initialization.
    ///
    /// # Errors
    ///
    /// Returns a descriptive error string if config/weights cannot be read or a
    /// required tensor key is missing.
    pub fn from_safetensors_dir_with_grad(dir: &Path, requires_grad: bool) -> Result<Self, String> {
        let cfg =
            CausalLmConfig::from_hf_json(&dir.join("config.json")).map_err(|e| e.to_string())?;
        let mut state = load_safetensors_sharded::<T, B>(dir, StateLimits::large_model())
            .map_err(|e| e.to_string())?;
        Self::from_state_dict(cfg, &mut state, requires_grad)
    }

    /// Load a pretrained HuggingFace model directory in inference mode
    /// (`requires_grad = false`, zero random weight init, zero `GradBuffer`s).
    ///
    /// # Errors
    ///
    /// Returns a descriptive error string if config/weights cannot be read or a
    /// required tensor key is missing.
    pub fn from_safetensors_dir_inference(dir: &Path) -> Result<Self, String> {
        Self::from_safetensors_dir_with_grad(dir, false)
    }

    /// Load a pretrained HuggingFace model directory (containing `config.json` and
    /// `model.safetensors` or `model.safetensors.index.json`).
    ///
    /// # Errors
    ///
    /// Returns a descriptive error string if config/weights cannot be read or a
    /// required tensor key is missing.
    pub fn from_safetensors_dir(dir: &Path) -> Result<Self, String> {
        Self::from_safetensors_dir_with_grad(dir, true)
    }

    /// Load HuggingFace-named weights from a [`StateDict`] into this model.
    ///
    /// # Errors
    ///
    /// Returns an error string if any required tensor key is absent or malformed.
    pub fn load_hf_state_dict(&mut self, state: &StateDict<T, B>) -> Result<(), String> {
        if self.lora_active {
            return Err(
                "cannot call load_hf_state_dict while LoRA adapters are active; load base weights first"
                    .to_owned(),
            );
        }
        let req_shaped = |key: &str, expected: &[usize]| -> Result<Var<T, B>, String> {
            let t = state
                .get(key)
                .ok_or_else(|| format!("missing required weight tensor '{key}'"))?;
            if t.shape() != expected {
                return Err(format!(
                    "weight '{key}' shape {:?} does not match expected {expected:?}",
                    t.shape()
                ));
            }
            Var::new(t.clone(), true).map_err(|e| e.to_string())
        };

        let emb_shape = self.embed_tokens.weight.tensor.shape().to_vec();
        self.embed_tokens.weight = req_shaped("model.embed_tokens.weight", &emb_shape)?;
        let norm_shape = self.norm.weight.tensor.shape().to_vec();
        self.norm.weight = req_shaped("model.norm.weight", &norm_shape)?;
        if let Some(ref mut head) = self.lm_head {
            let head_shape = head.weight.tensor.shape().to_vec();
            head.weight = req_shaped("lm_head.weight", &head_shape)?;
        }

        for (i, layer) in self.layers.iter_mut().enumerate() {
            let p = format!("model.layers.{i}");
            let s = layer.input_layernorm.weight.tensor.shape().to_vec();
            layer.input_layernorm.weight = req_shaped(&format!("{p}.input_layernorm.weight"), &s)?;
            let s = layer
                .post_attention_layernorm
                .weight
                .tensor
                .shape()
                .to_vec();
            layer.post_attention_layernorm.weight =
                req_shaped(&format!("{p}.post_attention_layernorm.weight"), &s)?;
            let s = layer.self_attn.q_proj.weight.tensor.shape().to_vec();
            layer.self_attn.q_proj.weight =
                req_shaped(&format!("{p}.self_attn.q_proj.weight"), &s)?;
            let s = layer.self_attn.k_proj.weight.tensor.shape().to_vec();
            layer.self_attn.k_proj.weight =
                req_shaped(&format!("{p}.self_attn.k_proj.weight"), &s)?;
            let s = layer.self_attn.v_proj.weight.tensor.shape().to_vec();
            layer.self_attn.v_proj.weight =
                req_shaped(&format!("{p}.self_attn.v_proj.weight"), &s)?;
            let s = layer.self_attn.o_proj.weight.tensor.shape().to_vec();
            layer.self_attn.o_proj.weight =
                req_shaped(&format!("{p}.self_attn.o_proj.weight"), &s)?;

            if let Some(ref b) = layer.self_attn.q_proj.bias {
                let s = b.tensor.shape().to_vec();
                layer.self_attn.q_proj.bias =
                    Some(req_shaped(&format!("{p}.self_attn.q_proj.bias"), &s)?);
            }
            if let Some(ref b) = layer.self_attn.k_proj.bias {
                let s = b.tensor.shape().to_vec();
                layer.self_attn.k_proj.bias =
                    Some(req_shaped(&format!("{p}.self_attn.k_proj.bias"), &s)?);
            }
            if let Some(ref b) = layer.self_attn.v_proj.bias {
                let s = b.tensor.shape().to_vec();
                layer.self_attn.v_proj.bias =
                    Some(req_shaped(&format!("{p}.self_attn.v_proj.bias"), &s)?);
            }
            if let Some(ref mut qn) = layer.self_attn.q_norm {
                let s = qn.weight.tensor.shape().to_vec();
                qn.weight = req_shaped(&format!("{p}.self_attn.q_norm.weight"), &s)?;
            }
            if let Some(ref mut kn) = layer.self_attn.k_norm {
                let s = kn.weight.tensor.shape().to_vec();
                kn.weight = req_shaped(&format!("{p}.self_attn.k_norm.weight"), &s)?;
            }

            if let MaybeLoraLinear::Base(ref mut gate) = layer.mlp.gate_proj {
                let s = gate.weight.tensor.shape().to_vec();
                gate.weight = req_shaped(&format!("{p}.mlp.gate_proj.weight"), &s)?;
            }
            if let MaybeLoraLinear::Base(ref mut up) = layer.mlp.up_proj {
                let s = up.weight.tensor.shape().to_vec();
                up.weight = req_shaped(&format!("{p}.mlp.up_proj.weight"), &s)?;
            }
            if let MaybeLoraLinear::Base(ref mut down) = layer.mlp.down_proj {
                let s = down.weight.tensor.shape().to_vec();
                down.weight = req_shaped(&format!("{p}.mlp.down_proj.weight"), &s)?;
            }
        }
        Ok(())
    }

    /// Freeze all base parameters and inject LoRA adapters across all decoder layers.
    ///
    /// # Errors
    ///
    /// Returns an error string if adapter initialization fails.
    pub fn inject_lora(&mut self, cfg: &LoraConfig, seed: u64) -> Result<(), String>
    where
        B: coeus_ops::RandomInitOps<T>,
    {
        const SUPPORTED: [&str; 7] = [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ];
        if !SUPPORTED.iter().any(|name| cfg.matches_target(name)) {
            return Err(format!(
                "LoRA target_modules {:?} matched zero projections",
                cfg.target_modules
            ));
        }
        if self
            .layers
            .iter()
            .any(|layer| layer.moh_gate.is_some() || layer.moe.is_some())
        {
            return Err(
                "cannot inject LoRA into a CausalLm with active MoH or SparseMoe layers".to_owned(),
            );
        }
        let mut any_lora = false;
        for (i, layer) in self.layers.iter_mut().enumerate() {
            layer.mlp.clear_packed_inference_weights();
            layer.inject_lora(cfg, i, seed).map_err(|e| e.to_string())?;
            if layer.has_lora() {
                any_lora = true;
            }
        }
        if !any_lora {
            return Err(format!(
                "LoRA target_modules {:?} matched zero projections",
                cfg.target_modules
            ));
        }
        self.embed_tokens.weight =
            Var::new(self.embed_tokens.weight.tensor.clone(), false).map_err(|e| e.to_string())?;
        self.norm.weight =
            Var::new(self.norm.weight.tensor.clone(), false).map_err(|e| e.to_string())?;
        if let Some(ref mut head) = self.lm_head {
            head.weight = Var::new(head.weight.tensor.clone(), false).map_err(|e| e.to_string())?;
        }
        self.lora_active = true;
        self.lora_config = Some(cfg.clone());
        Ok(())
    }

    /// Enable or disable all LoRA adapters (use `false` inside `no_grad_guard()`
    /// to evaluate the frozen base reference distribution for Anchor-KL).
    pub fn set_adapters_enabled(&mut self, enabled: bool) {
        for layer in &mut self.layers {
            layer.set_adapters_enabled(enabled);
        }
    }

    /// Enable per-step caching of detached DoRA denominators across all layers.
    pub fn begin_dora_cache(&self) {
        for layer in &self.layers {
            layer.begin_dora_cache();
        }
    }

    /// Disable per-step caching of detached DoRA denominators and drop cached tensors.
    pub fn end_dora_cache(&self) {
        for layer in &self.layers {
            layer.end_dora_cache();
        }
    }

    /// Clear any cached detached DoRA denominators across all layers.
    pub fn clear_dora_cache(&self) {
        for layer in &self.layers {
            layer.clear_dora_cache();
        }
    }

    /// Merge all LoRA adapters into their base weights for zero-overhead inference.
    ///
    /// # Errors
    ///
    /// Returns a backend error if weight merging fails.
    pub fn merge_adapters(&mut self) -> Result<(), B::Error> {
        for layer in &mut self.layers {
            layer.mlp.clear_packed_inference_weights();
            layer.merge_adapters()?;
        }
        self.lora_active = false;
        self.lora_config = None;
        Ok(())
    }

    /// Pack inference-only fused weights (`gate_proj + up_proj`) across all
    /// decoder layers when no LoRA adapters are active, reducing per-token
    /// GEMV dispatches.
    ///
    /// # Errors
    ///
    /// Returns a backend error if tensor concatenation fails.
    pub fn pack_inference_weights(&mut self) -> Result<(), B::Error> {
        if self.lora_active {
            return Ok(());
        }
        for layer in &mut self.layers {
            layer.mlp.pack_inference_weights()?;
        }
        Ok(())
    }

    /// Export a merged (non-LoRA) model into a standalone HuggingFace-style
    /// checkpoint directory (`model.safetensors`, `config.json`, and optional
    /// tokenizer files copied from `source_dir`).
    ///
    /// # Errors
    ///
    /// Returns an error string if LoRA adapters are still active or I/O fails.
    pub fn save_merged_checkpoint_dir(
        &self,
        source_dir: Option<&Path>,
        output_dir: &Path,
        save_f16: bool,
    ) -> Result<(), String>
    where
        T: coeus_core::NumericElement,
    {
        if self.lora_active {
            return Err(
                "merge adapters with `merge_adapters()` before exporting a checkpoint".to_owned(),
            );
        }
        std::fs::create_dir_all(output_dir).map_err(|e| e.to_string())?;
        let params = self.trainable_named_parameters();
        let weights_path = output_dir.join("model.safetensors");
        let mut meta = BTreeMap::new();
        meta.insert("format".to_owned(), "pt".to_owned());
        if save_f16 {
            let cpu = MoiraiBackend;
            let mut state_f16: StateDict<eunomia::F16, MoiraiBackend> = StateDict::new();
            for p in params {
                let shape = p.var.tensor.shape().to_vec();
                let host = p.var.tensor.to_vec().map_err(|e| e.to_string())?;
                let f16_vals: Vec<eunomia::F16> = host
                    .into_iter()
                    .map(|v| {
                        eunomia::F16::from_f32(<T as coeus_core::NumericElement>::to_f64(v) as f32)
                    })
                    .collect();
                let t16 =
                    Tensor::from_slice_on(shape, &f16_vals, &cpu).map_err(|e| e.to_string())?;
                state_f16.insert(p.name, t16);
            }
            save_safetensors(&state_f16, &weights_path, Some(meta)).map_err(|e| e.to_string())?;
        } else {
            let mut state = StateDict::new();
            for p in params {
                state.insert(p.name, p.var.tensor);
            }
            save_safetensors(&state, &weights_path, Some(meta)).map_err(|e| e.to_string())?;
        }

        // Copy config.json and tokenizer artifacts when `source_dir` is provided
        // and distinct from `output_dir` (copying a file onto itself truncates it).
        if let Some(src) = source_dir {
            let same_dir = match (
                std::fs::canonicalize(src),
                std::fs::canonicalize(output_dir),
            ) {
                (Ok(a), Ok(b)) => a == b,
                _ => src == output_dir,
            };
            if !same_dir {
                for fname in [
                    "config.json",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "generation_config.json",
                    "special_tokens_map.json",
                ] {
                    let src_f = src.join(fname);
                    if src_f.exists() {
                        std::fs::copy(&src_f, output_dir.join(fname)).map_err(|e| e.to_string())?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Cast a merged (non-LoRA) inference model to `eunomia::F16` on target
    /// backend `B2` (e.g. `MetalBackend`), enabling zero-disk `--adapter --dtype f16`
    /// evaluation after merging LoRA/DoRA weights in `f32`.
    ///
    /// # Errors
    ///
    /// Returns an error string if LoRA adapters are still active or upload fails.
    pub fn cast_to_f16_on<B2>(&self) -> Result<CausalLm<eunomia::F16, B2>, String>
    where
        T: coeus_core::NumericElement,
        B2: SdpAttentionDispatch<eunomia::F16>
            + coeus_ops::RotateHalfOps<eunomia::F16>
            + coeus_ops::CatOps<eunomia::F16>
            + Default,
    {
        if self.lora_active {
            return Err("merge adapters with `merge_adapters()` before casting to F16".to_owned());
        }
        let target = B2::default();
        let mut state: StateDict<eunomia::F16, B2> = StateDict::new();
        for p in self.trainable_named_parameters() {
            let shape = p.var.tensor.shape().to_vec();
            let host = p.var.tensor.to_vec().map_err(|e| e.to_string())?;
            let f16_vals: Vec<eunomia::F16> = host
                .into_iter()
                .map(
                    |v| eunomia::F16::from_f32(<T as coeus_core::NumericElement>::to_f64(v) as f32),
                )
                .collect();
            let t16 =
                Tensor::from_slice_on(shape, &f16_vals, &target).map_err(|e| e.to_string())?;
            state.insert(p.name, t16);
        }
        CausalLm::<eunomia::F16, B2>::from_state_dict(self.config.clone(), &mut state, false)
    }

    /// Create a fresh vector of empty per-layer KV caches honoring `config.kv_cache_policy()`.
    #[must_use]
    pub fn new_kv_caches(&self) -> Vec<KvCache<T, B>> {
        let policy = self.config.kv_cache_policy();
        (0..self.layers.len())
            .map(|_| KvCache::with_policy(policy))
            .collect()
    }

    fn build_rope_window(
        &self,
        seq_q: usize,
        position_offset: usize,
    ) -> Result<RotaryEmbedding<T, B>, ModuleError<B::Error>> {
        let end = position_offset
            .checked_add(seq_q)
            .ok_or_else(|| ModuleError::ShapeMismatch {
                module: "CausalLm",
                parameter: "position_offset + seq_q overflow",
                expected: vec![self.rope.max_len],
                actual: vec![usize::MAX],
            })?;
        if end > self.rope.max_len {
            return Err(ModuleError::ShapeMismatch {
                module: "CausalLm",
                parameter: "input sequence end position",
                expected: vec![self.rope.max_len],
                actual: vec![end],
            });
        }
        self.rope.slice_window(position_offset, end)
    }

    fn build_chunked_prefill_mask(
        seq_q: usize,
        position_offset: usize,
    ) -> Result<Option<Var<T, B>>, ModuleError<B::Error>> {
        if seq_q <= 1 || position_offset == 0 {
            return Ok(None);
        }
        let seq_k = position_offset + seq_q;
        let backend = B::default();
        let mut mask_vals = vec![T::ZERO; seq_q * seq_k];
        let neg_inf = <T as FloatElement>::from_f64(f64::NEG_INFINITY);
        for qi in 0..seq_q {
            let max_key = position_offset + qi;
            for ki in 0..seq_k {
                if ki > max_key {
                    mask_vals[qi * seq_k + ki] = neg_inf;
                }
            }
        }
        let mask_var = Var::new(
            Tensor::from_slice_on([1, seq_q, seq_k], &mask_vals, &backend)?,
            false,
        )?;
        Ok(Some(mask_var))
    }

    fn forward_from_embeddings(
        &self,
        mut h: Var<T, B>,
        position_offset: usize,
        mut kv_caches: Option<&mut [KvCache<T, B>]>,
        tap_layers: &[usize],
    ) -> Result<HiddenWithTaps<T, B>, ModuleError<B::Error>> {
        for &tap_idx in tap_layers {
            if tap_idx >= self.layers.len() {
                return Err(ModuleError::ShapeMismatch {
                    module: "CausalLm",
                    parameter: "tap_layer index",
                    expected: vec![self.layers.len()],
                    actual: vec![tap_idx],
                });
            }
        }
        let use_ckpt = self.config.gradient_checkpointing
            && kv_caches.is_none()
            && coeus_autograd::is_grad_enabled();
        let seq_q = h.tensor.shape()[1];
        let cache_relative = kv_caches
            .as_deref()
            .is_some_and(|cs| !cs.is_empty() && cs.iter().all(KvCache::is_cache_relative_rope));
        let end = position_offset
            .checked_add(seq_q)
            .ok_or_else(|| ModuleError::ShapeMismatch {
                module: "CausalLm",
                parameter: "position_offset + seq_q overflow",
                expected: vec![self.rope.max_len],
                actual: vec![usize::MAX],
            })?;
        if !cache_relative && end > self.rope.max_len {
            return Err(ModuleError::ShapeMismatch {
                module: "CausalLm",
                parameter: "input sequence end position",
                expected: vec![self.rope.max_len],
                actual: vec![end],
            });
        }
        if cache_relative && seq_q > self.rope.max_len {
            return Err(ModuleError::ShapeMismatch {
                module: "CausalLm",
                parameter: "cache-relative seq_q exceeds rope.max_len",
                expected: vec![self.rope.max_len],
                actual: vec![seq_q],
            });
        }
        // Only slice the RoPE window when KV cache is absent; cached decode passes
        // `position_offset` directly into `self.rope`.
        let rope_win = if kv_caches.is_none() {
            Some(self.build_rope_window(seq_q, position_offset)?)
        } else {
            None
        };
        let prebuilt_mask = if kv_caches.is_some() {
            Self::build_chunked_prefill_mask(seq_q, position_offset)?
        } else {
            None
        };
        let mut taps: Vec<Option<Var<T, B>>> = vec![None; tap_layers.len()];

        for (i, layer) in self.layers.iter().enumerate() {
            if use_ckpt {
                let layer_clone = layer.clone();
                let rope_clone = rope_win
                    .as_ref()
                    .expect("invariant: use_ckpt implies kv_caches is None")
                    .clone();
                let track = self.lora_active;
                h = coeus_autograd::checkpoint_with_params(&[h], track, move |inputs| {
                    layer_clone
                        .forward_with_mask(&inputs[0], &rope_clone, 0, None, None)
                        .map_err(|e| match e {
                            ModuleError::Backend { source, .. } => source,
                            other => coeus_core::BackendError::Storage {
                                operation: "decoder_block_checkpoint",
                                reason: other.to_string(),
                            }
                            .into(),
                        })
                })?;
            } else {
                let cache = kv_caches.as_deref_mut().map(|cs| &mut cs[i]);
                let layer_offset = if cache.is_some() { position_offset } else { 0 };
                let layer_rope = if cache.is_some() {
                    &self.rope
                } else {
                    rope_win
                        .as_ref()
                        .expect("invariant: kv_caches is None implies rope_win is Some")
                };
                h = layer.forward_with_mask(
                    &h,
                    layer_rope,
                    layer_offset,
                    cache,
                    prebuilt_mask.as_ref(),
                )?;
            }
            for (slot, &tap_idx) in tap_layers.iter().enumerate() {
                if tap_idx == i {
                    taps[slot] = Some(h.clone());
                }
            }
        }
        let final_h = self.norm.forward(&h)?;
        let captured = taps.into_iter().flatten().collect();
        Ok((final_h, captured))
    }

    /// Forward pass returning final normalized hidden states `[batch, seq, hidden_size]`.
    ///
    /// Useful for chunked LM-head loss computation so full `[B*S, V]` logits are
    /// never materialized all at once during training/distillation.
    ///
    /// Note: this `i32` path validates token indices on the host and returns
    /// [`ModuleError::ShapeMismatch`] for out-of-range IDs; prefer
    /// [`Self::forward_hidden_u32`] on accelerator backends to avoid host readback.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] on shape/vocabulary/backend failure.
    pub fn forward_hidden(
        &self,
        input_ids: &Tensor<i32, B>,
        position_offset: usize,
        kv_caches: Option<&mut [KvCache<T, B>]>,
    ) -> Result<Var<T, B>, ModuleError<B::Error>> {
        let h = self.embed_tokens.forward_indices(input_ids)?;
        Ok(self
            .forward_from_embeddings(h, position_offset, kv_caches, &[])?
            .0)
    }

    /// Device-resident forward pass for `u32` token IDs returning final
    /// normalized hidden states `[batch, seq, hidden_size]`.
    ///
    /// Uses [`coeus_nn::Embedding::forward_u32_device`] so accelerator backends
    /// avoid host readback during embedding lookup and validation.
    ///
    /// Note: bounds checking is delegated to the backend kernel, so out-of-range
    /// token IDs return [`ModuleError::Backend`] (unlike [`Self::forward_hidden`],
    /// which returns [`ModuleError::ShapeMismatch`] from host validation).
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] on shape/vocabulary/backend failure.
    pub fn forward_hidden_u32(
        &self,
        input_ids: &Tensor<u32, B>,
        position_offset: usize,
        kv_caches: Option<&mut [KvCache<T, B>]>,
    ) -> Result<Var<T, B>, ModuleError<B::Error>>
    where
        B: coeus_ops::EmbeddingOps<T>,
    {
        let h = self.embed_tokens.forward_u32_device(input_ids)?;
        Ok(self
            .forward_from_embeddings(h, position_offset, kv_caches, &[])?
            .0)
    }

    /// Zero-readback inference forward pass for host-validated `u32` token IDs.
    ///
    /// Callers must guarantee every index in `input_ids` is
    /// `< config.vocab_size.min(embed_tokens.weight.shape()[0])`.
    /// On GPU backends, [`coeus_ops::embedding_on_device_unchecked`] skips
    /// device-to-host bounds readback; out-of-range indices are guarded/clamped
    /// in the shader without UB, but must be prevented by the caller for
    /// correct outputs.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] on shape or backend failure.
    pub fn forward_hidden_u32_unchecked(
        &self,
        input_ids: &Tensor<u32, B>,
        position_offset: usize,
        kv_caches: Option<&mut [KvCache<T, B>]>,
    ) -> Result<Var<T, B>, ModuleError<B::Error>>
    where
        B: coeus_ops::EmbeddingOps<T>,
    {
        let backend = B::default();
        let embedded = coeus_ops::embedding_on_device_unchecked(
            &self.embed_tokens.weight.tensor,
            input_ids,
            &backend,
        )?;
        let h = Var::new(embedded, false)?;
        Ok(self
            .forward_from_embeddings(h, position_offset, kv_caches, &[])?
            .0)
    }

    /// Device-resident forward pass returning both final normalized hidden states
    /// and intermediate [`DecoderBlock`] outputs at each index in `tap_layers`.
    ///
    /// Composable with `config.gradient_checkpointing`.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] if any tap index is out of range or forward fails.
    pub fn forward_hidden_with_taps_u32(
        &self,
        input_ids: &Tensor<u32, B>,
        position_offset: usize,
        tap_layers: &[usize],
    ) -> Result<HiddenWithTaps<T, B>, ModuleError<B::Error>>
    where
        B: coeus_ops::EmbeddingOps<T>,
    {
        let h = self.embed_tokens.forward_u32_device(input_ids)?;
        self.forward_from_embeddings(h, position_offset, None, tap_layers)
    }

    /// Project normalized hidden states `[..., hidden_size]` through the LM head
    /// (tied `embed_tokens.weight` or untied `lm_head`).
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] on shape mismatch or backend failure.
    pub fn project_lm_head(&self, hidden: &Var<T, B>) -> Result<Var<T, B>, ModuleError<B::Error>> {
        project_lm_head_shared(&self.embed_tokens, self.lm_head.as_ref(), hidden)
    }

    /// Full forward pass returning logits `[batch, seq, vocab_size]`.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] on shape/vocabulary/backend failure.
    pub fn forward_logits(
        &self,
        input_ids: &Tensor<i32, B>,
        position_offset: usize,
        kv_caches: Option<&mut [KvCache<T, B>]>,
    ) -> Result<Var<T, B>, ModuleError<B::Error>> {
        let hidden = self.forward_hidden(input_ids, position_offset, kv_caches)?;
        self.project_lm_head(&hidden)
    }

    /// Zero-copy single-token inference fast path returning final normalized
    /// hidden states `[1, 1, hidden_size]` by slicing row `tok` directly out of
    /// `embed_tokens.weight` (no index upload, no `gather_into`, no blocking
    /// error-flag download).
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError::ShapeMismatch`] if `tok >= vocab_size`, or
    /// [`ModuleError::Backend`] if called while gradient tracking is enabled or
    /// if the forward pass fails.
    pub fn forward_hidden_single_token(
        &self,
        tok: usize,
        position_offset: usize,
        kv_caches: Option<&mut [KvCache<T, B>]>,
    ) -> Result<Var<T, B>, ModuleError<B::Error>> {
        let vocab_size = self.config.vocab_size;
        if tok >= vocab_size {
            return Err(ModuleError::ShapeMismatch {
                module: "CausalLm",
                parameter: "single-token input id",
                expected: vec![vocab_size],
                actual: vec![tok],
            });
        }
        if coeus_autograd::is_grad_enabled() {
            return Err(ModuleError::Backend {
                module: "CausalLm",
                source: coeus_core::BackendError::Storage {
                    operation: "CausalLm::forward_hidden_single_token",
                    reason: "zero-copy single-token decode requires no_grad_guard()".to_owned(),
                }
                .into(),
            });
        }
        let d = self.config.hidden_size;
        let row = self
            .embed_tokens
            .weight
            .tensor
            .slice(&[(tok, tok + 1), (0, d)])
            .reshape([1, 1, d]);
        let h = Var::new(row, false)?;
        Ok(self
            .forward_from_embeddings(h, position_offset, kv_caches, &[])?
            .0)
    }

    /// Zero-copy single-token inference fast path returning logits
    /// `[1, 1, vocab_size]`.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] if `tok >= vocab_size`, gradient tracking is
    /// enabled, or the forward pass fails.
    pub fn forward_logits_single_token(
        &self,
        tok: usize,
        position_offset: usize,
        kv_caches: Option<&mut [KvCache<T, B>]>,
    ) -> Result<Var<T, B>, ModuleError<B::Error>> {
        let hidden = self.forward_hidden_single_token(tok, position_offset, kv_caches)?;
        self.project_lm_head(&hidden)
    }

    /// Device-resident full forward pass for `u32` token IDs returning logits
    /// `[batch, seq, vocab_size]`.
    ///
    /// Delegates token-ID bounds checking to the backend kernel (returning
    /// [`ModuleError::Backend`] on out-of-range IDs).
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] on shape/vocabulary/backend failure.
    pub fn forward_logits_u32(
        &self,
        input_ids: &Tensor<u32, B>,
        position_offset: usize,
        kv_caches: Option<&mut [KvCache<T, B>]>,
    ) -> Result<Var<T, B>, ModuleError<B::Error>>
    where
        B: coeus_ops::EmbeddingOps<T>,
    {
        let hidden = self.forward_hidden_u32(input_ids, position_offset, kv_caches)?;
        self.project_lm_head(&hidden)
    }

    /// Total number of scalar parameters held by this model.
    #[must_use]
    pub fn total_parameters(&self) -> usize {
        let mut n = self.embed_tokens.weight.tensor.numel() + self.norm.weight.tensor.numel();
        if let Some(ref h) = self.lm_head {
            n += h.weight.tensor.numel() + h.bias.as_ref().map_or(0, |b| b.tensor.numel());
        }
        for blk in &self.layers {
            n += blk.input_layernorm.weight.tensor.numel()
                + blk.post_attention_layernorm.weight.tensor.numel()
                + blk.self_attn.q_proj.weight.tensor.numel()
                + blk.self_attn.k_proj.weight.tensor.numel()
                + blk.self_attn.v_proj.weight.tensor.numel()
                + blk.self_attn.o_proj.weight.tensor.numel();
            for b in [
                &blk.self_attn.q_proj.bias,
                &blk.self_attn.k_proj.bias,
                &blk.self_attn.v_proj.bias,
                &blk.self_attn.o_proj.bias,
            ]
            .into_iter()
            .flatten()
            {
                n += b.tensor.numel();
            }
            if let Some(ref qn) = blk.self_attn.q_norm {
                n += qn.weight.tensor.numel();
            }
            if let Some(ref kn) = blk.self_attn.k_norm {
                n += kn.weight.tensor.numel();
            }
            for proj in [&blk.mlp.gate_proj, &blk.mlp.up_proj, &blk.mlp.down_proj] {
                n += proj
                    .parameters()
                    .iter()
                    .map(|v| v.tensor.numel())
                    .sum::<usize>();
            }
        }
        n
    }

    /// Collect all trainable named parameters (only LoRA adapters if LoRA is active).
    #[must_use]
    pub fn trainable_named_parameters(&self) -> Vec<Parameter<T, B>> {
        let mut params = Vec::new();
        if !self.lora_active {
            params.extend(
                self.embed_tokens
                    .named_parameters()
                    .into_iter()
                    .map(|p| p.with_prefix("model.embed_tokens")),
            );
        }
        for (i, layer) in self.layers.iter().enumerate() {
            params.extend(layer.trainable_named_parameters(i));
        }
        if !self.lora_active {
            params.extend(
                self.norm
                    .named_parameters()
                    .into_iter()
                    .map(|p| p.with_prefix("model.norm")),
            );
            if let Some(ref head) = self.lm_head {
                params.extend(
                    head.named_parameters()
                        .into_iter()
                        .map(|p| p.with_prefix("lm_head")),
                );
            }
        }
        params
    }

    /// Collect mutable references to all trainable [`Var`]s in canonical order
    /// matching [`Self::trainable_named_parameters`] for zero-COW optimizer steps
    /// via `AdamW::step_external`.
    pub fn trainable_vars_mut(&mut self) -> Vec<&mut Var<T, B>> {
        let mut vars = Vec::new();
        if !self.lora_active {
            vars.push(&mut self.embed_tokens.weight);
        }
        for layer in &mut self.layers {
            layer.push_trainable_vars_mut(&mut vars);
        }
        if !self.lora_active {
            vars.push(&mut self.norm.weight);
            if let Some(ref mut head) = self.lm_head {
                vars.push(&mut head.weight);
                if let Some(ref mut b) = head.bias {
                    vars.push(b);
                }
            }
        }
        vars
    }

    /// Write optimizer-updated trainable parameters back into this model.
    pub fn load_trainable_parameters(&mut self, params: &[Parameter<T, B>]) {
        let vars: Vec<Var<T, B>> = params.iter().map(|p| p.var.clone()).collect();
        let mut cursor = 0;
        if !self.lora_active {
            self.embed_tokens.load_parameters(&vars[cursor..cursor + 1]);
            cursor += 1;
        }
        for (i, layer) in self.layers.iter_mut().enumerate() {
            let count = layer.trainable_named_parameters(i).len();
            layer.load_trainable_parameters(&vars[cursor..cursor + count]);
            cursor += count;
        }
        if !self.lora_active {
            self.norm.load_parameters(&vars[cursor..cursor + 1]);
            cursor += 1;
            if let Some(ref mut head) = self.lm_head {
                head.load_parameters(&vars[cursor..cursor + 1]);
            }
        }
    }

    /// Save all currently trainable weights (e.g., LoRA adapter weights) as `safetensors`.
    ///
    /// # Errors
    ///
    /// Returns an error string on serialization or filesystem failure.
    pub fn save_trainable_safetensors(&self, path: &Path) -> Result<(), String> {
        let mut state = StateDict::new();
        for p in self.trainable_named_parameters() {
            state.insert(p.name, p.var.tensor);
        }
        let mut meta = BTreeMap::new();
        meta.insert("format".to_owned(), "coeus-llm".to_owned());
        meta.insert(
            "lora_active".to_owned(),
            if self.lora_active { "true" } else { "false" }.to_owned(),
        );
        if self.lora_active {
            if let Some(ref cfg) = self.lora_config {
                meta.insert("lora_rank".to_owned(), cfg.rank.to_string());
                meta.insert("lora_alpha".to_owned(), cfg.alpha.to_string());
                meta.insert("lora_dropout".to_owned(), cfg.dropout.to_string());
                meta.insert(
                    "lora_target_modules".to_owned(),
                    cfg.target_modules.join(","),
                );
                meta.insert(
                    "lora_use_dora".to_owned(),
                    if cfg.use_dora { "true" } else { "false" }.to_owned(),
                );
            }
        }
        save_safetensors(&state, path, Some(meta)).map_err(|e| e.to_string())
    }

    /// Inspect and load an adapter or full-finetune checkpoint saved by
    /// [`Self::save_trainable_safetensors`], automatically injecting matching
    /// LoRA layers when the checkpoint metadata specifies `lora_active = "true"`
    /// and this model does not yet have LoRA active.
    ///
    /// # Errors
    ///
    /// Returns an error string if header inspection, LoRA metadata parsing,
    /// adapter injection, or tensor loading fails.
    pub fn load_adapter_safetensors(&mut self, path: &Path) -> Result<(), String>
    where
        B: coeus_ops::RandomInitOps<T>,
    {
        self.load_adapter_safetensors_with_grad(path, true)
    }

    /// Same as [`Self::load_adapter_safetensors`], with explicit control over
    /// whether loaded adapter tensors allocate `GradBuffer`s (`requires_grad`).
    ///
    /// Pass `false` for inference (e.g. `generate --adapter` before merging) so
    /// no unused adapter gradient buffers are allocated.
    ///
    /// # Errors
    ///
    /// Returns an error string if header inspection, LoRA metadata parsing,
    /// adapter injection, or tensor loading fails.
    pub fn load_adapter_safetensors_with_grad(
        &mut self,
        path: &Path,
        requires_grad: bool,
    ) -> Result<(), String>
    where
        B: coeus_ops::RandomInitOps<T>,
    {
        let header = coeus_tensor::inspect_safetensors(path, StateLimits::large_model())
            .map_err(|e| e.to_string())?;
        let is_lora = header
            .metadata
            .get("lora_active")
            .is_some_and(|v| v == "true");
        if !is_lora && self.lora_active {
            return Err(
                "cannot load non-LoRA checkpoint into a model with active LoRA adapters".to_owned(),
            );
        }
        if is_lora && self.lora_active {
            if let Some(ref cfg) = self.lora_config {
                let ckpt_use_dora = match header.metadata.get("lora_use_dora") {
                    Some(v) if v == "true" => true,
                    Some(v) if v == "false" => false,
                    Some(other) => {
                        return Err(format!(
                            "invalid 'lora_use_dora' metadata '{other}' in adapter checkpoint"
                        ));
                    }
                    None => false,
                };
                if ckpt_use_dora != cfg.use_dora {
                    return Err(format!(
                        "adapter checkpoint lora_use_dora ({ckpt_use_dora}) does not match model LoRA use_dora ({})",
                        cfg.use_dora
                    ));
                }
                if let Some(rank_str) = header.metadata.get("lora_rank") {
                    let ckpt_rank: usize = rank_str
                        .parse()
                        .map_err(|_| "invalid 'lora_rank' metadata in adapter checkpoint")?;
                    if ckpt_rank != cfg.rank {
                        return Err(format!(
                            "LoRA checkpoint rank ({ckpt_rank}) does not match model LoRA rank ({})",
                            cfg.rank
                        ));
                    }
                }
                if let Some(alpha_str) = header.metadata.get("lora_alpha") {
                    let ckpt_alpha: f64 = alpha_str
                        .parse()
                        .map_err(|_| "invalid 'lora_alpha' metadata in adapter checkpoint")?;
                    if (ckpt_alpha - cfg.alpha).abs() > 1e-9 {
                        return Err(format!(
                            "LoRA checkpoint alpha ({ckpt_alpha}) does not match model LoRA alpha ({})",
                            cfg.alpha
                        ));
                    }
                }
                if let Some(targets_raw) = header.metadata.get("lora_target_modules") {
                    let ckpt_targets: Vec<String> = targets_raw
                        .split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned)
                        .collect();
                    if ckpt_targets != cfg.target_modules {
                        return Err(format!(
                            "LoRA checkpoint target_modules ({ckpt_targets:?}) do not match model target_modules ({:?})",
                            cfg.target_modules
                        ));
                    }
                }
            }
        }
        if is_lora && !self.lora_active {
            let rank: usize = header
                .metadata
                .get("lora_rank")
                .ok_or("LoRA adapter checkpoint missing 'lora_rank' metadata")?
                .parse()
                .map_err(|_| "invalid 'lora_rank' metadata in adapter checkpoint")?;
            let alpha: f64 = header
                .metadata
                .get("lora_alpha")
                .ok_or("LoRA adapter checkpoint missing 'lora_alpha' metadata")?
                .parse()
                .map_err(|_| "invalid 'lora_alpha' metadata in adapter checkpoint")?;
            let dropout: f64 = match header.metadata.get("lora_dropout") {
                Some(v) => v
                    .parse()
                    .map_err(|_| "invalid 'lora_dropout' metadata in adapter checkpoint")?,
                None => 0.0,
            };
            let targets_raw = header
                .metadata
                .get("lora_target_modules")
                .ok_or("LoRA adapter checkpoint missing 'lora_target_modules' metadata")?;
            let target_modules: Vec<String> = targets_raw
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect();
            if target_modules.is_empty() {
                return Err(
                    "LoRA adapter checkpoint has empty 'lora_target_modules' metadata".to_owned(),
                );
            }
            let use_dora = match header.metadata.get("lora_use_dora") {
                Some(v) if v == "true" => true,
                Some(v) if v == "false" => false,
                Some(other) => {
                    return Err(format!(
                        "invalid 'lora_use_dora' metadata '{other}' in adapter checkpoint"
                    ));
                }
                None => false,
            };
            let cfg = LoraConfig {
                rank,
                alpha,
                dropout,
                target_modules,
                use_dora,
            };
            // Note: `inject_lora` briefly allocates small adapter GradBuffers before
            // `load_trainable_safetensors_with_grad(path, requires_grad)` immediately
            // replaces them (dropped before merge/inference when `requires_grad == false`).
            self.inject_lora(&cfg, 0)?;
        }
        self.load_trainable_safetensors_with_grad(path, requires_grad)
    }

    /// Load trainable adapter weights from a `safetensors` file saved by [`Self::save_trainable_safetensors`].
    ///
    /// # Errors
    ///
    /// Returns an error string if the file cannot be read, keys are missing, or shapes mismatch.
    pub fn load_trainable_safetensors(&mut self, path: &Path) -> Result<(), String> {
        self.load_trainable_safetensors_with_grad(path, true)
    }

    /// Load trainable adapter weights from a `safetensors` file with explicit
    /// `requires_grad` control so inference callers can skip `GradBuffer`
    /// allocation.
    ///
    /// # Errors
    ///
    /// Returns an error string if the file cannot be read, keys are missing, or shapes mismatch.
    pub fn load_trainable_safetensors_with_grad(
        &mut self,
        path: &Path,
        requires_grad: bool,
    ) -> Result<(), String> {
        let state = load_safetensors::<T, B>(path, StateLimits::large_model())
            .map_err(|e| e.to_string())?;
        let current = self.trainable_named_parameters();
        let mut updated = Vec::with_capacity(current.len());
        for p in current {
            let t = state
                .get(&p.name)
                .ok_or_else(|| format!("missing adapter tensor '{}'", p.name))?;
            if t.shape() != p.var.tensor.shape() {
                return Err(format!(
                    "adapter tensor '{}' shape {:?} does not match expected {:?}",
                    p.name,
                    t.shape(),
                    p.var.tensor.shape()
                ));
            }
            let var = Var::new(t.clone(), requires_grad).map_err(|e| e.to_string())?;
            updated.push(Parameter::new(var, p.name));
        }
        self.load_trainable_parameters(&updated);
        Ok(())
    }

    /// Total number of trainable scalar elements.
    #[must_use]
    pub fn trainable_param_count(&self) -> usize {
        self.trainable_named_parameters()
            .iter()
            .map(|p| p.var.tensor.numel())
            .sum()
    }
}
