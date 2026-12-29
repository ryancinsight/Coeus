use super::weights::{
    extract_decoder_block_raw, quantize_all_parallel, tensor_to_f32_vec, to_f16_vec,
    upload_quantized_layers, validate_q4_config, HostFfnRaw, HostLayerRaw, HostSwiGluRaw,
    LmHeadStorage, Q4Layer,
};
use super::workspace::{ExtraScratchSpec, Q4Workspace};
use super::{Q4WeightStats, QuantScheme};
use crate::config::CausalLmConfig;
use crate::model::CausalLm;
use coeus_core::{Float, FloatElement, MoiraiBackend, NumericElement};
use coeus_metal::fused_q4::{ComputeDevice, MetalBuffer, MetalDevice};
use coeus_metal::metal_device;
use coeus_nn::{RotaryEmbedding, SdpAttentionDispatch};
use coeus_tensor::{load_safetensors_sharded, StateDict, StateLimits};
use eunomia::F16;
use std::path::Path;
use std::sync::Mutex;

/// Pre-packed, monomorphized fused `Q4Group64` / `Q8Group64` decoder-only causal
/// language model executing on Apple Silicon Metal via Hephaestus quantized +
/// fused decode kernels.
pub struct Q4FusedMetalLm {
    /// Model architecture configuration.
    pub config: CausalLmConfig,
    pub(super) scheme: QuantScheme,
    pub(super) device: &'static MetalDevice,
    pub(super) embed_tokens: MetalBuffer<F16>,
    pub(super) layers: Vec<Q4Layer>,
    pub(super) final_norm: MetalBuffer<F16>,
    pub(super) lm_head: LmHeadStorage,
    pub(super) cos_half: MetalBuffer<F16>,
    pub(super) sin_half: MetalBuffer<F16>,
    pub(super) weight_stats: Q4WeightStats,
    pub(super) max_inter: usize,
    pub(super) extra_scratch_base: ExtraScratchSpec,
    pub(super) workspace: Mutex<Option<Q4Workspace>>,
}

impl Drop for Q4FusedMetalLm {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.workspace.lock() {
            *guard = None;
        }
        let mut victims = Vec::with_capacity(self.layers.len() * 16 + 6);
        victims.push(self.embed_tokens.wgpu_buffer().raw());
        victims.push(self.final_norm.wgpu_buffer().raw());
        victims.push(self.cos_half.wgpu_buffer().raw());
        victims.push(self.sin_half.wgpu_buffer().raw());
        self.lm_head.collect_raw(&mut victims);
        for l in &self.layers {
            l.collect_raw(&mut victims);
        }
        self.device.evict_bind_group_cache_buffers(&victims);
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
    /// Returns an error if LoRA adapters are active, dimensions are incompatible
    /// with `Q4Group64`, Metal `ShaderF16` is unavailable, or upload fails.
    pub fn from_causal_lm<T, B>(model: &CausalLm<T, B>) -> Result<Self, String>
    where
        T: Float + FloatElement + NumericElement + coeus_cpu::RealScalar,
        B: SdpAttentionDispatch<T> + coeus_ops::RotateHalfOps<T> + coeus_ops::CatOps<T> + Default,
    {
        Self::from_causal_lm_with_scheme(model, QuantScheme::Q4Group64, false)
    }

    /// Quantize a merged (non-LoRA) [`CausalLm`] into a pre-packed fused
    /// `Q4Group64` Metal model, optionally keeping `lm_head` in `F16`.
    ///
    /// # Errors
    ///
    /// Returns an error if LoRA adapters are active, dimensions are incompatible,
    /// Metal `ShaderF16` is unavailable, or upload fails.
    pub fn from_causal_lm_with_options<T, B>(
        model: &CausalLm<T, B>,
        keep_lm_head_f16: bool,
    ) -> Result<Self, String>
    where
        T: Float + FloatElement + NumericElement + coeus_cpu::RealScalar,
        B: SdpAttentionDispatch<T> + coeus_ops::RotateHalfOps<T> + coeus_ops::CatOps<T> + Default,
    {
        Self::from_causal_lm_with_scheme(model, QuantScheme::Q4Group64, keep_lm_head_f16)
    }

    /// Quantize a merged (non-LoRA) [`CausalLm`] into a pre-packed fused
    /// `Q4Group64` or `Q8Group64` Metal model, optionally keeping `lm_head` in `F16`.
    ///
    /// # Errors
    ///
    /// Returns an error if LoRA adapters are active, dimensions are incompatible
    /// with `scheme`, Metal `ShaderF16` is unavailable, or upload fails.
    pub fn from_causal_lm_with_scheme<T, B>(
        model: &CausalLm<T, B>,
        scheme: QuantScheme,
        keep_lm_head_f16: bool,
    ) -> Result<Self, String>
    where
        T: Float + FloatElement + NumericElement + coeus_cpu::RealScalar,
        B: SdpAttentionDispatch<T> + coeus_ops::RotateHalfOps<T> + coeus_ops::CatOps<T> + Default,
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
        let vocab = cfg.vocab_size;

        let embed_f32 = tensor_to_f32_vec(&model.embed_tokens.weight.tensor)?;
        let final_norm_f32 = tensor_to_f32_vec(&model.norm.weight.tensor)?;
        let separate_lm_head_f32 = match model.lm_head {
            Some(ref head) => Some(tensor_to_f32_vec(&head.weight.tensor)?),
            None => None,
        };

        let mut raw_layers = Vec::with_capacity(model.layers.len());
        for layer in &model.layers {
            raw_layers.push(extract_decoder_block_raw(layer, cfg, false, scheme)?);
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
        )
    }

    /// Load a HuggingFace `safetensors` directory directly into a fused `Q4Group64` Metal model.
    ///
    /// # Errors
    ///
    /// Returns an error if config/weights/adapter cannot be loaded or Metal upload fails.
    pub fn from_safetensors_dir(dir: &Path, adapter: Option<&Path>) -> Result<Self, String> {
        Self::from_safetensors_dir_with_scheme(dir, adapter, QuantScheme::Q4Group64, false)
    }

    /// Load a HuggingFace `safetensors` directory directly into a fused `Q4Group64`
    /// Metal model with explicit control over `keep_lm_head_f16`.
    ///
    /// # Errors
    ///
    /// Returns an error if config/weights/adapter cannot be loaded or Metal upload fails.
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
    /// `Q4Group64` or `Q8Group64` Metal model with explicit `scheme` and `keep_lm_head_f16`.
    ///
    /// # Errors
    ///
    /// Returns an error if config/weights/adapter cannot be loaded or Metal upload fails.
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
                q_only: None,
                o,
                moh: None,
                ffn: HostFfnRaw::Dense(HostSwiGluRaw {
                    inter,
                    gate,
                    up,
                    down,
                }),
            });
        }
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
    ) -> Result<Self, String> {
        let device = metal_device().map_err(|e| format!("failed to acquire Metal device: {e}"))?;
        let lm_head_src = separate_lm_head_f32.unwrap_or(embed_f32);
        let lm_quant_input = (!keep_lm_head_f16).then_some(lm_head_src);
        let (quantized_layers, lm_head_quant) =
            quantize_all_parallel(raw_layers, lm_quant_input, vocab, qkv_dim, q_dim, d, scheme)?;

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

        let base_non_linear = ((embed_f16.len()
            + final_norm_f16.len()
            + cos_half_f16.len()
            + sin_half_f16.len())
            * 2) as u64;

        let (layers, lm_head, weight_stats) = upload_quantized_layers(
            device,
            quantized_layers,
            lm_head_quant,
            cfg.tie_word_embeddings,
            lm_head_src,
            base_non_linear,
        )?;
        let max_inter = layers
            .iter()
            .map(|l| l.ffn.max_inter())
            .max()
            .unwrap_or(cfg.intermediate_size);
        let mut extra_mlp_inters = Vec::new();
        let mut moe_shapes = Vec::new();
        let mut need_moh_weights = false;
        let mut need_moe_tmp = false;
        for ly in &layers {
            ly.ffn
                .collect_distinct_inters(max_inter, &mut extra_mlp_inters);
            if ly.moh.is_some() {
                need_moh_weights = true;
            }
            if let super::weights::QuantizedFfn::Moe(ref m) = ly.ffn {
                if m.shared_experts.len() > 1 {
                    need_moe_tmp = true;
                }
                let shape = (m.max_routed_top_k(), m.max_routed_inter());
                if shape.0 > 0 && shape.1 > 0 && !moe_shapes.contains(&shape) {
                    moe_shapes.push(shape);
                }
            }
        }
        let extra_scratch_base = ExtraScratchSpec {
            need_moh_weights,
            need_moe_tmp,
            moe_shapes,
            extra_mlp_inters,
            ..ExtraScratchSpec::default()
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
            max_inter,
            extra_scratch_base,
            workspace: Mutex::new(None),
        })
    }
}
