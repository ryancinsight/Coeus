use super::looped_adapter::{GpuScalarGateWeights, MetalLoopAdapter, MetalMolGate};
use super::weights::{
    extract_decoder_block_raw, quantize_all_parallel, tensor_to_f32_vec, to_f16_vec,
    upload_quantized_layers, validate_q4_config, LmHeadStorage, Q4Layer, QuantizedFfn,
};
use super::workspace::{
    ensure_workspace_generic, ExtraScratchSpec, LogitMode, Q4Workspace, StepOutput,
};
use super::{Q4Kernel, Q4MixedQ8Kernel, Q4WeightStats, Q8Kernel, QuantScheme};
use crate::looped::{LoopedCausalLm, LoopedConfig};
use coeus_core::{Float, FloatElement, MoiraiBackend, NumericElement};
use coeus_metal::fused_q4::{ComputeDevice, MetalBuffer, MetalDevice};
use coeus_metal::metal_device;
use coeus_nn::{RotaryEmbedding, SdpAttentionDispatch};
use eunomia::F16;
use std::sync::Mutex;

/// Consolidated, statically monomorphized fused `Q4Group64` / `Q8Group64` Metal
/// decode engine for [`LoopedCausalLm`].
///
/// Reuses 100% of [`super::Q4FusedMetalLm`]'s quantized kernels, KV cache workspace,
/// selective bind-group eviction, and LM-head dispatch while adding:
/// - **Shared-KV `q_only` loops** (loops `r >= 1` skip K/V weight reads & projections)
/// - **Folded/elided `LoopStepAdapter`s** (ReZero no-op skip + identity zero-overhead path)
/// - **PonderNet-aligned MoL early exit** (`B=1` & `B=1..=32`)
/// - **MoH head routing & sparse top-K quantized MoE experts**
/// - **Capped 1M-context RoPE tables + log-length attention scaling**
pub struct LoopedQ4FusedMetalLm {
    /// Looped architecture configuration.
    pub config: LoopedConfig,
    pub(super) scheme: QuantScheme,
    pub(super) device: &'static MetalDevice,
    pub(super) embed_tokens: MetalBuffer<F16>,
    pub(super) prelude: Vec<Q4Layer>,
    pub(super) core: Vec<Q4Layer>,
    pub(super) coda: Vec<Q4Layer>,
    pub(super) loop_adapters: Vec<Vec<MetalLoopAdapter>>,
    pub(super) mol_gates: Vec<MetalMolGate>,
    pub(super) mol_gates_gpu: Vec<GpuScalarGateWeights>,
    pub(super) mod_routers_gpu: Vec<GpuScalarGateWeights>,
    pub(super) final_norm: MetalBuffer<F16>,
    pub(super) lm_head: LmHeadStorage,
    pub(super) cos_half: MetalBuffer<F16>,
    pub(super) sin_half: MetalBuffer<F16>,
    pub(super) rope_rows: usize,
    pub(super) rope_inv_freqs: Vec<f64>,
    pub(super) rope_mscale: f64,
    pub(super) rope_pos_scale: f64,
    pub(super) weight_stats: Q4WeightStats,
    pub(super) max_inter: usize,
    pub(super) extra_scratch_base: ExtraScratchSpec,
    /// Precomputed `(loop_idx, block_idx, kv_cache_idx, readonly)` schedule for
    /// `run_dense_single_batch` (eliminating per-token `Vec` allocations).
    pub(super) dense_core_plan: Vec<(usize, usize, usize, bool)>,
    pub(super) workspace: Mutex<Option<Q4Workspace>>,
}

impl Drop for LoopedQ4FusedMetalLm {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.workspace.lock() {
            *guard = None;
        }
        let n_layers = self.prelude.len() + self.core.len() + self.coda.len();
        let mut victims = Vec::with_capacity(n_layers * 18 + 32);
        victims.push(self.embed_tokens.wgpu_buffer().raw());
        victims.push(self.final_norm.wgpu_buffer().raw());
        victims.push(self.cos_half.wgpu_buffer().raw());
        victims.push(self.sin_half.wgpu_buffer().raw());
        self.lm_head.collect_raw(&mut victims);
        for l in self
            .prelude
            .iter()
            .chain(self.core.iter())
            .chain(self.coda.iter())
        {
            l.collect_raw(&mut victims);
        }
        for row in &self.loop_adapters {
            for ad in row {
                ad.collect_raw(&mut victims);
            }
        }
        for g in self.mol_gates_gpu.iter().chain(self.mod_routers_gpu.iter()) {
            g.collect_raw(&mut victims);
        }
        self.device.evict_bind_group_cache_buffers(&victims);
    }
}

impl LoopedQ4FusedMetalLm {
    /// Return the active quantization scheme (`Q4Group64` or `Q8Group64`).
    #[must_use]
    pub const fn scheme(&self) -> QuantScheme {
        self.scheme
    }

    /// Return static weight packing and compression statistics for this model.
    #[must_use]
    pub const fn weight_stats(&self) -> Q4WeightStats {
        self.weight_stats
    }

    /// Number of unique KV cache slots allocated (`prelude + core + coda` when Shared-KV).
    #[must_use]
    pub fn num_kv_caches(&self) -> usize {
        if self.config.shared_kv_across_loops {
            self.prelude.len() + self.core.len() + self.coda.len()
        } else {
            self.prelude.len() + self.config.num_loops * self.core.len() + self.coda.len()
        }
    }

    /// Release cached workspace buffers and selectively evict their Metal bind groups.
    pub fn clear_workspace(&self) {
        if let Ok(mut guard) = self.workspace.lock() {
            *guard = None;
        }
    }

    /// Quantize a [`LoopedCausalLm`] into a fused `Q4Group64` Metal engine.
    ///
    /// # Errors
    ///
    /// Returns an error if dimensions are incompatible with `Q4Group64` or Metal upload fails.
    pub fn from_looped_causal_lm<T, B>(model: &LoopedCausalLm<T, B>) -> Result<Self, String>
    where
        T: Float + FloatElement + NumericElement + coeus_cpu::RealScalar + 'static,
        B: SdpAttentionDispatch<T>
            + coeus_ops::RotateHalfOps<T>
            + coeus_ops::CatOps<T>
            + coeus_ops::EmbeddingOps<T>
            + Default
            + 'static,
    {
        Self::from_looped_causal_lm_with_scheme(model, QuantScheme::Q4Group64, false)
    }

    /// Quantize a [`LoopedCausalLm`] into a fused `Q4Group64` or `Q8Group64` Metal engine,
    /// folding/eliding identity `LoopStepAdapter`s and packing `q_only` matrices for
    /// read-only Shared-KV recurrent passes.
    ///
    /// # Errors
    ///
    /// Returns an error if dimensions are incompatible with `scheme`, `ShaderF16` is
    /// unavailable, or quantization/upload fails.
    pub fn from_looped_causal_lm_with_scheme<T, B>(
        model: &LoopedCausalLm<T, B>,
        scheme: QuantScheme,
        keep_lm_head_f16: bool,
    ) -> Result<Self, String>
    where
        T: Float + FloatElement + NumericElement + coeus_cpu::RealScalar + 'static,
        B: SdpAttentionDispatch<T>
            + coeus_ops::RotateHalfOps<T>
            + coeus_ops::CatOps<T>
            + coeus_ops::EmbeddingOps<T>
            + Default
            + 'static,
    {
        let cfg = &model.config.base;
        validate_q4_config(cfg, scheme)?;
        let device = metal_device().map_err(|e| format!("failed to acquire Metal device: {e}"))?;

        let d = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let qkv_dim = q_dim + 2 * kv_dim;
        let vocab = cfg.vocab_size;
        let need_q_only = model.config.shared_kv_across_loops && model.config.num_loops > 1;

        let embed_f32 = tensor_to_f32_vec(&model.embed_tokens.weight.tensor)?;
        let final_norm_f32 = tensor_to_f32_vec(&model.norm.weight.tensor)?;
        let separate_lm_head_f32 = match model.lm_head {
            Some(ref head) => Some(tensor_to_f32_vec(&head.weight.tensor)?),
            None => None,
        };

        let n_pre = model.prelude.len();
        let n_core = model.core.len();
        let n_coda = model.coda.len();
        let mut raw_layers = Vec::with_capacity(n_pre + n_core + n_coda);
        for blk in &model.prelude {
            raw_layers.push(extract_decoder_block_raw(blk, cfg, false, scheme)?);
        }
        for blk in &model.core {
            raw_layers.push(extract_decoder_block_raw(blk, cfg, need_q_only, scheme)?);
        }
        for blk in &model.coda {
            raw_layers.push(extract_decoder_block_raw(blk, cfg, false, scheme)?);
        }

        let lm_head_src = separate_lm_head_f32.as_deref().unwrap_or(&embed_f32);
        let lm_quant_input = (!keep_lm_head_f16).then_some(lm_head_src);
        let (quantized_layers, lm_head_quant) =
            quantize_all_parallel(raw_layers, lm_quant_input, vocab, qkv_dim, q_dim, d, scheme)?;

        let rope = RotaryEmbedding::<f32, MoiraiBackend>::with_scaling_capped(
            cfg.max_position_embeddings,
            model.config.rope_table_cap,
            cfg.head_dim,
            cfg.rope_theta,
            cfg.rope_scaling,
        )
        .map_err(|e| e.to_string())?;
        let rope_rows = rope.cos_half.shape()[0];
        let rope_inv_freqs = rope.inv_freqs().to_vec();
        let rope_mscale = rope.mscale();
        let rope_pos_scale = rope.dca_effective_position(1) - rope.dca_effective_position(0);
        let cos_half_f16 = to_f16_vec(rope.cos_half.as_slice());
        let sin_half_f16 = to_f16_vec(rope.sin_half.as_slice());
        let mut embed_f16 = to_f16_vec(&embed_f32);
        // Bake trained NAR mask embedding strictly into `embed_tokens` AFTER `lm_head`
        // packing above so mask tokens never pollute LM-head output logits.
        if let Some((mask_id, ref mask_var)) = model.nar_mask_embed {
            if mask_id < vocab {
                let mask_f16 = to_f16_vec(&tensor_to_f32_vec(&mask_var.tensor)?);
                if mask_f16.len() == d {
                    embed_f16[mask_id * d..(mask_id + 1) * d].copy_from_slice(&mask_f16);
                }
            }
        }
        let final_norm_f16 = to_f16_vec(&final_norm_f32);
        let embed_tokens = device.upload(&embed_f16).map_err(|e| e.to_string())?;
        let final_norm = device.upload(&final_norm_f16).map_err(|e| e.to_string())?;
        let cos_half = device.upload(&cos_half_f16).map_err(|e| e.to_string())?;
        let sin_half = device.upload(&sin_half_f16).map_err(|e| e.to_string())?;

        let base_non_linear = ((embed_f16.len()
            + final_norm_f16.len()
            + cos_half_f16.len()
            + sin_half_f16.len())
            * 2) as u64;
        drop(embed_f16);
        drop(final_norm_f16);
        drop(cos_half_f16);
        drop(sin_half_f16);
        drop(final_norm_f32);
        let tie_f16 = cfg.tie_word_embeddings && model.nar_mask_embed.is_none();
        let need_f16_separate = keep_lm_head_f16 && !tie_f16;
        let (mut all_layers, lm_head, mut weight_stats) = if need_f16_separate {
            let src = separate_lm_head_f32.as_deref().unwrap_or(&embed_f32);
            upload_quantized_layers(
                device,
                quantized_layers,
                lm_head_quant,
                false,
                src,
                base_non_linear,
            )?
        } else {
            drop(separate_lm_head_f32);
            drop(embed_f32);
            upload_quantized_layers(
                device,
                quantized_layers,
                lm_head_quant,
                tie_f16,
                &[],
                base_non_linear,
            )?
        };
        let coda = all_layers.split_off(n_pre + n_core);
        let core = all_layers.split_off(n_pre);
        let prelude = all_layers;

        let mut loop_adapters = Vec::with_capacity(model.loop_adapters.len());
        let mut max_lora_rank = 0usize;
        for row in &model.loop_adapters {
            let mut mrow = Vec::with_capacity(row.len());
            for ad in row {
                let mad =
                    MetalLoopAdapter::from_host(device, ad, d, model.config.use_prelude_injection)?;
                if let Some((_, _, rank)) = mad.loop_lora {
                    max_lora_rank = max_lora_rank.max(rank);
                }
                mrow.push(mad);
            }
            loop_adapters.push(mrow);
        }

        let mut mol_gates = Vec::with_capacity(model.mol_halting_gates.len());
        let mut mol_gates_gpu = Vec::with_capacity(model.mol_halting_gates.len());
        for gate in &model.mol_halting_gates {
            let weight = tensor_to_f32_vec(&gate.weight.tensor)?;
            let bias = match gate.bias {
                Some(ref b) => tensor_to_f32_vec(&b.tensor)?
                    .first()
                    .copied()
                    .unwrap_or(0.0),
                None => 0.0,
            };
            mol_gates_gpu.push(GpuScalarGateWeights::upload(device, &weight, bias)?);
            mol_gates.push(MetalMolGate { weight, bias });
        }

        let mut mod_routers_gpu = Vec::with_capacity(model.mod_routers.len());
        for router in &model.mod_routers {
            let weight = tensor_to_f32_vec(&router.weight.tensor)?;
            let bias = match router.bias {
                Some(ref b) => tensor_to_f32_vec(&b.tensor)?
                    .first()
                    .copied()
                    .unwrap_or(0.0),
                None => 0.0,
            };
            mod_routers_gpu.push(GpuScalarGateWeights::upload(device, &weight, bias)?);
        }
        let gate_gpu_bytes: u64 = mol_gates_gpu
            .iter()
            .chain(mod_routers_gpu.iter())
            .map(|g| g.weight.wgpu_buffer().raw().size())
            .sum();
        weight_stats.non_linear_f16_bytes += gate_gpu_bytes;
        weight_stats.total_device_bytes += gate_gpu_bytes;

        let max_inter = prelude
            .iter()
            .chain(core.iter())
            .chain(coda.iter())
            .map(|l| l.ffn.max_inter())
            .max()
            .unwrap_or(cfg.intermediate_size);

        let mut extra_mlp_inters = Vec::new();
        let mut moe_shapes = Vec::new();
        let mut need_moh_weights = false;
        let mut need_moe_tmp = false;
        for ly in prelude.iter().chain(core.iter()).chain(coda.iter()) {
            ly.ffn
                .collect_distinct_inters(max_inter, &mut extra_mlp_inters);
            if ly.moh.is_some() {
                need_moh_weights = true;
            }
            if let QuantizedFfn::Moe(ref m) = ly.ffn {
                if m.shared_experts.len() > 1 {
                    need_moe_tmp = true;
                }
                let shape = (m.max_routed_top_k(), m.max_routed_inter());
                if shape.0 > 0 && shape.1 > 0 && !moe_shapes.contains(&shape) {
                    moe_shapes.push(shape);
                }
            }
        }
        let need_loop_buffers = loop_adapters.iter().flatten().any(|ad| !ad.is_identity);
        let extra_scratch_base = ExtraScratchSpec {
            need_loop_buffers,
            need_prelude_ctx: model.config.use_prelude_injection,
            max_lora_rank,
            need_moh_weights,
            need_moe_tmp,
            moe_shapes,
            need_mol_weighted: model.config.mol.enabled && model.config.num_loops > 1,
            need_mol_row_weights: false,
            need_sparse_mol_mod: false,
            sparse_num_loops: model.config.num_loops.max(1),
            extra_mlp_inters,
        };

        let mut dense_core_plan = Vec::with_capacity(model.config.num_loops * core.len());
        let shared_kv = model.config.shared_kv_across_loops;
        let core_base = prelude.len();
        for (r, row) in loop_adapters
            .iter()
            .enumerate()
            .take(model.config.num_loops)
        {
            for (b, ad) in row.iter().enumerate().take(core.len()) {
                let (c_idx, readonly) = if shared_kv {
                    (core_base + b, r > 0)
                } else {
                    (core_base + r * core.len() + b, false)
                };
                if ad.is_noop && readonly {
                    continue;
                }
                dense_core_plan.push((r, b, c_idx, readonly));
            }
        }

        Ok(Self {
            config: model.config.clone(),
            scheme,
            device,
            embed_tokens,
            prelude,
            core,
            coda,
            loop_adapters,
            mol_gates,
            mol_gates_gpu,
            mod_routers_gpu,
            final_norm,
            lm_head,
            cos_half,
            sin_half,
            rope_rows,
            rope_inv_freqs,
            rope_mscale,
            rope_pos_scale,
            weight_stats,
            max_inter,
            extra_scratch_base,
            dense_core_plan,
            workspace: Mutex::new(None),
        })
    }

    pub(super) fn max_supported_pos(&self) -> usize {
        self.config.base.max_position_embeddings
    }

    /// Populate `ws.dyn_cos_half` / `ws.dyn_sin_half` (reusing `ws.host_dyn_cos` /
    /// `ws.host_dyn_sin`) when decoding past `rope_table_cap` (supporting full 1M-context
    /// capped RoPE with zero per-step heap allocations).
    pub(super) fn prepare_dyn_rope_tables_if_needed(
        &self,
        ws: &mut Q4Workspace,
        pos_offset: usize,
        seq_len: usize,
    ) -> Result<bool, String> {
        if pos_offset.saturating_add(seq_len) <= self.rope_rows {
            return Ok(false);
        }
        let half_dim = self.rope_inv_freqs.len();
        let total = coeus_metal::fused_q4::FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q * half_dim;
        if ws.host_dyn_cos.len() < total {
            ws.host_dyn_cos.resize(total, F16::from_f32(0.0));
        }
        if ws.host_dyn_sin.len() < total {
            ws.host_dyn_sin.resize(total, F16::from_f32(0.0));
        }
        ws.host_dyn_cos[..total].fill(F16::from_f32(0.0));
        ws.host_dyn_sin[..total].fill(F16::from_f32(0.0));
        for row in 0..seq_len {
            let eff_pos = ((pos_offset + row) as f64) * self.rope_pos_scale;
            let base = row * half_dim;
            for (i, &freq) in self.rope_inv_freqs.iter().enumerate() {
                let angle = eff_pos * freq;
                ws.host_dyn_cos[base + i] = F16::from_f32((angle.cos() * self.rope_mscale) as f32);
                ws.host_dyn_sin[base + i] = F16::from_f32((angle.sin() * self.rope_mscale) as f32);
            }
        }
        self.device
            .write_buffer(&ws.dyn_cos_half, &ws.host_dyn_cos[..total])
            .map_err(|e| e.to_string())?;
        self.device
            .write_buffer(&ws.dyn_sin_half, &ws.host_dyn_sin[..total])
            .map_err(|e| e.to_string())?;
        Ok(true)
    }

    pub(super) fn resolve_rope_tables<'a>(
        &'a self,
        ws: &'a Q4Workspace,
        pos_offset: usize,
        use_dyn: bool,
    ) -> (&'a MetalBuffer<F16>, &'a MetalBuffer<F16>, usize) {
        if use_dyn {
            (&ws.dyn_cos_half, &ws.dyn_sin_half, 0)
        } else {
            (&self.cos_half, &self.sin_half, pos_offset)
        }
    }

    pub(super) fn ensure_workspace<'a>(
        &self,
        slot: &'a mut Option<Q4Workspace>,
        batch: usize,
        required_kv_len: usize,
    ) -> Result<&'a mut Q4Workspace, String> {
        ensure_workspace_generic(
            self.device,
            &self.config.base,
            self.num_kv_caches(),
            self.max_supported_pos(),
            slot,
            batch,
            required_kv_len,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_chunk_into(
        &self,
        ws: &mut Q4Workspace,
        tokens: &[u32],
        seq_len: usize,
        pos_offset: usize,
        kv_write_offset: usize,
        kv_len_after: usize,
        mode: LogitMode,
        allow_mol_early_exit: bool,
        bidirectional_block: bool,
    ) -> Result<(usize, usize), String> {
        match self.scheme {
            QuantScheme::Q4Group64 => self.forward_chunk_mono_into::<Q4Kernel>(
                ws,
                tokens,
                seq_len,
                pos_offset,
                kv_write_offset,
                kv_len_after,
                mode,
                allow_mol_early_exit,
                bidirectional_block,
            ),
            QuantScheme::Q8Group64 => self.forward_chunk_mono_into::<Q8Kernel>(
                ws,
                tokens,
                seq_len,
                pos_offset,
                kv_write_offset,
                kv_len_after,
                mode,
                allow_mol_early_exit,
                bidirectional_block,
            ),
            QuantScheme::Q4MixedQ8 => self.forward_chunk_mono_into::<Q4MixedQ8Kernel>(
                ws,
                tokens,
                seq_len,
                pos_offset,
                kv_write_offset,
                kv_len_after,
                mode,
                allow_mol_early_exit,
                bidirectional_block,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_chunk(
        &self,
        ws: &mut Q4Workspace,
        tokens: &[u32],
        seq_len: usize,
        pos_offset: usize,
        kv_write_offset: usize,
        kv_len_after: usize,
        mode: LogitMode,
        allow_mol_early_exit: bool,
        bidirectional_block: bool,
    ) -> Result<(StepOutput, usize), String> {
        let is_logits = matches!(
            mode,
            LogitMode::LastTokenOnly { greedy: false } | LogitMode::AllTokensLogits
        );
        let is_argmax = matches!(
            mode,
            LogitMode::LastTokenOnly { greedy: true } | LogitMode::AllTokensGreedy
        );
        let (out_len, used_loops) = self.forward_chunk_into(
            ws,
            tokens,
            seq_len,
            pos_offset,
            kv_write_offset,
            kv_len_after,
            mode,
            allow_mol_early_exit,
            bidirectional_block,
        )?;
        let out = if is_argmax {
            StepOutput::Argmax(ws.host_argmax_u32[..out_len].to_vec())
        } else if is_logits {
            StepOutput::Logits(ws.host_logits_f16[..out_len].to_vec())
        } else {
            StepOutput::None
        };
        Ok((out, used_loops))
    }
}
