use super::weights::LmHeadStorage;
use super::{Q4DecodeTelemetry, Q4WeightStats};
use crate::config::CausalLmConfig;
use crate::generate::GenerationConfig;
use coeus_metal::fused_q4::{
    Buffer, ComputeDevice, DeviceBuffer, HephaestusError, MetalBuffer, MetalDevice,
    FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q,
};
use coeus_metal::{
    metal_bind_group_cache_stats, metal_storage_pool_stats, BindGroupCacheStats, StoragePoolStats,
};
use eunomia::F16;

pub(crate) enum LogitMode {
    None,
    LastTokenOnly { greedy: bool },
    AllTokensGreedy,
    AllTokensLogits,
}

pub(crate) enum StepOutput {
    None,
    #[expect(
        dead_code,
        reason = "kept for symmetry with LoopedQ4FusedMetalLm::forward_chunk argmax mode"
    )]
    Argmax(Vec<u32>),
    Logits(Vec<F16>),
}

/// Optional scratch buffers allocated ONLY when required by looped adapters,
/// MoH head routing, or sparse MoE experts (zero overhead for dense models).
#[derive(Clone, Default)]
pub(crate) struct ExtraScratchSpec {
    pub(crate) need_loop_buffers: bool,
    pub(crate) need_prelude_ctx: bool,
    pub(crate) max_lora_rank: usize,
    pub(crate) need_moh_weights: bool,
    pub(crate) need_moe_tmp: bool,
    /// Distinct `(top_k, routed_inter)` shapes required by indexed GPU SparseMoE layers.
    pub(crate) moe_shapes: Vec<(usize, usize)>,
    pub(crate) need_mol_weighted: bool,
    pub(crate) need_mol_row_weights: bool,
    pub(crate) need_sparse_mol_mod: bool,
    pub(crate) sparse_num_loops: usize,
    /// Distinct FFN intermediate widths other than the primary `mlp_buf` width
    /// (e.g., when routed MoE experts have a different width than shared experts).
    pub(crate) extra_mlp_inters: Vec<usize>,
}

pub(crate) type MoeShapeScratch = (
    usize,
    usize,
    MetalBuffer<u32>,
    MetalBuffer<f32>,
    MetalBuffer<F16>,
);
pub(crate) type MoeBufferTriple<'a> = (
    &'a MetalBuffer<u32>,
    &'a MetalBuffer<f32>,
    &'a MetalBuffer<F16>,
);

/// Device-resident zero-D2H scratch buffers for SparseMoL halting & SparseMoD compaction.
pub(crate) struct SparseDepthScratch {
    pub(crate) dummy_norm_buf: MetalBuffer<F16>,
    pub(crate) dummy_hw_buf: MetalBuffer<F16>,
    pub(crate) mol_remain_buf: MetalBuffer<f32>,
    pub(crate) mol_cum_halt_buf: MetalBuffer<f32>,
    pub(crate) mol_active_mask_buf: MetalBuffer<u32>,
    pub(crate) mol_active_rows_buf: MetalBuffer<u32>,
    pub(crate) mol_active_count_buf: MetalBuffer<u32>,
    pub(crate) mol_loop_counts_buf: MetalBuffer<u32>,
    pub(crate) mod_selected_rows_buf: MetalBuffer<u32>,
    pub(crate) mod_selected_weights_buf: MetalBuffer<f32>,
    pub(crate) mod_active_count_buf: MetalBuffer<u32>,
    pub(crate) compact_h_buf: MetalBuffer<F16>,
    pub(crate) compact_delta_buf: MetalBuffer<F16>,
    pub(crate) ones_weights_buf: MetalBuffer<f32>,
}

impl SparseDepthScratch {
    fn allocate(
        dev: &MetalDevice,
        batch: usize,
        d: usize,
        num_loops: usize,
    ) -> Result<Self, String> {
        let one_f16 = [F16::from_f32(1.0)];
        let ones = vec![1.0_f32; batch.max(1)];
        let mk = |name: &str, e: HephaestusError| format!("Q4 scratch alloc {name}: {e}");
        Ok(Self {
            dummy_norm_buf: dev.upload(&one_f16).map_err(|e| mk("dummy_norm_buf", e))?,
            dummy_hw_buf: dev.upload(&one_f16).map_err(|e| mk("dummy_hw_buf", e))?,
            mol_remain_buf: dev
                .alloc_zeroed::<f32>(batch)
                .map_err(|e| mk("mol_remain_buf", e))?,
            mol_cum_halt_buf: dev
                .alloc_zeroed::<f32>(batch)
                .map_err(|e| mk("mol_cum_halt_buf", e))?,
            mol_active_mask_buf: dev
                .alloc_zeroed::<u32>(batch)
                .map_err(|e| mk("mol_active_mask_buf", e))?,
            mol_active_rows_buf: dev
                .alloc_zeroed::<u32>(batch)
                .map_err(|e| mk("mol_active_rows_buf", e))?,
            mol_active_count_buf: dev
                .alloc_zeroed::<u32>(4)
                .map_err(|e| mk("mol_active_count_buf", e))?,
            mol_loop_counts_buf: dev
                .alloc_zeroed::<u32>(num_loops.max(1))
                .map_err(|e| mk("mol_loop_counts_buf", e))?,
            mod_selected_rows_buf: dev
                .alloc_zeroed::<u32>(batch)
                .map_err(|e| mk("mod_selected_rows_buf", e))?,
            mod_selected_weights_buf: dev
                .alloc_zeroed::<f32>(batch)
                .map_err(|e| mk("mod_selected_weights_buf", e))?,
            mod_active_count_buf: dev
                .alloc_zeroed::<u32>(4)
                .map_err(|e| mk("mod_active_count_buf", e))?,
            compact_h_buf: dev
                .alloc_zeroed::<F16>(batch * d)
                .map_err(|e| mk("compact_h_buf", e))?,
            compact_delta_buf: dev
                .alloc_zeroed::<F16>(batch * d)
                .map_err(|e| mk("compact_delta_buf", e))?,
            ones_weights_buf: dev.upload(&ones).map_err(|e| mk("ones_weights_buf", e))?,
        })
    }

    fn collect_raw<'a>(&'a self, out: &mut Vec<&'a Buffer>) {
        out.push(self.dummy_norm_buf.wgpu_buffer().raw());
        out.push(self.dummy_hw_buf.wgpu_buffer().raw());
        out.push(self.mol_remain_buf.wgpu_buffer().raw());
        out.push(self.mol_cum_halt_buf.wgpu_buffer().raw());
        out.push(self.mol_active_mask_buf.wgpu_buffer().raw());
        out.push(self.mol_active_rows_buf.wgpu_buffer().raw());
        out.push(self.mol_active_count_buf.wgpu_buffer().raw());
        out.push(self.mol_loop_counts_buf.wgpu_buffer().raw());
        out.push(self.mod_selected_rows_buf.wgpu_buffer().raw());
        out.push(self.mod_selected_weights_buf.wgpu_buffer().raw());
        out.push(self.mod_active_count_buf.wgpu_buffer().raw());
        out.push(self.compact_h_buf.wgpu_buffer().raw());
        out.push(self.compact_delta_buf.wgpu_buffer().raw());
        out.push(self.ones_weights_buf.wgpu_buffer().raw());
    }
}

pub(crate) struct Q4StepScratch {
    pub(crate) token_ids: MetalBuffer<u32>,
    pub(crate) h_buf: MetalBuffer<F16>,
    pub(crate) normed_buf: MetalBuffer<F16>,
    pub(crate) qkv_buf: MetalBuffer<F16>,
    pub(crate) q_rot_buf: MetalBuffer<F16>,
    pub(crate) attn_raw_buf: MetalBuffer<F16>,
    pub(crate) attn_merged_buf: Option<MetalBuffer<F16>>,
    pub(crate) proj_buf: MetalBuffer<F16>,
    pub(crate) mlp_inter: usize,
    pub(crate) mlp_buf: MetalBuffer<F16>,
    pub(crate) extra_mlp_bufs: Vec<(usize, MetalBuffer<F16>)>,
    pub(crate) logits_buf: Option<MetalBuffer<F16>>,
    pub(crate) argmax_buf: Option<MetalBuffer<u32>>,
    // Optional Looped / MoH / MoE scratch buffers:
    pub(crate) loop_prev_buf: Option<MetalBuffer<F16>>,
    pub(crate) prelude_ctx_buf: Option<MetalBuffer<F16>>,
    pub(crate) mol_weighted_buf: Option<MetalBuffer<F16>>,
    pub(crate) mol_row_weights_buf: Option<MetalBuffer<F16>>,
    pub(crate) lora_mid_buf: Option<MetalBuffer<F16>>,
    pub(crate) moh_weights_buf: Option<MetalBuffer<F16>>,
    pub(crate) moe_tmp_buf: Option<MetalBuffer<F16>>,
    /// Exact-sized `(top_k, inter, indices, weights, mlp_in)` buffers per SparseMoE shape.
    pub(crate) moe_scratch_by_shape: Vec<MoeShapeScratch>,
    /// Optional zero-D2H SparseMoL/SparseMoD compaction buffers.
    pub(crate) sparse_depth: Option<SparseDepthScratch>,
}

impl Q4StepScratch {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn allocate(
        dev: &MetalDevice,
        batch: usize,
        seq_len: usize,
        d: usize,
        qkv_dim: usize,
        q_dim: usize,
        n_q: usize,
        inter: usize,
        vocab: usize,
        need_full_logits: bool,
        extra: ExtraScratchSpec,
    ) -> Result<Self, String> {
        let m = batch.checked_mul(seq_len).ok_or_else(|| {
            format!("Q4 scratch size overflow: batch={batch} * seq_len={seq_len}")
        })?;
        let md = m
            .checked_mul(d)
            .ok_or_else(|| format!("Q4 scratch size overflow: m={m} * d={d}"))?;
        let mqkv = m
            .checked_mul(qkv_dim)
            .ok_or_else(|| format!("Q4 scratch size overflow: m={m} * qkv_dim={qkv_dim}"))?;
        let mq = m
            .checked_mul(q_dim)
            .ok_or_else(|| format!("Q4 scratch size overflow: m={m} * q_dim={q_dim}"))?;
        let mvocab = m
            .checked_mul(vocab)
            .ok_or_else(|| format!("Q4 scratch size overflow: m={m} * vocab={vocab}"))?;
        let token_ids = dev
            .alloc_zeroed::<u32>(m)
            .map_err(|e| format!("Q4 scratch alloc token_ids({m}): {e}"))?;
        let h_buf = dev
            .alloc_uninitialized::<F16>(md)
            .map_err(|e| format!("Q4 scratch alloc h_buf: {e}"))?;
        let normed_buf = dev
            .alloc_uninitialized::<F16>(md)
            .map_err(|e| format!("Q4 scratch alloc normed_buf: {e}"))?;
        let qkv_buf = dev
            .alloc_uninitialized::<F16>(mqkv)
            .map_err(|e| format!("Q4 scratch alloc qkv_buf: {e}"))?;
        let q_rot_buf = dev
            .alloc_uninitialized::<F16>(mq)
            .map_err(|e| format!("Q4 scratch alloc q_rot_buf: {e}"))?;
        let attn_raw_buf = dev
            .alloc_uninitialized::<F16>(mq)
            .map_err(|e| format!("Q4 scratch alloc attn_raw_buf: {e}"))?;
        let attn_merged_buf = if seq_len > 1 {
            Some(
                dev.alloc_uninitialized::<F16>(mq)
                    .map_err(|e| format!("Q4 scratch alloc attn_merged_buf: {e}"))?,
            )
        } else {
            None
        };
        let proj_buf = dev
            .alloc_uninitialized::<F16>(md)
            .map_err(|e| format!("Q4 scratch alloc proj_buf: {e}"))?;
        let minter = m
            .checked_mul(inter)
            .ok_or_else(|| format!("Q4 scratch size overflow: m={m} * inter={inter}"))?;
        let mlp_buf = dev
            .alloc_uninitialized::<F16>(minter)
            .map_err(|e| format!("Q4 scratch alloc mlp_buf: {e}"))?;
        let mut extra_mlp_bufs = Vec::new();
        for w in extra.extra_mlp_inters {
            if w != inter && !extra_mlp_bufs.iter().any(|&(ew, _)| ew == w) {
                let mw = m
                    .checked_mul(w)
                    .ok_or_else(|| format!("Q4 scratch size overflow: m={m} * extra_inter={w}"))?;
                let buf = dev
                    .alloc_uninitialized::<F16>(mw)
                    .map_err(|e| format!("Q4 scratch alloc extra_mlp_buf({w}): {e}"))?;
                extra_mlp_bufs.push((w, buf));
            }
        }
        let (logits_buf, argmax_buf) = if need_full_logits {
            (
                Some(
                    dev.alloc_uninitialized::<F16>(mvocab)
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
        let loop_prev_buf = if extra.need_loop_buffers {
            Some(
                dev.alloc_uninitialized::<F16>(md)
                    .map_err(|e| format!("Q4 scratch alloc loop_prev_buf: {e}"))?,
            )
        } else {
            None
        };
        let prelude_ctx_buf = if extra.need_prelude_ctx {
            Some(
                dev.alloc_uninitialized::<F16>(md)
                    .map_err(|e| format!("Q4 scratch alloc prelude_ctx_buf: {e}"))?,
            )
        } else {
            None
        };
        let mol_weighted_buf = if extra.need_mol_weighted {
            Some(
                dev.alloc_uninitialized::<F16>(md)
                    .map_err(|e| format!("Q4 scratch alloc mol_weighted_buf: {e}"))?,
            )
        } else {
            None
        };
        let mol_row_weights_buf = if extra.need_mol_row_weights {
            Some(
                dev.alloc_uninitialized::<F16>(m)
                    .map_err(|e| format!("Q4 scratch alloc mol_row_weights_buf: {e}"))?,
            )
        } else {
            None
        };
        let lora_mid_buf = if extra.max_lora_rank > 0 {
            let elems = m.checked_mul(extra.max_lora_rank).ok_or_else(|| {
                format!(
                    "Q4 scratch size overflow: m={m} * max_lora_rank={}",
                    extra.max_lora_rank
                )
            })?;
            Some(
                dev.alloc_uninitialized::<F16>(elems)
                    .map_err(|e| format!("Q4 scratch alloc lora_mid_buf: {e}"))?,
            )
        } else {
            None
        };
        let moh_weights_buf = if extra.need_moh_weights {
            let elems = m
                .checked_mul(n_q)
                .ok_or_else(|| format!("Q4 scratch size overflow: m={m} * n_q={n_q}"))?;
            Some(
                dev.alloc_uninitialized::<F16>(elems)
                    .map_err(|e| format!("Q4 scratch alloc moh_weights_buf: {e}"))?,
            )
        } else {
            None
        };
        let moe_tmp_buf = if extra.need_moe_tmp {
            Some(
                dev.alloc_uninitialized::<F16>(md)
                    .map_err(|e| format!("Q4 scratch alloc moe_tmp_buf: {e}"))?,
            )
        } else {
            None
        };

        let mut moe_scratch_by_shape: Vec<MoeShapeScratch> = Vec::new();
        for &(top_k, r_inter) in &extra.moe_shapes {
            if top_k == 0
                || r_inter == 0
                || moe_scratch_by_shape
                    .iter()
                    .any(|&(tk, ri, _, _, _)| tk == top_k && ri == r_inter)
            {
                continue;
            }
            let idx_len = m
                .checked_mul(top_k)
                .ok_or_else(|| format!("Q4 scratch size overflow: m={m} * top_k={top_k}"))?;
            let mlp_elems = idx_len.checked_mul(r_inter).ok_or_else(|| {
                format!("Q4 scratch size overflow: idx_len={idx_len} * r_inter={r_inter}")
            })?;
            let idx_buf = dev
                .alloc_uninitialized::<u32>(idx_len)
                .map_err(|e| format!("Q4 scratch alloc moe_indices_buf({top_k}): {e}"))?;
            let w_buf = dev
                .alloc_uninitialized::<f32>(idx_len)
                .map_err(|e| format!("Q4 scratch alloc moe_weights_buf({top_k}): {e}"))?;
            let mlp_buf = dev
                .alloc_uninitialized::<F16>(mlp_elems)
                .map_err(|e| format!("Q4 scratch alloc moe_mlp_buf({top_k}x{r_inter}): {e}"))?;
            moe_scratch_by_shape.push((top_k, r_inter, idx_buf, w_buf, mlp_buf));
        }

        let sparse_depth = if extra.need_sparse_mol_mod {
            Some(SparseDepthScratch::allocate(
                dev,
                m,
                d,
                extra.sparse_num_loops,
            )?)
        } else {
            None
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
            mlp_inter: inter,
            mlp_buf,
            extra_mlp_bufs,
            logits_buf,
            argmax_buf,
            loop_prev_buf,
            prelude_ctx_buf,
            mol_weighted_buf,
            mol_row_weights_buf,
            lora_mid_buf,
            moh_weights_buf,
            moe_tmp_buf,
            moe_scratch_by_shape,
            sparse_depth,
        })
    }

    pub(crate) fn ensure_sparse_depth(
        &mut self,
        dev: &MetalDevice,
        rows: usize,
        d: usize,
        num_loops: usize,
    ) -> Result<(), String> {
        let needs_alloc = self.sparse_depth.as_ref().is_none_or(|sd| {
            sd.mol_remain_buf.len() != rows || sd.mol_loop_counts_buf.len() < num_loops.max(1)
        });
        if needs_alloc {
            self.sparse_depth = Some(SparseDepthScratch::allocate(dev, rows, d, num_loops)?);
        }
        Ok(())
    }

    pub(crate) fn ensure_mol_row_weights(
        &mut self,
        dev: &MetalDevice,
        m: usize,
    ) -> Result<(), String> {
        if self.mol_row_weights_buf.is_none() {
            self.mol_row_weights_buf = Some(
                dev.alloc_uninitialized::<F16>(m)
                    .map_err(|e| format!("Q4 scratch alloc mol_row_weights_buf: {e}"))?,
            );
        }
        Ok(())
    }

    pub(crate) fn ensure_full_logits(
        &mut self,
        dev: &MetalDevice,
        m: usize,
        vocab: usize,
    ) -> Result<(), String> {
        if self.logits_buf.is_none() {
            let elems = m
                .checked_mul(vocab)
                .ok_or_else(|| format!("Q4 logits_buf size overflow: {m} * {vocab}"))?;
            self.logits_buf = Some(
                dev.alloc_uninitialized::<F16>(elems)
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

    pub(crate) fn collect_raw_buffers<'a>(&'a self, out: &mut Vec<&'a Buffer>) {
        out.push(self.token_ids.wgpu_buffer().raw());
        out.push(self.h_buf.wgpu_buffer().raw());
        out.push(self.normed_buf.wgpu_buffer().raw());
        out.push(self.qkv_buf.wgpu_buffer().raw());
        out.push(self.q_rot_buf.wgpu_buffer().raw());
        out.push(self.attn_raw_buf.wgpu_buffer().raw());
        for opt in [
            &self.attn_merged_buf,
            &self.logits_buf,
            &self.loop_prev_buf,
            &self.prelude_ctx_buf,
            &self.mol_weighted_buf,
            &self.mol_row_weights_buf,
            &self.lora_mid_buf,
            &self.moh_weights_buf,
            &self.moe_tmp_buf,
        ]
        .into_iter()
        .flatten()
        {
            out.push(opt.wgpu_buffer().raw());
        }
        out.push(self.proj_buf.wgpu_buffer().raw());
        out.push(self.mlp_buf.wgpu_buffer().raw());
        for (_, buf) in &self.extra_mlp_bufs {
            out.push(buf.wgpu_buffer().raw());
        }
        for (_, _, idx_b, w_b, mlp_b) in &self.moe_scratch_by_shape {
            out.push(idx_b.wgpu_buffer().raw());
            out.push(w_b.wgpu_buffer().raw());
            out.push(mlp_b.wgpu_buffer().raw());
        }
        if let Some(ref b) = self.argmax_buf {
            out.push(b.wgpu_buffer().raw());
        }
        if let Some(ref sd) = self.sparse_depth {
            sd.collect_raw(out);
        }
    }

    /// Return the exact-sized `(indices, weights, mlp_in)` buffers for `(top_k, inter)`.
    pub(crate) fn moe_buffers_for(
        &self,
        top_k: usize,
        inter: usize,
    ) -> Result<MoeBufferTriple<'_>, HephaestusError> {
        for (tk, ri, idx_b, w_b, mlp_b) in &self.moe_scratch_by_shape {
            if *tk == top_k && *ri == inter {
                return Ok((idx_b, w_b, mlp_b));
            }
        }
        Err(hephaestus_core_err(&format!(
            "missing exact-sized GPU SparseMoE scratch buffers for top_k={top_k}, inter={inter}"
        )))
    }

    /// Return the exact-sized `[m, inter]` FFN scratch buffer for `inter`.
    pub(crate) fn mlp_buf_for(&self, inter: usize) -> Result<&MetalBuffer<F16>, HephaestusError> {
        if inter == self.mlp_inter {
            return Ok(&self.mlp_buf);
        }
        for (w, buf) in &self.extra_mlp_bufs {
            if *w == inter {
                return Ok(buf);
            }
        }
        Err(hephaestus_core_err(&format!(
            "missing exact-sized mlp_buf for intermediate_size={inter} (primary={})",
            self.mlp_inter
        )))
    }
}

pub(crate) struct Q4Workspace {
    pub(crate) device: &'static MetalDevice,
    pub(crate) batch: usize,
    pub(crate) kv_stride: usize,
    pub(crate) k_caches: Vec<MetalBuffer<F16>>,
    pub(crate) v_caches: Vec<MetalBuffer<F16>>,
    /// Indexed by `seq_len` (`1..=8`); each entry is sized for `m = batch * seq_len`.
    pub(crate) scratch_by_seq: [Option<Q4StepScratch>; FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q + 1],
    /// Compact `[batch, d]` staging buffer for extracting the last prefill token row.
    pub(crate) last_normed_buf: MetalBuffer<F16>,
    /// Compact `[batch, vocab]` logits buffer for `LastTokenOnly` steps.
    pub(crate) last_logits_buf: MetalBuffer<F16>,
    /// Compact `[batch]` argmax output buffer for `LastTokenOnly` steps.
    pub(crate) last_argmax_buf: MetalBuffer<u32>,
    /// Tiny `[FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q, d_head / 2]` staging tables for
    /// on-demand RoPE evaluation past `rope_table_cap` (1M-context capped RoPE).
    pub(crate) dyn_cos_half: MetalBuffer<F16>,
    pub(crate) dyn_sin_half: MetalBuffer<F16>,
    /// Reusable host staging buffers avoiding per-step heap allocations in steady state.
    pub(crate) host_logits_f16: Vec<F16>,
    pub(crate) host_row_f32: Vec<f32>,
    pub(crate) host_argmax_u32: Vec<u32>,
    pub(crate) host_dyn_cos: Vec<F16>,
    pub(crate) host_dyn_sin: Vec<F16>,
}

impl Drop for Q4Workspace {
    fn drop(&mut self) {
        let mut victims = Vec::with_capacity(
            self.k_caches.len()
                + self.v_caches.len()
                + 5
                + (FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q + 1) * 18,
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
        victims.push(self.dyn_cos_half.wgpu_buffer().raw());
        victims.push(self.dyn_sin_half.wgpu_buffer().raw());
        for s in self.scratch_by_seq.iter().flatten() {
            s.collect_raw_buffers(&mut victims);
        }
        self.device.evict_bind_group_cache_buffers(&victims);
    }
}

pub(crate) fn next_kv_stride(required: usize, max_pos: usize) -> usize {
    let min_stride = 512usize.min(max_pos.max(required));
    let target = required.max(min_stride);
    let pow2 = target
        .checked_next_power_of_two()
        .unwrap_or_else(|| max_pos.max(required));
    pow2.min(max_pos.max(required))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn ensure_workspace_generic<'a>(
    device: &'static MetalDevice,
    cfg: &CausalLmConfig,
    num_kv_caches: usize,
    max_kv_pos: usize,
    slot: &'a mut Option<Q4Workspace>,
    batch: usize,
    required_kv_len: usize,
) -> Result<&'a mut Q4Workspace, String> {
    let partial_kv_grow = slot
        .as_ref()
        .is_some_and(|ws| ws.batch == batch && ws.kv_stride < required_kv_len);
    if partial_kv_grow {
        let kv_stride = next_kv_stride(required_kv_len, max_kv_pos);
        let n_kv = cfg.num_key_value_heads;
        let d_head = cfg.head_dim;
        let kv_elems = batch
            .checked_mul(n_kv)
            .and_then(|v| v.checked_mul(kv_stride))
            .and_then(|v| v.checked_mul(d_head))
            .ok_or_else(|| {
                format!(
                    "Q4 KV cache size overflow: batch={batch}, n_kv={n_kv}, stride={kv_stride}, d_head={d_head}"
                )
            })?;
        // Allocate new KV buffers BEFORE evicting/replacing old ones (strong exception safety),
        // keeping `scratch_by_seq`, `last_*_buf`, `dyn_*_buf`, and host scratch warm.
        let mut new_k = Vec::with_capacity(num_kv_caches);
        let mut new_v = Vec::with_capacity(num_kv_caches);
        for _ in 0..num_kv_caches {
            new_k.push(
                device
                    .alloc_uninitialized::<F16>(kv_elems)
                    .map_err(|e| format!("Q4 KV cache K alloc({kv_elems}): {e}"))?,
            );
            new_v.push(
                device
                    .alloc_uninitialized::<F16>(kv_elems)
                    .map_err(|e| format!("Q4 KV cache V alloc({kv_elems}): {e}"))?,
            );
        }
        let ws = slot
            .as_mut()
            .ok_or_else(|| "Q4 workspace partial grow invariant violated".to_owned())?;
        let mut victims = Vec::with_capacity(ws.k_caches.len() + ws.v_caches.len());
        for b in ws.k_caches.iter().chain(ws.v_caches.iter()) {
            victims.push(b.wgpu_buffer().raw());
        }
        device.evict_bind_group_cache_buffers(&victims);
        ws.k_caches = new_k;
        ws.v_caches = new_v;
        ws.kv_stride = kv_stride;
        return Ok(ws);
    }
    let needs_alloc = slot.as_ref().is_none_or(|ws| ws.batch != batch);
    if needs_alloc {
        *slot = None;
        let kv_stride = next_kv_stride(required_kv_len, max_kv_pos);
        let n_kv = cfg.num_key_value_heads;
        let d_head = cfg.head_dim;
        let d = cfg.hidden_size;
        let vocab = cfg.vocab_size;
        let kv_elems = batch
            .checked_mul(n_kv)
            .and_then(|v| v.checked_mul(kv_stride))
            .and_then(|v| v.checked_mul(d_head))
            .ok_or_else(|| {
                format!(
                    "Q4 KV cache size overflow: batch={batch}, n_kv={n_kv}, stride={kv_stride}, d_head={d_head}"
                )
            })?;
        let last_normed_elems = batch
            .checked_mul(d)
            .ok_or_else(|| format!("Q4 last_normed overflow: batch={batch} * d={d}"))?;
        let last_logits_elems = batch
            .checked_mul(vocab)
            .ok_or_else(|| format!("Q4 last_logits overflow: batch={batch} * vocab={vocab}"))?;
        let mut k_caches = Vec::with_capacity(num_kv_caches);
        let mut v_caches = Vec::with_capacity(num_kv_caches);
        for _ in 0..num_kv_caches {
            k_caches.push(
                device
                    .alloc_uninitialized::<F16>(kv_elems)
                    .map_err(|e| format!("Q4 KV cache K alloc({kv_elems}): {e}"))?,
            );
            v_caches.push(
                device
                    .alloc_uninitialized::<F16>(kv_elems)
                    .map_err(|e| format!("Q4 KV cache V alloc({kv_elems}): {e}"))?,
            );
        }
        let last_normed_buf = device
            .alloc_uninitialized::<F16>(last_normed_elems)
            .map_err(|e| format!("Q4 last_normed alloc: {e}"))?;
        let last_logits_buf = device
            .alloc_uninitialized::<F16>(last_logits_elems)
            .map_err(|e| format!("Q4 last_logits alloc: {e}"))?;
        let last_argmax_buf = device
            .alloc_uninitialized::<u32>(batch)
            .map_err(|e| format!("Q4 last_argmax alloc: {e}"))?;
        let dyn_rope_elems = FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q * (d_head / 2).max(1);
        let dyn_cos_half = device
            .alloc_uninitialized::<F16>(dyn_rope_elems)
            .map_err(|e| format!("Q4 dyn_cos_half alloc: {e}"))?;
        let dyn_sin_half = device
            .alloc_uninitialized::<F16>(dyn_rope_elems)
            .map_err(|e| format!("Q4 dyn_sin_half alloc: {e}"))?;
        *slot = Some(Q4Workspace {
            device,
            batch,
            kv_stride,
            k_caches,
            v_caches,
            scratch_by_seq: std::array::from_fn(|_| None),
            last_normed_buf,
            last_logits_buf,
            last_argmax_buf,
            dyn_cos_half,
            dyn_sin_half,
            host_logits_f16: Vec::new(),
            host_row_f32: Vec::new(),
            host_argmax_u32: Vec::new(),
            host_dyn_cos: Vec::new(),
            host_dyn_sin: Vec::new(),
        });
    }
    slot.as_mut()
        .ok_or_else(|| "Q4 workspace initialization invariant violated".to_owned())
}

pub(crate) fn snapshot_metal_stats() -> (BindGroupCacheStats, StoragePoolStats) {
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

pub(crate) const fn empty_telemetry(weights: Q4WeightStats) -> Q4DecodeTelemetry {
    Q4DecodeTelemetry {
        weights,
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
pub(crate) fn build_telemetry(
    cfg: &CausalLmConfig,
    weights: Q4WeightStats,
    lm_head: &LmHeadStorage,
    bg_before: BindGroupCacheStats,
    bg_after_step1: BindGroupCacheStats,
    bg_after: BindGroupCacheStats,
    sp_before: StoragePoolStats,
    sp_after: StoragePoolStats,
    decode_steps: usize,
    decode_s: f64,
) -> Q4DecodeTelemetry {
    let effective_weight_gb_per_sec = if decode_s > 0.0 && decode_steps > 0 {
        let lm_head_f16_bytes = match lm_head {
            LmHeadStorage::Quantized(_) => 0.0,
            LmHeadStorage::F16Tied | LmHeadStorage::F16Separate(_) => {
                (cfg.vocab_size as f64) * (cfg.hidden_size as f64) * 2.0
            }
        };
        let bytes_per_step = (weights.linear_q4_bytes as f64) + lm_head_f16_bytes;
        (bytes_per_step * (decode_steps as f64)) / decode_s / 1e9
    } else {
        0.0
    };
    Q4DecodeTelemetry {
        weights,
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

pub(crate) fn validate_prompt_u32(
    cfg: &CausalLmConfig,
    max_pos: usize,
    prompt_ids: &[usize],
) -> Result<Vec<u32>, String> {
    if prompt_ids.is_empty() {
        return Err("prompt_ids must be non-empty".to_owned());
    }
    if prompt_ids.len() > max_pos {
        return Err(format!(
            "prompt length {} exceeds max supported context {}",
            prompt_ids.len(),
            max_pos
        ));
    }
    let vocab = cfg.vocab_size;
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

pub(crate) fn is_stop_token(cfg: &CausalLmConfig, gen_cfg: &GenerationConfig, tok: usize) -> bool {
    gen_cfg.stop_token_ids.contains(&tok)
        || cfg.eos_token_id == Some(tok)
        || cfg.eos_token_ids.contains(&tok)
}

pub(crate) fn hephaestus_core_err(msg: &str) -> HephaestusError {
    HephaestusError::InvalidConfiguration {
        message: msg.to_owned(),
    }
}
