use super::weights::{HostRouterRaw, HostSwiGluQuantized, PackedWeights, QuantizedSwiGlu};
use coeus_metal::fused_q4::{
    Buffer, ComputeDevice, MetalBuffer, MetalDevice, MohHeadExpandConfig, SparseRouterConfig,
    SparseRouterMlpConfig, SparseRouterScoreKind,
};
use coeus_nn::{MixtureOfHeadsConfig, RouterConfig, RouterScoreKind};
use eunomia::F16;

/// Device-resident router weights for zero-D2H GPU SparseMoH and SparseMoE gating.
pub(crate) struct GpuRouterWeights {
    pub(crate) config: RouterConfig,
    pub(crate) has_pre_norm: bool,
    pub(crate) mlp_hidden: Option<usize>,
    pub(crate) has_bias: bool,
    pub(crate) norm_feature_weight: f32,
    /// `[hidden]` when `has_pre_norm == true`, or a 1-element dummy buffer otherwise.
    pub(crate) pre_norm_buf: MetalBuffer<F16>,
    /// `[mlp_hidden, hidden]` (`f32`) when `mlp_hidden.is_some()`, or a 1-element dummy buffer.
    pub(crate) mlp_w1: MetalBuffer<f32>,
    /// `[mlp_hidden]` (`f32`) when `mlp_hidden.is_some() && has_bias`, or a 1-element dummy buffer.
    pub(crate) mlp_b1: MetalBuffer<f32>,
    /// `[num_slots, hidden]` (linear) or `[num_slots, mlp_hidden]` (MLP) (`f32`).
    pub(crate) gate_w: MetalBuffer<f32>,
    /// `[num_slots]` (`f32`) when `mlp_hidden.is_some() && has_bias`, or a 1-element dummy buffer.
    pub(crate) gate_b: MetalBuffer<f32>,
    /// `[num_slots]` (`f32`) when `num_slots > 0`, or a 1-element dummy buffer.
    pub(crate) load_balance_bias: MetalBuffer<f32>,
}

impl GpuRouterWeights {
    pub(crate) fn upload(dev: &MetalDevice, raw: &HostRouterRaw) -> Result<Self, String> {
        let has_nonzero_gate_b = raw
            .gate_b
            .as_ref()
            .is_some_and(|b| b.iter().any(|&v| v != 0.0));
        let norm_feature_scalar = match raw.norm_feature_weight {
            None => 0.0_f32,
            Some(ref vec) if vec.is_empty() => 0.0_f32,
            Some(ref vec) => {
                if vec.iter().any(|v| !v.is_finite()) {
                    return Err(
                        "Metal SparseRouter norm_feature_weight contains non-finite values"
                            .to_owned(),
                    );
                }
                let first = vec[0];
                if vec.iter().any(|&v| (v - first).abs() > 1e-6) {
                    return Err(
                        "Metal SparseRouterMlpOps supports only uniform/scalar norm_feature_weight"
                            .to_owned(),
                    );
                }
                first
            }
        };
        if raw.config.mlp_hidden.is_none() && (has_nonzero_gate_b || norm_feature_scalar != 0.0) {
            return Err(
                "Metal linear SparseRouter does not support non-zero bias or norm_feature_weight; configure router.mlp_hidden or disable bias/norm_feature"
                    .to_owned(),
            );
        }
        let mlp_hidden = raw.config.mlp_hidden;
        if let Some(r) = mlp_hidden {
            if r == 0 || r > 256 {
                return Err(format!(
                    "Metal SparseRouterMlpOps requires mlp_hidden in 1..=256, got {r}"
                ));
            }
            let max_sb = dev
                .wgpu_device()
                .limits()
                .max_storage_buffers_per_shader_stage;
            if max_sb < 9 {
                return Err(format!(
                    "Metal SparseRouterMlpOps requires >= 9 storage buffers per shader stage, adapter reports {max_sb}"
                ));
            }
            if norm_feature_scalar != 0.0
                && (!raw.config.norm_eps.is_finite() || raw.config.norm_eps <= 0.0)
            {
                return Err(
                    "Metal SparseRouterMlpOps requires norm_eps > 0 when norm_feature_weight != 0"
                        .to_owned(),
                );
            }
        }
        let (has_pre_norm, pre_norm_f16) = match raw.pre_norm {
            Some(ref nw) if !nw.is_empty() => {
                (true, nw.iter().map(|&v| F16::from_f32(v)).collect())
            }
            _ => (false, vec![F16::from_f32(1.0)]),
        };
        let has_bias = mlp_hidden.is_some() && (raw.mlp_b1.is_some() || raw.gate_b.is_some());
        let mlp_w1_vec = match raw.mlp_w1 {
            Some(ref w) if !w.is_empty() => w.clone(),
            _ => vec![0.0_f32],
        };
        let mlp_b1_vec = match (mlp_hidden, has_bias, raw.mlp_b1.as_ref()) {
            (Some(r), true, Some(b)) => {
                if b.len() != r {
                    return Err(format!(
                        "Metal SparseRouterMlpOps mlp_b1 length mismatch: expected {r}, got {}",
                        b.len()
                    ));
                }
                b.clone()
            }
            (Some(r), true, None) => vec![0.0_f32; r],
            _ => vec![0.0_f32],
        };
        let gate_b_vec = match (mlp_hidden, has_bias, raw.gate_b.as_ref()) {
            (Some(_), true, Some(b)) => {
                if b.len() != raw.config.num_slots {
                    return Err(format!(
                        "Metal SparseRouterMlpOps gate_b length mismatch: expected {}, got {}",
                        raw.config.num_slots,
                        b.len()
                    ));
                }
                b.clone()
            }
            (Some(_), true, None) => vec![0.0_f32; raw.config.num_slots.max(1)],
            _ => vec![0.0_f32],
        };
        let gate_vec = if raw.gate_w.is_empty() {
            vec![0.0_f32]
        } else {
            raw.gate_w.clone()
        };
        let bias_vec: Vec<f32> = if raw.load_balance_bias.is_empty() {
            vec![0.0_f32]
        } else {
            raw.load_balance_bias.iter().map(|&v| v as f32).collect()
        };
        Ok(Self {
            config: raw.config.clone(),
            has_pre_norm,
            mlp_hidden,
            has_bias,
            norm_feature_weight: norm_feature_scalar,
            pre_norm_buf: dev.upload(&pre_norm_f16).map_err(|e| e.to_string())?,
            mlp_w1: dev.upload(&mlp_w1_vec).map_err(|e| e.to_string())?,
            mlp_b1: dev.upload(&mlp_b1_vec).map_err(|e| e.to_string())?,
            gate_w: dev.upload(&gate_vec).map_err(|e| e.to_string())?,
            gate_b: dev.upload(&gate_b_vec).map_err(|e| e.to_string())?,
            load_balance_bias: dev.upload(&bias_vec).map_err(|e| e.to_string())?,
        })
    }

    pub(crate) fn router_cfg(
        &self,
        rows: usize,
        hidden: usize,
        routed_scale: f32,
    ) -> SparseRouterConfig {
        let score_kind = match self.config.score_kind {
            RouterScoreKind::Softmax => SparseRouterScoreKind::Softmax,
            RouterScoreKind::Sigmoid => SparseRouterScoreKind::Sigmoid,
        };
        SparseRouterConfig {
            rows,
            hidden,
            num_slots: self.config.num_slots,
            top_k: self.config.top_k,
            score_kind,
            norm_eps: self.config.norm_eps as f32,
            has_pre_norm: self.has_pre_norm,
            logit_softcap: self.config.logit_softcap.map(|c| c as f32),
            norm_topk_prob: self.config.norm_topk_prob,
            routed_scale,
        }
    }

    pub(crate) fn router_mlp_cfg(
        &self,
        rows: usize,
        hidden: usize,
        routed_scale: f32,
    ) -> Option<SparseRouterMlpConfig> {
        self.mlp_hidden.map(|mlp_hidden| SparseRouterMlpConfig {
            base: self.router_cfg(rows, hidden, routed_scale),
            mlp_hidden,
            has_bias: self.has_bias,
            norm_feature_weight: self.norm_feature_weight,
        })
    }

    pub(crate) fn device_bytes(&self) -> u64 {
        self.pre_norm_buf.wgpu_buffer().raw().size()
            + self.mlp_w1.wgpu_buffer().raw().size()
            + self.mlp_b1.wgpu_buffer().raw().size()
            + self.gate_w.wgpu_buffer().raw().size()
            + self.gate_b.wgpu_buffer().raw().size()
            + self.load_balance_bias.wgpu_buffer().raw().size()
    }

    pub(crate) fn collect_raw<'a>(&'a self, out: &mut Vec<&'a Buffer>) {
        out.push(self.pre_norm_buf.wgpu_buffer().raw());
        out.push(self.mlp_w1.wgpu_buffer().raw());
        out.push(self.mlp_b1.wgpu_buffer().raw());
        out.push(self.gate_w.wgpu_buffer().raw());
        out.push(self.gate_b.wgpu_buffer().raw());
        out.push(self.load_balance_bias.wgpu_buffer().raw());
    }
}

pub(crate) struct MetalMohGate {
    pub(crate) config: MixtureOfHeadsConfig,
    pub(crate) n_heads: usize,
    pub(crate) n_kv_heads: usize,
    pub(crate) router: GpuRouterWeights,
    pub(crate) routed_scale: f32,
}

impl MetalMohGate {
    pub(crate) fn moh_expand_cfg(&self) -> MohHeadExpandConfig {
        MohHeadExpandConfig {
            n_heads: self.n_heads,
            n_kv_heads: self.n_kv_heads,
            num_shared_heads: self.config.num_shared_heads,
            shared_weight_scale: self.config.shared_weight_scale as f32,
            route_by_kv_group: self.config.route_by_kv_group,
        }
    }

    /// Number of leading KV groups treated as shared/global for head-tiered KV windows.
    pub(crate) fn num_shared_kv_heads(&self) -> usize {
        self.config
            .num_shared_kv_heads(self.n_heads, self.n_kv_heads)
    }

    /// Fraction of routable head slots active per token (`(shared + top_k) / total`).
    pub(crate) fn active_head_ratio(&self) -> f32 {
        let total = if self.config.route_by_kv_group {
            self.n_kv_heads
        } else {
            self.n_heads
        };
        ((self.config.num_shared_heads + self.config.top_k_routed) as f32) / (total.max(1) as f32)
    }

    /// Prefer head-masked quantized matmul only for `m <= 1` or high head sparsity (`<= 50%`),
    /// where skipping zeroed heads saves DRAM bandwidth over dense tiled matmul.
    pub(crate) fn prefer_head_masked_proj(&self, m: usize) -> bool {
        m <= 1 || self.active_head_ratio() <= 0.5
    }

    pub(crate) fn collect_raw<'a>(&'a self, out: &mut Vec<&'a Buffer>) {
        self.router.collect_raw(out);
    }
}

/// Contiguous expert weight slabs (`[num_experts, ...]`) for single-dispatch
/// indexed GPU SparseMoE execution.
pub(crate) struct PackedMoeExperts {
    pub(crate) num_experts: usize,
    pub(crate) inter: usize,
    pub(crate) gate_q: MetalBuffer<u32>,
    pub(crate) gate_sb: MetalBuffer<u32>,
    pub(crate) up_q: MetalBuffer<u32>,
    pub(crate) up_sb: MetalBuffer<u32>,
    pub(crate) down_q: MetalBuffer<u32>,
    pub(crate) down_sb: MetalBuffer<u32>,
}

impl PackedMoeExperts {
    pub(crate) fn pack_and_upload(
        dev: &MetalDevice,
        experts: &[HostSwiGluQuantized],
        w_cnt: &mut u64,
        bytes: &mut u64,
    ) -> Result<Option<Self>, String> {
        if experts.is_empty() {
            return Ok(None);
        }
        let inter = experts[0].inter;
        let gq0 = experts[0].gate.q_weights.len();
        let gsb0 = experts[0].gate.scales_biases.len();
        let uq0 = experts[0].up.q_weights.len();
        let usb0 = experts[0].up.scales_biases.len();
        let dq0 = experts[0].down.q_weights.len();
        let dsb0 = experts[0].down.scales_biases.len();
        for (ei, e) in experts.iter().enumerate() {
            if e.inter != inter {
                return Err(format!(
                    "GPU indexed SparseMoE requires uniform routed expert intermediate_size; expert 0 has {inter}, expert {ei} has {}",
                    e.inter
                ));
            }
            if e.gate.q_weights.len() != gq0
                || e.gate.scales_biases.len() != gsb0
                || e.up.q_weights.len() != uq0
                || e.up.scales_biases.len() != usb0
                || e.down.q_weights.len() != dq0
                || e.down.scales_biases.len() != dsb0
            {
                return Err(format!(
                    "GPU indexed SparseMoE expert {ei} packed slab lengths differ from expert 0"
                ));
            }
        }
        let stack = |pick: fn(&HostSwiGluQuantized) -> &PackedWeights| -> (Vec<u32>, Vec<u32>) {
            let q_cap: usize = experts.iter().map(|e| pick(e).q_weights.len()).sum();
            let sb_cap: usize = experts.iter().map(|e| pick(e).scales_biases.len()).sum();
            let mut q_all = Vec::with_capacity(q_cap);
            let mut sb_all = Vec::with_capacity(sb_cap);
            for e in experts {
                let p = pick(e);
                q_all.extend_from_slice(&p.q_weights);
                sb_all.extend_from_slice(&p.scales_biases);
            }
            (q_all, sb_all)
        };
        for e in experts {
            for p in [&e.gate, &e.up, &e.down] {
                super::weights_pack::count_packed(p, w_cnt, bytes);
            }
        }
        let (gq, gsb) = stack(|e| &e.gate);
        let (uq, usb) = stack(|e| &e.up);
        let (dq, dsb) = stack(|e| &e.down);
        Ok(Some(Self {
            num_experts: experts.len(),
            inter,
            gate_q: dev.upload(&gq).map_err(|e| e.to_string())?,
            gate_sb: dev.upload(&gsb).map_err(|e| e.to_string())?,
            up_q: dev.upload(&uq).map_err(|e| e.to_string())?,
            up_sb: dev.upload(&usb).map_err(|e| e.to_string())?,
            down_q: dev.upload(&dq).map_err(|e| e.to_string())?,
            down_sb: dev.upload(&dsb).map_err(|e| e.to_string())?,
        }))
    }

    pub(crate) fn collect_raw<'a>(&'a self, out: &mut Vec<&'a Buffer>) {
        out.push(self.gate_q.wgpu_buffer().raw());
        out.push(self.gate_sb.wgpu_buffer().raw());
        out.push(self.up_q.wgpu_buffer().raw());
        out.push(self.up_sb.wgpu_buffer().raw());
        out.push(self.down_q.wgpu_buffer().raw());
        out.push(self.down_sb.wgpu_buffer().raw());
    }
}

pub(crate) struct MetalMoeFfn {
    pub(crate) router: GpuRouterWeights,
    pub(crate) routed_scale: f32,
    pub(crate) shared_experts: Vec<QuantizedSwiGlu>,
    pub(crate) routed_experts: Option<PackedMoeExperts>,
}

impl MetalMoeFfn {
    pub(crate) fn collect_raw<'a>(&'a self, out: &mut Vec<&'a Buffer>) {
        self.router.collect_raw(out);
        for e in &self.shared_experts {
            e.collect_raw(out);
        }
        if let Some(ref r) = self.routed_experts {
            r.collect_raw(out);
        }
    }

    pub(crate) fn max_routed_top_k(&self) -> usize {
        if self.routed_experts.is_some() {
            self.router.config.top_k
        } else {
            0
        }
    }

    pub(crate) fn max_routed_inter(&self) -> usize {
        self.routed_experts.as_ref().map_or(0, |r| r.inter)
    }
}
