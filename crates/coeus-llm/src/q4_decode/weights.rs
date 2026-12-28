pub(crate) use super::weights_pack::{quantize_all_parallel, upload_quantized_layers};
pub(crate) use super::weights_routing::{
    GpuRouterWeights, MetalMoeFfn, MetalMohGate, PackedMoeExperts,
};
use super::QuantScheme;
use crate::config::CausalLmConfig;
use crate::model::{DecoderBlock, MaybeLoraLinear};
use coeus_core::{Float, FloatElement, NumericElement};
use coeus_metal::fused_q4::{
    quantize_q8_group64_f32, Buffer, ComputeDevice, MetalBuffer, MetalDevice, Q4_GROUP_SIZE,
    Q4_WEIGHTS_PER_U32,
};
use coeus_metal::metal_supports_f16;
use coeus_nn::{MixtureOfHeadsConfig, RouterConfig, SdpAttentionDispatch};
use eunomia::F16;

pub(crate) struct PackedWeights {
    pub(crate) q_weights: Vec<u32>,
    pub(crate) scales_biases: Vec<u32>,
    pub(crate) weight_count: u64,
}

pub(crate) struct QuantizedMatrix {
    pub(crate) q: MetalBuffer<u32>,
    pub(crate) sb: MetalBuffer<u32>,
}

impl QuantizedMatrix {
    pub(crate) fn upload(dev: &MetalDevice, p: &PackedWeights) -> Result<Self, String> {
        Ok(Self {
            q: dev.upload(&p.q_weights).map_err(|e| e.to_string())?,
            sb: dev.upload(&p.scales_biases).map_err(|e| e.to_string())?,
        })
    }

    pub(crate) fn collect_raw<'a>(&'a self, out: &mut Vec<&'a Buffer>) {
        out.push(self.q.wgpu_buffer().raw());
        out.push(self.sb.wgpu_buffer().raw());
    }
}

pub(crate) struct QuantizedSwiGlu {
    pub(crate) inter: usize,
    pub(crate) gate: QuantizedMatrix,
    pub(crate) up: QuantizedMatrix,
    pub(crate) down: QuantizedMatrix,
}

impl QuantizedSwiGlu {
    pub(crate) fn collect_raw<'a>(&'a self, out: &mut Vec<&'a Buffer>) {
        self.gate.collect_raw(out);
        self.up.collect_raw(out);
        self.down.collect_raw(out);
    }
}

pub(crate) struct HostRouterRaw {
    pub(crate) config: RouterConfig,
    pub(crate) pre_norm: Option<Vec<f32>>,
    pub(crate) mlp_w1: Option<Vec<f32>>,
    pub(crate) mlp_b1: Option<Vec<f32>>,
    pub(crate) gate_w: Vec<f32>,
    pub(crate) gate_b: Option<Vec<f32>>,
    pub(crate) norm_feature_weight: Option<Vec<f32>>,
    pub(crate) load_balance_bias: Vec<f64>,
}

pub(crate) struct HostMohGateRaw {
    pub(crate) config: MixtureOfHeadsConfig,
    pub(crate) n_heads: usize,
    pub(crate) n_kv_heads: usize,
    pub(crate) router: HostRouterRaw,
    pub(crate) routed_scale: f32,
}

#[allow(clippy::large_enum_variant)]
pub(crate) enum QuantizedFfn {
    Dense(QuantizedSwiGlu),
    Moe(Box<MetalMoeFfn>),
}

impl QuantizedFfn {
    pub(crate) fn collect_raw<'a>(&'a self, out: &mut Vec<&'a Buffer>) {
        match self {
            Self::Dense(s) => s.collect_raw(out),
            Self::Moe(m) => m.collect_raw(out),
        }
    }

    pub(crate) fn max_inter(&self) -> usize {
        match self {
            Self::Dense(s) => s.inter,
            Self::Moe(m) => m.shared_experts.iter().map(|e| e.inter).max().unwrap_or(0),
        }
    }

    pub(crate) fn collect_distinct_inters(&self, primary: usize, out: &mut Vec<usize>) {
        let mut push = |w: usize| {
            if w != primary && !out.contains(&w) {
                out.push(w);
            }
        };
        match self {
            Self::Dense(s) => push(s.inter),
            Self::Moe(m) => {
                for e in &m.shared_experts {
                    push(e.inter);
                }
            }
        }
    }
}

pub(crate) struct Q4Layer {
    pub(crate) in_norm: MetalBuffer<F16>,
    pub(crate) post_norm: MetalBuffer<F16>,
    pub(crate) q_norm: MetalBuffer<F16>,
    pub(crate) k_norm: MetalBuffer<F16>,
    pub(crate) qkv: QuantizedMatrix,
    /// Optional Q-only projection (`[q_dim, d]`) for read-only Shared-KV loops `r >= 1`,
    /// avoiding K/V weight reads and projections on every recurrent iteration.
    pub(crate) q_only: Option<QuantizedMatrix>,
    pub(crate) o: QuantizedMatrix,
    pub(crate) moh: Option<MetalMohGate>,
    pub(crate) ffn: QuantizedFfn,
}

impl Q4Layer {
    pub(crate) fn collect_raw<'a>(&'a self, out: &mut Vec<&'a Buffer>) {
        out.push(self.in_norm.wgpu_buffer().raw());
        out.push(self.post_norm.wgpu_buffer().raw());
        out.push(self.q_norm.wgpu_buffer().raw());
        out.push(self.k_norm.wgpu_buffer().raw());
        self.qkv.collect_raw(out);
        if let Some(ref qo) = self.q_only {
            qo.collect_raw(out);
        }
        self.o.collect_raw(out);
        if let Some(ref moh) = self.moh {
            moh.collect_raw(out);
        }
        self.ffn.collect_raw(out);
    }
}

pub(crate) enum LmHeadStorage {
    Quantized(QuantizedMatrix),
    F16Tied,
    F16Separate(MetalBuffer<F16>),
}

impl LmHeadStorage {
    pub(crate) fn collect_raw<'a>(&'a self, out: &mut Vec<&'a Buffer>) {
        match self {
            Self::Quantized(qm) => qm.collect_raw(out),
            Self::F16Tied => {}
            Self::F16Separate(b) => out.push(b.wgpu_buffer().raw()),
        }
    }
}

pub(crate) struct HostSwiGluRaw {
    pub(crate) inter: usize,
    pub(crate) gate: Vec<f32>,
    pub(crate) up: Vec<f32>,
    pub(crate) down: Vec<f32>,
}

#[allow(clippy::large_enum_variant)]
pub(crate) enum HostFfnRaw {
    Dense(HostSwiGluRaw),
    Moe {
        router: HostRouterRaw,
        routed_scale: f32,
        shared_experts: Vec<HostSwiGluRaw>,
        routed_experts: Vec<HostSwiGluRaw>,
    },
}

pub(crate) struct HostLayerRaw {
    pub(crate) in_norm: Vec<f32>,
    pub(crate) post_norm: Vec<f32>,
    pub(crate) q_norm: Vec<f32>,
    pub(crate) k_norm: Vec<f32>,
    pub(crate) qkv: Vec<f32>,
    pub(crate) q_only: Option<Vec<f32>>,
    pub(crate) o: Vec<f32>,
    pub(crate) moh: Option<HostMohGateRaw>,
    pub(crate) ffn: HostFfnRaw,
}

pub(crate) struct HostSwiGluQuantized {
    pub(crate) inter: usize,
    pub(crate) gate: PackedWeights,
    pub(crate) up: PackedWeights,
    pub(crate) down: PackedWeights,
}

pub(crate) enum HostFfnQuantized {
    Dense(HostSwiGluQuantized),
    Moe {
        router: HostRouterRaw,
        routed_scale: f32,
        shared_experts: Vec<HostSwiGluQuantized>,
        routed_experts: Vec<HostSwiGluQuantized>,
    },
}

pub(crate) struct HostLayerQuantized {
    pub(crate) in_norm: Vec<F16>,
    pub(crate) post_norm: Vec<F16>,
    pub(crate) q_norm: Vec<F16>,
    pub(crate) k_norm: Vec<F16>,
    pub(crate) qkv: PackedWeights,
    pub(crate) q_only: Option<PackedWeights>,
    pub(crate) o: PackedWeights,
    pub(crate) moh: Option<HostMohGateRaw>,
    pub(crate) ffn: HostFfnQuantized,
}

pub(crate) fn to_f16_vec(src: &[f32]) -> Vec<F16> {
    src.iter().map(|&v| F16::from_f32(v)).collect()
}

/// MSE-optimal clipped affine 4-bit group-64 weight quantization matching the exact
/// `hephaestus_core::Q4Group64` wire format (`low 16b = F16 scale`, `high 16b = F16 bias`,
/// 8 packed nibbles per `u32`).
///
/// Searches symmetric midpoint shrinks and one-sided outlier clips per 64-weight group
/// to minimize exact `F16`-dequantized L2 reconstruction error with zero runtime or
/// memory overhead.
pub(crate) fn quantize_q4_group64_mse_f32(
    src: &[f32],
    rows: usize,
    cols: usize,
) -> Result<PackedWeights, String> {
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| "Q4 MSE quantize shape overflow".to_owned())?;
    if src.len() != expected {
        return Err(format!(
            "Q4 MSE quantize src length mismatch: expected {expected}, got {}",
            src.len()
        ));
    }
    if !cols.is_multiple_of(Q4_GROUP_SIZE) {
        return Err(format!(
            "Q4 MSE quantize requires cols ({cols}) to be a multiple of {Q4_GROUP_SIZE}"
        ));
    }

    let groups_per_row = cols / Q4_GROUP_SIZE;
    let words_per_group = Q4_GROUP_SIZE / Q4_WEIGHTS_PER_U32;
    let mut q_weights = vec![0_u32; rows * groups_per_row * words_per_group];
    let mut scales_biases = vec![0_u32; rows * groups_per_row];

    const SYM_ALPHAS: [f32; 7] = [0.96, 0.92, 0.88, 0.84, 0.80, 0.76, 0.72];
    const ONE_SIDED_ALPHAS: [f32; 3] = [0.92, 0.84, 0.76];

    for r in 0..rows {
        let row_src = &src[r * cols..(r + 1) * cols];
        for g in 0..groups_per_row {
            let group = &row_src[g * Q4_GROUP_SIZE..(g + 1) * Q4_GROUP_SIZE];
            let mut min_v = f32::INFINITY;
            let mut max_v = f32::NEG_INFINITY;
            for (c, &v) in group.iter().enumerate() {
                if !v.is_finite() {
                    return Err(format!(
                        "Q4 MSE quantize encountered non-finite weight {v} at ({r}, {})",
                        g * Q4_GROUP_SIZE + c
                    ));
                }
                if v < min_v {
                    min_v = v;
                }
                if v > max_v {
                    max_v = v;
                }
            }

            let sb_idx = r * groups_per_row + g;
            let q_base = sb_idx * words_per_group;

            // Validate unclipped F16 bias & scale first so we match `hephaestus_core::quantize_q4_group64_f32`
            // and never silently encode `±inf` or silently clip out-of-range weights.
            let base_bias_h = F16::from_f32(min_v);
            let base_bias_f = base_bias_h.to_f32();
            if !base_bias_f.is_finite() {
                return Err(format!(
                    "Q4 MSE quantize F16 bias overflow at ({r}, {}): min={min_v}",
                    g * Q4_GROUP_SIZE
                ));
            }
            let base_span = (max_v - base_bias_f).max(0.0);
            let base_scale_h = F16::from_f32(base_span / 15.0);
            let base_scale_f = base_scale_h.to_f32();
            if !base_scale_f.is_finite() {
                return Err(format!(
                    "Q4 MSE quantize F16 scale overflow at ({r}, {}): min={min_v}, max={max_v}",
                    g * Q4_GROUP_SIZE
                ));
            }

            if base_span <= 1e-12 || base_scale_f == 0.0 {
                let scale_h = F16::from_f32(0.0);
                scales_biases[sb_idx] =
                    u32::from(scale_h.to_bits()) | (u32::from(base_bias_h.to_bits()) << 16);
                continue;
            }

            let mid_f64 = 0.5_f64 * ((min_v as f64) + (max_v as f64));
            let half_f64 = 0.5_f64 * ((max_v as f64) - (min_v as f64));
            let span_f64 = (max_v as f64) - (min_v as f64);

            let mut best_err = f64::INFINITY;
            let mut best_scale_h = base_scale_h;
            let mut best_bias_h = base_bias_h;
            let mut found_valid = false;

            let mut consider = |lo: f32, hi: f32| {
                let bias_h = F16::from_f32(lo);
                let bias_f = bias_h.to_f32();
                if !bias_f.is_finite() {
                    return;
                }
                let scale_h = F16::from_f32(((hi - bias_f).max(0.0)) / 15.0);
                let scale_f = scale_h.to_f32();
                if !scale_f.is_finite() || scale_f <= 0.0 {
                    return;
                }
                let inv_scale = 1.0_f32 / scale_f;
                let mut err = 0.0_f64;
                for &v in group {
                    let q = ((v - bias_f) * inv_scale).round().clamp(0.0, 15.0);
                    let recon = bias_f + scale_f * q;
                    let diff = (v - recon) as f64;
                    err += diff * diff;
                }
                if err < best_err {
                    best_err = err;
                    best_scale_h = scale_h;
                    best_bias_h = bias_h;
                    found_valid = true;
                }
            };

            // Evaluate exact unclipped reference candidate first for strict parity.
            consider(min_v, max_v);
            for &alpha in &SYM_ALPHAS {
                let a = alpha as f64;
                consider(
                    (mid_f64 - a * half_f64) as f32,
                    (mid_f64 + a * half_f64) as f32,
                );
            }
            for &alpha in &ONE_SIDED_ALPHAS {
                let a = alpha as f64;
                consider(min_v, (min_v as f64 + a * span_f64) as f32);
                consider((max_v as f64 - a * span_f64) as f32, max_v);
            }

            if !found_valid
                || !best_scale_h.to_f32().is_finite()
                || !best_bias_h.to_f32().is_finite()
            {
                return Err(format!(
                    "Q4 MSE quantize failed to produce finite F16 scale/bias at ({r}, {})",
                    g * Q4_GROUP_SIZE
                ));
            }

            scales_biases[sb_idx] =
                u32::from(best_scale_h.to_bits()) | (u32::from(best_bias_h.to_bits()) << 16);
            let bias_f = best_bias_h.to_f32();
            let scale_f = best_scale_h.to_f32();
            let inv_scale = 1.0_f32 / scale_f;
            for w in 0..words_per_group {
                let mut packed = 0_u32;
                let base = w * Q4_WEIGHTS_PER_U32;
                for nib in 0..Q4_WEIGHTS_PER_U32 {
                    let val = group[base + nib];
                    let q = ((val - bias_f) * inv_scale).round().clamp(0.0, 15.0) as u32;
                    packed |= (q & 0xF) << (nib * 4);
                }
                q_weights[q_base + w] = packed;
            }
        }
    }

    Ok(PackedWeights {
        q_weights,
        scales_biases,
        weight_count: expected as u64,
    })
}

pub(crate) fn quantize_matrix(
    src: &[f32],
    rows: usize,
    cols: usize,
    scheme: QuantScheme,
) -> Result<PackedWeights, String> {
    let weight_count = (rows as u64) * (cols as u64);
    match scheme {
        QuantScheme::Q4Group64 | QuantScheme::Q4MixedQ8 => {
            quantize_q4_group64_mse_f32(src, rows, cols)
        }
        QuantScheme::Q8Group64 => {
            let p = quantize_q8_group64_f32(src, rows, cols).map_err(|e| e.to_string())?;
            Ok(PackedWeights {
                q_weights: p.q_weights,
                scales_biases: p.scales_biases,
                weight_count,
            })
        }
    }
}

pub(crate) fn validate_q4_config(cfg: &CausalLmConfig, scheme: QuantScheme) -> Result<(), String> {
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

pub(crate) fn tensor_to_f32_vec<T, B>(t: &coeus_tensor::Tensor<T, B>) -> Result<Vec<f32>, String>
where
    T: Float + FloatElement + NumericElement,
    B: coeus_ops::BackendOps<T> + Default,
{
    let host = t.to_vec().map_err(|e| e.to_string())?;
    Ok(host
        .into_iter()
        .map(|v| <T as NumericElement>::to_f64(v) as f32)
        .collect())
}

pub(crate) fn extract_decoder_block_raw<T, B>(
    layer: &DecoderBlock<T, B>,
    cfg: &CausalLmConfig,
    include_q_only: bool,
    scheme: QuantScheme,
) -> Result<HostLayerRaw, String>
where
    T: Float + FloatElement + NumericElement + coeus_cpu::RealScalar,
    B: SdpAttentionDispatch<T> + coeus_ops::RotateHalfOps<T> + coeus_ops::CatOps<T> + Default,
{
    if layer.has_lora() {
        return Err(format!(
            "merge LoRA adapters before quantizing to {}",
            scheme.label()
        ));
    }
    let d = cfg.hidden_size;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let qkv_dim = q_dim + 2 * kv_dim;
    let group_size = scheme.group_size();

    let extract_linear = |lin: &MaybeLoraLinear<T, B>| -> Result<Vec<f32>, String> {
        match lin {
            MaybeLoraLinear::Base(b) => tensor_to_f32_vec(&b.weight.tensor),
            MaybeLoraLinear::Lora(_) => Err("unmerged LoRA projection in DecoderBlock".to_owned()),
        }
    };

    let q = tensor_to_f32_vec(&layer.self_attn.q_proj.weight.tensor)?;
    let k = tensor_to_f32_vec(&layer.self_attn.k_proj.weight.tensor)?;
    let v = tensor_to_f32_vec(&layer.self_attn.v_proj.weight.tensor)?;
    let mut qkv = Vec::with_capacity(qkv_dim * d);
    qkv.extend_from_slice(&q);
    qkv.extend_from_slice(&k);
    qkv.extend_from_slice(&v);
    let q_only = include_q_only.then_some(q);

    let ones_head = vec![1.0_f32; cfg.head_dim];
    let q_norm = match layer.self_attn.q_norm {
        Some(ref n) => tensor_to_f32_vec(&n.weight.tensor)?,
        None => ones_head.clone(),
    };
    let k_norm = match layer.self_attn.k_norm {
        Some(ref n) => tensor_to_f32_vec(&n.weight.tensor)?,
        None => ones_head,
    };

    let extract_router = |router: &coeus_nn::SparseRouter<T, B>| -> Result<HostRouterRaw, String> {
        let pre_norm = match router.pre_norm {
            Some(ref n) => Some(tensor_to_f32_vec(&n.weight.tensor)?),
            None => None,
        };
        let (mlp_w1, mlp_b1) = match router.mlp_up {
            Some(ref up) => (
                Some(tensor_to_f32_vec(&up.weight.tensor)?),
                match up.bias {
                    Some(ref b) => Some(tensor_to_f32_vec(&b.tensor)?),
                    None => None,
                },
            ),
            None => (None, None),
        };
        let gate_w = tensor_to_f32_vec(&router.gate.weight.tensor)?;
        let gate_b = match router.gate.bias {
            Some(ref b) => Some(tensor_to_f32_vec(&b.tensor)?),
            None => None,
        };
        let norm_feature_weight = match router.norm_feature_weight {
            Some(ref nfw) => Some(tensor_to_f32_vec(&nfw.tensor)?),
            None => None,
        };
        Ok(HostRouterRaw {
            config: router.config.clone(),
            pre_norm,
            mlp_w1,
            mlp_b1,
            gate_w,
            gate_b,
            norm_feature_weight,
            load_balance_bias: router.load_balance_bias.clone(),
        })
    };

    let moh = match layer.moh_gate {
        Some(ref gate) => {
            let router = extract_router(&gate.router)?;
            let routed_scale = tensor_to_f32_vec(&gate.routed_scale.tensor)?
                .first()
                .copied()
                .unwrap_or(1.0);
            Some(HostMohGateRaw {
                config: gate.config.clone(),
                n_heads: gate.n_heads,
                n_kv_heads: gate.n_kv_heads,
                router,
                routed_scale,
            })
        }
        None => None,
    };

    let ffn = if let Some(ref moe) = layer.moe {
        let router = extract_router(&moe.router)?;
        let routed_scale = tensor_to_f32_vec(&moe.routed_scale.tensor)?
            .first()
            .copied()
            .unwrap_or(1.0);
        let extract_exp = |exp: &coeus_nn::SwiGluExpert<T, B>| -> Result<HostSwiGluRaw, String> {
            let inter = exp.gate_proj.weight.tensor.shape()[0];
            if !inter.is_multiple_of(group_size) {
                return Err(format!(
                    "{} Metal MoE requires expert intermediate_size ({inter}) to be a multiple of {group_size}",
                    scheme.label()
                ));
            }
            Ok(HostSwiGluRaw {
                inter,
                gate: tensor_to_f32_vec(&exp.gate_proj.weight.tensor)?,
                up: tensor_to_f32_vec(&exp.up_proj.weight.tensor)?,
                down: tensor_to_f32_vec(&exp.down_proj.weight.tensor)?,
            })
        };
        let shared_experts = moe
            .shared_experts
            .iter()
            .map(extract_exp)
            .collect::<Result<Vec<_>, _>>()?;
        let routed_experts = moe
            .routed_experts
            .iter()
            .map(extract_exp)
            .collect::<Result<Vec<_>, _>>()?;
        HostFfnRaw::Moe {
            router,
            routed_scale,
            shared_experts,
            routed_experts,
        }
    } else {
        HostFfnRaw::Dense(HostSwiGluRaw {
            inter: cfg.intermediate_size,
            gate: extract_linear(&layer.mlp.gate_proj)?,
            up: extract_linear(&layer.mlp.up_proj)?,
            down: extract_linear(&layer.mlp.down_proj)?,
        })
    };

    Ok(HostLayerRaw {
        in_norm: tensor_to_f32_vec(&layer.input_layernorm.weight.tensor)?,
        post_norm: tensor_to_f32_vec(&layer.post_attention_layernorm.weight.tensor)?,
        q_norm,
        k_norm,
        qkv,
        q_only,
        o: tensor_to_f32_vec(&layer.self_attn.o_proj.weight.tensor)?,
        moh,
        ffn,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use coeus_metal::fused_q4::{dequantize_q4_group64_f32, quantize_q4_group64_f32};

    fn dequant_canonical(
        q_weights: Vec<u32>,
        scales_biases: Vec<u32>,
        rows: usize,
        cols: usize,
    ) -> Vec<f32> {
        dequantize_q4_group64_f32(&q_weights, &scales_biases, rows, cols)
            .expect("canonical dequantize")
    }

    fn l2_err(a: &[f32], b: &[f32]) -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| {
                let d = (x - y) as f64;
                d * d
            })
            .sum()
    }

    #[test]
    fn mse_q4_matches_canonical_decoder_multi_group() {
        // 3 rows x 128 cols (2 groups per row) exercises multi-group stride indexing.
        let rows = 3;
        let cols = 128;
        let src: Vec<f32> = (0..(rows * cols))
            .map(|i| ((i as f32) - 192.0) * 0.015)
            .collect();
        let ref_p = quantize_q4_group64_f32(&src, rows, cols).expect("ref quantize");
        let mse_p = quantize_q4_group64_mse_f32(&src, rows, cols).expect("mse quantize");
        assert_eq!(mse_p.q_weights.len(), ref_p.q_weights.len());
        assert_eq!(mse_p.scales_biases.len(), ref_p.scales_biases.len());
        let ref_deq = dequant_canonical(ref_p.q_weights, ref_p.scales_biases, rows, cols);
        let mse_deq = dequant_canonical(mse_p.q_weights, mse_p.scales_biases, rows, cols);
        assert!(
            l2_err(&src, &mse_deq) <= l2_err(&src, &ref_deq) + 1e-6,
            "MSE Q4 must not exceed naive min/max L2 error"
        );
    }

    #[test]
    fn mse_q4_beats_minmax_on_outlier_and_negative_groups() {
        let mut pos_outlier: Vec<f32> = (0..64).map(|i| ((i as f32) - 31.5) * 0.01).collect();
        pos_outlier[63] = 3.2;
        let ref_p = quantize_q4_group64_f32(&pos_outlier, 1, 64).expect("ref");
        let mse_p = quantize_q4_group64_mse_f32(&pos_outlier, 1, 64).expect("mse");
        let ref_err = l2_err(
            &pos_outlier,
            &dequant_canonical(ref_p.q_weights, ref_p.scales_biases, 1, 64),
        );
        let mse_err = l2_err(
            &pos_outlier,
            &dequant_canonical(mse_p.q_weights, mse_p.scales_biases, 1, 64),
        );
        assert!(mse_err < ref_err, "positive outlier: {mse_err} < {ref_err}");

        let mut neg_only: Vec<f32> = (0..64).map(|i| -1.0 - (i as f32) * 0.01).collect();
        neg_only[0] = -4.0;
        let ref_n = quantize_q4_group64_f32(&neg_only, 1, 64).expect("ref neg");
        let mse_n = quantize_q4_group64_mse_f32(&neg_only, 1, 64).expect("mse neg");
        let ref_n_err = l2_err(
            &neg_only,
            &dequant_canonical(ref_n.q_weights, ref_n.scales_biases, 1, 64),
        );
        let mse_n_err = l2_err(
            &neg_only,
            &dequant_canonical(mse_n.q_weights, mse_n.scales_biases, 1, 64),
        );
        assert!(
            mse_n_err < ref_n_err,
            "negative outlier: {mse_n_err} < {ref_n_err}"
        );
    }

    #[test]
    fn mse_q4_handles_constant_zero_subnormal_and_empty_shapes() {
        let zeros = vec![0.0_f32; 64];
        let consts = vec![1.25_f32; 64];
        let subnorm: Vec<f32> = (0..64).map(|i| (i as f32) * 1e-9).collect();
        let zp = quantize_q4_group64_mse_f32(&zeros, 1, 64).expect("zeros");
        let cp = quantize_q4_group64_mse_f32(&consts, 1, 64).expect("consts");
        let sp = quantize_q4_group64_mse_f32(&subnorm, 1, 64).expect("subnorm");
        assert_eq!(
            l2_err(
                &zeros,
                &dequant_canonical(zp.q_weights, zp.scales_biases, 1, 64)
            ),
            0.0
        );
        assert!(
            l2_err(
                &consts,
                &dequant_canonical(cp.q_weights, cp.scales_biases, 1, 64)
            ) < 1e-5
        );
        assert!(dequant_canonical(sp.q_weights, sp.scales_biases, 1, 64)
            .iter()
            .all(|v| v.is_finite()));

        let empty_r = quantize_q4_group64_mse_f32(&[], 0, 64).expect("rows=0");
        assert!(empty_r.q_weights.is_empty() && empty_r.scales_biases.is_empty());
        let empty_c = quantize_q4_group64_mse_f32(&[], 2, 0).expect("cols=0");
        assert!(empty_c.q_weights.is_empty() && empty_c.scales_biases.is_empty());
    }

    #[test]
    fn mse_q4_rejects_invalid_shapes_nonfinite_and_f16_overflow() {
        assert!(quantize_q4_group64_mse_f32(&[0.0; 32], 1, 32).is_err());
        assert!(quantize_q4_group64_mse_f32(&[0.0; 63], 1, 64).is_err());
        let mut with_nan = vec![0.0_f32; 64];
        with_nan[17] = f32::NAN;
        let nan_err = quantize_q4_group64_mse_f32(&with_nan, 1, 64)
            .err()
            .expect("nan must fail");
        assert!(
            nan_err.contains("(0, 17)"),
            "expected exact column in error: {nan_err}"
        );
        let mut with_inf = vec![0.0_f32; 64];
        with_inf[3] = f32::INFINITY;
        assert!(quantize_q4_group64_mse_f32(&with_inf, 1, 64).is_err());
        // Constant and non-constant F16 overflow must error rather than encode ±inf.
        assert!(quantize_q4_group64_mse_f32(&vec![1e5_f32; 64], 1, 64).is_err());
        let mut wide = vec![-1e6_f32; 64];
        wide[63] = 1e6_f32;
        assert!(quantize_q4_group64_mse_f32(&wide, 1, 64).is_err());
        let mut big_offset = vec![-100_000.0_f32; 64];
        big_offset[63] = -99_999.0_f32;
        assert!(quantize_q4_group64_mse_f32(&big_offset, 1, 64).is_err());
    }
}
