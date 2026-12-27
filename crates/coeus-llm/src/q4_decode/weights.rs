pub(crate) use super::weights_pack::{quantize_all_parallel, upload_quantized_layers};
pub(crate) use super::weights_routing::{
    GpuRouterWeights, MetalMoeFfn, MetalMohGate, PackedMoeExperts,
};
use super::QuantScheme;
use crate::config::CausalLmConfig;
use crate::model::{DecoderBlock, MaybeLoraLinear};
use coeus_core::{Float, FloatElement, NumericElement};
use coeus_metal::fused_q4::{
    quantize_q4_group64_f32, quantize_q8_group64_f32, Buffer, ComputeDevice, MetalBuffer,
    MetalDevice,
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
    pub(crate) norm_feature_weight: f32,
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

pub(crate) fn quantize_matrix(
    src: &[f32],
    rows: usize,
    cols: usize,
    scheme: QuantScheme,
) -> Result<PackedWeights, String> {
    let weight_count = (rows as u64) * (cols as u64);
    match scheme {
        QuantScheme::Q4Group64 => {
            let p = quantize_q4_group64_f32(src, rows, cols).map_err(|e| e.to_string())?;
            Ok(PackedWeights {
                q_weights: p.q_weights,
                scales_biases: p.scales_biases,
                weight_count,
            })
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
            Some(ref nfw) => tensor_to_f32_vec(&nfw.tensor)?
                .first()
                .copied()
                .unwrap_or(0.0),
            None => 0.0,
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
