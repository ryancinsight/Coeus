use super::weights::{
    quantize_matrix, to_f16_vec, GpuRouterWeights, HostFfnQuantized, HostFfnRaw,
    HostLayerQuantized, HostLayerRaw, HostSwiGluQuantized, HostSwiGluRaw, LmHeadStorage,
    MetalMoeFfn, MetalMohGate, PackedMoeExperts, PackedWeights, Q4Layer, QuantizedFfn,
    QuantizedMatrix, QuantizedSwiGlu,
};
use super::{Q4WeightStats, QuantScheme};
use coeus_metal::fused_q4::{ComputeDevice, MetalDevice};

fn quantize_swiglu_host(
    raw: HostSwiGluRaw,
    d: usize,
    in_scheme: QuantScheme,
    out_scheme: QuantScheme,
) -> Result<HostSwiGluQuantized, String> {
    let HostSwiGluRaw {
        inter,
        gate: gate_raw,
        up: up_raw,
        down: down_raw,
    } = raw;
    let gate = quantize_matrix(&gate_raw, inter, d, in_scheme)?;
    drop(gate_raw);
    let up = quantize_matrix(&up_raw, inter, d, in_scheme)?;
    drop(up_raw);
    let down = quantize_matrix(&down_raw, d, inter, out_scheme)?;
    drop(down_raw);
    Ok(HostSwiGluQuantized {
        inter,
        gate,
        up,
        down,
    })
}

fn quantize_layer_host(
    raw: HostLayerRaw,
    qkv_dim: usize,
    q_dim: usize,
    d: usize,
    in_scheme: QuantScheme,
    out_scheme: QuantScheme,
) -> Result<HostLayerQuantized, String> {
    let HostLayerRaw {
        in_norm,
        post_norm,
        q_norm,
        k_norm,
        qkv: qkv_raw,
        q_only: q_only_raw,
        o: o_raw,
        moh,
        ffn: ffn_raw,
    } = raw;
    let qkv = quantize_matrix(&qkv_raw, qkv_dim, d, in_scheme)?;
    drop(qkv_raw);
    let q_only = match q_only_raw {
        Some(q) => {
            let packed = quantize_matrix(&q, q_dim, d, in_scheme)?;
            drop(q);
            Some(packed)
        }
        None => None,
    };
    let o = quantize_matrix(&o_raw, d, q_dim, out_scheme)?;
    drop(o_raw);
    let ffn = match ffn_raw {
        HostFfnRaw::Dense(s) => {
            HostFfnQuantized::Dense(quantize_swiglu_host(s, d, in_scheme, out_scheme)?)
        }
        HostFfnRaw::Moe {
            router,
            routed_scale,
            shared_experts,
            routed_experts,
        } => HostFfnQuantized::Moe {
            router,
            routed_scale,
            shared_experts: shared_experts
                .into_iter()
                .map(|e| quantize_swiglu_host(e, d, in_scheme, out_scheme))
                .collect::<Result<Vec<_>, _>>()?,
            routed_experts: routed_experts
                .into_iter()
                .map(|e| quantize_swiglu_host(e, d, in_scheme, out_scheme))
                .collect::<Result<Vec<_>, _>>()?,
        },
    };
    Ok(HostLayerQuantized {
        in_norm: to_f16_vec(&in_norm),
        post_norm: to_f16_vec(&post_norm),
        q_norm: to_f16_vec(&q_norm),
        k_norm: to_f16_vec(&k_norm),
        qkv,
        q_only,
        o,
        moh,
        ffn,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn quantize_all_parallel(
    raw_layers: Vec<HostLayerRaw>,
    lm_head_f32: Option<&[f32]>,
    vocab: usize,
    qkv_dim: usize,
    q_dim: usize,
    d: usize,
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

    let block_scheme = scheme.block_scheme();
    let residual_scheme = scheme.residual_proj_scheme();
    let lm_head_scheme = scheme.lm_head_scheme();
    std::thread::scope(|s| {
        let lm_handle =
            lm_head_f32.map(|w| s.spawn(move || quantize_matrix(w, vocab, d, lm_head_scheme)));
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
                        *dst = quantize_layer_host(
                            raw,
                            qkv_dim,
                            q_dim,
                            d,
                            block_scheme,
                            residual_scheme,
                        );
                    }
                }
            }));
        }
        let mut join_err: Option<String> = None;
        for h in handles {
            if h.join().is_err() && join_err.is_none() {
                join_err = Some("layer quantization thread panicked".to_owned());
            }
        }
        if let Some(lh) = lm_handle {
            lm_head_res = lh
                .join()
                .unwrap_or_else(|_| Err("lm_head quantization thread panicked".to_owned()))
                .map(Some);
        }
        if let Some(err) = join_err {
            if lm_head_res.is_ok() {
                lm_head_res = Err(err);
            }
        }
    });

    let lm_head_quant = lm_head_res?;
    let mut quantized_layers = Vec::with_capacity(num_layers);
    for res in layer_results {
        quantized_layers.push(res?);
    }
    Ok((quantized_layers, lm_head_quant))
}

pub(super) fn count_packed(p: &PackedWeights, w_cnt: &mut u64, bytes: &mut u64) {
    *w_cnt += p.weight_count;
    *bytes += ((p.q_weights.len() + p.scales_biases.len()) * 4) as u64;
}

fn upload_swiglu(
    dev: &MetalDevice,
    q: &HostSwiGluQuantized,
    w_cnt: &mut u64,
    bytes: &mut u64,
) -> Result<QuantizedSwiGlu, String> {
    count_packed(&q.gate, w_cnt, bytes);
    count_packed(&q.up, w_cnt, bytes);
    count_packed(&q.down, w_cnt, bytes);
    Ok(QuantizedSwiGlu {
        inter: q.inter,
        gate: QuantizedMatrix::upload(dev, &q.gate)?,
        up: QuantizedMatrix::upload(dev, &q.up)?,
        down: QuantizedMatrix::upload(dev, &q.down)?,
    })
}

pub(crate) fn upload_quantized_layers(
    dev: &MetalDevice,
    quantized_layers: Vec<HostLayerQuantized>,
    lm_head_quant: Option<PackedWeights>,
    tie_word_embeddings: bool,
    lm_head_src: &[f32],
    base_non_linear_f16_bytes: u64,
) -> Result<(Vec<Q4Layer>, LmHeadStorage, Q4WeightStats), String> {
    let mut linear_weight_count: u64 = 0;
    let mut linear_q4_bytes: u64 = 0;
    let mut non_linear_f16_bytes = base_non_linear_f16_bytes;

    let lm_head = if let Some(q) = lm_head_quant {
        count_packed(&q, &mut linear_weight_count, &mut linear_q4_bytes);
        LmHeadStorage::Quantized(QuantizedMatrix::upload(dev, &q)?)
    } else if tie_word_embeddings {
        LmHeadStorage::F16Tied
    } else {
        let head_f16 = to_f16_vec(lm_head_src);
        non_linear_f16_bytes += (head_f16.len() * 2) as u64;
        LmHeadStorage::F16Separate(dev.upload(&head_f16).map_err(|e| e.to_string())?)
    };

    let mut layers = Vec::with_capacity(quantized_layers.len());
    for ql in quantized_layers {
        count_packed(&ql.qkv, &mut linear_weight_count, &mut linear_q4_bytes);
        if let Some(ref qo) = ql.q_only {
            count_packed(qo, &mut linear_weight_count, &mut linear_q4_bytes);
        }
        count_packed(&ql.o, &mut linear_weight_count, &mut linear_q4_bytes);
        non_linear_f16_bytes +=
            ((ql.in_norm.len() + ql.post_norm.len() + ql.q_norm.len() + ql.k_norm.len()) * 2)
                as u64;

        let ffn = match ql.ffn {
            HostFfnQuantized::Dense(s) => QuantizedFfn::Dense(upload_swiglu(
                dev,
                &s,
                &mut linear_weight_count,
                &mut linear_q4_bytes,
            )?),
            HostFfnQuantized::Moe {
                router,
                routed_scale,
                shared_experts,
                routed_experts,
            } => {
                let router = GpuRouterWeights::upload(dev, &router)?;
                non_linear_f16_bytes += router.device_bytes();
                let shared = shared_experts
                    .iter()
                    .map(|e| upload_swiglu(dev, e, &mut linear_weight_count, &mut linear_q4_bytes))
                    .collect::<Result<Vec<_>, _>>()?;
                let routed = PackedMoeExperts::pack_and_upload(
                    dev,
                    &routed_experts,
                    &mut linear_weight_count,
                    &mut linear_q4_bytes,
                )?;
                QuantizedFfn::Moe(Box::new(MetalMoeFfn {
                    router,
                    routed_scale,
                    shared_experts: shared,
                    routed_experts: routed,
                }))
            }
        };

        let moh = match ql.moh {
            Some(ref m) => {
                let router = GpuRouterWeights::upload(dev, &m.router)?;
                non_linear_f16_bytes += router.device_bytes();
                Some(MetalMohGate {
                    config: m.config.clone(),
                    n_heads: m.n_heads,
                    n_kv_heads: m.n_kv_heads,
                    router,
                    routed_scale: m.routed_scale,
                })
            }
            None => None,
        };

        layers.push(Q4Layer {
            in_norm: dev.upload(&ql.in_norm).map_err(|e| e.to_string())?,
            post_norm: dev.upload(&ql.post_norm).map_err(|e| e.to_string())?,
            q_norm: dev.upload(&ql.q_norm).map_err(|e| e.to_string())?,
            k_norm: dev.upload(&ql.k_norm).map_err(|e| e.to_string())?,
            qkv: QuantizedMatrix::upload(dev, &ql.qkv)?,
            q_only: match ql.q_only {
                Some(ref qo) => Some(QuantizedMatrix::upload(dev, qo)?),
                None => None,
            },
            o: QuantizedMatrix::upload(dev, &ql.o)?,
            moh,
            ffn,
        });
    }

    let linear_f16_bytes = linear_weight_count * 2;
    let stats = Q4WeightStats {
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
    Ok((layers, lm_head, stats))
}
