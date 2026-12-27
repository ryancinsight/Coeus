use coeus_llm::CausalLm;

pub(crate) type TeacherTargets<B> = (
    Option<Vec<coeus_tensor::Tensor<f32, B>>>,
    Option<Vec<u32>>,
    Option<Vec<f32>>,
    usize,
);

#[allow(clippy::too_many_arguments)]
pub(crate) fn extract_teacher_taps_and_topk<B>(
    teacher: &CausalLm<f32, B>,
    input_ids: &[usize],
    tap_layers: &[usize],
    top_k: usize,
    temperature: f64,
    chunk_tokens: usize,
    need_taps: bool,
    need_topk: bool,
) -> Result<TeacherTargets<B>, String>
where
    B: coeus_ops::BackendOps<f32>
        + coeus_nn::SdpAttentionDispatch<f32>
        + coeus_ops::AttentionOps<f32>
        + coeus_ops::RotateHalfOps<f32>
        + coeus_ops::RandomInitOps<f32>
        + coeus_ops::CatOps<f32>
        + coeus_ops::EmbeddingOps<f32>
        + coeus_ops::BatchControlOps
        + Default
        + 'static,
{
    let _guard = coeus_autograd::no_grad_guard();
    let backend = B::default();
    let n = input_ids.len();
    let ids_u32: Vec<u32> = input_ids
        .iter()
        .map(|&id| u32::try_from(id).map_err(|_| format!("token id {id} overflows u32")))
        .collect::<Result<_, _>>()?;
    let inp = coeus_tensor::Tensor::from_slice_on([1, n], &ids_u32, &backend)
        .map_err(|e| e.to_string())?;
    let active_taps = if need_taps { tap_layers } else { &[] };

    let mut inner_err: Option<String> = None;
    let res = backend.with_batch(|_| {
        match (|| -> Result<TeacherTargets<B>, String> {
            let (hidden, taps_v) = teacher
                .forward_hidden_with_taps_u32(&inp, 0, active_taps)
                .map_err(|e| e.to_string())?;
            let taps_out = if need_taps {
                Some(taps_v.into_iter().map(|v| v.tensor).collect())
            } else {
                None
            };
            if !need_topk || top_k == 0 {
                return Ok((taps_out, None, None, 0));
            }
            let v = teacher.config.vocab_size;
            let k = top_k.min(v);
            let inv_t = 1.0 / temperature.max(1e-6);
            let d = teacher.config.hidden_size;
            let hidden_flat = hidden
                .tensor
                .to_contiguous_on(&backend)
                .map_err(|e| e.to_string())?
                .reshape([n, d]);
            let mut out_ids = Vec::with_capacity(n * k);
            let mut out_lps = Vec::with_capacity(n * k);
            let mut row_scaled = Vec::with_capacity(v);
            let mut row_pairs: Vec<(u32, f64)> = Vec::with_capacity(v);
            let mut start = 0usize;
            while start < n {
                let end = (start + chunk_tokens.max(1)).min(n);
                let h_slice = hidden_flat.slice(&[(start, end), (0, d)]);
                let h_var = coeus_autograd::Var::new(h_slice, false).map_err(|e| e.to_string())?;
                let chunk_logits = teacher.project_lm_head(&h_var).map_err(|e| e.to_string())?;
                let host = chunk_logits
                    .tensor
                    .host_cow_on(&backend)
                    .map_err(|e| e.to_string())?;
                for local_row in 0..(end - start) {
                    let base = local_row * v;
                    row_scaled.clear();
                    let mut max_u = f64::NEG_INFINITY;
                    for c in 0..v {
                        let u = f64::from(host[base + c]) * inv_t;
                        if u > max_u {
                            max_u = u;
                        }
                        row_scaled.push(u);
                    }
                    let mut sum_exp = 0.0_f64;
                    for &u in &row_scaled {
                        sum_exp += (u - max_u).exp();
                    }
                    let lse = max_u + sum_exp.ln();
                    row_pairs.clear();
                    for (c, &u) in row_scaled.iter().enumerate() {
                        row_pairs.push((
                            u32::try_from(c)
                                .map_err(|_| format!("vocab index {c} overflows u32"))?,
                            u - lse,
                        ));
                    }
                    if k < v {
                        row_pairs.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
                        row_pairs.truncate(k);
                    }
                    row_pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
                    for &(id, lp) in &row_pairs {
                        out_ids.push(id);
                        out_lps.push(lp as f32);
                    }
                }
                start = end;
            }
            Ok((taps_out, Some(out_ids), Some(out_lps), k))
        })() {
            Ok(v) => Ok(Some(v)),
            Err(e) => {
                inner_err = Some(e);
                Ok(None)
            }
        }
    });
    match (inner_err, res) {
        (Some(err), _) => Err(err),
        (None, Err(e)) => Err(e.to_string()),
        (None, Ok(Some(v))) => Ok(v),
        (None, Ok(None)) => Err("teacher extraction batch returned no result".to_owned()),
    }
}
