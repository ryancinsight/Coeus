use coeus_llm::CausalLm;

pub(crate) struct TeacherTargets<B: coeus_ops::BackendOps<f32> + Default> {
    pub(crate) taps: Option<Vec<coeus_tensor::Tensor<f32, B>>>,
    pub(crate) kd_ids: Option<Vec<u32>>,
    pub(crate) kd_lps: Option<Vec<f32>>,
    pub(crate) kd_top_k: usize,
    pub(crate) anchor_ids: Option<Vec<u32>>,
    pub(crate) anchor_lps: Option<Vec<f32>>,
    pub(crate) anchor_top_k: usize,
}

fn compute_row_lse(host_row: &[f32], inv_t: f64) -> f64 {
    let mut max_u = f64::NEG_INFINITY;
    for &val in host_row {
        let u = f64::from(val) * inv_t;
        if u > max_u {
            max_u = u;
        }
    }
    let mut sum_exp = 0.0_f64;
    for &val in host_row {
        sum_exp += (f64::from(val) * inv_t - max_u).exp();
    }
    max_u + sum_exp.ln()
}

#[allow(clippy::too_many_arguments)]
fn push_topk_row_shared(
    host_row: &[f32],
    inv_t: f64,
    k: usize,
    want_kd: bool,
    want_anc: bool,
    row_pairs: &mut Vec<(u32, f32)>,
    kd_ids: &mut Vec<u32>,
    kd_lps: &mut Vec<f32>,
    anc_ids: &mut Vec<u32>,
    anc_lps: &mut Vec<f32>,
) -> Result<(), String> {
    let v = host_row.len();
    row_pairs.clear();
    for (c, &val) in host_row.iter().enumerate() {
        row_pairs.push((
            u32::try_from(c).map_err(|_| format!("vocab index {c} overflows u32"))?,
            val,
        ));
    }
    if k < v {
        row_pairs.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
        row_pairs.truncate(k);
    }
    row_pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
    let kd_lse = want_kd.then(|| compute_row_lse(host_row, inv_t));
    let anc_lse = want_anc.then(|| {
        if (inv_t - 1.0).abs() <= f64::EPSILON {
            kd_lse.unwrap_or_else(|| compute_row_lse(host_row, 1.0))
        } else {
            compute_row_lse(host_row, 1.0)
        }
    });
    for &(id, raw) in row_pairs.iter() {
        if let Some(lse) = kd_lse {
            kd_ids.push(id);
            kd_lps.push((f64::from(raw) * inv_t - lse) as f32);
        }
        if let Some(lse) = anc_lse {
            anc_ids.push(id);
            anc_lps.push((f64::from(raw) - lse) as f32);
        }
    }
    Ok(())
}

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
    need_anchor_topk: bool,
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
            let want_kd = need_topk && top_k > 0;
            let want_anc = need_anchor_topk && top_k > 0;
            if !want_kd && !want_anc {
                return Ok(TeacherTargets {
                    taps: taps_out,
                    kd_ids: None,
                    kd_lps: None,
                    kd_top_k: 0,
                    anchor_ids: None,
                    anchor_lps: None,
                    anchor_top_k: 0,
                });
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
            let mut kd_ids = if want_kd {
                Vec::with_capacity(n * k)
            } else {
                Vec::new()
            };
            let mut kd_lps = if want_kd {
                Vec::with_capacity(n * k)
            } else {
                Vec::new()
            };
            let mut anc_ids = if want_anc {
                Vec::with_capacity(n * k)
            } else {
                Vec::new()
            };
            let mut anc_lps = if want_anc {
                Vec::with_capacity(n * k)
            } else {
                Vec::new()
            };
            let mut row_pairs: Vec<(u32, f32)> = Vec::with_capacity(v);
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
                    let row = &host[local_row * v..(local_row + 1) * v];
                    push_topk_row_shared(
                        row,
                        inv_t,
                        k,
                        want_kd,
                        want_anc,
                        &mut row_pairs,
                        &mut kd_ids,
                        &mut kd_lps,
                        &mut anc_ids,
                        &mut anc_lps,
                    )?;
                }
                start = end;
            }
            Ok(TeacherTargets {
                taps: taps_out,
                kd_ids: want_kd.then_some(kd_ids),
                kd_lps: want_kd.then_some(kd_lps),
                kd_top_k: if want_kd { k } else { 0 },
                anchor_ids: want_anc.then_some(anc_ids),
                anchor_lps: want_anc.then_some(anc_lps),
                anchor_top_k: if want_anc { k } else { 0 },
            })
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
