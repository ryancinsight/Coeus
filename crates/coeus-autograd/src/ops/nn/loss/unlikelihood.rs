//! Smooth `C^∞` token-level unlikelihood loss over `[N, V]` logits.
//!
//! Penalizes a per-row set of negative token IDs `C_r` (such as recently emitted
//! context tokens excluding the ground-truth next token) with the bounded objective:
//!
//! `l_r = -(1 / |C_r|) * sum_{c in C_r} log(1 - eta * p_{r, c})`,  `eta = 1 - eps`
//! `L_UL = (1 / M) * sum_r l_r`
//!
//! where `M` is the number of rows with `|C_r| > 0`, and `eps` is chosen by
//! mantissa precision (`1e-4` for `f32`/`f64`, `1e-2` for `f16`/`bf16` so
//! `1 - eps < 1` strictly with comfortable rounding margin). Both CPU and
//! zero-sync device-resident GPU paths are supported with exact zero-sum logit
//! gradients.

use super::distill::distill_device::{
    checked_mv_u32, ensure_compact_contiguous_device, gather_active_rows, tensor_from_buf,
    threshold_op, DeferredScaleGradNode, DeferredScaleScatterGradNode,
};
use crate::var::Var;
use coeus_core::{Float, FloatElement, NumericElement, Storage};
use coeus_tensor::Tensor;
use std::collections::HashSet;

#[inline]
fn ul_eps<T: Float + FloatElement>() -> f64 {
    let one = <T as NumericElement>::to_f64(T::ONE);
    if <T as NumericElement>::to_f64(<T as FloatElement>::from_f64(1.0 - 1e-4)) < one {
        1e-4_f64
    } else {
        1e-2_f64
    }
}

struct PreparedUnlikelihood<T: Float> {
    m: usize,
    mv: usize,
    active_rows: Vec<u32>,
    flat_neg_indices: Vec<u32>,
    neg_row_indices: Vec<u32>,
    neg_inv_k: Vec<T>,
    per_row_negs: Vec<(usize, Vec<usize>)>,
}

fn prepare_unlikelihood_meta<T: Float + FloatElement>(
    n: usize,
    v: usize,
    negative_ids: &[u32],
    row_offsets: &[usize],
) -> Result<Option<PreparedUnlikelihood<T>>, coeus_core::BackendError> {
    if row_offsets.len() != n.saturating_add(1) {
        return Err(coeus_core::BackendError::ShapeMismatch {
            operation: "token_unlikelihood_loss",
            lhs: vec![row_offsets.len()],
            rhs: vec![n.saturating_add(1)],
        });
    }
    if row_offsets[0] != 0 || row_offsets[n] != negative_ids.len() {
        return Err(coeus_core::BackendError::Storage {
            operation: "token_unlikelihood_loss",
            reason: format!(
                "invalid row_offsets bounds: first={}, last={}, negative_ids.len()={}",
                row_offsets[0],
                row_offsets[n],
                negative_ids.len()
            ),
        });
    }

    let mut active_rows = Vec::new();
    let mut per_row_negs: Vec<(usize, Vec<usize>)> = Vec::new();
    let mut seen = HashSet::new();
    for r in 0..n {
        let start = row_offsets[r];
        let end = row_offsets[r + 1];
        if end < start {
            return Err(coeus_core::BackendError::Storage {
                operation: "token_unlikelihood_loss",
                reason: format!("row_offsets must be non-decreasing at row {r}: {start} > {end}"),
            });
        }
        if start == end {
            continue;
        }
        seen.clear();
        let mut dedup = Vec::with_capacity(end - start);
        for (offset, &raw_id) in negative_ids[start..end].iter().enumerate() {
            let id = raw_id as usize;
            if id >= v {
                return Err(coeus_core::BackendError::IndexOutOfRange {
                    operation: "token_unlikelihood_negative_id",
                    position: start + offset,
                    index: id,
                    bound: v,
                });
            }
            if seen.insert(id) {
                dedup.push(id);
            }
        }
        if !dedup.is_empty() {
            active_rows.push(
                u32::try_from(r).map_err(|_| coeus_core::BackendError::Storage {
                    operation: "token_unlikelihood_loss",
                    reason: format!("row index {r} overflows u32"),
                })?,
            );
            per_row_negs.push((r, dedup));
        }
    }

    let m = active_rows.len();
    if m == 0 {
        return Ok(None);
    }

    let mv = checked_mv_u32(m, v).unwrap_or(0);
    let mut flat_neg_indices = Vec::new();
    let mut neg_row_indices = Vec::new();
    let mut neg_inv_k = Vec::new();
    if mv > 0 {
        for (local_r, (_orig_r, negs)) in per_row_negs.iter().enumerate() {
            let inv_k =
                <T as FloatElement>::from_f64(1.0 / <f64 as FloatElement>::from_count(negs.len()));
            let row_u32 =
                u32::try_from(local_r).map_err(|_| coeus_core::BackendError::Storage {
                    operation: "token_unlikelihood_loss",
                    reason: format!("active row index {local_r} overflows u32"),
                })?;
            let row_base = local_r * v;
            for &c in negs {
                flat_neg_indices.push(u32::try_from(row_base + c).map_err(|_| {
                    coeus_core::BackendError::Storage {
                        operation: "token_unlikelihood_loss",
                        reason: "flattened negative index overflows u32".to_owned(),
                    }
                })?);
                neg_row_indices.push(row_u32);
                neg_inv_k.push(inv_k);
            }
        }
    }

    Ok(Some(PreparedUnlikelihood {
        m,
        mv,
        active_rows,
        flat_neg_indices,
        neg_row_indices,
        neg_inv_k,
        per_row_negs,
    }))
}

/// Smooth `C^∞` token-level unlikelihood loss over `[N, V]` logits.
///
/// Negative token IDs are supplied in CSR layout (`row_offsets.len() == N + 1`,
/// `row_offsets[0] == 0`, `row_offsets[N] == negative_ids.len()`). Duplicate IDs
/// within a row are deduplicated automatically. Rows with no negatives contribute
/// `0` to both loss and gradient. Returns `0` when all rows are empty.
///
/// # Errors
///
/// Returns a typed backend error if `logits` is not rank-2, `row_offsets` is
/// malformed, any negative ID is `>= V`, or a backend operation fails.
pub fn token_unlikelihood_loss<T, B>(
    logits: &Var<T, B>,
    negative_ids: &[u32],
    row_offsets: &[usize],
) -> Result<Var<T, B>, B::Error>
where
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + coeus_ops::EmbeddingOps<T> + Default,
{
    token_unlikelihood_loss_impl(logits, negative_ids, row_offsets, false)
}

#[doc(hidden)]
pub fn token_unlikelihood_loss_device<T, B>(
    logits: &Var<T, B>,
    negative_ids: &[u32],
    row_offsets: &[usize],
) -> Result<Var<T, B>, B::Error>
where
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + coeus_ops::EmbeddingOps<T> + Default,
{
    token_unlikelihood_loss_impl(logits, negative_ids, row_offsets, true)
}

fn token_unlikelihood_loss_impl<T, B>(
    logits: &Var<T, B>,
    negative_ids: &[u32],
    row_offsets: &[usize],
    force_device: bool,
) -> Result<Var<T, B>, B::Error>
where
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + coeus_ops::EmbeddingOps<T> + Default,
{
    let shape = logits.tensor.shape();
    if shape.len() != 2 {
        return Err(coeus_core::BackendError::UnsupportedRank {
            operation: "token_unlikelihood_loss",
            rank: shape.len(),
            max_rank: 2,
        }
        .into());
    }
    let n = shape[0];
    let v = shape[1];
    let backend = B::default();
    let requires_grad = crate::grad_mode::should_track_var(logits);
    let Some(meta) = prepare_unlikelihood_meta::<T>(n, v, negative_ids, row_offsets)? else {
        let zero_loss = Tensor::zeros_on([1], &backend)?;
        return Var::new(zero_loss, false);
    };

    if (force_device || logits.tensor.storage().try_as_slice().is_none())
        && meta.mv > 0
        && u32::try_from(n).is_ok()
        && u32::try_from(v).is_ok()
    {
        return token_unlikelihood_device(logits, &meta, n, v, requires_grad, &backend);
    }

    token_unlikelihood_host(logits, &meta, n, v, requires_grad, &backend)
}

fn token_unlikelihood_device<T, B>(
    logits: &Var<T, B>,
    meta: &PreparedUnlikelihood<T>,
    n: usize,
    v: usize,
    requires_grad: bool,
    backend: &B,
) -> Result<Var<T, B>, B::Error>
where
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + coeus_ops::EmbeddingOps<T> + Default,
{
    let m = meta.m;
    let mv = meta.mv;
    let e = meta.flat_neg_indices.len();
    let eps = ul_eps::<T>();
    let eta = 1.0 - eps;
    let inv_m_f64 = 1.0 / <f64 as FloatElement>::from_count(m);
    let inv_m = <T as FloatElement>::from_f64(inv_m_f64);

    let compact = ensure_compact_contiguous_device(&logits.tensor, backend)?;
    let (active_logits, rows_opt) = if m < n {
        let (g, rows_t) = gather_active_rows(&compact, n, v, &meta.active_rows, backend)?;
        drop(compact);
        (g, Some(rows_t))
    } else {
        (compact, None)
    };

    // Row-wise softmax probabilities `[M, V]`.
    let row_max = coeus_ops::max_axis(&active_logits, 1, backend)?;
    let mut probs = coeus_ops::sub(&active_logits, &row_max, backend)?;
    drop(active_logits);
    drop(row_max);
    coeus_ops::exp_assign(&mut probs, backend)?;
    let row_sum = coeus_ops::sum_axis(&probs, 1, backend)?;
    coeus_ops::div_assign(&mut probs, &row_sum, backend)?;
    drop(row_sum);

    // Gather probabilities at deduplicated negative token indices `[E]`.
    let flat_idx_t = Tensor::from_slice_on([e], &meta.flat_neg_indices, backend)?;
    let row_idx_t = Tensor::from_slice_on([e], &meta.neg_row_indices, backend)?;
    let inv_k_t = Tensor::from_slice_on([e], &meta.neg_inv_k, backend)?;
    let p_neg_buf =
        backend.embedding_gather_storage(probs.storage(), mv, 1, flat_idx_t.storage(), e)?;
    let p_neg = tensor_from_buf(p_neg_buf, [e]);

    let eta_t = Tensor::full_on([1], <T as FloatElement>::from_f64(eta), backend)?;
    let one_t = Tensor::full_on([1], T::ONE, backend)?;
    let eta_p = coeus_ops::mul(&p_neg, &eta_t, backend)?;
    let one_minus_raw = coeus_ops::sub(&one_t, &eta_p, backend)?;
    // Clamp away from <= 0 under low-precision rounding (e.g. f16/bf16 p ≈ 1 + 1 ULP)
    // while preserving upstream NaNs via zero-sync `0.0 * one_minus_raw`.
    let one_minus_clamped = threshold_op(&one_minus_raw, eps, eps, backend)?;
    let nan_prop = coeus_ops::mul(&one_minus_raw, &Tensor::zeros_on([1], backend)?, backend)?;
    let one_minus = coeus_ops::add(&one_minus_clamped, &nan_prop, backend)?;
    drop(one_minus_raw);
    drop(one_minus_clamped);
    drop(nan_prop);
    drop(p_neg);
    drop(one_t);

    let mut loss_elem = coeus_ops::log(&one_minus, backend)?;
    let neg_inv_m = Tensor::full_on([1], <T as FloatElement>::from_f64(-inv_m_f64), backend)?;
    coeus_ops::mul_assign(&mut loss_elem, &inv_k_t, backend)?;
    // Scale before reduction to avoid low-precision (f16) sum overflow for large M.
    coeus_ops::mul_assign(&mut loss_elem, &neg_inv_m, backend)?;
    let loss_tensor = coeus_ops::sum_axis(&loss_elem, 0, backend)?.reshape([1]);
    drop(loss_elem);
    drop(neg_inv_m);

    if !requires_grad {
        return Var::new(loss_tensor, false);
    }

    // w_div_k[e] = (eta * p_neg / (1 - eta * p_neg)) * (1 / |C_r|)
    let mut w_div_k = coeus_ops::div(&eta_p, &one_minus, backend)?;
    drop(eta_p);
    drop(one_minus);
    coeus_ops::mul_assign(&mut w_div_k, &inv_k_t, backend)?;
    drop(inv_k_t);

    // S_r = sum_{c in C_r} w_div_k[r, c]  -> shape [M, 1]
    let s_buf = backend.embedding_scatter_add_unchecked_storage(
        m,
        1,
        row_idx_t.storage(),
        e,
        w_div_k.storage(),
        None,
    )?;
    let s_row = tensor_from_buf(s_buf, [m, 1]);
    drop(row_idx_t);

    // grad_unit_active = scatter_add(w_div_k) - S_r * p
    let neg_s = coeus_ops::neg(&s_row, backend)?;
    drop(s_row);
    let mut grad_unit_active = probs;
    coeus_ops::mul_assign(&mut grad_unit_active, &neg_s, backend)?;
    drop(neg_s);
    let pos_buf = backend.embedding_scatter_add_unchecked_storage(
        mv,
        1,
        flat_idx_t.storage(),
        e,
        w_div_k.storage(),
        None,
    )?;
    drop(flat_idx_t);
    drop(w_div_k);
    let pos_grad = tensor_from_buf(pos_buf, [m, v]);
    coeus_ops::add_assign(&mut grad_unit_active, &pos_grad, backend)?;
    drop(pos_grad);

    if let Some(active_rows) = rows_opt {
        Var::from_tracked_op(loss_tensor, true, backend, |output_grad| {
            DeferredScaleScatterGradNode {
                output_grad,
                inputs: vec![logits.clone()],
                grad_unit_active,
                active_rows,
                n,
                v,
                grad_scale: inv_m,
                op: "token_unlikelihood_loss",
            }
        })
    } else {
        Var::from_tracked_op(loss_tensor, true, backend, |output_grad| {
            DeferredScaleGradNode {
                output_grad,
                inputs: vec![logits.clone()],
                grad_unit: grad_unit_active,
                grad_scale: inv_m,
                op: "token_unlikelihood_loss",
            }
        })
    }
}

fn token_unlikelihood_host<T, B>(
    logits: &Var<T, B>,
    meta: &PreparedUnlikelihood<T>,
    n: usize,
    v: usize,
    requires_grad: bool,
    backend: &B,
) -> Result<Var<T, B>, B::Error>
where
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + coeus_ops::EmbeddingOps<T> + Default,
{
    let host_logits = logits.tensor.host_cow_on(backend)?;
    let inv_m = 1.0 / <f64 as FloatElement>::from_count(meta.m);
    let eps = ul_eps::<T>();
    let eta = 1.0 - eps;

    let mut total_loss = 0.0_f64;
    let mut grad_data = if requires_grad {
        vec![T::ZERO; n * v]
    } else {
        Vec::new()
    };
    let mut probs = vec![0.0_f64; v];

    for (orig_r, negs) in &meta.per_row_negs {
        let base = orig_r * v;
        let mut max_val = f64::NEG_INFINITY;
        for c in 0..v {
            let x = <T as NumericElement>::to_f64(host_logits[base + c]);
            if x > max_val {
                max_val = x;
            }
        }
        let mut sum_exp = 0.0_f64;
        for (c, slot) in probs.iter_mut().enumerate() {
            let e = (<T as NumericElement>::to_f64(host_logits[base + c]) - max_val).exp();
            *slot = e;
            sum_exp += e;
        }
        let inv_sum = 1.0 / sum_exp;
        for slot in &mut probs {
            *slot *= inv_sum;
        }

        let inv_k = 1.0 / <f64 as FloatElement>::from_count(negs.len());
        let mut row_loss = 0.0_f64;
        let mut s_r = 0.0_f64;
        for &c in negs {
            let ep = eta * probs[c];
            let raw_om = 1.0 - ep;
            let one_minus = if raw_om.is_nan() {
                raw_om
            } else {
                raw_om.max(eps)
            };
            row_loss -= one_minus.ln() * inv_k;
            s_r += (ep / one_minus) * inv_k;
        }
        total_loss += row_loss;

        if requires_grad {
            // Accumulate in f64 before casting once to T to avoid cancellation double-rounding.
            let mut row_grad: Vec<f64> = probs.iter().map(|&p| -s_r * p * inv_m).collect();
            for &c in negs {
                let ep = eta * probs[c];
                let raw_om = 1.0 - ep;
                let one_minus = if raw_om.is_nan() {
                    raw_om
                } else {
                    raw_om.max(eps)
                };
                row_grad[c] += (ep / one_minus) * inv_k * inv_m;
            }
            for (c, g) in row_grad.into_iter().enumerate() {
                grad_data[base + c] = <T as FloatElement>::from_f64(g);
            }
        }
    }

    let loss_tensor = Tensor::full_on(
        [1],
        <T as FloatElement>::from_f64(total_loss * inv_m),
        backend,
    )?;
    if !requires_grad {
        return Var::new(loss_tensor, false);
    }
    let grad_unit = Tensor::from_slice_on([n, v], &grad_data, backend)?;
    Var::from_tracked_op(loss_tensor, true, backend, |output_grad| {
        DeferredScaleGradNode {
            output_grad,
            inputs: vec![logits.clone()],
            grad_unit,
            grad_scale: T::ONE,
            op: "token_unlikelihood_loss",
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use coeus_core::MoiraiBackend;

    #[test]
    fn unlikelihood_cpu_and_device_match_finite_diff_and_zero_sum() {
        let backend = MoiraiBackend;
        let data = [
            1.2_f32, -0.5, 0.7, 2.1, -1.3, 0.2, // row 0
            -0.3, 0.9, 1.5, -0.8, 0.4, -1.1, // row 1 (empty)
            0.5, 0.5, 0.5, 0.5, 0.5, 0.5, // row 2 (duplicate negs)
        ];
        let neg_ids = [0_u32, 3, 2, 2, 4];
        let offsets = [0_usize, 2, 2, 5];

        let x_cpu = Var::new(
            Tensor::from_slice_on([3, 6], &data, &backend).expect("cpu tensor"),
            true,
        )
        .expect("cpu var");
        let l_cpu = token_unlikelihood_loss(&x_cpu, &neg_ids, &offsets).expect("cpu loss");
        l_cpu.backward().expect("cpu backward");
        let g_cpu = x_cpu.grad().expect("cpu grad").to_vec().expect("cpu gvec");
        let loss_cpu = l_cpu.tensor.to_vec().expect("cpu lvec")[0];

        let x_dev = Var::new(
            Tensor::from_slice_on([3, 6], &data, &backend).expect("dev tensor"),
            true,
        )
        .expect("dev var");
        let l_dev = token_unlikelihood_loss_device(&x_dev, &neg_ids, &offsets).expect("dev loss");
        l_dev.backward().expect("dev backward");
        let g_dev = x_dev.grad().expect("dev grad").to_vec().expect("dev gvec");
        let loss_dev = l_dev.tensor.to_vec().expect("dev lvec")[0];

        assert!(
            (loss_cpu - loss_dev).abs() < 1e-5,
            "loss mismatch: {loss_cpu} vs {loss_dev}"
        );
        for (i, (&a, &b)) in g_cpu.iter().zip(&g_dev).enumerate() {
            assert!((a - b).abs() < 1e-5, "grad mismatch at {i}: {a} vs {b}");
        }
        // Row 1 is empty -> zero gradient.
        for &g in &g_cpu[6..12] {
            assert_eq!(g, 0.0);
        }
        // Shift invariance: each row gradient sums to 0.
        for r in 0..3 {
            let s: f32 = g_cpu[r * 6..(r + 1) * 6].iter().sum();
            assert!(s.abs() < 1e-5, "row {r} grad sum {s} != 0");
        }
        // Central finite-difference check across all 18 entries.
        let h = 1e-3_f64;
        for idx in 0..18 {
            let mut d_pos = data;
            let mut d_neg = data;
            d_pos[idx] += h as f32;
            d_neg[idx] -= h as f32;
            let lp = token_unlikelihood_loss(
                &Var::new(
                    Tensor::from_slice_on([3, 6], &d_pos, &backend).expect("pos tensor"),
                    false,
                )
                .expect("pos var"),
                &neg_ids,
                &offsets,
            )
            .expect("pos loss")
            .tensor
            .to_vec()
            .expect("pos vec")[0];
            let lm = token_unlikelihood_loss(
                &Var::new(
                    Tensor::from_slice_on([3, 6], &d_neg, &backend).expect("neg tensor"),
                    false,
                )
                .expect("neg var"),
                &neg_ids,
                &offsets,
            )
            .expect("neg loss")
            .tensor
            .to_vec()
            .expect("neg vec")[0];
            let fd = (f64::from(lp) - f64::from(lm)) / (2.0 * h);
            assert!(
                (fd - f64::from(g_cpu[idx])).abs() < 1e-3,
                "fd mismatch at {idx}: fd={fd} analytic={}",
                g_cpu[idx]
            );
        }
    }

    #[test]
    fn unlikelihood_handles_empty_extreme_logits_and_invalid_inputs() {
        let backend = MoiraiBackend;
        let x = Var::new(
            Tensor::from_slice_on(
                [2, 4],
                &[100.0_f32, 0.0, 0.0, 0.0, 0.0, 100.0, 0.0, 0.0],
                &backend,
            )
            .expect("extreme tensor"),
            true,
        )
        .expect("extreme var");
        // All empty rows -> zero, detached.
        let zero = token_unlikelihood_loss(&x, &[], &[0, 0, 0]).expect("empty loss");
        assert_eq!(zero.tensor.to_vec().expect("empty vec"), vec![0.0]);
        assert!(zero.creator.is_none());

        // Extreme logits stay finite on both CPU and device paths.
        let l_cpu = token_unlikelihood_loss(&x, &[0, 1], &[0, 1, 2]).expect("extreme cpu loss");
        l_cpu.backward().expect("extreme cpu backward");
        assert!(l_cpu.tensor.to_vec().expect("extreme cpu lvec")[0].is_finite());
        assert!(x
            .grad()
            .expect("extreme cpu grad")
            .to_vec()
            .expect("extreme cpu gvec")
            .iter()
            .all(|v| v.is_finite()));

        let x_dev = Var::new(
            Tensor::from_slice_on(
                [2, 4],
                &[100.0_f32, 0.0, 0.0, 0.0, 0.0, 100.0, 0.0, 0.0],
                &backend,
            )
            .expect("extreme dev tensor"),
            true,
        )
        .expect("extreme dev var");
        let l_dev =
            token_unlikelihood_loss_device(&x_dev, &[0, 1], &[0, 1, 2]).expect("extreme dev loss");
        l_dev.backward().expect("extreme dev backward");
        assert!(l_dev.tensor.to_vec().expect("extreme dev lvec")[0].is_finite());
        assert!(x_dev
            .grad()
            .expect("extreme dev grad")
            .to_vec()
            .expect("extreme dev gvec")
            .iter()
            .all(|v| v.is_finite()));

        // Out-of-range negative ID, malformed row_offsets, and bad rank fail cleanly.
        assert!(token_unlikelihood_loss(&x, &[4], &[0, 1, 1]).is_err());
        assert!(token_unlikelihood_loss(&x, &[], &[0, 0]).is_err());
        assert!(token_unlikelihood_loss(&x, &[0], &[1, 1, 1]).is_err());
        let r1 = Var::new(
            Tensor::from_slice_on([4], &[1.0_f32; 4], &backend).expect("rank1 tensor"),
            false,
        )
        .expect("rank1 var");
        assert!(token_unlikelihood_loss(&r1, &[], &[0, 0, 0, 0, 0]).is_err());

        // Precision-aware eps must keep eta = 1 - eps strictly below 1.0 for Bf16 and F16.
        let eps_bf16 = ul_eps::<eunomia::Bf16>();
        assert!(
            <eunomia::Bf16 as NumericElement>::to_f64(eunomia::Bf16::from_f64(1.0 - eps_bf16))
                < 1.0
        );
        let eps_f16 = ul_eps::<eunomia::F16>();
        assert!(
            <eunomia::F16 as NumericElement>::to_f64(eunomia::F16::from_f64(1.0 - eps_f16)) < 1.0
        );
    }
}
