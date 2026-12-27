//! MoEfication neuron-clustering upcycling for dense SwiGLU MLPs.
//!
//! Ranks neurons by `||gate[i]||_2 * ||down[:, i]||_2`, assigns top neurons to
//! always-active shared expert(s), and runs deterministic capacity-balanced
//! spherical k-means on unit-normalized `gate[i] + up[i]` keys for routed experts.

use super::expert::SwiGluExpert;
use crate::linear::Linear;
use coeus_autograd::Var;
use coeus_core::{Float, FloatElement};
use coeus_tensor::Tensor;

/// Result of MoEfication neuron clustering:
/// `(shared_neuron_indices, routed_neuron_indices, routed_centroids)`.
pub type ClusteredNeurons = (Vec<Vec<usize>>, Vec<Vec<usize>>, Vec<Vec<f64>>);

/// Cluster dense SwiGLU neurons into shared and capacity-balanced routed experts.
///
/// # Panics
///
/// Panics if `num_routed_experts == 0` or `expert_inter == 0` (validated by caller).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn cluster_dense_swiglu_neurons(
    gate_w: &[f64],
    up_w: &[f64],
    down_w: &[f64],
    d_model: usize,
    src_inter: usize,
    num_shared: usize,
    shared_inter: usize,
    num_routed: usize,
    expert_inter: usize,
) -> ClusteredNeurons {
    if src_inter == 0 || num_routed == 0 || expert_inter == 0 {
        return (
            vec![Vec::new(); num_shared],
            vec![Vec::new(); num_routed],
            vec![vec![0.0_f64; d_model]; num_routed],
        );
    }
    // 1. Score every neuron by `||gate[i]||_2 * ||down[:, i]||_2`.
    let mut ranked: Vec<(usize, f64)> = (0..src_inter)
        .map(|i| {
            let g_sq: f64 = gate_w[i * d_model..(i + 1) * d_model]
                .iter()
                .map(|&v| v * v)
                .sum();
            let mut d_sq = 0.0_f64;
            for r in 0..d_model {
                let v = down_w[r * src_inter + i];
                d_sq += v * v;
            }
            (i, g_sq.sqrt() * d_sq.sqrt())
        })
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    // 2. Assign highest-importance neurons to always-active shared experts.
    let total_shared = num_shared.saturating_mul(shared_inter).min(src_inter);
    let mut shared_lists: Vec<Vec<usize>> = Vec::with_capacity(num_shared);
    for s in 0..num_shared {
        let mut list = Vec::with_capacity(shared_inter);
        for j in 0..shared_inter {
            let idx = (s * shared_inter + j) % src_inter;
            list.push(ranked[idx].0);
        }
        shared_lists.push(list);
    }

    // 3. Gather candidate pool for routed experts (non-shared tail if enough remain).
    let pool: Vec<usize> = if src_inter - total_shared >= num_routed {
        ranked[total_shared..].iter().map(|&(i, _)| i).collect()
    } else {
        ranked.iter().map(|&(i, _)| i).collect()
    };

    // 4. Build unit-normalized key vectors `unit(gate[i] + up[i])`.
    let unit_key = |neuron: usize| -> Vec<f64> {
        let g = &gate_w[neuron * d_model..(neuron + 1) * d_model];
        let u = &up_w[neuron * d_model..(neuron + 1) * d_model];
        let mut v = vec![0.0_f64; d_model];
        let mut sq = 0.0_f64;
        for c in 0..d_model {
            let val = g[c] + u[c];
            v[c] = val;
            sq += val * val;
        }
        let n = sq.sqrt();
        if n > 1e-12 {
            for val in &mut v {
                *val /= n;
            }
        }
        v
    };
    let keys: Vec<Vec<f64>> = pool.iter().map(|&n| unit_key(n)).collect();

    // 5. Deterministic farthest-point seeding for spherical k-means (O(K*N*D)).
    let mut centroids: Vec<Vec<f64>> = Vec::with_capacity(num_routed);
    centroids.push(keys[0].clone());
    let mut max_sim = vec![f64::NEG_INFINITY; keys.len()];
    for _ in 1..num_routed {
        let last = centroids.last().expect("non-empty centroids");
        let mut best_idx = 0usize;
        let mut lowest_max_sim = f64::INFINITY;
        for (i, k) in keys.iter().enumerate() {
            let sim: f64 = k.iter().zip(last.iter()).map(|(a, b)| a * b).sum();
            let cur = sim.max(max_sim[i]);
            max_sim[i] = cur;
            // Pick vector least aligned (smallest max cosine similarity) with existing centroids.
            if cur < lowest_max_sim {
                lowest_max_sim = cur;
                best_idx = i;
            }
        }
        centroids.push(keys[best_idx].clone());
    }

    // 6. Capacity-balanced spherical k-means (15 iterations).
    let target_cap = keys.len().div_ceil(num_routed).max(1);
    let mut assign = vec![0usize; keys.len()];
    for _ in 0..15 {
        let mut counts = vec![0usize; num_routed];
        let mut pairs: Vec<(usize, usize, f64)> = Vec::with_capacity(keys.len());
        for (i, k) in keys.iter().enumerate() {
            let mut best_c = 0usize;
            let mut best_s = f64::NEG_INFINITY;
            for (c, cen) in centroids.iter().enumerate() {
                let s: f64 = k.iter().zip(cen.iter()).map(|(a, b)| a * b).sum();
                if s > best_s {
                    best_s = s;
                    best_c = c;
                }
            }
            pairs.push((i, best_c, best_s));
        }
        pairs.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
        for (i, pref_c, _) in pairs {
            if counts[pref_c] < target_cap {
                assign[i] = pref_c;
                counts[pref_c] += 1;
            } else {
                let k = &keys[i];
                let mut best_c = 0usize;
                let mut best_s = f64::NEG_INFINITY;
                for (c, cen) in centroids.iter().enumerate() {
                    if counts[c] >= target_cap {
                        continue;
                    }
                    let s: f64 = k.iter().zip(cen.iter()).map(|(a, b)| a * b).sum();
                    if s > best_s {
                        best_s = s;
                        best_c = c;
                    }
                }
                assign[i] = best_c;
                counts[best_c] += 1;
            }
        }
        let mut next = vec![vec![0.0_f64; d_model]; num_routed];
        for (i, &c) in assign.iter().enumerate() {
            for d in 0..d_model {
                next[c][d] += keys[i][d];
            }
        }
        for (c, cen) in next.into_iter().enumerate() {
            let norm = cen.iter().map(|v| v * v).sum::<f64>().sqrt();
            if norm > 1e-12 {
                centroids[c] = cen.into_iter().map(|v| v / norm).collect();
            }
        }
    }

    // 7. Build exact-sized routed neuron lists ordered by cosine alignment with each centroid.
    let mut routed_lists: Vec<Vec<usize>> = vec![Vec::with_capacity(expert_inter); num_routed];
    for c in 0..num_routed {
        let mut member: Vec<(usize, f64)> = assign
            .iter()
            .enumerate()
            .filter(|&(_, &a)| a == c)
            .map(|(i, _)| {
                let s: f64 = keys[i]
                    .iter()
                    .zip(centroids[c].iter())
                    .map(|(a, b)| a * b)
                    .sum();
                (pool[i], s)
            })
            .collect();
        member.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        if member.len() < expert_inter {
            let mut extra: Vec<(usize, f64)> = (0..pool.len())
                .map(|i| {
                    let s: f64 = keys[i]
                        .iter()
                        .zip(centroids[c].iter())
                        .map(|(a, b)| a * b)
                        .sum();
                    (pool[i], s)
                })
                .collect();
            extra.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for &(n, s) in &extra {
                if member.len() >= expert_inter {
                    break;
                }
                if !member.iter().any(|&(m, _)| m == n) {
                    member.push((n, s));
                }
            }
        }
        for j in 0..expert_inter {
            routed_lists[c].push(member[j % member.len()].0);
        }
    }

    (shared_lists, routed_lists, centroids)
}

/// Gather a subset of intermediate neurons into a standalone [`SwiGluExpert`].
pub(super) fn gather_expert_from_indices<T, B>(
    gate_w: &[f64],
    up_w: &[f64],
    down_w: &[f64],
    d_model: usize,
    src_inter: usize,
    indices: &[usize],
    backend: &B,
) -> Result<SwiGluExpert<T, B>, String>
where
    T: Float + FloatElement + coeus_cpu::RealScalar,
    B: coeus_ops::BackendOps<T> + Default,
{
    let dst_inter = indices.len();
    let mut g_vals = Vec::with_capacity(dst_inter * d_model);
    let mut u_vals = Vec::with_capacity(dst_inter * d_model);
    let mut d_vals = vec![T::ZERO; d_model * dst_inter];
    for (dst_r, &src_r) in indices.iter().enumerate() {
        let g_row = &gate_w[src_r * d_model..(src_r + 1) * d_model];
        let u_row = &up_w[src_r * d_model..(src_r + 1) * d_model];
        for c in 0..d_model {
            g_vals.push(<T as FloatElement>::from_f64(g_row[c]));
            u_vals.push(<T as FloatElement>::from_f64(u_row[c]));
        }
        for out_r in 0..d_model {
            d_vals[out_r * dst_inter + dst_r] =
                <T as FloatElement>::from_f64(down_w[out_r * src_inter + src_r]);
        }
    }
    let gate_proj = Linear {
        weight: Var::new(
            Tensor::from_slice_on([dst_inter, d_model], &g_vals, backend)
                .map_err(|e| e.to_string())?,
            true,
        )
        .map_err(|e| e.to_string())?,
        bias: None,
    };
    let up_proj = Linear {
        weight: Var::new(
            Tensor::from_slice_on([dst_inter, d_model], &u_vals, backend)
                .map_err(|e| e.to_string())?,
            true,
        )
        .map_err(|e| e.to_string())?,
        bias: None,
    };
    let down_proj = Linear {
        weight: Var::new(
            Tensor::from_slice_on([d_model, dst_inter], &d_vals, backend)
                .map_err(|e| e.to_string())?,
            true,
        )
        .map_err(|e| e.to_string())?,
        bias: None,
    };
    Ok(SwiGluExpert::from_parts(gate_proj, up_proj, down_proj))
}
