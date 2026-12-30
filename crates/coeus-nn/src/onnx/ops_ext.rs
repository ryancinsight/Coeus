//! Extended pure-Rust ONNX operators supporting learned keypoint extractors and neural matchers
//! (`SuperPoint`, `XFeat`, `LightGlue`), plus general transformer/attention/control-flow graphs.

use std::cmp::Ordering;

use coeus_core::{Backend, CpuAddressableStorage, CpuAddressableStorageMut};
use coeus_ops::BackendOps;

use super::kernels::{gemm_f32_fused, pack_a_panels, FusedActivation};
use super::plan::{CompiledNode, HostVal, OnnxWorkspace, SmallShape};
use super::{
    broadcast_shapes, execute_graph_nodes, get_input, get_opt_input, normalize_axis, OnnxError,
    OnnxResult,
};

#[inline]
fn row_major_strides(shape: &[usize]) -> SmallShape {
    let rank = shape.len();
    let mut strides = SmallShape::from_elem(1usize, rank);
    for i in (0..rank.saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

#[inline]
fn broadcast_strides(src_shape: &[usize], out_rank: usize) -> SmallShape {
    let mut out = SmallShape::from_elem(0usize, out_rank);
    let mut st = 1usize;
    for i in (0..src_shape.len()).rev() {
        let d = src_shape[i];
        out[out_rank - src_shape.len() + i] = if d == 1 { 0 } else { st };
        st *= d;
    }
    out
}

#[inline]
fn erf_f32(x: f32) -> f32 {
    // Abramowitz-Stegun 7.1.26 evaluated in f64 (max absolute error < 1.5e-7, exact in f32).
    let xd = f64::from(x);
    let sign = if xd < 0.0 { -1.0 } else { 1.0 };
    let ax = xd.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let y = 1.0
        - (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736) * t
            + 0.254_829_592)
            * t
            * (-ax * ax).exp();
    (sign * y) as f32
}

#[inline]
fn promote_f64(val: &HostVal) -> Vec<f64> {
    match val {
        HostVal::Float64 { data, .. } => data.clone(),
        HostVal::ConstFloat { data, .. } => data.iter().map(|&v| f64::from(v)).collect(),
        HostVal::Float { data, .. } => data.iter().map(|&v| f64::from(v)).collect(),
        HostVal::Int64 { data, .. } => data.iter().map(|&v| v as f64).collect(),
    }
}

#[inline]
fn host_elem_to_bool(val: &HostVal, idx: usize) -> bool {
    match val {
        HostVal::Int64 { data, .. } => data[idx] != 0,
        HostVal::ConstFloat { data, .. } => data[idx] != 0.0,
        HostVal::Float { data, .. } => data[idx] != 0.0,
        HostVal::Float64 { data, .. } => data[idx] != 0.0,
    }
}

/// Unary elementwise math: `Abs`, `Neg`, `Sqrt`, `Exp`, `Log`, `Sin`, `Cos`, `Erf`.
pub(super) fn exec_unary_math(
    node: &CompiledNode,
    statics: &[Option<HostVal>],
    ws: &mut OnnxWorkspace,
) -> OnnxResult<Vec<HostVal>> {
    let x = get_input(node, 0, statics, &ws.slots)?;
    let shape = SmallShape::from_slice(x.shape());
    match (node.op.as_str(), x) {
        ("Abs", HostVal::Int64 { data, .. }) => Ok(vec![HostVal::Int64 {
            data: data.iter().map(|&v| v.wrapping_abs()).collect(),
            shape,
        }]),
        ("Neg", HostVal::Int64 { data, .. }) => Ok(vec![HostVal::Int64 {
            data: data.iter().map(|&v| v.wrapping_neg()).collect(),
            shape,
        }]),
        (op, HostVal::Float64 { data, .. }) => {
            let out: Vec<f64> = data
                .iter()
                .map(|&v| match op {
                    "Abs" => v.abs(),
                    "Neg" => -v,
                    "Sqrt" => v.sqrt(),
                    "Exp" => v.exp(),
                    "Log" => v.ln(),
                    "Sin" => v.sin(),
                    "Cos" => v.cos(),
                    "Erf" => f64::from(erf_f32(v as f32)),
                    _ => unreachable!(),
                })
                .collect();
            Ok(vec![HostVal::Float64 { data: out, shape }])
        }
        (op, _) => {
            let src = x
                .as_f32_slice()
                .ok_or_else(|| OnnxError::InvalidGraph(format!("{op} expects numeric input")))?;
            let mut dst = ws.pool.take_f32_overwrite(src.len());
            match op {
                "Abs" => {
                    for (d, &v) in dst.iter_mut().zip(src) {
                        *d = v.abs();
                    }
                }
                "Neg" => {
                    for (d, &v) in dst.iter_mut().zip(src) {
                        *d = -v;
                    }
                }
                "Sqrt" => {
                    for (d, &v) in dst.iter_mut().zip(src) {
                        *d = v.sqrt();
                    }
                }
                "Exp" => {
                    for (d, &v) in dst.iter_mut().zip(src) {
                        *d = v.exp();
                    }
                }
                "Log" => {
                    for (d, &v) in dst.iter_mut().zip(src) {
                        *d = v.ln();
                    }
                }
                "Sin" => {
                    for (d, &v) in dst.iter_mut().zip(src) {
                        *d = v.sin();
                    }
                }
                "Cos" => {
                    for (d, &v) in dst.iter_mut().zip(src) {
                        *d = v.cos();
                    }
                }
                "Erf" => {
                    for (d, &v) in dst.iter_mut().zip(src) {
                        *d = erf_f32(v);
                    }
                }
                _ => unreachable!(),
            }
            Ok(vec![HostVal::Float { data: dst, shape }])
        }
    }
}

/// Broadcast `Pow(a, b)` across `Float`, `Int64`, and `Float64`.
pub(super) fn exec_pow(
    node: &CompiledNode,
    statics: &[Option<HostVal>],
    ws: &mut OnnxWorkspace,
) -> OnnxResult<Vec<HostVal>> {
    let a = get_input(node, 0, statics, &ws.slots)?;
    let b = get_input(node, 1, statics, &ws.slots)?;
    let out_shape = broadcast_shapes(a.shape(), b.shape())?;
    let nd = out_shape.len();
    let total: usize = out_shape.iter().product();
    let sa = broadcast_strides(a.shape(), nd);
    let sb = broadcast_strides(b.shape(), nd);

    if let (HostVal::Int64 { data: da, .. }, HostVal::Int64 { data: db, .. }) = (a, b) {
        let mut out = Vec::with_capacity(total);
        for linear in 0..total {
            let mut rem = linear;
            let (mut ia, mut ib) = (0usize, 0usize);
            for ax in (0..nd).rev() {
                let c = rem % out_shape[ax];
                rem /= out_shape[ax];
                ia += c * sa[ax];
                ib += c * sb[ax];
            }
            let exp = db[ib];
            let v = if exp >= 0 {
                da[ia].wrapping_pow(exp as u32)
            } else {
                (da[ia] as f64).powi(exp as i32) as i64
            };
            out.push(v);
        }
        return Ok(vec![HostVal::Int64 {
            data: out,
            shape: out_shape,
        }]);
    }

    if let (Some(da), Some(db)) = (a.as_f32_slice(), b.as_f32_slice()) {
        let mut out = ws.pool.take_f32_overwrite(total);
        for (linear, slot) in out.iter_mut().enumerate() {
            let mut rem = linear;
            let (mut ia, mut ib) = (0usize, 0usize);
            for ax in (0..nd).rev() {
                let c = rem % out_shape[ax];
                rem /= out_shape[ax];
                ia += c * sa[ax];
                ib += c * sb[ax];
            }
            let exp = db[ib];
            *slot = if (exp - 2.0).abs() == 0.0 {
                da[ia] * da[ia]
            } else {
                da[ia].powf(exp)
            };
        }
        return Ok(vec![HostVal::Float {
            data: out,
            shape: out_shape,
        }]);
    }

    // Mixed Float/Int64 or Float64.
    let da = promote_f64(a);
    let db = promote_f64(b);
    let use_f64 = matches!(a, HostVal::Float64 { .. }) || matches!(b, HostVal::Float64 { .. });
    if use_f64 {
        let mut out = Vec::with_capacity(total);
        for linear in 0..total {
            let mut rem = linear;
            let (mut ia, mut ib) = (0usize, 0usize);
            for ax in (0..nd).rev() {
                let c = rem % out_shape[ax];
                rem /= out_shape[ax];
                ia += c * sa[ax];
                ib += c * sb[ax];
            }
            out.push(da[ia].powf(db[ib]));
        }
        Ok(vec![HostVal::Float64 {
            data: out,
            shape: out_shape,
        }])
    } else {
        let mut out = ws.pool.take_f32_overwrite(total);
        for (linear, slot) in out.iter_mut().enumerate() {
            let mut rem = linear;
            let (mut ia, mut ib) = (0usize, 0usize);
            for ax in (0..nd).rev() {
                let c = rem % out_shape[ax];
                rem /= out_shape[ax];
                ia += c * sa[ax];
                ib += c * sb[ax];
            }
            *slot = da[ia].powf(db[ib]) as f32;
        }
        Ok(vec![HostVal::Float {
            data: out,
            shape: out_shape,
        }])
    }
}

/// Elementwise comparison returning `HostVal::Int64` `0`/`1`.
pub(super) fn exec_compare(
    node: &CompiledNode,
    statics: &[Option<HostVal>],
    ws: &mut OnnxWorkspace,
) -> OnnxResult<Vec<HostVal>> {
    let a = get_input(node, 0, statics, &ws.slots)?;
    let b = get_input(node, 1, statics, &ws.slots)?;
    let out_shape = broadcast_shapes(a.shape(), b.shape())?;
    let nd = out_shape.len();
    let total: usize = out_shape.iter().product();
    let sa = broadcast_strides(a.shape(), nd);
    let sb = broadcast_strides(b.shape(), nd);
    let op = node.op.as_str();
    let mut out = Vec::with_capacity(total);

    if let (HostVal::Int64 { data: da, .. }, HostVal::Int64 { data: db, .. }) = (a, b) {
        for linear in 0..total {
            let mut rem = linear;
            let (mut ia, mut ib) = (0usize, 0usize);
            for ax in (0..nd).rev() {
                let c = rem % out_shape[ax];
                rem /= out_shape[ax];
                ia += c * sa[ax];
                ib += c * sb[ax];
            }
            let r = match op {
                "Equal" => da[ia] == db[ib],
                "Greater" => da[ia] > db[ib],
                "GreaterOrEqual" => da[ia] >= db[ib],
                "Less" => da[ia] < db[ib],
                "LessOrEqual" => da[ia] <= db[ib],
                _ => unreachable!(),
            };
            out.push(i64::from(r));
        }
    } else {
        let da = promote_f64(a);
        let db = promote_f64(b);
        for linear in 0..total {
            let mut rem = linear;
            let (mut ia, mut ib) = (0usize, 0usize);
            for ax in (0..nd).rev() {
                let c = rem % out_shape[ax];
                rem /= out_shape[ax];
                ia += c * sa[ax];
                ib += c * sb[ax];
            }
            let r = match op {
                "Equal" => da[ia] == db[ib],
                "Greater" => da[ia] > db[ib],
                "GreaterOrEqual" => da[ia] >= db[ib],
                "Less" => da[ia] < db[ib],
                "LessOrEqual" => da[ia] <= db[ib],
                _ => unreachable!(),
            };
            out.push(i64::from(r));
        }
    }
    Ok(vec![HostVal::Int64 {
        data: out,
        shape: out_shape,
    }])
}

/// Boolean `And` / `Or` returning `HostVal::Int64` `0`/`1`.
pub(super) fn exec_logical_binary(
    node: &CompiledNode,
    statics: &[Option<HostVal>],
    ws: &mut OnnxWorkspace,
) -> OnnxResult<Vec<HostVal>> {
    let a = get_input(node, 0, statics, &ws.slots)?;
    let b = get_input(node, 1, statics, &ws.slots)?;
    let out_shape = broadcast_shapes(a.shape(), b.shape())?;
    let nd = out_shape.len();
    let total: usize = out_shape.iter().product();
    let sa = broadcast_strides(a.shape(), nd);
    let sb = broadcast_strides(b.shape(), nd);
    let is_and = node.op == "And";
    let mut out = Vec::with_capacity(total);
    for linear in 0..total {
        let mut rem = linear;
        let (mut ia, mut ib) = (0usize, 0usize);
        for ax in (0..nd).rev() {
            let c = rem % out_shape[ax];
            rem /= out_shape[ax];
            ia += c * sa[ax];
            ib += c * sb[ax];
        }
        let va = host_elem_to_bool(a, ia);
        let vb = host_elem_to_bool(b, ib);
        out.push(i64::from(if is_and { va && vb } else { va || vb }));
    }
    Ok(vec![HostVal::Int64 {
        data: out,
        shape: out_shape,
    }])
}

/// Boolean `Not` returning `HostVal::Int64` `0`/`1`.
pub(super) fn exec_not(
    node: &CompiledNode,
    statics: &[Option<HostVal>],
    ws: &mut OnnxWorkspace,
) -> OnnxResult<Vec<HostVal>> {
    let a = get_input(node, 0, statics, &ws.slots)?;
    let shape = SmallShape::from_slice(a.shape());
    let total: usize = shape.iter().product();
    let mut out = Vec::with_capacity(total);
    for i in 0..total {
        out.push(i64::from(!host_elem_to_bool(a, i)));
    }
    Ok(vec![HostVal::Int64 { data: out, shape }])
}

/// 3-way broadcasted `Where(cond, x, y)`.
pub(super) fn exec_where(
    node: &CompiledNode,
    statics: &[Option<HostVal>],
    ws: &mut OnnxWorkspace,
) -> OnnxResult<Vec<HostVal>> {
    let cond = get_input(node, 0, statics, &ws.slots)?;
    let x = get_input(node, 1, statics, &ws.slots)?;
    let y = get_input(node, 2, statics, &ws.slots)?;
    let tmp = broadcast_shapes(cond.shape(), x.shape())?;
    let out_shape = broadcast_shapes(&tmp, y.shape())?;
    let nd = out_shape.len();
    let total: usize = out_shape.iter().product();
    let sc = broadcast_strides(cond.shape(), nd);
    let sx = broadcast_strides(x.shape(), nd);
    let sy = broadcast_strides(y.shape(), nd);

    if let (HostVal::Int64 { data: dx, .. }, HostVal::Int64 { data: dy, .. }) = (x, y) {
        let mut out = Vec::with_capacity(total);
        for linear in 0..total {
            let mut rem = linear;
            let (mut ic, mut ix, mut iy) = (0usize, 0usize, 0usize);
            for ax in (0..nd).rev() {
                let c = rem % out_shape[ax];
                rem /= out_shape[ax];
                ic += c * sc[ax];
                ix += c * sx[ax];
                iy += c * sy[ax];
            }
            out.push(if host_elem_to_bool(cond, ic) {
                dx[ix]
            } else {
                dy[iy]
            });
        }
        return Ok(vec![HostVal::Int64 {
            data: out,
            shape: out_shape,
        }]);
    }

    if let (Some(dx), Some(dy)) = (x.as_f32_slice(), y.as_f32_slice()) {
        let mut out = ws.pool.take_f32_overwrite(total);
        for (linear, slot) in out.iter_mut().enumerate() {
            let mut rem = linear;
            let (mut ic, mut ix, mut iy) = (0usize, 0usize, 0usize);
            for ax in (0..nd).rev() {
                let c = rem % out_shape[ax];
                rem /= out_shape[ax];
                ic += c * sc[ax];
                ix += c * sx[ax];
                iy += c * sy[ax];
            }
            *slot = if host_elem_to_bool(cond, ic) {
                dx[ix]
            } else {
                dy[iy]
            };
        }
        return Ok(vec![HostVal::Float {
            data: out,
            shape: out_shape,
        }]);
    }

    let dx = promote_f64(x);
    let dy = promote_f64(y);
    let mut out = Vec::with_capacity(total);
    for linear in 0..total {
        let mut rem = linear;
        let (mut ic, mut ix, mut iy) = (0usize, 0usize, 0usize);
        for ax in (0..nd).rev() {
            let c = rem % out_shape[ax];
            rem /= out_shape[ax];
            ic += c * sc[ax];
            ix += c * sx[ax];
            iy += c * sy[ax];
        }
        out.push(if host_elem_to_bool(cond, ic) {
            dx[ix]
        } else {
            dy[iy]
        });
    }
    Ok(vec![HostVal::Float64 {
        data: out,
        shape: out_shape,
    }])
}

/// Reductions: `ReduceSum`, `ReduceMean`, `ReduceMax`, `ReduceL2`.
pub(super) fn exec_reduce(
    node: &CompiledNode,
    statics: &[Option<HostVal>],
    ws: &mut OnnxWorkspace,
) -> OnnxResult<Vec<HostVal>> {
    let x = get_input(node, 0, statics, &ws.slots)?;
    let in_shape = x.shape();
    let rank = in_shape.len();
    let keepdims = node.attr_int("keepdims").unwrap_or(1) != 0;
    let noop_empty = node.attr_int("noop_with_empty_axes").unwrap_or(0) != 0;

    let raw_axes = if let Some(ax_val) = get_opt_input(node, 1, statics, &ws.slots) {
        Some(ax_val.to_i64_vec())
    } else {
        node.attr_ints("axes").map(<[i64]>::to_vec)
    };
    let mut is_reduced = vec![false; rank];
    match raw_axes {
        Some(ax_list) if !ax_list.is_empty() => {
            for a in ax_list {
                is_reduced[normalize_axis(a, rank)?] = true;
            }
        }
        Some(_) if noop_empty => return Ok(vec![x.clone()]),
        _ => is_reduced.fill(true),
    }

    let mut out_shape = SmallShape::new();
    let mut out_stride_map = SmallShape::from_elem(0usize, rank);
    let mut out_dims_only = SmallShape::new();
    for (ax, &d) in in_shape.iter().enumerate() {
        if is_reduced[ax] {
            if keepdims {
                out_shape.push(1);
            }
        } else {
            out_shape.push(d);
            out_dims_only.push(d);
        }
    }
    let out_strides_only = row_major_strides(&out_dims_only);
    let mut oi = 0usize;
    for ax in 0..rank {
        if !is_reduced[ax] {
            out_stride_map[ax] = out_strides_only[oi];
            oi += 1;
        }
    }
    let in_total: usize = in_shape.iter().product();
    let out_total: usize = out_shape.iter().product::<usize>().max(1);
    let reduce_count: usize = in_shape
        .iter()
        .enumerate()
        .filter_map(|(ax, &d)| is_reduced[ax].then_some(d))
        .product();

    let op = node.op.as_str();
    if let HostVal::Int64 { data, .. } = x {
        if matches!(op, "ReduceSum" | "ReduceMax") {
            let init = if op == "ReduceMax" { i64::MIN } else { 0 };
            let mut out = vec![init; out_total];
            for (linear, &val) in data.iter().enumerate() {
                let mut rem = linear;
                let mut dst_idx = 0usize;
                for ax in (0..rank).rev() {
                    let c = rem % in_shape[ax];
                    rem /= in_shape[ax];
                    dst_idx += c * out_stride_map[ax];
                }
                if op == "ReduceMax" {
                    if val > out[dst_idx] {
                        out[dst_idx] = val;
                    }
                } else {
                    out[dst_idx] = out[dst_idx].wrapping_add(val);
                }
            }
            return Ok(vec![HostVal::Int64 {
                data: out,
                shape: out_shape,
            }]);
        }
    }

    let src = x
        .as_f32_slice()
        .ok_or_else(|| OnnxError::InvalidGraph(format!("{op} expects Float input")))?;
    let init = if op == "ReduceMax" {
        f32::NEG_INFINITY
    } else {
        0.0
    };
    let mut out = ws.pool.take_f32_filled(out_total, init);
    if in_total > 0 {
        for (linear, &val) in src.iter().enumerate() {
            let mut rem = linear;
            let mut dst_idx = 0usize;
            for ax in (0..rank).rev() {
                let c = rem % in_shape[ax];
                rem /= in_shape[ax];
                dst_idx += c * out_stride_map[ax];
            }
            match op {
                "ReduceSum" | "ReduceMean" => out[dst_idx] += val,
                "ReduceL2" => out[dst_idx] += val * val,
                "ReduceMax" => {
                    if val > out[dst_idx] || val.is_nan() {
                        out[dst_idx] = val;
                    }
                }
                _ => unreachable!(),
            }
        }
        if op == "ReduceMean" && reduce_count > 0 {
            let inv = 1.0 / (reduce_count as f32);
            for v in &mut out {
                *v *= inv;
            }
        } else if op == "ReduceL2" {
            for v in &mut out {
                *v = v.sqrt();
            }
        }
    }
    Ok(vec![HostVal::Float {
        data: out,
        shape: out_shape,
    }])
}

/// `LogSoftmax` along `axis` (default `-1`).
pub(super) fn exec_log_softmax(
    node: &CompiledNode,
    statics: &[Option<HostVal>],
    ws: &mut OnnxWorkspace,
) -> OnnxResult<Vec<HostVal>> {
    let x = get_input(node, 0, statics, &ws.slots)?;
    let src = x
        .as_f32_slice()
        .ok_or_else(|| OnnxError::InvalidGraph("LogSoftmax X must be Float".into()))?;
    let shape = x.shape();
    let axis = normalize_axis(node.attr_int("axis").unwrap_or(-1), shape.len())?;
    let outer: usize = shape[..axis].iter().product();
    let dim = shape[axis];
    let inner: usize = shape[axis + 1..].iter().product();
    let mut dst = ws.pool.take_f32_overwrite(src.len());
    for o in 0..outer {
        for i in 0..inner {
            let mut max_v = f32::NEG_INFINITY;
            for d in 0..dim {
                let v = src[(o * dim + d) * inner + i];
                if v > max_v {
                    max_v = v;
                }
            }
            let mut sum = 0.0_f32;
            for d in 0..dim {
                sum += (src[(o * dim + d) * inner + i] - max_v).exp();
            }
            let lse = max_v + sum.ln();
            for d in 0..dim {
                let idx = (o * dim + d) * inner + i;
                dst[idx] = src[idx] - lse;
            }
        }
    }
    Ok(vec![HostVal::Float {
        data: dst,
        shape: SmallShape::from_slice(shape),
    }])
}

/// `InstanceNormalization(input, scale, B)` over spatial dims of `[N, C, ...]`.
pub(super) fn exec_instance_norm(
    node: &CompiledNode,
    statics: &[Option<HostVal>],
    ws: &mut OnnxWorkspace,
) -> OnnxResult<Vec<HostVal>> {
    let x = get_input(node, 0, statics, &ws.slots)?;
    let s = get_input(node, 1, statics, &ws.slots)?;
    let b = get_input(node, 2, statics, &ws.slots)?;
    let src = x
        .as_f32_slice()
        .ok_or_else(|| OnnxError::InvalidGraph("InstanceNormalization X must be Float".into()))?;
    let scale = s.as_f32_slice().ok_or_else(|| {
        OnnxError::InvalidGraph("InstanceNormalization scale must be Float".into())
    })?;
    let bias = b
        .as_f32_slice()
        .ok_or_else(|| OnnxError::InvalidGraph("InstanceNormalization B must be Float".into()))?;
    let shape = x.shape();
    if shape.len() < 2 {
        return Err(OnnxError::InvalidGraph(
            "InstanceNormalization requires rank >= 2".into(),
        ));
    }
    let (n, c) = (shape[0], shape[1]);
    if scale.len() != c || bias.len() != c {
        return Err(OnnxError::InvalidGraph(format!(
            "InstanceNormalization scale/bias len mismatch for C={c}"
        )));
    }
    let spatial: usize = shape[2..].iter().product::<usize>().max(1);
    let eps = node.attr_float("epsilon").unwrap_or(1e-5);
    let mut dst = ws.pool.take_f32_overwrite(src.len());
    let inv_sp = 1.0 / (spatial as f64);
    for bi in 0..n {
        for ci in 0..c {
            let off = (bi * c + ci) * spatial;
            let sp = &src[off..off + spatial];
            let mean = sp.iter().map(|&v| f64::from(v)).sum::<f64>() * inv_sp;
            let var = sp
                .iter()
                .map(|&v| {
                    let d = f64::from(v) - mean;
                    d * d
                })
                .sum::<f64>()
                * inv_sp;
            let inv_std = (1.0 / (var + f64::from(eps)).sqrt()) as f32;
            let mean_f = mean as f32;
            let sc = scale[ci] * inv_std;
            let bv = bias[ci];
            for (d, &v) in dst[off..off + spatial].iter_mut().zip(sp) {
                *d = (v - mean_f) * sc + bv;
            }
        }
    }
    Ok(vec![HostVal::Float {
        data: dst,
        shape: SmallShape::from_slice(shape),
    }])
}

/// `Gather(data, indices)` along `axis` (default `0`).
pub(super) fn exec_gather(
    node: &CompiledNode,
    statics: &[Option<HostVal>],
    ws: &mut OnnxWorkspace,
) -> OnnxResult<Vec<HostVal>> {
    let data = get_input(node, 0, statics, &ws.slots)?;
    let idx_val = get_input(node, 1, statics, &ws.slots)?;
    let ds = data.shape();
    let is = idx_val.shape();
    let axis = normalize_axis(node.attr_int("axis").unwrap_or(0), ds.len())?;
    let dim = ds[axis] as i64;
    let indices = idx_val.to_i64_vec();

    let mut out_shape = SmallShape::new();
    out_shape.extend_from_slice(&ds[..axis]);
    out_shape.extend_from_slice(is);
    out_shape.extend_from_slice(&ds[axis + 1..]);

    let outer: usize = ds[..axis].iter().product();
    let inner: usize = ds[axis + 1..].iter().product();
    let n_idx = indices.len();
    let total = outer * n_idx * inner;

    let mut norm_idx = Vec::with_capacity(n_idx);
    for &raw in &indices {
        let j = if raw < 0 { raw + dim } else { raw };
        if j < 0 || j >= dim {
            return Err(OnnxError::InvalidGraph(format!(
                "Gather index {raw} out of bounds for axis {axis} dim {dim}"
            )));
        }
        norm_idx.push(j as usize);
    }

    match data {
        HostVal::Int64 { data: src, .. } => {
            let mut out = Vec::with_capacity(total);
            for o in 0..outer {
                for &j in &norm_idx {
                    let base = (o * ds[axis] + j) * inner;
                    out.extend_from_slice(&src[base..base + inner]);
                }
            }
            Ok(vec![HostVal::Int64 {
                data: out,
                shape: out_shape,
            }])
        }
        HostVal::Float64 { data: src, .. } => {
            let mut out = Vec::with_capacity(total);
            for o in 0..outer {
                for &j in &norm_idx {
                    let base = (o * ds[axis] + j) * inner;
                    out.extend_from_slice(&src[base..base + inner]);
                }
            }
            Ok(vec![HostVal::Float64 {
                data: out,
                shape: out_shape,
            }])
        }
        _ => {
            let src = data
                .as_f32_slice()
                .ok_or_else(|| OnnxError::InvalidGraph("Gather data type unsupported".into()))?;
            let mut out = ws.pool.take_f32_overwrite(total);
            let mut pos = 0usize;
            for o in 0..outer {
                for &j in &norm_idx {
                    let base = (o * ds[axis] + j) * inner;
                    out[pos..pos + inner].copy_from_slice(&src[base..base + inner]);
                    pos += inner;
                }
            }
            Ok(vec![HostVal::Float {
                data: out,
                shape: out_shape,
            }])
        }
    }
}

/// `GatherElements(data, indices)` along `axis` (default `0`).
pub(super) fn exec_gather_elements(
    node: &CompiledNode,
    statics: &[Option<HostVal>],
    ws: &mut OnnxWorkspace,
) -> OnnxResult<Vec<HostVal>> {
    let data = get_input(node, 0, statics, &ws.slots)?;
    let idx_val = get_input(node, 1, statics, &ws.slots)?;
    let ds = data.shape();
    let is = idx_val.shape();
    if ds.len() != is.len() {
        return Err(OnnxError::InvalidGraph(format!(
            "GatherElements rank mismatch: {ds:?} vs {is:?}"
        )));
    }
    let rank = ds.len();
    let axis = normalize_axis(node.attr_int("axis").unwrap_or(0), rank)?;
    let d_strides = row_major_strides(ds);
    let dim = ds[axis] as i64;
    let indices = idx_val.to_i64_vec();
    let out_shape = SmallShape::from_slice(is);
    let total = indices.len();

    let map_idx = |linear: usize, raw: i64| -> OnnxResult<usize> {
        let j = if raw < 0 { raw + dim } else { raw };
        if j < 0 || j >= dim {
            return Err(OnnxError::InvalidGraph(format!(
                "GatherElements index {raw} out of bounds for axis {axis} dim {dim}"
            )));
        }
        let mut rem = linear;
        let mut src_idx = 0usize;
        for ax in (0..rank).rev() {
            let c = rem % is[ax];
            rem /= is[ax];
            let coord = if ax == axis { j as usize } else { c };
            src_idx += coord * d_strides[ax];
        }
        Ok(src_idx)
    };

    match data {
        HostVal::Int64 { data: src, .. } => {
            let mut out = Vec::with_capacity(total);
            for (lin, &raw) in indices.iter().enumerate() {
                out.push(src[map_idx(lin, raw)?]);
            }
            Ok(vec![HostVal::Int64 {
                data: out,
                shape: out_shape,
            }])
        }
        HostVal::Float64 { data: src, .. } => {
            let mut out = Vec::with_capacity(total);
            for (lin, &raw) in indices.iter().enumerate() {
                out.push(src[map_idx(lin, raw)?]);
            }
            Ok(vec![HostVal::Float64 {
                data: out,
                shape: out_shape,
            }])
        }
        _ => {
            let src = data
                .as_f32_slice()
                .ok_or_else(|| OnnxError::InvalidGraph("GatherElements unsupported data".into()))?;
            let mut out = ws.pool.take_f32_overwrite(total);
            for (lin, (&raw, slot)) in indices.iter().zip(out.iter_mut()).enumerate() {
                *slot = src[map_idx(lin, raw)?];
            }
            Ok(vec![HostVal::Float {
                data: out,
                shape: out_shape,
            }])
        }
    }
}

/// `GatherND(data, indices)` with optional `batch_dims` (default `0`).
pub(super) fn exec_gather_nd(
    node: &CompiledNode,
    statics: &[Option<HostVal>],
    ws: &mut OnnxWorkspace,
) -> OnnxResult<Vec<HostVal>> {
    let data = get_input(node, 0, statics, &ws.slots)?;
    let idx_val = get_input(node, 1, statics, &ws.slots)?;
    let ds = data.shape();
    let is = idx_val.shape();
    let batch_dims = node.attr_int("batch_dims").unwrap_or(0).max(0) as usize;
    if is.is_empty() {
        return Err(OnnxError::InvalidGraph(
            "GatherND indices rank must be >= 1".into(),
        ));
    }
    let k = is[is.len() - 1];
    if batch_dims + k > ds.len() || batch_dims >= is.len() {
        return Err(OnnxError::InvalidGraph(format!(
            "GatherND invalid shapes data={ds:?}, indices={is:?}, batch_dims={batch_dims}"
        )));
    }
    let indices = idx_val.to_i64_vec();
    let d_strides = row_major_strides(ds);
    let n_batches: usize = is[..batch_dims].iter().product();
    let n_queries: usize = is[batch_dims..is.len() - 1].iter().product();
    let slice_len: usize = ds[batch_dims + k..].iter().product();

    let mut out_shape = SmallShape::new();
    out_shape.extend_from_slice(&is[..is.len() - 1]);
    out_shape.extend_from_slice(&ds[batch_dims + k..]);
    let total = n_batches * n_queries * slice_len;
    let b_stride_d: usize = ds[batch_dims..].iter().product();

    let resolve_offset = |bi: usize, qi: usize| -> OnnxResult<usize> {
        let idx_base = (bi * n_queries + qi) * k;
        let mut d_off = bi * b_stride_d;
        for j in 0..k {
            let dim = ds[batch_dims + j] as i64;
            let raw = indices[idx_base + j];
            let coord = if raw < 0 { raw + dim } else { raw };
            if coord < 0 || coord >= dim {
                return Err(OnnxError::InvalidGraph(format!(
                    "GatherND index {raw} out of bounds for dim {dim}"
                )));
            }
            d_off += (coord as usize) * d_strides[batch_dims + j];
        }
        Ok(d_off)
    };

    match data {
        HostVal::Int64 { data: src, .. } => {
            let mut out = Vec::with_capacity(total);
            for bi in 0..n_batches {
                for qi in 0..n_queries {
                    let off = resolve_offset(bi, qi)?;
                    out.extend_from_slice(&src[off..off + slice_len]);
                }
            }
            Ok(vec![HostVal::Int64 {
                data: out,
                shape: out_shape,
            }])
        }
        HostVal::Float64 { data: src, .. } => {
            let mut out = Vec::with_capacity(total);
            for bi in 0..n_batches {
                for qi in 0..n_queries {
                    let off = resolve_offset(bi, qi)?;
                    out.extend_from_slice(&src[off..off + slice_len]);
                }
            }
            Ok(vec![HostVal::Float64 {
                data: out,
                shape: out_shape,
            }])
        }
        _ => {
            let src = data
                .as_f32_slice()
                .ok_or_else(|| OnnxError::InvalidGraph("GatherND unsupported data".into()))?;
            let mut out = ws.pool.take_f32_overwrite(total);
            let mut pos = 0usize;
            for bi in 0..n_batches {
                for qi in 0..n_queries {
                    let off = resolve_offset(bi, qi)?;
                    out[pos..pos + slice_len].copy_from_slice(&src[off..off + slice_len]);
                    pos += slice_len;
                }
            }
            Ok(vec![HostVal::Float {
                data: out,
                shape: out_shape,
            }])
        }
    }
}

/// `ScatterND(data, indices, updates)` supporting `"none"`, `"add"`, and `"mul"` reductions.
pub(super) fn exec_scatter_nd(
    node: &CompiledNode,
    statics: &[Option<HostVal>],
    ws: &mut OnnxWorkspace,
) -> OnnxResult<Vec<HostVal>> {
    let data = get_input(node, 0, statics, &ws.slots)?;
    let idx_val = get_input(node, 1, statics, &ws.slots)?;
    let upd = get_input(node, 2, statics, &ws.slots)?;
    let ds = data.shape();
    let is = idx_val.shape();
    if is.is_empty() {
        return Err(OnnxError::InvalidGraph(
            "ScatterND indices rank must be >= 1".into(),
        ));
    }
    let k = is[is.len() - 1];
    if k > ds.len() {
        return Err(OnnxError::InvalidGraph(format!(
            "ScatterND k={k} exceeds data rank {}",
            ds.len()
        )));
    }
    let indices = idx_val.to_i64_vec();
    let d_strides = row_major_strides(ds);
    let n_updates: usize = is[..is.len() - 1].iter().product();
    let slice_len: usize = ds[k..].iter().product();
    let reduction = node.attr_str("reduction").unwrap_or("none");
    let out_shape = SmallShape::from_slice(ds);

    let resolve = |ui: usize| -> OnnxResult<usize> {
        let base = ui * k;
        let mut off = 0usize;
        for j in 0..k {
            let dim = ds[j] as i64;
            let raw = indices[base + j];
            let c = if raw < 0 { raw + dim } else { raw };
            if c < 0 || c >= dim {
                return Err(OnnxError::InvalidGraph(format!(
                    "ScatterND index {raw} out of bounds for dim {dim}"
                )));
            }
            off += (c as usize) * d_strides[j];
        }
        Ok(off)
    };

    match data {
        HostVal::Int64 { data: src, .. } => {
            let mut out = src.clone();
            let u = upd.to_i64_vec();
            for ui in 0..n_updates {
                let off = resolve(ui)?;
                let ub = ui * slice_len;
                for j in 0..slice_len {
                    match reduction {
                        "add" => out[off + j] = out[off + j].wrapping_add(u[ub + j]),
                        "mul" => out[off + j] = out[off + j].wrapping_mul(u[ub + j]),
                        _ => out[off + j] = u[ub + j],
                    }
                }
            }
            Ok(vec![HostVal::Int64 {
                data: out,
                shape: out_shape,
            }])
        }
        _ => {
            let src = data
                .as_f32_slice()
                .ok_or_else(|| OnnxError::InvalidGraph("ScatterND unsupported data".into()))?;
            let u = upd
                .as_f32_slice()
                .ok_or_else(|| OnnxError::InvalidGraph("ScatterND updates must be Float".into()))?;
            let mut out = ws.pool.take_f32_overwrite(src.len());
            out.copy_from_slice(src);
            for ui in 0..n_updates {
                let off = resolve(ui)?;
                let ub = ui * slice_len;
                for j in 0..slice_len {
                    match reduction {
                        "add" => out[off + j] += u[ub + j],
                        "mul" => out[off + j] *= u[ub + j],
                        _ => out[off + j] = u[ub + j],
                    }
                }
            }
            Ok(vec![HostVal::Float {
                data: out,
                shape: out_shape,
            }])
        }
    }
}

/// `Expand(input, shape)` via NumPy-style broadcasting.
pub(super) fn exec_expand(
    node: &CompiledNode,
    statics: &[Option<HostVal>],
    ws: &mut OnnxWorkspace,
) -> OnnxResult<Vec<HostVal>> {
    let x = get_input(node, 0, statics, &ws.slots)?;
    let target_i64 = get_input(node, 1, statics, &ws.slots)?.to_i64_vec();
    let target_shape: SmallShape = target_i64
        .iter()
        .map(|&d| {
            usize::try_from(d)
                .map_err(|_| OnnxError::InvalidGraph(format!("Expand negative dim {d}")))
        })
        .collect::<OnnxResult<_>>()?;
    let out_shape = broadcast_shapes(x.shape(), &target_shape)?;
    let nd = out_shape.len();
    let total: usize = out_shape.iter().product();
    let sx = broadcast_strides(x.shape(), nd);

    match x {
        HostVal::Int64 { data: src, .. } => {
            let mut out = Vec::with_capacity(total);
            for linear in 0..total {
                let mut rem = linear;
                let mut ix = 0usize;
                for ax in (0..nd).rev() {
                    let c = rem % out_shape[ax];
                    rem /= out_shape[ax];
                    ix += c * sx[ax];
                }
                out.push(src[ix]);
            }
            Ok(vec![HostVal::Int64 {
                data: out,
                shape: out_shape,
            }])
        }
        HostVal::Float64 { data: src, .. } => {
            let mut out = Vec::with_capacity(total);
            for linear in 0..total {
                let mut rem = linear;
                let mut ix = 0usize;
                for ax in (0..nd).rev() {
                    let c = rem % out_shape[ax];
                    rem /= out_shape[ax];
                    ix += c * sx[ax];
                }
                out.push(src[ix]);
            }
            Ok(vec![HostVal::Float64 {
                data: out,
                shape: out_shape,
            }])
        }
        _ => {
            let src = x
                .as_f32_slice()
                .ok_or_else(|| OnnxError::InvalidGraph("Expand unsupported data".into()))?;
            let mut out = ws.pool.take_f32_overwrite(total);
            for (linear, slot) in out.iter_mut().enumerate() {
                let mut rem = linear;
                let mut ix = 0usize;
                for ax in (0..nd).rev() {
                    let c = rem % out_shape[ax];
                    rem /= out_shape[ax];
                    ix += c * sx[ax];
                }
                *slot = src[ix];
            }
            Ok(vec![HostVal::Float {
                data: out,
                shape: out_shape,
            }])
        }
    }
}

/// `Split(input, [split])` along `axis` (default `0`).
pub(super) fn exec_split(
    node: &CompiledNode,
    statics: &[Option<HostVal>],
    ws: &mut OnnxWorkspace,
) -> OnnxResult<Vec<HostVal>> {
    let x = get_input(node, 0, statics, &ws.slots)?;
    let xs = x.shape();
    let axis = normalize_axis(node.attr_int("axis").unwrap_or(0), xs.len())?;
    let n_out = node.outputs.len();
    let dim = xs[axis];
    let splits: Vec<usize> = if let Some(sp_val) = get_opt_input(node, 1, statics, &ws.slots) {
        sp_val
            .to_i64_vec()
            .into_iter()
            .map(|v| v as usize)
            .collect()
    } else if let Some(sp_attr) = node.attr_ints("split") {
        sp_attr.iter().map(|&v| v as usize).collect()
    } else {
        if n_out == 0 {
            return Ok(Vec::new());
        }
        let chunk = dim.div_ceil(n_out);
        let mut s = Vec::with_capacity(n_out);
        let mut rem = dim;
        for _ in 0..n_out {
            let take = rem.min(chunk);
            s.push(take);
            rem -= take;
        }
        s
    };
    if splits.len() != n_out || splits.iter().sum::<usize>() != dim {
        return Err(OnnxError::InvalidGraph(format!(
            "Split sizes {splits:?} incompatible with axis {axis} dim {dim} and {n_out} outputs"
        )));
    }
    let outer: usize = xs[..axis].iter().product();
    let inner: usize = xs[axis + 1..].iter().product();
    let mut results = Vec::with_capacity(n_out);
    let mut ax_off = 0usize;
    for &len in &splits {
        let mut out_shape = SmallShape::from_slice(xs);
        out_shape[axis] = len;
        let chunk = len * inner;
        let total = outer * chunk;
        match x {
            HostVal::Int64 { data: src, .. } => {
                let mut dst = Vec::with_capacity(total);
                for o in 0..outer {
                    let base = (o * dim + ax_off) * inner;
                    dst.extend_from_slice(&src[base..base + chunk]);
                }
                results.push(HostVal::Int64 {
                    data: dst,
                    shape: out_shape,
                });
            }
            _ => {
                let src = x
                    .as_f32_slice()
                    .ok_or_else(|| OnnxError::InvalidGraph("Split unsupported type".into()))?;
                let mut dst = ws.pool.take_f32_overwrite(total);
                for o in 0..outer {
                    let base = (o * dim + ax_off) * inner;
                    dst[o * chunk..(o + 1) * chunk].copy_from_slice(&src[base..base + chunk]);
                }
                results.push(HostVal::Float {
                    data: dst,
                    shape: out_shape,
                });
            }
        }
        ax_off += len;
    }
    Ok(results)
}

/// `Range(start, limit, delta)` supporting `Int64` and `Float`.
pub(super) fn exec_range(
    node: &CompiledNode,
    statics: &[Option<HostVal>],
    ws: &mut OnnxWorkspace,
) -> OnnxResult<Vec<HostVal>> {
    let start_v = get_input(node, 0, statics, &ws.slots)?;
    let limit_v = get_input(node, 1, statics, &ws.slots)?;
    let delta_v = get_input(node, 2, statics, &ws.slots)?;
    if matches!(start_v, HostVal::Int64 { .. }) {
        let start = start_v.to_i64_vec()[0];
        let limit = limit_v.to_i64_vec()[0];
        let delta = delta_v.to_i64_vec()[0];
        if delta == 0 {
            return Err(OnnxError::InvalidGraph("Range delta cannot be 0".into()));
        }
        let n = if (delta > 0 && start >= limit) || (delta < 0 && start <= limit) {
            0usize
        } else {
            (((limit - start) as f64) / (delta as f64)).ceil().max(0.0) as usize
        };
        let mut out = Vec::with_capacity(n);
        let mut cur = start;
        for _ in 0..n {
            if (delta > 0 && cur >= limit) || (delta < 0 && cur <= limit) {
                break;
            }
            out.push(cur);
            cur += delta;
        }
        let len = out.len();
        return Ok(vec![HostVal::Int64 {
            data: out,
            shape: SmallShape::from_slice(&[len]),
        }]);
    }
    let start = start_v.to_f32_vec()[0];
    let limit = limit_v.to_f32_vec()[0];
    let delta = delta_v.to_f32_vec()[0];
    if delta == 0.0 || !delta.is_finite() {
        return Err(OnnxError::InvalidGraph("Range delta invalid".into()));
    }
    let n = (((limit - start) / delta).ceil().max(0.0)) as usize;
    let mut out = ws.pool.take_f32_overwrite(n);
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = start + (i as f32) * delta;
    }
    let len = out.len();
    Ok(vec![HostVal::Float {
        data: out,
        shape: SmallShape::from_slice(&[len]),
    }])
}

/// `NonZero(X)` returning `[rank, count]` `Int64` coordinate matrix.
pub(super) fn exec_nonzero(
    node: &CompiledNode,
    statics: &[Option<HostVal>],
    ws: &mut OnnxWorkspace,
) -> OnnxResult<Vec<HostVal>> {
    let x = get_input(node, 0, statics, &ws.slots)?;
    let shape = x.shape();
    let rank = shape.len();
    let total: usize = shape.iter().product();
    let mut coords: Vec<Vec<i64>> = vec![Vec::new(); rank];
    for linear in 0..total {
        if host_elem_to_bool(x, linear) {
            let mut rem = linear;
            for ax in (0..rank).rev() {
                coords[ax].push((rem % shape[ax]) as i64);
                rem /= shape[ax];
            }
        }
    }
    let count = coords.first().map_or(0, Vec::len);
    let mut data = Vec::with_capacity(rank * count);
    for c in coords {
        data.extend(c);
    }
    Ok(vec![HostVal::Int64 {
        data,
        shape: SmallShape::from_slice(&[rank, count]),
    }])
}

/// `ArgMax(data)` along `axis` (default `0`).
pub(super) fn exec_argmax(
    node: &CompiledNode,
    statics: &[Option<HostVal>],
    ws: &mut OnnxWorkspace,
) -> OnnxResult<Vec<HostVal>> {
    let x = get_input(node, 0, statics, &ws.slots)?;
    let shape = x.shape();
    let axis = normalize_axis(node.attr_int("axis").unwrap_or(0), shape.len())?;
    let keepdims = node.attr_int("keepdims").unwrap_or(1) != 0;
    let select_last = node.attr_int("select_last_index").unwrap_or(0) != 0;
    let outer: usize = shape[..axis].iter().product();
    let dim = shape[axis];
    let inner: usize = shape[axis + 1..].iter().product();

    let mut out_shape = SmallShape::from_slice(shape);
    if keepdims {
        out_shape[axis] = 1;
    } else {
        out_shape.remove(axis);
    }
    let vals = promote_f64(x);
    let mut out = Vec::with_capacity(outer * inner);
    for o in 0..outer {
        for i in 0..inner {
            let mut best_d = 0usize;
            let mut best_v = vals[o * dim * inner + i];
            for d in 1..dim {
                let v = vals[(o * dim + d) * inner + i];
                let better = if select_last { v >= best_v } else { v > best_v };
                if better {
                    best_v = v;
                    best_d = d;
                }
            }
            out.push(best_d as i64);
        }
    }
    Ok(vec![HostVal::Int64 {
        data: out,
        shape: out_shape,
    }])
}

/// `TopK(X, K)` returning `(values, indices)`.
pub(super) fn exec_topk(
    node: &CompiledNode,
    statics: &[Option<HostVal>],
    ws: &mut OnnxWorkspace,
) -> OnnxResult<Vec<HostVal>> {
    let x = get_input(node, 0, statics, &ws.slots)?;
    let k_val = get_input(node, 1, statics, &ws.slots)?;
    let k = k_val.to_i64_vec().first().copied().unwrap_or(0).max(0) as usize;
    let shape = x.shape();
    let axis = normalize_axis(node.attr_int("axis").unwrap_or(-1), shape.len())?;
    let largest = node.attr_int("largest").unwrap_or(1) != 0;
    let dim = shape[axis];
    if k > dim {
        return Err(OnnxError::InvalidGraph(format!(
            "TopK K={k} exceeds axis {axis} dim {dim}"
        )));
    }
    let outer: usize = shape[..axis].iter().product();
    let inner: usize = shape[axis + 1..].iter().product();
    let mut out_shape = SmallShape::from_slice(shape);
    out_shape[axis] = k;

    let src = x
        .as_f32_slice()
        .ok_or_else(|| OnnxError::InvalidGraph("TopK expects Float input".into()))?;
    let mut out_vals = ws.pool.take_f32_overwrite(outer * k * inner);
    let mut out_idx = vec![0i64; outer * k * inner];
    let mut pairs: Vec<(f32, usize)> = Vec::with_capacity(dim);
    for o in 0..outer {
        for i in 0..inner {
            pairs.clear();
            for d in 0..dim {
                pairs.push((src[(o * dim + d) * inner + i], d));
            }
            pairs.sort_by(|a, b| {
                let ord = if largest {
                    b.0.total_cmp(&a.0)
                } else {
                    a.0.total_cmp(&b.0)
                };
                if ord == Ordering::Equal {
                    a.1.cmp(&b.1)
                } else {
                    ord
                }
            });
            for (j, &(val, di)) in pairs.iter().take(k).enumerate() {
                let idx = (o * k + j) * inner + i;
                out_vals[idx] = val;
                out_idx[idx] = di as i64;
            }
        }
    }
    Ok(vec![
        HostVal::Float {
            data: out_vals,
            shape: out_shape.clone(),
        },
        HostVal::Int64 {
            data: out_idx,
            shape: out_shape,
        },
    ])
}

#[inline]
fn grid_unnorm(coord: f64, len: usize, align_corners: bool) -> f64 {
    if align_corners {
        ((coord + 1.0) * 0.5) * (len.saturating_sub(1) as f64)
    } else {
        ((coord + 1.0) * (len as f64) - 1.0) * 0.5
    }
}

#[inline]
fn grid_pad_coord(mut x: f64, len: usize, padding_mode: &str) -> f64 {
    let max_i = (len - 1) as f64;
    match padding_mode {
        "border" => x.clamp(0.0, max_i),
        "reflection" => {
            if len <= 1 {
                return 0.0;
            }
            let period = 2.0 * max_i;
            x = x.abs() % period;
            if x > max_i {
                period - x
            } else {
                x
            }
        }
        _ => x,
    }
}

#[inline]
fn sample_plane(plane: &[f32], h: usize, w: usize, iy: isize, ix: isize, pad: &str) -> f32 {
    if iy < 0 || ix < 0 || iy >= h as isize || ix >= w as isize {
        if pad == "zeros" {
            return 0.0;
        }
        let py = grid_pad_coord(iy as f64, h, pad).round_ties_even() as usize;
        let px = grid_pad_coord(ix as f64, w, pad).round_ties_even() as usize;
        return plane[py.min(h - 1) * w + px.min(w - 1)];
    }
    plane[(iy as usize) * w + (ix as usize)]
}

#[inline]
fn cubic_weights(t: f64, a: f64) -> [f64; 4] {
    let t0 = t + 1.0;
    let t1 = t;
    let t2 = 1.0 - t;
    let t3 = 2.0 - t;
    let w0 = ((a * t0 - 5.0 * a) * t0 + 8.0 * a) * t0 - 4.0 * a;
    let w1 = ((a + 2.0) * t1 - (a + 3.0)) * t1 * t1 + 1.0;
    let w2 = ((a + 2.0) * t2 - (a + 3.0)) * t2 * t2 + 1.0;
    let w3 = ((a * t3 - 5.0 * a) * t3 + 8.0 * a) * t3 - 4.0 * a;
    [w0, w1, w2, w3]
}

/// `GridSample(X, grid)` supporting `nearest`, `bilinear`, `bicubic` with exact ONNX coordinates.
pub(super) fn exec_grid_sample(
    node: &CompiledNode,
    statics: &[Option<HostVal>],
    ws: &mut OnnxWorkspace,
) -> OnnxResult<Vec<HostVal>> {
    let x_val = get_input(node, 0, statics, &ws.slots)?;
    let g_val = get_input(node, 1, statics, &ws.slots)?;
    let x = x_val
        .as_f32_slice()
        .ok_or_else(|| OnnxError::InvalidGraph("GridSample X must be Float".into()))?;
    let g = g_val
        .as_f32_slice()
        .ok_or_else(|| OnnxError::InvalidGraph("GridSample grid must be Float".into()))?;
    let xs = x_val.shape();
    let gs = g_val.shape();
    if xs.len() != 4 || gs.len() != 4 || gs[3] != 2 || xs[0] != gs[0] {
        return Err(OnnxError::InvalidGraph(format!(
            "GridSample invalid shapes X={xs:?}, grid={gs:?}"
        )));
    }
    let (n, c, h_in, w_in) = (xs[0], xs[1], xs[2], xs[3]);
    let (h_out, w_out) = (gs[1], gs[2]);
    let mode = node.attr_str("mode").unwrap_or("bilinear");
    let pad = node.attr_str("padding_mode").unwrap_or("zeros");
    let align_corners = node.attr_int("align_corners").unwrap_or(0) != 0;
    let mut out = ws.pool.take_f32_overwrite(n * c * h_out * w_out);
    let in_hw = h_in * w_in;
    let out_hw = h_out * w_out;

    for bi in 0..n {
        for oy in 0..h_out {
            for ox in 0..w_out {
                let g_off = ((bi * h_out + oy) * w_out + ox) * 2;
                let gx = grid_unnorm(f64::from(g[g_off]), w_in, align_corners);
                let gy = grid_unnorm(f64::from(g[g_off + 1]), h_in, align_corners);
                let px = if pad == "zeros" {
                    gx
                } else {
                    grid_pad_coord(gx, w_in, pad)
                };
                let py = if pad == "zeros" {
                    gy
                } else {
                    grid_pad_coord(gy, h_in, pad)
                };
                let out_pos = oy * w_out + ox;
                for ci in 0..c {
                    let plane = &x[(bi * c + ci) * in_hw..(bi * c + ci + 1) * in_hw];
                    let val = match mode {
                        "nearest" => {
                            let ix = px.round_ties_even() as isize;
                            let iy = py.round_ties_even() as isize;
                            sample_plane(plane, h_in, w_in, iy, ix, pad)
                        }
                        "bicubic" => {
                            let x0 = px.floor() as isize;
                            let y0 = py.floor() as isize;
                            let wx = cubic_weights(px - x0 as f64, -0.75);
                            let wy = cubic_weights(py - y0 as f64, -0.75);
                            let mut acc = 0.0_f64;
                            for (dy, &wyv) in wy.iter().enumerate() {
                                let iy = y0 - 1 + dy as isize;
                                let mut row = 0.0_f64;
                                for (dx, &wxv) in wx.iter().enumerate() {
                                    let ix = x0 - 1 + dx as isize;
                                    row += wxv
                                        * f64::from(sample_plane(plane, h_in, w_in, iy, ix, pad));
                                }
                                acc += wyv * row;
                            }
                            acc as f32
                        }
                        _ => {
                            let x0 = px.floor() as isize;
                            let y0 = py.floor() as isize;
                            let fx = (px - x0 as f64) as f32;
                            let fy = (py - y0 as f64) as f32;
                            let v00 = sample_plane(plane, h_in, w_in, y0, x0, pad);
                            let v01 = sample_plane(plane, h_in, w_in, y0, x0 + 1, pad);
                            let v10 = sample_plane(plane, h_in, w_in, y0 + 1, x0, pad);
                            let v11 = sample_plane(plane, h_in, w_in, y0 + 1, x0 + 1, pad);
                            let top = v00 * (1.0 - fx) + v01 * fx;
                            let bot = v10 * (1.0 - fx) + v11 * fx;
                            top * (1.0 - fy) + bot * fy
                        }
                    };
                    out[(bi * c + ci) * out_hw + out_pos] = val;
                }
            }
        }
    }
    Ok(vec![HostVal::Float {
        data: out,
        shape: SmallShape::from_slice(&[n, c, h_out, w_out]),
    }])
}

/// `Einsum` with fast batched-GEMM paths for `LightGlue` attention equations and a general
/// 1-/2-operand contraction fallback.
pub(super) fn exec_einsum(
    node: &CompiledNode,
    statics: &[Option<HostVal>],
    ws: &mut OnnxWorkspace,
    num_threads: usize,
) -> OnnxResult<Vec<HostVal>> {
    let eq_raw = node
        .attr_str("equation")
        .ok_or_else(|| OnnxError::InvalidGraph("Einsum missing equation attribute".into()))?;
    let eq: String = eq_raw.chars().filter(|c| !c.is_whitespace()).collect();
    let (lhs, rhs) = eq.split_once("->").ok_or_else(|| {
        OnnxError::InvalidGraph(format!("Einsum unsupported equation '{eq_raw}'"))
    })?;
    let terms: Vec<&str> = lhs.split(',').collect();

    if terms.len() == 2 {
        let a_val = get_input(node, 0, statics, &ws.slots)?;
        let b_val = get_input(node, 1, statics, &ws.slots)?;
        let a = a_val
            .as_f32_slice()
            .ok_or_else(|| OnnxError::InvalidGraph("Einsum A must be Float".into()))?;
        let b = b_val
            .as_f32_slice()
            .ok_or_else(|| OnnxError::InvalidGraph("Einsum B must be Float".into()))?;
        let sa = a_val.shape();
        let sb = b_val.shape();

        // Fast batched GEMM paths for LightGlue attention & descriptor similarity.
        match eq.as_str() {
            "bhid,bhjd->bhij" | "bmd,bnd->bmn" => {
                let (batches, m, k, n) = if sa.len() == 4 {
                    (sa[0] * sa[1], sa[2], sa[3], sb[2])
                } else {
                    (sa[0], sa[1], sa[2], sb[1])
                };
                let mut out_shape = SmallShape::from_slice(&sa[..sa.len() - 1]);
                out_shape.push(n);
                let mut dst = ws.pool.take_f32_overwrite(batches * m * n);
                let mut bt = vec![0.0_f32; k * n];
                for bi in 0..batches {
                    let a_off = bi * m * k;
                    let b_off = bi * n * k;
                    for ni in 0..n {
                        for ki in 0..k {
                            bt[ki * n + ni] = b[b_off + ni * k + ki];
                        }
                    }
                    let ap = pack_a_panels(&a[a_off..a_off + m * k], m, k);
                    gemm_f32_fused(
                        m,
                        k,
                        n,
                        &ap,
                        &bt,
                        None,
                        None,
                        &FusedActivation::None,
                        &mut dst[bi * m * n..(bi + 1) * m * n],
                        &mut ws.pool.packed_b,
                        num_threads,
                    );
                }
                return Ok(vec![HostVal::Float {
                    data: dst,
                    shape: out_shape,
                }]);
            }
            "bhij,bhjd->bhid" => {
                let batches = sa[0] * sa[1];
                let (m, k, n) = (sa[2], sa[3], sb[3]);
                let out_shape = SmallShape::from_slice(&[sa[0], sa[1], m, n]);
                let mut dst = ws.pool.take_f32_overwrite(batches * m * n);
                for bi in 0..batches {
                    let a_off = bi * m * k;
                    let b_off = bi * k * n;
                    let ap = pack_a_panels(&a[a_off..a_off + m * k], m, k);
                    gemm_f32_fused(
                        m,
                        k,
                        n,
                        &ap,
                        &b[b_off..b_off + k * n],
                        None,
                        None,
                        &FusedActivation::None,
                        &mut dst[bi * m * n..(bi + 1) * m * n],
                        &mut ws.pool.packed_b,
                        num_threads,
                    );
                }
                return Ok(vec![HostVal::Float {
                    data: dst,
                    shape: out_shape,
                }]);
            }
            "bhji,bhjd->bhid" => {
                let batches = sa[0] * sa[1];
                let (k, m, n) = (sa[2], sa[3], sb[3]);
                let out_shape = SmallShape::from_slice(&[sa[0], sa[1], m, n]);
                let mut dst = ws.pool.take_f32_overwrite(batches * m * n);
                let mut at = vec![0.0_f32; m * k];
                for bi in 0..batches {
                    let a_off = bi * k * m;
                    let b_off = bi * k * n;
                    for ki in 0..k {
                        for mi in 0..m {
                            at[mi * k + ki] = a[a_off + ki * m + mi];
                        }
                    }
                    let ap = pack_a_panels(&at, m, k);
                    gemm_f32_fused(
                        m,
                        k,
                        n,
                        &ap,
                        &b[b_off..b_off + k * n],
                        None,
                        None,
                        &FusedActivation::None,
                        &mut dst[bi * m * n..(bi + 1) * m * n],
                        &mut ws.pool.packed_b,
                        num_threads,
                    );
                }
                return Ok(vec![HostVal::Float {
                    data: dst,
                    shape: out_shape,
                }]);
            }
            _ => {}
        }

        // General 2-operand contraction fallback.
        let mut labels: Vec<char> = Vec::new();
        let mut dims: Vec<usize> = Vec::new();
        let mut register = |term: &str, shape: &[usize]| -> OnnxResult<Vec<usize>> {
            let cs: Vec<char> = term.chars().collect();
            if cs.len() != shape.len() {
                return Err(OnnxError::InvalidGraph(format!(
                    "Einsum term '{term}' len mismatch for {shape:?}"
                )));
            }
            let mut ids = Vec::with_capacity(cs.len());
            for (ch, &d) in cs.into_iter().zip(shape) {
                if let Some(pos) = labels.iter().position(|&c| c == ch) {
                    if dims[pos] != d {
                        return Err(OnnxError::InvalidGraph(format!(
                            "Einsum dim mismatch for label '{ch}'"
                        )));
                    }
                    ids.push(pos);
                } else {
                    ids.push(labels.len());
                    labels.push(ch);
                    dims.push(d);
                }
            }
            Ok(ids)
        };
        let ids_a = register(terms[0], sa)?;
        let ids_b = register(terms[1], sb)?;
        let out_ids: Vec<usize> =
            rhs.chars()
                .map(|ch| {
                    labels.iter().position(|&c| c == ch).ok_or_else(|| {
                        OnnxError::InvalidGraph(format!("Einsum unknown out '{ch}'"))
                    })
                })
                .collect::<OnnxResult<_>>()?;
        let sum_ids: Vec<usize> = (0..labels.len()).filter(|i| !out_ids.contains(i)).collect();
        let out_shape: SmallShape = out_ids.iter().map(|&i| dims[i]).collect();
        let out_total: usize = out_shape.iter().product::<usize>().max(1);
        let sum_total: usize = sum_ids.iter().map(|&i| dims[i]).product::<usize>().max(1);
        let st_a = row_major_strides(sa);
        let st_b = row_major_strides(sb);
        let mut dst = ws.pool.take_f32_overwrite(out_total);
        let mut idx_vals = vec![0usize; labels.len()];
        for (o_lin, slot) in dst.iter_mut().enumerate() {
            let mut rem = o_lin;
            for &lid in out_ids.iter().rev() {
                idx_vals[lid] = rem % dims[lid];
                rem /= dims[lid];
            }
            let mut acc = 0.0_f32;
            for s_lin in 0..sum_total {
                let mut srem = s_lin;
                for &lid in sum_ids.iter().rev() {
                    idx_vals[lid] = srem % dims[lid];
                    srem /= dims[lid];
                }
                let mut ia = 0usize;
                for (ax, &lid) in ids_a.iter().enumerate() {
                    ia += idx_vals[lid] * st_a[ax];
                }
                let mut ib = 0usize;
                for (ax, &lid) in ids_b.iter().enumerate() {
                    ib += idx_vals[lid] * st_b[ax];
                }
                acc += a[ia] * b[ib];
            }
            *slot = acc;
        }
        return Ok(vec![HostVal::Float {
            data: dst,
            shape: out_shape,
        }]);
    }

    Err(OnnxError::InvalidGraph(format!(
        "Einsum unsupported equation '{eq_raw}'"
    )))
}

/// Control-flow `If(cond)` executing compiled `then_branch` or `else_branch`.
pub(super) fn exec_if<B>(
    node: &CompiledNode,
    statics: &[Option<HostVal>],
    ws: &mut OnnxWorkspace,
    backend: &B,
    num_threads: usize,
) -> OnnxResult<Vec<HostVal>>
where
    B: BackendOps<f32> + Backend + Default,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    let cond = get_input(node, 0, statics, &ws.slots)?;
    let taken = host_elem_to_bool(cond, 0);
    let sub = node
        .if_branches
        .as_ref()
        .ok_or_else(|| OnnxError::InvalidGraph("If node missing compiled branches".into()))?;
    let branch = if taken {
        &sub.then_branch
    } else {
        &sub.else_branch
    };
    let mut sub_ws = OnnxWorkspace::new();
    sub_ws.prepare_slots(branch.graph.num_slots);
    for (&sub_in_slot, &parent_slot) in branch
        .graph
        .input_slots
        .iter()
        .zip(branch.capture_parent_slots.iter())
    {
        if let Some(val) = super::get_slot(statics, &ws.slots, parent_slot) {
            sub_ws.slots[sub_in_slot] = Some(val.clone());
        }
    }
    execute_graph_nodes(&branch.graph, &mut sub_ws, backend, num_threads)?;
    let mut outs = Vec::with_capacity(branch.graph.output_slots.len());
    for &slot in &branch.graph.output_slots {
        let val = sub_ws.slots[slot]
            .take()
            .or_else(|| branch.graph.static_slots[slot].clone())
            .ok_or_else(|| OnnxError::InvalidGraph("If branch missing output value".into()))?;
        outs.push(val);
    }
    Ok(outs)
}
