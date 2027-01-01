//! Compiled slot-based ONNX execution plan with constant folding, dead-code elimination,
//! `Conv+BatchNorm` folding, `Pad+Conv` fusion, `Conv[+Add][+Activation]` epilogue fusion,
//! pre-packed GEMM weight panels, and liveness-driven buffer recycling.

mod input;

use std::collections::HashMap;
use std::sync::Arc;

use consus_onnx::{AttributeValue, ElementType, TensorData};
use smallvec::SmallVec;

use super::kernels::{pack_a_panels, FusedActivation};
use super::{OnnxError, OnnxResult};

/// Compact tensor shape (stack-allocated up to rank 6, covering all NCHW/NHWC CV models).
pub(super) type SmallShape = SmallVec<[usize; 6]>;

/// Host-resident value used during graph compilation and slot-based execution.
#[derive(Clone)]
pub(super) enum HostVal {
    /// Immutable static `f32` weight/constant (zero-copy `Arc` slice).
    ConstFloat { data: Arc<[f32]>, shape: SmallShape },
    /// Mutable pooled `f32` activation buffer.
    Float { data: Vec<f32>, shape: SmallShape },
    /// `i64` integer tensor (shapes, axes, indices, pads).
    Int64 { data: Vec<i64>, shape: SmallShape },
    /// `f64` floating-point tensor.
    Float64 { data: Vec<f64>, shape: SmallShape },
}

impl HostVal {
    #[inline]
    pub(super) fn shape(&self) -> &[usize] {
        match self {
            Self::ConstFloat { shape, .. }
            | Self::Float { shape, .. }
            | Self::Int64 { shape, .. }
            | Self::Float64 { shape, .. } => shape.as_slice(),
        }
    }

    #[inline]
    pub(super) fn as_f32_slice(&self) -> Option<&[f32]> {
        match self {
            Self::ConstFloat { data, .. } => Some(data.as_ref()),
            Self::Float { data, .. } => Some(data.as_slice()),
            _ => None,
        }
    }

    pub(super) fn to_i64_vec(&self) -> Vec<i64> {
        match self {
            Self::Int64 { data, .. } => data.clone(),
            Self::ConstFloat { data, .. } => data.iter().map(|&x| x as i64).collect(),
            Self::Float { data, .. } => data.iter().map(|&x| x as i64).collect(),
            Self::Float64 { data, .. } => data.iter().map(|&x| x as i64).collect(),
        }
    }

    pub(super) fn to_f32_vec(&self) -> Vec<f32> {
        match self {
            Self::ConstFloat { data, .. } => data.to_vec(),
            Self::Float { data, .. } => data.clone(),
            Self::Int64 { data, .. } => data.iter().map(|&x| x as f32).collect(),
            Self::Float64 { data, .. } => data.iter().map(|&x| x as f32).collect(),
        }
    }

    pub(super) fn with_shape(&self, new_shape: SmallShape) -> Self {
        match self {
            Self::ConstFloat { data, .. } => Self::ConstFloat {
                data: Arc::clone(data),
                shape: new_shape,
            },
            Self::Float { data, .. } => Self::Float {
                data: data.clone(),
                shape: new_shape,
            },
            Self::Int64 { data, .. } => Self::Int64 {
                data: data.clone(),
                shape: new_shape,
            },
            Self::Float64 { data, .. } => Self::Float64 {
                data: data.clone(),
                shape: new_shape,
            },
        }
    }
}

/// Reusable activation and scratch buffer pool disjoint from slot storage.
#[derive(Default)]
pub(super) struct BufferPool {
    free_f32: Vec<Vec<f32>>,
    pub(super) im2col: Vec<f32>,
    pub(super) packed_b: Vec<f32>,
}

impl BufferPool {
    /// Borrow a pooled `Vec<f32>` resized to `len` (filled with `fill` when growing/reused).
    pub(super) fn take_f32_filled(&mut self, len: usize, fill: f32) -> Vec<f32> {
        let mut buf = self.take_f32_raw(len);
        buf.clear();
        buf.resize(len, fill);
        buf
    }

    /// Borrow a pooled `Vec<f32>` of length `len` whose contents the caller will completely overwrite.
    pub(super) fn take_f32_overwrite(&mut self, len: usize) -> Vec<f32> {
        let mut buf = self.take_f32_raw(len);
        if buf.len() < len {
            buf.resize(len, 0.0);
        } else {
            buf.truncate(len);
        }
        buf
    }

    fn take_f32_raw(&mut self, len: usize) -> Vec<f32> {
        if let Some(index) = self.best_fit(len) {
            self.free_f32.swap_remove(index)
        } else {
            Vec::with_capacity(len)
        }
    }

    fn best_fit(&self, len: usize) -> Option<usize> {
        let cap_max = len.saturating_mul(4).max(4096);
        let mut best_idx: Option<usize> = None;
        let mut best_cap = usize::MAX;
        for (i, b) in self.free_f32.iter().enumerate() {
            let cap = b.capacity();
            if cap >= len && cap <= cap_max && cap < best_cap {
                best_cap = cap;
                best_idx = Some(i);
            }
        }
        best_idx
    }

    /// Return a dead activation buffer to the pool for reuse by subsequent layers.
    pub(super) fn recycle(&mut self, val: HostVal) {
        if let HostVal::Float { data, .. } = val {
            if self.free_f32.len() < 24 && data.capacity() > 0 {
                self.free_f32.push(data);
            }
        }
    }
}

/// Reusable scratch and activation buffers for repeated ONNX inference.
/// Contiguous float inputs are copied into available pool storage. Strided
/// inputs transfer ownership of their materialized logical values.
#[derive(Default)]
pub struct OnnxWorkspace {
    pub(super) pool: BufferPool,
    pub(super) slots: Vec<Option<HostVal>>,
    // Only owned input reads bypass pool checkout. Track their live slots.
    materialized: SmallVec<[usize; 4]>,
}

impl OnnxWorkspace {
    /// Create an empty reusable ONNX execution workspace.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Prepare slot storage for a graph with `num_slots` entries.
    pub(super) fn prepare_slots(&mut self, num_slots: usize) {
        for slot in 0..self.slots.len() {
            if let Some(val) = self.slots[slot].take() {
                self.recycle_slot(slot, val);
            }
        }
        self.materialized.clear();
        if self.slots.len() < num_slots {
            self.slots.resize_with(num_slots, || None);
        }
    }
}

#[derive(Clone)]
pub(super) struct RawSubgraph {
    pub(super) output_names: Vec<String>,
    pub(super) statics: HashMap<String, HostVal>,
    pub(super) nodes: Vec<RawNode>,
}

#[derive(Clone)]
pub(super) enum OwnedAttr {
    Float(f32),
    Int(i64),
    String(String),
    Tensor(HostVal),
    Graph(Arc<RawSubgraph>),
    Floats(Vec<f32>),
    Ints(Vec<i64>),
    Unknown,
}

#[derive(Clone)]
pub(super) struct CompiledBranch {
    pub(super) graph: CompiledGraph,
    pub(super) capture_parent_slots: Vec<usize>,
}

#[derive(Clone)]
pub(super) struct CompiledIfBranches {
    pub(super) then_branch: CompiledBranch,
    pub(super) else_branch: CompiledBranch,
}

#[derive(Clone)]
pub(super) struct RawNode {
    pub(super) name: String,
    pub(super) op: String,
    pub(super) inputs: Vec<String>,
    pub(super) outputs: Vec<String>,
    pub(super) attrs: HashMap<String, OwnedAttr>,
}

impl RawNode {
    pub(super) fn attr_int(&self, key: &str) -> Option<i64> {
        match self.attrs.get(key) {
            Some(OwnedAttr::Int(v)) => Some(*v),
            _ => None,
        }
    }

    pub(super) fn attr_float(&self, key: &str) -> Option<f32> {
        match self.attrs.get(key) {
            Some(OwnedAttr::Float(v)) => Some(*v),
            _ => None,
        }
    }

    pub(super) fn attr_str(&self, key: &str) -> Option<&str> {
        match self.attrs.get(key) {
            Some(OwnedAttr::String(s)) => Some(s.as_str()),
            _ => None,
        }
    }

    pub(super) fn attr_ints(&self, key: &str) -> Option<&[i64]> {
        match self.attrs.get(key) {
            Some(OwnedAttr::Ints(v)) => Some(v.as_slice()),
            _ => None,
        }
    }
}

/// Pre-decoded static 4-D convolution weight buffer and its NCHW shape.
pub(super) type StaticConvWeight = (Arc<[f32]>, [usize; 4]);

/// Precomputed metadata and fused epilogue for a `Conv` node.
#[derive(Clone)]
pub(super) struct ConvPlan {
    pub(super) group: usize,
    pub(super) sh: usize,
    pub(super) sw: usize,
    pub(super) dh: usize,
    pub(super) dw: usize,
    pub(super) auto_pad: String,
    pub(super) explicit_pads: [i64; 4],
    pub(super) has_explicit_pads: bool,
    pub(super) extra_pads: [usize; 4],
    pub(super) static_w: Option<StaticConvWeight>,
    pub(super) packed_w: Option<Arc<[f32]>>,
    pub(super) static_bias: Option<Arc<[f32]>>,
    pub(super) residual_slot: Option<usize>,
    pub(super) act: FusedActivation,
}

/// Compiled node referencing integer tensor slots.
#[derive(Clone)]
pub(super) struct CompiledNode {
    pub(super) name: String,
    pub(super) op: String,
    pub(super) inputs: Vec<Option<usize>>,
    pub(super) outputs: Vec<Option<usize>>,
    pub(super) attrs: HashMap<String, OwnedAttr>,
    pub(super) conv: Option<ConvPlan>,
    pub(super) if_branches: Option<Box<CompiledIfBranches>>,
}

impl CompiledNode {
    pub(super) fn attr_int(&self, key: &str) -> Option<i64> {
        match self.attrs.get(key) {
            Some(OwnedAttr::Int(v)) => Some(*v),
            _ => None,
        }
    }

    pub(super) fn attr_float(&self, key: &str) -> Option<f32> {
        match self.attrs.get(key) {
            Some(OwnedAttr::Float(v)) => Some(*v),
            _ => None,
        }
    }

    pub(super) fn attr_str(&self, key: &str) -> Option<&str> {
        match self.attrs.get(key) {
            Some(OwnedAttr::String(s)) => Some(s.as_str()),
            _ => None,
        }
    }

    pub(super) fn attr_ints(&self, key: &str) -> Option<&[i64]> {
        match self.attrs.get(key) {
            Some(OwnedAttr::Ints(v)) => Some(v.as_slice()),
            _ => None,
        }
    }
}

/// Compiled, fused, slot-indexed ONNX execution graph.
#[derive(Clone)]
pub(super) struct CompiledGraph {
    pub(super) input_names: Vec<String>,
    pub(super) input_slots: Vec<usize>,
    pub(super) output_names: Vec<String>,
    pub(super) output_slots: Vec<usize>,
    pub(super) num_slots: usize,
    pub(super) static_slots: Vec<Option<HostVal>>,
    pub(super) nodes: Vec<CompiledNode>,
    pub(super) release_after: Vec<Vec<usize>>,
}

pub(super) fn decode_host_tensor(td: &TensorData<'_>) -> OnnxResult<HostVal> {
    let shape: SmallShape = td
        .dimensions
        .iter()
        .map(|&d| {
            usize::try_from(d)
                .map_err(|_| OnnxError::InvalidGraph(format!("dimension overflow: {d}")))
        })
        .collect::<OnnxResult<_>>()?;
    let expected: usize = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| OnnxError::InvalidGraph("tensor element count overflow".into()))?;

    match td.element_type {
        ElementType::Float => {
            let data = td.to_f32_vec().ok_or_else(|| {
                OnnxError::InvalidGraph(format!("malformed Float tensor '{}'", td.name))
            })?;
            if data.len() != expected {
                return Err(OnnxError::InvalidGraph(format!(
                    "Float tensor '{}' length {} != expected {}",
                    td.name,
                    data.len(),
                    expected
                )));
            }
            let tensor_shape = if shape.is_empty() {
                SmallVec::from_slice(&[1])
            } else {
                shape
            };
            Ok(HostVal::ConstFloat {
                data: Arc::from(data),
                shape: tensor_shape,
            })
        }
        ElementType::Int64 | ElementType::Int32 => {
            let data = td.to_i64_vec().ok_or_else(|| {
                OnnxError::InvalidGraph(format!("malformed Int tensor '{}'", td.name))
            })?;
            if data.len() != expected {
                return Err(OnnxError::InvalidGraph(format!(
                    "Int tensor '{}' length {} != expected {}",
                    td.name,
                    data.len(),
                    expected
                )));
            }
            Ok(HostVal::Int64 { data, shape })
        }
        ElementType::Double => {
            let data = td.to_f64_vec().ok_or_else(|| {
                OnnxError::InvalidGraph(format!("malformed Double tensor '{}'", td.name))
            })?;
            if data.len() != expected {
                return Err(OnnxError::InvalidGraph(format!(
                    "Double tensor '{}' length {} != expected {}",
                    td.name,
                    data.len(),
                    expected
                )));
            }
            Ok(HostVal::Float64 { data, shape })
        }
        ElementType::Uint8 => {
            let data: Vec<i64> = if !td.raw_data.is_empty() {
                td.raw_data.iter().map(|&b| i64::from(b)).collect()
            } else {
                td.int32_data.iter().map(|&v| i64::from(v)).collect()
            };
            if data.len() != expected {
                return Err(OnnxError::InvalidGraph(format!(
                    "Uint8 tensor '{}' length {} != expected {}",
                    td.name,
                    data.len(),
                    expected
                )));
            }
            Ok(HostVal::Int64 { data, shape })
        }
        ElementType::Bool => {
            let data: Vec<i64> = if !td.raw_data.is_empty() {
                td.raw_data.iter().map(|&b| i64::from(b != 0)).collect()
            } else {
                td.int32_data.iter().map(|&v| i64::from(v != 0)).collect()
            };
            if data.len() != expected {
                return Err(OnnxError::InvalidGraph(format!(
                    "Bool tensor '{}' length {} != expected {}",
                    td.name,
                    data.len(),
                    expected
                )));
            }
            Ok(HostVal::Int64 { data, shape })
        }
        other => Err(OnnxError::InvalidGraph(format!(
            "unsupported tensor element type {other:?} for '{}'",
            td.name
        ))),
    }
}

pub(super) fn convert_attrs(
    attrs: &[consus_onnx::Attribute<'_>],
) -> OnnxResult<HashMap<String, OwnedAttr>> {
    let mut map = HashMap::with_capacity(attrs.len());
    for attr in attrs {
        let owned = match &attr.value {
            AttributeValue::Float(v) => OwnedAttr::Float(*v),
            AttributeValue::Int(v) => OwnedAttr::Int(*v),
            AttributeValue::Bytes(b) => OwnedAttr::String(String::from_utf8_lossy(b).into_owned()),
            AttributeValue::Tensor(t) => OwnedAttr::Tensor(decode_host_tensor(t)?),
            AttributeValue::Graph(g) => {
                let mut statics = HashMap::with_capacity(g.initializers.len());
                for init in &g.initializers {
                    statics.insert(init.name.to_owned(), decode_host_tensor(init)?);
                }
                let mut nodes = Vec::with_capacity(g.nodes.len());
                for n in &g.nodes {
                    nodes.push(RawNode {
                        name: n.name.to_owned(),
                        op: n.operation.to_owned(),
                        inputs: n.inputs.iter().map(|&s| s.to_owned()).collect(),
                        outputs: n.outputs.iter().map(|&s| s.to_owned()).collect(),
                        attrs: convert_attrs(&n.attributes)?,
                    });
                }
                let output_names = g.outputs.iter().map(|v| v.name.to_owned()).collect();
                OwnedAttr::Graph(Arc::new(RawSubgraph {
                    output_names,
                    statics,
                    nodes,
                }))
            }
            AttributeValue::Floats(v) => OwnedAttr::Floats(v.clone()),
            AttributeValue::Ints(v) => OwnedAttr::Ints(v.clone()),
            _ => OwnedAttr::Unknown,
        };
        map.insert(attr.name.to_owned(), owned);
    }
    Ok(map)
}

fn try_fold_static_node(node: &RawNode, statics: &HashMap<String, HostVal>) -> Option<HostVal> {
    if node.outputs.len() != 1 || node.outputs[0].is_empty() {
        return None;
    }
    match node.op.as_str() {
        "Constant" => {
            if let Some(OwnedAttr::Tensor(v)) = node.attrs.get("value") {
                return Some(v.clone());
            }
            if let Some(OwnedAttr::Float(f)) = node.attrs.get("value_float") {
                return Some(HostVal::ConstFloat {
                    data: Arc::from([*f]),
                    shape: SmallVec::from_slice(&[1]),
                });
            }
            if let Some(OwnedAttr::Int(i)) = node.attrs.get("value_int") {
                return Some(HostVal::Int64 {
                    data: vec![*i],
                    shape: SmallVec::new(),
                });
            }
            if let Some(OwnedAttr::Floats(fs)) = node.attrs.get("value_floats") {
                return Some(HostVal::ConstFloat {
                    data: Arc::from(fs.as_slice()),
                    shape: SmallVec::from_slice(&[fs.len()]),
                });
            }
            if let Some(OwnedAttr::Ints(is)) = node.attrs.get("value_ints") {
                return Some(HostVal::Int64 {
                    data: is.clone(),
                    shape: SmallVec::from_slice(&[is.len()]),
                });
            }
            None
        }
        "Identity" => statics.get(node.inputs.first()?).cloned(),
        "Shape" => {
            let x = statics.get(node.inputs.first()?)?;
            let data: Vec<i64> = x.shape().iter().map(|&d| d as i64).collect();
            let len = data.len();
            Some(HostVal::Int64 {
                data,
                shape: SmallVec::from_slice(&[len]),
            })
        }
        "ConstantOfShape" => {
            let sh_val = statics.get(node.inputs.first()?)?;
            let sh_i64 = sh_val.to_i64_vec();
            let mut shape = SmallShape::with_capacity(sh_i64.len());
            for d in sh_i64 {
                shape.push(usize::try_from(d).ok()?);
            }
            let n = shape.iter().try_fold(1usize, |a, &b| a.checked_mul(b))?;
            if n > 1_000_000 {
                return None;
            }
            match node.attrs.get("value") {
                Some(OwnedAttr::Tensor(HostVal::Int64 { data, .. })) => {
                    let fill = data.first().copied().unwrap_or(0);
                    Some(HostVal::Int64 {
                        data: vec![fill; n],
                        shape,
                    })
                }
                Some(OwnedAttr::Tensor(
                    v @ (HostVal::ConstFloat { .. } | HostVal::Float { .. }),
                )) => {
                    let fill = v.as_f32_slice()?.first().copied().unwrap_or(0.0);
                    let out_shape = if shape.is_empty() {
                        SmallVec::from_slice(&[1])
                    } else {
                        shape
                    };
                    Some(HostVal::ConstFloat {
                        data: Arc::from(vec![fill; n.max(1)]),
                        shape: out_shape,
                    })
                }
                Some(OwnedAttr::Tensor(HostVal::Float64 { data, .. })) => {
                    let fill = data.first().copied().unwrap_or(0.0);
                    Some(HostVal::Float64 {
                        data: vec![fill; n],
                        shape,
                    })
                }
                None => {
                    let out_shape = if shape.is_empty() {
                        SmallVec::from_slice(&[1])
                    } else {
                        shape
                    };
                    Some(HostVal::ConstFloat {
                        data: Arc::from(vec![0.0_f32; n.max(1)]),
                        shape: out_shape,
                    })
                }
                _ => None,
            }
        }
        "Cast" => {
            let x = statics.get(node.inputs.first()?)?;
            let to = ElementType::from(node.attr_int("to")? as i32);
            let shape: SmallShape = SmallVec::from_slice(x.shape());
            match to {
                ElementType::Float => {
                    let t_shape = if shape.is_empty() {
                        SmallVec::from_slice(&[1])
                    } else {
                        shape
                    };
                    Some(HostVal::ConstFloat {
                        data: Arc::from(x.to_f32_vec()),
                        shape: t_shape,
                    })
                }
                ElementType::Int64
                | ElementType::Int32
                | ElementType::Uint8
                | ElementType::Bool => Some(HostVal::Int64 {
                    data: x.to_i64_vec(),
                    shape,
                }),
                ElementType::Double => Some(HostVal::Float64 {
                    data: x.to_f32_vec().into_iter().map(f64::from).collect(),
                    shape,
                }),
                _ => None,
            }
        }
        "Reshape" => {
            let x = statics.get(node.inputs.first()?)?;
            let spec = statics.get(node.inputs.get(1)?)?.to_i64_vec();
            let allowzero = node.attr_int("allowzero").unwrap_or(0) != 0;
            let new_shape = super::resolve_reshape_dims(x.shape(), &spec, allowzero).ok()?;
            let target = if new_shape.is_empty() && x.as_f32_slice().is_some() {
                SmallVec::from_slice(&[1])
            } else {
                SmallVec::from_vec(new_shape)
            };
            Some(x.with_shape(target))
        }
        "Concat" => {
            let axis_raw = node.attr_int("axis")?;
            let first = statics.get(node.inputs.first()?)?;
            let axis = super::normalize_axis(axis_raw, first.shape().len()).ok()?;
            if let HostVal::Int64 { .. } = first {
                let mut vals = Vec::with_capacity(node.inputs.len());
                let mut out_shape = SmallVec::<[usize; 6]>::from_slice(first.shape());
                out_shape[axis] = 0;
                for name in &node.inputs {
                    let HostVal::Int64 { data, shape } = statics.get(name)? else {
                        return None;
                    };
                    if shape.len() != out_shape.len()
                        || shape
                            .iter()
                            .enumerate()
                            .any(|(d, &dim)| d != axis && dim != out_shape[d])
                    {
                        return None;
                    }
                    out_shape[axis] += shape[axis];
                    vals.push((data.as_slice(), shape.as_slice()));
                }
                let outer: usize = out_shape[..axis].iter().product();
                let inner: usize = out_shape[axis + 1..].iter().product();
                let mut out = Vec::with_capacity(out_shape.iter().product());
                for o in 0..outer {
                    for &(data, shape) in &vals {
                        let chunk = shape[axis] * inner;
                        let start = o * chunk;
                        out.extend_from_slice(&data[start..start + chunk]);
                    }
                }
                return Some(HostVal::Int64 {
                    data: out,
                    shape: out_shape,
                });
            }
            None
        }
        "Slice" => {
            let HostVal::Int64 { data, shape } = statics.get(node.inputs.first()?)? else {
                return None;
            };
            let rank = shape.len();
            let (starts, ends, axes, steps) = if node.inputs.len() >= 3 {
                let starts = statics.get(node.inputs.get(1)?)?.to_i64_vec();
                let ends = statics.get(node.inputs.get(2)?)?.to_i64_vec();
                let axes = match node.inputs.get(3).filter(|s| !s.is_empty()) {
                    Some(a) => statics.get(a)?.to_i64_vec(),
                    None => (0..starts.len() as i64).collect(),
                };
                let steps = match node.inputs.get(4).filter(|s| !s.is_empty()) {
                    Some(s) => statics.get(s)?.to_i64_vec(),
                    None => vec![1i64; starts.len()],
                };
                (starts, ends, axes, steps)
            } else {
                return None;
            };
            if ends.len() != starts.len()
                || axes.len() != starts.len()
                || steps.len() != starts.len()
            {
                return None;
            }
            let mut per_axis: Vec<(isize, isize, isize)> =
                shape.iter().map(|&d| (0, d as isize, 1)).collect();
            for i in 0..starts.len() {
                let ax = super::normalize_axis(axes[i], rank).ok()?;
                let st = steps[i];
                if st == 0 {
                    return None;
                }
                let s = super::clamp_slice_bound(starts[i], shape[ax], st);
                let e = super::clamp_slice_bound(ends[i], shape[ax], st);
                per_axis[ax] = (s, e, st as isize);
            }
            let out_shape: SmallShape = per_axis
                .iter()
                .map(|&(s, e, st)| {
                    if st > 0 {
                        if e <= s {
                            0
                        } else {
                            ((e - s - 1) / st + 1) as usize
                        }
                    } else if e >= s {
                        0
                    } else {
                        ((s - e - 1) / (-st) + 1) as usize
                    }
                })
                .collect();
            let mut in_strides = vec![1usize; rank];
            for i in (0..rank.saturating_sub(1)).rev() {
                in_strides[i] = in_strides[i + 1] * shape[i + 1];
            }
            let total: usize = out_shape.iter().product();
            let mut dst = Vec::with_capacity(total);
            for linear in 0..total {
                let mut rem = linear;
                let mut src_idx = 0usize;
                for ax in (0..rank).rev() {
                    let coord = rem % out_shape[ax];
                    rem /= out_shape[ax];
                    let (s, _, st) = per_axis[ax];
                    let in_coord = (s + (coord as isize) * st) as usize;
                    src_idx += in_coord * in_strides[ax];
                }
                dst.push(data[src_idx]);
            }
            Some(HostVal::Int64 {
                data: dst,
                shape: out_shape,
            })
        }
        "Transpose" => {
            let HostVal::Int64 { data, shape } = statics.get(node.inputs.first()?)? else {
                return None;
            };
            let rank = shape.len();
            let perm: Vec<usize> = if let Some(p) = node.attr_ints("perm") {
                if p.len() != rank {
                    return None;
                }
                p.iter()
                    .map(|&v| usize::try_from(v).ok())
                    .collect::<Option<_>>()?
            } else {
                (0..rank).rev().collect()
            };
            let out_shape: SmallShape = perm.iter().map(|&a| shape[a]).collect();
            let mut in_strides = vec![1usize; rank];
            for i in (0..rank.saturating_sub(1)).rev() {
                in_strides[i] = in_strides[i + 1] * shape[i + 1];
            }
            let total: usize = out_shape.iter().product();
            let mut out = vec![0i64; total];
            for (linear, slot) in out.iter_mut().enumerate() {
                let mut rem = linear;
                let mut src_idx = 0usize;
                for out_axis in (0..rank).rev() {
                    let coord = rem % out_shape[out_axis];
                    rem /= out_shape[out_axis];
                    src_idx += coord * in_strides[perm[out_axis]];
                }
                *slot = data[src_idx];
            }
            Some(HostVal::Int64 {
                data: out,
                shape: out_shape,
            })
        }
        "Unsqueeze" => {
            let x = statics.get(node.inputs.first()?)?;
            let axes = if let Some(ax_name) = node.inputs.get(1).filter(|s| !s.is_empty()) {
                statics.get(ax_name)?.to_i64_vec()
            } else {
                node.attr_ints("axes")?.to_vec()
            };
            let out_rank = x.shape().len() + axes.len();
            let mut norm_axes = Vec::with_capacity(axes.len());
            for a in axes {
                norm_axes.push(super::normalize_axis(a, out_rank).ok()?);
            }
            norm_axes.sort_unstable();
            if norm_axes.windows(2).any(|w| w[0] == w[1]) {
                return None;
            }
            let mut new_shape = SmallShape::from_slice(x.shape());
            for ax in norm_axes {
                new_shape.insert(ax, 1);
            }
            Some(x.with_shape(new_shape))
        }
        "Squeeze" => {
            let x = statics.get(node.inputs.first()?)?;
            let shape = x.shape();
            let axes_opt = if let Some(ax_name) = node.inputs.get(1).filter(|s| !s.is_empty()) {
                Some(statics.get(ax_name)?.to_i64_vec())
            } else {
                node.attr_ints("axes").map(<[i64]>::to_vec)
            };
            let new_shape: SmallShape = if let Some(axes) = axes_opt {
                let mut drop_set = vec![false; shape.len()];
                for a in axes {
                    let ax = super::normalize_axis(a, shape.len()).ok()?;
                    if shape[ax] != 1 {
                        return None;
                    }
                    drop_set[ax] = true;
                }
                shape
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &d)| (!drop_set[i]).then_some(d))
                    .collect()
            } else {
                shape.iter().copied().filter(|&d| d != 1).collect()
            };
            let target = if new_shape.is_empty() && x.as_f32_slice().is_some() {
                SmallVec::from_slice(&[1])
            } else {
                new_shape
            };
            Some(x.with_shape(target))
        }
        "Gather" => {
            let HostVal::Int64 { data, shape } = statics.get(node.inputs.first()?)? else {
                return None;
            };
            let idx_val = statics.get(node.inputs.get(1)?)?;
            let axis =
                super::normalize_axis(node.attr_int("axis").unwrap_or(0), shape.len()).ok()?;
            let dim = shape[axis] as i64;
            let indices = idx_val.to_i64_vec();
            let mut out_shape = SmallShape::new();
            out_shape.extend_from_slice(&shape[..axis]);
            out_shape.extend_from_slice(idx_val.shape());
            out_shape.extend_from_slice(&shape[axis + 1..]);
            let outer: usize = shape[..axis].iter().product();
            let inner: usize = shape[axis + 1..].iter().product();
            let mut out = Vec::with_capacity(outer * indices.len() * inner);
            for o in 0..outer {
                for &raw in &indices {
                    let j = if raw < 0 { raw + dim } else { raw };
                    if j < 0 || j >= dim {
                        return None;
                    }
                    let base = (o * shape[axis] + j as usize) * inner;
                    out.extend_from_slice(&data[base..base + inner]);
                }
            }
            Some(HostVal::Int64 {
                data: out,
                shape: out_shape,
            })
        }
        _ => None,
    }
}

fn collect_free_vars(sub: &RawSubgraph) -> Vec<String> {
    let mut defined: std::collections::HashSet<&str> =
        sub.statics.keys().map(String::as_str).collect();
    let mut free: Vec<String> = Vec::new();
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    for n in &sub.nodes {
        for inp in &n.inputs {
            if !inp.is_empty() && !defined.contains(inp.as_str()) && seen.insert(inp.clone()) {
                free.push(inp.clone());
            }
        }
        for out in &n.outputs {
            if !out.is_empty() {
                defined.insert(out.as_str());
            }
        }
    }
    for out in &sub.output_names {
        if !out.is_empty() && !defined.contains(out.as_str()) && seen.insert(out.clone()) {
            free.push(out.clone());
        }
    }
    free
}

fn count_consumers(nodes: &[RawNode], output_names: &[String]) -> HashMap<String, usize> {
    let mut counts: HashMap<String, usize> = HashMap::new();
    for out in output_names {
        *counts.entry(out.clone()).or_insert(0) += 1;
    }
    for n in nodes {
        for inp in &n.inputs {
            if !inp.is_empty() {
                *counts.entry(inp.clone()).or_insert(0) += 1;
            }
        }
        if n.op == "If" {
            for attr_key in ["then_branch", "else_branch"] {
                if let Some(OwnedAttr::Graph(sub)) = n.attrs.get(attr_key) {
                    for fv in collect_free_vars(sub) {
                        *counts.entry(fv).or_insert(0) += 1;
                    }
                }
            }
        }
    }
    counts
}

/// Compile raw ONNX nodes and initializers into a fused, slot-indexed execution plan.
pub(super) fn compile_graph(
    input_names: Vec<String>,
    output_names: Vec<String>,
    mut statics: HashMap<String, HostVal>,
    raw_nodes: Vec<RawNode>,
) -> OnnxResult<CompiledGraph> {
    // Pass 1: static constant folding (leaves declared graph outputs untouched if needed).
    let output_set: std::collections::HashSet<&str> =
        output_names.iter().map(String::as_str).collect();
    let mut nodes: Vec<RawNode> = Vec::with_capacity(raw_nodes.len());
    for n in raw_nodes {
        let is_graph_out = n.outputs.iter().any(|o| output_set.contains(o.as_str()));
        if !is_graph_out {
            if let Some(folded) = try_fold_static_node(&n, &statics) {
                statics.insert(n.outputs[0].clone(), folded);
                continue;
            }
        }
        nodes.push(n);
    }

    // Pass 2: alias `Identity` nodes on live values (when output isn't a declared graph output).
    let mut aliases: HashMap<String, String> = HashMap::new();
    let mut after_id = Vec::with_capacity(nodes.len());
    for mut n in nodes {
        for inp in &mut n.inputs {
            if let Some(target) = aliases.get(inp.as_str()) {
                *inp = target.clone();
            }
        }
        if n.op == "Identity"
            && n.inputs.len() == 1
            && n.outputs.len() == 1
            && !n.inputs[0].is_empty()
            && !output_set.contains(n.outputs[0].as_str())
        {
            aliases.insert(n.outputs[0].clone(), n.inputs[0].clone());
            continue;
        }
        after_id.push(n);
    }
    nodes = after_id;

    // Pass 3: fold `Pad(constant=0, spatial-only) -> Conv(auto_pad=NOTSET)` and
    // `Conv -> BatchNormalization` (static params), then fuse `Conv [+ Add] [+ Relu|PRelu|Clip]`.
    let consumers = count_consumers(&nodes, &output_names);
    let mut drop_node = vec![false; nodes.len()];
    let mut conv_extra_pads: Vec<[usize; 4]> = vec![[0; 4]; nodes.len()];
    let mut conv_static_w: Vec<Option<StaticConvWeight>> = vec![None; nodes.len()];
    let mut conv_static_b: Vec<Option<Arc<[f32]>>> = vec![None; nodes.len()];
    let mut conv_residual_name: Vec<Option<String>> = vec![None; nodes.len()];
    let mut conv_act: Vec<FusedActivation> = vec![FusedActivation::None; nodes.len()];

    // Map tensor name -> (defining node index, output index == 0 check).
    let mut producer: HashMap<String, usize> = HashMap::new();
    for (idx, n) in nodes.iter().enumerate() {
        for out in &n.outputs {
            if !out.is_empty() {
                producer.insert(out.clone(), idx);
            }
        }
    }

    // 3a: Pad -> Conv fusion
    for i in 0..nodes.len() {
        if nodes[i].op != "Conv" || drop_node[i] {
            continue;
        }
        let auto_pad = nodes[i].attr_str("auto_pad").unwrap_or("NOTSET");
        if auto_pad != "NOTSET" {
            continue;
        }
        let x_name = match nodes[i].inputs.first() {
            Some(s) if !s.is_empty() => s.clone(),
            _ => continue,
        };
        let Some(&pad_idx) = producer.get(&x_name) else {
            continue;
        };
        if drop_node[pad_idx] || nodes[pad_idx].op != "Pad" || pad_idx >= i {
            continue;
        }
        if consumers.get(&x_name).copied().unwrap_or(0) != 1 || output_set.contains(x_name.as_str())
        {
            continue;
        }
        let mode = nodes[pad_idx].attr_str("mode").unwrap_or("constant");
        if mode != "constant" {
            continue;
        }
        let fill = if let Some(cv) = nodes[pad_idx].inputs.get(2).filter(|s| !s.is_empty()) {
            match statics.get(cv).and_then(HostVal::as_f32_slice) {
                Some(s) if s.first().copied().unwrap_or(0.0) == 0.0 => 0.0,
                _ => continue,
            }
        } else {
            nodes[pad_idx].attr_float("value").unwrap_or(0.0)
        };
        if fill != 0.0 {
            continue;
        }
        let pads_i64 = if let Some(pname) = nodes[pad_idx].inputs.get(1).filter(|s| !s.is_empty()) {
            match statics.get(pname) {
                Some(v) => v.to_i64_vec(),
                None => continue,
            }
        } else if let Some(p) = nodes[pad_idx].attr_ints("pads") {
            p.to_vec()
        } else {
            continue;
        };
        if pads_i64.len() != 8 {
            continue;
        }
        // Only fuse spatial-only non-negative padding (N and C pads must be 0).
        if pads_i64[0] != 0 || pads_i64[1] != 0 || pads_i64[4] != 0 || pads_i64[5] != 0 {
            continue;
        }
        if pads_i64[2] < 0 || pads_i64[3] < 0 || pads_i64[6] < 0 || pads_i64[7] < 0 {
            continue;
        }
        let pad_src = match nodes[pad_idx].inputs.first() {
            Some(s) if !s.is_empty() => s.clone(),
            _ => continue,
        };
        conv_extra_pads[i] = [
            pads_i64[2] as usize,
            pads_i64[3] as usize,
            pads_i64[6] as usize,
            pads_i64[7] as usize,
        ];
        nodes[i].inputs[0] = pad_src;
        drop_node[pad_idx] = true;
    }

    // Recompute single-consumer chains after Pad->Conv rewrites? `Pad` outputs are dropped and
    // `Conv` outputs are unaffected, so `consumers` counts for `Conv` outputs remain exact!
    let consumers = count_consumers(
        &nodes
            .iter()
            .enumerate()
            .filter_map(|(i, n)| (!drop_node[i]).then_some(n.clone()))
            .collect::<Vec<_>>(),
        &output_names,
    );

    // 3b: Forward-walk from each `Conv` node to fold BN, Add(residual), and Relu/PRelu/Clip.
    // Build a quick lookup of single-consumer downstream node by input tensor name.
    let mut single_consumer_of: HashMap<String, usize> = HashMap::new();
    for (idx, n) in nodes.iter().enumerate() {
        if drop_node[idx] {
            continue;
        }
        for inp in &n.inputs {
            if !inp.is_empty() && consumers.get(inp).copied().unwrap_or(0) == 1 {
                single_consumer_of.insert(inp.clone(), idx);
            }
        }
    }

    for i in 0..nodes.len() {
        if drop_node[i] || nodes[i].op != "Conv" || nodes[i].outputs.len() != 1 {
            continue;
        }
        // Check static weight/bias availability for BN folding.
        let mut cur_out = nodes[i].outputs[0].clone();

        // Optional Conv + BatchNormalization fold (only when W and optional B are static).
        if !output_set.contains(cur_out.as_str()) {
            if let Some(&bn_idx) = single_consumer_of.get(&cur_out) {
                if !drop_node[bn_idx]
                    && bn_idx > i
                    && nodes[bn_idx].op == "BatchNormalization"
                    && nodes[bn_idx].outputs.len() == 1
                    && nodes[bn_idx].inputs.len() >= 5
                {
                    let w_opt = nodes[i].inputs.get(1).and_then(|s| statics.get(s));
                    let b_opt = nodes[i]
                        .inputs
                        .get(2)
                        .filter(|s| !s.is_empty())
                        .and_then(|s| statics.get(s));
                    let has_dyn_bias =
                        nodes[i].inputs.get(2).is_some_and(|s| !s.is_empty()) && b_opt.is_none();
                    let s_opt = statics
                        .get(&nodes[bn_idx].inputs[1])
                        .and_then(HostVal::as_f32_slice);
                    let bb_opt = statics
                        .get(&nodes[bn_idx].inputs[2])
                        .and_then(HostVal::as_f32_slice);
                    let m_opt = statics
                        .get(&nodes[bn_idx].inputs[3])
                        .and_then(HostVal::as_f32_slice);
                    let v_opt = statics
                        .get(&nodes[bn_idx].inputs[4])
                        .and_then(HostVal::as_f32_slice);
                    if let (Some(wv), Some(sc), Some(bb), Some(mn), Some(vr)) =
                        (w_opt, s_opt, bb_opt, m_opt, v_opt)
                    {
                        if !has_dyn_bias && wv.shape().len() == 4 {
                            let ws = wv.shape();
                            let c_out = ws[0];
                            if sc.len() == c_out
                                && bb.len() == c_out
                                && mn.len() == c_out
                                && vr.len() == c_out
                            {
                                if let Some(w_src) = wv.as_f32_slice() {
                                    let eps = nodes[bn_idx].attr_float("epsilon").unwrap_or(1e-5);
                                    let stride = w_src.len() / c_out;
                                    let mut new_w = w_src.to_vec();
                                    let mut new_b = vec![0.0_f32; c_out];
                                    let b_src = b_opt.and_then(HostVal::as_f32_slice);
                                    for c in 0..c_out {
                                        let denom = (vr[c] + eps).max(0.0).sqrt();
                                        let inv_std = if denom > 0.0 { sc[c] / denom } else { 0.0 };
                                        for elem in &mut new_w[c * stride..(c + 1) * stride] {
                                            *elem *= inv_std;
                                        }
                                        let bc = b_src.map_or(0.0, |bs| bs[c]);
                                        new_b[c] = (bc - mn[c]) * inv_std + bb[c];
                                    }
                                    conv_static_w[i] =
                                        Some((Arc::from(new_w), [ws[0], ws[1], ws[2], ws[3]]));
                                    conv_static_b[i] = Some(Arc::from(new_b));
                                    cur_out = nodes[bn_idx].outputs[0].clone();
                                    nodes[i].outputs[0] = cur_out.clone();
                                    drop_node[bn_idx] = true;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Optional Conv + Add(residual) fusion (when residual is static or defined strictly before Conv).
        if !output_set.contains(cur_out.as_str()) {
            if let Some(&add_idx) = single_consumer_of.get(&cur_out) {
                if !drop_node[add_idx]
                    && add_idx > i
                    && nodes[add_idx].op == "Add"
                    && nodes[add_idx].inputs.len() == 2
                    && nodes[add_idx].outputs.len() == 1
                {
                    let other = if nodes[add_idx].inputs[0] == cur_out {
                        &nodes[add_idx].inputs[1]
                    } else if nodes[add_idx].inputs[1] == cur_out {
                        &nodes[add_idx].inputs[0]
                    } else {
                        ""
                    };
                    let other_ready = !other.is_empty()
                        && (statics.contains_key(other)
                            || producer.get(other).is_none_or(|&p| p < i));
                    if other_ready && other != cur_out {
                        conv_residual_name[i] = Some(other.to_owned());
                        cur_out = nodes[add_idx].outputs[0].clone();
                        nodes[i].outputs[0] = cur_out.clone();
                        drop_node[add_idx] = true;
                    }
                }
            }
        }

        // Optional trailing Relu / per-channel static PRelu / static Clip fusion.
        if !output_set.contains(cur_out.as_str()) {
            if let Some(&act_idx) = single_consumer_of.get(&cur_out) {
                if !drop_node[act_idx] && act_idx > i && nodes[act_idx].outputs.len() == 1 {
                    match nodes[act_idx].op.as_str() {
                        "Relu" => {
                            conv_act[i] = FusedActivation::Relu;
                            cur_out = nodes[act_idx].outputs[0].clone();
                            nodes[i].outputs[0] = cur_out;
                            drop_node[act_idx] = true;
                        }
                        "PRelu" if nodes[act_idx].inputs.len() == 2 => {
                            let s_name = &nodes[act_idx].inputs[1];
                            if let Some(sv) = statics.get(s_name) {
                                let w_c_out =
                                    conv_static_w[i].as_ref().map(|(_, s)| s[0]).or_else(|| {
                                        nodes[i]
                                            .inputs
                                            .get(1)
                                            .and_then(|wn| statics.get(wn))
                                            .and_then(|w| w.shape().first().copied())
                                    });
                                let ss = sv.shape();
                                if let (Some(c_out), Some(s_slice)) = (w_c_out, sv.as_f32_slice()) {
                                    let is_ch = ss == [c_out, 1, 1]
                                        || ss == [1, c_out, 1, 1]
                                        || (ss.len() == 1 && ss[0] == c_out);
                                    if is_ch && s_slice.len() == c_out {
                                        conv_act[i] =
                                            FusedActivation::PReluChannel(Arc::from(s_slice));
                                        cur_out = nodes[act_idx].outputs[0].clone();
                                        nodes[i].outputs[0] = cur_out;
                                        drop_node[act_idx] = true;
                                    }
                                }
                            }
                        }
                        "Clip" => {
                            let min_v = if let Some(m) =
                                nodes[act_idx].inputs.get(1).filter(|s| !s.is_empty())
                            {
                                statics
                                    .get(m)
                                    .and_then(HostVal::as_f32_slice)
                                    .and_then(|s| s.first().copied())
                            } else {
                                Some(
                                    nodes[act_idx]
                                        .attr_float("min")
                                        .unwrap_or(f32::NEG_INFINITY),
                                )
                            };
                            let max_v = if let Some(m) =
                                nodes[act_idx].inputs.get(2).filter(|s| !s.is_empty())
                            {
                                statics
                                    .get(m)
                                    .and_then(HostVal::as_f32_slice)
                                    .and_then(|s| s.first().copied())
                            } else {
                                Some(nodes[act_idx].attr_float("max").unwrap_or(f32::INFINITY))
                            };
                            if let (Some(min), Some(max)) = (min_v, max_v) {
                                conv_act[i] = FusedActivation::Clip { min, max };
                                cur_out = nodes[act_idx].outputs[0].clone();
                                nodes[i].outputs[0] = cur_out;
                                drop_node[act_idx] = true;
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    // Pass 4: dead-code elimination (backward reachability from declared outputs).
    let mut live_producer: HashMap<&str, usize> = HashMap::new();
    for (idx, n) in nodes.iter().enumerate() {
        if drop_node[idx] {
            continue;
        }
        for out in &n.outputs {
            if !out.is_empty() {
                live_producer.insert(out.as_str(), idx);
            }
        }
    }
    let mut needed = vec![false; nodes.len()];
    let mut stack: Vec<usize> = Vec::new();
    for out in &output_names {
        if let Some(&idx) = live_producer.get(out.as_str()) {
            if !needed[idx] {
                needed[idx] = true;
                stack.push(idx);
            }
        }
    }
    while let Some(idx) = stack.pop() {
        for inp in &nodes[idx].inputs {
            if let Some(&p) = live_producer.get(inp.as_str()) {
                if !needed[p] {
                    needed[p] = true;
                    stack.push(p);
                }
            }
        }
        if nodes[idx].op == "If" {
            for attr_key in ["then_branch", "else_branch"] {
                if let Some(OwnedAttr::Graph(sub)) = nodes[idx].attrs.get(attr_key) {
                    for fv in collect_free_vars(sub) {
                        if let Some(&p) = live_producer.get(fv.as_str()) {
                            if !needed[p] {
                                needed[p] = true;
                                stack.push(p);
                            }
                        }
                    }
                }
            }
        }
        if let Some(ref res_name) = conv_residual_name[idx] {
            if let Some(&p) = live_producer.get(res_name.as_str()) {
                if !needed[p] {
                    needed[p] = true;
                    stack.push(p);
                }
            }
        }
    }

    // Pass 5: assign compact integer slot IDs & pre-pack `group == 1` static Conv weights.
    let mut name_to_slot: HashMap<String, usize> = HashMap::new();
    let mut static_slots: Vec<Option<HostVal>> = Vec::new();
    fn get_or_alloc(
        name: &str,
        map: &mut HashMap<String, usize>,
        statics: &mut HashMap<String, HostVal>,
        static_slots: &mut Vec<Option<HostVal>>,
    ) -> usize {
        if let Some(&s) = map.get(name) {
            return s;
        }
        let s = static_slots.len();
        map.insert(name.to_owned(), s);
        static_slots.push(statics.remove(name));
        s
    }

    let mut input_slots = Vec::with_capacity(input_names.len());
    for name in &input_names {
        input_slots.push(get_or_alloc(
            name,
            &mut name_to_slot,
            &mut statics,
            &mut static_slots,
        ));
    }

    let mut compiled_nodes = Vec::new();
    for (idx, n) in nodes.iter().enumerate() {
        if drop_node[idx] || !needed[idx] {
            continue;
        }
        let inputs: Vec<Option<usize>> = n
            .inputs
            .iter()
            .map(|s| {
                (!s.is_empty())
                    .then(|| get_or_alloc(s, &mut name_to_slot, &mut statics, &mut static_slots))
            })
            .collect();
        let outputs: Vec<Option<usize>> = n
            .outputs
            .iter()
            .map(|s| {
                (!s.is_empty())
                    .then(|| get_or_alloc(s, &mut name_to_slot, &mut statics, &mut static_slots))
            })
            .collect();

        let conv = if n.op == "Conv" {
            let group = n.attr_int("group").unwrap_or(1).max(1) as usize;
            let strides = n.attr_ints("strides").unwrap_or(&[1, 1]);
            let dilations = n.attr_ints("dilations").unwrap_or(&[1, 1]);
            let sh = strides.first().copied().unwrap_or(1).max(1) as usize;
            let sw = strides.get(1).copied().unwrap_or(sh as i64).max(1) as usize;
            let dh = dilations.first().copied().unwrap_or(1).max(1) as usize;
            let dw = dilations.get(1).copied().unwrap_or(dh as i64).max(1) as usize;
            let auto_pad = n.attr_str("auto_pad").unwrap_or("NOTSET").to_owned();
            let (has_explicit_pads, explicit_pads) = match n.attr_ints("pads") {
                Some(p) if p.len() == 4 => (true, [p[0], p[1], p[2], p[3]]),
                _ => (false, [0, 0, 0, 0]),
            };
            let residual_slot = conv_residual_name[idx]
                .as_deref()
                .map(|rn| get_or_alloc(rn, &mut name_to_slot, &mut statics, &mut static_slots));

            let static_w = conv_static_w[idx].clone().or_else(|| {
                let ws = inputs.get(1).copied().flatten()?;
                let wv = static_slots.get(ws)?.as_ref()?;
                let s = wv.shape();
                if s.len() != 4 {
                    return None;
                }
                let slice = wv.as_f32_slice()?;
                Some((Arc::from(slice), [s[0], s[1], s[2], s[3]]))
            });
            let static_bias = conv_static_b[idx].clone().or_else(|| {
                let bs = inputs.get(2).copied().flatten()?;
                let bv = static_slots.get(bs)?.as_ref()?;
                Some(Arc::from(bv.as_f32_slice()?))
            });
            let packed_w = if group == 1 {
                static_w.as_ref().map(|(w_arc, ws)| {
                    let c_out = ws[0];
                    let k_dim = ws[1] * ws[2] * ws[3];
                    Arc::from(pack_a_panels(w_arc, c_out, k_dim))
                })
            } else {
                None
            };
            Some(ConvPlan {
                group,
                sh,
                sw,
                dh,
                dw,
                auto_pad,
                explicit_pads,
                has_explicit_pads,
                extra_pads: conv_extra_pads[idx],
                static_w,
                packed_w,
                static_bias,
                residual_slot,
                act: conv_act[idx].clone(),
            })
        } else {
            None
        };

        let if_branches = if n.op == "If" {
            let mut compile_branch = |key: &str| -> OnnxResult<CompiledBranch> {
                let Some(OwnedAttr::Graph(sub)) = n.attrs.get(key) else {
                    return Err(OnnxError::InvalidGraph(format!(
                        "If node '{}' missing '{key}' graph attribute",
                        n.name
                    )));
                };
                let free_names = collect_free_vars(sub);
                let mut capture_parent_slots = Vec::with_capacity(free_names.len());
                for fv in &free_names {
                    capture_parent_slots.push(get_or_alloc(
                        fv,
                        &mut name_to_slot,
                        &mut statics,
                        &mut static_slots,
                    ));
                }
                let graph = compile_graph(
                    free_names,
                    sub.output_names.clone(),
                    sub.statics.clone(),
                    sub.nodes.clone(),
                )?;
                Ok(CompiledBranch {
                    graph,
                    capture_parent_slots,
                })
            };
            Some(Box::new(CompiledIfBranches {
                then_branch: compile_branch("then_branch")?,
                else_branch: compile_branch("else_branch")?,
            }))
        } else {
            None
        };

        compiled_nodes.push(CompiledNode {
            name: n.name.clone(),
            op: n.op.clone(),
            inputs,
            outputs,
            attrs: n.attrs.clone(),
            conv,
            if_branches,
        });
    }

    let mut output_slots = Vec::with_capacity(output_names.len());
    for name in &output_names {
        output_slots.push(get_or_alloc(
            name,
            &mut name_to_slot,
            &mut statics,
            &mut static_slots,
        ));
    }

    let num_slots = static_slots.len();
    let is_output = {
        let mut flags = vec![false; num_slots];
        for &s in &output_slots {
            flags[s] = true;
        }
        flags
    };

    // Pass 6: liveness table so dead dynamic activation buffers recycle immediately.
    let mut last_use: Vec<Option<usize>> = vec![None; num_slots];
    for (ni, n) in compiled_nodes.iter().enumerate() {
        for &inp in &n.inputs {
            if let Some(s) = inp {
                last_use[s] = Some(ni);
            }
        }
        if let Some(ref cp) = n.conv {
            if let Some(rs) = cp.residual_slot {
                last_use[rs] = Some(ni);
            }
        }
        if let Some(ref br) = n.if_branches {
            for &cs in br
                .then_branch
                .capture_parent_slots
                .iter()
                .chain(br.else_branch.capture_parent_slots.iter())
            {
                last_use[cs] = Some(ni);
            }
        }
    }
    let mut release_after = vec![Vec::new(); compiled_nodes.len()];
    for s in 0..num_slots {
        if static_slots[s].is_some() || is_output[s] {
            continue;
        }
        if let Some(ni) = last_use[s] {
            release_after[ni].push(s);
        }
    }

    Ok(CompiledGraph {
        input_names,
        input_slots,
        output_names,
        output_slots,
        num_slots,
        static_slots,
        nodes: compiled_nodes,
        release_after,
    })
}
