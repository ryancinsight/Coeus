//! Pure-Rust ONNX inference graph executor backed by `consus-onnx`, compiled graph fusion,
//! hardware SIMD microkernels (`NEON` / `AVX2+FMA`), and `moirai` data-parallel dispatch.
//!
//! Decodes ONNX `ModelProto` bytes once via `consus_onnx::parse_executable_model`, runs load-time
//! constant folding, dead-code elimination, `Conv+BatchNorm` folding, `Pad+Conv` fusion,
//! `Conv[+Add][+Relu|PRelu|Clip]` epilogue fusion, and pre-packs `group == 1` weights into
//! register-blocked `A` panels. Repeated inference can reuse an [`crate::onnx::OnnxWorkspace`] to avoid
//! per-call activation allocations.

mod kernels;
mod ops_ext;
mod plan;

use std::sync::Arc;

use coeus_core::{
    Backend, ComputeBackend, CpuAddressableStorage, CpuAddressableStorageMut, MoiraiBackend,
};
use coeus_ops::{leaky_relu, resize_2d, tanh, BackendOps, ResizeMode};
use coeus_tensor::Tensor;
use consus_onnx::{parse_executable_model, ElementType, ParseError, ParseLimits};
use smallvec::SmallVec;
use thiserror::Error;

use kernels::{
    apply_act_scalar, binary_same_shape, conv3x3_s2_group1_fused, dwconv3x3_fused, gemm_f32_fused,
    im2col_2d_nchw, max_pool2x2_s2, pack_a_panels, transpose_nchw_to_nhwc, FusedActivation,
};
use plan::{
    compile_graph, convert_attrs, decode_host_tensor, CompiledGraph, CompiledNode, HostVal,
    RawNode, SmallShape,
};

pub use plan::OnnxWorkspace;

/// Failure while loading or executing an ONNX model on Coeus.
#[derive(Debug, Error)]
pub enum OnnxError {
    /// ONNX protobuf decoding failed.
    #[error("ONNX parse error: {0}")]
    Parse(#[from] ParseError),
    /// The model contains an operator not yet supported by this executor.
    #[error("unsupported ONNX operator: {0}")]
    UnsupportedOp(String),
    /// The graph structure, tensor shapes, or attributes are invalid.
    #[error("invalid ONNX graph: {0}")]
    InvalidGraph(String),
    /// A Coeus tensor or backend kernel returned an error.
    #[error("coeus backend error: {0}")]
    Backend(String),
}

/// Result alias for ONNX model loading and execution.
pub type OnnxResult<T> = Result<T, OnnxError>;

/// Runtime tensor value flowing across the public ONNX boundary.
#[derive(Clone)]
pub enum OnnxValue<B: ComputeBackend = MoiraiBackend> {
    /// 32-bit floating-point Coeus tensor.
    Float(Tensor<f32, B>),
    /// 64-bit signed integer tensor (used for shapes, indices, slices, pads, casts).
    Int64 {
        /// Row-major integer elements.
        data: Vec<i64>,
        /// Tensor dimensions.
        shape: Vec<usize>,
    },
    /// 64-bit floating-point tensor.
    Float64 {
        /// Row-major double elements.
        data: Vec<f64>,
        /// Tensor dimensions.
        shape: Vec<usize>,
    },
}

impl<B: ComputeBackend> OnnxValue<B> {
    /// Return the tensor shape as a slice.
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        match self {
            Self::Float(t) => t.shape(),
            Self::Int64 { shape, .. } | Self::Float64 { shape, .. } => shape,
        }
    }

    /// Borrow the underlying `f32` Coeus tensor if this value is [`OnnxValue::Float`].
    #[must_use]
    pub const fn as_float(&self) -> Option<&Tensor<f32, B>> {
        match self {
            Self::Float(t) => Some(t),
            _ => None,
        }
    }

    /// Consume and return the underlying `f32` Coeus tensor, or return an error.
    pub fn into_float(self) -> OnnxResult<Tensor<f32, B>> {
        match self {
            Self::Float(t) => Ok(t),
            _ => Err(OnnxError::InvalidGraph(
                "expected Float tensor value".into(),
            )),
        }
    }

    /// Extract integer values as `Vec<i64>` (supports `Int64`, or truncates `Float`/`Float64`).
    pub fn to_i64_vec(&self, backend: &B) -> OnnxResult<Vec<i64>>
    where
        B::DeviceBuffer<f32>: CpuAddressableStorage<f32>,
    {
        match self {
            Self::Int64 { data, .. } => Ok(data.clone()),
            Self::Float(t) => {
                let v = t
                    .to_vec_on(backend)
                    .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
                Ok(v.into_iter().map(|x| x as i64).collect())
            }
            Self::Float64 { data, .. } => Ok(data.iter().map(|&x| x as i64).collect()),
        }
    }

    /// Extract float values as `Vec<f32>` (supports `Float`, `Int64`, `Float64`).
    pub fn to_f32_vec(&self, backend: &B) -> OnnxResult<Vec<f32>>
    where
        B::DeviceBuffer<f32>: CpuAddressableStorage<f32>,
    {
        match self {
            Self::Float(t) => t
                .to_vec_on(backend)
                .map_err(|e| OnnxError::Backend(format!("{e:?}"))),
            Self::Int64 { data, .. } => Ok(data.iter().map(|&x| x as f32).collect()),
            Self::Float64 { data, .. } => Ok(data.iter().map(|&x| x as f32).collect()),
        }
    }
}

/// Owned, compiled, pre-packed ONNX inference model executable on Coeus CPU backends.
#[derive(Clone)]
pub struct OnnxModel<B: ComputeBackend = MoiraiBackend> {
    plan: CompiledGraph,
    _backend: std::marker::PhantomData<B>,
}

impl<B> OnnxModel<B>
where
    B: BackendOps<f32> + Backend + Default,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    /// Parse and compile an ONNX model byte buffer via `consus-onnx` using default limits.
    pub fn from_bytes(bytes: &[u8]) -> OnnxResult<Self> {
        Self::from_bytes_with_limits(bytes, ParseLimits::default(), &B::default())
    }

    /// Parse and compile an ONNX model byte buffer with explicit resource limits.
    pub fn from_bytes_with_limits(
        bytes: &[u8],
        limits: ParseLimits,
        _backend: &B,
    ) -> OnnxResult<Self> {
        let doc = parse_executable_model(bytes, limits)?;
        let mut statics = std::collections::HashMap::with_capacity(doc.initializers.len());
        for init in &doc.initializers {
            let val = decode_host_tensor(init)?;
            statics.insert(init.name.to_owned(), val);
        }

        let input_names: Vec<String> = doc
            .inputs
            .iter()
            .filter(|v| !statics.contains_key(v.name))
            .map(|v| v.name.to_owned())
            .collect();
        let output_names: Vec<String> = doc.outputs.iter().map(|v| v.name.to_owned()).collect();

        let mut raw_nodes = Vec::with_capacity(doc.nodes.len());
        for node in &doc.nodes {
            raw_nodes.push(RawNode {
                name: node.name.to_owned(),
                op: node.operation.to_owned(),
                inputs: node.inputs.iter().map(|&s| s.to_owned()).collect(),
                outputs: node.outputs.iter().map(|&s| s.to_owned()).collect(),
                attrs: convert_attrs(&node.attributes)?,
            });
        }

        let plan = compile_graph(input_names, output_names, statics, raw_nodes)?;
        Ok(Self {
            plan,
            _backend: std::marker::PhantomData,
        })
    }

    /// Declared graph input names (excluding static initializers).
    #[must_use]
    pub fn input_names(&self) -> &[String] {
        &self.plan.input_names
    }

    /// Declared graph output names in model order.
    #[must_use]
    pub fn output_names(&self) -> &[String] {
        &self.plan.output_names
    }

    /// Number of executable nodes remaining after constant folding, dead-code elimination, and op fusion.
    #[must_use]
    pub fn compiled_node_count(&self) -> usize {
        self.plan.nodes.len()
    }

    /// Execute a forward pass given named input tensors and return declared outputs in order.
    pub fn run(
        &self,
        inputs: &[(&str, OnnxValue<B>)],
        backend: &B,
    ) -> OnnxResult<Vec<(String, OnnxValue<B>)>> {
        let mut ws = OnnxWorkspace::new();
        self.run_with_workspace(inputs, backend, &mut ws)
    }

    /// Execute a forward pass reusing `workspace` activation and scratch buffers.
    pub fn run_with_workspace(
        &self,
        inputs: &[(&str, OnnxValue<B>)],
        backend: &B,
        workspace: &mut OnnxWorkspace,
    ) -> OnnxResult<Vec<(String, OnnxValue<B>)>> {
        workspace.prepare_slots(self.plan.num_slots);

        for (name, val) in inputs {
            if let Some(pos) = self.plan.input_names.iter().position(|n| n == name) {
                let slot = self.plan.input_slots[pos];
                let host = match val {
                    OnnxValue::Float(t) => {
                        let data = t
                            .to_vec_on(backend)
                            .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
                        let mut buf = workspace.pool.take_f32_overwrite(data.len());
                        buf.copy_from_slice(&data);
                        HostVal::Float {
                            data: buf,
                            shape: SmallVec::from_slice(t.shape()),
                        }
                    }
                    OnnxValue::Int64 { data, shape } => HostVal::Int64 {
                        data: data.clone(),
                        shape: SmallVec::from_slice(shape),
                    },
                    OnnxValue::Float64 { data, shape } => HostVal::Float64 {
                        data: data.clone(),
                        shape: SmallVec::from_slice(shape),
                    },
                };
                workspace.slots[slot] = Some(host);
            }
        }

        let num_threads = backend.num_threads();
        execute_graph_nodes(&self.plan, workspace, backend, num_threads)?;

        let mut results = Vec::with_capacity(self.plan.output_names.len());
        for (name, &slot) in self
            .plan
            .output_names
            .iter()
            .zip(self.plan.output_slots.iter())
        {
            let val = if let Some(v) = workspace.slots[slot].take() {
                v
            } else if let Some(sv) = self.plan.static_slots[slot].as_ref() {
                sv.clone()
            } else {
                return Err(OnnxError::InvalidGraph(format!(
                    "missing declared graph output '{name}'"
                )));
            };
            let out_val = match val {
                HostVal::Float { data, shape } => {
                    let t_shape: &[usize] = if shape.is_empty() { &[1] } else { &shape };
                    let t = Tensor::from_slice_on(t_shape, &data, backend)
                        .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
                    workspace.pool.recycle(HostVal::Float { data, shape });
                    OnnxValue::Float(t)
                }
                HostVal::ConstFloat { data, shape } => {
                    let t_shape: &[usize] = if shape.is_empty() { &[1] } else { &shape };
                    let t = Tensor::from_slice_on(t_shape, &data, backend)
                        .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
                    OnnxValue::Float(t)
                }
                HostVal::Int64 { data, shape } => OnnxValue::Int64 {
                    data,
                    shape: shape.to_vec(),
                },
                HostVal::Float64 { data, shape } => OnnxValue::Float64 {
                    data,
                    shape: shape.to_vec(),
                },
            };
            results.push((name.clone(), out_val));
        }
        Ok(results)
    }

    /// Convenience single-input `f32` inference returning declared outputs in order.
    pub fn run_single_f32(&self, input: Tensor<f32, B>) -> OnnxResult<Vec<(String, OnnxValue<B>)>> {
        let mut ws = OnnxWorkspace::new();
        self.run_single_f32_with_workspace(input, &B::default(), &mut ws)
    }

    /// Convenience single-input `f32` inference reusing `workspace`.
    pub fn run_single_f32_with_workspace(
        &self,
        input: Tensor<f32, B>,
        backend: &B,
        workspace: &mut OnnxWorkspace,
    ) -> OnnxResult<Vec<(String, OnnxValue<B>)>> {
        let first_in = self
            .plan
            .input_names
            .first()
            .ok_or_else(|| OnnxError::InvalidGraph("model has no graph inputs".into()))?;
        self.run_with_workspace(
            &[(first_in.as_str(), OnnxValue::Float(input))],
            backend,
            workspace,
        )
    }
}

#[inline]
fn get_slot<'a>(
    statics: &'a [Option<HostVal>],
    dyn_slots: &'a [Option<HostVal>],
    slot: usize,
) -> Option<&'a HostVal> {
    dyn_slots
        .get(slot)
        .and_then(Option::as_ref)
        .or_else(|| statics.get(slot).and_then(Option::as_ref))
}

fn get_input<'a>(
    node: &CompiledNode,
    idx: usize,
    statics: &'a [Option<HostVal>],
    dyn_slots: &'a [Option<HostVal>],
) -> OnnxResult<&'a HostVal> {
    let slot = node.inputs.get(idx).copied().flatten().ok_or_else(|| {
        OnnxError::InvalidGraph(format!(
            "node '{}' ({}) missing input #{idx}",
            node.name, node.op
        ))
    })?;
    get_slot(statics, dyn_slots, slot).ok_or_else(|| {
        OnnxError::InvalidGraph(format!(
            "node '{}' ({}) references undefined input slot {slot}",
            node.name, node.op
        ))
    })
}

fn get_opt_input<'a>(
    node: &CompiledNode,
    idx: usize,
    statics: &'a [Option<HostVal>],
    dyn_slots: &'a [Option<HostVal>],
) -> Option<&'a HostVal> {
    let slot = node.inputs.get(idx).copied().flatten()?;
    get_slot(statics, dyn_slots, slot)
}

fn broadcast_shapes(a: &[usize], b: &[usize]) -> OnnxResult<SmallShape> {
    let nd = a.len().max(b.len());
    let mut out: SmallShape = SmallVec::from_elem(1usize, nd);
    for i in 0..nd {
        let da = if i + a.len() >= nd {
            a[i + a.len() - nd]
        } else {
            1
        };
        let db = if i + b.len() >= nd {
            b[i + b.len() - nd]
        } else {
            1
        };
        if da == db {
            out[i] = da;
        } else if da == 1 {
            out[i] = db;
        } else if db == 1 {
            out[i] = da;
        } else {
            return Err(OnnxError::InvalidGraph(format!(
                "incompatible broadcast shapes {a:?} and {b:?}"
            )));
        }
    }
    Ok(out)
}

fn normalize_axis(axis: i64, rank: usize) -> OnnxResult<usize> {
    let r = rank as i64;
    let a = if axis < 0 { axis + r } else { axis };
    if a < 0 || a >= r {
        return Err(OnnxError::InvalidGraph(format!(
            "axis {axis} out of range for rank {rank}"
        )));
    }
    Ok(a as usize)
}

fn compute_auto_pads(
    auto_pad: &str,
    in_hw: [usize; 2],
    kernel_hw: [usize; 2],
    stride_hw: [usize; 2],
    dilation_hw: [usize; 2],
    explicit_pads: &[i64],
) -> [usize; 4] {
    let [in_h, in_w] = in_hw;
    let [kh, kw] = kernel_hw;
    let [sh, sw] = stride_hw;
    let [dh, dw] = dilation_hw;
    match auto_pad {
        "SAME_UPPER" | "SAME_LOWER" => {
            let eff_kh = dh * kh.saturating_sub(1) + 1;
            let eff_kw = dw * kw.saturating_sub(1) + 1;
            let out_h = in_h.div_ceil(sh);
            let out_w = in_w.div_ceil(sw);
            let pad_h = if out_h == 0 {
                0
            } else {
                ((out_h - 1) * sh + eff_kh).saturating_sub(in_h)
            };
            let pad_w = if out_w == 0 {
                0
            } else {
                ((out_w - 1) * sw + eff_kw).saturating_sub(in_w)
            };
            if auto_pad == "SAME_UPPER" {
                [pad_h / 2, pad_w / 2, pad_h - pad_h / 2, pad_w - pad_w / 2]
            } else {
                [pad_h - pad_h / 2, pad_w - pad_w / 2, pad_h / 2, pad_w / 2]
            }
        }
        "VALID" => [0, 0, 0, 0],
        _ => {
            if explicit_pads.len() == 4 {
                [
                    explicit_pads[0].max(0) as usize,
                    explicit_pads[1].max(0) as usize,
                    explicit_pads[2].max(0) as usize,
                    explicit_pads[3].max(0) as usize,
                ]
            } else {
                [0, 0, 0, 0]
            }
        }
    }
}

fn resolve_reshape_dims(
    in_shape: &[usize],
    spec: &[i64],
    allowzero: bool,
) -> OnnxResult<Vec<usize>> {
    let total: usize = in_shape.iter().product();
    let mut out = vec![0usize; spec.len()];
    let mut neg_idx: Option<usize> = None;
    let mut known_prod = 1usize;
    for (i, &d) in spec.iter().enumerate() {
        if d == -1 {
            if neg_idx.is_some() {
                return Err(OnnxError::InvalidGraph(
                    "Reshape shape has multiple -1 dimensions".into(),
                ));
            }
            neg_idx = Some(i);
        } else if d == 0 && !allowzero {
            let copied = *in_shape.get(i).ok_or_else(|| {
                OnnxError::InvalidGraph(format!(
                    "Reshape dim 0 at axis {i} exceeds input rank {}",
                    in_shape.len()
                ))
            })?;
            out[i] = copied;
            known_prod *= copied;
        } else if d < 0 {
            return Err(OnnxError::InvalidGraph(format!(
                "invalid Reshape dimension {d}"
            )));
        } else {
            out[i] = d as usize;
            known_prod *= d as usize;
        }
    }
    if let Some(idx) = neg_idx {
        if known_prod == 0 || !total.is_multiple_of(known_prod) {
            return Err(OnnxError::InvalidGraph(format!(
                "Reshape cannot infer -1 for total={total}, known_prod={known_prod}"
            )));
        }
        out[idx] = total / known_prod;
    }
    let out_prod: usize = out.iter().product();
    if out_prod != total {
        return Err(OnnxError::InvalidGraph(format!(
            "Reshape element count mismatch: {in_shape:?} ({total}) vs {out:?} ({out_prod})"
        )));
    }
    Ok(out)
}

fn clamp_slice_bound(v: i64, dim: usize, step: i64) -> isize {
    let d = dim as i64;
    let shifted = if v < 0 { v + d } else { v };
    if step > 0 {
        shifted.clamp(0, d) as isize
    } else {
        shifted.clamp(-1, d - 1) as isize
    }
}

pub(in crate::onnx) fn execute_graph_nodes<B>(
    plan: &CompiledGraph,
    workspace: &mut OnnxWorkspace,
    backend: &B,
    num_threads: usize,
) -> OnnxResult<()>
where
    B: BackendOps<f32> + Backend + Default,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    for (ni, node) in plan.nodes.iter().enumerate() {
        let outs = execute_node(node, &plan.static_slots, workspace, backend, num_threads)?;
        if outs.len() != node.outputs.len() {
            return Err(OnnxError::InvalidGraph(format!(
                "node '{}' ({}) produced {} outputs, expected {}",
                node.name,
                node.op,
                outs.len(),
                node.outputs.len()
            )));
        }
        for (slot_opt, val) in node.outputs.iter().zip(outs) {
            if let Some(slot) = slot_opt {
                if let Some(prev) = workspace.slots[*slot].replace(val) {
                    workspace.pool.recycle(prev);
                }
            } else {
                workspace.pool.recycle(val);
            }
        }
        for &dead_slot in &plan.release_after[ni] {
            if let Some(val) = workspace.slots[dead_slot].take() {
                workspace.pool.recycle(val);
            }
        }
    }
    Ok(())
}

fn execute_node<B>(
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
    match node.op.as_str() {
        "Identity" => Ok(vec![get_input(node, 0, statics, &ws.slots)?.clone()]),
        "Constant" => exec_constant(node),
        "ConstantOfShape" => exec_constant_of_shape(node, statics, ws),
        "Shape" => {
            let x = get_input(node, 0, statics, &ws.slots)?;
            let data: Vec<i64> = x.shape().iter().map(|&d| d as i64).collect();
            let len = data.len();
            Ok(vec![HostVal::Int64 {
                data,
                shape: SmallVec::from_slice(&[len]),
            }])
        }
        "Cast" => exec_cast(node, statics, ws),
        "Relu" => {
            let x = get_input(node, 0, statics, &ws.slots)?;
            let src = x
                .as_f32_slice()
                .ok_or_else(|| OnnxError::InvalidGraph("Relu expects Float input".into()))?;
            let shape = SmallShape::from_slice(x.shape());
            let mut dst = ws.pool.take_f32_overwrite(src.len());
            for (d, &v) in dst.iter_mut().zip(src.iter()) {
                // Preserve NaN per ONNX/IEEE semantics (`NaN <= 0.0` is false -> returns `NaN`).
                *d = if v <= 0.0 { 0.0 } else { v };
            }
            Ok(vec![HostVal::Float { data: dst, shape }])
        }
        "Sigmoid" => {
            let x = get_input(node, 0, statics, &ws.slots)?;
            let src = x
                .as_f32_slice()
                .ok_or_else(|| OnnxError::InvalidGraph("Sigmoid expects Float input".into()))?;
            let shape = SmallShape::from_slice(x.shape());
            let mut dst = ws.pool.take_f32_overwrite(src.len());
            for (d, &v) in dst.iter_mut().zip(src.iter()) {
                *d = 1.0 / (1.0 + (-v).exp());
            }
            Ok(vec![HostVal::Float { data: dst, shape }])
        }
        "Tanh" => {
            let x = get_input(node, 0, statics, &ws.slots)?;
            let src = x
                .as_f32_slice()
                .ok_or_else(|| OnnxError::InvalidGraph("Tanh expects Float input".into()))?;
            let shape = SmallShape::from_slice(x.shape());
            let t = Tensor::from_slice_on(shape.as_slice(), src, backend)
                .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
            let y = tanh(&t, backend).map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
            let out = y
                .to_vec_on(backend)
                .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
            Ok(vec![HostVal::Float { data: out, shape }])
        }
        "LeakyRelu" => {
            let x = get_input(node, 0, statics, &ws.slots)?;
            let src = x
                .as_f32_slice()
                .ok_or_else(|| OnnxError::InvalidGraph("LeakyRelu expects Float input".into()))?;
            let shape = SmallShape::from_slice(x.shape());
            let alpha = f64::from(node.attr_float("alpha").unwrap_or(0.01));
            let t = Tensor::from_slice_on(shape.as_slice(), src, backend)
                .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
            let y =
                leaky_relu(&t, backend, alpha).map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
            let out = y
                .to_vec_on(backend)
                .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
            Ok(vec![HostVal::Float { data: out, shape }])
        }
        "PRelu" => exec_prelu(node, statics, ws),
        "Clip" => exec_clip(node, statics, ws),
        "Add" | "Sub" | "Mul" | "Div" => exec_binary(node, statics, ws),
        "Conv" => exec_conv2d(node, statics, ws, num_threads),
        "MaxPool" => exec_max_pool2d(node, statics, ws, num_threads),
        "AveragePool" => exec_avg_pool2d(node, statics, ws),
        "GlobalAveragePool" => exec_global_avg_pool2d(node, statics, ws),
        "BatchNormalization" => exec_batch_norm(node, statics, ws),
        "Reshape" => exec_reshape(node, statics, ws),
        "Transpose" => exec_transpose(node, statics, ws),
        "Concat" => exec_concat(node, statics, ws),
        "Pad" => exec_pad(node, statics, ws),
        "Slice" => exec_slice(node, statics, ws),
        "Resize" => exec_resize(node, statics, ws, backend),
        "Flatten" => exec_flatten(node, statics, ws),
        "Squeeze" => exec_squeeze(node, statics, ws),
        "Unsqueeze" => exec_unsqueeze(node, statics, ws),
        "MatMul" => exec_matmul(node, statics, ws, num_threads),
        "Gemm" => exec_gemm(node, statics, ws, num_threads),
        "Softmax" => exec_softmax(node, statics, ws),
        "LogSoftmax" => ops_ext::exec_log_softmax(node, statics, ws),
        "Abs" | "Neg" | "Sqrt" | "Exp" | "Log" | "Sin" | "Cos" | "Erf" => {
            ops_ext::exec_unary_math(node, statics, ws)
        }
        "Pow" => ops_ext::exec_pow(node, statics, ws),
        "Equal" | "Greater" | "GreaterOrEqual" | "Less" | "LessOrEqual" => {
            ops_ext::exec_compare(node, statics, ws)
        }
        "And" | "Or" => ops_ext::exec_logical_binary(node, statics, ws),
        "Not" => ops_ext::exec_not(node, statics, ws),
        "Where" => ops_ext::exec_where(node, statics, ws),
        "ReduceSum" | "ReduceMean" | "ReduceMax" | "ReduceL2" => {
            ops_ext::exec_reduce(node, statics, ws)
        }
        "InstanceNormalization" => ops_ext::exec_instance_norm(node, statics, ws),
        "Gather" => ops_ext::exec_gather(node, statics, ws),
        "GatherElements" => ops_ext::exec_gather_elements(node, statics, ws),
        "GatherND" => ops_ext::exec_gather_nd(node, statics, ws),
        "ScatterND" => ops_ext::exec_scatter_nd(node, statics, ws),
        "Expand" => ops_ext::exec_expand(node, statics, ws),
        "Split" => ops_ext::exec_split(node, statics, ws),
        "Range" => ops_ext::exec_range(node, statics, ws),
        "NonZero" => ops_ext::exec_nonzero(node, statics, ws),
        "ArgMax" => ops_ext::exec_argmax(node, statics, ws),
        "TopK" => ops_ext::exec_topk(node, statics, ws),
        "GridSample" => ops_ext::exec_grid_sample(node, statics, ws),
        "Einsum" => ops_ext::exec_einsum(node, statics, ws, num_threads),
        "If" => ops_ext::exec_if(node, statics, ws, backend, num_threads),
        other => Err(OnnxError::UnsupportedOp(other.to_owned())),
    }
}

fn exec_constant(node: &CompiledNode) -> OnnxResult<Vec<HostVal>> {
    use plan::OwnedAttr;
    if let Some(OwnedAttr::Tensor(v)) = node.attrs.get("value") {
        return Ok(vec![v.clone()]);
    }
    if let Some(OwnedAttr::Float(f)) = node.attrs.get("value_float") {
        return Ok(vec![HostVal::ConstFloat {
            data: Arc::from([*f]),
            shape: SmallVec::from_slice(&[1]),
        }]);
    }
    if let Some(OwnedAttr::Int(i)) = node.attrs.get("value_int") {
        return Ok(vec![HostVal::Int64 {
            data: vec![*i],
            shape: SmallVec::new(),
        }]);
    }
    if let Some(OwnedAttr::Floats(fs)) = node.attrs.get("value_floats") {
        return Ok(vec![HostVal::ConstFloat {
            data: Arc::from(fs.as_slice()),
            shape: SmallVec::from_slice(&[fs.len()]),
        }]);
    }
    if let Some(OwnedAttr::Ints(is)) = node.attrs.get("value_ints") {
        return Ok(vec![HostVal::Int64 {
            data: is.clone(),
            shape: SmallVec::from_slice(&[is.len()]),
        }]);
    }
    Err(OnnxError::InvalidGraph(format!(
        "Constant node '{}' missing supported value attribute",
        node.name
    )))
}

fn exec_constant_of_shape(
    node: &CompiledNode,
    statics: &[Option<HostVal>],
    ws: &mut OnnxWorkspace,
) -> OnnxResult<Vec<HostVal>> {
    use plan::OwnedAttr;
    let shape_i64 = get_input(node, 0, statics, &ws.slots)?.to_i64_vec();
    let mut shape = SmallShape::with_capacity(shape_i64.len());
    for d in shape_i64 {
        shape.push(
            usize::try_from(d).map_err(|_| {
                OnnxError::InvalidGraph(format!("negative ConstantOfShape dim {d}"))
            })?,
        );
    }
    let n: usize = shape
        .iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b))
        .ok_or_else(|| OnnxError::InvalidGraph("ConstantOfShape overflow".into()))?;
    match node.attrs.get("value") {
        Some(OwnedAttr::Tensor(HostVal::Int64 { data, .. })) => {
            let fill = data.first().copied().unwrap_or(0);
            Ok(vec![HostVal::Int64 {
                data: vec![fill; n],
                shape,
            }])
        }
        Some(OwnedAttr::Tensor(v @ (HostVal::ConstFloat { .. } | HostVal::Float { .. }))) => {
            let fill = v
                .as_f32_slice()
                .and_then(|s| s.first())
                .copied()
                .unwrap_or(0.0);
            let out_shape = if shape.is_empty() {
                SmallVec::from_slice(&[1])
            } else {
                shape
            };
            let data = ws.pool.take_f32_filled(n.max(1), fill);
            Ok(vec![HostVal::Float {
                data,
                shape: out_shape,
            }])
        }
        Some(OwnedAttr::Tensor(HostVal::Float64 { data, .. })) => {
            let fill = data.first().copied().unwrap_or(0.0);
            Ok(vec![HostVal::Float64 {
                data: vec![fill; n],
                shape,
            }])
        }
        _ => {
            let out_shape = if shape.is_empty() {
                SmallVec::from_slice(&[1])
            } else {
                shape
            };
            let data = ws.pool.take_f32_filled(n.max(1), 0.0);
            Ok(vec![HostVal::Float {
                data,
                shape: out_shape,
            }])
        }
    }
}

fn exec_cast(
    node: &CompiledNode,
    statics: &[Option<HostVal>],
    ws: &mut OnnxWorkspace,
) -> OnnxResult<Vec<HostVal>> {
    let x = get_input(node, 0, statics, &ws.slots)?;
    let to_code = node
        .attr_int("to")
        .ok_or_else(|| OnnxError::InvalidGraph("Cast missing 'to' attribute".into()))?;
    let to = ElementType::from(to_code as i32);
    let shape = SmallShape::from_slice(x.shape());
    match to {
        ElementType::Float => {
            let data = x.to_f32_vec();
            let t_shape = if shape.is_empty() {
                SmallVec::from_slice(&[1])
            } else {
                shape
            };
            Ok(vec![HostVal::Float {
                data,
                shape: t_shape,
            }])
        }
        ElementType::Int64 | ElementType::Int32 | ElementType::Uint8 | ElementType::Bool => {
            Ok(vec![HostVal::Int64 {
                data: x.to_i64_vec(),
                shape,
            }])
        }
        ElementType::Double => {
            let f = x.to_f32_vec();
            Ok(vec![HostVal::Float64 {
                data: f.into_iter().map(f64::from).collect(),
                shape,
            }])
        }
        other => Err(OnnxError::InvalidGraph(format!(
            "unsupported Cast target {other:?}"
        ))),
    }
}

fn exec_prelu(
    node: &CompiledNode,
    statics: &[Option<HostVal>],
    ws: &mut OnnxWorkspace,
) -> OnnxResult<Vec<HostVal>> {
    let x = get_input(node, 0, statics, &ws.slots)?;
    let slope = get_input(node, 1, statics, &ws.slots)?;
    let x_buf = x
        .as_f32_slice()
        .ok_or_else(|| OnnxError::InvalidGraph("PRelu X must be Float".into()))?;
    let s_buf = slope
        .as_f32_slice()
        .ok_or_else(|| OnnxError::InvalidGraph("PRelu slope must be Float".into()))?;
    let xs = x.shape();
    let ss = slope.shape();
    let shape = SmallShape::from_slice(xs);

    if xs.len() == 4 {
        let (batch, channels, spatial) = (xs[0], xs[1], xs[2] * xs[3]);
        let is_channel_slope = (ss == [channels, 1, 1])
            || (ss == [1, channels, 1, 1])
            || (ss.len() == 1 && ss[0] == channels && spatial == 1);
        if is_channel_slope {
            let mut out = ws.pool.take_f32_overwrite(x_buf.len());
            for n in 0..batch {
                for (c, &sc) in s_buf.iter().enumerate() {
                    let base = (n * channels + c) * spatial;
                    let src = &x_buf[base..base + spatial];
                    let dst = &mut out[base..base + spatial];
                    for (d, &v) in dst.iter_mut().zip(src.iter()) {
                        *d = if v >= 0.0 { v } else { v * sc };
                    }
                }
            }
            return Ok(vec![HostVal::Float { data: out, shape }]);
        }
    }

    let out_shape = broadcast_shapes(xs, ss)?;
    let mut out = ws.pool.take_f32_overwrite(out_shape.iter().product());
    binary_broadcast_f32_into(x_buf, xs, s_buf, ss, &out_shape, &mut out, |v, s| {
        if v >= 0.0 {
            v
        } else {
            v * s
        }
    });
    Ok(vec![HostVal::Float {
        data: out,
        shape: out_shape,
    }])
}

fn exec_clip(
    node: &CompiledNode,
    statics: &[Option<HostVal>],
    ws: &mut OnnxWorkspace,
) -> OnnxResult<Vec<HostVal>> {
    let x = get_input(node, 0, statics, &ws.slots)?;
    let src = x
        .as_f32_slice()
        .ok_or_else(|| OnnxError::InvalidGraph("Clip X must be Float".into()))?;
    let shape = SmallShape::from_slice(x.shape());
    let min_v = if let Some(m) = get_opt_input(node, 1, statics, &ws.slots) {
        m.to_f32_vec().first().copied().unwrap_or(f32::NEG_INFINITY)
    } else {
        node.attr_float("min").unwrap_or(f32::NEG_INFINITY)
    };
    let max_v = if let Some(m) = get_opt_input(node, 2, statics, &ws.slots) {
        m.to_f32_vec().first().copied().unwrap_or(f32::INFINITY)
    } else {
        node.attr_float("max").unwrap_or(f32::INFINITY)
    };
    let mut dst = ws.pool.take_f32_overwrite(src.len());
    for (d, &v) in dst.iter_mut().zip(src.iter()) {
        let mut r = v;
        if r < min_v {
            r = min_v;
        }
        if r > max_v {
            r = max_v;
        }
        *d = r;
    }
    Ok(vec![HostVal::Float { data: dst, shape }])
}

fn binary_broadcast_f32_into<F>(
    a: &[f32],
    sa: &[usize],
    b: &[f32],
    sb: &[usize],
    out_shape: &[usize],
    out: &mut [f32],
    f: F,
) where
    F: Fn(f32, f32) -> f32,
{
    let nd = out_shape.len();
    let mut strides_a = [0usize; 8];
    let mut strides_b = [0usize; 8];
    if nd <= 8 {
        let mut st = 1usize;
        for i in (0..sa.len()).rev() {
            let d = sa[i];
            strides_a[nd - sa.len() + i] = if d == 1 { 0 } else { st };
            st *= d;
        }
        st = 1;
        for i in (0..sb.len()).rev() {
            let d = sb[i];
            strides_b[nd - sb.len() + i] = if d == 1 { 0 } else { st };
            st *= d;
        }
        for (linear, slot) in out.iter_mut().enumerate() {
            let mut rem = linear;
            let mut ia = 0usize;
            let mut ib = 0usize;
            for axis in (0..nd).rev() {
                let dim = out_shape[axis];
                let coord = rem % dim;
                rem /= dim;
                ia += coord * strides_a[axis];
                ib += coord * strides_b[axis];
            }
            *slot = f(a[ia], b[ib]);
        }
        return;
    }
    let mut sa_v = vec![0usize; nd];
    let mut sb_v = vec![0usize; nd];
    let mut st = 1usize;
    for i in (0..sa.len()).rev() {
        let d = sa[i];
        sa_v[nd - sa.len() + i] = if d == 1 { 0 } else { st };
        st *= d;
    }
    st = 1;
    for i in (0..sb.len()).rev() {
        let d = sb[i];
        sb_v[nd - sb.len() + i] = if d == 1 { 0 } else { st };
        st *= d;
    }
    for (linear, slot) in out.iter_mut().enumerate() {
        let mut rem = linear;
        let mut ia = 0usize;
        let mut ib = 0usize;
        for axis in (0..nd).rev() {
            let dim = out_shape[axis];
            let coord = rem % dim;
            rem /= dim;
            ia += coord * sa_v[axis];
            ib += coord * sb_v[axis];
        }
        *slot = f(a[ia], b[ib]);
    }
}

fn exec_binary(
    node: &CompiledNode,
    statics: &[Option<HostVal>],
    ws: &mut OnnxWorkspace,
) -> OnnxResult<Vec<HostVal>> {
    let a = get_input(node, 0, statics, &ws.slots)?;
    let b = get_input(node, 1, statics, &ws.slots)?;
    match (a.as_f32_slice(), b.as_f32_slice()) {
        (Some(ta), Some(tb)) => {
            let sa = a.shape();
            let sb = b.shape();
            if sa == sb {
                let mut out = ws.pool.take_f32_overwrite(ta.len());
                binary_same_shape(node.op.as_str(), ta, tb, &mut out);
                return Ok(vec![HostVal::Float {
                    data: out,
                    shape: SmallShape::from_slice(sa),
                }]);
            }
            let out_shape = broadcast_shapes(sa, sb)?;
            let mut out = ws.pool.take_f32_overwrite(out_shape.iter().product());
            match node.op.as_str() {
                "Add" => {
                    binary_broadcast_f32_into(ta, sa, tb, sb, &out_shape, &mut out, |x, y| x + y)
                }
                "Sub" => {
                    binary_broadcast_f32_into(ta, sa, tb, sb, &out_shape, &mut out, |x, y| x - y)
                }
                "Mul" => {
                    binary_broadcast_f32_into(ta, sa, tb, sb, &out_shape, &mut out, |x, y| x * y)
                }
                "Div" => {
                    binary_broadcast_f32_into(ta, sa, tb, sb, &out_shape, &mut out, |x, y| x / y)
                }
                _ => unreachable!(),
            }
            Ok(vec![HostVal::Float {
                data: out,
                shape: out_shape,
            }])
        }
        _ => match (a, b) {
            (
                HostVal::Int64 {
                    data: da,
                    shape: sa,
                },
                HostVal::Int64 {
                    data: db,
                    shape: sb,
                },
            ) => {
                let out_shape = broadcast_shapes(sa, sb)?;
                let n: usize = out_shape.iter().product();
                let mut out = Vec::with_capacity(n);
                let nd = out_shape.len();
                let mut strides_a = vec![0usize; nd];
                let mut strides_b = vec![0usize; nd];
                let mut st = 1usize;
                for i in (0..sa.len()).rev() {
                    let d = sa[i];
                    strides_a[nd - sa.len() + i] = if d == 1 { 0 } else { st };
                    st *= d;
                }
                st = 1;
                for i in (0..sb.len()).rev() {
                    let d = sb[i];
                    strides_b[nd - sb.len() + i] = if d == 1 { 0 } else { st };
                    st *= d;
                }
                for linear in 0..n {
                    let mut rem = linear;
                    let mut ia = 0usize;
                    let mut ib = 0usize;
                    for axis in (0..nd).rev() {
                        let dim = out_shape[axis];
                        let coord = rem % dim;
                        rem /= dim;
                        ia += coord * strides_a[axis];
                        ib += coord * strides_b[axis];
                    }
                    let va = da[ia];
                    let vb = db[ib];
                    let res = match node.op.as_str() {
                        "Add" => va.wrapping_add(vb),
                        "Sub" => va.wrapping_sub(vb),
                        "Mul" => va.wrapping_mul(vb),
                        "Div" => {
                            if vb == 0 {
                                return Err(OnnxError::InvalidGraph(
                                    "Int64 division by zero".into(),
                                ));
                            }
                            if va == i64::MIN && vb == -1 {
                                return Err(OnnxError::InvalidGraph(
                                    "Int64 division overflow".into(),
                                ));
                            }
                            va / vb
                        }
                        _ => unreachable!(),
                    };
                    out.push(res);
                }
                Ok(vec![HostVal::Int64 {
                    data: out,
                    shape: out_shape,
                }])
            }
            _ => Err(OnnxError::InvalidGraph(format!(
                "mismatched operand types for {}",
                node.op
            ))),
        },
    }
}

fn exec_conv2d(
    node: &CompiledNode,
    statics: &[Option<HostVal>],
    ws: &mut OnnxWorkspace,
    num_threads: usize,
) -> OnnxResult<Vec<HostVal>> {
    let cp = node
        .conv
        .as_ref()
        .ok_or_else(|| OnnxError::InvalidGraph("missing compiled ConvPlan".into()))?;
    let x_val = get_input(node, 0, statics, &ws.slots)?;
    let x_slice = x_val
        .as_f32_slice()
        .ok_or_else(|| OnnxError::InvalidGraph("Conv X must be Float".into()))?;
    let xs = x_val.shape();
    if xs.len() != 4 {
        return Err(OnnxError::InvalidGraph(format!(
            "Conv expects 4D NCHW input, got {xs:?}"
        )));
    }

    let dyn_w_val = if cp.static_w.is_none() {
        Some(get_input(node, 1, statics, &ws.slots)?)
    } else {
        None
    };
    let (w_slice, ws_shape): (&[f32], [usize; 4]) = if let Some((ref w_arc, shape)) = cp.static_w {
        (w_arc.as_ref(), shape)
    } else {
        let wv = dyn_w_val.expect("checked above");
        let wsh = wv.shape();
        if wsh.len() != 4 {
            return Err(OnnxError::InvalidGraph(format!(
                "Conv expects 4D weight, got {wsh:?}"
            )));
        }
        let wsl = wv
            .as_f32_slice()
            .ok_or_else(|| OnnxError::InvalidGraph("Conv W must be Float".into()))?;
        (wsl, [wsh[0], wsh[1], wsh[2], wsh[3]])
    };

    let dyn_b_val = if cp.static_bias.is_none() {
        get_opt_input(node, 2, statics, &ws.slots)
    } else {
        None
    };
    let b_slice: Option<&[f32]> = if let Some(ref b_arc) = cp.static_bias {
        Some(b_arc.as_ref())
    } else if let Some(bv) = dyn_b_val {
        Some(
            bv.as_f32_slice()
                .ok_or_else(|| OnnxError::InvalidGraph("Conv bias must be Float".into()))?,
        )
    } else {
        None
    };

    let (batch, c_in, in_h, in_w) = (xs[0], xs[1], xs[2], xs[3]);
    let (c_out, c_in_per_group, kh, kw) = (ws_shape[0], ws_shape[1], ws_shape[2], ws_shape[3]);
    if kh == 0 || kw == 0 {
        return Err(OnnxError::InvalidGraph(format!(
            "Conv kernel spatial dimensions must be > 0, got [{kh}, {kw}]"
        )));
    }
    let group = cp.group;
    if c_in != c_in_per_group * group || !c_out.is_multiple_of(group) {
        return Err(OnnxError::InvalidGraph(format!(
            "Conv group mismatch: c_in={c_in}, c_out={c_out}, group={group}, w_c_in={c_in_per_group}"
        )));
    }
    if let Some(bs) = b_slice {
        if bs.len() != c_out {
            return Err(OnnxError::InvalidGraph(format!(
                "Conv bias length {} != c_out {c_out}",
                bs.len()
            )));
        }
    }

    let [mut pt, mut pl, mut pb, mut pr] = compute_auto_pads(
        &cp.auto_pad,
        [in_h, in_w],
        [kh, kw],
        [cp.sh, cp.sw],
        [cp.dh, cp.dw],
        if cp.has_explicit_pads {
            &cp.explicit_pads
        } else {
            &[0, 0, 0, 0]
        },
    );
    pt += cp.extra_pads[0];
    pl += cp.extra_pads[1];
    pb += cp.extra_pads[2];
    pr += cp.extra_pads[3];

    let k_eff_h = cp.dh * (kh - 1) + 1;
    let k_eff_w = cp.dw * (kw - 1) + 1;
    let out_h = (in_h + pt + pb)
        .checked_sub(k_eff_h)
        .ok_or_else(|| OnnxError::InvalidGraph("Conv kernel taller than padded input".into()))?
        / cp.sh
        + 1;
    let out_w = (in_w + pl + pr)
        .checked_sub(k_eff_w)
        .ok_or_else(|| OnnxError::InvalidGraph("Conv kernel wider than padded input".into()))?
        / cp.sw
        + 1;
    let out_shape = SmallShape::from_slice(&[batch, c_out, out_h, out_w]);
    let in_hw = in_h * in_w;
    let out_hw = out_h * out_w;
    let k_hw = kh * kw;
    let out_len = batch * c_out * out_hw;

    // Resolve fused residual input if shape matches `[batch, c_out, out_h, out_w]`.
    let res_val = cp
        .residual_slot
        .and_then(|rs| get_slot(statics, &ws.slots, rs));
    let (fused_res_slice, deferred_add) = match res_val {
        Some(rv) => match rv.as_f32_slice() {
            Some(rsl) if rv.shape() == out_shape.as_slice() => (Some(rsl), None),
            Some(rsl) => (None, Some((rsl, rv.shape()))),
            None => {
                return Err(OnnxError::InvalidGraph(
                    "fused Conv+Add residual must be Float".into(),
                ))
            }
        },
        None => (None, None),
    };
    let no_act = FusedActivation::None;
    let inline_act = if deferred_add.is_some() {
        &no_act
    } else {
        &cp.act
    };

    let mut dst = ws.pool.take_f32_overwrite(out_len);

    if group == 1 {
        // Fast path 0: direct `3x3 stride=2 group=1` (zero `im2col`, zero `pack_b`, RGB NEON stem).
        if kh == 3 && kw == 3 && cp.sh == 2 && cp.sw == 2 && cp.dh == 1 && cp.dw == 1 && c_in == 3 {
            conv3x3_s2_group1_fused(
                x_slice,
                w_slice,
                b_slice,
                fused_res_slice,
                inline_act,
                batch,
                c_in,
                c_out,
                in_h,
                in_w,
                pt,
                pl,
                out_h,
                out_w,
                &mut dst,
                num_threads,
            );
        } else {
            let k_dim = c_in * k_hw;
            let dyn_packed;
            let a_packed: &[f32] = if let Some(ref p) = cp.packed_w {
                p.as_ref()
            } else {
                dyn_packed = pack_a_panels(w_slice, c_out, k_dim);
                &dyn_packed
            };

            if kh == 1
                && kw == 1
                && cp.sh == 1
                && cp.sw == 1
                && pt == 0
                && pb == 0
                && pl == 0
                && pr == 0
            {
                for n in 0..batch {
                    let res_n =
                        fused_res_slice.map(|r| &r[n * c_out * out_hw..(n + 1) * c_out * out_hw]);
                    gemm_f32_fused(
                        c_out,
                        c_in,
                        out_hw,
                        a_packed,
                        &x_slice[n * c_in * in_hw..(n + 1) * c_in * in_hw],
                        b_slice,
                        res_n,
                        inline_act,
                        &mut dst[n * c_out * out_hw..(n + 1) * c_out * out_hw],
                        &mut ws.pool.packed_b,
                        num_threads,
                    );
                }
            } else {
                let col_len = k_dim * out_hw;
                if ws.pool.im2col.len() < col_len {
                    ws.pool.im2col.resize(col_len, 0.0);
                }
                for n in 0..batch {
                    let col_slice = &mut ws.pool.im2col[..col_len];
                    im2col_2d_nchw(
                        &x_slice[n * c_in * in_hw..(n + 1) * c_in * in_hw],
                        c_in,
                        in_h,
                        in_w,
                        kh,
                        kw,
                        cp.sh,
                        cp.sw,
                        cp.dh,
                        cp.dw,
                        pt,
                        pl,
                        pb,
                        pr,
                        out_h,
                        out_w,
                        col_slice,
                        num_threads,
                    );
                    let res_n =
                        fused_res_slice.map(|r| &r[n * c_out * out_hw..(n + 1) * c_out * out_hw]);
                    gemm_f32_fused(
                        c_out,
                        k_dim,
                        out_hw,
                        a_packed,
                        col_slice,
                        b_slice,
                        res_n,
                        inline_act,
                        &mut dst[n * c_out * out_hw..(n + 1) * c_out * out_hw],
                        &mut ws.pool.packed_b,
                        num_threads,
                    );
                }
            }
        }
    } else if c_in_per_group == 1
        && kh == 3
        && kw == 3
        && cp.dh == 1
        && cp.dw == 1
        && cp.sh == cp.sw
        && (cp.sh == 1 || cp.sh == 2)
        && c_out == group
    {
        dwconv3x3_fused(
            x_slice,
            w_slice,
            b_slice,
            fused_res_slice,
            inline_act,
            batch,
            c_out,
            in_h,
            in_w,
            cp.sh,
            pt,
            pl,
            out_h,
            out_w,
            &mut dst,
            num_threads,
        );
    } else if c_in_per_group == 1 {
        let c_out_g = c_out / group;
        for n in 0..batch {
            for oc in 0..c_out {
                let ic = oc / c_out_g;
                let in_plane = &x_slice[(n * c_in + ic) * in_hw..(n * c_in + ic + 1) * in_hw];
                let w_kern = &w_slice[oc * k_hw..(oc + 1) * k_hw];
                let out_plane = &mut dst[(n * c_out + oc) * out_hw..(n * c_out + oc + 1) * out_hw];
                let res_plane = fused_res_slice
                    .map(|r| &r[(n * c_out + oc) * out_hw..(n * c_out + oc + 1) * out_hw]);
                let bias_v = b_slice.map_or(0.0_f32, |bs| bs[oc]);
                for oh in 0..out_h {
                    let row_out = &mut out_plane[oh * out_w..(oh + 1) * out_w];
                    let res_row = res_plane.map(|r| &r[oh * out_w..(oh + 1) * out_w]);
                    for (ow, slot) in row_out.iter_mut().enumerate() {
                        let mut acc = bias_v;
                        for ky in 0..kh {
                            let iy = (oh * cp.sh + ky * cp.dh) as isize - pt as isize;
                            if iy < 0 || iy >= in_h as isize {
                                continue;
                            }
                            let in_row = iy as usize * in_w;
                            let k_row = ky * kw;
                            for kx in 0..kw {
                                let ix = (ow * cp.sw + kx * cp.dw) as isize - pl as isize;
                                if ix >= 0 && ix < in_w as isize {
                                    acc = in_plane[in_row + ix as usize]
                                        .mul_add(w_kern[k_row + kx], acc);
                                }
                            }
                        }
                        if let Some(rr) = res_row {
                            acc += rr[ow];
                        }
                        *slot = apply_act_scalar(acc, inline_act, oc);
                    }
                }
            }
        }
    } else {
        let c_out_g = c_out / group;
        for n in 0..batch {
            for g in 0..group {
                let ic_base = g * c_in_per_group;
                let oc_base = g * c_out_g;
                for oc_local in 0..c_out_g {
                    let oc = oc_base + oc_local;
                    let bias_v = b_slice.map_or(0.0_f32, |bs| bs[oc]);
                    let out_plane =
                        &mut dst[(n * c_out + oc) * out_hw..(n * c_out + oc + 1) * out_hw];
                    let res_plane = fused_res_slice
                        .map(|r| &r[(n * c_out + oc) * out_hw..(n * c_out + oc + 1) * out_hw]);
                    for oh in 0..out_h {
                        for ow in 0..out_w {
                            let mut acc = bias_v;
                            for ic_local in 0..c_in_per_group {
                                let ic = ic_base + ic_local;
                                let in_plane =
                                    &x_slice[(n * c_in + ic) * in_hw..(n * c_in + ic + 1) * in_hw];
                                let w_base = (oc * c_in_per_group + ic_local) * k_hw;
                                for ky in 0..kh {
                                    let iy = (oh * cp.sh + ky * cp.dh) as isize - pt as isize;
                                    if iy < 0 || iy >= in_h as isize {
                                        continue;
                                    }
                                    let in_row = iy as usize * in_w;
                                    let k_row = w_base + ky * kw;
                                    for kx in 0..kw {
                                        let ix = (ow * cp.sw + kx * cp.dw) as isize - pl as isize;
                                        if ix >= 0 && ix < in_w as isize {
                                            acc = in_plane[in_row + ix as usize]
                                                .mul_add(w_slice[k_row + kx], acc);
                                        }
                                    }
                                }
                            }
                            if let Some(rp) = res_plane {
                                acc += rp[oh * out_w + ow];
                            }
                            out_plane[oh * out_w + ow] = apply_act_scalar(acc, inline_act, oc);
                        }
                    }
                }
            }
        }
    }

    if let Some((rsl, rsh)) = deferred_add {
        let final_shape = broadcast_shapes(&out_shape, rsh)?;
        let mut out = ws.pool.take_f32_overwrite(final_shape.iter().product());
        binary_broadcast_f32_into(
            &dst,
            &out_shape,
            rsl,
            rsh,
            &final_shape,
            &mut out,
            |a, b| a + b,
        );
        ws.pool.recycle(HostVal::Float {
            data: dst,
            shape: out_shape,
        });
        if !matches!(cp.act, FusedActivation::None) && final_shape.len() == 4 {
            let (fb, fc, fh, fw) = (
                final_shape[0],
                final_shape[1],
                final_shape[2],
                final_shape[3],
            );
            let fhw = fh * fw;
            for n in 0..fb {
                for ch in 0..fc {
                    let base = (n * fc + ch) * fhw;
                    for v in &mut out[base..base + fhw] {
                        *v = apply_act_scalar(*v, &cp.act, ch);
                    }
                }
            }
        }
        return Ok(vec![HostVal::Float {
            data: out,
            shape: final_shape,
        }]);
    }

    Ok(vec![HostVal::Float {
        data: dst,
        shape: out_shape,
    }])
}

fn exec_max_pool2d(
    node: &CompiledNode,
    statics: &[Option<HostVal>],
    ws: &mut OnnxWorkspace,
    num_threads: usize,
) -> OnnxResult<Vec<HostVal>> {
    let x_val = get_input(node, 0, statics, &ws.slots)?;
    let src = x_val
        .as_f32_slice()
        .ok_or_else(|| OnnxError::InvalidGraph("MaxPool X must be Float".into()))?;
    let xs = x_val.shape();
    if xs.len() != 4 {
        return Err(OnnxError::InvalidGraph(format!(
            "MaxPool expects 4D NCHW input, got {xs:?}"
        )));
    }
    let (batch, channels, in_h, in_w) = (xs[0], xs[1], xs[2], xs[3]);
    let kshape = node
        .attr_ints("kernel_shape")
        .filter(|k| !k.is_empty())
        .ok_or_else(|| OnnxError::InvalidGraph("MaxPool missing kernel_shape".into()))?;
    let kh = kshape[0].max(1) as usize;
    let kw = kshape.get(1).copied().unwrap_or(kh as i64).max(1) as usize;
    let strides = node.attr_ints("strides").unwrap_or(&[1, 1]);
    let sh = strides.first().copied().unwrap_or(1).max(1) as usize;
    let sw = strides.get(1).copied().unwrap_or(sh as i64).max(1) as usize;
    let dilations = node.attr_ints("dilations").unwrap_or(&[1, 1]);
    let dh = dilations.first().copied().unwrap_or(1).max(1) as usize;
    let dw = dilations.get(1).copied().unwrap_or(dh as i64).max(1) as usize;
    let explicit_pads = node.attr_ints("pads").unwrap_or(&[0, 0, 0, 0]);
    let auto_pad = node.attr_str("auto_pad").unwrap_or("NOTSET");
    let ceil_mode = node.attr_int("ceil_mode").unwrap_or(0) != 0;

    let [pt, pl, pb, pr] = compute_auto_pads(
        auto_pad,
        [in_h, in_w],
        [kh, kw],
        [sh, sw],
        [dh, dw],
        explicit_pads,
    );
    let eff_kh = dh * (kh - 1) + 1;
    let eff_kw = dw * (kw - 1) + 1;
    let span_h = (in_h + pt + pb)
        .checked_sub(eff_kh)
        .ok_or_else(|| OnnxError::InvalidGraph("MaxPool kernel taller than padded input".into()))?;
    let span_w = (in_w + pl + pr)
        .checked_sub(eff_kw)
        .ok_or_else(|| OnnxError::InvalidGraph("MaxPool kernel wider than padded input".into()))?;
    let mut out_h = if ceil_mode {
        span_h.div_ceil(sh) + 1
    } else {
        span_h / sh + 1
    };
    let mut out_w = if ceil_mode {
        span_w.div_ceil(sw) + 1
    } else {
        span_w / sw + 1
    };
    if ceil_mode {
        while out_h > 1 && (out_h - 1) * sh >= in_h + pt {
            out_h -= 1;
        }
        while out_w > 1 && (out_w - 1) * sw >= in_w + pl {
            out_w -= 1;
        }
    }

    let in_hw = in_h * in_w;
    let out_hw = out_h * out_w;
    let mut dst = ws.pool.take_f32_overwrite(batch * channels * out_hw);

    if kh == 2 && kw == 2 && sh == 2 && sw == 2 && dh == 1 && dw == 1 && pt == 0 && pl == 0 {
        max_pool2x2_s2(
            src,
            batch,
            channels,
            in_h,
            in_w,
            out_h,
            out_w,
            &mut dst,
            num_threads,
        );
    } else {
        let interior_y_start = pt.div_ceil(sh).min(out_h);
        let interior_y_end = if in_h + pt >= eff_kh {
            (((in_h + pt - eff_kh) / sh) + 1).min(out_h)
        } else {
            0
        };
        let interior_x_start = pl.div_ceil(sw).min(out_w);
        let interior_x_end = if in_w + pl >= eff_kw {
            (((in_w + pl - eff_kw) / sw) + 1).min(out_w)
        } else {
            0
        };
        for nc in 0..batch * channels {
            let in_plane = &src[nc * in_hw..(nc + 1) * in_hw];
            let out_plane = &mut dst[nc * out_hw..(nc + 1) * out_hw];
            for oh in 0..out_h {
                let row_out = &mut out_plane[oh * out_w..(oh + 1) * out_w];
                let y_in = oh >= interior_y_start && oh < interior_y_end;
                for (ow, slot) in row_out.iter_mut().enumerate() {
                    let mut best = f32::NEG_INFINITY;
                    if y_in && ow >= interior_x_start && ow < interior_x_end {
                        let ix0 = ow * sw - pl;
                        for ky in 0..kh {
                            let in_row = ((oh * sh + ky * dh) - pt) * in_w + ix0;
                            for kx in 0..kw {
                                let v = in_plane[in_row + kx * dw];
                                if v > best {
                                    best = v;
                                }
                            }
                        }
                    } else {
                        for ky in 0..kh {
                            let iy = (oh * sh + ky * dh) as isize - pt as isize;
                            if iy < 0 || iy >= in_h as isize {
                                continue;
                            }
                            let in_row = iy as usize * in_w;
                            for kx in 0..kw {
                                let ix = (ow * sw + kx * dw) as isize - pl as isize;
                                if ix < 0 || ix >= in_w as isize {
                                    continue;
                                }
                                let v = in_plane[in_row + ix as usize];
                                if v > best {
                                    best = v;
                                }
                            }
                        }
                    }
                    *slot = best;
                }
            }
        }
    }

    Ok(vec![HostVal::Float {
        data: dst,
        shape: SmallShape::from_slice(&[batch, channels, out_h, out_w]),
    }])
}

fn exec_avg_pool2d(
    node: &CompiledNode,
    statics: &[Option<HostVal>],
    ws: &mut OnnxWorkspace,
) -> OnnxResult<Vec<HostVal>> {
    let x_val = get_input(node, 0, statics, &ws.slots)?;
    let src = x_val
        .as_f32_slice()
        .ok_or_else(|| OnnxError::InvalidGraph("AveragePool X must be Float".into()))?;
    let xs = x_val.shape();
    if xs.len() != 4 {
        return Err(OnnxError::InvalidGraph(format!(
            "AveragePool expects 4D NCHW input, got {xs:?}"
        )));
    }
    let (batch, channels, in_h, in_w) = (xs[0], xs[1], xs[2], xs[3]);
    let kshape = node
        .attr_ints("kernel_shape")
        .filter(|k| !k.is_empty())
        .ok_or_else(|| OnnxError::InvalidGraph("AveragePool missing kernel_shape".into()))?;
    let kh = kshape[0].max(1) as usize;
    let kw = kshape.get(1).copied().unwrap_or(kh as i64).max(1) as usize;
    let strides = node.attr_ints("strides").unwrap_or(&[1, 1]);
    let sh = strides.first().copied().unwrap_or(1).max(1) as usize;
    let sw = strides.get(1).copied().unwrap_or(sh as i64).max(1) as usize;
    let explicit_pads = node.attr_ints("pads").unwrap_or(&[0, 0, 0, 0]);
    let auto_pad = node.attr_str("auto_pad").unwrap_or("NOTSET");
    let count_include_pad = node.attr_int("count_include_pad").unwrap_or(0) != 0;
    let ceil_mode = node.attr_int("ceil_mode").unwrap_or(0) != 0;
    let [pt, pl, pb, pr] = compute_auto_pads(
        auto_pad,
        [in_h, in_w],
        [kh, kw],
        [sh, sw],
        [1, 1],
        explicit_pads,
    );
    let span_h = (in_h + pt + pb).checked_sub(kh).ok_or_else(|| {
        OnnxError::InvalidGraph("AveragePool kernel taller than padded input".into())
    })?;
    let span_w = (in_w + pl + pr).checked_sub(kw).ok_or_else(|| {
        OnnxError::InvalidGraph("AveragePool kernel wider than padded input".into())
    })?;
    let mut out_h = if ceil_mode {
        span_h.div_ceil(sh) + 1
    } else {
        span_h / sh + 1
    };
    let mut out_w = if ceil_mode {
        span_w.div_ceil(sw) + 1
    } else {
        span_w / sw + 1
    };
    if ceil_mode {
        while out_h > 1 && (out_h - 1) * sh >= in_h + pt {
            out_h -= 1;
        }
        while out_w > 1 && (out_w - 1) * sw >= in_w + pl {
            out_w -= 1;
        }
    }

    let mut dst = ws.pool.take_f32_overwrite(batch * channels * out_h * out_w);
    for n in 0..batch {
        for c in 0..channels {
            let base_in = (n * channels + c) * in_h * in_w;
            let base_out = (n * channels + c) * out_h * out_w;
            for oh in 0..out_h {
                for ow in 0..out_w {
                    let mut sum = 0.0_f32;
                    let mut count = 0usize;
                    for ky in 0..kh {
                        let iy = (oh * sh + ky) as isize - pt as isize;
                        for kx in 0..kw {
                            let ix = (ow * sw + kx) as isize - pl as isize;
                            if iy >= 0 && iy < in_h as isize && ix >= 0 && ix < in_w as isize {
                                sum += src[base_in + iy as usize * in_w + ix as usize];
                                count += 1;
                            } else if count_include_pad {
                                count += 1;
                            }
                        }
                    }
                    dst[base_out + oh * out_w + ow] =
                        if count > 0 { sum / count as f32 } else { 0.0 };
                }
            }
        }
    }
    Ok(vec![HostVal::Float {
        data: dst,
        shape: SmallShape::from_slice(&[batch, channels, out_h, out_w]),
    }])
}

fn exec_global_avg_pool2d(
    node: &CompiledNode,
    statics: &[Option<HostVal>],
    ws: &mut OnnxWorkspace,
) -> OnnxResult<Vec<HostVal>> {
    let x_val = get_input(node, 0, statics, &ws.slots)?;
    let src = x_val
        .as_f32_slice()
        .ok_or_else(|| OnnxError::InvalidGraph("GlobalAveragePool X must be Float".into()))?;
    let xs = x_val.shape();
    if xs.len() != 4 {
        return Err(OnnxError::InvalidGraph(
            "GlobalAveragePool expects 4D NCHW input".into(),
        ));
    }
    let (batch, channels, h, w) = (xs[0], xs[1], xs[2], xs[3]);
    let area = (h * w).max(1) as f32;
    let mut dst = ws.pool.take_f32_overwrite(batch * channels);
    for (nc, slot) in dst.iter_mut().enumerate() {
        let base = nc * h * w;
        let sum: f32 = src[base..base + h * w].iter().copied().sum();
        *slot = sum / area;
    }
    Ok(vec![HostVal::Float {
        data: dst,
        shape: SmallShape::from_slice(&[batch, channels, 1, 1]),
    }])
}

fn exec_batch_norm(
    node: &CompiledNode,
    statics: &[Option<HostVal>],
    ws: &mut OnnxWorkspace,
) -> OnnxResult<Vec<HostVal>> {
    let x_val = get_input(node, 0, statics, &ws.slots)?;
    let src = x_val
        .as_f32_slice()
        .ok_or_else(|| OnnxError::InvalidGraph("BatchNormalization X must be Float".into()))?;
    let scale = get_input(node, 1, statics, &ws.slots)?.to_f32_vec();
    let bias = get_input(node, 2, statics, &ws.slots)?.to_f32_vec();
    let mean = get_input(node, 3, statics, &ws.slots)?.to_f32_vec();
    let var = get_input(node, 4, statics, &ws.slots)?.to_f32_vec();
    let eps = node.attr_float("epsilon").unwrap_or(1e-5);
    let xs = x_val.shape();
    if xs.len() < 2 {
        return Err(OnnxError::InvalidGraph(
            "BatchNormalization requires rank >= 2".into(),
        ));
    }
    let batch = xs[0];
    let channels = xs[1];
    if scale.len() != channels
        || bias.len() != channels
        || mean.len() != channels
        || var.len() != channels
    {
        return Err(OnnxError::InvalidGraph(format!(
            "BatchNormalization parameter lengths (scale={}, bias={}, mean={}, var={}) must match channels={channels}",
            scale.len(),
            bias.len(),
            mean.len(),
            var.len()
        )));
    }
    let spatial: usize = xs[2..].iter().product();
    let mut vals = ws.pool.take_f32_overwrite(src.len());
    for n in 0..batch {
        for c in 0..channels {
            let denom = (var[c] + eps).max(0.0).sqrt();
            let inv_std = if denom > 0.0 { scale[c] / denom } else { 0.0 };
            let offset = bias[c] - mean[c] * inv_std;
            let base = (n * channels + c) * spatial;
            for (d, &v) in vals[base..base + spatial]
                .iter_mut()
                .zip(&src[base..base + spatial])
            {
                *d = v * inv_std + offset;
            }
        }
    }
    Ok(vec![HostVal::Float {
        data: vals,
        shape: SmallShape::from_slice(xs),
    }])
}

fn exec_reshape(
    node: &CompiledNode,
    statics: &[Option<HostVal>],
    ws: &mut OnnxWorkspace,
) -> OnnxResult<Vec<HostVal>> {
    let x = get_input(node, 0, statics, &ws.slots)?;
    let shape_spec = get_input(node, 1, statics, &ws.slots)?.to_i64_vec();
    let allowzero = node.attr_int("allowzero").unwrap_or(0) != 0;
    let new_shape = resolve_reshape_dims(x.shape(), &shape_spec, allowzero)?;
    let target = if new_shape.is_empty() && x.as_f32_slice().is_some() {
        SmallVec::from_slice(&[1])
    } else {
        SmallVec::from_vec(new_shape)
    };
    if let Some(src) = x.as_f32_slice() {
        let mut dst = ws.pool.take_f32_overwrite(src.len());
        dst.copy_from_slice(src);
        return Ok(vec![HostVal::Float {
            data: dst,
            shape: target,
        }]);
    }
    Ok(vec![x.with_shape(target)])
}

fn exec_transpose(
    node: &CompiledNode,
    statics: &[Option<HostVal>],
    ws: &mut OnnxWorkspace,
) -> OnnxResult<Vec<HostVal>> {
    let x = get_input(node, 0, statics, &ws.slots)?;
    let shape = x.shape();
    let rank = shape.len();
    let perm: Vec<usize> = if let Some(p) = node.attr_ints("perm") {
        if p.len() != rank {
            return Err(OnnxError::InvalidGraph(format!(
                "Transpose perm {p:?} does not match rank {rank}"
            )));
        }
        let mut seen = vec![false; rank];
        let mut validated = Vec::with_capacity(rank);
        for &v in p {
            let ax = usize::try_from(v).map_err(|_| {
                OnnxError::InvalidGraph(format!("Transpose perm contains negative axis {v}"))
            })?;
            if ax >= rank || seen[ax] {
                return Err(OnnxError::InvalidGraph(format!(
                    "Transpose perm {p:?} is not a valid permutation of 0..{rank}"
                )));
            }
            seen[ax] = true;
            validated.push(ax);
        }
        validated
    } else {
        (0..rank).rev().collect()
    };

    let out_shape: SmallShape = perm.iter().map(|&a| shape[a]).collect();
    if let Some(src) = x.as_f32_slice() {
        let mut dst = ws.pool.take_f32_overwrite(src.len());
        if rank == 4 && perm == [0, 2, 3, 1] {
            transpose_nchw_to_nhwc(src, shape[0], shape[1], shape[2], shape[3], &mut dst);
        } else {
            let mut in_strides = vec![1usize; rank];
            for i in (0..rank.saturating_sub(1)).rev() {
                in_strides[i] = in_strides[i + 1] * shape[i + 1];
            }
            for (linear, slot) in dst.iter_mut().enumerate() {
                let mut rem = linear;
                let mut src_idx = 0usize;
                for out_axis in (0..rank).rev() {
                    let coord = rem % out_shape[out_axis];
                    rem /= out_shape[out_axis];
                    src_idx += coord * in_strides[perm[out_axis]];
                }
                *slot = src[src_idx];
            }
        }
        return Ok(vec![HostVal::Float {
            data: dst,
            shape: out_shape,
        }]);
    }
    match x {
        HostVal::Int64 { data, .. } => {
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
            Ok(vec![HostVal::Int64 {
                data: out,
                shape: out_shape,
            }])
        }
        _ => Err(OnnxError::InvalidGraph(
            "Transpose on Float64 not implemented".into(),
        )),
    }
}

fn exec_concat(
    node: &CompiledNode,
    statics: &[Option<HostVal>],
    ws: &mut OnnxWorkspace,
) -> OnnxResult<Vec<HostVal>> {
    if node.inputs.is_empty() {
        return Err(OnnxError::InvalidGraph("Concat has zero inputs".into()));
    }
    let first = get_input(node, 0, statics, &ws.slots)?;
    let axis_raw = node
        .attr_int("axis")
        .ok_or_else(|| OnnxError::InvalidGraph("Concat missing axis".into()))?;
    let axis = normalize_axis(axis_raw, first.shape().len())?;
    if first.as_f32_slice().is_some() {
        let mut out_shape = SmallShape::from_slice(first.shape());
        out_shape[axis] = 0;
        let mut slices = Vec::with_capacity(node.inputs.len());
        for i in 0..node.inputs.len() {
            let v = get_input(node, i, statics, &ws.slots)?;
            let sl = v
                .as_f32_slice()
                .ok_or_else(|| OnnxError::InvalidGraph("Concat mixed types".into()))?;
            let sh = v.shape();
            if sh.len() != out_shape.len()
                || sh
                    .iter()
                    .enumerate()
                    .any(|(d, &dim)| d != axis && dim != out_shape[d])
            {
                return Err(OnnxError::InvalidGraph(format!(
                    "Concat input #{i} shape {sh:?} incompatible with {out_shape:?} along axis {axis}"
                )));
            }
            out_shape[axis] += sh[axis];
            slices.push((sl, sh[axis]));
        }
        let outer: usize = out_shape[..axis].iter().product();
        let inner: usize = out_shape[axis + 1..].iter().product();
        let total: usize = out_shape.iter().product();
        let mut out = ws.pool.take_f32_overwrite(total);
        let mut cursor = 0usize;
        for o in 0..outer {
            for &(data, dim) in &slices {
                let chunk = dim * inner;
                let start = o * chunk;
                out[cursor..cursor + chunk].copy_from_slice(&data[start..start + chunk]);
                cursor += chunk;
            }
        }
        return Ok(vec![HostVal::Float {
            data: out,
            shape: out_shape,
        }]);
    }
    match first {
        HostVal::Int64 { .. } => {
            let mut vals = Vec::with_capacity(node.inputs.len());
            let mut out_shape = SmallShape::from_slice(first.shape());
            out_shape[axis] = 0;
            for i in 0..node.inputs.len() {
                let HostVal::Int64 { data, shape } = get_input(node, i, statics, &ws.slots)? else {
                    return Err(OnnxError::InvalidGraph("Concat mixed types".into()));
                };
                if shape.len() != out_shape.len()
                    || shape
                        .iter()
                        .enumerate()
                        .any(|(d, &dim)| d != axis && dim != out_shape[d])
                {
                    return Err(OnnxError::InvalidGraph(format!(
                        "Concat input #{i} shape {shape:?} incompatible with {out_shape:?} along axis {axis}"
                    )));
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
            Ok(vec![HostVal::Int64 {
                data: out,
                shape: out_shape,
            }])
        }
        _ => Err(OnnxError::InvalidGraph(
            "Concat on Float64 not implemented".into(),
        )),
    }
}

fn exec_pad(
    node: &CompiledNode,
    statics: &[Option<HostVal>],
    ws: &mut OnnxWorkspace,
) -> OnnxResult<Vec<HostVal>> {
    let x = get_input(node, 0, statics, &ws.slots)?;
    let src = x
        .as_f32_slice()
        .ok_or_else(|| OnnxError::InvalidGraph("Pad X must be Float".into()))?;
    let xs = x.shape();
    let rank = xs.len();
    let pads_raw = if node.inputs.len() >= 2 {
        get_input(node, 1, statics, &ws.slots)?.to_i64_vec()
    } else if let Some(p) = node.attr_ints("pads") {
        p.to_vec()
    } else {
        return Err(OnnxError::InvalidGraph("Pad missing pads".into()));
    };
    if pads_raw.len() != 2 * rank {
        return Err(OnnxError::InvalidGraph(format!(
            "Pad expects {} pad values for rank {rank}, got {}",
            2 * rank,
            pads_raw.len()
        )));
    }
    let mode = node.attr_str("mode").unwrap_or("constant");
    if mode != "constant" {
        return Err(OnnxError::InvalidGraph(format!(
            "unsupported Pad mode '{mode}'"
        )));
    }
    let fill = if let Some(cv) = get_opt_input(node, 2, statics, &ws.slots) {
        cv.to_f32_vec().first().copied().unwrap_or(0.0)
    } else {
        node.attr_float("value").unwrap_or(0.0)
    };
    let mut pairs = Vec::with_capacity(rank);
    let mut out_shape = SmallShape::with_capacity(rank);
    for d in 0..rank {
        let before = usize::try_from(pads_raw[d]).map_err(|_| {
            OnnxError::InvalidGraph(format!(
                "negative Pad begin value {} on axis {d} is not supported",
                pads_raw[d]
            ))
        })?;
        let after = usize::try_from(pads_raw[rank + d]).map_err(|_| {
            OnnxError::InvalidGraph(format!(
                "negative Pad end value {} on axis {d} is not supported",
                pads_raw[rank + d]
            ))
        })?;
        let dim = xs[d]
            .checked_add(before)
            .and_then(|v| v.checked_add(after))
            .ok_or_else(|| OnnxError::InvalidGraph("Pad output dimension overflow".into()))?;
        pairs.push((before, after));
        out_shape.push(dim);
    }
    let total = out_shape
        .iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b))
        .ok_or_else(|| OnnxError::InvalidGraph("Pad output element count overflow".into()))?;
    let mut dst = ws.pool.take_f32_filled(total, fill);

    if rank == 4 {
        let (n, c, h, w) = (xs[0], xs[1], xs[2], xs[3]);
        let (pn0, _) = pairs[0];
        let (pc0, _) = pairs[1];
        let (ph0, ph1) = pairs[2];
        let (pw0, pw1) = pairs[3];
        let oc = out_shape[1];
        let oh = out_shape[2];
        let ow = out_shape[3];
        if ph0 == 0 && ph1 == 0 && pw0 == 0 && pw1 == 0 {
            let chw = c * h * w;
            let ochw = oc * h * w;
            let hw = h * w;
            for bi in 0..n {
                let dst_off = (bi + pn0) * ochw + pc0 * hw;
                dst[dst_off..dst_off + chw].copy_from_slice(&src[bi * chw..(bi + 1) * chw]);
            }
        } else {
            let in_hw = h * w;
            let out_hw = oh * ow;
            for bi in 0..n {
                for ci in 0..c {
                    let src_plane = &src[(bi * c + ci) * in_hw..(bi * c + ci + 1) * in_hw];
                    let dst_plane = &mut dst[((bi + pn0) * oc + (ci + pc0)) * out_hw
                        ..((bi + pn0) * oc + (ci + pc0) + 1) * out_hw];
                    for y in 0..h {
                        let d_off = (y + ph0) * ow + pw0;
                        dst_plane[d_off..d_off + w].copy_from_slice(&src_plane[y * w..(y + 1) * w]);
                    }
                }
            }
        }
        return Ok(vec![HostVal::Float {
            data: dst,
            shape: out_shape,
        }]);
    }

    // General N-D constant pad.
    let mut out_strides = vec![1usize; rank];
    for i in (0..rank.saturating_sub(1)).rev() {
        out_strides[i] = out_strides[i + 1] * out_shape[i + 1];
    }
    for (linear, &v) in src.iter().enumerate() {
        let mut rem = linear;
        let mut dst_idx = 0usize;
        for ax in (0..rank).rev() {
            let coord = rem % xs[ax];
            rem /= xs[ax];
            dst_idx += (coord + pairs[ax].0) * out_strides[ax];
        }
        dst[dst_idx] = v;
    }
    Ok(vec![HostVal::Float {
        data: dst,
        shape: out_shape,
    }])
}

fn exec_slice(
    node: &CompiledNode,
    statics: &[Option<HostVal>],
    ws: &mut OnnxWorkspace,
) -> OnnxResult<Vec<HostVal>> {
    let x = get_input(node, 0, statics, &ws.slots)?;
    let shape = x.shape();
    let rank = shape.len();

    let (starts, ends, axes, steps) = if node.inputs.len() >= 3 {
        let starts = get_input(node, 1, statics, &ws.slots)?.to_i64_vec();
        let ends = get_input(node, 2, statics, &ws.slots)?.to_i64_vec();
        let axes = if let Some(a) = get_opt_input(node, 3, statics, &ws.slots) {
            a.to_i64_vec()
        } else {
            (0..starts.len() as i64).collect()
        };
        let steps = if let Some(s) = get_opt_input(node, 4, statics, &ws.slots) {
            s.to_i64_vec()
        } else {
            vec![1i64; starts.len()]
        };
        (starts, ends, axes, steps)
    } else {
        let starts = node
            .attr_ints("starts")
            .ok_or_else(|| OnnxError::InvalidGraph("Slice missing starts".into()))?
            .to_vec();
        let ends = node
            .attr_ints("ends")
            .ok_or_else(|| OnnxError::InvalidGraph("Slice missing ends".into()))?
            .to_vec();
        let axes = node
            .attr_ints("axes")
            .map_or_else(|| (0..starts.len() as i64).collect(), <[i64]>::to_vec);
        let steps = vec![1i64; starts.len()];
        (starts, ends, axes, steps)
    };

    if ends.len() != starts.len() || axes.len() != starts.len() || steps.len() != starts.len() {
        return Err(OnnxError::InvalidGraph(format!(
            "Slice input length mismatch: starts={}, ends={}, axes={}, steps={}",
            starts.len(),
            ends.len(),
            axes.len(),
            steps.len()
        )));
    }

    let mut per_axis: Vec<(isize, isize, isize)> =
        shape.iter().map(|&d| (0, d as isize, 1)).collect();
    let mut seen_axes = vec![false; rank];
    for i in 0..starts.len() {
        let ax = normalize_axis(axes[i], rank)?;
        if seen_axes[ax] {
            return Err(OnnxError::InvalidGraph(format!(
                "Slice contains duplicate axis {ax}"
            )));
        }
        seen_axes[ax] = true;
        let st = steps[i];
        if st == 0 {
            return Err(OnnxError::InvalidGraph("Slice step cannot be 0".into()));
        }
        let s = clamp_slice_bound(starts[i], shape[ax], st);
        let e = clamp_slice_bound(ends[i], shape[ax], st);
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

    if let Some(src) = x.as_f32_slice() {
        let mut dst = ws.pool.take_f32_overwrite(total);
        for (linear, slot) in dst.iter_mut().enumerate() {
            let mut rem = linear;
            let mut src_idx = 0usize;
            for ax in (0..rank).rev() {
                let coord = rem % out_shape[ax];
                rem /= out_shape[ax];
                let (s, _, st) = per_axis[ax];
                let in_coord = (s + (coord as isize) * st) as usize;
                src_idx += in_coord * in_strides[ax];
            }
            *slot = src[src_idx];
        }
        return Ok(vec![HostVal::Float {
            data: dst,
            shape: out_shape,
        }]);
    }
    match x {
        HostVal::Int64 { data, .. } => {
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
            Ok(vec![HostVal::Int64 {
                data: dst,
                shape: out_shape,
            }])
        }
        _ => Err(OnnxError::InvalidGraph(
            "Slice on Float64 not implemented".into(),
        )),
    }
}

fn exec_resize<B>(
    node: &CompiledNode,
    statics: &[Option<HostVal>],
    ws: &mut OnnxWorkspace,
    backend: &B,
) -> OnnxResult<Vec<HostVal>>
where
    B: BackendOps<f32> + Backend + Default,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    let x = get_input(node, 0, statics, &ws.slots)?;
    let src = x
        .as_f32_slice()
        .ok_or_else(|| OnnxError::InvalidGraph("Resize X must be Float".into()))?;
    let xs = x.shape();
    if xs.len() != 4 {
        return Err(OnnxError::InvalidGraph(format!(
            "Resize expects 4D NCHW tensor, got {xs:?}"
        )));
    }
    let (batch, channels, in_h, in_w) = (xs[0], xs[1], xs[2], xs[3]);
    if in_h == 0 || in_w == 0 {
        return Err(OnnxError::InvalidGraph(format!(
            "Resize input spatial dimensions must be > 0, got {xs:?}"
        )));
    }
    let (out_h, out_w, scale_h, scale_w) = if let Some(sizes_val) =
        get_opt_input(node, 3, statics, &ws.slots)
    {
        let sizes = sizes_val.to_i64_vec();
        if sizes.len() != 4 {
            return Err(OnnxError::InvalidGraph(format!(
                "Resize sizes must have length 4, got {sizes:?}"
            )));
        }
        if sizes[0] != batch as i64 || sizes[1] != channels as i64 {
            return Err(OnnxError::InvalidGraph(format!(
                    "Resize only supports spatial resizing; sizes[0..2]={:?} != input [{batch}, {channels}]",
                    &sizes[..2]
                )));
        }
        if sizes[2] <= 0 || sizes[3] <= 0 {
            return Err(OnnxError::InvalidGraph(format!(
                "Resize output spatial sizes must be > 0, got {sizes:?}"
            )));
        }
        let oh = sizes[2] as usize;
        let ow = sizes[3] as usize;
        (oh, ow, oh as f64 / in_h as f64, ow as f64 / in_w as f64)
    } else if let Some(scales_val) = get_opt_input(node, 2, statics, &ws.slots) {
        let scales = scales_val.to_f32_vec();
        if scales.len() != 4 {
            return Err(OnnxError::InvalidGraph(format!(
                "Resize scales must have length 4, got {scales:?}"
            )));
        }
        if (scales[0] - 1.0).abs() > 1e-6 || (scales[1] - 1.0).abs() > 1e-6 {
            return Err(OnnxError::InvalidGraph(format!(
                "Resize only supports unit batch/channel scales, got {:?}",
                &scales[..2]
            )));
        }
        if !scales[2].is_finite() || !scales[3].is_finite() || scales[2] <= 0.0 || scales[3] <= 0.0
        {
            return Err(OnnxError::InvalidGraph(format!(
                "Resize spatial scales must be finite and > 0, got {scales:?}"
            )));
        }
        let oh = ((in_h as f64) * f64::from(scales[2])).floor().max(1.0) as usize;
        let ow = ((in_w as f64) * f64::from(scales[3])).floor().max(1.0) as usize;
        (oh, ow, f64::from(scales[2]), f64::from(scales[3]))
    } else {
        return Err(OnnxError::InvalidGraph(
            "Resize requires scales or sizes input".into(),
        ));
    };

    let mode = match node.attr_str("mode").unwrap_or("nearest") {
        "nearest" => ResizeMode::Nearest,
        "linear" => ResizeMode::Bilinear,
        "cubic" => ResizeMode::Bicubic,
        other => {
            return Err(OnnxError::InvalidGraph(format!(
                "unsupported Resize mode '{other}'"
            )));
        }
    };
    if matches!(mode, ResizeMode::Nearest) {
        let ctm = node
            .attr_str("coordinate_transformation_mode")
            .unwrap_or("half_pixel");
        let nearest_mode = node
            .attr_str("nearest_mode")
            .unwrap_or("round_prefer_floor");
        let map_axis = |in_len: usize, out_len: usize, scale: f64| -> OnnxResult<Vec<usize>> {
            let mut lut = Vec::with_capacity(out_len);
            for o in 0..out_len {
                let x_resized = o as f64;
                let x_orig = match ctm {
                    "half_pixel" => (x_resized + 0.5) / scale - 0.5,
                    "pytorch_half_pixel" => {
                        if out_len > 1 {
                            (x_resized + 0.5) / scale - 0.5
                        } else {
                            0.0
                        }
                    }
                    "align_corners" => {
                        if out_len > 1 {
                            x_resized * (in_len - 1) as f64 / (out_len - 1) as f64
                        } else {
                            0.0
                        }
                    }
                    "asymmetric" => x_resized / scale,
                    "tf_half_pixel_for_nn" => (x_resized + 0.5) / scale,
                    other => {
                        return Err(OnnxError::InvalidGraph(format!(
                            "unsupported Resize coordinate_transformation_mode '{other}'"
                        )));
                    }
                };
                let rounded = match nearest_mode {
                    "round_prefer_floor" => (x_orig - 0.5).ceil(),
                    "round_prefer_ceil" => (x_orig + 0.5).floor(),
                    "floor" => x_orig.floor(),
                    "ceil" => x_orig.ceil(),
                    other => {
                        return Err(OnnxError::InvalidGraph(format!(
                            "unsupported Resize nearest_mode '{other}'"
                        )));
                    }
                };
                let idx = rounded.clamp(0.0, (in_len - 1) as f64) as usize;
                lut.push(idx);
            }
            Ok(lut)
        };
        let src_y = map_axis(in_h, out_h, scale_h)?;
        let src_x = map_axis(in_w, out_w, scale_w)?;
        let in_hw = in_h * in_w;
        let out_hw = out_h * out_w;
        let mut dst = ws.pool.take_f32_overwrite(batch * channels * out_hw);
        for nc in 0..batch * channels {
            let in_plane = &src[nc * in_hw..(nc + 1) * in_hw];
            let out_plane = &mut dst[nc * out_hw..(nc + 1) * out_hw];
            for (oy, &iy) in src_y.iter().enumerate() {
                let in_row = &in_plane[iy * in_w..(iy + 1) * in_w];
                let out_row = &mut out_plane[oy * out_w..(oy + 1) * out_w];
                for (slot, &ix) in out_row.iter_mut().zip(src_x.iter()) {
                    *slot = in_row[ix];
                }
            }
        }
        return Ok(vec![HostVal::Float {
            data: dst,
            shape: SmallShape::from_slice(&[batch, channels, out_h, out_w]),
        }]);
    }

    let t = Tensor::from_slice_on(xs, src, backend)
        .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
    let out =
        resize_2d(&t, out_h, out_w, mode).map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
    let data = out
        .to_vec_on(backend)
        .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
    Ok(vec![HostVal::Float {
        data,
        shape: SmallShape::from_slice(&[batch, channels, out_h, out_w]),
    }])
}

fn exec_flatten(
    node: &CompiledNode,
    statics: &[Option<HostVal>],
    ws: &mut OnnxWorkspace,
) -> OnnxResult<Vec<HostVal>> {
    let x = get_input(node, 0, statics, &ws.slots)?;
    let src = x
        .as_f32_slice()
        .ok_or_else(|| OnnxError::InvalidGraph("Flatten expects Float".into()))?;
    let shape = x.shape();
    let axis_raw = node.attr_int("axis").unwrap_or(1);
    let r = shape.len() as i64;
    let axis = if axis_raw < 0 { axis_raw + r } else { axis_raw };
    if axis < 0 || axis > r {
        return Err(OnnxError::InvalidGraph(format!(
            "Flatten axis {axis_raw} out of range for rank {}",
            shape.len()
        )));
    }
    let ax = axis as usize;
    let d0: usize = shape[..ax].iter().product();
    let d1: usize = shape[ax..].iter().product();
    let mut dst = ws.pool.take_f32_overwrite(src.len());
    dst.copy_from_slice(src);
    Ok(vec![HostVal::Float {
        data: dst,
        shape: SmallShape::from_slice(&[d0, d1]),
    }])
}

fn exec_squeeze(
    node: &CompiledNode,
    statics: &[Option<HostVal>],
    ws: &mut OnnxWorkspace,
) -> OnnxResult<Vec<HostVal>> {
    let x = get_input(node, 0, statics, &ws.slots)?;
    let shape = x.shape();
    let axes_opt = if let Some(a) = get_opt_input(node, 1, statics, &ws.slots) {
        Some(a.to_i64_vec())
    } else {
        node.attr_ints("axes").map(<[i64]>::to_vec)
    };
    let new_shape: SmallShape = if let Some(axes) = axes_opt {
        let mut drop_set = vec![false; shape.len()];
        for a in axes {
            let ax = normalize_axis(a, shape.len())?;
            if drop_set[ax] {
                return Err(OnnxError::InvalidGraph(format!(
                    "Squeeze contains duplicate axis {ax}"
                )));
            }
            if shape[ax] != 1 {
                return Err(OnnxError::InvalidGraph(format!(
                    "Squeeze axis {ax} has dimension {}, expected 1",
                    shape[ax]
                )));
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
    if let Some(src) = x.as_f32_slice() {
        let mut dst = ws.pool.take_f32_overwrite(src.len());
        dst.copy_from_slice(src);
        return Ok(vec![HostVal::Float {
            data: dst,
            shape: target,
        }]);
    }
    Ok(vec![x.with_shape(target)])
}

fn exec_unsqueeze(
    node: &CompiledNode,
    statics: &[Option<HostVal>],
    ws: &mut OnnxWorkspace,
) -> OnnxResult<Vec<HostVal>> {
    let x = get_input(node, 0, statics, &ws.slots)?;
    let axes = if let Some(a) = get_opt_input(node, 1, statics, &ws.slots) {
        a.to_i64_vec()
    } else if let Some(a) = node.attr_ints("axes") {
        a.to_vec()
    } else {
        return Err(OnnxError::InvalidGraph("Unsqueeze missing axes".into()));
    };
    let out_rank = x.shape().len() + axes.len();
    let mut norm_axes: Vec<usize> = axes
        .iter()
        .map(|&a| normalize_axis(a, out_rank))
        .collect::<OnnxResult<_>>()?;
    norm_axes.sort_unstable();
    if norm_axes.windows(2).any(|w| w[0] == w[1]) {
        return Err(OnnxError::InvalidGraph(format!(
            "Unsqueeze contains duplicate axes in {axes:?}"
        )));
    }
    let mut new_shape = SmallShape::from_slice(x.shape());
    for ax in norm_axes {
        new_shape.insert(ax, 1);
    }
    if let Some(src) = x.as_f32_slice() {
        let mut dst = ws.pool.take_f32_overwrite(src.len());
        dst.copy_from_slice(src);
        return Ok(vec![HostVal::Float {
            data: dst,
            shape: new_shape,
        }]);
    }
    Ok(vec![x.with_shape(new_shape)])
}

fn exec_matmul(
    node: &CompiledNode,
    statics: &[Option<HostVal>],
    ws: &mut OnnxWorkspace,
    num_threads: usize,
) -> OnnxResult<Vec<HostVal>> {
    let a_val = get_input(node, 0, statics, &ws.slots)?;
    let b_val = get_input(node, 1, statics, &ws.slots)?;
    let a = a_val
        .as_f32_slice()
        .ok_or_else(|| OnnxError::InvalidGraph("MatMul A must be Float".into()))?;
    let b = b_val
        .as_f32_slice()
        .ok_or_else(|| OnnxError::InvalidGraph("MatMul B must be Float".into()))?;
    let sa = a_val.shape();
    let sb = b_val.shape();
    if sa.len() == 2 && sb.len() == 2 {
        let (m, k1) = (sa[0], sa[1]);
        let (k2, n) = (sb[0], sb[1]);
        if k1 != k2 {
            return Err(OnnxError::InvalidGraph(format!(
                "MatMul shape mismatch: {sa:?} vs {sb:?}"
            )));
        }
        let a_packed = pack_a_panels(a, m, k1);
        let mut dst = ws.pool.take_f32_overwrite(m * n);
        gemm_f32_fused(
            m,
            k1,
            n,
            &a_packed,
            b,
            None,
            None,
            &FusedActivation::None,
            &mut dst,
            &mut ws.pool.packed_b,
            num_threads,
        );
        return Ok(vec![HostVal::Float {
            data: dst,
            shape: SmallShape::from_slice(&[m, n]),
        }]);
    }
    // General batched MatMul fallback.
    if sa.len() < 2 || sb.len() < 2 {
        return Err(OnnxError::InvalidGraph(format!(
            "MatMul expects rank >= 2, got {sa:?} and {sb:?}"
        )));
    }
    let m = sa[sa.len() - 2];
    let k = sa[sa.len() - 1];
    let k2 = sb[sb.len() - 2];
    let n = sb[sb.len() - 1];
    if k != k2 {
        return Err(OnnxError::InvalidGraph(format!(
            "MatMul shape mismatch: {sa:?} vs {sb:?}"
        )));
    }
    let batch_shape = broadcast_shapes(&sa[..sa.len() - 2], &sb[..sb.len() - 2])?;
    let batches: usize = batch_shape.iter().product();
    let mut out_shape = batch_shape.clone();
    out_shape.push(m);
    out_shape.push(n);
    let mut dst = ws.pool.take_f32_overwrite(batches * m * n);
    let a_batch_sz = m * k;
    let b_batch_sz = k * n;
    let a_batches = a.len() / a_batch_sz.max(1);
    let b_batches = b.len() / b_batch_sz.max(1);
    for bi in 0..batches {
        let a_off = if a_batches == 1 { 0 } else { bi * a_batch_sz };
        let b_off = if b_batches == 1 { 0 } else { bi * b_batch_sz };
        let ap = pack_a_panels(&a[a_off..a_off + a_batch_sz], m, k);
        gemm_f32_fused(
            m,
            k,
            n,
            &ap,
            &b[b_off..b_off + b_batch_sz],
            None,
            None,
            &FusedActivation::None,
            &mut dst[bi * m * n..(bi + 1) * m * n],
            &mut ws.pool.packed_b,
            num_threads,
        );
    }
    Ok(vec![HostVal::Float {
        data: dst,
        shape: out_shape,
    }])
}

fn transpose_2d(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = src[r * cols + c];
        }
    }
    out
}

fn exec_gemm(
    node: &CompiledNode,
    statics: &[Option<HostVal>],
    ws: &mut OnnxWorkspace,
    num_threads: usize,
) -> OnnxResult<Vec<HostVal>> {
    let a_val = get_input(node, 0, statics, &ws.slots)?;
    let b_val = get_input(node, 1, statics, &ws.slots)?;
    let a_raw = a_val
        .as_f32_slice()
        .ok_or_else(|| OnnxError::InvalidGraph("Gemm A must be Float".into()))?;
    let b_raw = b_val
        .as_f32_slice()
        .ok_or_else(|| OnnxError::InvalidGraph("Gemm B must be Float".into()))?;
    let sa = a_val.shape();
    let sb = b_val.shape();
    if sa.len() != 2 || sb.len() != 2 {
        return Err(OnnxError::InvalidGraph(format!(
            "Gemm expects 2D matrices, got {sa:?} and {sb:?}"
        )));
    }
    let trans_a = node.attr_int("transA").unwrap_or(0) != 0;
    let trans_b = node.attr_int("transB").unwrap_or(0) != 0;
    let alpha = node.attr_float("alpha").unwrap_or(1.0);
    let beta = node.attr_float("beta").unwrap_or(1.0);

    let a_owned;
    let (a, m, k) = if trans_a {
        a_owned = transpose_2d(a_raw, sa[0], sa[1]);
        (a_owned.as_slice(), sa[1], sa[0])
    } else {
        (a_raw, sa[0], sa[1])
    };
    let b_owned;
    let (b, kb, n) = if trans_b {
        b_owned = transpose_2d(b_raw, sb[0], sb[1]);
        (b_owned.as_slice(), sb[1], sb[0])
    } else {
        (b_raw, sb[0], sb[1])
    };
    if k != kb {
        return Err(OnnxError::InvalidGraph(format!(
            "Gemm inner dim mismatch: {k} != {kb}"
        )));
    }
    let ap = pack_a_panels(a, m, k);
    let mut prod = ws.pool.take_f32_overwrite(m * n);
    gemm_f32_fused(
        m,
        k,
        n,
        &ap,
        b,
        None,
        None,
        &FusedActivation::None,
        &mut prod,
        &mut ws.pool.packed_b,
        num_threads,
    );
    if (alpha - 1.0).abs() > 1e-12 {
        for v in &mut prod {
            *v *= alpha;
        }
    }
    if let Some(c_val) = get_opt_input(node, 2, statics, &ws.slots) {
        let c = c_val
            .as_f32_slice()
            .ok_or_else(|| OnnxError::InvalidGraph("Gemm C must be Float".into()))?;
        let cs = c_val.shape();
        let prod_shape = [m, n];
        let out_shape = broadcast_shapes(&prod_shape, cs)?;
        let mut out = ws.pool.take_f32_overwrite(out_shape.iter().product());
        binary_broadcast_f32_into(&prod, &prod_shape, c, cs, &out_shape, &mut out, |p, cv| {
            p + beta * cv
        });
        ws.pool.recycle(HostVal::Float {
            data: prod,
            shape: SmallShape::from_slice(&prod_shape),
        });
        return Ok(vec![HostVal::Float {
            data: out,
            shape: out_shape,
        }]);
    }
    Ok(vec![HostVal::Float {
        data: prod,
        shape: SmallShape::from_slice(&[m, n]),
    }])
}

fn exec_softmax(
    node: &CompiledNode,
    statics: &[Option<HostVal>],
    ws: &mut OnnxWorkspace,
) -> OnnxResult<Vec<HostVal>> {
    let x = get_input(node, 0, statics, &ws.slots)?;
    let src = x
        .as_f32_slice()
        .ok_or_else(|| OnnxError::InvalidGraph("Softmax X must be Float".into()))?;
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
                let e = (src[(o * dim + d) * inner + i] - max_v).exp();
                dst[(o * dim + d) * inner + i] = e;
                sum += e;
            }
            let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            for d in 0..dim {
                dst[(o * dim + d) * inner + i] *= inv;
            }
        }
    }
    Ok(vec![HostVal::Float {
        data: dst,
        shape: SmallShape::from_slice(shape),
    }])
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "tests assert exact ONNX execution invariants"
)]
mod tests {
    use super::*;
    use coeus_core::SequentialBackend;

    fn varint(mut value: u64) -> Vec<u8> {
        let mut out = Vec::new();
        loop {
            let mut b = (value & 0x7f) as u8;
            value >>= 7;
            if value != 0 {
                b |= 0x80;
            }
            out.push(b);
            if value == 0 {
                return out;
            }
        }
    }

    fn pb_key(field: u32, wire: u8) -> Vec<u8> {
        varint(u64::from(field) << 3 | u64::from(wire))
    }

    fn pb_varint(field: u32, v: u64) -> Vec<u8> {
        let mut out = pb_key(field, 0);
        out.extend(varint(v));
        out
    }

    fn pb_bytes(field: u32, data: &[u8]) -> Vec<u8> {
        let mut out = pb_key(field, 2);
        out.extend(varint(data.len() as u64));
        out.extend_from_slice(data);
        out
    }

    fn pb_attr_int(name: &str, v: i64) -> Vec<u8> {
        let mut a = pb_bytes(1, name.as_bytes());
        a.extend(pb_varint(3, v as u64));
        a.extend(pb_varint(20, 2));
        a
    }

    fn pb_attr_ints(name: &str, vs: &[i64]) -> Vec<u8> {
        let mut a = pb_bytes(1, name.as_bytes());
        for &v in vs {
            a.extend(pb_varint(8, v as u64));
        }
        a.extend(pb_varint(20, 7));
        a
    }

    fn pb_attr_str(name: &str, s: &str) -> Vec<u8> {
        let mut a = pb_bytes(1, name.as_bytes());
        a.extend(pb_bytes(4, s.as_bytes()));
        a.extend(pb_varint(20, 3));
        a
    }

    fn pb_attr_float(name: &str, v: f32) -> Vec<u8> {
        let mut a = pb_bytes(1, name.as_bytes());
        a.extend(pb_key(2, 5));
        a.extend_from_slice(&v.to_le_bytes());
        a.extend(pb_varint(20, 1));
        a
    }

    fn pb_tensor_f32(name: &str, dims: &[u64], vals: &[f32]) -> Vec<u8> {
        let mut t = Vec::new();
        for &d in dims {
            t.extend(pb_varint(1, d));
        }
        t.extend(pb_varint(2, 1));
        if !name.is_empty() {
            t.extend(pb_bytes(8, name.as_bytes()));
        }
        let mut raw = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        t.extend(pb_bytes(9, &raw));
        t
    }

    fn pb_tensor_i64(name: &str, dims: &[u64], vals: &[i64]) -> Vec<u8> {
        let mut t = Vec::new();
        for &d in dims {
            t.extend(pb_varint(1, d));
        }
        t.extend(pb_varint(2, 7));
        if !name.is_empty() {
            t.extend(pb_bytes(8, name.as_bytes()));
        }
        let mut raw = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        t.extend(pb_bytes(9, &raw));
        t
    }

    fn pb_value_info(name: &str) -> Vec<u8> {
        pb_bytes(1, name.as_bytes())
    }

    fn pb_node(op: &str, inputs: &[&str], outputs: &[&str], attrs: &[Vec<u8>]) -> Vec<u8> {
        let mut n = Vec::new();
        for i in inputs {
            n.extend(pb_bytes(1, i.as_bytes()));
        }
        for o in outputs {
            n.extend(pb_bytes(2, o.as_bytes()));
        }
        n.extend(pb_bytes(3, op.as_bytes()));
        n.extend(pb_bytes(4, op.as_bytes()));
        for a in attrs {
            n.extend(pb_bytes(5, a));
        }
        n
    }

    fn build_single_node_model(
        node: Vec<u8>,
        inits: &[Vec<u8>],
        inputs: &[&str],
        outputs: &[&str],
    ) -> Vec<u8> {
        let mut graph = pb_bytes(1, &node);
        for init in inits {
            graph.extend(pb_bytes(5, init));
        }
        for &inp in inputs {
            graph.extend(pb_bytes(11, &pb_value_info(inp)));
        }
        for &out in outputs {
            graph.extend(pb_bytes(12, &pb_value_info(out)));
        }
        let mut model_bytes = pb_varint(1, 8);
        model_bytes.extend(pb_bytes(7, &graph));
        model_bytes
    }

    fn build_graph_model(
        nodes: &[Vec<u8>],
        inits: &[Vec<u8>],
        inputs: &[&str],
        outputs: &[&str],
    ) -> Vec<u8> {
        let mut graph = Vec::new();
        for n in nodes {
            graph.extend(pb_bytes(1, n));
        }
        for init in inits {
            graph.extend(pb_bytes(5, init));
        }
        for &inp in inputs {
            graph.extend(pb_bytes(11, &pb_value_info(inp)));
        }
        for &out in outputs {
            graph.extend(pb_bytes(12, &pb_value_info(out)));
        }
        let mut model_bytes = pb_varint(1, 8);
        model_bytes.extend(pb_bytes(7, &graph));
        model_bytes
    }

    #[test]
    fn executes_conv_grouped_prelu_maxpool_resize_pad_slice_concat_reshape_transpose() {
        let dw_w = pb_tensor_f32("dw_w", &[2, 1, 1, 1], &[2.0, -1.0]);
        let dw_b = pb_tensor_f32("dw_b", &[2], &[0.5, -0.5]);
        let slope = pb_tensor_f32("slope", &[2, 1, 1], &[0.25, 0.5]);
        let scales = pb_tensor_f32("scales", &[4], &[1.0, 1.0, 2.0, 2.0]);
        let pads = pb_tensor_i64("pads", &[8], &[0, 0, 0, 0, 0, 0, 1, 1]);
        let starts = pb_tensor_i64("starts", &[2], &[0, 0]);
        let ends = pb_tensor_i64("ends", &[2], &[4, 4]);
        let axes = pb_tensor_i64("axes", &[2], &[2, 3]);
        let out_shape = pb_tensor_i64("out_shape", &[2], &[1, -1]);

        let nodes = vec![
            pb_node(
                "Conv",
                &["x", "dw_w", "dw_b"],
                &["c1"],
                &[
                    pb_attr_int("group", 2),
                    pb_attr_ints("strides", &[1, 1]),
                    pb_attr_ints("pads", &[0, 0, 0, 0]),
                ],
            ),
            pb_node("PRelu", &["c1", "slope"], &["p1"], &[]),
            pb_node(
                "MaxPool",
                &["p1"],
                &["m1"],
                &[
                    pb_attr_ints("kernel_shape", &[2, 2]),
                    pb_attr_ints("strides", &[2, 2]),
                    pb_attr_ints("pads", &[0, 0, 0, 0]),
                ],
            ),
            pb_node(
                "Resize",
                &["m1", "", "scales"],
                &["r1"],
                &[pb_attr_str("mode", "nearest")],
            ),
            pb_node(
                "Pad",
                &["r1", "pads"],
                &["pd1"],
                &[pb_attr_str("mode", "constant")],
            ),
            pb_node("Slice", &["pd1", "starts", "ends", "axes"], &["s1"], &[]),
            pb_node(
                "Transpose",
                &["s1"],
                &["t1"],
                &[pb_attr_ints("perm", &[0, 2, 3, 1])],
            ),
            pb_node("Reshape", &["t1", "out_shape"], &["y"], &[]),
        ];
        let inits = vec![
            dw_w, dw_b, slope, scales, pads, starts, ends, axes, out_shape,
        ];
        let model_bytes = build_graph_model(&nodes, &inits, &["x"], &["y"]);

        let backend = SequentialBackend::new();
        let model = OnnxModel::<SequentialBackend>::from_bytes_with_limits(
            &model_bytes,
            ParseLimits::default(),
            &backend,
        )
        .unwrap();
        let mut x_data = vec![1.0_f32; 16];
        x_data.extend(vec![2.0_f32; 16]);
        let x = Tensor::from_slice_on([1, 2, 4, 4], &x_data, &backend).unwrap();
        let outs = model.run(&[("x", OnnxValue::Float(x))], &backend).unwrap();
        assert_eq!(outs.len(), 1);
        assert_eq!(outs[0].0, "y");
        let y = outs[0].1.to_f32_vec(&backend).unwrap();
        assert_eq!(outs[0].1.shape(), &[1, 32]);
        for pair in y.chunks_exact(2) {
            assert!((pair[0] - 2.5).abs() < 1e-6);
            assert!((pair[1] - (-1.25)).abs() < 1e-6);
        }
    }

    #[test]
    fn rejects_unsupported_operator_cleanly() {
        let model_bytes = build_single_node_model(
            pb_node("NonExistentOp", &["x"], &["y"], &[]),
            &[],
            &["x"],
            &["y"],
        );
        let backend = SequentialBackend::new();
        let model = OnnxModel::<SequentialBackend>::from_bytes_with_limits(
            &model_bytes,
            ParseLimits::default(),
            &backend,
        )
        .unwrap();
        let x = Tensor::from_slice_on([1], &[1.0_f32], &backend).unwrap();
        let err = model
            .run(&[("x", OnnxValue::Float(x))], &backend)
            .err()
            .unwrap();
        assert!(matches!(err, OnnxError::UnsupportedOp(op) if op == "NonExistentOp"));
    }

    #[test]
    fn guards_invalid_attributes_and_edge_cases_without_panicking() {
        let backend = SequentialBackend::new();

        // 1. Clip with min > max.
        let clip_bytes = build_single_node_model(
            pb_node(
                "Clip",
                &["x"],
                &["y"],
                &[pb_attr_float("min", 5.0), pb_attr_float("max", 1.0)],
            ),
            &[],
            &["x"],
            &["y"],
        );
        let clip_m = OnnxModel::<SequentialBackend>::from_bytes_with_limits(
            &clip_bytes,
            ParseLimits::default(),
            &backend,
        )
        .unwrap();
        let x = Tensor::from_slice_on([3], &[-2.0_f32, 3.0, 10.0], &backend).unwrap();
        let y = clip_m.run(&[("x", OnnxValue::Float(x))], &backend).unwrap()[0]
            .1
            .to_f32_vec(&backend)
            .unwrap();
        assert_eq!(y, vec![1.0, 1.0, 1.0]);

        // 2. Transpose with invalid perms.
        for bad_perm in [vec![-1, 0], vec![0, 0], vec![0, 2]] {
            let bytes = build_single_node_model(
                pb_node(
                    "Transpose",
                    &["x"],
                    &["y"],
                    &[pb_attr_ints("perm", &bad_perm)],
                ),
                &[],
                &["x"],
                &["y"],
            );
            let m = OnnxModel::<SequentialBackend>::from_bytes_with_limits(
                &bytes,
                ParseLimits::default(),
                &backend,
            )
            .unwrap();
            let x = Tensor::from_slice_on([2, 2], &[1.0_f32; 4], &backend).unwrap();
            assert!(matches!(
                m.run(&[("x", OnnxValue::Float(x))], &backend),
                Err(OnnxError::InvalidGraph(_))
            ));
        }

        // 3. Squeeze non-unit axis.
        let sq_bytes = build_single_node_model(
            pb_node("Squeeze", &["x"], &["y"], &[pb_attr_ints("axes", &[0])]),
            &[],
            &["x"],
            &["y"],
        );
        let sq_m = OnnxModel::<SequentialBackend>::from_bytes_with_limits(
            &sq_bytes,
            ParseLimits::default(),
            &backend,
        )
        .unwrap();
        let x = Tensor::from_slice_on([2, 3], &[1.0_f32; 6], &backend).unwrap();
        assert!(matches!(
            sq_m.run(&[("x", OnnxValue::Float(x))], &backend),
            Err(OnnxError::InvalidGraph(_))
        ));

        // 4. Unsqueeze duplicate axes.
        let unsq_bytes = build_single_node_model(
            pb_node(
                "Unsqueeze",
                &["x"],
                &["y"],
                &[pb_attr_ints("axes", &[0, 0])],
            ),
            &[],
            &["x"],
            &["y"],
        );
        let unsq_m = OnnxModel::<SequentialBackend>::from_bytes_with_limits(
            &unsq_bytes,
            ParseLimits::default(),
            &backend,
        )
        .unwrap();
        let x = Tensor::from_slice_on([2], &[1.0_f32; 2], &backend).unwrap();
        assert!(matches!(
            unsq_m.run(&[("x", OnnxValue::Float(x))], &backend),
            Err(OnnxError::InvalidGraph(_))
        ));

        // 5. BatchNormalization mismatched channel length.
        let bn_bytes = build_single_node_model(
            pb_node(
                "BatchNormalization",
                &["x", "s", "b", "m", "v"],
                &["y"],
                &[],
            ),
            &[
                pb_tensor_f32("s", &[1], &[1.0]),
                pb_tensor_f32("b", &[1], &[0.0]),
                pb_tensor_f32("m", &[1], &[0.0]),
                pb_tensor_f32("v", &[1], &[1.0]),
            ],
            &["x"],
            &["y"],
        );
        let bn_m = OnnxModel::<SequentialBackend>::from_bytes_with_limits(
            &bn_bytes,
            ParseLimits::default(),
            &backend,
        )
        .unwrap();
        let x = Tensor::from_slice_on([1, 2, 2, 2], &[1.0_f32; 8], &backend).unwrap();
        assert!(matches!(
            bn_m.run(&[("x", OnnxValue::Float(x))], &backend),
            Err(OnnxError::InvalidGraph(_))
        ));

        // 6. MaxPool ceil_mode drops trailing all-padding window.
        let mp_bytes = build_single_node_model(
            pb_node(
                "MaxPool",
                &["x"],
                &["y"],
                &[
                    pb_attr_ints("kernel_shape", &[2, 2]),
                    pb_attr_ints("strides", &[2, 2]),
                    pb_attr_ints("pads", &[0, 0, 1, 1]),
                    pb_attr_int("ceil_mode", 1),
                ],
            ),
            &[],
            &["x"],
            &["y"],
        );
        let mp_m = OnnxModel::<SequentialBackend>::from_bytes_with_limits(
            &mp_bytes,
            ParseLimits::default(),
            &backend,
        )
        .unwrap();
        let x = Tensor::from_slice_on([1, 1, 4, 4], &[2.0_f32; 16], &backend).unwrap();
        let mp_out = mp_m.run(&[("x", OnnxValue::Float(x))], &backend).unwrap();
        assert_eq!(mp_out[0].1.shape(), &[1, 1, 2, 2]);
        assert!(mp_out[0]
            .1
            .to_f32_vec(&backend)
            .unwrap()
            .iter()
            .all(|&v| v == 2.0));

        // 7. Depthwise 3x3 Conv2d with asymmetric padding & stride 2.
        let dw_w = pb_tensor_f32("w", &[2, 1, 3, 3], &[1.0; 18]);
        let dw_b = pb_tensor_f32("b", &[2], &[0.5, -0.5]);
        let dw_bytes = build_single_node_model(
            pb_node(
                "Conv",
                &["x", "w", "b"],
                &["y"],
                &[
                    pb_attr_int("group", 2),
                    pb_attr_ints("strides", &[2, 2]),
                    pb_attr_ints("pads", &[0, 0, 1, 1]),
                ],
            ),
            &[dw_w, dw_b],
            &["x"],
            &["y"],
        );
        let dw_m = OnnxModel::<SequentialBackend>::from_bytes_with_limits(
            &dw_bytes,
            ParseLimits::default(),
            &backend,
        )
        .unwrap();
        let x_dw = Tensor::from_slice_on([1, 2, 4, 4], &[1.0_f32; 32], &backend).unwrap();
        let y_dw = dw_m
            .run(&[("x", OnnxValue::Float(x_dw))], &backend)
            .unwrap();
        assert_eq!(y_dw[0].1.shape(), &[1, 2, 2, 2]);
        assert_eq!(
            y_dw[0].1.to_f32_vec(&backend).unwrap(),
            vec![9.5, 6.5, 6.5, 4.5, 8.5, 5.5, 5.5, 3.5]
        );
    }

    #[test]
    fn fast_conv_gemm_im2col_pad_maxpool_resize_match_reference() {
        let backend = SequentialBackend;

        let (batch, c_in, c_out, h, w) = (2usize, 3, 5, 9, 9);
        let x_data: Vec<f32> = (0..batch * c_in * h * w)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.25)
            .collect();
        let w_data: Vec<f32> = (0..c_out * c_in)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.5)
            .collect();
        let b_data: Vec<f32> = vec![0.1, -0.2, 0.3, -0.4, 0.5];
        let pw_bytes = build_single_node_model(
            pb_node("Conv", &["x", "w", "b"], &["y"], &[]),
            &[
                pb_tensor_f32("w", &[c_out as u64, c_in as u64, 1, 1], &w_data),
                pb_tensor_f32("b", &[c_out as u64], &b_data),
            ],
            &["x"],
            &["y"],
        );
        let pw_m = OnnxModel::<SequentialBackend>::from_bytes_with_limits(
            &pw_bytes,
            ParseLimits::default(),
            &backend,
        )
        .unwrap();
        let x_t = Tensor::from_slice_on([batch, c_in, h, w], &x_data, &backend).unwrap();
        let y_pw = pw_m.run(&[("x", OnnxValue::Float(x_t))], &backend).unwrap()[0]
            .1
            .to_f32_vec(&backend)
            .unwrap();
        let hw = h * w;
        for n in 0..batch {
            for oc in 0..c_out {
                for p in 0..hw {
                    let mut ref_v = b_data[oc];
                    for ic in 0..c_in {
                        ref_v += w_data[oc * c_in + ic] * x_data[(n * c_in + ic) * hw + p];
                    }
                    let got = y_pw[(n * c_out + oc) * hw + p];
                    assert!(
                        (got - ref_v).abs() < 1e-5,
                        "1x1 conv mismatch at ({n},{oc},{p}): got {got} vs ref {ref_v}"
                    );
                }
            }
        }

        let (in_h, in_w) = (5usize, 6usize);
        let x2_data: Vec<f32> = (0..2 * in_h * in_w).map(|i| (i as f32) * 0.1).collect();
        let w2_data: Vec<f32> = (0..3 * 2 * 9)
            .map(|i| ((i % 5) as f32 - 2.0) * 0.25)
            .collect();
        let b2_data = vec![1.0_f32, -1.0, 0.5];
        let conv2_bytes = build_single_node_model(
            pb_node(
                "Conv",
                &["x", "w", "b"],
                &["y"],
                &[
                    pb_attr_ints("strides", &[2, 2]),
                    pb_attr_ints("dilations", &[1, 2]),
                    pb_attr_ints("pads", &[1, 0, 0, 1]),
                ],
            ),
            &[
                pb_tensor_f32("w", &[3, 2, 3, 3], &w2_data),
                pb_tensor_f32("b", &[3], &b2_data),
            ],
            &["x"],
            &["y"],
        );
        let conv2_m = OnnxModel::<SequentialBackend>::from_bytes_with_limits(
            &conv2_bytes,
            ParseLimits::default(),
            &backend,
        )
        .unwrap();
        let x2_t = Tensor::from_slice_on([1, 2, in_h, in_w], &x2_data, &backend).unwrap();
        let y2_val = conv2_m
            .run(&[("x", OnnxValue::Float(x2_t))], &backend)
            .unwrap();
        assert_eq!(y2_val[0].1.shape(), &[1, 3, 2, 2]);
        let y2 = y2_val[0].1.to_f32_vec(&backend).unwrap();
        for oc in 0..3 {
            for oh in 0..2 {
                for ow in 0..2 {
                    let mut acc = b2_data[oc];
                    for ic in 0..2 {
                        for ky in 0..3 {
                            let iy = (oh * 2 + ky) as isize - 1;
                            if iy < 0 || iy >= in_h as isize {
                                continue;
                            }
                            for kx in 0..3 {
                                let ix = (ow * 2 + kx * 2) as isize;
                                if ix < 0 || ix >= in_w as isize {
                                    continue;
                                }
                                acc += x2_data[ic * in_h * in_w + iy as usize * in_w + ix as usize]
                                    * w2_data[(oc * 2 + ic) * 9 + ky * 3 + kx];
                            }
                        }
                    }
                    let got = y2[oc * 4 + oh * 2 + ow];
                    assert!(
                        (got - acc).abs() < 1e-5,
                        "3x3 im2col conv mismatch at ({oc},{oh},{ow}): got {got} vs ref {acc}"
                    );
                }
            }
        }

        let pad_bytes = build_single_node_model(
            pb_node("Pad", &["x", "pads"], &["y"], &[]),
            &[pb_tensor_i64("pads", &[8], &[0, 0, 1, 0, 0, 1, 0, 1])],
            &["x"],
            &["y"],
        );
        let pad_m = OnnxModel::<SequentialBackend>::from_bytes_with_limits(
            &pad_bytes,
            ParseLimits::default(),
            &backend,
        )
        .unwrap();
        let xp = Tensor::from_slice_on([1, 1, 2, 2], &[1.0_f32, 2.0, 3.0, 4.0], &backend).unwrap();
        let yp = pad_m.run(&[("x", OnnxValue::Float(xp))], &backend).unwrap();
        assert_eq!(yp[0].1.shape(), &[1, 2, 3, 3]);
        assert_eq!(
            yp[0].1.to_f32_vec(&backend).unwrap(),
            vec![
                0.0, 0.0, 0.0, 1.0, 2.0, 0.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0,
            ]
        );
    }

    #[test]
    fn resize_nearest_modes_relu_nan_pad_neg_and_dilated_ceil_maxpool() {
        let backend = SequentialBackend;

        let x_rz = Tensor::from_slice_on(
            [2, 1, 1, 4],
            &[10.0_f32, 20.0, 30.0, 40.0, 1.0, 2.0, 3.0, 4.0],
            &backend,
        )
        .unwrap();
        let sizes_2_1_1_3 = pb_tensor_i64("sizes", &[4], &[2, 1, 1, 3]);
        for (attrs, expected) in [
            (
                vec![pb_attr_str("mode", "nearest")],
                vec![10.0_f32, 20.0, 40.0, 1.0, 2.0, 4.0],
            ),
            (
                vec![
                    pb_attr_str("mode", "nearest"),
                    pb_attr_str("coordinate_transformation_mode", "asymmetric"),
                    pb_attr_str("nearest_mode", "floor"),
                ],
                vec![10.0_f32, 20.0, 30.0, 1.0, 2.0, 3.0],
            ),
            (
                vec![
                    pb_attr_str("mode", "nearest"),
                    pb_attr_str("coordinate_transformation_mode", "align_corners"),
                    pb_attr_str("nearest_mode", "round_prefer_ceil"),
                ],
                vec![10.0_f32, 30.0, 40.0, 1.0, 3.0, 4.0],
            ),
        ] {
            let bytes = build_single_node_model(
                pb_node("Resize", &["x", "", "", "sizes"], &["y"], &attrs),
                std::slice::from_ref(&sizes_2_1_1_3),
                &["x"],
                &["y"],
            );
            let m = OnnxModel::<SequentialBackend>::from_bytes_with_limits(
                &bytes,
                ParseLimits::default(),
                &backend,
            )
            .unwrap();
            let y = m
                .run(&[("x", OnnxValue::Float(x_rz.clone()))], &backend)
                .unwrap()[0]
                .1
                .to_f32_vec(&backend)
                .unwrap();
            assert_eq!(y, expected);
        }

        let bad_ctm = build_single_node_model(
            pb_node(
                "Resize",
                &["x", "", "", "sizes"],
                &["y"],
                &[
                    pb_attr_str("mode", "nearest"),
                    pb_attr_str("coordinate_transformation_mode", "tf_crop_and_resize"),
                ],
            ),
            &[sizes_2_1_1_3],
            &["x"],
            &["y"],
        );
        let bad_ctm_m = OnnxModel::<SequentialBackend>::from_bytes_with_limits(
            &bad_ctm,
            ParseLimits::default(),
            &backend,
        )
        .unwrap();
        assert!(matches!(
            bad_ctm_m.run(&[("x", OnnxValue::Float(x_rz.clone()))], &backend),
            Err(OnnxError::InvalidGraph(_))
        ));

        let bad_nc = build_single_node_model(
            pb_node(
                "Resize",
                &["x", "", "", "sizes"],
                &["y"],
                &[pb_attr_str("mode", "nearest")],
            ),
            &[pb_tensor_i64("sizes", &[4], &[1, 1, 1, 3])],
            &["x"],
            &["y"],
        );
        let bad_nc_m = OnnxModel::<SequentialBackend>::from_bytes_with_limits(
            &bad_nc,
            ParseLimits::default(),
            &backend,
        )
        .unwrap();
        assert!(matches!(
            bad_nc_m.run(&[("x", OnnxValue::Float(x_rz))], &backend),
            Err(OnnxError::InvalidGraph(_))
        ));

        let relu_bytes =
            build_single_node_model(pb_node("Relu", &["x"], &["y"], &[]), &[], &["x"], &["y"]);
        let relu_m = OnnxModel::<SequentialBackend>::from_bytes_with_limits(
            &relu_bytes,
            ParseLimits::default(),
            &backend,
        )
        .unwrap();
        let x_nan = Tensor::from_slice_on([4], &[-2.0_f32, -0.0, 3.5, f32::NAN], &backend).unwrap();
        let y_nan = relu_m
            .run(&[("x", OnnxValue::Float(x_nan))], &backend)
            .unwrap()[0]
            .1
            .to_f32_vec(&backend)
            .unwrap();
        assert_eq!(y_nan[0], 0.0);
        assert_eq!(y_nan[1].to_bits(), 0.0_f32.to_bits());
        assert_eq!(y_nan[2], 3.5);
        assert!(y_nan[3].is_nan());

        let neg_pad_bytes = build_single_node_model(
            pb_node("Pad", &["x", "pads"], &["y"], &[]),
            &[pb_tensor_i64("pads", &[8], &[0, 0, -1, 0, 0, 0, 0, 0])],
            &["x"],
            &["y"],
        );
        let neg_pad_m = OnnxModel::<SequentialBackend>::from_bytes_with_limits(
            &neg_pad_bytes,
            ParseLimits::default(),
            &backend,
        )
        .unwrap();
        let x_pad = Tensor::from_slice_on([1, 1, 2, 2], &[1.0_f32; 4], &backend).unwrap();
        assert!(matches!(
            neg_pad_m.run(&[("x", OnnxValue::Float(x_pad))], &backend),
            Err(OnnxError::InvalidGraph(_))
        ));

        let mp_dil = build_single_node_model(
            pb_node(
                "MaxPool",
                &["x"],
                &["y"],
                &[
                    pb_attr_ints("kernel_shape", &[2, 2]),
                    pb_attr_ints("strides", &[2, 2]),
                    pb_attr_ints("dilations", &[2, 2]),
                    pb_attr_int("ceil_mode", 1),
                ],
            ),
            &[],
            &["x"],
            &["y"],
        );
        let mp_dil_m = OnnxModel::<SequentialBackend>::from_bytes_with_limits(
            &mp_dil,
            ParseLimits::default(),
            &backend,
        )
        .unwrap();
        let mut x_mp = Vec::with_capacity(32);
        for i in 0..16 {
            x_mp.push(i as f32);
        }
        for i in 0..16 {
            x_mp.push(-(i as f32));
        }
        let x_mp_t = Tensor::from_slice_on([2, 1, 4, 4], &x_mp, &backend).unwrap();
        let y_mp = mp_dil_m
            .run(&[("x", OnnxValue::Float(x_mp_t))], &backend)
            .unwrap();
        assert_eq!(y_mp[0].1.shape(), &[2, 1, 2, 2]);
        assert_eq!(
            y_mp[0].1.to_f32_vec(&backend).unwrap(),
            vec![10.0, 10.0, 10.0, 10.0, 0.0, -2.0, -8.0, -10.0]
        );
    }

    #[test]
    fn fusion_conv_bn_pad_add_relu_nan_and_moirai_workspace_parity() {
        // Build: Pad(0, spatial) -> Conv(1x1, 8->16) -> BN -> Add(skip) -> Relu
        // Plus full-tile 8x12 GEMM check with NaN in input verifying NEON Relu preserves NaN.
        let (c_in, c_out, h, w) = (8usize, 16usize, 4usize, 16usize);
        let w_vals: Vec<f32> = (0..c_out * c_in)
            .map(|i| ((i % 11) as f32 - 5.0) * 0.1)
            .collect();
        let b_vals: Vec<f32> = (0..c_out).map(|i| (i as f32) * 0.05 - 0.3).collect();
        let bn_s: Vec<f32> = (0..c_out).map(|i| 0.5 + (i as f32) * 0.1).collect();
        let bn_b: Vec<f32> = (0..c_out).map(|i| (i as f32) * -0.02).collect();
        let bn_m: Vec<f32> = vec![0.1; c_out];
        let bn_v: Vec<f32> = vec![0.8; c_out];
        let skip_vals: Vec<f32> = (0..c_out * h * w)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.2)
            .collect();
        let pads_vals = [0i64, 0, 0, 0, 0, 0, 0, 0];

        let nodes = vec![
            pb_node("Identity", &["x"], &["x_id"], &[]),
            pb_node("Pad", &["x_id", "pads"], &["xp"], &[]),
            pb_node("Conv", &["xp", "w", "b"], &["c"], &[]),
            pb_node(
                "BatchNormalization",
                &["c", "bn_s", "bn_b", "bn_m", "bn_v"],
                &["bn"],
                &[pb_attr_float("epsilon", 1e-5)],
            ),
            pb_node("Add", &["bn", "skip"], &["a"], &[]),
            pb_node("Relu", &["a"], &["y"], &[]),
            // Dead node should be eliminated by DCE.
            pb_node("Relu", &["x"], &["dead"], &[]),
        ];
        let inits = vec![
            pb_tensor_i64("pads", &[8], &pads_vals),
            pb_tensor_f32("w", &[c_out as u64, c_in as u64, 1, 1], &w_vals),
            pb_tensor_f32("b", &[c_out as u64], &b_vals),
            pb_tensor_f32("bn_s", &[c_out as u64], &bn_s),
            pb_tensor_f32("bn_b", &[c_out as u64], &bn_b),
            pb_tensor_f32("bn_m", &[c_out as u64], &bn_m),
            pb_tensor_f32("bn_v", &[c_out as u64], &bn_v),
            pb_tensor_f32("skip", &[1, c_out as u64, h as u64, w as u64], &skip_vals),
        ];
        let model_bytes = build_graph_model(&nodes, &inits, &["x"], &["y"]);

        let seq = SequentialBackend::new();
        let moi = MoiraiBackend::new();
        let m_seq = OnnxModel::<SequentialBackend>::from_bytes(&model_bytes).unwrap();
        let m_moi = OnnxModel::<MoiraiBackend>::from_bytes(&model_bytes).unwrap();
        // Entire 7-node graph must fuse/fold down to ONE single Conv node!
        assert_eq!(m_seq.compiled_node_count(), 1);

        let mut x_vals: Vec<f32> = (0..c_in * h * w)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.25)
            .collect();
        // Inject NaN at (0, 0, 0, 0) to verify NEON fused Relu preserves NaN bit-wise.
        x_vals[0] = f32::NAN;

        let mut ws_seq = OnnxWorkspace::new();
        let mut ws_moi = OnnxWorkspace::new();
        let x_seq = Tensor::from_slice_on([1, c_in, h, w], &x_vals, &seq).unwrap();
        let x_moi = Tensor::from_slice_on([1, c_in, h, w], &x_vals, &moi).unwrap();
        let y_seq = m_seq
            .run_single_f32_with_workspace(x_seq.clone(), &seq, &mut ws_seq)
            .unwrap()[0]
            .1
            .to_f32_vec(&seq)
            .unwrap();
        // Second call exercises recycled workspace buffers.
        let y_seq2 = m_seq
            .run_single_f32_with_workspace(x_seq, &seq, &mut ws_seq)
            .unwrap()[0]
            .1
            .to_f32_vec(&seq)
            .unwrap();
        let y_moi = m_moi
            .run_single_f32_with_workspace(x_moi, &moi, &mut ws_moi)
            .unwrap()[0]
            .1
            .to_f32_vec(&moi)
            .unwrap();
        assert_eq!(y_seq.len(), y_seq2.len());
        assert_eq!(y_seq.len(), y_moi.len());

        let hw = h * w;
        for oc in 0..c_out {
            let inv_std = bn_s[oc] / (bn_v[oc] + 1e-5_f32).sqrt();
            let b_eff = (b_vals[oc] - bn_m[oc]) * inv_std + bn_b[oc];
            for p in 0..hw {
                let mut acc = b_eff + skip_vals[oc * hw + p];
                for ic in 0..c_in {
                    acc += (w_vals[oc * c_in + ic] * inv_std) * x_vals[ic * hw + p];
                }
                let expected = if acc <= 0.0 { 0.0 } else { acc };
                let idx = oc * hw + p;
                if expected.is_nan() {
                    assert!(y_seq[idx].is_nan(), "NEON fused Relu must preserve NaN");
                    assert!(y_moi[idx].is_nan());
                } else {
                    assert!((y_seq[idx] - expected).abs() < 1e-5);
                    assert!((y_seq2[idx] - expected).abs() < 1e-5);
                    assert!((y_moi[idx] - expected).abs() < 1e-5);
                }
            }
        }
    }

    #[test]
    fn dwconv3x3_s1_s2_and_maxpool_transpose_match_oracle() {
        let seq = SequentialBackend::new();
        let moi = MoiraiBackend::new();
        let (c, h, w) = (10usize, 15usize, 19usize);
        let x_data: Vec<f32> = (0..c * h * w)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.2)
            .collect();
        let w_data: Vec<f32> = (0..c * 9).map(|i| ((i % 9) as f32 - 4.0) * 0.15).collect();
        let b_data: Vec<f32> = (0..c).map(|i| (i as f32) * 0.05).collect();
        let slope_data: Vec<f32> = (0..c).map(|i| 0.1 + (i as f32) * 0.03).collect();

        for stride in [1usize, 2usize] {
            let nodes = vec![
                pb_node(
                    "Conv",
                    &["x", "w", "b"],
                    &["c"],
                    &[
                        pb_attr_int("group", c as i64),
                        pb_attr_ints("strides", &[stride as i64, stride as i64]),
                        pb_attr_ints("pads", &[1, 1, 1, 1]),
                    ],
                ),
                pb_node("PRelu", &["c", "slope"], &["y"], &[]),
            ];
            let inits = vec![
                pb_tensor_f32("w", &[c as u64, 1, 3, 3], &w_data),
                pb_tensor_f32("b", &[c as u64], &b_data),
                pb_tensor_f32("slope", &[c as u64, 1, 1], &slope_data),
            ];
            let bytes = build_graph_model(&nodes, &inits, &["x"], &["y"]);
            let ms = OnnxModel::<SequentialBackend>::from_bytes(&bytes).unwrap();
            let mm = OnnxModel::<MoiraiBackend>::from_bytes(&bytes).unwrap();
            assert_eq!(ms.compiled_node_count(), 1);
            let ys = ms
                .run_single_f32(Tensor::from_slice_on([1, c, h, w], &x_data, &seq).unwrap())
                .unwrap();
            let ym = mm
                .run_single_f32(Tensor::from_slice_on([1, c, h, w], &x_data, &moi).unwrap())
                .unwrap();
            let out_h = (h + 2 - 3) / stride + 1;
            let out_w = (w + 2 - 3) / stride + 1;
            assert_eq!(ys[0].1.shape(), &[1, c, out_h, out_w]);
            let ys_v = ys[0].1.to_f32_vec(&seq).unwrap();
            let ym_v = ym[0].1.to_f32_vec(&moi).unwrap();
            for ch in 0..c {
                for oh in 0..out_h {
                    for ow in 0..out_w {
                        let mut acc = b_data[ch];
                        for ky in 0..3 {
                            let iy = (oh * stride + ky) as isize - 1;
                            if iy < 0 || iy >= h as isize {
                                continue;
                            }
                            for kx in 0..3 {
                                let ix = (ow * stride + kx) as isize - 1;
                                if ix < 0 || ix >= w as isize {
                                    continue;
                                }
                                acc += x_data[ch * h * w + iy as usize * w + ix as usize]
                                    * w_data[ch * 9 + ky * 3 + kx];
                            }
                        }
                        let exp = if acc >= 0.0 {
                            acc
                        } else {
                            acc * slope_data[ch]
                        };
                        let idx = (ch * out_h + oh) * out_w + ow;
                        assert!(
                            (ys_v[idx] - exp).abs() < 1e-4,
                            "dwconv s={stride} seq mismatch at ({ch},{oh},{ow}): {} vs {exp}",
                            ys_v[idx]
                        );
                        assert!(
                            (ym_v[idx] - exp).abs() < 1e-4,
                            "dwconv s={stride} moi mismatch at ({ch},{oh},{ow})"
                        );
                    }
                }
            }
        }
    }
}
