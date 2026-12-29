//! Pure-Rust ONNX inference graph executor backed by `consus-onnx` and `coeus-ops`.
//!
//! Decodes ONNX `ModelProto` bytes once via `consus_onnx::parse_executable_model` into an
//! owned `OnnxModel` and executes topological forward inference on any `coeus_ops::BackendOps` CPU
//! backend (`MoiraiBackend`, `SequentialBackend`) using `coeus-tensor` and `coeus-ops` kernels.

use std::collections::HashMap;

use coeus_core::{
    Backend, ComputeBackend, CpuAddressableStorage, CpuAddressableStorageMut, MoiraiBackend,
};
use coeus_ops::{
    add, broadcast_to, cat, div, leaky_relu, matmul, mul, pad, resize_2d, sigmoid, sub, tanh,
    BackendOps, ConvolutionForward, ResizeMode,
};
use coeus_tensor::Tensor;
use consus_onnx::{
    parse_executable_model, AttributeValue, ElementType, ParseError, ParseLimits, TensorData,
};
use thiserror::Error;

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

/// Runtime tensor value flowing between ONNX graph nodes.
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

    /// Extract integer values as `Vec<i64>` (supports `Int64`, or rounds `Float`/`Float64` if needed).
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

#[derive(Clone)]
enum OwnedAttr<B: ComputeBackend> {
    Float(f32),
    Int(i64),
    String(String),
    Tensor(OnnxValue<B>),
    Floats(Vec<f32>),
    Ints(Vec<i64>),
    Unknown,
}

#[derive(Clone)]
struct OwnedNode<B: ComputeBackend> {
    name: String,
    op: String,
    inputs: Vec<String>,
    outputs: Vec<String>,
    attrs: HashMap<String, OwnedAttr<B>>,
}

impl<B: ComputeBackend> OwnedNode<B> {
    fn attr_int(&self, key: &str) -> Option<i64> {
        match self.attrs.get(key) {
            Some(OwnedAttr::Int(v)) => Some(*v),
            _ => None,
        }
    }

    fn attr_float(&self, key: &str) -> Option<f32> {
        match self.attrs.get(key) {
            Some(OwnedAttr::Float(v)) => Some(*v),
            _ => None,
        }
    }

    fn attr_str(&self, key: &str) -> Option<&str> {
        match self.attrs.get(key) {
            Some(OwnedAttr::String(s)) => Some(s.as_str()),
            _ => None,
        }
    }

    fn attr_ints(&self, key: &str) -> Option<&[i64]> {
        match self.attrs.get(key) {
            Some(OwnedAttr::Ints(v)) => Some(v.as_slice()),
            _ => None,
        }
    }
}

/// Owned, pre-decoded ONNX inference model executable on Coeus tensors.
#[derive(Clone)]
pub struct OnnxModel<B: ComputeBackend = MoiraiBackend> {
    input_names: Vec<String>,
    output_names: Vec<String>,
    initializers: HashMap<String, OnnxValue<B>>,
    nodes: Vec<OwnedNode<B>>,
}

fn decode_tensor_data<B>(td: &TensorData<'_>, backend: &B) -> OnnxResult<OnnxValue<B>>
where
    B: ComputeBackend,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    let shape: Vec<usize> = td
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
            let tensor_shape = if shape.is_empty() { vec![1] } else { shape };
            let t = Tensor::from_slice_on(tensor_shape, &data, backend)
                .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
            Ok(OnnxValue::Float(t))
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
            Ok(OnnxValue::Int64 { data, shape })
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
            Ok(OnnxValue::Float64 { data, shape })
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
            Ok(OnnxValue::Int64 { data, shape })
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
            Ok(OnnxValue::Int64 { data, shape })
        }
        other => Err(OnnxError::InvalidGraph(format!(
            "unsupported tensor element type {other:?} for '{}'",
            td.name
        ))),
    }
}

impl<B> OnnxModel<B>
where
    B: BackendOps<f32> + Backend + Default,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    /// Parse an ONNX model byte buffer via `consus-onnx` and materialize weights on `B::default()`.
    pub fn from_bytes(bytes: &[u8]) -> OnnxResult<Self> {
        Self::from_bytes_with_limits(bytes, ParseLimits::default(), &B::default())
    }

    /// Parse an ONNX model byte buffer with explicit resource limits and backend instance.
    pub fn from_bytes_with_limits(
        bytes: &[u8],
        limits: ParseLimits,
        backend: &B,
    ) -> OnnxResult<Self> {
        let doc = parse_executable_model(bytes, limits)?;
        let mut initializers = HashMap::with_capacity(doc.initializers.len());
        for init in &doc.initializers {
            let val = decode_tensor_data(init, backend)?;
            initializers.insert(init.name.to_owned(), val);
        }

        let input_names: Vec<String> = doc
            .inputs
            .iter()
            .filter(|v| !initializers.contains_key(v.name))
            .map(|v| v.name.to_owned())
            .collect();
        let output_names: Vec<String> = doc.outputs.iter().map(|v| v.name.to_owned()).collect();

        let mut nodes = Vec::with_capacity(doc.nodes.len());
        for node in &doc.nodes {
            let mut attrs = HashMap::with_capacity(node.attributes.len());
            for attr in &node.attributes {
                let owned = match &attr.value {
                    AttributeValue::Float(v) => OwnedAttr::Float(*v),
                    AttributeValue::Int(v) => OwnedAttr::Int(*v),
                    AttributeValue::Bytes(b) => {
                        OwnedAttr::String(String::from_utf8_lossy(b).into_owned())
                    }
                    AttributeValue::Tensor(t) => OwnedAttr::Tensor(decode_tensor_data(t, backend)?),
                    AttributeValue::Floats(v) => OwnedAttr::Floats(v.clone()),
                    AttributeValue::Ints(v) => OwnedAttr::Ints(v.clone()),
                    _ => OwnedAttr::Unknown,
                };
                attrs.insert(attr.name.to_owned(), owned);
            }
            nodes.push(OwnedNode {
                name: node.name.to_owned(),
                op: node.operation.to_owned(),
                inputs: node.inputs.iter().map(|&s| s.to_owned()).collect(),
                outputs: node.outputs.iter().map(|&s| s.to_owned()).collect(),
                attrs,
            });
        }

        Ok(Self {
            input_names,
            output_names,
            initializers,
            nodes,
        })
    }

    /// Declared graph input names (excluding static initializers).
    #[must_use]
    pub fn input_names(&self) -> &[String] {
        &self.input_names
    }

    /// Declared graph output names in model order.
    #[must_use]
    pub fn output_names(&self) -> &[String] {
        &self.output_names
    }

    /// Execute a forward pass given named input tensors and return declared outputs in order.
    pub fn run(
        &self,
        inputs: &[(&str, OnnxValue<B>)],
        backend: &B,
    ) -> OnnxResult<Vec<(String, OnnxValue<B>)>> {
        let mut env: HashMap<&str, OnnxValue<B>> =
            HashMap::with_capacity(self.initializers.len() + self.nodes.len());
        for (k, v) in &self.initializers {
            env.insert(k.as_str(), v.clone());
        }
        for (name, val) in inputs {
            env.insert(name, val.clone());
        }

        for node in &self.nodes {
            let outs = execute_node(node, &env, backend)?;
            if outs.len() != node.outputs.len() {
                return Err(OnnxError::InvalidGraph(format!(
                    "node '{}' ({}) produced {} outputs, expected {}",
                    node.name,
                    node.op,
                    outs.len(),
                    node.outputs.len()
                )));
            }
            for (out_name, val) in node.outputs.iter().zip(outs) {
                if !out_name.is_empty() {
                    env.insert(out_name.as_str(), val);
                }
            }
        }

        let mut results = Vec::with_capacity(self.output_names.len());
        for name in &self.output_names {
            let val = env.remove(name.as_str()).ok_or_else(|| {
                OnnxError::InvalidGraph(format!("missing declared graph output '{name}'"))
            })?;
            results.push((name.clone(), val));
        }
        Ok(results)
    }

    /// Convenience single-input `f32` inference returning declared outputs in order.
    pub fn run_single_f32(&self, input: Tensor<f32, B>) -> OnnxResult<Vec<(String, OnnxValue<B>)>> {
        let first_in = self
            .input_names
            .first()
            .ok_or_else(|| OnnxError::InvalidGraph("model has no graph inputs".into()))?;
        self.run(
            &[(first_in.as_str(), OnnxValue::Float(input))],
            &B::default(),
        )
    }
}

fn ensure_contiguous<B>(t: &Tensor<f32, B>, backend: &B) -> OnnxResult<Tensor<f32, B>>
where
    B: ComputeBackend,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    if t.layout().is_contiguous()
        && t.layout().offset() == 0
        && t.storage().as_slice().len() == t.layout().numel()
    {
        Ok(t.clone())
    } else {
        let v = t
            .to_vec_on(backend)
            .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
        Tensor::from_slice_on(t.shape(), &v, backend)
            .map_err(|e| OnnxError::Backend(format!("{e:?}")))
    }
}

fn get_input<'a, B: ComputeBackend>(
    node: &OwnedNode<B>,
    idx: usize,
    env: &'a HashMap<&str, OnnxValue<B>>,
) -> OnnxResult<&'a OnnxValue<B>> {
    let name = node.inputs.get(idx).ok_or_else(|| {
        OnnxError::InvalidGraph(format!(
            "node '{}' ({}) missing input #{idx}",
            node.name, node.op
        ))
    })?;
    env.get(name.as_str()).ok_or_else(|| {
        OnnxError::InvalidGraph(format!(
            "node '{}' ({}) references undefined input '{name}'",
            node.name, node.op
        ))
    })
}

fn get_opt_input<'a, B: ComputeBackend>(
    node: &OwnedNode<B>,
    idx: usize,
    env: &'a HashMap<&str, OnnxValue<B>>,
) -> Option<&'a OnnxValue<B>> {
    let name = node.inputs.get(idx)?;
    if name.is_empty() {
        None
    } else {
        env.get(name.as_str())
    }
}

fn broadcast_shapes(a: &[usize], b: &[usize]) -> OnnxResult<Vec<usize>> {
    let nd = a.len().max(b.len());
    let mut out = vec![1usize; nd];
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

fn promote_and_broadcast<B>(
    t: &Tensor<f32, B>,
    target: &[usize],
    backend: &B,
) -> OnnxResult<Tensor<f32, B>>
where
    B: BackendOps<f32> + Default,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    if t.shape() == target {
        return Ok(t.clone());
    }
    let mut cur = ensure_contiguous(t, backend)?;
    while cur.ndim() < target.len() {
        cur = cur.unsqueeze(0);
    }
    if cur.shape() == target {
        return Ok(cur);
    }
    let b =
        broadcast_to(&cur, target, backend).map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
    ensure_contiguous(&b, backend)
}

fn broadcast_pair<B>(
    a: &Tensor<f32, B>,
    b: &Tensor<f32, B>,
    backend: &B,
) -> OnnxResult<(Tensor<f32, B>, Tensor<f32, B>)>
where
    B: BackendOps<f32> + Default,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    if a.shape() == b.shape() {
        return Ok((a.clone(), b.clone()));
    }
    let target = broadcast_shapes(a.shape(), b.shape())?;
    let a_b = promote_and_broadcast(a, &target, backend)?;
    let b_b = promote_and_broadcast(b, &target, backend)?;
    Ok((a_b, b_b))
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

fn execute_node<B>(
    node: &OwnedNode<B>,
    env: &HashMap<&str, OnnxValue<B>>,
    backend: &B,
) -> OnnxResult<Vec<OnnxValue<B>>>
where
    B: BackendOps<f32> + Backend + Default,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    match node.op.as_str() {
        "Identity" => Ok(vec![get_input(node, 0, env)?.clone()]),
        "Constant" => exec_constant(node, backend),
        "ConstantOfShape" => exec_constant_of_shape(node, env, backend),
        "Shape" => {
            let x = get_input(node, 0, env)?;
            let data: Vec<i64> = x.shape().iter().map(|&d| d as i64).collect();
            let len = data.len();
            Ok(vec![OnnxValue::Int64 {
                data,
                shape: vec![len],
            }])
        }
        "Cast" => exec_cast(node, env, backend),
        "Relu" => {
            let x = get_input(node, 0, env)?
                .as_float()
                .ok_or_else(|| OnnxError::InvalidGraph("Relu expects Float input".into()))?;
            let x_c = ensure_contiguous(x, backend)?;
            let src = x_c.storage().as_slice();
            let mut dst = vec![0.0_f32; src.len()];
            for (d, &v) in dst.iter_mut().zip(src.iter()) {
                // Preserve NaN per ONNX/IEEE semantics (`NaN <= 0.0` is false -> returns `NaN`).
                *d = if v <= 0.0 { 0.0 } else { v };
            }
            let y = Tensor::from_slice_on(x_c.shape(), &dst, backend)
                .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
            Ok(vec![OnnxValue::Float(y)])
        }
        "Sigmoid" => {
            let x = get_input(node, 0, env)?
                .as_float()
                .ok_or_else(|| OnnxError::InvalidGraph("Sigmoid expects Float input".into()))?;
            let y = sigmoid(x, backend).map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
            Ok(vec![OnnxValue::Float(y)])
        }
        "Tanh" => {
            let x = get_input(node, 0, env)?
                .as_float()
                .ok_or_else(|| OnnxError::InvalidGraph("Tanh expects Float input".into()))?;
            let y = tanh(x, backend).map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
            Ok(vec![OnnxValue::Float(y)])
        }
        "LeakyRelu" => {
            let x = get_input(node, 0, env)?
                .as_float()
                .ok_or_else(|| OnnxError::InvalidGraph("LeakyRelu expects Float input".into()))?;
            let alpha = f64::from(node.attr_float("alpha").unwrap_or(0.01));
            let y =
                leaky_relu(x, backend, alpha).map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
            Ok(vec![OnnxValue::Float(y)])
        }
        "PRelu" => exec_prelu(node, env, backend),
        "Clip" => exec_clip(node, env, backend),
        "Add" | "Sub" | "Mul" | "Div" => exec_binary(node, env, backend),
        "Conv" => exec_conv2d(node, env, backend),
        "MaxPool" => exec_max_pool2d(node, env, backend),
        "AveragePool" => exec_avg_pool2d(node, env, backend),
        "GlobalAveragePool" => exec_global_avg_pool2d(node, env, backend),
        "BatchNormalization" => exec_batch_norm(node, env, backend),
        "Reshape" => exec_reshape(node, env, backend),
        "Transpose" => exec_transpose(node, env, backend),
        "Concat" => exec_concat(node, env, backend),
        "Pad" => exec_pad(node, env, backend),
        "Slice" => exec_slice(node, env, backend),
        "Resize" => exec_resize(node, env, backend),
        "Flatten" => exec_flatten(node, env, backend),
        "Squeeze" => exec_squeeze(node, env, backend),
        "Unsqueeze" => exec_unsqueeze(node, env, backend),
        "MatMul" => exec_matmul(node, env, backend),
        "Gemm" => exec_gemm(node, env, backend),
        "Softmax" => exec_softmax(node, env, backend),
        other => Err(OnnxError::UnsupportedOp(other.to_owned())),
    }
}

fn exec_constant<B>(node: &OwnedNode<B>, backend: &B) -> OnnxResult<Vec<OnnxValue<B>>>
where
    B: ComputeBackend,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    if let Some(OwnedAttr::Tensor(v)) = node.attrs.get("value") {
        return Ok(vec![v.clone()]);
    }
    if let Some(OwnedAttr::Float(f)) = node.attrs.get("value_float") {
        let t = Tensor::from_slice_on([1], &[*f], backend)
            .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
        return Ok(vec![OnnxValue::Float(t)]);
    }
    if let Some(OwnedAttr::Int(i)) = node.attrs.get("value_int") {
        return Ok(vec![OnnxValue::Int64 {
            data: vec![*i],
            shape: vec![],
        }]);
    }
    if let Some(OwnedAttr::Floats(fs)) = node.attrs.get("value_floats") {
        let t = Tensor::from_slice_on([fs.len()], fs, backend)
            .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
        return Ok(vec![OnnxValue::Float(t)]);
    }
    if let Some(OwnedAttr::Ints(is)) = node.attrs.get("value_ints") {
        return Ok(vec![OnnxValue::Int64 {
            data: is.clone(),
            shape: vec![is.len()],
        }]);
    }
    Err(OnnxError::InvalidGraph(format!(
        "Constant node '{}' missing supported value attribute",
        node.name
    )))
}

fn exec_constant_of_shape<B>(
    node: &OwnedNode<B>,
    env: &HashMap<&str, OnnxValue<B>>,
    backend: &B,
) -> OnnxResult<Vec<OnnxValue<B>>>
where
    B: ComputeBackend,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    let shape_i64 = get_input(node, 0, env)?.to_i64_vec(backend)?;
    let shape: Vec<usize> = shape_i64
        .iter()
        .map(|&d| {
            usize::try_from(d)
                .map_err(|_| OnnxError::InvalidGraph(format!("negative ConstantOfShape dim {d}")))
        })
        .collect::<OnnxResult<_>>()?;
    let n: usize = shape
        .iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b))
        .ok_or_else(|| OnnxError::InvalidGraph("ConstantOfShape overflow".into()))?;

    match node.attrs.get("value") {
        Some(OwnedAttr::Tensor(OnnxValue::Int64 { data, .. })) => {
            let fill = data.first().copied().unwrap_or(0);
            Ok(vec![OnnxValue::Int64 {
                data: vec![fill; n],
                shape,
            }])
        }
        Some(OwnedAttr::Tensor(OnnxValue::Float(t))) => {
            let vals = t
                .to_vec_on(backend)
                .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
            let fill = vals.first().copied().unwrap_or(0.0);
            let out_shape = if shape.is_empty() { vec![1] } else { shape };
            let out = Tensor::from_slice_on(out_shape, &vec![fill; n.max(1)], backend)
                .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
            Ok(vec![OnnxValue::Float(out)])
        }
        Some(OwnedAttr::Tensor(OnnxValue::Float64 { data, .. })) => {
            let fill = data.first().copied().unwrap_or(0.0);
            Ok(vec![OnnxValue::Float64 {
                data: vec![fill; n],
                shape,
            }])
        }
        _ => {
            // Default ONNX ConstantOfShape fills Float32 zeros.
            let out_shape = if shape.is_empty() { vec![1] } else { shape };
            let out = Tensor::from_slice_on(out_shape, &vec![0.0_f32; n.max(1)], backend)
                .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
            Ok(vec![OnnxValue::Float(out)])
        }
    }
}

fn exec_cast<B>(
    node: &OwnedNode<B>,
    env: &HashMap<&str, OnnxValue<B>>,
    backend: &B,
) -> OnnxResult<Vec<OnnxValue<B>>>
where
    B: ComputeBackend,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    let x = get_input(node, 0, env)?;
    let to_code = node
        .attr_int("to")
        .ok_or_else(|| OnnxError::InvalidGraph("Cast missing 'to' attribute".into()))?;
    let to = ElementType::from(to_code as i32);
    let shape = x.shape().to_vec();
    match to {
        ElementType::Float => {
            let data = x.to_f32_vec(backend)?;
            let t_shape = if shape.is_empty() { vec![1] } else { shape };
            let t = Tensor::from_slice_on(t_shape, &data, backend)
                .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
            Ok(vec![OnnxValue::Float(t)])
        }
        ElementType::Int64 | ElementType::Int32 | ElementType::Uint8 | ElementType::Bool => {
            let data = x.to_i64_vec(backend)?;
            Ok(vec![OnnxValue::Int64 { data, shape }])
        }
        ElementType::Double => {
            let f = x.to_f32_vec(backend)?;
            Ok(vec![OnnxValue::Float64 {
                data: f.into_iter().map(f64::from).collect(),
                shape,
            }])
        }
        other => Err(OnnxError::InvalidGraph(format!(
            "unsupported Cast target {other:?}"
        ))),
    }
}

fn exec_prelu<B>(
    node: &OwnedNode<B>,
    env: &HashMap<&str, OnnxValue<B>>,
    backend: &B,
) -> OnnxResult<Vec<OnnxValue<B>>>
where
    B: BackendOps<f32> + Default,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    let x = get_input(node, 0, env)?
        .as_float()
        .ok_or_else(|| OnnxError::InvalidGraph("PRelu X must be Float".into()))?;
    let slope = get_input(node, 1, env)?
        .as_float()
        .ok_or_else(|| OnnxError::InvalidGraph("PRelu slope must be Float".into()))?;
    let x_c = ensure_contiguous(x, backend)?;
    let s_c = ensure_contiguous(slope, backend)?;
    let xs = x_c.shape();
    let ss = s_c.shape();
    let x_buf = x_c.storage().as_slice();
    let s_buf = s_c.storage().as_slice();

    // Fast path for standard NCHW per-channel slope (`[C, 1, 1]` or `[1, C, 1, 1]` or `[C]`):
    // single allocation, single cache-friendly pass (eliminates 6 intermediate tensor allocations).
    if xs.len() == 4 {
        let (batch, channels, spatial) = (xs[0], xs[1], xs[2] * xs[3]);
        let is_channel_slope = (ss == [channels, 1, 1])
            || (ss == [1, channels, 1, 1])
            || (ss.len() == 1 && ss[0] == channels && spatial == 1);
        if is_channel_slope {
            let mut out = vec![0.0_f32; x_buf.len()];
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
            let t = Tensor::from_slice_on(xs, &out, backend)
                .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
            return Ok(vec![OnnxValue::Float(t)]);
        }
    }

    // General NumPy-broadcast PRelu fallback.
    let (x_b, s_b) = broadcast_pair(&x_c, &s_c, backend)?;
    let xb = x_b.storage().as_slice();
    let sb = s_b.storage().as_slice();
    let out: Vec<f32> = xb
        .iter()
        .zip(sb.iter())
        .map(|(&v, &s)| if v >= 0.0 { v } else { v * s })
        .collect();
    let t = Tensor::from_slice_on(x_b.shape(), &out, backend)
        .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
    Ok(vec![OnnxValue::Float(t)])
}

fn exec_clip<B>(
    node: &OwnedNode<B>,
    env: &HashMap<&str, OnnxValue<B>>,
    backend: &B,
) -> OnnxResult<Vec<OnnxValue<B>>>
where
    B: ComputeBackend,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    let x = get_input(node, 0, env)?
        .as_float()
        .ok_or_else(|| OnnxError::InvalidGraph("Clip X must be Float".into()))?;
    let min_v = if let Some(m) = get_opt_input(node, 1, env) {
        m.to_f32_vec(backend)?
            .first()
            .copied()
            .unwrap_or(f32::NEG_INFINITY)
    } else {
        node.attr_float("min").unwrap_or(f32::NEG_INFINITY)
    };
    let max_v = if let Some(m) = get_opt_input(node, 2, env) {
        m.to_f32_vec(backend)?
            .first()
            .copied()
            .unwrap_or(f32::INFINITY)
    } else {
        node.attr_float("max").unwrap_or(f32::INFINITY)
    };
    let mut vals = x
        .to_vec_on(backend)
        .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
    for v in &mut vals {
        // ONNX Clip semantics: min(max(x, min_v), max_v); never panics even if min_v > max_v or NaN.
        if *v < min_v {
            *v = min_v;
        }
        if *v > max_v {
            *v = max_v;
        }
    }
    let out = Tensor::from_slice_on(x.shape(), &vals, backend)
        .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
    Ok(vec![OnnxValue::Float(out)])
}

fn exec_binary<B>(
    node: &OwnedNode<B>,
    env: &HashMap<&str, OnnxValue<B>>,
    backend: &B,
) -> OnnxResult<Vec<OnnxValue<B>>>
where
    B: BackendOps<f32> + Default,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    let a = get_input(node, 0, env)?;
    let b = get_input(node, 1, env)?;
    match (a, b) {
        (OnnxValue::Float(ta), OnnxValue::Float(tb)) => {
            let (ba, bb) = broadcast_pair(ta, tb, backend)?;
            let out = match node.op.as_str() {
                "Add" => add(&ba, &bb, backend),
                "Sub" => sub(&ba, &bb, backend),
                "Mul" => mul(&ba, &bb, backend),
                "Div" => div(&ba, &bb, backend),
                _ => unreachable!(),
            }
            .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
            Ok(vec![OnnxValue::Float(out)])
        }
        (
            OnnxValue::Int64 {
                data: da,
                shape: sa,
            },
            OnnxValue::Int64 {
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
                            return Err(OnnxError::InvalidGraph("Int64 division by zero".into()));
                        }
                        if va == i64::MIN && vb == -1 {
                            return Err(OnnxError::InvalidGraph("Int64 division overflow".into()));
                        }
                        va / vb
                    }
                    _ => unreachable!(),
                };
                out.push(res);
            }
            Ok(vec![OnnxValue::Int64 {
                data: out,
                shape: out_shape,
            }])
        }
        _ => Err(OnnxError::InvalidGraph(format!(
            "mismatched operand types for {}",
            node.op
        ))),
    }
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

/// Cache- and register-blocked single-thread `f32` GEMM with fused per-row bias:
/// `c[m, n] = bias[m] + sum_k a[m, k] * b[k, n]`.
///
/// Uses a `4x16` register microkernel (16 SIMD vectors of 4 `f32`s — zero register spills on
/// AArch64 NEON and AVX2) over `NB = 64` column panels so `B` stays cache-resident across output
/// channels with zero heap allocations and zero threadpool wake-up stalls on small CNN layers.
fn gemm_f32_bias(
    m_dim: usize,
    k_dim: usize,
    n_dim: usize,
    a: &[f32],
    b: &[f32],
    bias: Option<&[f32]>,
    c: &mut [f32],
) {
    debug_assert_eq!(a.len(), m_dim * k_dim);
    debug_assert_eq!(b.len(), k_dim * n_dim);
    debug_assert_eq!(c.len(), m_dim * n_dim);

    const NB: usize = 64;
    const NR: usize = 16;

    let mut j_blk = 0;
    while j_blk < n_dim {
        let j_blk_end = (j_blk + NB).min(n_dim);
        let mut m = 0;
        while m + 4 <= m_dim {
            let a0 = &a[m * k_dim..(m + 1) * k_dim];
            let a1 = &a[(m + 1) * k_dim..(m + 2) * k_dim];
            let a2 = &a[(m + 2) * k_dim..(m + 3) * k_dim];
            let a3 = &a[(m + 3) * k_dim..(m + 4) * k_dim];
            let (b0, b1, b2, b3) = match bias {
                Some(bs) => (bs[m], bs[m + 1], bs[m + 2], bs[m + 3]),
                None => (0.0, 0.0, 0.0, 0.0),
            };
            let mut j = j_blk;
            while j + NR <= j_blk_end {
                let mut c0 = [b0; NR];
                let mut c1 = [b1; NR];
                let mut c2 = [b2; NR];
                let mut c3 = [b3; NR];
                for k in 0..k_dim {
                    let av0 = a0[k];
                    let av1 = a1[k];
                    let av2 = a2[k];
                    let av3 = a3[k];
                    let b_row = &b[k * n_dim + j..k * n_dim + j + NR];
                    for lane in 0..NR {
                        let bv = b_row[lane];
                        c0[lane] += av0 * bv;
                        c1[lane] += av1 * bv;
                        c2[lane] += av2 * bv;
                        c3[lane] += av3 * bv;
                    }
                }
                c[m * n_dim + j..m * n_dim + j + NR].copy_from_slice(&c0);
                c[(m + 1) * n_dim + j..(m + 1) * n_dim + j + NR].copy_from_slice(&c1);
                c[(m + 2) * n_dim + j..(m + 2) * n_dim + j + NR].copy_from_slice(&c2);
                c[(m + 3) * n_dim + j..(m + 3) * n_dim + j + NR].copy_from_slice(&c3);
                j += NR;
            }
            let rem = j_blk_end - j;
            if rem > 0 {
                let mut c0 = [b0; NR];
                let mut c1 = [b1; NR];
                let mut c2 = [b2; NR];
                let mut c3 = [b3; NR];
                for k in 0..k_dim {
                    let av0 = a0[k];
                    let av1 = a1[k];
                    let av2 = a2[k];
                    let av3 = a3[k];
                    let b_row = &b[k * n_dim + j..k * n_dim + j + rem];
                    for lane in 0..rem {
                        let bv = b_row[lane];
                        c0[lane] += av0 * bv;
                        c1[lane] += av1 * bv;
                        c2[lane] += av2 * bv;
                        c3[lane] += av3 * bv;
                    }
                }
                c[m * n_dim + j..m * n_dim + j + rem].copy_from_slice(&c0[..rem]);
                c[(m + 1) * n_dim + j..(m + 1) * n_dim + j + rem].copy_from_slice(&c1[..rem]);
                c[(m + 2) * n_dim + j..(m + 2) * n_dim + j + rem].copy_from_slice(&c2[..rem]);
                c[(m + 3) * n_dim + j..(m + 3) * n_dim + j + rem].copy_from_slice(&c3[..rem]);
            }
            m += 4;
        }
        while m < m_dim {
            let a0 = &a[m * k_dim..(m + 1) * k_dim];
            let b0 = bias.map_or(0.0, |bs| bs[m]);
            let mut j = j_blk;
            while j + NR <= j_blk_end {
                let mut c0 = [b0; NR];
                for k in 0..k_dim {
                    let av0 = a0[k];
                    let b_row = &b[k * n_dim + j..k * n_dim + j + NR];
                    for lane in 0..NR {
                        c0[lane] += av0 * b_row[lane];
                    }
                }
                c[m * n_dim + j..m * n_dim + j + NR].copy_from_slice(&c0);
                j += NR;
            }
            let rem = j_blk_end - j;
            if rem > 0 {
                let mut c0 = [b0; NR];
                for k in 0..k_dim {
                    let av0 = a0[k];
                    let b_row = &b[k * n_dim + j..k * n_dim + j + rem];
                    for lane in 0..rem {
                        c0[lane] += av0 * b_row[lane];
                    }
                }
                c[m * n_dim + j..m * n_dim + j + rem].copy_from_slice(&c0[..rem]);
            }
            m += 1;
        }
        j_blk = j_blk_end;
    }
}

#[allow(clippy::too_many_arguments)]
fn im2col_2d_nchw(
    x_n: &[f32],
    c_in: usize,
    in_h: usize,
    in_w: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    dh: usize,
    dw: usize,
    pt: usize,
    pl: usize,
    out_h: usize,
    out_w: usize,
    col: &mut [f32],
) {
    let in_hw = in_h * in_w;
    let out_hw = out_h * out_w;
    let k_hw = kh * kw;
    for ic in 0..c_in {
        let in_plane = &x_n[ic * in_hw..(ic + 1) * in_hw];
        let col_c_base = ic * k_hw * out_hw;
        for ky in 0..kh {
            let ky_d = ky * dh;
            for kx in 0..kw {
                let kx_d = kx * dw;
                let col_k_base = col_c_base + (ky * kw + kx) * out_hw;
                if sw == 1 {
                    let ow_start = pl.saturating_sub(kx_d).min(out_w);
                    let ow_end = (in_w + pl).saturating_sub(kx_d).min(out_w);
                    if ow_start >= ow_end {
                        continue;
                    }
                    let ix_start = ow_start + kx_d - pl;
                    let len = ow_end - ow_start;
                    for oh in 0..out_h {
                        let iy = (oh * sh + ky_d) as isize - pt as isize;
                        if iy >= 0 && iy < in_h as isize {
                            let in_off = iy as usize * in_w + ix_start;
                            let col_off = col_k_base + oh * out_w + ow_start;
                            col[col_off..col_off + len]
                                .copy_from_slice(&in_plane[in_off..in_off + len]);
                        }
                    }
                } else {
                    let ow_start = pl.saturating_sub(kx_d).div_ceil(sw).min(out_w);
                    let ix_limit = (in_w + pl).saturating_sub(kx_d);
                    let ow_end = if ix_limit == 0 {
                        0
                    } else {
                        ix_limit.div_ceil(sw).min(out_w)
                    };
                    if ow_start >= ow_end {
                        continue;
                    }
                    for oh in 0..out_h {
                        let iy = (oh * sh + ky_d) as isize - pt as isize;
                        if iy >= 0 && iy < in_h as isize {
                            let in_row = &in_plane[iy as usize * in_w..];
                            let col_row = &mut col[col_k_base + oh * out_w..];
                            for ow in ow_start..ow_end {
                                col_row[ow] = in_row[ow * sw + kx_d - pl];
                            }
                        }
                    }
                }
            }
        }
    }
}

fn exec_conv2d<B>(
    node: &OwnedNode<B>,
    env: &HashMap<&str, OnnxValue<B>>,
    backend: &B,
) -> OnnxResult<Vec<OnnxValue<B>>>
where
    B: BackendOps<f32> + Default,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    let x_raw = get_input(node, 0, env)?
        .as_float()
        .ok_or_else(|| OnnxError::InvalidGraph("Conv X must be Float".into()))?;
    let w_raw = get_input(node, 1, env)?
        .as_float()
        .ok_or_else(|| OnnxError::InvalidGraph("Conv W must be Float".into()))?;
    let b_raw = get_opt_input(node, 2, env)
        .map(|v| {
            v.as_float()
                .ok_or_else(|| OnnxError::InvalidGraph("Conv bias must be Float".into()))
        })
        .transpose()?;

    let x_c = ensure_contiguous(x_raw, backend)?;
    let w_c = ensure_contiguous(w_raw, backend)?;
    let b_c = b_raw.map(|b| ensure_contiguous(b, backend)).transpose()?;

    let xs = x_c.shape();
    let ws = w_c.shape();
    if xs.len() != 4 || ws.len() != 4 {
        return Err(OnnxError::InvalidGraph(format!(
            "Conv expects 4D NCHW input & weight, got {xs:?} and {ws:?}"
        )));
    }
    let (batch, c_in, in_h, in_w) = (xs[0], xs[1], xs[2], xs[3]);
    let (c_out, c_in_per_group, kh, kw) = (ws[0], ws[1], ws[2], ws[3]);
    if kh == 0 || kw == 0 {
        return Err(OnnxError::InvalidGraph(format!(
            "Conv kernel spatial dimensions must be > 0, got [{kh}, {kw}]"
        )));
    }
    let group = node.attr_int("group").unwrap_or(1).max(1) as usize;
    if c_in != c_in_per_group * group || !c_out.is_multiple_of(group) {
        return Err(OnnxError::InvalidGraph(format!(
            "Conv group mismatch: c_in={c_in}, c_out={c_out}, group={group}, w_c_in={c_in_per_group}"
        )));
    }
    let strides = node.attr_ints("strides").unwrap_or(&[1, 1]);
    let dilations = node.attr_ints("dilations").unwrap_or(&[1, 1]);
    let explicit_pads = node.attr_ints("pads").unwrap_or(&[0, 0, 0, 0]);
    let auto_pad = node.attr_str("auto_pad").unwrap_or("NOTSET");

    let sh = strides.first().copied().unwrap_or(1).max(1) as usize;
    let sw = strides.get(1).copied().unwrap_or(sh as i64).max(1) as usize;
    let dh = dilations.first().copied().unwrap_or(1).max(1) as usize;
    let dw = dilations.get(1).copied().unwrap_or(dh as i64).max(1) as usize;
    let [pt, pl, pb, pr] = compute_auto_pads(
        auto_pad,
        [in_h, in_w],
        [kh, kw],
        [sh, sw],
        [dh, dw],
        explicit_pads,
    );

    let k_eff_h = dh * (kh - 1) + 1;
    let k_eff_w = dw * (kw - 1) + 1;
    let out_h = (in_h + pt + pb)
        .checked_sub(k_eff_h)
        .ok_or_else(|| OnnxError::InvalidGraph("Conv kernel taller than padded input".into()))?
        / sh
        + 1;
    let out_w = (in_w + pl + pr)
        .checked_sub(k_eff_w)
        .ok_or_else(|| OnnxError::InvalidGraph("Conv kernel wider than padded input".into()))?
        / sw
        + 1;
    let b_slice = b_c.as_ref().map(|b| b.storage().as_slice());
    if let Some(bs) = b_slice {
        if bs.len() != c_out {
            return Err(OnnxError::InvalidGraph(format!(
                "Conv bias length {} != c_out {c_out}",
                bs.len()
            )));
        }
    }
    let in_hw = in_h * in_w;
    let out_hw = out_h * out_w;
    let k_hw = kh * kw;

    if group == 1 {
        let k_dim = c_in * k_hw;
        let x_slice = x_c.storage().as_slice();
        let w_slice = w_c.storage().as_slice();

        // Fast path 1: pointwise 1x1 convolution with unit stride and zero padding reduces
        // directly to register-blocked `W [c_out, c_in] @ X [c_in, H*W] + bias` with zero im2col.
        if kh == 1 && kw == 1 && sh == 1 && sw == 1 && pt == 0 && pb == 0 && pl == 0 && pr == 0 {
            let mut out = Tensor::zeros_on([batch, c_out, out_h, out_w], backend)
                .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
            {
                let (out_buf, _) = out
                    .storage_mut_and_layout()
                    .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
                let out_slice = out_buf
                    .as_mut_slice()
                    .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
                for n in 0..batch {
                    gemm_f32_bias(
                        c_out,
                        c_in,
                        out_hw,
                        w_slice,
                        &x_slice[n * c_in * in_hw..(n + 1) * c_in * in_hw],
                        b_slice,
                        &mut out_slice[n * c_out * out_hw..(n + 1) * c_out * out_hw],
                    );
                }
            }
            return Ok(vec![OnnxValue::Float(out)]);
        }

        // Fast path 2: im2col + register-blocked GEMM with fused bias for general 2-D
        // `group == 1` convolutions (handles asymmetric pads, strides, and dilations directly).
        const MAX_IM2COL_ELEMS: usize = 32_000_000;
        if k_dim
            .checked_mul(out_hw)
            .is_some_and(|n| n > 0 && n <= MAX_IM2COL_ELEMS)
        {
            let mut col = vec![0.0_f32; k_dim * out_hw];
            let mut out = Tensor::zeros_on([batch, c_out, out_h, out_w], backend)
                .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
            {
                let (out_buf, _) = out
                    .storage_mut_and_layout()
                    .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
                let out_slice = out_buf
                    .as_mut_slice()
                    .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
                for n in 0..batch {
                    if n > 0 {
                        col.fill(0.0);
                    }
                    im2col_2d_nchw(
                        &x_slice[n * c_in * in_hw..(n + 1) * c_in * in_hw],
                        c_in,
                        in_h,
                        in_w,
                        kh,
                        kw,
                        sh,
                        sw,
                        dh,
                        dw,
                        pt,
                        pl,
                        out_h,
                        out_w,
                        &mut col,
                    );
                    gemm_f32_bias(
                        c_out,
                        k_dim,
                        out_hw,
                        w_slice,
                        &col,
                        b_slice,
                        &mut out_slice[n * c_out * out_hw..(n + 1) * c_out * out_hw],
                    );
                }
            }
            return Ok(vec![OnnxValue::Float(out)]);
        }

        // Large-activation fallback: zero-im2col direct convolution via `BackendOps::convolution_forward`.
        let (x_eff, conv_pad) = if pt != pb || pl != pr {
            let padded = pad(&x_c, &[(0, 0), (0, 0), (pt, pb), (pl, pr)], 0.0)
                .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
            (padded, [0usize, 0usize])
        } else {
            (x_c, [pt, pl])
        };

        let mut out = Tensor::zeros_on([batch, c_out, out_h, out_w], backend)
            .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
        {
            let (out_buf, out_layout) = out
                .storage_mut_and_layout()
                .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
            backend
                .convolution_forward::<4, 2>(
                    ConvolutionForward {
                        input: x_eff.storage(),
                        input_layout: x_eff.layout(),
                        weight: w_c.storage(),
                        weight_layout: w_c.layout(),
                        bias: b_c.as_ref().map(Tensor::storage),
                        output: out_buf,
                        output_layout: out_layout,
                    },
                    [sh, sw],
                    conv_pad,
                    [dh, dw],
                )
                .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
        }
        return Ok(vec![OnnxValue::Float(out)]);
    }

    // Fused allocation-free depthwise & grouped 2-D convolution (handles arbitrary asymmetric pads
    // directly without per-group slicing, padding copies, or `cat` concatenation).
    let x_slice = x_c.storage().as_slice();
    let w_slice = w_c.storage().as_slice();
    let c_out_g = c_out / group;
    let mut dst = vec![0.0_f32; batch * c_out * out_hw];

    if c_in_per_group == 1 {
        // Fast depthwise (and depthwise-multiplier) kernel with zero-check interior loop.
        let interior_y_start = pt.div_ceil(sh).min(out_h);
        let interior_y_end = if in_h + pt >= k_eff_h {
            (((in_h + pt - k_eff_h) / sh) + 1).min(out_h)
        } else {
            0
        };
        let interior_x_start = pl.div_ceil(sw).min(out_w);
        let interior_x_end = if in_w + pl >= k_eff_w {
            (((in_w + pl - k_eff_w) / sw) + 1).min(out_w)
        } else {
            0
        };
        for n in 0..batch {
            for oc in 0..c_out {
                let ic = oc / c_out_g;
                let in_plane = &x_slice[(n * c_in + ic) * in_hw..(n * c_in + ic + 1) * in_hw];
                let w_kern = &w_slice[oc * k_hw..(oc + 1) * k_hw];
                let out_plane = &mut dst[(n * c_out + oc) * out_hw..(n * c_out + oc + 1) * out_hw];
                let bias_v = b_slice.map_or(0.0_f32, |bs| bs[oc]);

                for oh in 0..out_h {
                    let row_out = &mut out_plane[oh * out_w..(oh + 1) * out_w];
                    let y_is_interior = oh >= interior_y_start && oh < interior_y_end;
                    if y_is_interior && interior_x_start < interior_x_end {
                        // Left border
                        for (ow, slot) in row_out[..interior_x_start].iter_mut().enumerate() {
                            let mut acc = bias_v;
                            for ky in 0..kh {
                                let iy = (oh * sh + ky * dh) - pt;
                                let in_row = iy * in_w;
                                let k_row = ky * kw;
                                for kx in 0..kw {
                                    let ix = (ow * sw + kx * dw) as isize - pl as isize;
                                    if ix >= 0 && ix < in_w as isize {
                                        acc += in_plane[in_row + ix as usize] * w_kern[k_row + kx];
                                    }
                                }
                            }
                            *slot = acc;
                        }
                        // Interior: zero bounds checks, vectorizable
                        if sw == 1 {
                            let interior_dst = &mut row_out[interior_x_start..interior_x_end];
                            interior_dst.fill(bias_v);
                            let interior_len = interior_dst.len();
                            for ky in 0..kh {
                                let iy = (oh * sh + ky * dh) - pt;
                                let in_row = iy * in_w;
                                let k_row = ky * kw;
                                for kx in 0..kw {
                                    let w = w_kern[k_row + kx];
                                    let ix_start = interior_x_start + kx * dw - pl;
                                    let src = &in_plane
                                        [in_row + ix_start..in_row + ix_start + interior_len];
                                    for (dst, &v) in interior_dst.iter_mut().zip(src.iter()) {
                                        *dst += v * w;
                                    }
                                }
                            }
                        } else {
                            for (ow, slot) in row_out
                                .iter_mut()
                                .enumerate()
                                .take(interior_x_end)
                                .skip(interior_x_start)
                            {
                                let mut acc = bias_v;
                                let ix0 = ow * sw - pl;
                                for ky in 0..kh {
                                    let iy = (oh * sh + ky * dh) - pt;
                                    let in_row = iy * in_w + ix0;
                                    let k_row = ky * kw;
                                    for kx in 0..kw {
                                        acc += in_plane[in_row + kx * dw] * w_kern[k_row + kx];
                                    }
                                }
                                *slot = acc;
                            }
                        }
                        // Right border
                        for (ow, slot) in row_out
                            .iter_mut()
                            .enumerate()
                            .take(out_w)
                            .skip(interior_x_end)
                        {
                            let mut acc = bias_v;
                            for ky in 0..kh {
                                let iy = (oh * sh + ky * dh) - pt;
                                let in_row = iy * in_w;
                                let k_row = ky * kw;
                                for kx in 0..kw {
                                    let ix = (ow * sw + kx * dw) as isize - pl as isize;
                                    if ix >= 0 && ix < in_w as isize {
                                        acc += in_plane[in_row + ix as usize] * w_kern[k_row + kx];
                                    }
                                }
                            }
                            *slot = acc;
                        }
                    } else {
                        for (ow, slot) in row_out.iter_mut().enumerate() {
                            let mut acc = bias_v;
                            for ky in 0..kh {
                                let iy = (oh * sh + ky * dh) as isize - pt as isize;
                                if iy < 0 || iy >= in_h as isize {
                                    continue;
                                }
                                let in_row = iy as usize * in_w;
                                let k_row = ky * kw;
                                for kx in 0..kw {
                                    let ix = (ow * sw + kx * dw) as isize - pl as isize;
                                    if ix >= 0 && ix < in_w as isize {
                                        acc += in_plane[in_row + ix as usize] * w_kern[k_row + kx];
                                    }
                                }
                            }
                            *slot = acc;
                        }
                    }
                }
            }
        }
    } else {
        // General grouped 2-D convolution (`group > 1`, `c_in_per_group > 1`).
        for n in 0..batch {
            for g in 0..group {
                let ic_base = g * c_in_per_group;
                let oc_base = g * c_out_g;
                for oc_local in 0..c_out_g {
                    let oc = oc_base + oc_local;
                    let bias_v = b_slice.map_or(0.0_f32, |bs| bs[oc]);
                    let out_plane =
                        &mut dst[(n * c_out + oc) * out_hw..(n * c_out + oc + 1) * out_hw];
                    for oh in 0..out_h {
                        for ow in 0..out_w {
                            let mut acc = bias_v;
                            for ic_local in 0..c_in_per_group {
                                let ic = ic_base + ic_local;
                                let in_plane =
                                    &x_slice[(n * c_in + ic) * in_hw..(n * c_in + ic + 1) * in_hw];
                                let w_base = (oc * c_in_per_group + ic_local) * k_hw;
                                for ky in 0..kh {
                                    let iy = (oh * sh + ky * dh) as isize - pt as isize;
                                    if iy < 0 || iy >= in_h as isize {
                                        continue;
                                    }
                                    let in_row = iy as usize * in_w;
                                    let k_row = w_base + ky * kw;
                                    for kx in 0..kw {
                                        let ix = (ow * sw + kx * dw) as isize - pl as isize;
                                        if ix >= 0 && ix < in_w as isize {
                                            acc += in_plane[in_row + ix as usize]
                                                * w_slice[k_row + kx];
                                        }
                                    }
                                }
                            }
                            out_plane[oh * out_w + ow] = acc;
                        }
                    }
                }
            }
        }
    }

    let out = Tensor::from_slice_on([batch, c_out, out_h, out_w], &dst, backend)
        .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
    Ok(vec![OnnxValue::Float(out)])
}

fn exec_max_pool2d<B>(
    node: &OwnedNode<B>,
    env: &HashMap<&str, OnnxValue<B>>,
    backend: &B,
) -> OnnxResult<Vec<OnnxValue<B>>>
where
    B: BackendOps<f32> + Default,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    let x_raw = get_input(node, 0, env)?
        .as_float()
        .ok_or_else(|| OnnxError::InvalidGraph("MaxPool X must be Float".into()))?;
    let x_c = ensure_contiguous(x_raw, backend)?;
    let xs = x_c.shape();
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
        // ONNX/PyTorch ceil_mode: drop trailing windows starting strictly inside bottom/right padding.
        while out_h > 1 && (out_h - 1) * sh >= in_h + pt {
            out_h -= 1;
        }
        while out_w > 1 && (out_w - 1) * sw >= in_w + pl {
            out_w -= 1;
        }
    }

    // Direct allocation-free 2-D MaxPool over contiguous NCHW storage (handles asymmetric padding,
    // ceil_mode, arbitrary rectangular kernels/strides/dilations without intermediate pad tensors
    // or threadpool dispatch overhead).
    let src = x_c.storage().as_slice();
    let in_hw = in_h * in_w;
    let out_hw = out_h * out_w;
    let mut dst = vec![f32::NEG_INFINITY; batch * channels * out_hw];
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

    if kh == 2 && kw == 2 && sh == 2 && sw == 2 && dh == 1 && dw == 1 && pt == 0 && pl == 0 {
        for nc in 0..batch * channels {
            let in_plane = &src[nc * in_hw..(nc + 1) * in_hw];
            let out_plane = &mut dst[nc * out_hw..(nc + 1) * out_hw];
            for oh in 0..interior_y_end {
                let r0 = &in_plane[(oh * 2) * in_w..];
                let r1 = &in_plane[(oh * 2 + 1) * in_w..];
                let row_out = &mut out_plane[oh * out_w..(oh + 1) * out_w];
                for (ow, slot) in row_out.iter_mut().enumerate().take(interior_x_end) {
                    let ix = ow * 2;
                    let a = r0[ix].max(r0[ix + 1]);
                    let b = r1[ix].max(r1[ix + 1]);
                    *slot = a.max(b);
                }
                for (ow, slot) in row_out.iter_mut().enumerate().skip(interior_x_end) {
                    let ix = ow * 2;
                    let mut best = f32::NEG_INFINITY;
                    if ix < in_w {
                        best = best.max(r0[ix]).max(r1[ix]);
                    }
                    if ix + 1 < in_w {
                        best = best.max(r0[ix + 1]).max(r1[ix + 1]);
                    }
                    *slot = best;
                }
            }
            for oh in interior_y_end..out_h {
                let row_out = &mut out_plane[oh * out_w..(oh + 1) * out_w];
                let iy0 = oh * 2;
                let iy1 = iy0 + 1;
                for (ow, slot) in row_out.iter_mut().enumerate() {
                    let ix = ow * 2;
                    let mut best = f32::NEG_INFINITY;
                    if iy0 < in_h {
                        let r0 = &in_plane[iy0 * in_w..];
                        if ix < in_w {
                            best = best.max(r0[ix]);
                        }
                        if ix + 1 < in_w {
                            best = best.max(r0[ix + 1]);
                        }
                    }
                    if iy1 < in_h {
                        let r1 = &in_plane[iy1 * in_w..];
                        if ix < in_w {
                            best = best.max(r1[ix]);
                        }
                        if ix + 1 < in_w {
                            best = best.max(r1[ix + 1]);
                        }
                    }
                    *slot = best;
                }
            }
        }
    } else {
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
    let out = Tensor::from_slice_on([batch, channels, out_h, out_w], &dst, backend)
        .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
    Ok(vec![OnnxValue::Float(out)])
}

fn exec_avg_pool2d<B>(
    node: &OwnedNode<B>,
    env: &HashMap<&str, OnnxValue<B>>,
    backend: &B,
) -> OnnxResult<Vec<OnnxValue<B>>>
where
    B: BackendOps<f32> + Default,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    let x_raw = get_input(node, 0, env)?
        .as_float()
        .ok_or_else(|| OnnxError::InvalidGraph("AveragePool X must be Float".into()))?;
    let x_c = ensure_contiguous(x_raw, backend)?;
    let xs = x_c.shape();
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

    let src = x_c
        .to_vec_on(backend)
        .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
    let mut dst = vec![0.0_f32; batch * channels * out_h * out_w];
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
    let out = Tensor::from_slice_on([batch, channels, out_h, out_w], &dst, backend)
        .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
    Ok(vec![OnnxValue::Float(out)])
}

fn exec_global_avg_pool2d<B>(
    node: &OwnedNode<B>,
    env: &HashMap<&str, OnnxValue<B>>,
    backend: &B,
) -> OnnxResult<Vec<OnnxValue<B>>>
where
    B: ComputeBackend,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    let x = get_input(node, 0, env)?
        .as_float()
        .ok_or_else(|| OnnxError::InvalidGraph("GlobalAveragePool X must be Float".into()))?;
    let xs = x.shape();
    if xs.len() != 4 {
        return Err(OnnxError::InvalidGraph(
            "GlobalAveragePool expects 4D NCHW input".into(),
        ));
    }
    let (batch, channels, h, w) = (xs[0], xs[1], xs[2], xs[3]);
    let src = x
        .to_vec_on(backend)
        .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
    let area = (h * w).max(1) as f32;
    let mut dst = vec![0.0_f32; batch * channels];
    for (nc, slot) in dst.iter_mut().enumerate() {
        let base = nc * h * w;
        let sum: f32 = src[base..base + h * w].iter().copied().sum();
        *slot = sum / area;
    }
    let out = Tensor::from_slice_on([batch, channels, 1, 1], &dst, backend)
        .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
    Ok(vec![OnnxValue::Float(out)])
}

fn exec_batch_norm<B>(
    node: &OwnedNode<B>,
    env: &HashMap<&str, OnnxValue<B>>,
    backend: &B,
) -> OnnxResult<Vec<OnnxValue<B>>>
where
    B: ComputeBackend,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    let x = get_input(node, 0, env)?
        .as_float()
        .ok_or_else(|| OnnxError::InvalidGraph("BatchNormalization X must be Float".into()))?;
    let scale = get_input(node, 1, env)?.to_f32_vec(backend)?;
    let bias = get_input(node, 2, env)?.to_f32_vec(backend)?;
    let mean = get_input(node, 3, env)?.to_f32_vec(backend)?;
    let var = get_input(node, 4, env)?.to_f32_vec(backend)?;
    let eps = node.attr_float("epsilon").unwrap_or(1e-5);
    let xs = x.shape();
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
    let mut vals = x
        .to_vec_on(backend)
        .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
    for n in 0..batch {
        for c in 0..channels {
            let denom = (var[c] + eps).max(0.0).sqrt();
            let inv_std = if denom > 0.0 { scale[c] / denom } else { 0.0 };
            let offset = bias[c] - mean[c] * inv_std;
            let base = (n * channels + c) * spatial;
            for v in &mut vals[base..base + spatial] {
                *v = *v * inv_std + offset;
            }
        }
    }
    let out = Tensor::from_slice_on(xs, &vals, backend)
        .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
    Ok(vec![OnnxValue::Float(out)])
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

fn exec_reshape<B>(
    node: &OwnedNode<B>,
    env: &HashMap<&str, OnnxValue<B>>,
    backend: &B,
) -> OnnxResult<Vec<OnnxValue<B>>>
where
    B: ComputeBackend,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    let x = get_input(node, 0, env)?;
    let shape_spec = get_input(node, 1, env)?.to_i64_vec(backend)?;
    let allowzero = node.attr_int("allowzero").unwrap_or(0) != 0;
    let new_shape = resolve_reshape_dims(x.shape(), &shape_spec, allowzero)?;
    match x {
        OnnxValue::Float(t) => {
            let c = ensure_contiguous(t, backend)?;
            let target = if new_shape.is_empty() {
                vec![1]
            } else {
                new_shape
            };
            Ok(vec![OnnxValue::Float(c.reshape(target))])
        }
        OnnxValue::Int64 { data, .. } => Ok(vec![OnnxValue::Int64 {
            data: data.clone(),
            shape: new_shape,
        }]),
        OnnxValue::Float64 { data, .. } => Ok(vec![OnnxValue::Float64 {
            data: data.clone(),
            shape: new_shape,
        }]),
    }
}

fn exec_transpose<B>(
    node: &OwnedNode<B>,
    env: &HashMap<&str, OnnxValue<B>>,
    backend: &B,
) -> OnnxResult<Vec<OnnxValue<B>>>
where
    B: ComputeBackend,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    let x = get_input(node, 0, env)?;
    let rank = x.shape().len();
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
    match x {
        OnnxValue::Float(t) => {
            let p = t.permute(&perm);
            let c = ensure_contiguous(&p, backend)?;
            Ok(vec![OnnxValue::Float(c)])
        }
        OnnxValue::Int64 { data, shape } => {
            let out_shape: Vec<usize> = perm.iter().map(|&a| shape[a]).collect();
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
            Ok(vec![OnnxValue::Int64 {
                data: out,
                shape: out_shape,
            }])
        }
        OnnxValue::Float64 { .. } => Err(OnnxError::InvalidGraph(
            "Transpose on Float64 not implemented".into(),
        )),
    }
}

fn exec_concat<B>(
    node: &OwnedNode<B>,
    env: &HashMap<&str, OnnxValue<B>>,
    backend: &B,
) -> OnnxResult<Vec<OnnxValue<B>>>
where
    B: ComputeBackend + Default,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    if node.inputs.is_empty() {
        return Err(OnnxError::InvalidGraph("Concat has zero inputs".into()));
    }
    let first = get_input(node, 0, env)?;
    let axis_raw = node
        .attr_int("axis")
        .ok_or_else(|| OnnxError::InvalidGraph("Concat missing axis".into()))?;
    let axis = normalize_axis(axis_raw, first.shape().len())?;
    match first {
        OnnxValue::Float(_) => {
            let mut tensors = Vec::with_capacity(node.inputs.len());
            for i in 0..node.inputs.len() {
                let t = get_input(node, i, env)?
                    .as_float()
                    .ok_or_else(|| OnnxError::InvalidGraph("Concat mixed types".into()))?;
                tensors.push(ensure_contiguous(t, backend)?);
            }
            let refs: Vec<&Tensor<f32, B>> = tensors.iter().collect();
            let out = cat(&refs, axis).map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
            Ok(vec![OnnxValue::Float(out)])
        }
        OnnxValue::Int64 { .. } => {
            let mut vals = Vec::with_capacity(node.inputs.len());
            let mut out_shape = first.shape().to_vec();
            out_shape[axis] = 0;
            for i in 0..node.inputs.len() {
                let OnnxValue::Int64 { data, shape } = get_input(node, i, env)? else {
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
            Ok(vec![OnnxValue::Int64 {
                data: out,
                shape: out_shape,
            }])
        }
        OnnxValue::Float64 { .. } => Err(OnnxError::InvalidGraph(
            "Concat on Float64 not implemented".into(),
        )),
    }
}

fn exec_pad<B>(
    node: &OwnedNode<B>,
    env: &HashMap<&str, OnnxValue<B>>,
    backend: &B,
) -> OnnxResult<Vec<OnnxValue<B>>>
where
    B: ComputeBackend + Default,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    let x = get_input(node, 0, env)?
        .as_float()
        .ok_or_else(|| OnnxError::InvalidGraph("Pad X must be Float".into()))?;
    let x_c = ensure_contiguous(x, backend)?;
    let rank = x_c.ndim();
    let pads_raw = if node.inputs.len() >= 2 {
        get_input(node, 1, env)?.to_i64_vec(backend)?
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
    let fill = if let Some(cv) = get_opt_input(node, 2, env) {
        cv.to_f32_vec(backend)?.first().copied().unwrap_or(0.0)
    } else {
        node.attr_float("value").unwrap_or(0.0)
    };
    let mut pairs = Vec::with_capacity(rank);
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
        pairs.push((before, after));
    }
    // Fast 4-D NCHW constant-pad using bulk `copy_from_slice` instead of per-element N-D indexing.
    if rank == 4 {
        let xs = x_c.shape();
        let (n, c, h, w) = (xs[0], xs[1], xs[2], xs[3]);
        let (pn0, pn1) = pairs[0];
        let (pc0, pc1) = pairs[1];
        let (ph0, ph1) = pairs[2];
        let (pw0, pw1) = pairs[3];
        let on = n
            .checked_add(pn0)
            .and_then(|v| v.checked_add(pn1))
            .ok_or_else(|| OnnxError::InvalidGraph("Pad output batch overflow".into()))?;
        let oc = c
            .checked_add(pc0)
            .and_then(|v| v.checked_add(pc1))
            .ok_or_else(|| OnnxError::InvalidGraph("Pad output channel overflow".into()))?;
        let oh = h
            .checked_add(ph0)
            .and_then(|v| v.checked_add(ph1))
            .ok_or_else(|| OnnxError::InvalidGraph("Pad output height overflow".into()))?;
        let ow = w
            .checked_add(pw0)
            .and_then(|v| v.checked_add(pw1))
            .ok_or_else(|| OnnxError::InvalidGraph("Pad output width overflow".into()))?;
        let total = on
            .checked_mul(oc)
            .and_then(|v| v.checked_mul(oh))
            .and_then(|v| v.checked_mul(ow))
            .ok_or_else(|| OnnxError::InvalidGraph("Pad output element count overflow".into()))?;
        let src = x_c.storage().as_slice();
        let mut dst = vec![fill; total];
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
        let out = Tensor::from_slice_on([on, oc, oh, ow], &dst, backend)
            .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
        return Ok(vec![OnnxValue::Float(out)]);
    }

    let out = pad(&x_c, &pairs, fill).map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
    Ok(vec![OnnxValue::Float(out)])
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

fn exec_slice<B>(
    node: &OwnedNode<B>,
    env: &HashMap<&str, OnnxValue<B>>,
    backend: &B,
) -> OnnxResult<Vec<OnnxValue<B>>>
where
    B: ComputeBackend,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    let x = get_input(node, 0, env)?;
    let shape = x.shape();
    let rank = shape.len();

    let (starts, ends, axes, steps) = if node.inputs.len() >= 3 {
        let starts = get_input(node, 1, env)?.to_i64_vec(backend)?;
        let ends = get_input(node, 2, env)?.to_i64_vec(backend)?;
        let axes = if let Some(a) = get_opt_input(node, 3, env) {
            a.to_i64_vec(backend)?
        } else {
            (0..starts.len() as i64).collect()
        };
        let steps = if let Some(s) = get_opt_input(node, 4, env) {
            s.to_i64_vec(backend)?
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

    // Fast path for non-empty unit-step float tensor slices via Coeus `Tensor::slice`.
    if let OnnxValue::Float(t) = x {
        if per_axis.iter().all(|&(s, e, st)| st == 1 && e > s) {
            let ranges: Vec<(usize, usize)> = per_axis
                .iter()
                .map(|&(s, e, _)| (s as usize, e as usize))
                .collect();
            let sliced = t.slice(&ranges);
            let c = ensure_contiguous(&sliced, backend)?;
            return Ok(vec![OnnxValue::Float(c)]);
        }
    }

    let out_shape: Vec<usize> = per_axis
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

    match x {
        OnnxValue::Float(t) => {
            let src = t
                .to_vec_on(backend)
                .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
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
                dst.push(src[src_idx]);
            }
            let out = Tensor::from_slice_on(out_shape, &dst, backend)
                .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
            Ok(vec![OnnxValue::Float(out)])
        }
        OnnxValue::Int64 { data, .. } => {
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
            Ok(vec![OnnxValue::Int64 {
                data: dst,
                shape: out_shape,
            }])
        }
        OnnxValue::Float64 { .. } => Err(OnnxError::InvalidGraph(
            "Slice on Float64 not implemented".into(),
        )),
    }
}

fn exec_resize<B>(
    node: &OwnedNode<B>,
    env: &HashMap<&str, OnnxValue<B>>,
    backend: &B,
) -> OnnxResult<Vec<OnnxValue<B>>>
where
    B: ComputeBackend + Backend + Default,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    let x = get_input(node, 0, env)?
        .as_float()
        .ok_or_else(|| OnnxError::InvalidGraph("Resize X must be Float".into()))?;
    let x_c = ensure_contiguous(x, backend)?;
    let xs = x_c.shape();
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
    let (out_h, out_w, scale_h, scale_w) = if let Some(sizes_val) = get_opt_input(node, 3, env) {
        let sizes = sizes_val.to_i64_vec(backend)?;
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
    } else if let Some(scales_val) = get_opt_input(node, 2, env) {
        let scales = scales_val.to_f32_vec(backend)?;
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
        let src = x_c.storage().as_slice();
        let in_hw = in_h * in_w;
        let out_hw = out_h * out_w;
        let mut dst = vec![0.0_f32; batch * channels * out_hw];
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
        let out = Tensor::from_slice_on([batch, channels, out_h, out_w], &dst, backend)
            .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
        return Ok(vec![OnnxValue::Float(out)]);
    }

    let out =
        resize_2d(&x_c, out_h, out_w, mode).map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
    Ok(vec![OnnxValue::Float(out)])
}

fn exec_flatten<B>(
    node: &OwnedNode<B>,
    env: &HashMap<&str, OnnxValue<B>>,
    backend: &B,
) -> OnnxResult<Vec<OnnxValue<B>>>
where
    B: ComputeBackend,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    let x = get_input(node, 0, env)?
        .as_float()
        .ok_or_else(|| OnnxError::InvalidGraph("Flatten expects Float".into()))?;
    let c = ensure_contiguous(x, backend)?;
    let shape = c.shape();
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
    Ok(vec![OnnxValue::Float(c.reshape([d0, d1]))])
}

fn exec_squeeze<B>(
    node: &OwnedNode<B>,
    env: &HashMap<&str, OnnxValue<B>>,
    backend: &B,
) -> OnnxResult<Vec<OnnxValue<B>>>
where
    B: ComputeBackend,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    let x = get_input(node, 0, env)?;
    let shape = x.shape();
    let axes_opt = if let Some(a) = get_opt_input(node, 1, env) {
        Some(a.to_i64_vec(backend)?)
    } else {
        node.attr_ints("axes").map(<[i64]>::to_vec)
    };
    let new_shape: Vec<usize> = if let Some(axes) = axes_opt {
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
    match x {
        OnnxValue::Float(t) => {
            let c = ensure_contiguous(t, backend)?;
            let target = if new_shape.is_empty() {
                vec![1]
            } else {
                new_shape
            };
            Ok(vec![OnnxValue::Float(c.reshape(target))])
        }
        OnnxValue::Int64 { data, .. } => Ok(vec![OnnxValue::Int64 {
            data: data.clone(),
            shape: new_shape,
        }]),
        OnnxValue::Float64 { data, .. } => Ok(vec![OnnxValue::Float64 {
            data: data.clone(),
            shape: new_shape,
        }]),
    }
}

fn exec_unsqueeze<B>(
    node: &OwnedNode<B>,
    env: &HashMap<&str, OnnxValue<B>>,
    backend: &B,
) -> OnnxResult<Vec<OnnxValue<B>>>
where
    B: ComputeBackend,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    let x = get_input(node, 0, env)?;
    let axes = if let Some(a) = get_opt_input(node, 1, env) {
        a.to_i64_vec(backend)?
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
    let mut new_shape = x.shape().to_vec();
    for ax in norm_axes {
        new_shape.insert(ax, 1);
    }
    match x {
        OnnxValue::Float(t) => {
            let c = ensure_contiguous(t, backend)?;
            Ok(vec![OnnxValue::Float(c.reshape(new_shape))])
        }
        OnnxValue::Int64 { data, .. } => Ok(vec![OnnxValue::Int64 {
            data: data.clone(),
            shape: new_shape,
        }]),
        OnnxValue::Float64 { data, .. } => Ok(vec![OnnxValue::Float64 {
            data: data.clone(),
            shape: new_shape,
        }]),
    }
}

fn exec_matmul<B>(
    node: &OwnedNode<B>,
    env: &HashMap<&str, OnnxValue<B>>,
    backend: &B,
) -> OnnxResult<Vec<OnnxValue<B>>>
where
    B: BackendOps<f32> + Default,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    let a = get_input(node, 0, env)?
        .as_float()
        .ok_or_else(|| OnnxError::InvalidGraph("MatMul A must be Float".into()))?;
    let b = get_input(node, 1, env)?
        .as_float()
        .ok_or_else(|| OnnxError::InvalidGraph("MatMul B must be Float".into()))?;
    let out = matmul(a, b, backend).map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
    Ok(vec![OnnxValue::Float(out)])
}

fn exec_gemm<B>(
    node: &OwnedNode<B>,
    env: &HashMap<&str, OnnxValue<B>>,
    backend: &B,
) -> OnnxResult<Vec<OnnxValue<B>>>
where
    B: BackendOps<f32> + Default,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    let a_raw = get_input(node, 0, env)?
        .as_float()
        .ok_or_else(|| OnnxError::InvalidGraph("Gemm A must be Float".into()))?;
    let b_raw = get_input(node, 1, env)?
        .as_float()
        .ok_or_else(|| OnnxError::InvalidGraph("Gemm B must be Float".into()))?;
    let trans_a = node.attr_int("transA").unwrap_or(0) != 0;
    let trans_b = node.attr_int("transB").unwrap_or(0) != 0;
    let alpha = node.attr_float("alpha").unwrap_or(1.0);
    let beta = node.attr_float("beta").unwrap_or(1.0);

    let a = if trans_a {
        ensure_contiguous(&a_raw.t(), backend)?
    } else {
        ensure_contiguous(a_raw, backend)?
    };
    let b = if trans_b {
        ensure_contiguous(&b_raw.t(), backend)?
    } else {
        ensure_contiguous(b_raw, backend)?
    };
    let mut prod = matmul(&a, &b, backend).map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
    if (alpha - 1.0).abs() > 1e-12 {
        let sc = Tensor::from_slice_on([1], &[alpha], backend)
            .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
        let (p, s) = broadcast_pair(&prod, &sc, backend)?;
        prod = mul(&p, &s, backend).map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
    }
    if let Some(c_val) = get_opt_input(node, 2, env) {
        let c = c_val
            .as_float()
            .ok_or_else(|| OnnxError::InvalidGraph("Gemm C must be Float".into()))?;
        let c_scaled = if (beta - 1.0).abs() > 1e-12 {
            let sc = Tensor::from_slice_on([1], &[beta], backend)
                .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
            let (cv, s) = broadcast_pair(c, &sc, backend)?;
            mul(&cv, &s, backend).map_err(|e| OnnxError::Backend(format!("{e:?}")))?
        } else {
            c.clone()
        };
        let (p, cv) = broadcast_pair(&prod, &c_scaled, backend)?;
        prod = add(&p, &cv, backend).map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
    }
    Ok(vec![OnnxValue::Float(prod)])
}

fn exec_softmax<B>(
    node: &OwnedNode<B>,
    env: &HashMap<&str, OnnxValue<B>>,
    backend: &B,
) -> OnnxResult<Vec<OnnxValue<B>>>
where
    B: ComputeBackend,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    let x = get_input(node, 0, env)?
        .as_float()
        .ok_or_else(|| OnnxError::InvalidGraph("Softmax X must be Float".into()))?;
    let shape = x.shape();
    let axis = normalize_axis(node.attr_int("axis").unwrap_or(-1), shape.len())?;
    let outer: usize = shape[..axis].iter().product();
    let dim = shape[axis];
    let inner: usize = shape[axis + 1..].iter().product();
    let src = x
        .to_vec_on(backend)
        .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
    let mut dst = vec![0.0_f32; src.len()];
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
    let out = Tensor::from_slice_on(shape, &dst, backend)
        .map_err(|e| OnnxError::Backend(format!("{e:?}")))?;
    Ok(vec![OnnxValue::Float(out)])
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

    fn pb_tensor_f32(name: &str, dims: &[u64], vals: &[f32]) -> Vec<u8> {
        let mut t = Vec::new();
        for &d in dims {
            t.extend(pb_varint(1, d));
        }
        t.extend(pb_varint(2, 1)); // FLOAT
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
        t.extend(pb_varint(2, 7)); // INT64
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

    #[test]
    fn executes_conv_grouped_prelu_maxpool_resize_pad_slice_concat_reshape_transpose() {
        // Depthwise Conv2d (group=2, asymmetric pad) -> PRelu (rank-3 slope [2,1,1])
        // -> MaxPool (2x2) -> Resize (nearest 2x) -> Pad -> Slice -> Transpose -> Reshape
        let dw_w = pb_tensor_f32("dw_w", &[2, 1, 1, 1], &[2.0, -1.0]);
        let dw_b = pb_tensor_f32("dw_b", &[2], &[0.5, -0.5]);
        let slope = pb_tensor_f32("slope", &[2, 1, 1], &[0.25, 0.5]);
        let scales = pb_tensor_f32("scales", &[4], &[1.0, 1.0, 2.0, 2.0]);
        let pads = pb_tensor_i64("pads", &[8], &[0, 0, 0, 0, 0, 0, 1, 1]);
        let starts = pb_tensor_i64("starts", &[2], &[0, 0]);
        let ends = pb_tensor_i64("ends", &[2], &[4, 4]);
        let axes = pb_tensor_i64("axes", &[2], &[2, 3]);
        let out_shape = pb_tensor_i64("out_shape", &[2], &[1, -1]);

        let n_conv = pb_node(
            "Conv",
            &["x", "dw_w", "dw_b"],
            &["c1"],
            &[
                pb_attr_int("group", 2),
                pb_attr_ints("strides", &[1, 1]),
                pb_attr_ints("pads", &[0, 0, 0, 0]),
            ],
        );
        let n_prelu = pb_node("PRelu", &["c1", "slope"], &["p1"], &[]);
        let n_pool = pb_node(
            "MaxPool",
            &["p1"],
            &["m1"],
            &[
                pb_attr_ints("kernel_shape", &[2, 2]),
                pb_attr_ints("strides", &[2, 2]),
                pb_attr_ints("pads", &[0, 0, 0, 0]),
            ],
        );
        let n_resize = pb_node(
            "Resize",
            &["m1", "", "scales"],
            &["r1"],
            &[pb_attr_str("mode", "nearest")],
        );
        let n_pad = pb_node(
            "Pad",
            &["r1", "pads"],
            &["pd1"],
            &[pb_attr_str("mode", "constant")],
        );
        let n_slice = pb_node("Slice", &["pd1", "starts", "ends", "axes"], &["s1"], &[]);
        let n_trans = pb_node(
            "Transpose",
            &["s1"],
            &["t1"],
            &[pb_attr_ints("perm", &[0, 2, 3, 1])],
        );
        let n_reshape = pb_node("Reshape", &["t1", "out_shape"], &["y"], &[]);

        let mut graph = Vec::new();
        for n in [
            &n_conv, &n_prelu, &n_pool, &n_resize, &n_pad, &n_slice, &n_trans, &n_reshape,
        ] {
            graph.extend(pb_bytes(1, n));
        }
        graph.extend(pb_bytes(2, b"test_cnn"));
        for init in [
            &dw_w, &dw_b, &slope, &scales, &pads, &starts, &ends, &axes, &out_shape,
        ] {
            graph.extend(pb_bytes(5, init));
        }
        graph.extend(pb_bytes(11, &pb_value_info("x")));
        graph.extend(pb_bytes(12, &pb_value_info("y")));

        let mut model_bytes = pb_varint(1, 8);
        model_bytes.extend(pb_bytes(7, &graph));

        let backend = SequentialBackend::new();
        let model = OnnxModel::<SequentialBackend>::from_bytes_with_limits(
            &model_bytes,
            ParseLimits::default(),
            &backend,
        )
        .unwrap();
        // Input [1, 2, 4, 4]: channel 0 = +1.0, channel 1 = +2.0
        let mut x_data = vec![1.0_f32; 16];
        x_data.extend(vec![2.0_f32; 16]);
        let x = Tensor::from_slice_on([1, 2, 4, 4], &x_data, &backend).unwrap();
        let outs = model.run(&[("x", OnnxValue::Float(x))], &backend).unwrap();
        assert_eq!(outs.len(), 1);
        assert_eq!(outs[0].0, "y");
        let y = outs[0].1.to_f32_vec(&backend).unwrap();
        assert_eq!(outs[0].1.shape(), &[1, 32]);
        // Channel 0: 1*2 + 0.5 = 2.5 (PRelu positive -> 2.5)
        // Channel 1: 2*(-1) - 0.5 = -2.5 (PRelu negative * 0.5 -> -1.25)
        // After Transpose [0, 2, 3, 1], elements alternate [2.5, -1.25, 2.5, -1.25, ...]
        for pair in y.chunks_exact(2) {
            assert!((pair[0] - 2.5).abs() < 1e-6);
            assert!((pair[1] - (-1.25)).abs() < 1e-6);
        }
    }

    #[test]
    fn rejects_unsupported_operator_cleanly() {
        let n = pb_node("NonExistentOp", &["x"], &["y"], &[]);
        let mut graph = pb_bytes(1, &n);
        graph.extend(pb_bytes(11, &pb_value_info("x")));
        graph.extend(pb_bytes(12, &pb_value_info("y")));
        let mut model_bytes = pb_varint(1, 8);
        model_bytes.extend(pb_bytes(7, &graph));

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

    fn pb_attr_float(name: &str, v: f32) -> Vec<u8> {
        let mut a = pb_bytes(1, name.as_bytes());
        a.extend(pb_key(2, 5));
        a.extend_from_slice(&v.to_le_bytes());
        a.extend(pb_varint(20, 1));
        a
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

    #[test]
    fn guards_invalid_attributes_and_edge_cases_without_panicking() {
        let backend = SequentialBackend::new();

        // 1. Clip with min > max must not panic (ONNX semantics: min(max(x, min), max) == max).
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

        // 2. Transpose with invalid (negative or duplicate) perm returns InvalidGraph.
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

        // 3. Squeeze on a non-unit axis returns InvalidGraph instead of panicking in reshape.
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

        // 4. Unsqueeze with duplicate axes returns InvalidGraph.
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

        // 5. BatchNormalization with mismatched channel parameter length returns InvalidGraph.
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

        // 6. MaxPool ceil_mode drops trailing all-padding window per ONNX spec:
        //    in=4, k=2, s=2, pad=[0,0,1,1] -> windows at 0, 2; window at 4 starts at in_h+pt=4 -> dropped -> out=2x2.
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

        // 7. Fused depthwise 3x3 Conv2d with asymmetric padding & stride 2 matches exact analytical result.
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
        // Window (0,0) covers 3x3=9 ones; (0,1) covers 3x2=6; (1,0) covers 2x3=6; (1,1) covers 2x2=4.
        let y_dw_v = y_dw[0].1.to_f32_vec(&backend).unwrap();
        assert_eq!(y_dw_v, vec![9.5, 6.5, 6.5, 4.5, 8.5, 5.5, 5.5, 3.5]);
    }

    #[test]
    fn fast_conv_gemm_im2col_pad_maxpool_resize_match_reference() {
        let backend = SequentialBackend;

        // 1. Pointwise 1x1 Conv2d (batch=2, c_in=3, c_out=5 -> exercises 4-row + 1-row tail,
        //    spatial=9x9=81 -> exercises NB=64 + NR=16 + rem=1 tail) with bias.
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

        // 2. General group=1 3x3 Conv2d with stride=[2,2], dilation=[1,2], asymmetric pads=[1,0,0,1].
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
        // out_h = (5 + 1 + 0 - 3)/2 + 1 = 2, eff_kw = 2*(3-1)+1 = 5, out_w = (6 + 0 + 1 - 5)/2 + 1 = 2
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

        // 3. 4-D channel Pad fast path (like BlazeBlock skip connections) + spatial Pad fast path.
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
        let ypv = yp[0].1.to_f32_vec(&backend).unwrap();
        // Channel 0: top row zeros, then [1,2,0], [3,4,0]; Channel 1: all zeros.
        assert_eq!(
            ypv,
            vec![
                0.0, 0.0, 0.0, 1.0, 2.0, 0.0, 3.0, 4.0, 0.0, // ch 0
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, // ch 1
            ]
        );
    }

    #[test]
    fn resize_nearest_modes_relu_nan_pad_neg_and_dilated_ceil_maxpool() {
        let backend = SequentialBackend;

        // 1. ONNX Resize (nearest) respects coordinate_transformation_mode & nearest_mode:
        //    Downsampling 4 -> 3 ([10, 20, 30, 40]) across batch=2:
        //    - default (half_pixel + round_prefer_floor): x_orig = [0.167, 1.5, 2.833] -> [0, 1, 3] = [10, 20, 40]
        //    - asymmetric + floor:                        x_orig = [0.0, 1.333, 2.667] -> [0, 1, 2] = [10, 20, 30]
        //    - align_corners + round_prefer_ceil:         x_orig = [0.0, 1.5, 3.0]     -> [0, 2, 3] = [10, 30, 40]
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

        // Resize rejects unsupported coordinate_transformation_mode and mismatched batch/channel sizes.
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

        // 2. Relu preserves NaN and zeroes negatives / -0.0.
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
        assert!(
            y_nan[3].is_nan(),
            "Relu must preserve NaN, got {}",
            y_nan[3]
        );

        // 3. Pad rejects negative pad values instead of silently clamping to 0.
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

        // 4. MaxPool with dilations=[2,2], ceil_mode=1, batch=2 matches exact ONNX spec.
        //    in=4x4, k=2x2, d=2x2 -> eff_k=3x3, s=2x2, pads=[0,0,0,0], ceil_mode=1:
        //    span = 4 - 3 = 1 -> ceil(1/2) + 1 = 2 -> out = 2x2.
        //    (0,0) samples {(0,0),(0,2),(2,0),(2,2)}; (0,1) samples {(0,2),(2,2)};
        //    (1,0) samples {(2,0),(2,2)}; (1,1) samples {(2,2)}.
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
        let y_mp_v = y_mp[0].1.to_f32_vec(&backend).unwrap();
        // Batch 0: (0,0)=0, (0,2)=2, (2,0)=8, (2,2)=10 -> maxes [10, 10, 10, 10].
        // Batch 1: (0,0)=0, (0,2)=-2, (2,0)=-8, (2,2)=-10 -> maxes [0, -2, -8, -10].
        assert_eq!(y_mp_v, vec![10.0, 10.0, 10.0, 10.0, 0.0, -2.0, -8.0, -10.0]);
    }
}
