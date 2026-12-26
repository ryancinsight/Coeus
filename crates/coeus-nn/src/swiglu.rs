//! SwiGLU gated feed-forward unit.
//!
//! `SwiGLU(x) = silu(W_inner · x) * (W_outer · x)` — the Swish/SiLU-gated
//! linear unit used in modern transformer feed-forward blocks (PaLM, LLaMA).
//! Two parallel linear projections of the same input share the input tensor;
//! the inner projection is SiLU-gated and multiplied element-wise by the outer
//! projection.

use crate::activation::silu;
use crate::linear::Linear;
use crate::module::{prefixed_parameters, Module, ModuleError};
use coeus_autograd::Var;
use coeus_core::{Float, MoiraiBackend, Storage};

/// SwiGLU gated linear unit projecting `d_input -> d_output`.
///
/// Composed of two [`Linear`] layers over the same input: the inner projection
/// is SiLU-gated, the outer is the gate's value path, combined by an
/// element-wise product. Generic over any [`Float`] scalar and backend.
#[derive(Clone)]
pub struct SwiGlu<T: Float, B: coeus_ops::BackendOps<T> + Default = MoiraiBackend> {
    /// Inner (SiLU-gated) projection, weight `[d_output × d_input]`.
    pub linear_inner: Linear<T, B>,
    /// Outer (value) projection, weight `[d_output × d_input]`.
    pub linear_outer: Linear<T, B>,
}

impl<T: Float, B: coeus_ops::BackendOps<T> + Default> SwiGlu<T, B> {
    /// Create a SwiGLU unit projecting `d_input -> d_output`, with optional bias
    /// on both linear layers.
    ///
    /// # Errors
    ///
    /// Returns [`crate::init::InitializationError`] when a size is zero or the
    /// backend's draw fails.
    pub fn new(
        d_input: usize,
        d_output: usize,
        bias: bool,
    ) -> Result<Self, crate::init::InitializationError<B::Error>>
    where
        T: coeus_cpu::RealScalar,
        B: coeus_ops::RandomInitOps<T>,
    {
        Ok(Self {
            linear_inner: Linear::new(d_input, d_output, bias)?,
            linear_outer: Linear::new(d_input, d_output, bias)?,
        })
    }
}

/// Apply the SwiGLU elementwise activation `silu(gate) * up`, automatically
/// using the backend's fused `try_swiglu_storage` fast path during inference
/// when both tensors are contiguous, zero-offset, and tightly backed.
///
/// Shared by [`SwiGlu`], `SwiGluMlp`, and sparse MoE experts to eliminate
/// duplicate fused-activation dispatch boilerplate.
///
/// # Errors
///
/// Returns [`ModuleError`] on shape mismatch or backend execution failure.
pub fn swiglu_activate<T: Float, B: coeus_ops::BackendOps<T> + Default>(
    gate_lin: &Var<T, B>,
    up: &Var<T, B>,
) -> Result<Var<T, B>, ModuleError<B::Error>> {
    if !coeus_autograd::is_grad_enabled() {
        let g_ok = gate_lin.tensor.is_contiguous()
            && gate_lin.tensor.layout().offset() == 0
            && gate_lin.tensor.storage().len() == gate_lin.tensor.numel();
        let u_ok = up.tensor.is_contiguous()
            && up.tensor.layout().offset() == 0
            && up.tensor.storage().len() == up.tensor.numel();
        if g_ok && u_ok && gate_lin.tensor.shape() == up.tensor.shape() {
            let backend = B::default();
            if let Some(res) = backend.try_swiglu_storage(
                gate_lin.tensor.storage(),
                up.tensor.storage(),
                gate_lin.tensor.numel(),
            ) {
                let out_buf = res.map_err(|source| ModuleError::Backend {
                    module: "SwiGlu",
                    source,
                })?;
                let out_layout = coeus_core::Layout::new(gate_lin.tensor.shape_cloned());
                return Ok(Var::new(
                    coeus_tensor::Tensor::from_raw_parts(out_buf, out_layout),
                    false,
                )?);
            }
        }
    }
    let gated = silu(gate_lin)?;
    Ok(coeus_autograd::mul(&gated, up)?)
}

impl<T: Float + coeus_cpu::RealScalar, B: coeus_ops::BackendOps<T> + Default> Module<T, B>
    for SwiGlu<T, B>
{
    fn parameters(&self) -> Vec<Var<T, B>> {
        let mut params = self.linear_inner.parameters();
        params.extend(self.linear_outer.parameters());
        params
    }

    fn named_parameters(&self) -> Vec<coeus_autograd::Parameter<T, B>> {
        let mut parameters = prefixed_parameters("inner", &self.linear_inner);
        parameters.extend(prefixed_parameters("outer", &self.linear_outer));
        parameters
    }

    fn forward(&self, input: &Var<T, B>) -> Result<Var<T, B>, ModuleError<B::Error>> {
        let gate_lin = self.linear_inner.forward(input)?;
        let outer = self.linear_outer.forward(input)?;
        swiglu_activate(&gate_lin, &outer)
    }

    fn load_parameters(&mut self, params: &[Var<T, B>]) {
        let inner_count = self.linear_inner.parameters().len();
        self.linear_inner.load_parameters(&params[..inner_count]);
        self.linear_outer.load_parameters(&params[inner_count..]);
    }
}
