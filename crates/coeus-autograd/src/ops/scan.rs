//! Differentiable selective scan — the Mamba/S6 linear state-space recurrence.

use crate::{grad_buffer::GradBuffer, node::BackwardNode, var::Var};
use coeus_core::{Backend, BackendError, CpuAddressableStorage, CpuAddressableStorageMut};
use coeus_tensor::Tensor;
use std::sync::Arc;

// ── Selective scan (linear first-order recurrence), Mamba/S6 core ──
//
// Convention (pinned; the recurrence primitive, C/D projection is composed by
// the caller from existing element-wise / reduction ops):
//   * `a_bar` (the discretized state transition Ā_t) and `u` (the input
//     contribution B̄_t·x_t, already discretized by the caller) share ONE
//     identical shape `[batch, length, ...]`.
//   * The recurrence runs along axis 1 (the `length`/time axis), matching the
//     reference `parallel_scan` in ritk-model. Every trailing axis (state, or
//     `(inner, state)`, or any rank ≥ 2 tail) is an independent element-wise
//     recurrence channel.
//   * Recurrence (0-indexed along the length axis, `h_{-1} = 0`):
//       h_0 = u_0
//       h_t = a_bar_t ⊙ h_{t-1} + u_t   for t = 1..length-1
//     The output `h` has the same shape as the inputs and is the h-sequence
//     (NOT the C-projected y): `y_t = (C_t ⊙ h_t).sum(state)` composes outside
//     this node from `mul`/`sum_axis`.
//   * `a_bar_0` does not affect any output (h_0 = u_0 is independent of it), so
//     ∂L/∂a_bar_0 = 0 by construction — this is exact, not a truncation.
//
// This is a *linear* recurrence, so the reverse pass is the well-known
// reverse-time associative scan. Writing g_t = ∂L/∂h_t (upstream grad on h_t
// plus the recurrence feedback), iterating t from length-1 down to 0:
//       g_t          = grad_out_t + a_bar_{t+1} ⊙ g_{t+1}   (2nd term absent at t = L-1)
//       grad_u_t     = g_t
//       grad_a_bar_t = g_t ⊙ h_{t-1}                        (0 at t = 0)
// with the feedback carry a_bar_t ⊙ g_t propagated to step t-1.

/// Flatten a `[batch, length, ...]` shape into `(outer, length, inner)`.
///
/// `outer = shape[0]`, `length = shape[1]`, `inner = ∏ shape[2..]`; the
/// element at `(o, t, i)` lives at contiguous offset `(o * length + t) * inner + i`.
#[inline]
fn scan_dims(shape: &[usize]) -> (usize, usize, usize) {
    let outer = shape[0];
    let length = shape[1];
    let inner: usize = shape[2..].iter().product();
    (outer, length, inner)
}

/// Forward recurrence `h_t = a_bar_t ⊙ h_{t-1} + u_t`, `h_0 = u_0`, for one
/// batch entry of `[length, inner]` values, in memory order.
fn scan_rows(a: &[f32], u: &[f32], h: &mut [f32], inner: usize) {
    let (a, u) = (&a[..h.len()], &u[..h.len()]);
    h[..inner].copy_from_slice(&u[..inner]);
    for index in inner..h.len() {
        h[index] = a[index] * h[index - inner] + u[index];
    }
}

/// Reverse recurrence for one batch entry: adds the gradients to whichever of
/// `grad_a` and `grad_u` is present. `state` holds `g_t` for one row.
fn reverse_scan_rows(
    a: &[f32],
    h: &[f32],
    grad_output: &[f32],
    mut grad_a: Option<&mut [f32]>,
    mut grad_u: Option<&mut [f32]>,
    state: &mut [f32],
) {
    let inner = state.len();
    for t in (0..a.len() / inner).rev() {
        let row = t * inner..(t + 1) * inner;
        // `state` holds g_{t+1}; the feedback into g_t is a_bar_{t+1} ⊙ g_{t+1}.
        let upstream = &grad_output[row.clone()];
        if row.end == a.len() {
            state.copy_from_slice(upstream);
        } else {
            let next = &a[row.end..row.end + inner];
            for ((g, &a), &upstream) in state.iter_mut().zip(next).zip(upstream) {
                *g = upstream + a * *g;
            }
        }
        if let Some(target) = grad_u.as_deref_mut() {
            for (target, &g) in target[row.clone()].iter_mut().zip(&*state) {
                *target += g;
            }
        }
        // ∂h_t/∂a_bar_t = h_{t-1}; a_bar_0 has no effect because h_0 = u_0.
        if let (Some(target), true) = (grad_a.as_deref_mut(), t >= 1) {
            let previous = &h[row.start - inner..row.start];
            for ((target, &g), &previous) in target[row].iter_mut().zip(&*state).zip(previous) {
                *target += g * previous;
            }
        }
    }
}

/// Run the forward recurrence straight into the output tensor's storage.
fn selective_scan_forward<B>(
    a_bar: &Tensor<f32, B>,
    u: &Tensor<f32, B>,
) -> Result<Tensor<f32, B>, B::Error>
where
    B: Backend + Default,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    let a_bar = a_bar.to_contiguous()?;
    let u = u.to_contiguous()?;
    let (_, length, inner) = scan_dims(a_bar.shape());
    let mut h = Tensor::zeros_on(a_bar.shape().to_vec(), &B::default())?;
    let entry = length * inner;
    if entry > 0 {
        let entries = h
            .as_mut_slice()?
            .chunks_exact_mut(entry)
            .zip(a_bar.as_slice().chunks_exact(entry))
            .zip(u.as_slice().chunks_exact(entry));
        for ((h, a), u) in entries {
            scan_rows(a, u, h, inner);
        }
    }
    Ok(h)
}

/// Reverse pass: add the gradients for `(a_bar, u)` to their buffers, from the
/// saved transition and the saved forward output `h`.
///
/// One row of scratch is the only allocation. The buffers are written in
/// place, and an input that needs no gradient costs nothing. Both buffers are
/// checked before either is written.
fn selective_scan_backward<B>(
    a_bar: &Tensor<f32, B>,
    h: &Tensor<f32, B>,
    grad_output: &Tensor<f32, B>,
    grad_a: Option<&mut Tensor<f32, B>>,
    grad_u: Option<&mut Tensor<f32, B>>,
) -> Result<(), B::Error>
where
    B: Backend + Default,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    let (_, length, inner) = scan_dims(a_bar.shape());
    let entry = length * inner;
    if entry == 0 {
        return Ok(());
    }
    let a_bar = a_bar.to_contiguous()?;
    let h = h.to_contiguous()?;
    let grad_output = grad_output.to_contiguous()?;
    let shape = a_bar.shape();
    let mut grad_a = grad_a
        .map(|gradient| contiguous_values_mut(gradient, shape))
        .transpose()?;
    let mut grad_u = grad_u
        .map(|gradient| contiguous_values_mut(gradient, shape))
        .transpose()?;

    let mut state = vec![0.0f32; inner];
    let entries = a_bar
        .as_slice()
        .chunks_exact(entry)
        .zip(h.as_slice().chunks_exact(entry))
        .zip(grad_output.as_slice().chunks_exact(entry));
    for (index, ((a, h), upstream)) in entries.enumerate() {
        let entry = index * entry..(index + 1) * entry;
        reverse_scan_rows(
            a,
            h,
            upstream,
            grad_a
                .as_deref_mut()
                .map(|values| &mut values[entry.clone()]),
            grad_u.as_deref_mut().map(|values| &mut values[entry]),
            &mut state,
        );
    }
    Ok(())
}

/// A gradient's values in logical order, made contiguous first if a caller
/// installed a strided tensor.
///
/// # Errors
/// If the gradient's shape differs from `shape`. `Var::set_grad` accepts any
/// shape, and the flat loops could not tell.
fn contiguous_values_mut<'a, B>(
    gradient: &'a mut Tensor<f32, B>,
    shape: &[usize],
) -> Result<&'a mut [f32], B::Error>
where
    B: Backend + Default,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    if gradient.shape() != shape {
        return Err(BackendError::IncompatibleBroadcast {
            operation: "selective_scan gradient",
            from: shape.to_vec(),
            to: gradient.shape().to_vec(),
        }
        .into());
    }
    gradient.make_contiguous()?;
    gradient.as_mut_slice()
}

/// Reverse-mode node for [`selective_scan`].
struct SelectiveScanNode<B>
where
    B: Backend + coeus_ops::BackendOps<f32> + Default,
{
    output_grad: Arc<GradBuffer<f32, B>>,
    inputs: Vec<Var<f32, B>>,
    a_bar: Tensor<f32, B>,
    /// Saved forward output `h` — the reverse pass needs `h_{t-1}` for `grad_a_bar_t`.
    h: Tensor<f32, B>,
}

impl<B> BackwardNode<f32, B> for SelectiveScanNode<B>
where
    B: Backend + coeus_ops::BackendOps<f32> + Default,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    fn op_name(&self) -> &'static str {
        "selective_scan"
    }

    fn output_grad(&self) -> &Arc<GradBuffer<f32, B>> {
        &self.output_grad
    }

    fn inputs(&self) -> &[Var<f32, B>] {
        &self.inputs
    }

    fn validate_saved_tensors(&self) -> Result<(), B::Error> {
        self.h.validate_snapshot(self.op_name())
    }

    fn backward(
        &self,
        grad_out: &Tensor<f32, B>,
        input_grads: &[Option<Arc<GradBuffer<f32, B>>>],
    ) -> Result<(), B::Error> {
        // `selective_scan(&x, &x)` hands over one buffer twice, so its two
        // gradients are added one after the other.
        let gradient = |input: usize| input_grads.get(input).and_then(Option::as_ref);
        match (gradient(0), gradient(1)) {
            (Some(a), Some(u)) if Arc::ptr_eq(a, u) => {
                let shared = a.write();
                selective_scan_backward(&self.a_bar, &self.h, grad_out, Some(&mut *shared), None)?;
                selective_scan_backward(&self.a_bar, &self.h, grad_out, None, Some(shared))
            }
            (a, u) => selective_scan_backward(
                &self.a_bar,
                &self.h,
                grad_out,
                a.map(|buffer| buffer.write()),
                u.map(|buffer| buffer.write()),
            ),
        }
    }
}

/// Differentiable selective scan: the Mamba/S6 linear state-space recurrence.
///
/// Computes the h-sequence of the discrete-time linear recurrence
/// `h_t = a_bar_t ⊙ h_{t-1} + u_t` (with `h_0 = u_0`, `h_{-1} = 0`) along the
/// length axis, tracking gradients for BOTH the discretized state transition
/// `a_bar` and the input contribution `u`. Because the recurrence is *linear*,
/// the backward is the exact reverse-time associative scan (no truncation).
///
/// # Convention (pinned)
/// - `a_bar` (Ā_t) and `u` (B̄_t·x_t) share one identical shape
///   `[batch, length, ...]`; the recurrence runs along axis 1 (the length/time
///   axis, matching ritk-model's `parallel_scan`). Every trailing axis is an
///   independent element-wise channel.
/// - `output`: same shape as the inputs — the h-sequence, NOT the C-projected
///   output. The Mamba output `y_t = (C_t ⊙ h_t).sum(state)` composes outside
///   this op from `mul`/`sum_axis`, and the discretization
///   `a_bar = exp(Δ·A)`, `u = (Δ·B) ⊙ x` composes from `exp`/`mul`.
/// - `a_bar_0` does not influence any output, so `∂L/∂a_bar_0 = 0` exactly.
///
/// # Precision
/// Concrete `f32`, matching the interpolation subsystem. All arithmetic and
/// accumulation run in `f32` (no widen/narrow): the op is honestly
/// single-precision rather than a generic body casting to a fixed type.
///
/// # Panics
/// If `a_bar` and `u` differ in shape, or either has rank < 2.
pub fn selective_scan<B>(a_bar: &Var<f32, B>, u: &Var<f32, B>) -> Result<Var<f32, B>, B::Error>
where
    B: Backend + coeus_ops::BackendOps<f32> + Default,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    assert_eq!(
        a_bar.tensor.shape(),
        u.tensor.shape(),
        "selective_scan: a_bar shape {:?} must equal u shape {:?}",
        a_bar.tensor.shape(),
        u.tensor.shape()
    );
    assert!(
        a_bar.tensor.ndim() >= 2,
        "selective_scan: inputs must be rank ≥ 2 ([batch, length, ...]), got {:?}",
        a_bar.tensor.shape()
    );

    let output = selective_scan_forward(&a_bar.tensor, &u.tensor)?;
    let requires_grad =
        crate::grad_mode::should_track_var(a_bar) || crate::grad_mode::should_track_var(u);
    if !requires_grad {
        return Var::new(output, false);
    }

    let backend = B::default();
    let h = output.clone();
    Var::from_tracked_op(output, requires_grad, &backend, |output_grad| {
        SelectiveScanNode::<B> {
            output_grad,
            inputs: vec![a_bar.clone(), u.clone()],
            a_bar: a_bar.tensor.clone(),
            h,
        }
    })
}
