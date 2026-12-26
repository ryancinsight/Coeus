//! Activation / gradient checkpointing (rematerialization) for reverse-mode autodiff.
//!
//! Runs a subgraph with gradient recording disabled during the forward pass so
//! intermediate activations are freed immediately, then recomputes the subgraph
//! with tracking enabled during backward to compute exact input and captured
//! parameter gradients.

use crate::grad_buffer::GradBuffer;
use crate::grad_mode::{enable_grad_guard, is_grad_enabled, no_grad_guard, should_track_var};
use crate::node::BackwardNode;
use crate::var::Var;
use coeus_core::Scalar;
use coeus_tensor::Tensor;
use std::sync::Arc;

type CheckpointFn<T, B> = dyn Fn(&[Var<T, B>]) -> Result<Var<T, B>, <B as coeus_core::ComputeBackend>::Error>
    + Send
    + Sync;

/// Autograd node that recomputes a checkpointed subgraph during backward.
pub struct CheckpointNode<T: Scalar, B: coeus_ops::BackendOps<T> + Default> {
    /// Accumulated gradient buffer for the checkpoint output.
    pub output_grad: Arc<GradBuffer<T, B>>,
    /// Boundary input variables retained from forward.
    pub inputs: Vec<Var<T, B>>,
    /// Forward closure re-executed during backward to rebuild local gradients.
    forward_fn: Arc<CheckpointFn<T, B>>,
}

impl<T: Scalar, B: coeus_ops::BackendOps<T> + Default> BackwardNode<T, B> for CheckpointNode<T, B> {
    fn op_name(&self) -> &'static str {
        "checkpoint"
    }

    fn output_grad(&self) -> &Arc<GradBuffer<T, B>> {
        &self.output_grad
    }

    fn inputs(&self) -> &[Var<T, B>] {
        &self.inputs
    }

    fn backward(
        &self,
        grad_out: &Tensor<T, B>,
        input_grads: &[Option<Arc<GradBuffer<T, B>>>],
    ) -> Result<(), B::Error> {
        // Also protect direct node calls and the interval since preflight.
        for input in &self.inputs {
            input.tensor.validate_snapshot(self.op_name())?;
        }
        let backend = B::default();

        // Build fresh leaf vars for the boundary inputs. Any captured module
        // parameter `Var`s inside `forward_fn` retain their `Arc<GradBuffer>`
        // and therefore accumulate gradients directly when `backward_with_seed` runs.
        let mut fresh_inputs = Vec::with_capacity(self.inputs.len());
        for (input, maybe_grad) in self.inputs.iter().zip(input_grads.iter()) {
            let needs_grad = maybe_grad.is_some();
            fresh_inputs.push(Var::new(input.tensor.clone(), needs_grad)?);
        }

        // Recompute the forward graph with recording enabled even if the caller
        // invoked `backward()` inside a `no_grad_guard()` scope.
        let _enable_guard = enable_grad_guard();
        let recomputed = (self.forward_fn)(&fresh_inputs)?;
        if recomputed.creator.is_none() {
            // If `forward_fn` returned a leaf directly (e.g. a captured parameter),
            // accumulate rather than calling `backward_with_seed`, which overwrites
            // `*g.write() = seed`.
            if let Some(ref g) = recomputed.grad {
                coeus_ops::add_assign(g.write(), grad_out, &backend)?;
            }
        } else {
            recomputed.backward_with_seed(grad_out.clone())?;
        }

        // Accumulate freshly computed boundary input gradients into the outer tape.
        for (fresh, maybe_outer_grad) in fresh_inputs.into_iter().zip(input_grads.iter()) {
            if let (Some(inner_grad), Some(outer_grad)) = (fresh.grad, maybe_outer_grad) {
                let inner = inner_grad.read();
                let outer = outer_grad.write();
                coeus_ops::add_assign(outer, inner, &backend)?;
            }
        }
        Ok(())
    }
}

/// Evaluate `forward_fn(inputs)` with activation checkpointing.
///
/// During forward, `forward_fn` executes inside a [`no_grad_guard`] scope using
/// detached copies of `inputs`, discarding all intermediate activations and
/// graph nodes. During backward, `forward_fn` is re-invoked with gradient
/// recording enabled to compute exact gradients for both `inputs` and any
/// trainable leaf parameter [`Var`]s captured by `forward_fn`.
///
/// # Contracts
///
/// - Boundary inputs are COW snapshots checked before replay. Pass mutable
///   dependencies explicitly as inputs. The engine cannot inspect arbitrary
///   closure captures, which must stay unchanged until backward completes.
/// - Any [`Var`] captured by `forward_fn` outside `inputs` must be a **leaf**
///   parameter (`creator.is_none()`). Capturing non-leaf outer intermediates
///   would double-traverse their outer creator nodes during backward.
/// - `forward_fn` must be **deterministic** (for example, do not run active
///   stochastic dropout inside a checkpointed block, because RNG state is not
///   saved/restored between forward and backward recomputation).
///
/// # Errors
///
/// Returns the backend error if forward execution or autograd buffer allocation
/// fails.
pub fn checkpoint<T, B, F>(inputs: &[Var<T, B>], forward_fn: F) -> Result<Var<T, B>, B::Error>
where
    T: Scalar,
    B: coeus_ops::BackendOps<T> + Default,
    F: Fn(&[Var<T, B>]) -> Result<Var<T, B>, B::Error> + Send + Sync + 'static,
{
    checkpoint_with_params(inputs, false, forward_fn)
}

/// Variant of [`checkpoint`] that forces gradient tracking when `track_params`
/// is true even if boundary `inputs` themselves do not require gradients (for
/// example, the first block after frozen embeddings when LoRA adapters inside
/// the block are trainable).
///
/// See [`checkpoint`] for the leaf-capture and determinism contracts.
///
/// # Errors
///
/// Returns the backend error if forward execution or autograd buffer allocation
/// fails.
pub fn checkpoint_with_params<T, B, F>(
    inputs: &[Var<T, B>],
    track_params: bool,
    forward_fn: F,
) -> Result<Var<T, B>, B::Error>
where
    T: Scalar,
    B: coeus_ops::BackendOps<T> + Default,
    F: Fn(&[Var<T, B>]) -> Result<Var<T, B>, B::Error> + Send + Sync + 'static,
{
    let forward_arc: Arc<CheckpointFn<T, B>> = Arc::new(forward_fn);
    let requires_grad = is_grad_enabled() && (track_params || inputs.iter().any(should_track_var));

    // Save before invoking user code so even a write via another alias
    // during forward cannot silently become the new baseline.
    let boundary = requires_grad.then(|| inputs.to_vec());
    let detached_out = {
        let _guard = no_grad_guard();
        let detached_inputs = inputs
            .iter()
            .map(|v| Var::new(v.tensor.clone(), false))
            .collect::<Result<Vec<_>, _>>()?;
        (forward_arc)(&detached_inputs)?
    };

    let Some(boundary) = boundary else {
        return Var::new(detached_out.tensor, false);
    };
    for input in &boundary {
        input.tensor.validate_snapshot("checkpoint")?;
    }

    let backend = B::default();
    Var::from_tracked_op(detached_out.tensor, true, &backend, |output_grad| {
        CheckpointNode {
            output_grad,
            inputs: boundary,
            forward_fn: Arc::clone(&forward_arc),
        }
    })
}
