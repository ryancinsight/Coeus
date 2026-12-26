// ── Autograd node: Scaled Dot-Product Attention ──
//
// Monomorphized struct-based BackwardNode following the Conv/Pool pattern.
// `M: AttentionMask` is a ZST; the causal branch is selected at compile time
// by DCE on `M::IS_CAUSAL`.

use crate::grad_buffer::GradBuffer;
use crate::node::BackwardNode;
use crate::var::Var;
use coeus_core::Scalar;
use coeus_tensor::Tensor;
use std::sync::Arc;

/// ZST marker trait for attention mask strategies.
///
/// Implementations carry only a compile-time `IS_CAUSAL` constant.
/// DCE eliminates the inactive branch in `forward`; no runtime branching occurs.
pub trait AttentionMask: 'static + Copy + Clone + Send + Sync {
    /// `true` iff the mask is a lower-triangular causal mask.
    const IS_CAUSAL: bool;
}

/// Causal (lower-triangular) attention mask — positions j > i are masked to −∞.
#[derive(Debug, Clone, Copy, Default)]
pub struct CausalMask;
impl AttentionMask for CausalMask {
    const IS_CAUSAL: bool = true;
}

/// No masking (full attention).
#[derive(Debug, Clone, Copy, Default)]
pub struct NullMask;
impl AttentionMask for NullMask {
    const IS_CAUSAL: bool = false;
}

// ── Backward Node ──────────────────────────────────────────────────────────

/// Autograd node for scaled dot-product attention.
///
/// Stores the forward inputs and the post-softmax attention weights needed for
/// computing gradients w.r.t. Q, K, and V.
pub struct ScaledDotProductAttnNode<
    T: Scalar,
    B: coeus_ops::BackendOps<T> + coeus_ops::AttentionOps<T> + Default,
    M: AttentionMask,
> {
    /// Accumulated gradient buffer for the output of this node.
    pub output_grad: Arc<GradBuffer<T, B>>,
    /// [Q_var, K_var, V_var]
    pub inputs: Vec<Var<T, B>>,
    /// Saved query tensor for backward.
    pub q_clone: Tensor<T, B>,
    /// Saved key tensor for backward.
    pub k_clone: Tensor<T, B>,
    /// Saved value tensor for backward.
    pub v_clone: Tensor<T, B>,
    /// Post-softmax attention weight matrix `[batch, seq_q, seq_k]`.
    pub attn_weights: Tensor<T, B>,
    /// Scaling factor `1/sqrt(head_dim)`.
    pub scale: T,
    /// Zero-sized phantom to bind the mask type parameter.
    pub _mask: std::marker::PhantomData<M>,
}

impl<
        T: coeus_ops::AttentionScalar,
        B: coeus_ops::BackendOps<T> + coeus_ops::AttentionOps<T> + Default,
        M: AttentionMask,
    > BackwardNode<T, B> for ScaledDotProductAttnNode<T, B, M>
{
    #[inline]
    fn op_name(&self) -> &'static str {
        "sdp_attention"
    }

    #[inline]
    fn output_grad(&self) -> &Arc<GradBuffer<T, B>> {
        &self.output_grad
    }

    #[inline]
    fn inputs(&self) -> &[Var<T, B>] {
        &self.inputs
    }

    fn validate_saved_tensors(&self) -> Result<(), B::Error> {
        self.attn_weights.validate_snapshot(self.op_name())
    }

    fn backward(
        &self,
        grad_out: &Tensor<T, B>,
        input_grads: &[Option<Arc<GradBuffer<T, B>>>],
    ) -> Result<(), B::Error> {
        let backend = B::default();

        let need_gq = input_grads.first().and_then(|g| g.as_ref()).is_some();
        let need_gk = input_grads.get(1).and_then(|g| g.as_ref()).is_some();
        let need_gv = input_grads.get(2).and_then(|g| g.as_ref()).is_some();

        if !need_gq && !need_gk && !need_gv {
            return Ok(());
        }

        let mut grad_q = if need_gq {
            Some(Tensor::zeros_on(self.q_clone.shape_cloned(), &backend)?)
        } else {
            None
        };
        let mut grad_k = if need_gk {
            Some(Tensor::zeros_on(self.k_clone.shape_cloned(), &backend)?)
        } else {
            None
        };
        let mut grad_v = if need_gv {
            Some(Tensor::zeros_on(self.v_clone.shape_cloned(), &backend)?)
        } else {
            None
        };

        // All six borrow paths handled in coeus_ops::scaled_dot_product_attention_backward.
        coeus_ops::scaled_dot_product_attention_backward(
            grad_out,
            &self.q_clone,
            &self.k_clone,
            &self.v_clone,
            &self.attn_weights,
            self.scale,
            grad_q.as_mut(),
            grad_k.as_mut(),
            grad_v.as_mut(),
            &backend,
        )?;

        if let (Some(acc), Some(gq)) = (input_grads.first().and_then(|g| g.as_ref()), grad_q) {
            let lock = acc.write();
            coeus_ops::add_assign(lock, &gq, &backend)?;
        }
        if let (Some(acc), Some(gk)) = (input_grads.get(1).and_then(|g| g.as_ref()), grad_k) {
            let lock = acc.write();
            coeus_ops::add_assign(lock, &gk, &backend)?;
        }
        if let (Some(acc), Some(gv)) = (input_grads.get(2).and_then(|g| g.as_ref()), grad_v) {
            let lock = acc.write();
            coeus_ops::add_assign(lock, &gv, &backend)?;
        }

        Ok(())
    }
}

// ── Public tracked function ────────────────────────────────────────────────

/// The attention output and the weights that produced it, the latter kept for
/// the backward pass rather than recomputed.
type AttentionOutput<T, B> = (Var<T, B>, Tensor<T, B>);

/// Tracked scaled dot-product attention.
///
/// `M::IS_CAUSAL` selects the masking strategy; dead code is eliminated at
/// monomorphization time — no runtime branch.
///
/// Returns `(attn_output, attn_weights)`. `attn_weights` is detached (no
/// further gradient tracking needed for the basic use-case; MHA uses it
/// as an intermediate).
///
/// # Errors
///
/// Returns the backend's typed attention validation or dispatch failure.
pub fn sdp_attention<
    T: coeus_ops::AttentionScalar,
    B: coeus_ops::BackendOps<T> + coeus_ops::AttentionOps<T> + Default,
    M: AttentionMask,
>(
    query: &Var<T, B>,
    key: &Var<T, B>,
    value: &Var<T, B>,
    key_padding_mask: Option<&Var<T, B>>,
    scale: T,
) -> Result<AttentionOutput<T, B>, B::Error> {
    let backend = B::default();

    let (out_tensor, attn_weights) = coeus_ops::scaled_dot_product_attention(
        &query.tensor,
        &key.tensor,
        &value.tensor,
        key_padding_mask.map(|m| &m.tensor),
        M::IS_CAUSAL,
        scale,
        &backend,
    )?;

    let requires_grad = crate::grad_mode::should_track_var(query)
        || crate::grad_mode::should_track_var(key)
        || crate::grad_mode::should_track_var(value);

    if !requires_grad {
        return Ok((Var::new(out_tensor, false)?, attn_weights));
    }

    let out_var = Var::from_tracked_op(out_tensor, requires_grad, &backend, |output_grad| {
        ScaledDotProductAttnNode::<T, B, M> {
            output_grad,
            inputs: vec![query.clone(), key.clone(), value.clone()],
            q_clone: query.tensor.clone(),
            k_clone: key.tensor.clone(),
            v_clone: value.tensor.clone(),
            attn_weights: attn_weights.clone(),
            scale,
            _mask: std::marker::PhantomData,
        }
    })?;
    Ok((out_var, attn_weights))
}
