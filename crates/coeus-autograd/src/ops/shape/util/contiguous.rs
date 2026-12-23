use crate::grad_buffer::GradBuffer;
use crate::node::BackwardNode;
use crate::var::Var;
use coeus_core::{Scalar, Storage};
use coeus_tensor::Tensor;
use std::sync::Arc;

pub struct ContiguousNode<T: Scalar, B: coeus_ops::BackendOps<T> + Default> {
    pub output_grad: Arc<GradBuffer<T, B>>,
    pub inputs: Vec<Var<T, B>>,
}

impl<T: Scalar, B: coeus_ops::BackendOps<T> + Default> BackwardNode<T, B> for ContiguousNode<T, B> {
    #[inline]
    fn op_name(&self) -> &'static str {
        "contiguous"
    }

    #[inline]
    fn output_grad(&self) -> &Arc<GradBuffer<T, B>> {
        &self.output_grad
    }

    #[inline]
    fn inputs(&self) -> &[Var<T, B>] {
        &self.inputs
    }

    #[inline]
    fn backward(
        &self,
        grad_out: &Tensor<T, B>,
        input_grads: &[Option<Arc<GradBuffer<T, B>>>],
    ) -> Result<(), B::Error> {
        let backend = B::default();
        if let Some(Some(ref g)) = input_grads.first() {
            let gl = g.write();
            coeus_ops::add_assign(gl, grad_out, &backend)?;
        }
        Ok(())
    }
}

/// Tracked contiguous operation. Forces a copy to contiguous layout.
#[inline]
pub fn contiguous<T: Scalar, B: coeus_ops::BackendOps<T> + Default>(
    x: &Var<T, B>,
) -> Result<Var<T, B>, B::Error> {
    if x.tensor.is_contiguous() {
        return Ok(x.clone());
    }
    let backend = B::default();
    let out_tensor = if x.tensor.storage().try_as_slice().is_none()
        && (1..=8).contains(&x.tensor.ndim())
        && !x.tensor.shape().contains(&0)
    {
        // Materialize non-contiguous device views on-GPU via unit-broadcast
        // multiply instead of host-roundtripping through `to_contiguous`.
        let one = Tensor::full_on([1], T::ONE, &backend)?;
        coeus_ops::mul(&x.tensor, &one, &backend)?
    } else {
        x.tensor.to_contiguous_on(&backend)?
    };

    let requires_grad = crate::grad_mode::should_track_var(x);
    if !requires_grad {
        return Var::new(out_tensor, false);
    }

    Var::from_tracked_op(out_tensor, requires_grad, &backend, |output_grad| {
        ContiguousNode {
            output_grad,
            inputs: vec![x.clone()],
        }
    })
}
