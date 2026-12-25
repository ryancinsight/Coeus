use crate::grad_buffer::GradBuffer;
use crate::node::BackwardNode;
use crate::var::Var;
use coeus_core::Scalar;
use coeus_tensor::Tensor;
use std::sync::Arc;

pub struct SliceNode<T: Scalar, B: coeus_ops::BackendOps<T> + Default> {
    pub output_grad: Arc<GradBuffer<T, B>>,
    pub inputs: Vec<Var<T, B>>,
    pub ranges: Vec<(usize, usize)>,
}

impl<T: Scalar, B: coeus_ops::BackendOps<T> + Default> BackwardNode<T, B> for SliceNode<T, B> {
    #[inline]
    fn op_name(&self) -> &'static str {
        "slice"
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
            g.ensure_allocated(&backend)?;
            let parent_grad = g.write();
            let (parent_storage, parent_layout) = parent_grad.storage_and_layout_mut();
            let sliced_layout = parent_layout.slice(&self.ranges);

            backend.elementwise_binary_update(
                coeus_ops::BinaryOp::Add,
                parent_storage,
                &sliced_layout,
                grad_out.storage(),
                grad_out.layout(),
            )?;
        }
        Ok(())
    }
}

/// Tracked slice operation.
#[inline]
pub fn slice<T: Scalar, B: coeus_ops::BackendOps<T> + Default>(
    x: &Var<T, B>,
    ranges: &[(usize, usize)],
) -> Result<Var<T, B>, B::Error> {
    let out_tensor = x.tensor.slice(ranges);

    let requires_grad = crate::grad_mode::should_track_var(x);
    if !requires_grad {
        return Var::new(out_tensor, false);
    }

    let output_grad = Arc::new(GradBuffer::lazy(out_tensor.shape_cloned()));
    let grad = Some(output_grad.clone());

    let node = SliceNode {
        output_grad,
        inputs: vec![x.clone()],
        ranges: ranges.to_vec(),
    };
    let creator = Some(Arc::new(node) as Arc<dyn BackwardNode<T, B>>);

    Ok(Var {
        tensor: out_tensor,
        grad,
        creator,
    })
}

#[cfg(test)]
mod tests {
    use super::slice;
    use crate::{add, reshape, sum, Var};
    use coeus_core::MoiraiBackend;
    use coeus_tensor::Tensor;

    #[test]
    fn lazy_slice_over_reshape_overlapping_and_unused_slices_backward() {
        let backend = MoiraiBackend::new();
        let x = Var::new(
            Tensor::from_slice_on([6], &[1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0], &backend)
                .expect("invariant: test tensor allocation succeeds"),
            true,
        )
        .expect("invariant: test var allocation succeeds");
        let r = reshape(&x, [2, 3]).expect("reshape");
        // Unused slice remains lazy (no gradient seeded into it).
        let unused = slice(&r, &[(0, 2), (0, 1)]).expect("unused slice");
        assert!(unused.grad.as_ref().expect("tracked slice grad").is_lazy());
        // Overlapping slices over the lazy ReshapeNode output_grad.
        let s1 = slice(&r, &[(0, 2), (0, 2)]).expect("slice 1");
        let s2 = slice(&r, &[(0, 2), (1, 3)]).expect("slice 2");
        let loss = sum(&add(&s1, &s2).expect("add")).expect("sum");
        loss.backward().expect("backward");
        assert!(unused.grad.as_ref().expect("tracked slice grad").is_lazy());
        // Col 0 hit once (s1), col 1 hit twice (s1 + s2), col 2 hit once (s2).
        assert_eq!(
            x.grad().expect("x grad").as_slice(),
            &[1.0, 2.0, 1.0, 1.0, 2.0, 1.0]
        );
    }
}
