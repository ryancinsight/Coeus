// ── Tracked index_select ──
//
// Backward: scatter gradient back to source positions (each output gradient
// element is added to the input gradient at the selected index position).
// Multiple selections of the same index accumulate (scatter-add semantics).

use crate::grad_buffer::GradBuffer;
use crate::node::BackwardNode;
use crate::var::Var;
use coeus_core::Scalar;
use coeus_tensor::Tensor;
use std::sync::Arc;

mod adjoint;

pub struct IndexSelectNode<T: Scalar, B: coeus_ops::BackendOps<T> + Default>
where
    B::DeviceBuffer<T>:
        coeus_core::CpuAddressableStorage<T> + coeus_core::CpuAddressableStorageMut<T>,
{
    pub output_grad: Arc<GradBuffer<T, B>>,
    pub inputs: Vec<Var<T, B>>,
    /// The selection indices stored in the tensor's scalar type.
    pub index_tensor: Tensor<T, B>,
    pub dim: usize,
    /// Input shape before selection (for scatter-back).
    pub input_shape: Vec<usize>,
}

impl<T: Scalar, B: coeus_ops::BackendOps<T> + Default> BackwardNode<T, B> for IndexSelectNode<T, B>
where
    B::DeviceBuffer<T>:
        coeus_core::CpuAddressableStorage<T> + coeus_core::CpuAddressableStorageMut<T>,
{
    fn op_name(&self) -> &'static str {
        "index_select"
    }
    fn output_grad(&self) -> &Arc<GradBuffer<T, B>> {
        &self.output_grad
    }
    fn inputs(&self) -> &[Var<T, B>] {
        &self.inputs
    }

    fn validate_saved_tensors(&self) -> Result<(), B::Error> {
        self.index_tensor.validate_snapshot(self.op_name())
    }

    fn backward(
        &self,
        grad_out: &Tensor<T, B>,
        input_grads: &[Option<Arc<GradBuffer<T, B>>>],
    ) -> Result<(), B::Error> {
        let backend = B::default();
        if let Some(Some(ref g)) = input_grads.first() {
            let indices = self.index_tensor.to_contiguous()?;
            let cotangent = grad_out.to_contiguous()?;
            let mut increment = Tensor::zeros_on(self.input_shape.as_slice(), &backend)?;
            adjoint::scatter_slices(
                &self.input_shape,
                self.dim,
                indices.as_slice(),
                cotangent.as_slice(),
                increment.as_mut_slice()?,
            );
            coeus_ops::add_assign(g.write(), &increment, &backend)?;
        }
        Ok(())
    }
}

/// Tracked index selection along `dim`.
///
/// `index` must be 1-D. Backward scatters (accumulates) output gradients
/// back to the selected input positions.
#[inline]
pub fn index_select<T: Scalar, B: coeus_ops::BackendOps<T> + Default>(
    input: &Var<T, B>,
    dim: usize,
    index: &Var<T, B>,
) -> Result<Var<T, B>, B::Error>
where
    B::DeviceBuffer<T>:
        coeus_core::CpuAddressableStorage<T> + coeus_core::CpuAddressableStorageMut<T>,
{
    let backend = B::default();
    let out_tensor = coeus_ops::index_select(&input.tensor, dim, &index.tensor, &backend)?;

    let requires_grad = crate::grad_mode::should_track_var(input);
    let grad = if requires_grad {
        Some(Arc::new(GradBuffer::new(Tensor::zeros_on(
            out_tensor.shape_cloned(),
            &backend,
        )?)))
    } else {
        None
    };
    let creator = if requires_grad {
        let node = IndexSelectNode {
            output_grad: grad.as_ref().expect("invariant: requires_grad gates both the Some(grad) construction above and this read").clone(),
            inputs: vec![input.clone()],
            index_tensor: index.tensor.clone(),
            dim,
            input_shape: input.tensor.shape().to_vec(),
        };
        Some(Arc::new(node) as Arc<dyn BackwardNode<T, B>>)
    } else {
        None
    };
    Ok(Var {
        tensor: out_tensor,
        grad,
        creator,
    })
}
