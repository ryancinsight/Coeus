// ── Embedding autograd operator ──

use crate::grad_buffer::GradBuffer;
use crate::node::BackwardNode;
use crate::var::Var;
use coeus_core::Scalar;
use coeus_tensor::Tensor;
use std::sync::Arc;

/// Autograd node for tracking embedding lookup operations.
pub struct EmbeddingNode<T: Scalar, I: Scalar, B: coeus_ops::BackendOps<T> + Default> {
    /// Accumulated gradient buffer for the output of this node.
    pub output_grad: Arc<GradBuffer<T, B>>,
    /// Input variables tracked for backward propagation.
    pub inputs: Vec<Var<T, B>>,
    /// Index tensor used for the embedding lookup.
    pub indices: Tensor<I, B>,
    /// Number of embedding rows in the weight table.
    pub num_embeddings: usize,
    /// Optional padding index whose gradient is zeroed.
    pub padding_idx: Option<usize>,
}

impl<T: Scalar, I: Scalar, B: coeus_ops::BackendOps<T> + Default> BackwardNode<T, B>
    for EmbeddingNode<T, I, B>
where
    I: Send + Sync + 'static,
{
    #[inline]
    fn op_name(&self) -> &'static str {
        "embedding"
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
        self.indices.validate_snapshot(self.op_name())
    }

    #[inline]
    fn backward(
        &self,
        grad_out: &Tensor<T, B>,
        input_grads: &[Option<Arc<GradBuffer<T, B>>>],
    ) -> Result<(), B::Error> {
        let backend = B::default();
        if let Some(Some(ref gw)) = input_grads.first() {
            let gw_update = coeus_ops::embedding_backward_with_padding_idx(
                grad_out,
                &self.indices,
                self.num_embeddings,
                self.padding_idx,
                &backend,
            )?;
            let gl = gw.write();
            coeus_ops::add_assign(gl, &gw_update, &backend)?;
        }
        Ok(())
    }
}

/// Tracked embedding lookup operation.
pub fn embedding<T: Scalar, I: Scalar + 'static, B: coeus_ops::BackendOps<T> + Default>(
    weight: &Var<T, B>,
    indices: &Tensor<I, B>,
) -> Result<Var<T, B>, B::Error> {
    embedding_with_padding_idx(weight, indices, None)
}

/// Tracked embedding lookup operation with an optional padding row whose
/// gradient is forced to zero during backward.
pub fn embedding_with_padding_idx<
    T: Scalar,
    I: Scalar + 'static,
    B: coeus_ops::BackendOps<T> + Default,
>(
    weight: &Var<T, B>,
    indices: &Tensor<I, B>,
    padding_idx: Option<usize>,
) -> Result<Var<T, B>, B::Error> {
    let backend = B::default();
    let out_tensor = coeus_ops::embedding(&weight.tensor, indices, &backend)?;
    let requires_grad = crate::grad_mode::should_track_var(weight);

    let grad = if requires_grad {
        Some(Arc::new(GradBuffer::new(Tensor::zeros_on(
            out_tensor.shape_cloned(),
            &backend,
        )?)))
    } else {
        None
    };

    let creator = if requires_grad {
        let output_grad = grad.as_ref().expect("invariant: requires_grad gates both the Some(grad) construction above and this read").clone();
        let inputs = vec![weight.clone()];
        let indices_clone = indices.clone();
        let num_embeddings = weight.tensor.shape()[0];

        let node = EmbeddingNode {
            output_grad,
            inputs,
            indices: indices_clone,
            num_embeddings,
            padding_idx,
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

/// Autograd node for device-resident `u32` embedding lookups backed by
/// [`coeus_ops::EmbeddingOps`].
pub struct EmbeddingDeviceNode<
    T: Scalar,
    B: coeus_ops::BackendOps<T> + coeus_ops::EmbeddingOps<T> + Default,
> where
    B::Error: From<coeus_core::BackendError>,
{
    /// Accumulated gradient buffer for the output of this node.
    pub output_grad: Arc<GradBuffer<T, B>>,
    /// Input variables tracked for backward propagation.
    pub inputs: Vec<Var<T, B>>,
    /// Device-resident `u32` index tensor used for the lookup.
    pub indices: Tensor<u32, B>,
    /// Number of embedding rows in the weight table.
    pub num_embeddings: usize,
    /// Optional padding index whose gradient is zeroed.
    pub padding_idx: Option<usize>,
    /// True only when constructed by [`embedding_device`] after checked forward
    /// index & padding validation succeeded.
    pub(crate) indices_validated: bool,
}

impl<T: Scalar, B: coeus_ops::BackendOps<T> + coeus_ops::EmbeddingOps<T> + Default>
    BackwardNode<T, B> for EmbeddingDeviceNode<T, B>
where
    B::Error: From<coeus_core::BackendError>,
{
    #[inline]
    fn op_name(&self) -> &'static str {
        "embedding_device"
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
        self.indices.validate_snapshot(self.op_name())
    }

    #[inline]
    fn backward(
        &self,
        grad_out: &Tensor<T, B>,
        input_grads: &[Option<Arc<GradBuffer<T, B>>>],
    ) -> Result<(), B::Error> {
        let backend = B::default();
        if let Some(Some(ref gw)) = input_grads.first() {
            let gw_update = if self.indices_validated {
                coeus_ops::embedding_backward_on_device_unchecked(
                    grad_out,
                    &self.indices,
                    self.num_embeddings,
                    self.padding_idx,
                    &backend,
                )?
            } else {
                coeus_ops::embedding_backward_on_device(
                    grad_out,
                    &self.indices,
                    self.num_embeddings,
                    self.padding_idx,
                    &backend,
                )?
            };
            let gl = gw.write();
            coeus_ops::add_assign(gl, &gw_update, &backend)?;
        }
        Ok(())
    }
}

/// Device-resident tracked embedding lookup using `u32` indices and
/// [`coeus_ops::EmbeddingOps`].
///
/// # Errors
///
/// Returns a backend error if `weight` is not rank-2, any index is out of
/// range, or backend dispatch fails.
pub fn embedding_device<
    T: Scalar,
    B: coeus_ops::BackendOps<T> + coeus_ops::EmbeddingOps<T> + Default,
>(
    weight: &Var<T, B>,
    indices: &Tensor<u32, B>,
    padding_idx: Option<usize>,
) -> Result<Var<T, B>, B::Error>
where
    B::Error: From<coeus_core::BackendError>,
{
    let backend = B::default();
    let out_tensor = coeus_ops::embedding_on_device(&weight.tensor, indices, &backend)?;
    let num_embeddings = weight.tensor.shape()[0];
    if let Some(pad) = padding_idx {
        if pad >= num_embeddings {
            return Err(coeus_core::BackendError::IndexOutOfRange {
                operation: "embedding_device",
                position: 0,
                index: pad,
                bound: num_embeddings,
            }
            .into());
        }
    }
    let requires_grad = crate::grad_mode::should_track_var(weight);

    let grad = if requires_grad {
        Some(Arc::new(GradBuffer::new(Tensor::zeros_on(
            out_tensor.shape_cloned(),
            &backend,
        )?)))
    } else {
        None
    };

    let creator = if requires_grad {
        let output_grad = grad
            .as_ref()
            .expect("invariant: requires_grad gates both the Some(grad) construction above and this read")
            .clone();
        let node = EmbeddingDeviceNode {
            output_grad,
            inputs: vec![weight.clone()],
            indices: indices.clone(),
            num_embeddings,
            padding_idx,
            indices_validated: true,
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

#[cfg(test)]
mod tests {
    use super::*;
    use coeus_core::SequentialBackend;

    #[test]
    fn embedding_device_rejects_out_of_bounds_padding_idx_under_no_grad() {
        let _guard = crate::no_grad_guard();
        let backend = SequentialBackend::new();
        let weight = Var::new(
            Tensor::<f32, SequentialBackend>::zeros_on([3, 4], &backend)
                .expect("invariant: test tensor allocation succeeds"),
            false,
        )
        .expect("invariant: test var allocation succeeds");
        let indices = Tensor::<u32, SequentialBackend>::from_slice_on([2], &[0u32, 1], &backend)
            .expect("invariant: test tensor allocation succeeds");
        assert!(embedding_device(&weight, &indices, Some(3)).is_err());
    }

    #[test]
    fn embedding_device_backward_respects_indices_validated_guard() {
        let backend = SequentialBackend::new();
        let weight = Var::new(
            Tensor::<f32, SequentialBackend>::from_slice_on(
                [3, 2],
                &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                &backend,
            )
            .expect("invariant: test tensor allocation succeeds"),
            true,
        )
        .expect("invariant: test var allocation succeeds");
        let valid_idx =
            Tensor::<u32, SequentialBackend>::from_slice_on([3], &[2u32, 0, 2], &backend)
                .expect("invariant: test tensor allocation succeeds");
        let out = embedding_device(&weight, &valid_idx, Some(0)).expect("forward");
        let grad_seed = Tensor::<f32, SequentialBackend>::from_slice_on(
            [3, 2],
            &[1.0, 1.0, 9.0, 9.0, 2.0, 3.0],
            &backend,
        )
        .expect("invariant: test tensor allocation succeeds");
        out.backward_with_seed(grad_seed.clone()).expect("backward");
        assert_eq!(
            weight.grad().expect("weight grad").as_slice(),
            &[0.0, 0.0, 0.0, 0.0, 3.0, 4.0]
        );

        // Manually constructed node with `indices_validated: false` MUST take the checked path.
        let oob_idx =
            Tensor::<u32, SequentialBackend>::from_slice_on([3], &[0u32, 99, 1], &backend)
                .expect("invariant: test tensor allocation succeeds");
        let w2 = Var::new(weight.tensor.clone(), true).expect("w2");
        let node = EmbeddingDeviceNode {
            output_grad: Arc::new(GradBuffer::new(grad_seed.clone())),
            inputs: vec![w2.clone()],
            indices: oob_idx,
            num_embeddings: 3,
            padding_idx: None,
            indices_validated: false,
        };
        node.backward(&grad_seed, std::slice::from_ref(&w2.grad))
            .expect_err("unvalidated EmbeddingDeviceNode must reject OOB indices");
    }
}
