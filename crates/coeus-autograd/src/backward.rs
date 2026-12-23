use coeus_core::{Scalar, Storage};
use coeus_tensor::Tensor;

/// Reduce a broadcast gradient to match the original (smaller) input shape.
///
/// When an op broadcasts (e.g., `[3,1] + [1,4] → [3,4]`), the gradient
/// flowing back has shape `[3,4]` but the input's gradient should be `[3,1]`.
/// Broadcast axes are summed left-to-right, one [`coeus_ops::sum_axis`] call
/// per axis that actually needs reducing; a non-broadcast axis costs nothing.
///
/// The reduction predicate is evaluated against the running tensor rather than
/// precomputed into a side buffer. Empty reductions return zeros directly.
/// This is sound because `sum_axis` keeps the reduced axis at size 1: axis `d`
/// is only ever read before any reduction has touched index `d` or higher, so
/// its extent still equals the corresponding extent of the incoming gradient.
pub fn reduce_broadcast<
    T: Scalar,
    B: coeus_ops::ElementwiseOps<T> + coeus_ops::ReductionOps<T> + Default,
>(
    grad: Tensor<T, B>,
    target_shape: &[usize],
) -> Tensor<T, B> {
    let backend = B::default();
    let grad_ndim = grad.ndim();
    let target_ndim = target_shape.len();

    // Nothing to do if shapes already match.
    if grad.shape() == target_shape {
        return grad;
    }

    // Broadcasting a singleton to a zero-width axis is valid. The adjoint
    // sums over an empty set, including when the axis is a leading one.
    if grad.shape().contains(&0) {
        return Tensor::zeros_on(target_shape, &backend)
            .expect("invariant: broadcast operand shape was previously allocated");
    }

    // Leading extra dims (grad has more dims than target): reduce axes 0..extra_dims.
    let extra_dims = grad_ndim.saturating_sub(target_ndim);

    let mut current = grad;
    if current.ndim() > 2 && !current.is_contiguous() {
        if current.storage().try_as_slice().is_none()
            && current.ndim() <= 8
            && !current.shape().contains(&0)
        {
            let one = Tensor::full_on([1], T::ONE, &backend)
                .expect("invariant: unit scalar tensor allocation succeeds");
            current = coeus_ops::mul(&current, &one, &backend)
                .expect("invariant: contiguous broadcast gradient allocation succeeds");
        } else {
            current = current
                .to_contiguous_on(&backend)
                .expect("invariant: contiguous broadcast gradient allocation succeeds");
        }
    }

    // Sum out leading extra dims.  Each sum_axis collapses axis 0 and we must
    // then drop the kept-dim axis before proceeding, so we keep doing axis 0
    // while there are extra dims left (each sum reduces current ndim by 0 since
    // keep-dim is active; we reshape away the size-1 dim manually).
    for _ in 0..extra_dims {
        current = coeus_ops::sum_axis(&current, 0, &backend)
            .expect("invariant: broadcast reduction axis is validated");
        let new_shape = &current.shape()[1..];
        if new_shape.is_empty() {
            break;
        }
        current = current.reshape(new_shape);
    }

    // Sum out aligned broadcast dims. `sum_axis` keeps the reduced dimension at
    // size 1, so each target dimension still maps to the next axis position in
    // `current` after either branch.
    for (axis, &target_dim) in target_shape.iter().enumerate() {
        if axis >= current.ndim() {
            break;
        }
        if target_dim == 1 && current.shape()[axis] > 1 {
            current = coeus_ops::sum_axis(&current, axis, &backend)
                .expect("invariant: broadcast reduction axis is validated");
        }
    }

    // ── Final reshape to exact target ────────────────────────────────────────
    if current.shape() != target_shape {
        current = current.reshape(target_shape);
    }

    current
}

#[cfg(test)]
mod tests {
    use super::reduce_broadcast;
    use coeus_core::SequentialBackend;
    use coeus_tensor::Tensor;

    #[test]
    fn empty_broadcast_adjoint() -> Result<(), Box<dyn std::error::Error>> {
        for (source, target) in [
            (vec![2, 0], vec![2, 1]),
            (vec![0, 3], vec![3]),
            (vec![4, 2, 0], vec![1, 2, 1]),
        ] {
            let grad = Tensor::<f32, SequentialBackend>::zeros(source)?;
            let reduced = reduce_broadcast(grad, &target);
            assert_eq!(reduced.shape(), target.as_slice());
            assert!(reduced.as_slice().iter().all(|v| *v == 0.0));
        }
        Ok(())
    }
}
