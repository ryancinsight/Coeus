use crate::grad_buffer::GradBuffer;
use crate::node::BackwardNode;
use crate::var::Var;
use coeus_core::{Float, Scalar};
use coeus_tensor::Tensor;
use std::sync::Arc;

/// Autograd node for KL divergence loss.
///
/// Computes `mean(target * (log(target) - input))` where `input` holds
/// log-probabilities and `target` holds probabilities. The gradient w.r.t.
/// `input` is `-target / N * grad_out` per element. Forward and backward stay
/// on the selected provider; the node retains the provider-resident target
/// tensor rather than a host `Vec<T>` payload.
pub struct KlDivLossNode<T: Scalar, B: coeus_ops::BackendOps<T> + Default> {
    /// Accumulated gradient buffer for the output of this node.
    pub output_grad: Arc<GradBuffer<T, B>>,
    /// Input variables tracked for backward propagation.
    pub inputs: Vec<Var<T, B>>,
    /// Provider-resident target probabilities, saved for backward.
    pub target_saved: Tensor<T, B>,
    /// Original input shape for backward gradient materialization.
    pub input_shape: Vec<usize>,
    /// Number of elements in the loss reduction.
    pub n: usize,
    /// Provider-resident mean scale `1 / element_count`.
    pub mean_scale: Tensor<T, B>,
}

impl<T: Float + coeus_core::FloatElement, B: coeus_ops::BackendOps<T> + Default> BackwardNode<T, B>
    for KlDivLossNode<T, B>
{
    fn op_name(&self) -> &'static str {
        "kl_divergence"
    }
    fn output_grad(&self) -> &Arc<GradBuffer<T, B>> {
        &self.output_grad
    }
    fn inputs(&self) -> &[Var<T, B>] {
        &self.inputs
    }

    fn validate_saved_tensors(&self) -> Result<(), B::Error> {
        self.target_saved.validate_snapshot(self.op_name())
    }

    fn backward(
        &self,
        grad_out: &Tensor<T, B>,
        input_grads: &[Option<Arc<GradBuffer<T, B>>>],
    ) -> Result<(), B::Error> {
        let backend = B::default();
        let scale = coeus_ops::mul(grad_out, &self.mean_scale, &backend)?;
        if let Some(Some(ref g)) = input_grads.first() {
            // d(loss)/d(input_i) = -target_i / N * grad_out
            let d_input = coeus_ops::mul(
                &coeus_ops::neg(&self.target_saved, &backend)?,
                &scale,
                &backend,
            )?;
            coeus_ops::add_assign(g.write(), &d_input, &backend)?;
        }
        if let Some(Some(g)) = input_grads.get(1) {
            // For nonzero seeds retain log(0) in the product rule. For a
            // zero seed the weighted loss is constant, so shift the log
            // argument by one to keep it finite before multiplying by zero.
            let zero = Tensor::zeros_on([1], &backend)?;
            let zero_seed = coeus_ops::eq(grad_out, &zero, &backend)?;
            let log_arg = coeus_ops::add(&self.target_saved, &zero_seed, &backend)?;
            let log_p = coeus_ops::log(&log_arg, &backend)?;
            let log_ratio = coeus_ops::sub(&log_p, &self.inputs[0].tensor, &backend)?;
            let one = Tensor::full_on([1], T::ONE, &backend)?;
            let slope = coeus_ops::add(&log_ratio, &one, &backend)?;
            let d_target = coeus_ops::mul(&slope, &scale, &backend)?;
            coeus_ops::add_assign(g.write(), &d_target, &backend)?;
        }
        Ok(())
    }
}

/// Tracked KL Divergence loss (PyTorch `F.kl_div` with `reduction='mean'`).
///
/// `input`: log-probabilities (log Q), `target`: probabilities (P).
/// Computes `mean(target * (log(target) - input))` with the `target == 0`
/// term taken as `0` by convention (`0 * log(0) = 0`). The complete forward
/// and backward computation stays on the selected provider; no input-sized
/// host staging occurs.
///
/// Either input can request gradients. For positive `P` the target derivative
/// is `(1 + log(P) - input) / N`. At zero mass and finite `input`, the right
/// difference quotient `(log(h) - input) / N` tends to negative infinity.
/// A zero upstream seed contributes zero even at this boundary.
///
/// Returns a scalar Var (shape `[1]`).
pub fn kl_divergence<T: coeus_core::FloatElement + Float, B: coeus_ops::BackendOps<T> + Default>(
    input: &Var<T, B>,
    target: &Var<T, B>,
) -> Result<Var<T, B>, B::Error> {
    let backend = B::default();
    let n = input.tensor.numel();
    let input_shape = input.tensor.shape().to_vec();
    assert_eq!(
        target.tensor.numel(),
        n,
        "input and target must have the same number of elements"
    );
    assert_eq!(
        target.tensor.shape(),
        input.tensor.shape(),
        "input and target must have the same shape"
    );

    // loss = mean(target * (log(target) - input)), with the target == 0 term
    // taken as 0 by convention. All on-provider. `log(target)` is evaluated
    // on a safe copy (0 → 1) so no -inf lane exists; the original target
    // (0 at those positions) zeroes the term, avoiding `0 * -inf = NaN`.
    let ones = Tensor::full_on(target.tensor.shape_cloned(), T::ONE, &backend)?;
    let zeros = Tensor::zeros_on(target.tensor.shape_cloned(), &backend)?;
    let zero_mask = coeus_ops::eq(&target.tensor, &zeros, &backend)?;
    let safe_target = coeus_ops::where_cond(&zero_mask, &ones, &target.tensor, &backend)?;
    let log_target = coeus_ops::log(&safe_target, &backend)?;
    let diff = coeus_ops::sub(&log_target, &input.tensor, &backend)?;
    let term = coeus_ops::mul(&target.tensor, &diff, &backend)?;
    let loss = coeus_ops::mean_axis(&term.reshape([n]), 0, &backend)?;

    let requires_grad =
        crate::grad_mode::should_track_var(input) || crate::grad_mode::should_track_var(target);
    let grad = if requires_grad {
        Some(Arc::new(GradBuffer::new(Tensor::zeros_on([1], &backend)?)))
    } else {
        None
    };
    let mean_scale = Tensor::full_on(
        [1],
        <T as coeus_core::FloatElement>::from_count_reciprocal(n),
        &backend,
    )?;
    let creator = grad.as_ref().cloned().map(|output_grad| {
        let node = KlDivLossNode {
            output_grad,
            inputs: vec![input.clone(), target.clone()],
            target_saved: target.tensor.clone(),
            input_shape,
            n,
            mean_scale,
        };
        Arc::new(node) as Arc<dyn BackwardNode<T, B>>
    });
    Ok(Var {
        tensor: loss,
        grad,
        creator,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use coeus_core::MoiraiBackend;

    fn var_from(data: &[f64]) -> Var<f64, MoiraiBackend> {
        Var::new(
            Tensor::<f64, MoiraiBackend>::from_slice([data.len()], data)
                .expect("invariant: test backend operation succeeds"),
            true,
        )
        .expect("invariant: test backend operation succeeds")
    }

    #[test]
    fn kl_div_forward_matches_reference() {
        // target = [0.5, 0.0, 0.25], input (log-probabilities) = [-1, 0, -2]:
        //   term0 = 0.5 * (log(0.5) - (-1))
        //   term1 = 0 (target == 0 convention)
        //   term2 = 0.25 * (log(0.25) - (-2))
        let target = var_from(&[0.5, 0.0, 0.25]);
        let input = var_from(&[-1.0, 0.0, -2.0]);
        let loss = kl_divergence(&input, &target).expect("invariant: test operation succeeds");
        let expected = (0.5 * (0.5_f64.ln() + 1.0) + 0.25 * (0.25_f64.ln() + 2.0)) / 3.0;
        assert_eq!(loss.tensor.shape(), &[1]);
        assert!((loss.tensor.as_slice()[0] - expected).abs() < 1e-12);
    }

    #[test]
    fn kl_div_backward_matches_analytic_gradient() {
        // d/dinput = -target / n.
        let target = var_from(&[0.5, 0.0, 0.25]);
        let input = var_from(&[-1.0, 0.0, -2.0]);
        let loss = kl_divergence(&input, &target).expect("invariant: test operation succeeds");
        loss.backward().expect("invariant: backward completes");
        let grad = input.grad().expect("input must receive a gradient");
        let expected = [-0.5 / 3.0, 0.0 / 3.0, -0.25 / 3.0];
        for (i, (&g, &e)) in grad.as_slice().iter().zip(expected.iter()).enumerate() {
            assert!(
                (g - e).abs() < 1e-12,
                "kl_div grad[{i}]: got {g}, expected {e}"
            );
        }
    }

    #[test]
    #[should_panic(expected = "same number of elements")]
    fn kl_div_rejects_element_mismatch() {
        let target = var_from(&[0.5, 0.5]);
        let input = var_from(&[-1.0]);
        let _ = kl_divergence(&input, &target).expect("invariant: test operation succeeds");
    }
}
