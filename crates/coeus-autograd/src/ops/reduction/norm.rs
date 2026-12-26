// ── Autograd nodes: norm reductions (norm, norm_p, norm_p_axis) ──

use crate::grad_buffer::GradBuffer;
use crate::node::BackwardNode;
use crate::var::Var;
use coeus_core::{Float, Scalar};
use coeus_tensor::Tensor;
use std::sync::Arc;

// ── NormNode (L2 short-circuit) ────────────────────────────────────────────

/// Bespoke autograd node for `norm` (L2 norm over all elements, scalar output).
///
/// Forward: `y = sqrt(sum(x_i²))`, output shape `[1]`.
/// Backward: `∂y/∂x_i = x_i / y`, computed as tensor `div` + `mul` so all work
/// stays on the backend (no host-side copy).
pub struct NormNode<T: Scalar, B: coeus_ops::BackendOps<T> + Default> {
    pub output_grad: Arc<GradBuffer<T, B>>,
    pub inputs: Vec<Var<T, B>>,
    /// Input tensor saved for backward.
    pub input_tensor: Tensor<T, B>,
    /// Forward output (scalar norm as `[1]` tensor).
    pub norm_tensor: Tensor<T, B>,
}

impl<T: Float, B: coeus_ops::BackendOps<T> + Default> BackwardNode<T, B> for NormNode<T, B> {
    #[inline]
    fn op_name(&self) -> &'static str {
        "norm"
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
        self.norm_tensor.validate_snapshot(self.op_name())
    }

    fn backward(
        &self,
        grad_out: &Tensor<T, B>,
        input_grads: &[Option<Arc<GradBuffer<T, B>>>],
    ) -> Result<(), B::Error> {
        let backend = B::default();
        let Some(Some(ref g)) = input_grads.first() else {
            return Ok(());
        };

        let norm_broad = self.norm_tensor.broadcast(self.input_tensor.shape_cloned());
        let scale = coeus_ops::div(grad_out, &norm_broad, &backend)?;
        let grad_in = coeus_ops::mul(&scale, &self.input_tensor, &backend)?;

        let lock = g.write();
        coeus_ops::add_assign(lock, &grad_in, &backend)?;
        Ok(())
    }
}

/// Tracked L2 norm over all elements, output shape `[1]`.
///
/// Forward uses the efficient `mul` + `sum` + `sqrt` backend path (no
/// host-side fold). Backward: `∂y/∂x_i = x_i / y`.
#[inline]
pub fn norm<
    T: Float + coeus_core::FloatElement + leto_ops::Scalar,
    B: coeus_ops::BackendOps<T> + Default,
>(
    a: &Var<T, B>,
) -> Result<Var<T, B>, B::Error> {
    let backend = B::default();
    let norm_val = coeus_ops::norm(&a.tensor, &backend)?;
    let out_tensor = Tensor::full_on([1], norm_val, &backend)?;

    let requires_grad = crate::grad_mode::should_track_var(a);
    let grad = if requires_grad {
        Some(Arc::new(GradBuffer::new(Tensor::zeros_on(
            out_tensor.shape_cloned(),
            &backend,
        )?)))
    } else {
        None
    };

    let creator = requires_grad.then(|| {
        let output_grad = grad.as_ref().expect("invariant: requires_grad gates both the Some(grad) construction above and this read").clone();
        Arc::new(NormNode {
            output_grad,
            inputs: vec![a.clone()],
            input_tensor: a.tensor.clone(),
            norm_tensor: out_tensor.clone(),
        }) as Arc<dyn BackwardNode<T, B>>
    });
    Ok(Var {
        tensor: out_tensor,
        grad,
        creator,
    })
}

// ── NormPNode (general Lp norm, scalar output) ─────────────────────────────

/// Bespoke autograd node for `norm_p` (general Lp norm, scalar `[1]` output).
///
/// Forward: `y = (Σ|xᵢ|^p)^(1/p)`, output shape `[1]`.
/// Backward: `∂y/∂x_i = y^(1-p) * |xᵢ|^(p-1) * sign(xᵢ)`, composed from
/// provider-resident scalar-power and elementwise operations.
pub struct NormPNode<T: Scalar, B: coeus_ops::BackendOps<T> + Default> {
    pub output_grad: Arc<GradBuffer<T, B>>,
    pub inputs: Vec<Var<T, B>>,
    pub input_tensor: Tensor<T, B>,
    pub p: T,
    /// Provider-resident scalar norm output.
    pub norm_tensor: Tensor<T, B>,
}

impl<T: Float, B: coeus_ops::BackendOps<T> + coeus_ops::ScalarPowerOps<T> + Default>
    BackwardNode<T, B> for NormPNode<T, B>
{
    #[inline]
    fn op_name(&self) -> &'static str {
        "norm_p"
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
        self.norm_tensor.validate_snapshot(self.op_name())
    }

    fn backward(
        &self,
        grad_out: &Tensor<T, B>,
        input_grads: &[Option<Arc<GradBuffer<T, B>>>],
    ) -> Result<(), B::Error> {
        let backend = B::default();
        let Some(Some(ref g)) = input_grads.first() else {
            return Ok(());
        };

        let shape = self.input_tensor.shape_cloned();
        let ones = Tensor::full_on(shape.clone(), T::ONE, &backend)?;
        let zeros = Tensor::zeros_on(shape.clone(), &backend)?;
        let abs_x = coeus_ops::abs(&self.input_tensor, &backend)?;
        let safe_abs = coeus_ops::where_cond(&abs_x, &abs_x, &ones, &backend)?;
        let abs_power = coeus_ops::pow_scalar(&safe_abs, self.p - T::ONE, &backend)?;

        let norm_broad = self.norm_tensor.broadcast(shape.clone());
        let safe_norm = coeus_ops::where_cond(&norm_broad, &norm_broad, &ones, &backend)?;
        let norm_factor = coeus_ops::pow_scalar(&safe_norm, T::ONE - self.p, &backend)?;
        let signed = coeus_ops::mul(
            &coeus_ops::sign(&self.input_tensor, &backend)?,
            &abs_power,
            &backend,
        )?;
        let scaled = coeus_ops::mul(&signed, &norm_factor, &backend)?;
        let grad_broad = grad_out.broadcast(shape);
        let local = coeus_ops::mul(&scaled, &grad_broad, &backend)?;
        let grad_t = coeus_ops::where_cond(&self.input_tensor, &local, &zeros, &backend)?;
        let lock = g.write();
        coeus_ops::add_assign(lock, &grad_t, &backend)?;
        Ok(())
    }
}

/// Tracked general Lp norm over all elements, output shape `[1]`.
///
/// Matches `coeus_ops::norm_p` but returns a `[1]` tensor for autograd.
#[inline]
pub fn norm_p<
    T: Float + coeus_core::FloatElement,
    B: coeus_ops::BackendOps<T> + coeus_ops::ScalarPowerOps<T> + Default,
>(
    a: &Var<T, B>,
    p: T,
) -> Result<Var<T, B>, B::Error> {
    let backend = B::default();
    let out_tensor = coeus_ops::norm_p_tensor(&a.tensor, p, &backend)?;

    let requires_grad = crate::grad_mode::should_track_var(a);
    let grad = if requires_grad {
        Some(Arc::new(GradBuffer::new(Tensor::zeros_on(
            out_tensor.shape_cloned(),
            &backend,
        )?)))
    } else {
        None
    };

    let creator = requires_grad.then(|| {
        let output_grad = grad.as_ref().expect("invariant: requires_grad gates both the Some(grad) construction above and this read").clone();
        Arc::new(NormPNode {
            output_grad,
            inputs: vec![a.clone()],
            input_tensor: a.tensor.clone(),
            p,
            norm_tensor: out_tensor.clone(),
        }) as Arc<dyn BackwardNode<T, B>>
    });
    Ok(Var {
        tensor: out_tensor,
        grad,
        creator,
    })
}

// ── NormPAxisNode (per-axis Lp norm) ───────────────────────────────────────

/// Bespoke autograd node for `norm_p_axis`.
///
/// Forward: per-axis `(Σ|xⱼₖ|^p)^(1/p)` where `k` indexes the reduced axis.
/// Backward: `∂yⱼ/∂xⱼₖ = yⱼ^(1-p) * |xⱼₖ|^(p-1) * sign(xⱼₖ)`, composed from
/// provider-resident scalar-power and elementwise operations.
pub struct NormPAxisNode<T: Scalar, B: coeus_ops::BackendOps<T> + Default> {
    pub output_grad: Arc<GradBuffer<T, B>>,
    pub inputs: Vec<Var<T, B>>,
    pub input_tensor: Tensor<T, B>,
    pub p: T,
    /// Forward output tensor (norm values, axis dim = 1).
    pub norm_tensor: Tensor<T, B>,
}

impl<T: Float, B: coeus_ops::BackendOps<T> + coeus_ops::ScalarPowerOps<T> + Default>
    BackwardNode<T, B> for NormPAxisNode<T, B>
{
    #[inline]
    fn op_name(&self) -> &'static str {
        "norm_p_axis"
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
        self.norm_tensor.validate_snapshot(self.op_name())
    }

    fn backward(
        &self,
        grad_out: &Tensor<T, B>,
        input_grads: &[Option<Arc<GradBuffer<T, B>>>],
    ) -> Result<(), B::Error> {
        let backend = B::default();
        let Some(Some(ref g)) = input_grads.first() else {
            return Ok(());
        };

        let shape = self.input_tensor.shape_cloned();
        let ones = Tensor::full_on(shape.clone(), T::ONE, &backend)?;
        let zeros = Tensor::zeros_on(shape.clone(), &backend)?;
        let abs_x = coeus_ops::abs(&self.input_tensor, &backend)?;
        let safe_abs = coeus_ops::where_cond(&abs_x, &abs_x, &ones, &backend)?;
        let abs_power = coeus_ops::pow_scalar(&safe_abs, self.p - T::ONE, &backend)?;

        let norm_broad = self.norm_tensor.broadcast(shape.clone());
        let safe_norm = coeus_ops::where_cond(&norm_broad, &norm_broad, &ones, &backend)?;
        let norm_factor = coeus_ops::pow_scalar(&safe_norm, T::ONE - self.p, &backend)?;
        let signed = coeus_ops::mul(
            &coeus_ops::sign(&self.input_tensor, &backend)?,
            &abs_power,
            &backend,
        )?;
        let scaled = coeus_ops::mul(&signed, &norm_factor, &backend)?;
        let grad_broad = grad_out.broadcast(shape.clone());
        let local = coeus_ops::mul(&scaled, &grad_broad, &backend)?;
        let grad_t = coeus_ops::where_cond(&self.input_tensor, &local, &zeros, &backend)?;
        let lock = g.write();
        coeus_ops::add_assign(lock, &grad_t, &backend)?;
        Ok(())
    }
}

/// Tracked per-axis Lp norm, output has `axis` reduced to size 1.
#[inline]
pub fn norm_p_axis<
    T: Float,
    B: coeus_ops::BackendOps<T> + coeus_ops::ScalarPowerOps<T> + Default,
>(
    a: &Var<T, B>,
    p: T,
    axis: usize,
) -> Result<Var<T, B>, B::Error> {
    let backend = B::default();
    let out_tensor = coeus_ops::norm_p_axis(&a.tensor, p, axis, &backend)?;

    let requires_grad = crate::grad_mode::should_track_var(a);
    let grad = if requires_grad {
        Some(Arc::new(GradBuffer::new(Tensor::zeros_on(
            out_tensor.shape_cloned(),
            &backend,
        )?)))
    } else {
        None
    };

    let creator = requires_grad.then(|| {
        let output_grad = grad.as_ref().expect("invariant: requires_grad gates both the Some(grad) construction above and this read").clone();
        Arc::new(NormPAxisNode {
            output_grad,
            inputs: vec![a.clone()],
            input_tensor: a.tensor.clone(),
            p,
            norm_tensor: out_tensor.clone(),
        }) as Arc<dyn BackwardNode<T, B>>
    });
    Ok(Var {
        tensor: out_tensor,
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
    fn norm_forward_matches_reference() {
        let input = var_from(&[3.0, -4.0, 12.0]);
        let norm = norm(&input).expect("invariant: test operation succeeds");
        assert_eq!(norm.tensor.shape(), &[1]);
        // sqrt(9 + 16 + 144) = sqrt(169) = 13.
        assert!((norm.tensor.as_slice()[0] - 13.0).abs() < 1e-12);
    }

    #[test]
    fn norm_p_forward_matches_reference_for_p1_and_p3() {
        let input = var_from(&[2.0, -3.0, 4.0]);
        // p = 1: |2| + |3| + |4| = 9.
        let p1 = norm_p(&input, 1.0).expect("invariant: test operation succeeds");
        assert!((p1.tensor.as_slice()[0] - 9.0).abs() < 1e-12);
        // p = 3: (8 + 27 + 64)^(1/3) = 99^(1/3).
        let p3 = norm_p(&input, 3.0).expect("invariant: test operation succeeds");
        let expected = 99.0_f64.powf(1.0 / 3.0);
        assert!((p3.tensor.as_slice()[0] - expected).abs() < 1e-9);
    }

    #[test]
    fn norm_p_backward_matches_analytic_gradient() {
        // x = [3, -4, 12], p = 2 → ||x|| = 13.
        // d/dx ||x||_2 = x / ||x||.
        let input = var_from(&[3.0, -4.0, 12.0]);
        let norm = norm_p(&input, 2.0).expect("invariant: test operation succeeds");
        norm.backward().expect("invariant: backward completes");
        let grad = input.grad().expect("input must receive a gradient");
        let expected = [3.0 / 13.0, -4.0 / 13.0, 12.0 / 13.0];
        for (i, (&g, &e)) in grad.as_slice().iter().zip(expected.iter()).enumerate() {
            assert!(
                (g - e).abs() < 1e-12,
                "norm_p p=2 grad[{i}]: got {g}, expected {e}"
            );
        }
    }

    #[test]
    fn norm_p_p3_backward_matches_analytic_gradient() {
        // Renamed from `..._matches_numeric_gradient`, which it never was: the
        // body below is a closed form typed in by hand, with no perturbation of
        // the input and no finite difference anywhere in it. The name made the
        // test read as an independent numeric oracle to anyone grepping for
        // finite-difference coverage. The real numeric check is the separate
        // `norm_p_p3_backward_matches_finite_differences` below; this one keeps
        // the analytic oracle under an honest name.
        //
        // x = [2, -3, 4], p = 3, ||x||_3 = 99^(1/3).
        // d/dx = sign(x)·|x|^2·norm^(1-3).
        let input = var_from(&[2.0, -3.0, 4.0]);
        let norm = norm_p(&input, 3.0).expect("invariant: test operation succeeds");
        norm.backward().expect("invariant: backward completes");
        let grad = input.grad().expect("input must receive a gradient");
        let norm_val = 99.0_f64.powf(1.0 / 3.0);
        let expected = [
            4.0 * norm_val.powf(-2.0),
            -9.0 * norm_val.powf(-2.0),
            16.0 * norm_val.powf(-2.0),
        ];
        for (i, (&g, &e)) in grad.as_slice().iter().zip(expected.iter()).enumerate() {
            assert!(
                (g - e).abs() < 1e-9,
                "norm_p p=3 grad[{i}]: got {g}, expected {e}"
            );
        }
    }

    #[test]
    fn norm_p_p3_backward_matches_finite_differences() {
        // The oracle the renamed test above only claimed to be: the gradient is
        // reconstructed from forward evaluations of `norm_p` alone, so it is
        // independent of both the backward implementation and of the
        // sign(x)·|x|^(p-1)·norm^(1-p) derivation asserted there. Agreement
        // between the two is then real corroboration rather than one author's
        // algebra checked against itself.
        //
        // `norm_p` already reduces to a scalar, so no output weighting is
        // needed and the gradient is nowhere near zero. Mixed signs keep the
        // sign(x) factor in the comparison.
        let input = Tensor::<f64, MoiraiBackend>::from_slice([3], &[2.0, -3.0, 4.0])
            .expect("invariant: test backend operation succeeds");

        crate::gradcheck::gradcheck(&[input], |v| {
            norm_p(&v[0], 3.0).expect("invariant: test operation succeeds")
        })
        .expect("norm_p p=3 backward must match central differences");
    }

    #[test]
    fn norm_p_axis_forward_and_backward_preserve_axis() {
        // Matrix [[1, 2], [3, 4]] with p = 2 along axis 0:
        // slice 0: sqrt(1 + 9) = sqrt(10); slice 1: sqrt(4 + 16) = sqrt(20).
        let base = Tensor::<f64, MoiraiBackend>::from_slice([2, 2], &[1.0, 2.0, 3.0, 4.0])
            .expect("invariant: test backend operation succeeds");
        let input = Var::new(base, true).expect("invariant: test backend operation succeeds");
        let norm = norm_p_axis(&input, 2.0, 0).expect("invariant: test operation succeeds");
        assert_eq!(norm.tensor.shape(), &[1, 2]);
        assert!((norm.tensor.as_slice()[0] - 10.0_f64.sqrt()).abs() < 1e-12);
        assert!((norm.tensor.as_slice()[1] - 20.0_f64.sqrt()).abs() < 1e-12);

        norm.backward().expect("invariant: axis backward completes");
        let grad = input.grad().expect("input must receive a gradient");
        // d/dx_ij = x_ij / slice_norm_j.
        let expected = [
            1.0 / 10.0_f64.sqrt(),
            2.0 / 20.0_f64.sqrt(),
            3.0 / 10.0_f64.sqrt(),
            4.0 / 20.0_f64.sqrt(),
        ];
        for (i, (&g, &e)) in grad.as_slice().iter().zip(expected.iter()).enumerate() {
            assert!(
                (g - e).abs() < 1e-12,
                "norm_p_axis grad[{i}]: got {g}, expected {e}"
            );
        }
    }

    #[test]
    #[should_panic(expected = "finite positive")]
    fn norm_p_panics_on_zero_ord() {
        let input = var_from(&[1.0, 2.0]);
        let _ = norm_p(&input, 0.0).expect("invariant: test operation succeeds");
    }

    #[test]
    #[should_panic(expected = "finite positive")]
    fn norm_p_panics_on_non_finite_ord() {
        let input = var_from(&[1.0, 2.0]);
        let _ = norm_p(&input, f64::NAN).expect("invariant: test operation succeeds");
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn norm_p_axis_panics_on_bad_axis() {
        let input = var_from(&[1.0, 2.0]);
        let _ = norm_p_axis(&input, 2.0, 3).expect("invariant: test operation succeeds");
    }
}
