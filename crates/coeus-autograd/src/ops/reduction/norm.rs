//! All Euclidean entry points share one node. Preserve graph names, shape
//! checks and the scalar-power capability boundary of the general Lp API.
use crate::{BackwardNode, GradBuffer, Var};
use coeus_core::Float;
use coeus_ops::{reduction::EuclideanNorm, BackendOps, ScalarPowerOps};
use coeus_tensor::Tensor;
use std::sync::Arc;

struct NormNode<T: Float, B: BackendOps<T> + Default> {
    output_grad: Arc<GradBuffer<T, B>>,
    inputs: [Var<T, B>; 1],
    reduction: EuclideanNorm<T, B>,
    name: &'static str,
}

impl<T: Float, B: BackendOps<T> + Default> BackwardNode<T, B> for NormNode<T, B> {
    fn op_name(&self) -> &'static str {
        self.name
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
        let Some(Some(g)) = input_grads.first() else {
            return Ok(());
        };
        if self.inputs[0].tensor.numel() == 0 {
            return Ok(());
        }
        let backend = B::default();
        let local = self.reduction.pullback(grad_out, &backend)?;
        coeus_ops::add_assign(g.write(), &local, &backend)
    }
}

fn euclidean<T: Float, B: BackendOps<T> + Default>(
    a: &Var<T, B>,
    axis: Option<usize>,
    name: &'static str,
) -> Result<Var<T, B>, B::Error> {
    let backend = B::default();
    let reduction = EuclideanNorm::reduce(&a.tensor, axis, &backend)?;
    Var::from_tracked_op(
        reduction.value().clone(),
        crate::grad_mode::should_track_var(a),
        &backend,
        |output_grad| NormNode {
            output_grad,
            inputs: [a.clone()],
            reduction,
            name,
        },
    )
}

/// Tracked Euclidean norm over all elements, shape `[1]`. Its derivative
/// at a zero vector is defined to be the zero subgradient.
#[inline]
pub fn norm<T: Float + coeus_core::FloatElement + leto_ops::Scalar, B: BackendOps<T> + Default>(
    a: &Var<T, B>,
) -> Result<Var<T, B>, B::Error> {
    euclidean(a, None, "norm")
}

/// Non-Euclidean Lp norms share a broadcast adjoint for scalar and axis outputs.
struct NormPNode<T: Float, B: BackendOps<T> + Default> {
    output_grad: Arc<GradBuffer<T, B>>,
    inputs: [Var<T, B>; 1],
    p: T,
    norm_tensor: Tensor<T, B>,
    name: &'static str,
}

impl<T: Float, B: BackendOps<T> + ScalarPowerOps<T> + Default> BackwardNode<T, B>
    for NormPNode<T, B>
{
    fn op_name(&self) -> &'static str {
        self.name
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
        let backend = B::default();
        let Some(Some(g)) = input_grads.first() else {
            return Ok(());
        };
        let input = &self.inputs[0].tensor;
        let shape = input.shape_cloned();
        let ones = Tensor::full_on(shape.clone(), T::ONE, &backend)?;
        let zeros = Tensor::zeros_on(shape.clone(), &backend)?;
        let abs_x = coeus_ops::abs(input, &backend)?;
        let safe_abs = coeus_ops::where_cond(&abs_x, &abs_x, &ones, &backend)?;
        let abs_power = coeus_ops::pow_scalar(&safe_abs, self.p - T::ONE, &backend)?;

        let norm_broad = self.norm_tensor.broadcast(shape.clone());
        let safe_norm = coeus_ops::where_cond(&norm_broad, &norm_broad, &ones, &backend)?;
        let norm_factor = coeus_ops::pow_scalar(&safe_norm, T::ONE - self.p, &backend)?;
        let signed = coeus_ops::mul(&coeus_ops::sign(input, &backend)?, &abs_power, &backend)?;
        let scaled = coeus_ops::mul(&signed, &norm_factor, &backend)?;
        let grad_broad = grad_out.broadcast(shape);
        let local = coeus_ops::mul(&scaled, &grad_broad, &backend)?;
        let grad_t = coeus_ops::where_cond(input, &local, &zeros, &backend)?;
        let lock = g.write();
        coeus_ops::add_assign(lock, &grad_t, &backend)?;
        Ok(())
    }
}

fn tracked_order<T: Float, B: BackendOps<T> + ScalarPowerOps<T> + Default>(
    a: &Var<T, B>,
    p: T,
    axis: Option<usize>,
) -> Result<Var<T, B>, B::Error> {
    let name = if axis.is_some() {
        "norm_p_axis"
    } else {
        "norm_p"
    };
    if p == T::ONE + T::ONE {
        if let Some(d) = axis {
            assert!(d < a.tensor.ndim(), "norm_p_axis: axis {d} out of bounds");
            assert!(
                a.tensor.shape()[d] > 0,
                "norm_p_axis: axis {d} has zero elements"
            );
        } else {
            assert!(a.tensor.numel() > 0, "norm_p: empty tensor has no norm");
        }
        return euclidean(a, axis, name);
    }
    let backend = B::default();
    let norm_tensor = match axis {
        Some(d) => coeus_ops::norm_p_axis(&a.tensor, p, d, &backend)?,
        None => coeus_ops::norm_p_tensor(&a.tensor, p, &backend)?,
    };
    Var::from_tracked_op(
        norm_tensor.clone(),
        crate::grad_mode::should_track_var(a),
        &backend,
        |output_grad| NormPNode {
            output_grad,
            inputs: [a.clone()],
            p,
            norm_tensor,
            name,
        },
    )
}

/// Tracked Lp norm over all elements, output shape `[1]`.
#[inline]
pub fn norm_p<
    T: Float + coeus_core::FloatElement,
    B: BackendOps<T> + ScalarPowerOps<T> + Default,
>(
    a: &Var<T, B>,
    p: T,
) -> Result<Var<T, B>, B::Error> {
    tracked_order(a, p, None)
}

/// Tracked per-axis Lp norm, with a singleton reduced dimension.
#[inline]
pub fn norm_p_axis<T: Float, B: BackendOps<T> + ScalarPowerOps<T> + Default>(
    a: &Var<T, B>,
    p: T,
    axis: usize,
) -> Result<Var<T, B>, B::Error> {
    tracked_order(a, p, Some(axis))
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
