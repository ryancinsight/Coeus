//! WGSL expression fragments for Hephaestus Metal and WGPU fusion.
//! Hephaestus owns compilation, layout checks and kernel execution.
mod pullback;
use super::{input_views, provider_layout, HephaestusSeamBackend};
use coeus_core::Float;
use coeus_ops::reduction::EuclideanStep;
use coeus_tensor::Tensor;
use hephaestus_core::{
    BlockWidth, FullReductionOps, IdentityToken, MaxOp, OpIdentity, StridedView, SumOp,
};
use hephaestus_core::{DynamicStridedView, FusedElementwiseOps, FusedExpression, Wgsl};
pub use pullback::EuclideanKernels;
use std::borrow::Cow;

enum Expression {
    Squares,
    Length,
    Identity,
}

impl FusedExpression<Wgsl> for Expression {
    fn source(&self) -> Cow<'_, str> {
        // m is nonnegative. Select the denominator before evaluating any
        // quotient. Infinity must survive the reduction as an infinite sum.
        let m = "select(1.0, input_1, input_1 > 0.0 && input_1 < bitcast<f32>(0x7f800000u))";
        // Some devices lower division to reciprocal multiplication and
        // flush reciprocals below 2^-126. Divide both terms by four
        // above 2^126, which puts MAX/4 strictly below that boundary.
        let ratio = || {
            let shrink = "select(1.0, 0.25, input_1 > bitcast<f32>(0x7e800000u))";
            format!("((input_0 * {shrink}) / ({m} * {shrink}))")
        };
        match self {
            Self::Squares => Cow::Owned(format!("{0} * {0}", ratio())),
            Self::Length => Cow::Borrowed("input_0 * sqrt(input_1)"),
            Self::Identity => Cow::Borrowed("input_0"),
        }
    }
}

/// Fuse the forward maps and record both adjoint passes in one stream.
///
/// # Errors
/// Returns typed acquisition, allocation, layout and fusion failures.
pub fn fused_euclidean<T, B>(
    map: EuclideanStep<'_, T, B>,
    backend: &B,
    cache: &std::sync::OnceLock<EuclideanKernels<B::Device>>,
    ops: &impl FusedElementwiseOps<B::Device, T, Dialect = Wgsl>,
    full: &impl FullReductionOps<B::Device, T, Dialect = Wgsl>,
) -> Result<Tensor<T, B>, B::Error>
where
    T: Float
        + OpIdentity<MaxOp>
        + IdentityToken<MaxOp, Wgsl>
        + OpIdentity<SumOp>
        + IdentityToken<SumOp, Wgsl>,
    B::Device: hephaestus_core::KernelDevice<Dialect = Wgsl>,
    B: HephaestusSeamBackend + coeus_ops::ElementwiseOps<T> + coeus_ops::ReductionOps<T> + Default,
{
    // Downlevel Metal exposes four storage bindings. Output and layout
    // metadata consume two, so each expression can read two inputs.
    let apply = |expression, inputs: &[&Tensor<T, B>]| -> Result<Tensor<T, B>, B::Error> {
        let operation = "fused Euclidean map";
        let layouts = inputs
            .iter()
            .map(|t| provider_layout(t.layout(), operation))
            .collect::<Result<Vec<_>, _>>()?;
        let views = input_views(inputs, &layouts);
        let mut result = Tensor::zeros_on(inputs[0].shape_cloned(), backend)?;
        let layout = provider_layout(result.layout(), operation)?;
        let output = DynamicStridedView::new(B::buffer(result.storage_mut()?), &layout);
        let device = B::try_device().map_err(|e| B::dispatch_error(operation, e))?;
        ops.fused_elementwise_into(device, &expression, &views, output)
            .map_err(|e| B::dispatch_error(operation, e))?;
        Ok(result)
    };
    match map {
        EuclideanStep::Maximum(input) | EuclideanStep::Sum(input) => {
            // One axis workgroup suffices through the provider's final-pass
            // capacity. Beyond it dispatch the multi-workgroup reduction.
            let width = BlockWidth::DEFAULT.get() as usize;
            if input.numel() <= width * width {
                return map.evaluate(backend);
            }
            let op = "full Euclidean reduction";
            let mut out = Tensor::zeros_on([1], backend)?;
            let il = crate::layout::ranked::<1>(op, input.layout())?;
            let ol = crate::layout::ranked::<1>(op, out.layout())?;
            let src = StridedView::new(B::buffer(input.storage()), &il);
            let dst = StridedView::new(B::buffer(out.storage_mut()?), &ol);
            let device = B::try_device().map_err(|e| B::dispatch_error(op, e))?;
            if matches!(map, EuclideanStep::Maximum(_)) {
                full.reduce_full_into::<MaxOp, 1>(device, src, dst)
            } else {
                full.reduce_full_into::<SumOp, 1>(device, src, dst)
            }
            .map_err(|e| B::dispatch_error(op, e))?;
            Ok(out)
        }
        EuclideanStep::Squares(x, m) => apply(Expression::Squares, &[x, m]),
        EuclideanStep::Length(m, sum) => apply(Expression::Length, &[m, sum]),
        EuclideanStep::Pullback(x, m, sum, g) => {
            let compact = |t: &Tensor<T, B>| {
                if t.is_contiguous() && t.layout().offset() == 0 {
                    Ok(t.clone())
                } else {
                    apply(Expression::Identity, &[t])
                }
            };
            pullback::dispatch(
                &compact(x)?,
                &compact(m)?,
                &compact(sum)?,
                &compact(g)?,
                backend,
                cache,
            )
        }
    }
}
