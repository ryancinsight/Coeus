//! Provider-facing elementwise operation contracts.

use super::dispatch::{BinaryElementwiseDispatch, ScalarPowerDispatch, UnaryElementwiseDispatch};
use crate::{backend::HephaestusProvider, reduction::RankedOperand};
use coeus_core::{Float, Scalar};
use coeus_ops::{BinaryOp, UnaryOp};
use hephaestus_core::{
    CeluGradOp, CeluOp, ComputeDevice, ElementwiseOps as HephaestusElementwiseOps,
    HardshrinkGradOp, HardshrinkOp, HardtanhGradOp, HardtanhOp, LeakyReluGradOp, LeakyReluOp,
    ParameterizedUnaryExpr, ParameterizedUnaryOps, SoftshrinkGradOp, SoftshrinkOp, StridedView,
    ThresholdGradOp, ThresholdOp,
};

/// Provider implementation of the common ranked elementwise operation set.
///
/// # Safety
///
/// When `binary` or `unary` returns `Ok(())`, it must initialize every logical
/// output element and must not read its prior contents. An error may leave a
/// partially written output; callers must discard it.
pub unsafe trait ElementwiseProvider<T>: HephaestusProvider
where
    T: Scalar + leto_ops::Scalar,
{
    /// Provider-owned generic elementwise kernels.
    type Operations: HephaestusElementwiseOps<Self::Device, T>
        + BinaryElementwiseDispatch<Self::Device, T>
        + Default;

    /// Scalar-specific unary operation selection.
    type UnaryOperations: UnaryElementwiseDispatch<Self, T, Self::Operations>;

    /// Execute a binary operation over a fixed-rank strided output.
    fn binary<const N: usize>(
        device: &Self::Device,
        operation: BinaryOp,
        lhs: RankedOperand<'_, <Self::Device as ComputeDevice>::Buffer<T>, N>,
        rhs: RankedOperand<'_, <Self::Device as ComputeDevice>::Buffer<T>, N>,
        output: RankedOperand<'_, <Self::Device as ComputeDevice>::Buffer<T>, N>,
    ) -> hephaestus_core::Result<()> {
        <Self::Operations as BinaryElementwiseDispatch<Self::Device, T>>::binary(
            device, operation, lhs, rhs, output,
        )
    }

    /// Execute an in-place non-aliasing binary RMW over a fixed-rank strided destination.
    fn binary_update_inplace<const N: usize>(
        device: &Self::Device,
        operation: BinaryOp,
        dst: RankedOperand<'_, <Self::Device as ComputeDevice>::Buffer<T>, N>,
        rhs: RankedOperand<'_, <Self::Device as ComputeDevice>::Buffer<T>, N>,
    ) -> hephaestus_core::Result<()> {
        <Self::Operations as BinaryElementwiseDispatch<Self::Device, T>>::binary_update_inplace(
            device, operation, dst, rhs,
        )
    }

    /// Copy every logical element of `src` into `dst` over fixed-rank strided views.
    fn copy_strided<const N: usize>(
        device: &Self::Device,
        src: RankedOperand<'_, <Self::Device as ComputeDevice>::Buffer<T>, N>,
        dst: RankedOperand<'_, <Self::Device as ComputeDevice>::Buffer<T>, N>,
    ) -> hephaestus_core::Result<()> {
        Self::Operations::default().copy_strided_into::<N>(
            device,
            StridedView::new(src.buffer, src.layout),
            StridedView::new(dst.buffer, dst.layout),
        )
    }

    /// Execute a unary operation over a fixed-rank strided output.
    fn unary<const N: usize>(
        device: &Self::Device,
        operation: UnaryOp,
        input: RankedOperand<'_, <Self::Device as ComputeDevice>::Buffer<T>, N>,
        output: RankedOperand<'_, <Self::Device as ComputeDevice>::Buffer<T>, N>,
    ) -> hephaestus_core::Result<()> {
        <Self::UnaryOperations as UnaryElementwiseDispatch<Self, T, Self::Operations>>::unary(
            device, operation, input, output,
        )
    }

    /// Optional fused RMS normalization hook returning a newly allocated
    /// compact output buffer.
    ///
    /// Returning `None` directs callers to fall back to the unfused composition.
    fn try_rms_norm(
        _x: &<Self::Device as ComputeDevice>::Buffer<T>,
        _weight: &<Self::Device as ComputeDevice>::Buffer<T>,
        _rows: usize,
        _hidden: usize,
        _eps: f32,
    ) -> Option<hephaestus_core::Result<<Self::Device as ComputeDevice>::Buffer<T>>> {
        None
    }

    /// Optional fused RMS normalization hook over a contiguous `[rows, hidden]`
    /// slice starting at element offset `x_offset` inside `x`, returning a newly
    /// allocated compact output buffer.
    ///
    /// Returning `None` directs callers to fall back to the unfused composition.
    fn try_rms_norm_offset(
        _x: &<Self::Device as ComputeDevice>::Buffer<T>,
        _x_offset: usize,
        _weight: &<Self::Device as ComputeDevice>::Buffer<T>,
        _rows: usize,
        _hidden: usize,
        _eps: f32,
    ) -> Option<hephaestus_core::Result<<Self::Device as ComputeDevice>::Buffer<T>>> {
        None
    }

    /// Optional fused SwiGLU hook returning a newly allocated compact output
    /// buffer.
    ///
    /// Returning `None` directs callers to fall back to the unfused composition.
    fn try_swiglu(
        _gate: &<Self::Device as ComputeDevice>::Buffer<T>,
        _up: &<Self::Device as ComputeDevice>::Buffer<T>,
        _len: usize,
    ) -> Option<hephaestus_core::Result<<Self::Device as ComputeDevice>::Buffer<T>>> {
        None
    }

    /// Optional fused single-token Split-K flash attention decode hook
    /// returning a newly allocated compact output buffer.
    ///
    /// Returning `None` directs callers to fall back to the unfused composition.
    fn try_flash_decode(
        _q: &<Self::Device as ComputeDevice>::Buffer<T>,
        _k: &<Self::Device as ComputeDevice>::Buffer<T>,
        _v: &<Self::Device as ComputeDevice>::Buffer<T>,
        _cfg: hephaestus_core::FlashDecodeConfig,
    ) -> Option<hephaestus_core::Result<<Self::Device as ComputeDevice>::Buffer<T>>> {
        None
    }

    /// Optional fused paged/block-sparse single-token Split-K flash attention
    /// decode hook returning a newly allocated compact output buffer.
    ///
    /// Returning `None` directs callers to fall back to the unfused composition.
    #[allow(clippy::too_many_arguments)]
    fn try_flash_decode_paged(
        _q: &<Self::Device as ComputeDevice>::Buffer<T>,
        _k_blocks: &<Self::Device as ComputeDevice>::Buffer<T>,
        _v_blocks: &<Self::Device as ComputeDevice>::Buffer<T>,
        _block_indices: &<Self::Device as ComputeDevice>::Buffer<u32>,
        _cfg: hephaestus_core::FlashDecodeConfig,
        _blocks_per_head: usize,
        _block_size: usize,
        _total_valid_tokens: usize,
    ) -> Option<hephaestus_core::Result<<Self::Device as ComputeDevice>::Buffer<T>>> {
        None
    }

    /// Optional fused two-tier single-token Split-K flash attention decode hook
    /// returning a newly allocated compact output buffer.
    ///
    /// Returning `None` directs callers to fall back to the unfused composition.
    #[allow(clippy::too_many_arguments)]
    fn try_flash_decode_two_tier(
        _q: &<Self::Device as ComputeDevice>::Buffer<T>,
        _k1: &<Self::Device as ComputeDevice>::Buffer<T>,
        _v1: &<Self::Device as ComputeDevice>::Buffer<T>,
        _k2: &<Self::Device as ComputeDevice>::Buffer<T>,
        _v2: &<Self::Device as ComputeDevice>::Buffer<T>,
        _cfg: hephaestus_core::FlashDecodeConfig,
        _kv2_stride: usize,
        _kv2_len: usize,
    ) -> Option<hephaestus_core::Result<<Self::Device as ComputeDevice>::Buffer<T>>> {
        None
    }

    /// Optional fused paged-plus-tail single-token Split-K flash attention
    /// decode hook returning a newly allocated compact output buffer.
    ///
    /// Returning `None` directs callers to fall back to the unfused composition.
    #[allow(clippy::too_many_arguments)]
    fn try_flash_decode_paged_two_tier(
        _q: &<Self::Device as ComputeDevice>::Buffer<T>,
        _k_blocks: &<Self::Device as ComputeDevice>::Buffer<T>,
        _v_blocks: &<Self::Device as ComputeDevice>::Buffer<T>,
        _block_indices: &<Self::Device as ComputeDevice>::Buffer<u32>,
        _k_tail: &<Self::Device as ComputeDevice>::Buffer<T>,
        _v_tail: &<Self::Device as ComputeDevice>::Buffer<T>,
        _cfg: hephaestus_core::FlashDecodeConfig,
        _blocks_per_head: usize,
        _block_size: usize,
        _total_paged_tokens: usize,
        _tail_stride: usize,
        _tail_len: usize,
    ) -> Option<hephaestus_core::Result<<Self::Device as ComputeDevice>::Buffer<T>>> {
        None
    }

    /// Optional zero-D2H GPU Quest sparse KV-block selection hook returning a
    /// newly allocated compact `u32` block-index table.
    ///
    /// Returning `None` directs callers to fall back to host-side selection.
    fn try_quest_select_blocks(
        _q: &<Self::Device as ComputeDevice>::Buffer<T>,
        _k_min: &<Self::Device as ComputeDevice>::Buffer<T>,
        _k_max: &<Self::Device as ComputeDevice>::Buffer<T>,
        _cfg: hephaestus_core::QuestSelectConfig,
    ) -> Option<hephaestus_core::Result<<Self::Device as ComputeDevice>::Buffer<u32>>> {
        None
    }

    /// Optional zero-D2H GPU Quest sparse KV-block selection hook writing into a
    /// caller-owned `u32` buffer `out_indices`.
    ///
    /// Returning `None` directs callers to fall back to [`Self::try_quest_select_blocks`]
    /// or host-side selection.
    fn try_quest_select_blocks_into(
        _q: &<Self::Device as ComputeDevice>::Buffer<T>,
        _k_min: &<Self::Device as ComputeDevice>::Buffer<T>,
        _k_max: &<Self::Device as ComputeDevice>::Buffer<T>,
        _out_indices: &<Self::Device as ComputeDevice>::Buffer<u32>,
        _cfg: hephaestus_core::QuestSelectConfig,
    ) -> Option<hephaestus_core::Result<()>> {
        None
    }

    /// Optional fused GPU unit-lower-triangular inversion hook returning a
    /// newly allocated compact `[batch, n, n]` output buffer (`n <= 64`).
    ///
    /// Returning `None` directs callers to fall back to the unfused block
    /// recursion.
    fn try_invert_unit_lower_tri(
        _a: &<Self::Device as ComputeDevice>::Buffer<T>,
        _batch: usize,
        _n: usize,
    ) -> Option<hephaestus_core::Result<<Self::Device as ComputeDevice>::Buffer<T>>> {
        None
    }

    /// Optional fused residual add + RMS normalization hook returning newly
    /// allocated `(sum, norm)` compact output buffers.
    ///
    /// Returning `None` directs callers to fall back to the unfused composition.
    #[allow(clippy::type_complexity)]
    fn try_rms_norm_residual(
        _x: &<Self::Device as ComputeDevice>::Buffer<T>,
        _residual: &<Self::Device as ComputeDevice>::Buffer<T>,
        _weight: &<Self::Device as ComputeDevice>::Buffer<T>,
        _rows: usize,
        _hidden: usize,
        _eps: f32,
    ) -> Option<
        hephaestus_core::Result<(
            <Self::Device as ComputeDevice>::Buffer<T>,
            <Self::Device as ComputeDevice>::Buffer<T>,
        )>,
    > {
        None
    }

    /// Optional fused multi-query causal Split-K flash attention decode hook
    /// (`1 <= seq_q <= 8`), returning a newly allocated compact output buffer.
    ///
    /// Returning `None` directs callers to fall back to the unfused composition.
    fn try_flash_decode_multi_query(
        _q: &<Self::Device as ComputeDevice>::Buffer<T>,
        _k: &<Self::Device as ComputeDevice>::Buffer<T>,
        _v: &<Self::Device as ComputeDevice>::Buffer<T>,
        _cfg: hephaestus_core::FlashDecodeConfig,
        _seq_q: usize,
    ) -> Option<hephaestus_core::Result<<Self::Device as ComputeDevice>::Buffer<T>>> {
        None
    }

    /// Optional affine `Q4Group64` quantized matmul hook returning a newly
    /// allocated compact output buffer.
    ///
    /// Returning `None` directs callers to fall back to dense execution.
    #[allow(clippy::too_many_arguments)]
    fn try_q4_matmul(
        _a: &<Self::Device as ComputeDevice>::Buffer<T>,
        _q_weights: &<Self::Device as ComputeDevice>::Buffer<u32>,
        _scales_biases: &<Self::Device as ComputeDevice>::Buffer<u32>,
        _m: usize,
        _n: usize,
        _k: usize,
    ) -> Option<hephaestus_core::Result<<Self::Device as ComputeDevice>::Buffer<T>>> {
        None
    }

    /// Optional fused `Q4Group64` gate+up SwiGLU hook returning a newly
    /// allocated compact output buffer.
    ///
    /// Returning `None` directs callers to fall back to unfused execution.
    #[allow(clippy::too_many_arguments)]
    fn try_q4_gate_up_swiglu(
        _a: &<Self::Device as ComputeDevice>::Buffer<T>,
        _gate_q: &<Self::Device as ComputeDevice>::Buffer<u32>,
        _gate_sb: &<Self::Device as ComputeDevice>::Buffer<u32>,
        _up_q: &<Self::Device as ComputeDevice>::Buffer<u32>,
        _up_sb: &<Self::Device as ComputeDevice>::Buffer<u32>,
        _m: usize,
        _n: usize,
        _k: usize,
    ) -> Option<hephaestus_core::Result<<Self::Device as ComputeDevice>::Buffer<T>>> {
        None
    }

    /// Optional affine `Q8Group64` quantized matmul hook returning a newly
    /// allocated compact output buffer.
    ///
    /// Returning `None` directs callers to fall back to dense execution.
    #[allow(clippy::too_many_arguments)]
    fn try_q8_matmul(
        _a: &<Self::Device as ComputeDevice>::Buffer<T>,
        _q_weights: &<Self::Device as ComputeDevice>::Buffer<u32>,
        _scales_biases: &<Self::Device as ComputeDevice>::Buffer<u32>,
        _m: usize,
        _n: usize,
        _k: usize,
    ) -> Option<hephaestus_core::Result<<Self::Device as ComputeDevice>::Buffer<T>>> {
        None
    }

    /// Optional fused `Q8Group64` gate+up SwiGLU hook returning a newly
    /// allocated compact output buffer.
    ///
    /// Returning `None` directs callers to fall back to unfused execution.
    #[allow(clippy::too_many_arguments)]
    fn try_q8_gate_up_swiglu(
        _a: &<Self::Device as ComputeDevice>::Buffer<T>,
        _gate_q: &<Self::Device as ComputeDevice>::Buffer<u32>,
        _gate_sb: &<Self::Device as ComputeDevice>::Buffer<u32>,
        _up_q: &<Self::Device as ComputeDevice>::Buffer<u32>,
        _up_sb: &<Self::Device as ComputeDevice>::Buffer<u32>,
        _m: usize,
        _n: usize,
        _k: usize,
    ) -> Option<hephaestus_core::Result<<Self::Device as ComputeDevice>::Buffer<T>>> {
        None
    }
}

/// Provider implementation of scalar exponentiation over strided views.
///
/// # Safety
///
/// When `scalar_power` returns `Ok(())`, it must initialize every logical
/// output element and must not read its prior contents. An error may leave a
/// partially written output; callers must discard it.
pub unsafe trait ScalarPowerProvider<T>: HephaestusProvider
where
    T: Float + leto_ops::Scalar,
{
    /// Provider-owned generic elementwise kernels.
    type Operations: ScalarPowerDispatch<Self::Device, T> + Default;

    /// Execute `output = input.powf(exponent)` at a fixed logical rank.
    fn scalar_power<const N: usize>(
        device: &Self::Device,
        input: RankedOperand<'_, <Self::Device as ComputeDevice>::Buffer<T>, N>,
        exponent: T,
        output: RankedOperand<'_, <Self::Device as ComputeDevice>::Buffer<T>, N>,
    ) -> hephaestus_core::Result<()> {
        <Self::Operations as ScalarPowerDispatch<Self::Device, T>>::scalar_power(
            device, input, exponent, output,
        )
    }
}

/// Provider implementation of runtime-parameter unary activation kernels.
pub trait ParameterizedElementwiseProvider: HephaestusProvider {
    /// Device-specific implementation of the device-neutral parameterized seam.
    type Operations: ParameterizedUnaryOps<Self::Device> + Default;
}

/// Dispatch a parameterized activation through the provider-owned kernel.
///
/// # Errors
///
/// Returns the provider dispatch error, or an error when `operation` is not a
/// parameterized activation.
pub fn parameterized_unary<P, const N: usize>(
    operation: UnaryOp,
    input: RankedOperand<'_, <P::Device as ComputeDevice>::Buffer<f32>, N>,
    output: RankedOperand<'_, <P::Device as ComputeDevice>::Buffer<f32>, N>,
) -> hephaestus_core::Result<()>
where
    P: ParameterizedElementwiseProvider,
    HardtanhOp:
        ParameterizedUnaryExpr<<P::Operations as ParameterizedUnaryOps<P::Device>>::Dialect>,
    HardtanhGradOp:
        ParameterizedUnaryExpr<<P::Operations as ParameterizedUnaryOps<P::Device>>::Dialect>,
    LeakyReluOp:
        ParameterizedUnaryExpr<<P::Operations as ParameterizedUnaryOps<P::Device>>::Dialect>,
    LeakyReluGradOp:
        ParameterizedUnaryExpr<<P::Operations as ParameterizedUnaryOps<P::Device>>::Dialect>,
    HardshrinkOp:
        ParameterizedUnaryExpr<<P::Operations as ParameterizedUnaryOps<P::Device>>::Dialect>,
    HardshrinkGradOp:
        ParameterizedUnaryExpr<<P::Operations as ParameterizedUnaryOps<P::Device>>::Dialect>,
    SoftshrinkOp:
        ParameterizedUnaryExpr<<P::Operations as ParameterizedUnaryOps<P::Device>>::Dialect>,
    SoftshrinkGradOp:
        ParameterizedUnaryExpr<<P::Operations as ParameterizedUnaryOps<P::Device>>::Dialect>,
    CeluOp: ParameterizedUnaryExpr<<P::Operations as ParameterizedUnaryOps<P::Device>>::Dialect>,
    CeluGradOp:
        ParameterizedUnaryExpr<<P::Operations as ParameterizedUnaryOps<P::Device>>::Dialect>,
    ThresholdOp:
        ParameterizedUnaryExpr<<P::Operations as ParameterizedUnaryOps<P::Device>>::Dialect>,
    ThresholdGradOp:
        ParameterizedUnaryExpr<<P::Operations as ParameterizedUnaryOps<P::Device>>::Dialect>,
{
    let Some(parameters) = operation.parameter_pair() else {
        return Err(hephaestus_core::HephaestusError::DispatchFailed {
            message: format!("operation {operation:?} is not a parameterized activation"),
        });
    };
    let operations = P::Operations::default();
    let input = StridedView::new(input.buffer, input.layout);
    let output = StridedView::new(output.buffer, output.layout);
    let device = P::try_device()?;
    match operation {
        UnaryOp::Hardtanh(_) => {
            operations.parameterized_unary_into::<HardtanhOp, N>(device, input, parameters, output)
        }
        UnaryOp::HardtanhGrad(_) => operations
            .parameterized_unary_into::<HardtanhGradOp, N>(device, input, parameters, output),
        UnaryOp::LeakyRelu(_) => {
            operations.parameterized_unary_into::<LeakyReluOp, N>(device, input, parameters, output)
        }
        UnaryOp::LeakyReluGrad(_) => operations
            .parameterized_unary_into::<LeakyReluGradOp, N>(device, input, parameters, output),
        UnaryOp::Hardshrink(_) => operations
            .parameterized_unary_into::<HardshrinkOp, N>(device, input, parameters, output),
        UnaryOp::HardshrinkGrad(_) => operations
            .parameterized_unary_into::<HardshrinkGradOp, N>(device, input, parameters, output),
        UnaryOp::Softshrink(_) => operations
            .parameterized_unary_into::<SoftshrinkOp, N>(device, input, parameters, output),
        UnaryOp::SoftshrinkGrad(_) => operations
            .parameterized_unary_into::<SoftshrinkGradOp, N>(device, input, parameters, output),
        UnaryOp::Celu(_) => {
            operations.parameterized_unary_into::<CeluOp, N>(device, input, parameters, output)
        }
        UnaryOp::CeluGrad(_) => {
            operations.parameterized_unary_into::<CeluGradOp, N>(device, input, parameters, output)
        }
        UnaryOp::Threshold(_) => {
            operations.parameterized_unary_into::<ThresholdOp, N>(device, input, parameters, output)
        }
        UnaryOp::ThresholdGrad(_) => operations
            .parameterized_unary_into::<ThresholdGradOp, N>(device, input, parameters, output),
        _ => Err(hephaestus_core::HephaestusError::DispatchFailed {
            message: format!("operation {operation:?} is not a parameterized activation"),
        }),
    }
}
