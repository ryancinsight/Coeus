//! Zero-sized unsupported markers for F16 spatial convolution, pooling, and
//! sliding-window operations on Metal.
//!
//! Decoder-only LLM inference only uses matmul, elementwise, reductions,
//! RoPE, embedding, cat, RMSNorm, SwiGLU, and argmax. Returning
//! [`HephaestusError::Unsupported`] satisfies [`coeus_ops::BackendOps<F16>`]
//! without compiling unused half-precision spatial shaders.

use eunomia::F16;
use hephaestus_core::{
    ConvolutionBackwardOperands, ConvolutionForwardOperands, ConvolutionOps, HephaestusError,
    PoolingBackwardOperands, PoolingForwardOperands, PoolingMode, PoolingOps, Result,
    SlidingWindowFoldOperands, SlidingWindowOps, SlidingWindowUnfoldOperands,
};
use hephaestus_metal::MetalDevice;
use leto::{ConvolutionParameters, TransposedConvolutionParameters, WindowParameters};

fn unsupported(op: &str) -> HephaestusError {
    HephaestusError::Unsupported {
        message: format!("{op} is not implemented for F16 on Metal"),
    }
}

/// Zero-sized marker returning [`HephaestusError::Unsupported`] for F16 convolution.
#[derive(Clone, Copy, Debug, Default)]
pub struct UnsupportedF16ConvOps;

impl ConvolutionOps<MetalDevice, F16> for UnsupportedF16ConvOps {
    type PreparedForward<'a, const R: usize, const S: usize> = ();
    type PreparedBackward<'a, const R: usize, const S: usize> = ();
    type PreparedTransposedForward<'a, const R: usize, const S: usize> = ();
    type PreparedTransposedBackward<'a, const R: usize, const S: usize> = ();

    fn prepare_convolution_forward<'a, const R: usize, const S: usize>(
        &self,
        _device: &'a MetalDevice,
        _operands: ConvolutionForwardOperands<
            'a,
            <MetalDevice as hephaestus_core::ComputeDevice>::Buffer<F16>,
            R,
        >,
        _parameters: ConvolutionParameters<S>,
    ) -> Result<Self::PreparedForward<'a, R, S>> {
        Err(unsupported("convolution_forward"))
    }

    fn dispatch_convolution_forward<const R: usize, const S: usize>(
        &self,
        _device: &MetalDevice,
        _prepared: &Self::PreparedForward<'_, R, S>,
    ) -> Result<()> {
        Err(unsupported("convolution_forward"))
    }

    fn prepare_convolution_backward<'a, const R: usize, const S: usize>(
        &self,
        _device: &'a MetalDevice,
        _operands: ConvolutionBackwardOperands<
            'a,
            <MetalDevice as hephaestus_core::ComputeDevice>::Buffer<F16>,
            R,
        >,
        _parameters: ConvolutionParameters<S>,
    ) -> Result<Self::PreparedBackward<'a, R, S>> {
        Err(unsupported("convolution_backward"))
    }

    fn dispatch_convolution_backward<const R: usize, const S: usize>(
        &self,
        _device: &MetalDevice,
        _prepared: &Self::PreparedBackward<'_, R, S>,
    ) -> Result<()> {
        Err(unsupported("convolution_backward"))
    }

    fn prepare_convolution_transposed_forward<'a, const R: usize, const S: usize>(
        &self,
        _device: &'a MetalDevice,
        _operands: ConvolutionForwardOperands<
            'a,
            <MetalDevice as hephaestus_core::ComputeDevice>::Buffer<F16>,
            R,
        >,
        _parameters: TransposedConvolutionParameters<S>,
    ) -> Result<Self::PreparedTransposedForward<'a, R, S>> {
        Err(unsupported("convolution_transposed_forward"))
    }

    fn dispatch_convolution_transposed_forward<const R: usize, const S: usize>(
        &self,
        _device: &MetalDevice,
        _prepared: &Self::PreparedTransposedForward<'_, R, S>,
    ) -> Result<()> {
        Err(unsupported("convolution_transposed_forward"))
    }

    fn prepare_convolution_transposed_backward<'a, const R: usize, const S: usize>(
        &self,
        _device: &'a MetalDevice,
        _operands: ConvolutionBackwardOperands<
            'a,
            <MetalDevice as hephaestus_core::ComputeDevice>::Buffer<F16>,
            R,
        >,
        _parameters: TransposedConvolutionParameters<S>,
    ) -> Result<Self::PreparedTransposedBackward<'a, R, S>> {
        Err(unsupported("convolution_transposed_backward"))
    }

    fn dispatch_convolution_transposed_backward<const R: usize, const S: usize>(
        &self,
        _device: &MetalDevice,
        _prepared: &Self::PreparedTransposedBackward<'_, R, S>,
    ) -> Result<()> {
        Err(unsupported("convolution_transposed_backward"))
    }
}

/// Zero-sized marker returning [`HephaestusError::Unsupported`] for F16 pooling.
#[derive(Clone, Copy, Debug, Default)]
pub struct UnsupportedF16PoolOps;

impl PoolingOps<MetalDevice, F16> for UnsupportedF16PoolOps {
    type PreparedForward<'a, const R: usize, const S: usize> = ();
    type PreparedBackward<'a, const R: usize, const S: usize> = ();

    fn prepare_pooling_forward<'a, const R: usize, const S: usize>(
        &self,
        _device: &'a MetalDevice,
        _operands: PoolingForwardOperands<
            'a,
            <MetalDevice as hephaestus_core::ComputeDevice>::Buffer<F16>,
            R,
        >,
        _parameters: WindowParameters<S>,
        _mode: PoolingMode,
    ) -> Result<Self::PreparedForward<'a, R, S>> {
        Err(unsupported("pooling_forward"))
    }

    fn dispatch_pooling_forward<const R: usize, const S: usize>(
        &self,
        _device: &MetalDevice,
        _prepared: &Self::PreparedForward<'_, R, S>,
    ) -> Result<()> {
        Err(unsupported("pooling_forward"))
    }

    fn prepare_pooling_backward<'a, const R: usize, const S: usize>(
        &self,
        _device: &'a MetalDevice,
        _operands: PoolingBackwardOperands<
            'a,
            <MetalDevice as hephaestus_core::ComputeDevice>::Buffer<F16>,
            R,
        >,
        _parameters: WindowParameters<S>,
        _mode: PoolingMode,
    ) -> Result<Self::PreparedBackward<'a, R, S>> {
        Err(unsupported("pooling_backward"))
    }

    fn dispatch_pooling_backward<const R: usize, const S: usize>(
        &self,
        _device: &MetalDevice,
        _prepared: &Self::PreparedBackward<'_, R, S>,
    ) -> Result<()> {
        Err(unsupported("pooling_backward"))
    }
}

/// Zero-sized marker returning [`HephaestusError::Unsupported`] for F16 unfold/fold.
#[derive(Clone, Copy, Debug, Default)]
pub struct UnsupportedF16WindowOps;

impl SlidingWindowOps<MetalDevice, F16> for UnsupportedF16WindowOps {
    type PreparedUnfold<'a, const R: usize, const S: usize> = ();
    type PreparedFold<'a, const R: usize, const S: usize> = ();

    fn prepare_unfold<'a, const R: usize, const S: usize>(
        &self,
        _device: &'a MetalDevice,
        _operands: SlidingWindowUnfoldOperands<
            'a,
            <MetalDevice as hephaestus_core::ComputeDevice>::Buffer<F16>,
            R,
        >,
        _parameters: WindowParameters<S>,
    ) -> Result<Self::PreparedUnfold<'a, R, S>> {
        Err(unsupported("unfold"))
    }

    fn dispatch_unfold<const R: usize, const S: usize>(
        &self,
        _device: &MetalDevice,
        _prepared: &Self::PreparedUnfold<'_, R, S>,
    ) -> Result<()> {
        Err(unsupported("unfold"))
    }

    fn prepare_fold<'a, const R: usize, const S: usize>(
        &self,
        _device: &'a MetalDevice,
        _operands: SlidingWindowFoldOperands<
            'a,
            <MetalDevice as hephaestus_core::ComputeDevice>::Buffer<F16>,
            R,
        >,
        _output_spatial_shape: [usize; S],
        _parameters: WindowParameters<S>,
    ) -> Result<Self::PreparedFold<'a, R, S>> {
        Err(unsupported("fold"))
    }

    fn dispatch_fold<const R: usize, const S: usize>(
        &self,
        _device: &MetalDevice,
        _prepared: &Self::PreparedFold<'_, R, S>,
    ) -> Result<()> {
        Err(unsupported("fold"))
    }
}
