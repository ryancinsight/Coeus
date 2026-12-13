use coeus_accelerator::{
    ActivationUnaryOperations, ArithmeticUnaryOperations, AttentionProvider, ConvolutionProvider,
    CrossEntropyProvider, CrossProductProvider, ElementwiseProvider, HephaestusProvider,
    MatmulProvider, ParameterizedElementwiseProvider, PoolingProvider, RandomInitProvider,
    ReductionProvider, RotateHalfProvider, ScalarPowerProvider, StaggeredProvider,
    StatefulUpdateProvider, UnfoldFoldProvider,
};
use coeus_core::Scalar;
use hephaestus_core::{CrossProductOps, DialectScalar, PoolingOps, SlidingWindowOps, Wgsl};
use hephaestus_metal::{
    MetalAttentionOps, MetalAxisReductionOps, MetalConvolutionOps, MetalCrossEntropyOps,
    MetalCrossProductOps, MetalDenseProductOps, MetalDevice, MetalElementwiseOps,
    MetalParameterizedUnaryOps, MetalPoolingOps, MetalRandomOps, MetalScanOps,
    MetalSlidingWindowOps, MetalStaggered3DOps,
};
use std::sync::OnceLock;

static METAL_DEVICE: OnceLock<MetalDevice> = OnceLock::new();

/// Provider marker for the native Metal device.
#[derive(Debug, Clone, Copy, Default)]
pub struct MetalProvider;

// SAFETY: Metal buffers retain the WGPU/Metal device context and WGPU queue
// submission supplies the synchronization boundary required by the handle.
unsafe impl HephaestusProvider for MetalProvider {
    type Device = MetalDevice;
    type Error = coeus_accelerator::HephaestusBackendError;
    const NAME: &'static str = "metal";

    fn try_device() -> hephaestus_core::Result<&'static Self::Device> {
        if let Some(device) = METAL_DEVICE.get() {
            return Ok(device);
        }
        let candidate = MetalDevice::try_default()?;
        let _ = METAL_DEVICE.set(candidate);
        METAL_DEVICE
            .get()
            .ok_or_else(|| hephaestus_core::HephaestusError::DeviceUnavailable {
                message: "Metal device initialization did not publish the acquired device"
                    .to_owned(),
            })
    }
}

impl ConvolutionProvider<f32> for MetalProvider {
    type Operations = MetalConvolutionOps;
}

// SAFETY: `MetalDenseProductOps` fully initializes each product output before
// returning success.
unsafe impl MatmulProvider<f32> for MetalProvider {
    type Operations = MetalDenseProductOps;
}

// SAFETY: `MetalAttentionOps` initializes both forward outputs and only
// accumulates backward gradients into initialized destinations.
unsafe impl AttentionProvider<f32> for MetalProvider {
    type Operations = MetalAttentionOps;
}

// SAFETY: Provider kernels overwrite every logical output on success without reading prior contents.
unsafe impl ElementwiseProvider<f32> for MetalProvider {
    type Operations = MetalElementwiseOps;
    type UnaryOperations = ActivationUnaryOperations;
}

// SAFETY: Provider kernels overwrite every logical output on success without reading prior contents.
unsafe impl ElementwiseProvider<u32> for MetalProvider {
    type Operations = MetalElementwiseOps;
    type UnaryOperations = ArithmeticUnaryOperations;
}

// SAFETY: Provider kernels overwrite every logical output on success without reading prior contents.
unsafe impl ElementwiseProvider<i32> for MetalProvider {
    type Operations = MetalElementwiseOps;
    type UnaryOperations = ArithmeticUnaryOperations;
}

// SAFETY: Provider kernels overwrite every logical output on success without reading prior contents.
unsafe impl ScalarPowerProvider<f32> for MetalProvider {
    type Operations = MetalElementwiseOps;
}

// SAFETY: Provider kernels overwrite every logical output on success without reading prior contents.
unsafe impl ReductionProvider<f32> for MetalProvider {
    fn euclidean_step<B>(
        map: coeus_ops::reduction::EuclideanStep<'_, f32, B>,
        backend: &B,
    ) -> Result<coeus_tensor::Tensor<f32, B>, B::Error>
    where
        B: coeus_accelerator::HephaestusSeamBackend<Device = Self::Device>
            + coeus_ops::ElementwiseOps<f32>
            + coeus_ops::ReductionOps<f32>
            + Default,
    {
        static KERNELS: std::sync::OnceLock<coeus_accelerator::EuclideanKernels<MetalDevice>> =
            std::sync::OnceLock::new();
        coeus_accelerator::fused_euclidean(
            map,
            backend,
            &KERNELS,
            &hephaestus_metal::MetalFusionOps,
            &hephaestus_metal::MetalFullReductionOps::default(),
        )
    }

    type AxisOperations = MetalAxisReductionOps;
    type ScanOperations = MetalScanOps;
}

// SAFETY: Provider kernels overwrite every logical output on success without reading prior contents.
unsafe impl ReductionProvider<u32> for MetalProvider {
    type AxisOperations = MetalAxisReductionOps;
    type ScanOperations = MetalScanOps;
}

// SAFETY: Provider kernels overwrite every logical output on success without reading prior contents.
unsafe impl ReductionProvider<i32> for MetalProvider {
    type AxisOperations = MetalAxisReductionOps;
    type ScanOperations = MetalScanOps;
}

// SAFETY: `MetalCrossEntropyOps` initializes both forward outputs and only
// accumulates backward gradients into initialized destinations.
unsafe impl CrossEntropyProvider for MetalProvider {
    type Operations = MetalCrossEntropyOps;
}

impl RandomInitProvider<f32> for MetalProvider {
    type Operations = MetalRandomOps;
}

impl RotateHalfProvider<f32> for MetalProvider {
    type Operations = MetalElementwiseOps;
}

impl ParameterizedElementwiseProvider for MetalProvider {
    type Operations = MetalParameterizedUnaryOps;
}

impl StatefulUpdateProvider for MetalProvider {
    type Operations = hephaestus_metal::MetalStatefulUpdateOps;
}

impl StaggeredProvider for MetalProvider {
    type Operations = MetalStaggered3DOps;
}

// SAFETY: `MetalPoolingOps` initializes forward outputs and only accumulates
// backward gradients into initialized destinations.
unsafe impl<T> PoolingProvider<T> for MetalProvider
where
    T: Scalar + leto_ops::Scalar,
    MetalPoolingOps: PoolingOps<MetalDevice, T>,
{
    type Operations = MetalPoolingOps;
}

// SAFETY: `MetalSlidingWindowOps` initializes unfold outputs and clears fold
// outputs before accumulating, as required by the Hephaestus contract.
unsafe impl<T> UnfoldFoldProvider<T> for MetalProvider
where
    T: Scalar + leto_ops::Scalar,
    MetalSlidingWindowOps: SlidingWindowOps<MetalDevice, T>,
{
    type Operations = MetalSlidingWindowOps;
}

impl<T> CrossProductProvider<T> for MetalProvider
where
    T: Scalar + DialectScalar<Wgsl>,
    MetalCrossProductOps: CrossProductOps<MetalDevice, T>,
{
    type Operations = MetalCrossProductOps;
}
