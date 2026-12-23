use coeus_accelerator::{
    ActivationUnaryOperations, ArithmeticUnaryOperations, AttentionProvider, CatProvider,
    ConvolutionProvider, CrossEntropyProvider, CrossProductProvider, ElementwiseProvider,
    EmbeddingProvider, HephaestusProvider, MatmulProvider, ParameterizedElementwiseProvider,
    PoolingProvider, RandomInitProvider, ReductionProvider, RotateHalfProvider,
    ScalarPowerProvider, StaggeredProvider, StatefulUpdateProvider, UnfoldFoldProvider,
};
use coeus_core::Scalar;
use hephaestus_core::{
    ComputeDeviceAcquisition, ComputeDeviceCapabilities, CrossProductOps, DeviceFeature,
    DeviceLimits, DevicePreference, DialectScalar, PoolingOps, SlidingWindowOps, Wgsl,
};
use hephaestus_metal::{
    MetalAttentionOps, MetalAxisReductionOps, MetalCatOps, MetalConvolutionOps,
    MetalCrossEntropyOps, MetalCrossProductOps, MetalDenseProductOps, MetalDevice,
    MetalElementwiseOps, MetalEmbeddingOps, MetalParameterizedUnaryOps, MetalPoolingOps,
    MetalRandomOps, MetalScanOps, MetalSlidingWindowOps, MetalStaggered3DOps,
};
use std::sync::{Mutex, OnceLock, PoisonError};

static METAL_DEVICE: OnceLock<MetalDevice> = OnceLock::new();
static METAL_INIT_LOCK: Mutex<()> = Mutex::new(());

/// Provider marker for the native Metal device.
#[derive(Debug, Clone, Copy, Default)]
pub struct MetalProvider;

fn acquire_metal_device() -> hephaestus_core::Result<MetalDevice> {
    // Progressive buffer and storage-binding limits so Apple Silicon hosts get
    // large allocations and single-slot shader bindings (e.g. >128 MiB LLM
    // embedding tables) while portable hosts degrade cleanly.
    const BUFFER_TIERS: [u64; 4] = [2_u64 << 30, 1_u64 << 30, 512_u64 << 20, 256_u64 << 20];
    let optional_features = [DeviceFeature::ShaderF16];

    for max_buffer_size in BUFFER_TIERS {
        let required_limits = DeviceLimits {
            max_buffer_size,
            max_compute_workgroup_size_x: 256,
            max_compute_workgroup_size_y: 256,
            max_compute_workgroup_size_z: 64,
            max_compute_invocations_per_workgroup: 256,
            max_compute_workgroup_storage_size: 16_352,
            max_storage_buffers_per_shader_stage: Some(8),
            max_buffers_and_acceleration_structures_per_shader_stage: None,
            max_storage_buffer_binding_size: Some(max_buffer_size),
            max_uniform_buffer_binding_size: None,
            max_immediate_size: 0,
        };
        if let Ok(device) = MetalDevice::try_acquire_device(
            "hephaestus-metal-device",
            DevicePreference::HighPerformance,
            &optional_features,
            required_limits,
        ) {
            return Ok(device);
        }
    }
    MetalDevice::try_default()
}

/// Return the active Metal device's enabled compute limits, including
/// `max_storage_buffer_binding_size` and `max_uniform_buffer_binding_size`.
///
/// # Errors
///
/// Returns a typed Hephaestus acquisition error if no Metal device is available.
pub fn metal_device_limits() -> hephaestus_core::Result<DeviceLimits> {
    let device = MetalProvider::try_device()?;
    Ok(device.device_limits())
}

/// Return whether the active Metal device has `ShaderF16` enabled.
///
/// # Errors
///
/// Returns a typed Hephaestus acquisition error if no Metal device is available.
pub fn metal_supports_f16() -> hephaestus_core::Result<bool> {
    let device = MetalProvider::try_device()?;
    Ok(device.supports_device_feature(DeviceFeature::ShaderF16))
}

// SAFETY: Metal buffers retain the WGPU/Metal device context and WGPU queue
// submission supplies the synchronization boundary required by the handle.
unsafe impl HephaestusProvider for MetalProvider {
    type Device = MetalDevice;
    type Error = coeus_accelerator::HephaestusBackendError;
    const NAME: &'static str = "metal";
    const POOL_BUFFERS: bool = true;

    fn fill_zero_buffer<T: Scalar>(
        device: &Self::Device,
        buffer: &mut <Self::Device as hephaestus_core::ComputeDevice>::Buffer<T>,
    ) -> Option<hephaestus_core::Result<()>> {
        use hephaestus_core::{CommandStream, KernelDevice};
        Some((|| {
            let mut stream = device.stream()?;
            stream.fill_zero(buffer)?;
            stream.submit()
        })())
    }

    fn try_device() -> hephaestus_core::Result<&'static Self::Device> {
        if let Some(device) = METAL_DEVICE.get() {
            return Ok(device);
        }
        let _guard = METAL_INIT_LOCK
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(device) = METAL_DEVICE.get() {
            return Ok(device);
        }
        let candidate = acquire_metal_device()?;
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

impl EmbeddingProvider<f32> for MetalProvider {
    type Operations = MetalEmbeddingOps;
}

impl CatProvider<f32> for MetalProvider {
    type Operations = MetalCatOps;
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
