use super::unsupported_f16::{
    UnsupportedF16ConvOps, UnsupportedF16PoolOps, UnsupportedF16WindowOps,
};
use coeus_accelerator::{
    argmax_last_dim_u32, fused_rms_norm, fused_rope, fused_swiglu, ActivationUnaryOperations,
    ArgReduceProvider, ArithmeticUnaryOperations, AttentionProvider, CatProvider,
    ConvolutionProvider, CrossEntropyProvider, CrossProductProvider, ElementwiseProvider,
    EmbeddingProvider, HephaestusProvider, MatmulProvider, ParameterizedElementwiseProvider,
    PoolingProvider, RandomInitProvider, ReductionProvider, RmsNormProvider,
    RotaryEmbeddingProvider, RotateHalfProvider, ScalarPowerProvider, StaggeredProvider,
    StatefulUpdateProvider, SwiGluProvider, UnfoldFoldProvider,
};
use coeus_core::Scalar;
use eunomia::F16;
use hephaestus_core::{
    ComputeDeviceAcquisition, ComputeDeviceCapabilities, CrossProductOps, DeviceFeature,
    DeviceLimits, DevicePreference, DialectScalar, Wgsl,
};
use hephaestus_metal::{
    MetalArgReduceOps, MetalAttentionOps, MetalAxisReductionOps, MetalCatOps, MetalConvolutionOps,
    MetalCrossEntropyOps, MetalCrossProductOps, MetalDenseProductOps, MetalDevice,
    MetalElementwiseOps, MetalEmbeddingOps, MetalParameterizedUnaryOps, MetalPoolingOps,
    MetalRandomOps, MetalRmsNormOps, MetalRotaryEmbeddingOps, MetalScanOps, MetalSlidingWindowOps,
    MetalStaggered3DOps, MetalSwiGluOps,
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
    let optional_features = [DeviceFeature::ShaderF16, DeviceFeature::Subgroups];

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

/// Return whether the active Metal device has `Subgroups` enabled.
///
/// # Errors
///
/// Returns a typed Hephaestus acquisition error if no Metal device is available.
pub fn metal_supports_subgroups() -> hephaestus_core::Result<bool> {
    let device = MetalProvider::try_device()?;
    Ok(device.supports_device_feature(DeviceFeature::Subgroups))
}

// SAFETY: Metal buffers retain the WGPU/Metal device context and WGPU queue
// submission supplies the synchronization boundary required by the handle.
unsafe impl HephaestusProvider for MetalProvider {
    type Device = MetalDevice;
    type Error = coeus_accelerator::HephaestusBackendError;
    const NAME: &'static str = "metal";
    const POOL_BUFFERS: bool = true;
    const SUPPORTS_FILL_ZERO: bool = true;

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

    fn with_batch<R>(
        device: &Self::Device,
        f: impl FnOnce(&Self::Device) -> Result<R, Self::Error>,
    ) -> Result<R, Self::Error> {
        let guard = device.begin_batch();
        let result = f(device);
        let end_result = guard.finish();
        match (result, end_result) {
            (Ok(value), Ok(())) => Ok(value),
            (Ok(_), Err(source)) => Err(coeus_accelerator::HephaestusBackendError::device(
                "with_batch",
                source,
            )),
            (Err(err), Ok(())) => Err(err),
            (Err(inner_err), Err(flush_err)) => {
                Err(coeus_accelerator::HephaestusBackendError::device(
                    "with_batch",
                    hephaestus_core::HephaestusError::DispatchFailed {
                        message: format!("{inner_err} (batch flush also failed: {flush_err})"),
                    },
                ))
            }
        }
    }

    fn flush_batch(device: &Self::Device) -> hephaestus_core::Result<()> {
        device.flush_batch()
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

impl ConvolutionProvider<F16> for MetalProvider {
    type Operations = UnsupportedF16ConvOps;
}

// SAFETY: `MetalDenseProductOps` fully initializes each product output before
// returning success.
unsafe impl MatmulProvider<f32> for MetalProvider {
    type Operations = MetalDenseProductOps;
}

// SAFETY: `MetalDenseProductOps` fully initializes each product output before
// returning success.
unsafe impl MatmulProvider<F16> for MetalProvider {
    type Operations = MetalDenseProductOps;
}

// SAFETY: `MetalAttentionOps` initializes both forward outputs and only
// accumulates backward gradients into initialized destinations.
unsafe impl AttentionProvider<f32> for MetalProvider {
    type Operations = MetalAttentionOps;
}

impl RmsNormProvider<f32> for MetalProvider {
    type Operations = MetalRmsNormOps;
}

impl RmsNormProvider<F16> for MetalProvider {
    type Operations = MetalRmsNormOps;
}

impl RotaryEmbeddingProvider<f32> for MetalProvider {
    type Operations = MetalRotaryEmbeddingOps;
}

impl RotaryEmbeddingProvider<F16> for MetalProvider {
    type Operations = MetalRotaryEmbeddingOps;
}

impl SwiGluProvider<f32> for MetalProvider {
    type Operations = MetalSwiGluOps;
}

impl SwiGluProvider<F16> for MetalProvider {
    type Operations = MetalSwiGluOps;
}

impl ArgReduceProvider<f32> for MetalProvider {
    type Operations = MetalArgReduceOps;
}

impl ArgReduceProvider<F16> for MetalProvider {
    type Operations = MetalArgReduceOps;
}

// SAFETY: Provider kernels overwrite every logical output on success without reading prior contents.
unsafe impl ElementwiseProvider<f32> for MetalProvider {
    type Operations = MetalElementwiseOps;
    type UnaryOperations = ActivationUnaryOperations;

    fn try_rms_norm(
        x: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
        weight: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
        rows: usize,
        hidden: usize,
        eps: f32,
    ) -> Option<
        hephaestus_core::Result<<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>>,
    > {
        Some(fused_rms_norm::<Self, f32>(x, weight, rows, hidden, eps))
    }

    fn try_swiglu(
        gate: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
        up: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
        len: usize,
    ) -> Option<
        hephaestus_core::Result<<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>>,
    > {
        Some(fused_swiglu::<Self, f32>(gate, up, len))
    }
}

// SAFETY: Provider kernels overwrite every logical output on success without reading prior contents.
unsafe impl ElementwiseProvider<F16> for MetalProvider {
    type Operations = MetalElementwiseOps;
    type UnaryOperations = ActivationUnaryOperations;

    fn try_rms_norm(
        x: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
        weight: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
        rows: usize,
        hidden: usize,
        eps: f32,
    ) -> Option<
        hephaestus_core::Result<<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>>,
    > {
        Some(fused_rms_norm::<Self, F16>(x, weight, rows, hidden, eps))
    }

    fn try_swiglu(
        gate: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
        up: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
        len: usize,
    ) -> Option<
        hephaestus_core::Result<<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>>,
    > {
        Some(fused_swiglu::<Self, F16>(gate, up, len))
    }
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
unsafe impl ScalarPowerProvider<F16> for MetalProvider {
    type Operations = MetalElementwiseOps;
}

// SAFETY: Provider kernels overwrite every logical output on success without reading prior contents.
unsafe impl ReductionProvider<f32> for MetalProvider {
    type AxisOperations = MetalAxisReductionOps;
    type ScanOperations = MetalScanOps;

    fn try_argmax_last_dim_u32(
        input: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
        rows: usize,
        cols: usize,
    ) -> Option<
        hephaestus_core::Result<<Self::Device as hephaestus_core::ComputeDevice>::Buffer<u32>>,
    > {
        Some(argmax_last_dim_u32::<Self, f32>(input, rows, cols))
    }
}

// SAFETY: Provider kernels overwrite every logical output on success without reading prior contents.
unsafe impl ReductionProvider<F16> for MetalProvider {
    type AxisOperations = MetalAxisReductionOps;
    type ScanOperations = MetalScanOps;

    fn try_argmax_last_dim_u32(
        input: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
        rows: usize,
        cols: usize,
    ) -> Option<
        hephaestus_core::Result<<Self::Device as hephaestus_core::ComputeDevice>::Buffer<u32>>,
    > {
        Some(argmax_last_dim_u32::<Self, F16>(input, rows, cols))
    }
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

impl RandomInitProvider<F16> for MetalProvider {
    type Operations = MetalRandomOps;
}

impl RotateHalfProvider<f32> for MetalProvider {
    type Operations = MetalElementwiseOps;
    const SUPPORTS_FUSED_ROPE: bool = true;

    fn try_rope(
        x: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
        cos: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
        sin: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
        batch: usize,
        heads: usize,
        seq_len: usize,
        head_dim: usize,
        pos_offset: usize,
    ) -> Option<
        hephaestus_core::Result<<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>>,
    > {
        Some(fused_rope::<Self, f32>(
            x, cos, sin, batch, heads, seq_len, head_dim, pos_offset,
        ))
    }
}

impl RotateHalfProvider<F16> for MetalProvider {
    type Operations = MetalElementwiseOps;
    const SUPPORTS_FUSED_ROPE: bool = true;

    fn try_rope(
        x: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
        cos: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
        sin: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
        batch: usize,
        heads: usize,
        seq_len: usize,
        head_dim: usize,
        pos_offset: usize,
    ) -> Option<
        hephaestus_core::Result<<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>>,
    > {
        Some(fused_rope::<Self, F16>(
            x, cos, sin, batch, heads, seq_len, head_dim, pos_offset,
        ))
    }
}

impl EmbeddingProvider<f32> for MetalProvider {
    type Operations = MetalEmbeddingOps;
}

impl EmbeddingProvider<F16> for MetalProvider {
    type Operations = MetalEmbeddingOps;
}

impl CatProvider<f32> for MetalProvider {
    type Operations = MetalCatOps;
}

impl CatProvider<F16> for MetalProvider {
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

macro_rules! impl_metal_window_providers {
    ($($ty:ty),+ $(,)?) => {
        $(
            // SAFETY: `MetalPoolingOps` initializes forward outputs and only accumulates
            // backward gradients into initialized destinations.
            unsafe impl PoolingProvider<$ty> for MetalProvider {
                type Operations = MetalPoolingOps;
            }

            // SAFETY: `MetalSlidingWindowOps` initializes unfold outputs and clears fold
            // outputs before accumulating, as required by the Hephaestus contract.
            unsafe impl UnfoldFoldProvider<$ty> for MetalProvider {
                type Operations = MetalSlidingWindowOps;
            }
        )+
    };
}

impl_metal_window_providers!(f32, f64, i32, u32);

// SAFETY: `UnsupportedF16PoolOps` always returns `Err(HephaestusError::Unsupported)`
// without touching output storage.
unsafe impl PoolingProvider<F16> for MetalProvider {
    type Operations = UnsupportedF16PoolOps;
}

// SAFETY: `UnsupportedF16WindowOps` always returns `Err(HephaestusError::Unsupported)`
// without touching output storage.
unsafe impl UnfoldFoldProvider<F16> for MetalProvider {
    type Operations = UnsupportedF16WindowOps;
}

impl<T> CrossProductProvider<T> for MetalProvider
where
    T: Scalar + DialectScalar<Wgsl>,
    MetalCrossProductOps: CrossProductOps<MetalDevice, T>,
{
    type Operations = MetalCrossProductOps;
}
