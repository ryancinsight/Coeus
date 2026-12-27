use super::unsupported_f16::{
    UnsupportedF16ConvOps, UnsupportedF16PoolOps, UnsupportedF16WindowOps,
};
use coeus_accelerator::{
    argmax_last_dim_u32, fused_flash_decode, fused_flash_decode_multi_query,
    fused_flash_decode_paged, fused_flash_decode_paged_two_tier, fused_flash_decode_two_tier,
    fused_invert_unit_lower_tri, fused_q4_gate_up_swiglu, fused_q4_matmul, fused_q8_gate_up_swiglu,
    fused_q8_matmul, fused_quest_select_blocks, fused_quest_select_blocks_into, fused_rms_norm,
    fused_rms_norm_offset, fused_rms_norm_residual, fused_rope, fused_swiglu,
    ActivationUnaryOperations, ArgReduceProvider, ArithmeticUnaryOperations, AttentionProvider,
    CatProvider, ConvolutionProvider, CrossEntropyProvider, CrossProductProvider,
    ElementwiseProvider, EmbeddingProvider, FlashDecodeProvider, HephaestusProvider,
    LinearAttentionProvider, MatmulProvider, ParameterizedElementwiseProvider, PoolingProvider,
    QuantizedMatmulProvider, RandomInitProvider, ReductionProvider, RmsNormProvider,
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
    MetalElementwiseOps, MetalEmbeddingOps, MetalFlashAttentionDecodeOps, MetalLinearAttentionOps,
    MetalParameterizedUnaryOps, MetalPoolingOps, MetalQuantizedMatmulOps, MetalRandomOps,
    MetalRmsNormOps, MetalRotaryEmbeddingOps, MetalScanOps, MetalSlidingWindowOps,
    MetalStaggered3DOps, MetalSwiGluOps, StoragePoolStats,
};
use hephaestus_wgpu::BindGroupCacheStats;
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

    // Prefer >=10 storage buffers per stage (Cycle 17 9-storage SparseMoL/MLP-router kernels);
    // degrade cleanly to 8 on portable adapters that reject 10.
    const STORAGE_TIERS: [(u32, Option<u32>); 2] = [(10, Some(11)), (8, None)];
    for (storage_limit, total_bufs) in STORAGE_TIERS {
        for max_buffer_size in BUFFER_TIERS {
            let required_limits = DeviceLimits {
                max_buffer_size,
                max_compute_workgroup_size_x: 256,
                max_compute_workgroup_size_y: 256,
                max_compute_workgroup_size_z: 64,
                max_compute_invocations_per_workgroup: 256,
                max_compute_workgroup_storage_size: 16_352,
                max_storage_buffers_per_shader_stage: Some(storage_limit),
                max_buffers_and_acceleration_structures_per_shader_stage: total_bufs,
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
    }
    MetalDevice::try_default()
}

/// Return a reference to the process-wide shared [`MetalDevice`], initializing
/// it lazily on first use with high-memory limits and optional `ShaderF16` /
/// `Subgroups` features.
///
/// # Errors
///
/// Returns a typed Hephaestus acquisition error if no Metal device is available.
pub fn metal_device() -> hephaestus_core::Result<&'static MetalDevice> {
    MetalProvider::try_device()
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

/// Return a snapshot of the active Metal device's size-class slab pool stats.
///
/// # Errors
///
/// Returns a typed Hephaestus acquisition error if no Metal device is available.
pub fn metal_storage_pool_stats() -> hephaestus_core::Result<StoragePoolStats> {
    let device = MetalProvider::try_device()?;
    Ok(device.storage_pool_stats())
}

/// Drain all idle buffers held in the active Metal device's size-class slab pool.
///
/// Automatically clears the dynamic-offset bind-group cache so retained slab
/// references held by cached bind groups are released promptly.
///
/// # Errors
///
/// Returns a typed Hephaestus acquisition error if no Metal device is available.
pub fn drain_metal_storage_pool() -> hephaestus_core::Result<()> {
    let device = MetalProvider::try_device()?;
    device.drain_storage_pool();
    Ok(())
}

/// Return a snapshot of the active Metal device's bind-group cache telemetry.
///
/// Cached dynamic-offset bind groups retain strong `wgpu::Buffer` handles (up to
/// 8,192 entries). Call [`clear_metal_bind_group_cache`] at model or phase
/// boundaries to release memory eagerly; [`drain_metal_storage_pool`] also
/// clears this cache automatically.
///
/// # Errors
///
/// Returns a typed Hephaestus acquisition error if no Metal device is available.
pub fn metal_bind_group_cache_stats() -> hephaestus_core::Result<BindGroupCacheStats> {
    let device = MetalProvider::try_device()?;
    Ok(device.wgpu_device().bind_group_cache_stats())
}

/// Clear all entries held in the active Metal device's bind-group cache.
///
/// Safe to call at model or phase boundaries to eagerly release strong
/// `wgpu::Buffer` handles retained by cached dynamic-offset bind groups (up to
/// 8,192 entries); subsequent dispatches rebuild entries lazily. Also invoked
/// automatically by [`drain_metal_storage_pool`].
///
/// # Errors
///
/// Returns a typed Hephaestus acquisition error if no Metal device is available.
pub fn clear_metal_bind_group_cache() -> hephaestus_core::Result<()> {
    let device = MetalProvider::try_device()?;
    device.wgpu_device().clear_bind_group_cache();
    Ok(())
}

// SAFETY: Metal buffers retain the WGPU/Metal device context and WGPU queue
// submission supplies the synchronization boundary required by the handle.
unsafe impl HephaestusProvider for MetalProvider {
    type Device = MetalDevice;
    type Error = coeus_accelerator::HephaestusBackendError;
    const NAME: &'static str = "metal";
    const POOL_BUFFERS: bool = true;
    const SUPPORTS_FILL_ZERO: bool = true;
    const USES_SLAB_POOL: bool = true;

    fn fill_zero_buffer<T: Scalar>(
        device: &Self::Device,
        buffer: &mut <Self::Device as hephaestus_core::ComputeDevice>::Buffer<T>,
    ) -> Option<hephaestus_core::Result<()>> {
        Some(device.clear_buffer_zero(buffer))
    }

    fn alloc_slab_uninitialized<T: eunomia::Pod>(
        device: &Self::Device,
        len: usize,
    ) -> Option<hephaestus_core::Result<<Self::Device as hephaestus_core::ComputeDevice>::Buffer<T>>>
    {
        Some(device.allocate_uninitialized_slab(len))
    }

    fn recycle_slab_buffer<T: eunomia::Pod>(
        device: &Self::Device,
        buffer: <Self::Device as hephaestus_core::ComputeDevice>::Buffer<T>,
    ) {
        device.recycle_storage_buffer(buffer);
    }

    fn drain_slab_pool(device: &Self::Device) {
        device.drain_storage_pool();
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

impl FlashDecodeProvider<f32> for MetalProvider {
    type Operations = MetalFlashAttentionDecodeOps;
}

impl FlashDecodeProvider<F16> for MetalProvider {
    type Operations = MetalFlashAttentionDecodeOps;
}

impl LinearAttentionProvider<f32> for MetalProvider {
    type Operations = MetalLinearAttentionOps;
}

impl LinearAttentionProvider<F16> for MetalProvider {
    type Operations = MetalLinearAttentionOps;
}

impl QuantizedMatmulProvider<f32> for MetalProvider {
    type Operations = MetalQuantizedMatmulOps;
}

impl QuantizedMatmulProvider<F16> for MetalProvider {
    type Operations = MetalQuantizedMatmulOps;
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

    fn try_rms_norm_offset(
        x: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
        x_offset: usize,
        weight: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
        rows: usize,
        hidden: usize,
        eps: f32,
    ) -> Option<
        hephaestus_core::Result<<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>>,
    > {
        Some(fused_rms_norm_offset::<Self, f32>(
            x, x_offset, weight, rows, hidden, eps,
        ))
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

    fn try_flash_decode(
        q: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
        k: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
        v: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
        cfg: hephaestus_core::FlashDecodeConfig,
    ) -> Option<
        hephaestus_core::Result<<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>>,
    > {
        Some(fused_flash_decode::<Self, f32>(q, k, v, cfg))
    }

    fn try_flash_decode_paged(
        q: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
        k_blocks: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
        v_blocks: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
        block_indices: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<u32>,
        cfg: hephaestus_core::FlashDecodeConfig,
        blocks_per_head: usize,
        block_size: usize,
        total_valid_tokens: usize,
    ) -> Option<
        hephaestus_core::Result<<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>>,
    > {
        Some(fused_flash_decode_paged::<Self, f32>(
            q,
            k_blocks,
            v_blocks,
            block_indices,
            cfg,
            blocks_per_head,
            block_size,
            total_valid_tokens,
        ))
    }

    fn try_flash_decode_two_tier(
        q: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
        k1: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
        v1: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
        k2: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
        v2: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
        cfg: hephaestus_core::FlashDecodeConfig,
        kv2_stride: usize,
        kv2_len: usize,
    ) -> Option<
        hephaestus_core::Result<<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>>,
    > {
        Some(fused_flash_decode_two_tier::<Self, f32>(
            q, k1, v1, k2, v2, cfg, kv2_stride, kv2_len,
        ))
    }

    fn try_flash_decode_paged_two_tier(
        q: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
        k_blocks: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
        v_blocks: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
        block_indices: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<u32>,
        k_tail: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
        v_tail: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
        cfg: hephaestus_core::FlashDecodeConfig,
        blocks_per_head: usize,
        block_size: usize,
        total_paged_tokens: usize,
        tail_stride: usize,
        tail_len: usize,
    ) -> Option<
        hephaestus_core::Result<<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>>,
    > {
        Some(fused_flash_decode_paged_two_tier::<Self, f32>(
            q,
            k_blocks,
            v_blocks,
            block_indices,
            k_tail,
            v_tail,
            cfg,
            blocks_per_head,
            block_size,
            total_paged_tokens,
            tail_stride,
            tail_len,
        ))
    }

    fn try_quest_select_blocks(
        q: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
        k_min: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
        k_max: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
        cfg: hephaestus_core::QuestSelectConfig,
    ) -> Option<
        hephaestus_core::Result<<Self::Device as hephaestus_core::ComputeDevice>::Buffer<u32>>,
    > {
        Some(fused_quest_select_blocks::<Self, f32>(q, k_min, k_max, cfg))
    }

    fn try_quest_select_blocks_into(
        q: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
        k_min: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
        k_max: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
        out_indices: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<u32>,
        cfg: hephaestus_core::QuestSelectConfig,
    ) -> Option<hephaestus_core::Result<()>> {
        Some(fused_quest_select_blocks_into::<Self, f32>(
            q,
            k_min,
            k_max,
            out_indices,
            cfg,
        ))
    }

    fn try_invert_unit_lower_tri(
        a: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
        batch: usize,
        n: usize,
    ) -> Option<
        hephaestus_core::Result<<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>>,
    > {
        Some(fused_invert_unit_lower_tri::<Self, f32>(a, batch, n))
    }

    fn try_rms_norm_residual(
        x: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
        residual: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
        weight: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
        rows: usize,
        hidden: usize,
        eps: f32,
    ) -> Option<
        hephaestus_core::Result<(
            <Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
            <Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
        )>,
    > {
        Some(fused_rms_norm_residual::<Self, f32>(
            x, residual, weight, rows, hidden, eps,
        ))
    }

    fn try_flash_decode_multi_query(
        q: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
        k: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
        v: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
        cfg: hephaestus_core::FlashDecodeConfig,
        seq_q: usize,
    ) -> Option<
        hephaestus_core::Result<<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>>,
    > {
        Some(fused_flash_decode_multi_query::<Self, f32>(
            q, k, v, cfg, seq_q,
        ))
    }

    fn try_q4_matmul(
        a: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
        q_weights: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<u32>,
        scales_biases: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<u32>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Option<
        hephaestus_core::Result<<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>>,
    > {
        Some(fused_q4_matmul::<Self, f32>(
            a,
            q_weights,
            scales_biases,
            m,
            n,
            k,
        ))
    }

    fn try_q4_gate_up_swiglu(
        a: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
        gate_q: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<u32>,
        gate_sb: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<u32>,
        up_q: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<u32>,
        up_sb: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<u32>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Option<
        hephaestus_core::Result<<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>>,
    > {
        Some(fused_q4_gate_up_swiglu::<Self, f32>(
            a, gate_q, gate_sb, up_q, up_sb, m, n, k,
        ))
    }

    fn try_q8_matmul(
        a: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
        q_weights: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<u32>,
        scales_biases: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<u32>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Option<
        hephaestus_core::Result<<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>>,
    > {
        Some(fused_q8_matmul::<Self, f32>(
            a,
            q_weights,
            scales_biases,
            m,
            n,
            k,
        ))
    }

    fn try_q8_gate_up_swiglu(
        a: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>,
        gate_q: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<u32>,
        gate_sb: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<u32>,
        up_q: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<u32>,
        up_sb: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<u32>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Option<
        hephaestus_core::Result<<Self::Device as hephaestus_core::ComputeDevice>::Buffer<f32>>,
    > {
        Some(fused_q8_gate_up_swiglu::<Self, f32>(
            a, gate_q, gate_sb, up_q, up_sb, m, n, k,
        ))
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

    fn try_rms_norm_offset(
        x: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
        x_offset: usize,
        weight: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
        rows: usize,
        hidden: usize,
        eps: f32,
    ) -> Option<
        hephaestus_core::Result<<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>>,
    > {
        Some(fused_rms_norm_offset::<Self, F16>(
            x, x_offset, weight, rows, hidden, eps,
        ))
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

    fn try_flash_decode(
        q: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
        k: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
        v: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
        cfg: hephaestus_core::FlashDecodeConfig,
    ) -> Option<
        hephaestus_core::Result<<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>>,
    > {
        Some(fused_flash_decode::<Self, F16>(q, k, v, cfg))
    }

    fn try_flash_decode_paged(
        q: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
        k_blocks: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
        v_blocks: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
        block_indices: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<u32>,
        cfg: hephaestus_core::FlashDecodeConfig,
        blocks_per_head: usize,
        block_size: usize,
        total_valid_tokens: usize,
    ) -> Option<
        hephaestus_core::Result<<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>>,
    > {
        Some(fused_flash_decode_paged::<Self, F16>(
            q,
            k_blocks,
            v_blocks,
            block_indices,
            cfg,
            blocks_per_head,
            block_size,
            total_valid_tokens,
        ))
    }

    fn try_flash_decode_two_tier(
        q: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
        k1: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
        v1: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
        k2: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
        v2: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
        cfg: hephaestus_core::FlashDecodeConfig,
        kv2_stride: usize,
        kv2_len: usize,
    ) -> Option<
        hephaestus_core::Result<<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>>,
    > {
        Some(fused_flash_decode_two_tier::<Self, F16>(
            q, k1, v1, k2, v2, cfg, kv2_stride, kv2_len,
        ))
    }

    fn try_flash_decode_paged_two_tier(
        q: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
        k_blocks: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
        v_blocks: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
        block_indices: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<u32>,
        k_tail: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
        v_tail: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
        cfg: hephaestus_core::FlashDecodeConfig,
        blocks_per_head: usize,
        block_size: usize,
        total_paged_tokens: usize,
        tail_stride: usize,
        tail_len: usize,
    ) -> Option<
        hephaestus_core::Result<<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>>,
    > {
        Some(fused_flash_decode_paged_two_tier::<Self, F16>(
            q,
            k_blocks,
            v_blocks,
            block_indices,
            k_tail,
            v_tail,
            cfg,
            blocks_per_head,
            block_size,
            total_paged_tokens,
            tail_stride,
            tail_len,
        ))
    }

    fn try_quest_select_blocks(
        q: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
        k_min: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
        k_max: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
        cfg: hephaestus_core::QuestSelectConfig,
    ) -> Option<
        hephaestus_core::Result<<Self::Device as hephaestus_core::ComputeDevice>::Buffer<u32>>,
    > {
        Some(fused_quest_select_blocks::<Self, F16>(q, k_min, k_max, cfg))
    }

    fn try_quest_select_blocks_into(
        q: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
        k_min: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
        k_max: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
        out_indices: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<u32>,
        cfg: hephaestus_core::QuestSelectConfig,
    ) -> Option<hephaestus_core::Result<()>> {
        Some(fused_quest_select_blocks_into::<Self, F16>(
            q,
            k_min,
            k_max,
            out_indices,
            cfg,
        ))
    }

    fn try_invert_unit_lower_tri(
        a: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
        batch: usize,
        n: usize,
    ) -> Option<
        hephaestus_core::Result<<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>>,
    > {
        Some(fused_invert_unit_lower_tri::<Self, F16>(a, batch, n))
    }

    fn try_rms_norm_residual(
        x: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
        residual: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
        weight: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
        rows: usize,
        hidden: usize,
        eps: f32,
    ) -> Option<
        hephaestus_core::Result<(
            <Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
            <Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
        )>,
    > {
        Some(fused_rms_norm_residual::<Self, F16>(
            x, residual, weight, rows, hidden, eps,
        ))
    }

    fn try_flash_decode_multi_query(
        q: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
        k: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
        v: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
        cfg: hephaestus_core::FlashDecodeConfig,
        seq_q: usize,
    ) -> Option<
        hephaestus_core::Result<<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>>,
    > {
        Some(fused_flash_decode_multi_query::<Self, F16>(
            q, k, v, cfg, seq_q,
        ))
    }

    fn try_q4_matmul(
        a: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
        q_weights: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<u32>,
        scales_biases: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<u32>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Option<
        hephaestus_core::Result<<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>>,
    > {
        Some(fused_q4_matmul::<Self, F16>(
            a,
            q_weights,
            scales_biases,
            m,
            n,
            k,
        ))
    }

    fn try_q4_gate_up_swiglu(
        a: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
        gate_q: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<u32>,
        gate_sb: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<u32>,
        up_q: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<u32>,
        up_sb: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<u32>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Option<
        hephaestus_core::Result<<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>>,
    > {
        Some(fused_q4_gate_up_swiglu::<Self, F16>(
            a, gate_q, gate_sb, up_q, up_sb, m, n, k,
        ))
    }

    fn try_q8_matmul(
        a: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
        q_weights: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<u32>,
        scales_biases: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<u32>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Option<
        hephaestus_core::Result<<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>>,
    > {
        Some(fused_q8_matmul::<Self, F16>(
            a,
            q_weights,
            scales_biases,
            m,
            n,
            k,
        ))
    }

    fn try_q8_gate_up_swiglu(
        a: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>,
        gate_q: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<u32>,
        gate_sb: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<u32>,
        up_q: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<u32>,
        up_sb: &<Self::Device as hephaestus_core::ComputeDevice>::Buffer<u32>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Option<
        hephaestus_core::Result<<Self::Device as hephaestus_core::ComputeDevice>::Buffer<F16>>,
    > {
        Some(fused_q8_gate_up_swiglu::<Self, F16>(
            a, gate_q, gate_sb, up_q, up_sb, m, n, k,
        ))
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
