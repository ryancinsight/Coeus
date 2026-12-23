use crate::backend::{try_get_wgpu_context, WgpuBackend, WgpuBackendError};
use coeus_accelerator::{AttentionBackend, AttentionProvider, HephaestusProvider};
use coeus_core::Layout;
use hephaestus_wgpu::{WgpuAttentionOps, WgpuDevice};

// SAFETY: `HephaestusStorage` retains the provider buffer behind `Arc`, and the
// process-global device owns queue synchronization for every submitted kernel.
unsafe impl HephaestusProvider for WgpuBackend {
    type Device = WgpuDevice;
    type Error = WgpuBackendError;

    const NAME: &'static str = "wgpu";
    const POOL_BUFFERS: bool = true;
    const SUPPORTS_FILL_ZERO: bool = true;
    const USES_SLAB_POOL: bool = true;

    fn fill_zero_buffer<T: coeus_core::Scalar>(
        device: &Self::Device,
        buffer: &mut <Self::Device as hephaestus_core::ComputeDevice>::Buffer<T>,
    ) -> Option<hephaestus_core::Result<()>> {
        Some(device.clear_buffer_zero(buffer))
    }

    fn alloc_slab_uninitialized<T: coeus_accelerator::Pod>(
        device: &Self::Device,
        len: usize,
    ) -> Option<hephaestus_core::Result<<Self::Device as hephaestus_core::ComputeDevice>::Buffer<T>>>
    {
        Some(device.allocate_uninitialized_slab(len))
    }

    fn recycle_slab_buffer<T: coeus_accelerator::Pod>(
        device: &Self::Device,
        buffer: <Self::Device as hephaestus_core::ComputeDevice>::Buffer<T>,
    ) {
        device.recycle_storage_buffer(buffer);
    }

    fn drain_slab_pool(device: &Self::Device) {
        device.drain_storage_pool();
    }

    fn try_device() -> hephaestus_core::Result<&'static Self::Device> {
        try_get_wgpu_context().map(|context| &context.hephaestus_device)
    }
}

// SAFETY: `WgpuAttentionOps` initializes both forward outputs before a
// successful return and accumulates backward gradients into initialized
// destinations, as required by the Hephaestus attention contract.
unsafe impl AttentionProvider<f32> for WgpuBackend {
    type Operations = WgpuAttentionOps;
}

impl AttentionBackend<f32> for WgpuBackend {
    type Provider = Self;
}

// SAFETY: Overwrite methods initialize every logical output on success; accumulation methods require initialized outputs.
unsafe impl coeus_ops::AttentionOps<f32> for WgpuBackend {
    fn sdp_attention(
        &self,
        query: &Self::DeviceBuffer<f32>,
        query_layout: &Layout,
        key: &Self::DeviceBuffer<f32>,
        key_layout: &Layout,
        value: &Self::DeviceBuffer<f32>,
        value_layout: &Layout,
        key_padding_mask: Option<&Self::DeviceBuffer<f32>>,
        key_padding_mask_layout: Option<&Layout>,
        is_causal: bool,
        scale: f32,
        output: &mut Self::DeviceBuffer<f32>,
        output_layout: &Layout,
        attn_weights: &mut Self::DeviceBuffer<f32>,
        attn_weights_layout: &Layout,
    ) -> Result<(), Self::Error> {
        self.dispatch_attention_forward(
            query,
            query_layout,
            key,
            key_layout,
            value,
            value_layout,
            key_padding_mask,
            key_padding_mask_layout,
            is_causal,
            scale,
            output,
            output_layout,
            attn_weights,
            attn_weights_layout,
        )
    }

    fn sdp_attention_backward(
        &self,
        grad_out: &Self::DeviceBuffer<f32>,
        grad_out_layout: &Layout,
        query: &Self::DeviceBuffer<f32>,
        query_layout: &Layout,
        key: &Self::DeviceBuffer<f32>,
        key_layout: &Layout,
        value: &Self::DeviceBuffer<f32>,
        value_layout: &Layout,
        attn_weights: &Self::DeviceBuffer<f32>,
        attn_weights_layout: &Layout,
        scale: f32,
        grad_q: Option<(&mut Self::DeviceBuffer<f32>, &Layout)>,
        grad_k: Option<(&mut Self::DeviceBuffer<f32>, &Layout)>,
        grad_v: Option<(&mut Self::DeviceBuffer<f32>, &Layout)>,
    ) -> Result<(), Self::Error> {
        self.dispatch_attention_backward(
            grad_out,
            grad_out_layout,
            query,
            query_layout,
            key,
            key_layout,
            value,
            value_layout,
            attn_weights,
            attn_weights_layout,
            scale,
            grad_q,
            grad_k,
            grad_v,
        )
    }
}
