//! Coeus elementwise contracts implemented by the Hephaestus WGPU provider.

use crate::backend::{WgpuBackend, WgpuScalar};
use coeus_accelerator::{
    fused_flash_decode, fused_flash_decode_paged, fused_flash_decode_paged_two_tier,
    fused_flash_decode_two_tier, fused_invert_unit_lower_tri, fused_quest_select_blocks,
    fused_quest_select_blocks_into, fused_rms_norm_offset, ActivationUnaryOperations,
    ArithmeticUnaryOperations, ElementwiseProvider, FlashDecodeProvider, HephaestusBackend,
    LinearAttentionProvider, ParameterizedElementwiseProvider, RmsNormProvider,
    ScalarPowerProvider,
};
use coeus_core::Layout;
use hephaestus_core::DialectScalar;
use hephaestus_wgpu::{
    WgpuElementwiseOps, WgpuFlashAttentionDecodeOps, WgpuLinearAttentionOps,
    WgpuParameterizedUnaryOps, WgpuRmsNormOps, Wgsl,
};

impl ParameterizedElementwiseProvider for WgpuBackend {
    type Operations = WgpuParameterizedUnaryOps;
}

impl RmsNormProvider<f32> for WgpuBackend {
    type Operations = WgpuRmsNormOps;
}

impl FlashDecodeProvider<f32> for WgpuBackend {
    type Operations = WgpuFlashAttentionDecodeOps;
}

impl LinearAttentionProvider<f32> for WgpuBackend {
    type Operations = WgpuLinearAttentionOps;
}

// SAFETY: Provider kernels overwrite every logical output on success without reading prior contents.
unsafe impl ElementwiseProvider<f32> for WgpuBackend {
    type Operations = WgpuElementwiseOps;
    type UnaryOperations = ActivationUnaryOperations;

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
}

// SAFETY: Provider kernels overwrite every logical output on success without reading prior contents.
unsafe impl ElementwiseProvider<i32> for WgpuBackend {
    type Operations = WgpuElementwiseOps;
    type UnaryOperations = ArithmeticUnaryOperations;
}

// SAFETY: Provider kernels overwrite every logical output on success without reading prior contents.
unsafe impl ElementwiseProvider<u32> for WgpuBackend {
    type Operations = WgpuElementwiseOps;
    type UnaryOperations = ArithmeticUnaryOperations;
}

// SAFETY: Provider kernels overwrite every logical output on success without reading prior contents.
unsafe impl ScalarPowerProvider<f32> for WgpuBackend {
    type Operations = WgpuElementwiseOps;
}

// SAFETY: Overwrite methods initialize every logical output on success; accumulation methods require initialized outputs.
unsafe impl<T> coeus_ops::ElementwiseOps<T> for WgpuBackend
where
    T: WgpuScalar + leto_ops::Scalar + DialectScalar<Wgsl>,
    WgpuBackend: ElementwiseProvider<T>,
{
    #[inline]
    fn elementwise_binary(
        &self,
        operation: coeus_ops::BinaryOp,
        lhs: &Self::DeviceBuffer<T>,
        lhs_layout: &Layout,
        rhs: &Self::DeviceBuffer<T>,
        rhs_layout: &Layout,
        output: &mut Self::DeviceBuffer<T>,
        output_layout: &Layout,
    ) -> Result<(), Self::Error> {
        HephaestusBackend::<WgpuBackend>::new().elementwise_binary(
            operation,
            lhs,
            lhs_layout,
            rhs,
            rhs_layout,
            output,
            output_layout,
        )
    }

    #[inline]
    fn elementwise_binary_update(
        &self,
        op: coeus_ops::BinaryOp,
        destination: &mut Self::DeviceBuffer<T>,
        destination_layout: &Layout,
        rhs: &Self::DeviceBuffer<T>,
        rhs_layout: &Layout,
    ) -> Result<(), Self::Error> {
        HephaestusBackend::<WgpuBackend>::new().elementwise_binary_update(
            op,
            destination,
            destination_layout,
            rhs,
            rhs_layout,
        )
    }

    #[inline]
    fn try_binary_update_inplace(
        &self,
        op: coeus_ops::BinaryOp,
        destination: &mut Self::DeviceBuffer<T>,
        destination_layout: &Layout,
        rhs: &Self::DeviceBuffer<T>,
        rhs_layout: &Layout,
    ) -> Option<Result<(), Self::Error>> {
        HephaestusBackend::<WgpuBackend>::new().try_binary_update_inplace(
            op,
            destination,
            destination_layout,
            rhs,
            rhs_layout,
        )
    }

    #[inline]
    fn copy_into_strided_storage(
        &self,
        src: &Self::DeviceBuffer<T>,
        src_layout: &Layout,
        dst: &mut Self::DeviceBuffer<T>,
        dst_layout: &Layout,
    ) -> Result<(), Self::Error> {
        HephaestusBackend::<WgpuBackend>::new()
            .copy_into_strided_storage(src, src_layout, dst, dst_layout)
    }

    #[inline]
    fn elementwise_unary(
        &self,
        operation: coeus_ops::UnaryOp,
        input: &Self::DeviceBuffer<T>,
        input_layout: &Layout,
        output: &mut Self::DeviceBuffer<T>,
        output_layout: &Layout,
    ) -> Result<(), Self::Error> {
        HephaestusBackend::<WgpuBackend>::new().elementwise_unary(
            operation,
            input,
            input_layout,
            output,
            output_layout,
        )
    }

    #[inline]
    fn try_rms_norm_offset_storage(
        &self,
        x: &Self::DeviceBuffer<T>,
        x_offset: usize,
        weight: &Self::DeviceBuffer<T>,
        rows: usize,
        hidden: usize,
        eps: f32,
    ) -> Option<Result<Self::DeviceBuffer<T>, Self::Error>> {
        HephaestusBackend::<WgpuBackend>::new()
            .try_rms_norm_offset_storage(x, x_offset, weight, rows, hidden, eps)
    }

    #[inline]
    fn try_flash_decode_storage(
        &self,
        q: &Self::DeviceBuffer<T>,
        k: &Self::DeviceBuffer<T>,
        v: &Self::DeviceBuffer<T>,
        params: coeus_ops::FlashDecodeParams,
    ) -> Option<Result<Self::DeviceBuffer<T>, Self::Error>> {
        HephaestusBackend::<WgpuBackend>::new().try_flash_decode_storage(q, k, v, params)
    }

    #[inline]
    fn try_flash_decode_paged_storage(
        &self,
        q: &Self::DeviceBuffer<T>,
        k_blocks: &Self::DeviceBuffer<T>,
        v_blocks: &Self::DeviceBuffer<T>,
        block_indices: &Self::DeviceBuffer<u32>,
        params: coeus_ops::FlashDecodeParams,
        blocks_per_head: usize,
        block_size: usize,
        total_valid_tokens: usize,
    ) -> Option<Result<Self::DeviceBuffer<T>, Self::Error>> {
        HephaestusBackend::<WgpuBackend>::new().try_flash_decode_paged_storage(
            q,
            k_blocks,
            v_blocks,
            block_indices,
            params,
            blocks_per_head,
            block_size,
            total_valid_tokens,
        )
    }

    #[inline]
    fn try_flash_decode_two_tier_storage(
        &self,
        q: &Self::DeviceBuffer<T>,
        k1: &Self::DeviceBuffer<T>,
        v1: &Self::DeviceBuffer<T>,
        k2: &Self::DeviceBuffer<T>,
        v2: &Self::DeviceBuffer<T>,
        params: coeus_ops::FlashDecodeParams,
        kv2_stride: usize,
        kv2_len: usize,
    ) -> Option<Result<Self::DeviceBuffer<T>, Self::Error>> {
        HephaestusBackend::<WgpuBackend>::new()
            .try_flash_decode_two_tier_storage(q, k1, v1, k2, v2, params, kv2_stride, kv2_len)
    }

    #[inline]
    fn try_flash_decode_paged_two_tier_storage(
        &self,
        q: &Self::DeviceBuffer<T>,
        k_blocks: &Self::DeviceBuffer<T>,
        v_blocks: &Self::DeviceBuffer<T>,
        block_indices: &Self::DeviceBuffer<u32>,
        k_tail: &Self::DeviceBuffer<T>,
        v_tail: &Self::DeviceBuffer<T>,
        params: coeus_ops::FlashDecodeParams,
        blocks_per_head: usize,
        block_size: usize,
        total_paged_tokens: usize,
        tail_stride: usize,
        tail_len: usize,
    ) -> Option<Result<Self::DeviceBuffer<T>, Self::Error>> {
        HephaestusBackend::<WgpuBackend>::new().try_flash_decode_paged_two_tier_storage(
            q,
            k_blocks,
            v_blocks,
            block_indices,
            k_tail,
            v_tail,
            params,
            blocks_per_head,
            block_size,
            total_paged_tokens,
            tail_stride,
            tail_len,
        )
    }

    #[inline]
    fn try_quest_select_blocks_storage(
        &self,
        q: &Self::DeviceBuffer<T>,
        k_min: &Self::DeviceBuffer<T>,
        k_max: &Self::DeviceBuffer<T>,
        params: coeus_ops::QuestSelectParams,
    ) -> Option<Result<Self::DeviceBuffer<u32>, Self::Error>> {
        HephaestusBackend::<WgpuBackend>::new()
            .try_quest_select_blocks_storage(q, k_min, k_max, params)
    }

    #[inline]
    fn try_quest_select_blocks_into_storage(
        &self,
        q: &Self::DeviceBuffer<T>,
        k_min: &Self::DeviceBuffer<T>,
        k_max: &Self::DeviceBuffer<T>,
        out_indices: &mut Self::DeviceBuffer<u32>,
        params: coeus_ops::QuestSelectParams,
    ) -> Option<Result<(), Self::Error>> {
        HephaestusBackend::<WgpuBackend>::new().try_quest_select_blocks_into_storage(
            q,
            k_min,
            k_max,
            out_indices,
            params,
        )
    }

    #[inline]
    fn try_invert_unit_lower_tri_storage(
        &self,
        a: &Self::DeviceBuffer<T>,
        batch: usize,
        n: usize,
    ) -> Option<Result<Self::DeviceBuffer<T>, Self::Error>> {
        HephaestusBackend::<WgpuBackend>::new().try_invert_unit_lower_tri_storage(a, batch, n)
    }
}

// SAFETY: Overwrite methods initialize every logical output on success; accumulation methods require initialized outputs.
unsafe impl coeus_ops::ScalarPowerOps<f32> for WgpuBackend
where
    WgpuBackend: ScalarPowerProvider<f32>,
{
    #[inline]
    fn elementwise_pow_scalar(
        &self,
        input: &Self::DeviceBuffer<f32>,
        input_layout: &Layout,
        exponent: f32,
        output: &mut Self::DeviceBuffer<f32>,
        output_layout: &Layout,
    ) -> Result<(), Self::Error> {
        HephaestusBackend::<WgpuBackend>::new().elementwise_pow_scalar(
            input,
            input_layout,
            exponent,
            output,
            output_layout,
        )
    }
}
