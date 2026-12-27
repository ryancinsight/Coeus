//! Coeus Metal backend integration through the Hephaestus Metal provider.
//!
//! The crate exposes the generic `HephaestusBackend<MetalProvider>` for
//! elementwise, scalar-power, matmul, convolution, axis-reduction, scan,
//! random, rotate-half, stateful-update, and cross-entropy dispatch through the
//! shared coeus-accelerator bridge, with no host fallback for unsupported
//! layouts.
#![deny(missing_docs)]

mod backend;

pub use backend::{
    clear_metal_bind_group_cache, drain_metal_storage_pool, metal_bind_group_cache_stats,
    metal_device, metal_device_limits, metal_storage_pool_stats, metal_supports_f16,
    metal_supports_subgroups, HephaestusBackend, MetalProvider,
};
#[doc(hidden)]
pub use backend::{UnsupportedF16ConvOps, UnsupportedF16PoolOps, UnsupportedF16WindowOps};
pub use coeus_accelerator::{
    buffer_pool_stats, drain_buffer_pool, drain_buffer_pool_for, reset_buffer_pool_stats,
    BufferPoolStats,
};
pub use hephaestus_metal::StoragePoolStats;
pub use hephaestus_wgpu::BindGroupCacheStats;

/// Zero-allocation Hephaestus Metal primitives for fused Q4/Q8 LLM decoding
/// (`Q4Group64` / `Q8Group64` GEMV/SwiGLU, fused `Residual+RMSNorm`,
/// `QK-Norm+RoPE+KV-Write`, multi-query `Flash-Decode`, embedding gather,
/// strided copy, argmax, and selective bind-group cache eviction).
pub mod fused_q4 {
    pub use hephaestus_core::{
        dequantize_q4_group64_f32, dequantize_q8_group64_f32, quantize_q4_group64_f16,
        quantize_q4_group64_f32, quantize_q8_group64_f16, quantize_q8_group64_f32, AddOp,
        ArgReduceOps, ComputeDevice, DenseProductOps, DeviceBuffer, ElementwiseOps, EmbeddingOps,
        FlashAttentionDecodeOps, FlashDecodeConfig, HeadMaskedFlashDecodeConfig, HephaestusError,
        MohHeadExpandConfig, ModRouteConfig, MolHaltStepConfig, MulOp, Q4Group64Packed,
        Q8Group64Packed, QkNormRopeKvWriteConfig, QuantizedMatmulOps, RmsNormOps,
        RotaryEmbeddingOps, RowIndexedDecodeOps, SparseDepthLoopOps, SparseRouterConfig,
        SparseRouterMlpConfig, SparseRouterMlpOps, SparseRouterOps, SparseRouterScoreKind,
        StridedView, SubOp, FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q, Q4_GROUP_SIZE, Q4_WEIGHTS_PER_U32,
        Q8_GROUP_SIZE, Q8_WEIGHTS_PER_U32, SPARSE_ROUTER_MAX_SLOTS,
    };
    pub use hephaestus_metal::{
        MetalArgReduceOps, MetalBuffer, MetalDenseProductOps, MetalDevice, MetalElementwiseOps,
        MetalEmbeddingOps, MetalFlashAttentionDecodeOps, MetalQuantizedMatmulOps, MetalRmsNormOps,
        MetalRotaryEmbeddingOps, MetalRowIndexedDecodeOps, MetalSparseDepthLoopOps,
        MetalSparseRouterMlpOps, MetalSparseRouterOps,
    };
    pub use hephaestus_wgpu::wgpu::Buffer;
    pub use leto::Layout;
}

/// Convenient alias for the Metal-backed [`HephaestusBackend`].
pub type MetalBackend = HephaestusBackend<MetalProvider>;

#[cfg(test)]
mod tests {
    #![cfg_attr(
        target_os = "macos",
        expect(
            clippy::unwrap_used,
            reason = "test assertions surface failures immediately by design"
        )
    )]
    #[cfg(target_os = "macos")]
    use super::{metal_device_limits, metal_supports_f16};
    use super::{HephaestusBackend, MetalBackend, MetalProvider};

    /// The provider seam, not a per-vendor kernel, is what supplies matmul to
    /// this backend: the bound resolves only through
    /// `coeus_accelerator::MatmulProvider`.
    ///
    /// Pooling and unfold/fold are supplied by the generic Hephaestus Metal
    /// window providers alongside matmul.
    #[test]
    fn backend_satisfies_matmul_through_the_provider_seam() {
        fn require<B: coeus_ops::MatmulOps<f32>>() {}
        require::<HephaestusBackend<MetalProvider>>();
        require::<MetalBackend>();
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_device_acquires_high_memory_limits_and_reports_f16() {
        let limits = metal_device_limits().unwrap();
        assert!(
            limits.max_buffer_size >= 256_u64 << 20,
            "expected >= 256 MiB max_buffer_size, got {}",
            limits.max_buffer_size
        );
        assert!(
            limits.max_storage_buffer_binding_size.unwrap_or(0) >= 256_u64 << 20,
            "expected >= 256 MiB max_storage_buffer_binding_size, got {:?}",
            limits.max_storage_buffer_binding_size
        );
        assert!(
            limits.max_storage_buffers_per_shader_stage.unwrap_or(0) >= 10,
            "expected >= 10 storage buffers per stage, got {:?}",
            limits.max_storage_buffers_per_shader_stage
        );
        let _has_f16 = metal_supports_f16().unwrap();
    }

    #[test]
    fn backend_satisfies_embedding_and_cat_through_the_provider_seam() {
        fn require<B: coeus_ops::EmbeddingOps<f32> + coeus_ops::CatOps<f32>>() {}
        require::<HephaestusBackend<MetalProvider>>();
        require::<MetalBackend>();
    }

    #[test]
    fn backend_satisfies_f16_llm_bounds_through_the_provider_seam() {
        fn require<
            B: coeus_ops::BackendOps<eunomia::F16>
                + coeus_ops::RotateHalfOps<eunomia::F16>
                + coeus_ops::EmbeddingOps<eunomia::F16>
                + coeus_ops::CatOps<eunomia::F16>
                + coeus_ops::BatchControlOps,
        >() {
        }
        require::<HephaestusBackend<MetalProvider>>();
        require::<MetalBackend>();
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_embedding_forward_and_backward_match_cpu() {
        let metal = MetalBackend::default();
        let cpu = coeus_core::MoiraiBackend::new();

        let weight_data: Vec<f32> = (0..15).map(|i| (i as f32) * 0.25 - 1.0).collect();
        let idx_data: Vec<u32> = vec![0, 2, 1, 2, 4, 1];

        let w_cpu = coeus_tensor::Tensor::from_slice_on([5, 3], &weight_data, &cpu).unwrap();
        let i_cpu = coeus_tensor::Tensor::from_slice_on([2, 3], &idx_data, &cpu).unwrap();
        let w_gpu = coeus_tensor::Tensor::from_slice_on([5, 3], &weight_data, &metal).unwrap();
        let i_gpu = coeus_tensor::Tensor::from_slice_on([2, 3], &idx_data, &metal).unwrap();

        let out_cpu = coeus_ops::embedding_on_device(&w_cpu, &i_cpu, &cpu).unwrap();
        let out_gpu = coeus_ops::embedding_on_device(&w_gpu, &i_gpu, &metal).unwrap();
        let out_gpu_host = out_gpu.to_vec().unwrap();

        assert_eq!(out_gpu.shape(), &[2, 3, 3]);
        assert_eq!(out_gpu.shape(), out_cpu.shape());
        for (a, b) in out_gpu_host.iter().zip(out_cpu.as_slice().iter()) {
            assert!(
                (a - b).abs() < 1e-6,
                "embedding forward mismatch: gpu={a} cpu={b}"
            );
        }

        let grad_data: Vec<f32> = (0..18).map(|i| (i as f32) * 0.1 + 0.5).collect();
        let go_cpu = coeus_tensor::Tensor::from_slice_on([2, 3, 3], &grad_data, &cpu).unwrap();
        let go_gpu = coeus_tensor::Tensor::from_slice_on([2, 3, 3], &grad_data, &metal).unwrap();

        // Repeated indices (1 and 2) plus padding_idx = Some(1) must zero row 1.
        let gw_cpu =
            coeus_ops::embedding_backward_on_device(&go_cpu, &i_cpu, 5, Some(1), &cpu).unwrap();
        let gw_gpu =
            coeus_ops::embedding_backward_on_device(&go_gpu, &i_gpu, 5, Some(1), &metal).unwrap();
        let gw_gpu_host = gw_gpu.to_vec().unwrap();

        assert_eq!(gw_gpu.shape(), &[5, 3]);
        assert_eq!(gw_gpu.shape(), gw_cpu.shape());
        for (a, b) in gw_gpu_host.iter().zip(gw_cpu.as_slice().iter()) {
            assert!(
                (a - b).abs() < 1e-5,
                "embedding backward mismatch: gpu={a} cpu={b}"
            );
        }
        assert_eq!(&gw_gpu_host[3..6], &[0.0, 0.0, 0.0]);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_cat_dim2_kv_cache_matches_cpu() {
        let cpu = coeus_core::MoiraiBackend::new();
        let metal = MetalBackend::default();

        // [batch=2, n_kv_heads=2, seq=3, d_head=4] and [2, 2, 2, 4]
        let a_data: Vec<f32> = (0..48).map(|i| (i as f32) * 0.1).collect();
        let b_data: Vec<f32> = (0..32).map(|i| -(i as f32) * 0.25).collect();

        let a_cpu = coeus_tensor::Tensor::from_slice_on([2, 2, 3, 4], &a_data, &cpu).unwrap();
        let b_cpu = coeus_tensor::Tensor::from_slice_on([2, 2, 2, 4], &b_data, &cpu).unwrap();
        let a_gpu = coeus_tensor::Tensor::from_slice_on([2, 2, 3, 4], &a_data, &metal).unwrap();
        let b_gpu = coeus_tensor::Tensor::from_slice_on([2, 2, 2, 4], &b_data, &metal).unwrap();

        let c_cpu = coeus_ops::cat_on_device(&[&a_cpu, &b_cpu], 2).unwrap();
        let c_gpu = coeus_ops::cat_on_device(&[&a_gpu, &b_gpu], 2).unwrap();
        let c_gpu_host = c_gpu.to_vec().unwrap();

        assert_eq!(c_gpu.shape(), &[2, 2, 5, 4]);
        assert_eq!(c_gpu.shape(), c_cpu.shape());
        for (a, b) in c_gpu_host.iter().zip(c_cpu.as_slice().iter()) {
            assert!((a - b).abs() < 1e-6, "cat dim=2 mismatch: gpu={a} cpu={b}");
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_matmul_accumulate_2d_and_3d_match_cpu() {
        let cpu = coeus_core::MoiraiBackend::new();
        let metal = MetalBackend::default();

        // 2D: [2, 3] @ [3, 4] += [2, 4]
        let a2: Vec<f32> = (0..6).map(|i| (i as f32) * 0.25 - 0.5).collect();
        let b2: Vec<f32> = (0..12).map(|i| (i as f32) * 0.1 + 0.2).collect();
        let c2: Vec<f32> = (0..8).map(|i| -(i as f32) * 0.3).collect();

        let a2_c = coeus_tensor::Tensor::from_slice_on([2, 3], &a2, &cpu).unwrap();
        let b2_c = coeus_tensor::Tensor::from_slice_on([3, 4], &b2, &cpu).unwrap();
        let mut c2_c = coeus_tensor::Tensor::from_slice_on([2, 4], &c2, &cpu).unwrap();
        coeus_ops::matmul_accumulate(&a2_c, &b2_c, &mut c2_c, &cpu).unwrap();

        let a2_g = coeus_tensor::Tensor::from_slice_on([2, 3], &a2, &metal).unwrap();
        let b2_g = coeus_tensor::Tensor::from_slice_on([3, 4], &b2, &metal).unwrap();
        let mut c2_g = coeus_tensor::Tensor::from_slice_on([2, 4], &c2, &metal).unwrap();
        coeus_ops::matmul_accumulate(&a2_g, &b2_g, &mut c2_g, &metal).unwrap();

        for (g, c) in c2_g.to_vec().unwrap().iter().zip(c2_c.as_slice().iter()) {
            assert!(
                (g - c).abs() < 1e-5,
                "2D matmul_accumulate mismatch: gpu={g} cpu={c}"
            );
        }

        // 3D: [2, 2, 3] @ [2, 3, 4] += [2, 2, 4]
        let a3: Vec<f32> = (0..12).map(|i| (i as f32) * 0.15 - 0.4).collect();
        let b3: Vec<f32> = (0..24).map(|i| (i as f32) * 0.05 + 0.1).collect();
        let c3: Vec<f32> = (0..16).map(|i| (i as f32) * 0.2 - 1.0).collect();

        let a3_c = coeus_tensor::Tensor::from_slice_on([2, 2, 3], &a3, &cpu).unwrap();
        let b3_c = coeus_tensor::Tensor::from_slice_on([2, 3, 4], &b3, &cpu).unwrap();
        let mut c3_c = coeus_tensor::Tensor::from_slice_on([2, 2, 4], &c3, &cpu).unwrap();
        coeus_ops::matmul_accumulate(&a3_c, &b3_c, &mut c3_c, &cpu).unwrap();

        let a3_g = coeus_tensor::Tensor::from_slice_on([2, 2, 3], &a3, &metal).unwrap();
        let b3_g = coeus_tensor::Tensor::from_slice_on([2, 3, 4], &b3, &metal).unwrap();
        let mut c3_g = coeus_tensor::Tensor::from_slice_on([2, 2, 4], &c3, &metal).unwrap();
        coeus_ops::matmul_accumulate(&a3_g, &b3_g, &mut c3_g, &metal).unwrap();

        for (g, c) in c3_g.to_vec().unwrap().iter().zip(c3_c.as_slice().iter()) {
            assert!(
                (g - c).abs() < 1e-5,
                "3D matmul_accumulate mismatch: gpu={g} cpu={c}"
            );
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_rank_n_axis_reductions_match_cpu() {
        let cpu = coeus_core::MoiraiBackend::new();
        let metal = MetalBackend::default();

        // 3D [2, 3, 4] along axes 0, 1, and 2.
        let data3: Vec<f32> = (0..24).map(|i| (i as f32) * 0.25 - 2.0).collect();
        let t3_c = coeus_tensor::Tensor::from_slice_on([2, 3, 4], &data3, &cpu).unwrap();
        let t3_g = coeus_tensor::Tensor::from_slice_on([2, 3, 4], &data3, &metal).unwrap();

        for axis in 0..3 {
            let s_c = coeus_ops::sum_axis(&t3_c, axis, &cpu).unwrap();
            let s_g = coeus_ops::sum_axis(&t3_g, axis, &metal).unwrap();
            assert_eq!(s_g.shape(), s_c.shape());
            for (g, c) in s_g.to_vec().unwrap().iter().zip(s_c.as_slice().iter()) {
                assert!(
                    (g - c).abs() < 1e-5,
                    "3D sum_axis({axis}) mismatch: gpu={g} cpu={c}"
                );
            }

            let m_c = coeus_ops::mean_axis(&t3_c, axis, &cpu).unwrap();
            let m_g = coeus_ops::mean_axis(&t3_g, axis, &metal).unwrap();
            assert_eq!(m_g.shape(), m_c.shape());
            for (g, c) in m_g.to_vec().unwrap().iter().zip(m_c.as_slice().iter()) {
                assert!(
                    (g - c).abs() < 1e-5,
                    "3D mean_axis({axis}) mismatch: gpu={g} cpu={c}"
                );
            }
        }

        // 5D [2, 2, 3, 4, 5] along middle axis 2 (GQA repeat_kv_tracked backward pattern).
        let data5: Vec<f32> = (0..240).map(|i| ((i % 19) as f32) * 0.1 - 0.8).collect();
        let t5_c = coeus_tensor::Tensor::from_slice_on([2, 2, 3, 4, 5], &data5, &cpu).unwrap();
        let t5_g = coeus_tensor::Tensor::from_slice_on([2, 2, 3, 4, 5], &data5, &metal).unwrap();

        let s5_c = coeus_ops::sum_axis(&t5_c, 2, &cpu).unwrap();
        let s5_g = coeus_ops::sum_axis(&t5_g, 2, &metal).unwrap();
        assert_eq!(s5_g.shape(), &[2, 2, 1, 4, 5]);
        assert_eq!(s5_g.shape(), s5_c.shape());
        for (g, c) in s5_g.to_vec().unwrap().iter().zip(s5_c.as_slice().iter()) {
            assert!(
                (g - c).abs() < 1e-5,
                "5D sum_axis(2) mismatch: gpu={g} cpu={c}"
            );
        }

        let m5_c = coeus_ops::mean_axis(&t5_c, 2, &cpu).unwrap();
        let m5_g = coeus_ops::mean_axis(&t5_g, 2, &metal).unwrap();
        assert_eq!(m5_g.shape(), &[2, 2, 1, 4, 5]);
        assert_eq!(m5_g.shape(), m5_c.shape());
        for (g, c) in m5_g.to_vec().unwrap().iter().zip(m5_c.as_slice().iter()) {
            assert!(
                (g - c).abs() < 1e-5,
                "5D mean_axis(2) mismatch: gpu={g} cpu={c}"
            );
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_embedding_prefix_slice_and_bounds_validation() {
        let cpu = coeus_core::MoiraiBackend::new();
        let metal = MetalBackend::default();

        // Offset-0 prefix slice with oversized backing storage: [5, 3] sliced to [3, 3].
        let w_data: Vec<f32> = (0..15).map(|i| (i as f32) * 0.5 - 2.0).collect();
        let w_cpu_full = coeus_tensor::Tensor::from_slice_on([5, 3], &w_data, &cpu).unwrap();
        let w_gpu_full = coeus_tensor::Tensor::from_slice_on([5, 3], &w_data, &metal).unwrap();
        let w_cpu = w_cpu_full.slice(&[(0, 3), (0, 3)]);
        let w_gpu = w_gpu_full.slice(&[(0, 3), (0, 3)]);

        let idx_full_data: Vec<u32> = vec![0, 2, 1, 2, 0, 1];
        let i_cpu_full = coeus_tensor::Tensor::from_slice_on([6], &idx_full_data, &cpu).unwrap();
        let i_gpu_full = coeus_tensor::Tensor::from_slice_on([6], &idx_full_data, &metal).unwrap();
        let i_cpu = i_cpu_full.slice(&[(0, 4)]);
        let i_gpu = i_gpu_full.slice(&[(0, 4)]);

        let out_cpu = coeus_ops::embedding_on_device(&w_cpu, &i_cpu, &cpu).unwrap();
        let out_gpu = coeus_ops::embedding_on_device(&w_gpu, &i_gpu, &metal).unwrap();
        assert_eq!(out_gpu.shape(), &[4, 3]);
        for (g, c) in out_gpu
            .to_vec()
            .unwrap()
            .iter()
            .zip(out_cpu.as_slice().iter())
        {
            assert!((g - c).abs() < 1e-6);
        }

        let go_data: Vec<f32> = (0..18).map(|i| (i as f32) * 0.25).collect();
        let go_cpu_full = coeus_tensor::Tensor::from_slice_on([6, 3], &go_data, &cpu).unwrap();
        let go_gpu_full = coeus_tensor::Tensor::from_slice_on([6, 3], &go_data, &metal).unwrap();
        let go_cpu = go_cpu_full.slice(&[(0, 4), (0, 3)]);
        let go_gpu = go_gpu_full.slice(&[(0, 4), (0, 3)]);

        let gw_cpu =
            coeus_ops::embedding_backward_on_device(&go_cpu, &i_cpu, 3, Some(1), &cpu).unwrap();
        let gw_gpu =
            coeus_ops::embedding_backward_on_device(&go_gpu, &i_gpu, 3, Some(1), &metal).unwrap();
        assert_eq!(gw_gpu.shape(), &[3, 3]);
        for (g, c) in gw_gpu
            .to_vec()
            .unwrap()
            .iter()
            .zip(gw_cpu.as_slice().iter())
        {
            assert!((g - c).abs() < 1e-5);
        }

        // Out-of-range indices rejected on Metal (both gather and scatter_add, including empty table).
        let bad_idx = coeus_tensor::Tensor::from_slice_on([1], &[9u32], &metal).unwrap();
        assert!(coeus_ops::embedding_on_device(&w_gpu, &bad_idx, &metal).is_err());

        let go1 =
            coeus_tensor::Tensor::from_slice_on([1, 3], &[1.0_f32, 2.0, 3.0], &metal).unwrap();
        assert!(coeus_ops::embedding_backward_on_device(&go1, &bad_idx, 3, None, &metal).is_err());
        let idx0 = coeus_tensor::Tensor::from_slice_on([1], &[0u32], &metal).unwrap();
        assert!(coeus_ops::embedding_backward_on_device(&go1, &idx0, 0, None, &metal).is_err());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_cat_and_reduction_edge_cases() {
        let metal = MetalBackend::default();

        // Single-input `cat_on_device` must validate `dim`.
        let t = coeus_tensor::Tensor::from_slice_on([2, 3], &[1.0_f32; 6], &metal).unwrap();
        assert!(coeus_ops::cat_on_device(&[&t], 5).is_err());

        // Zero-extent axis concatenation succeeds.
        let empty = coeus_tensor::Tensor::<f32, MetalBackend>::zeros_on([2, 0, 4], &metal).unwrap();
        let nonempty =
            coeus_tensor::Tensor::from_slice_on([2, 3, 4], &[2.0_f32; 24], &metal).unwrap();
        let joined = coeus_ops::cat_on_device(&[&empty, &nonempty], 1).unwrap();
        assert_eq!(joined.shape(), &[2, 3, 4]);
        assert!(joined
            .to_vec()
            .unwrap()
            .iter()
            .all(|&v| (v - 2.0).abs() < 1e-6));

        // Non-contiguous rank-3 `sum_axis` returns typed Storage error (not UnsupportedRank).
        let t3 = coeus_tensor::Tensor::from_slice_on(
            [2, 3, 4],
            &(0..24).map(|i| i as f32).collect::<Vec<_>>(),
            &metal,
        )
        .unwrap();
        let t3_perm = t3.permute(&[1, 0, 2]);
        let err = match coeus_ops::sum_axis(&t3_perm, 2, &metal) {
            Err(err) => err,
            Ok(_) => panic!("expected error for non-contiguous rank-3 sum_axis"),
        };
        let msg = err.to_string();
        assert!(
            msg.contains("contiguous"),
            "expected contiguous layout error for non-contiguous rank-3 sum_axis, got: {msg}"
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_hephaestus_040_max_neg_inf_rank3_and_padding_backward() {
        let cpu = coeus_core::MoiraiBackend::new();
        let metal = MetalBackend::default();

        // 1. All-`-inf` max_axis preserves `-inf` on rank-2 and rank-3 (outer > 1 && inner > 1).
        let neg_inf_2d = vec![f32::NEG_INFINITY; 6];
        let t2 = coeus_tensor::Tensor::from_slice_on([2, 3], &neg_inf_2d, &metal).unwrap();
        let m2 = coeus_ops::max_axis(&t2, 1, &metal).unwrap();
        assert_eq!(m2.shape(), &[2, 1]);
        assert!(
            m2.to_vec().unwrap().iter().all(|&v| v == f32::NEG_INFINITY),
            "rank-2 all-neg-inf max_axis did not preserve -inf"
        );

        let neg_inf_3d = vec![f32::NEG_INFINITY; 24];
        let t3 = coeus_tensor::Tensor::from_slice_on([2, 3, 4], &neg_inf_3d, &metal).unwrap();
        let m3 = coeus_ops::max_axis(&t3, 1, &metal).unwrap();
        assert_eq!(m3.shape(), &[2, 1, 4]);
        assert!(
            m3.to_vec().unwrap().iter().all(|&v| v == f32::NEG_INFINITY),
            "rank-3 all-neg-inf max_axis did not preserve -inf"
        );

        // 2. Multi-outer rank-3 and rank-5 sum_axis/mean_axis parity (single-submit reduce3/mean3).
        let data3: Vec<f32> = (0..60)
            .map(|i| ((i * 7) % 17) as f32 * 0.25 - 2.0)
            .collect();
        let r3_c = coeus_tensor::Tensor::from_slice_on([3, 4, 5], &data3, &cpu).unwrap();
        let r3_g = coeus_tensor::Tensor::from_slice_on([3, 4, 5], &data3, &metal).unwrap();
        let s3_c = coeus_ops::sum_axis(&r3_c, 1, &cpu).unwrap();
        let s3_g = coeus_ops::sum_axis(&r3_g, 1, &metal).unwrap();
        assert_eq!(s3_g.shape(), &[3, 1, 5]);
        for (g, c) in s3_g.to_vec().unwrap().iter().zip(s3_c.as_slice().iter()) {
            assert!(
                (g - c).abs() < 1e-5,
                "rank-3 sum_axis mismatch: gpu={g} cpu={c}"
            );
        }
        let mu3_c = coeus_ops::mean_axis(&r3_c, 1, &cpu).unwrap();
        let mu3_g = coeus_ops::mean_axis(&r3_g, 1, &metal).unwrap();
        assert_eq!(mu3_g.shape(), &[3, 1, 5]);
        for (g, c) in mu3_g.to_vec().unwrap().iter().zip(mu3_c.as_slice().iter()) {
            assert!(
                (g - c).abs() < 1e-5,
                "rank-3 mean_axis mismatch: gpu={g} cpu={c}"
            );
        }

        let data5: Vec<f32> = (0..360)
            .map(|i| ((i * 5) % 23) as f32 * 0.1 - 1.0)
            .collect();
        let r5_c = coeus_tensor::Tensor::from_slice_on([2, 3, 4, 3, 5], &data5, &cpu).unwrap();
        let r5_g = coeus_tensor::Tensor::from_slice_on([2, 3, 4, 3, 5], &data5, &metal).unwrap();
        let s5_c = coeus_ops::sum_axis(&r5_c, 2, &cpu).unwrap();
        let s5_g = coeus_ops::sum_axis(&r5_g, 2, &metal).unwrap();
        assert_eq!(s5_g.shape(), &[2, 3, 1, 3, 5]);
        for (g, c) in s5_g.to_vec().unwrap().iter().zip(s5_c.as_slice().iter()) {
            assert!(
                (g - c).abs() < 1e-5,
                "rank-5 sum_axis mismatch: gpu={g} cpu={c}"
            );
        }
        let mu5_c = coeus_ops::mean_axis(&r5_c, 2, &cpu).unwrap();
        let mu5_g = coeus_ops::mean_axis(&r5_g, 2, &metal).unwrap();
        assert_eq!(mu5_g.shape(), &[2, 3, 1, 3, 5]);
        for (g, c) in mu5_g.to_vec().unwrap().iter().zip(mu5_c.as_slice().iter()) {
            assert!(
                (g - c).abs() < 1e-5,
                "rank-5 mean_axis mismatch: gpu={g} cpu={c}"
            );
        }

        // 3. embedding_backward_on_device with padding_idx = Some(...) matches CPU via GPU kernel.
        let idx_data: Vec<u32> = vec![0, 3, 2, 3, 0, 4, 2, 1];
        let go_data: Vec<f32> = (0..32).map(|i| (i as f32) * 0.2 - 1.5).collect();
        let idx_c = coeus_tensor::Tensor::from_slice_on([2, 4], &idx_data, &cpu).unwrap();
        let idx_g = coeus_tensor::Tensor::from_slice_on([2, 4], &idx_data, &metal).unwrap();
        let go_c = coeus_tensor::Tensor::from_slice_on([2, 4, 4], &go_data, &cpu).unwrap();
        let go_g = coeus_tensor::Tensor::from_slice_on([2, 4, 4], &go_data, &metal).unwrap();

        let gw_c =
            coeus_ops::embedding_backward_on_device(&go_c, &idx_c, 5, Some(3), &cpu).unwrap();
        let gw_g =
            coeus_ops::embedding_backward_on_device(&go_g, &idx_g, 5, Some(3), &metal).unwrap();
        let gw_host = gw_g.to_vec().unwrap();
        assert_eq!(gw_g.shape(), &[5, 4]);
        for (g, c) in gw_host.iter().zip(gw_c.as_slice().iter()) {
            assert!(
                (g - c).abs() < 1e-5,
                "padding_idx backward mismatch: gpu={g} cpu={c}"
            );
        }
        assert_eq!(&gw_host[12..16], &[0.0, 0.0, 0.0, 0.0]);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_buffer_pool_reuse_fill_zero_and_drain() {
        use coeus_core::ComputeBackend;

        let metal = MetalBackend::default();
        coeus_accelerator::drain_buffer_pool();

        // Populate a buffer with non-zero values, clear via on-GPU `fill_zero`,
        // verify zeroed, drop into the pool, and re-allocate exact length.
        let mut buf = metal.allocate_zeroed::<f32>(256).unwrap();
        let dirty: Vec<f32> = (0..256).map(|i| (i as f32) + 1.0).collect();
        metal.copy_to_device(&dirty, &mut buf).unwrap();
        metal.fill_zero(&mut buf).unwrap();
        let mut cleared = vec![1.0_f32; 256];
        metal.copy_to_host(&buf, &mut cleared).unwrap();
        assert!(cleared.iter().all(|&v| v == 0.0));

        // Dirty again and drop back into the exact-length pool.
        metal.copy_to_device(&dirty, &mut buf).unwrap();
        drop(buf);

        // Next `allocate_zeroed(256)` must return an all-zero buffer even when
        // reusing the dirty pooled allocation via on-device `fill_zero`.
        let reused = metal.allocate_zeroed::<f32>(256).unwrap();
        let mut out = vec![99.0_f32; 256];
        metal.copy_to_host(&reused, &mut out).unwrap();
        assert!(out.iter().all(|&v| v == 0.0));
        drop(reused);

        coeus_accelerator::drain_buffer_pool_for::<MetalProvider>();
        coeus_accelerator::drain_buffer_pool();
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_strided_2d_and_batched_3d_matmul_match_cpu() {
        use coeus_tensor::Transpose;

        let cpu = coeus_core::MoiraiBackend::new();
        let metal = MetalBackend::default();

        // Strided 2D matmul: [3, 5] @ [4, 5]^T -> [3, 4] (no host roundtrip).
        let a_data: Vec<f32> = (0..15).map(|i| (i as f32) * 0.2 - 1.0).collect();
        let b_data: Vec<f32> = (0..20).map(|i| (i as f32) * 0.1 + 0.3).collect();
        let a_c = coeus_tensor::Tensor::from_slice_on([3, 5], &a_data, &cpu).unwrap();
        let b_c = coeus_tensor::Tensor::from_slice_on([4, 5], &b_data, &cpu).unwrap();
        let a_g = coeus_tensor::Tensor::from_slice_on([3, 5], &a_data, &metal).unwrap();
        let b_g = coeus_tensor::Tensor::from_slice_on([4, 5], &b_data, &metal).unwrap();

        let out_c = coeus_ops::matmul(&a_c, &b_c.transpose(), &cpu).unwrap();
        let out_g = coeus_ops::matmul(&a_g, &b_g.transpose(), &metal).unwrap();
        assert_eq!(out_g.shape(), &[3, 4]);
        for (g, c) in out_g.to_vec().unwrap().iter().zip(out_c.as_slice().iter()) {
            assert!(
                (g - c).abs() < 1e-4,
                "strided 2D matmul mismatch: gpu={g} cpu={c}"
            );
        }

        // Batched 3D matmul: [3, 2, 4] @ [3, 4, 5] -> [3, 2, 5].
        let a3_data: Vec<f32> = (0..24).map(|i| (i as f32) * 0.15 - 1.2).collect();
        let b3_data: Vec<f32> = (0..60).map(|i| (i as f32) * 0.05 - 0.5).collect();
        let a3_c = coeus_tensor::Tensor::from_slice_on([3, 2, 4], &a3_data, &cpu).unwrap();
        let b3_c = coeus_tensor::Tensor::from_slice_on([3, 4, 5], &b3_data, &cpu).unwrap();
        let a3_g = coeus_tensor::Tensor::from_slice_on([3, 2, 4], &a3_data, &metal).unwrap();
        let b3_g = coeus_tensor::Tensor::from_slice_on([3, 4, 5], &b3_data, &metal).unwrap();
        let c3_c = coeus_ops::matmul(&a3_c, &b3_c, &cpu).unwrap();
        let c3_g = coeus_ops::matmul(&a3_g, &b3_g, &metal).unwrap();
        assert_eq!(c3_g.shape(), &[3, 2, 5]);
        for (g, c) in c3_g.to_vec().unwrap().iter().zip(c3_c.as_slice().iter()) {
            assert!(
                (g - c).abs() < 1e-4,
                "batched 3D matmul mismatch: gpu={g} cpu={c}"
            );
        }

        // Batched 3D matmul with broadcast rhs [3, 2, 4] @ [1, 4, 5] and transposed view.
        let b1_data: Vec<f32> = (0..20).map(|i| (i as f32) * 0.1 - 0.7).collect();
        let b1_c = coeus_tensor::Tensor::from_slice_on([1, 5, 4], &b1_data, &cpu)
            .unwrap()
            .t_nd();
        let b1_g = coeus_tensor::Tensor::from_slice_on([1, 5, 4], &b1_data, &metal)
            .unwrap()
            .t_nd();
        let cb_c = coeus_ops::matmul(&a3_c, &b1_c, &cpu).unwrap();
        let cb_g = coeus_ops::matmul(&a3_g, &b1_g, &metal).unwrap();
        assert_eq!(cb_g.shape(), &[3, 2, 5]);
        for (g, c) in cb_g.to_vec().unwrap().iter().zip(cb_c.as_slice().iter()) {
            assert!(
                (g - c).abs() < 1e-4,
                "broadcast strided 3D matmul mismatch: gpu={g} cpu={c}"
            );
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_on_device_contiguous_reshape_matches_cpu() {
        let cpu = coeus_core::MoiraiBackend::new();
        let metal = MetalBackend::default();

        // GQA-style permute -> contiguous -> reshape.
        let data: Vec<f32> = (0..48).map(|i| (i as f32) * 0.125 - 2.5).collect();
        let t_c = coeus_tensor::Tensor::from_slice_on([2, 3, 2, 4], &data, &cpu).unwrap();
        let t_g = coeus_tensor::Tensor::from_slice_on([2, 3, 2, 4], &data, &metal).unwrap();
        let p_c = t_c.permute(&[0, 2, 1, 3]);
        let p_g = t_g.permute(&[0, 2, 1, 3]);
        let one_c = coeus_tensor::Tensor::full_on([1], 1.0_f32, &cpu).unwrap();
        let one_g = coeus_tensor::Tensor::full_on([1], 1.0_f32, &metal).unwrap();

        let cont_c = coeus_ops::mul(&p_c, &one_c, &cpu).unwrap();
        let cont_g = coeus_ops::mul(&p_g, &one_g, &metal).unwrap();
        assert!(cont_g.is_contiguous());
        let reshaped_c = cont_c.reshape([4, 12]);
        let reshaped_g = cont_g.reshape([4, 12]);
        assert_eq!(reshaped_g.shape(), &[4, 12]);
        assert_eq!(reshaped_g.to_vec().unwrap(), reshaped_c.as_slice());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_k_zero_matmul_and_batched_matmul_zero_stale_pooled_output() {
        use coeus_core::ComputeBackend;

        let metal = MetalBackend::default();
        coeus_accelerator::drain_buffer_pool();

        // Seed the exact-length pool with a dirty 2D buffer (2 * 3 = 6).
        let mut dirty2 = metal.allocate_zeroed::<f32>(6).unwrap();
        metal.copy_to_device(&[99.0_f32; 6], &mut dirty2).unwrap();
        drop(dirty2);

        let a2 = coeus_tensor::Tensor::<f32, MetalBackend>::zeros_on([2, 0], &metal).unwrap();
        let b2 = coeus_tensor::Tensor::<f32, MetalBackend>::zeros_on([0, 3], &metal).unwrap();
        let out2 = coeus_ops::matmul(&a2, &b2, &metal).unwrap();
        assert_eq!(out2.shape(), &[2, 3]);
        assert_eq!(out2.to_vec().unwrap(), vec![0.0_f32; 6]);

        // Seed the exact-length pool with a dirty 3D buffer (2 * 2 * 3 = 12).
        let mut dirty3 = metal.allocate_zeroed::<f32>(12).unwrap();
        metal.copy_to_device(&[99.0_f32; 12], &mut dirty3).unwrap();
        drop(dirty3);

        let a3 = coeus_tensor::Tensor::<f32, MetalBackend>::zeros_on([2, 2, 0], &metal).unwrap();
        let b3 = coeus_tensor::Tensor::<f32, MetalBackend>::zeros_on([2, 0, 3], &metal).unwrap();
        let out3 = coeus_ops::matmul(&a3, &b3, &metal).unwrap();
        assert_eq!(out3.shape(), &[2, 2, 3]);
        assert_eq!(out3.to_vec().unwrap(), vec![0.0_f32; 12]);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_save_safetensors_handles_prefix_and_offset_device_slices() {
        let metal = MetalBackend::default();
        let base_data: Vec<f32> = (0..12).map(|i| (i as f32) + 1.0).collect();
        let base = coeus_tensor::Tensor::from_slice_on([4, 3], &base_data, &metal).unwrap();

        // Prefix slice: offset == 0, storage.len() == 12 > numel() == 6.
        let prefix = base.slice(&[(0, 2), (0, 3)]);
        // Offset slice: offset == 3, storage.len() == 12 > numel() == 6.
        let offset = base.slice(&[(1, 3), (0, 3)]);

        let mut state = coeus_tensor::StateDict::<f32, MetalBackend>::new();
        state.insert("prefix", prefix);
        state.insert("offset", offset);

        let dir = std::env::temp_dir().join(format!(
            "coeus_metal_safetensors_slices_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("slices.safetensors");

        coeus_tensor::save_safetensors(&state, &path, None).unwrap();
        let loaded = coeus_tensor::load_safetensors::<f32, coeus_core::MoiraiBackend>(
            &path,
            coeus_tensor::StateLimits::default(),
        )
        .unwrap();

        assert_eq!(
            loaded.get("prefix").unwrap().as_slice(),
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        );
        assert_eq!(
            loaded.get("offset").unwrap().as_slice(),
            &[4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
