use coeus_accelerator::HephaestusBackend;
use coeus_core::{BinaryOp, ComputeBackend, CpuUnaryOp, Layout, Scalar};
use coeus_metal::MetalProvider;
use coeus_ops::{ElementwiseOps, RotateHalfOps};
use std::fmt::Debug;

type Backend = HephaestusBackend<MetalProvider>;

#[test]
fn rotate_half_dispatches_with_metal_parity() {
    if !require_device() {
        return;
    }
    let metal = Backend::new();
    let layout = Layout::new([2, 4].into());
    // SAFETY: the following `copy_to_device` initializes every element before any read.
    let mut input =
        unsafe { metal.allocate::<f32>(8) }.expect("invariant: test backend operation succeeds");
    metal
        .copy_to_device(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &mut input)
        .expect("invariant: test backend operation succeeds");
    let output = metal
        .rotate_half_storage(&input, &layout)
        .expect("Metal rotate-half dispatch");
    let mut actual = vec![0.0; 8];
    metal
        .copy_to_host(&output, &mut actual)
        .expect("invariant: test backend operation succeeds");
    assert_eq!(actual, [-3.0, -4.0, 1.0, 2.0, -7.0, -8.0, 5.0, 6.0]);
}

#[test]
fn partial_update_preserves_metal_parent_and_shared_source() {
    if !require_device() {
        return;
    }

    let backend = Backend::new();
    let parent_layout = Layout::new([2, 3].into());
    let destination_layout = parent_layout.slice(&[(0, 2), (1, 3)]);
    let rhs_layout = Layout::new([2, 2].into());
    // SAFETY: the following `copy_to_device` initializes every element before any read.
    let mut destination =
        unsafe { backend.allocate::<f32>(6) }.expect("invariant: test backend operation succeeds");
    // SAFETY: the following `copy_to_device` initializes every element before any read.
    let mut rhs =
        unsafe { backend.allocate::<f32>(4) }.expect("invariant: test backend operation succeeds");
    backend
        .copy_to_device(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &mut destination)
        .expect("invariant: test backend operation succeeds");
    backend
        .copy_to_device(&[10.0, 20.0, 30.0, 40.0], &mut rhs)
        .expect("invariant: test backend operation succeeds");
    let shared = destination.clone();

    backend
        .elementwise_binary_update(
            BinaryOp::Add,
            &mut destination,
            &destination_layout,
            &rhs,
            &rhs_layout,
        )
        .expect("Metal partial update");

    let mut actual = [0.0; 6];
    backend
        .copy_to_host(&destination, &mut actual)
        .expect("invariant: test backend operation succeeds");
    assert_close(
        &actual,
        &[1.0, 12.0, 23.0, 4.0, 35.0, 46.0],
        "partial update",
    );
    let mut shared_values = [0.0; 6];
    backend
        .copy_to_host(&shared, &mut shared_values)
        .expect("invariant: test backend operation succeeds");
    assert_close(
        &shared_values,
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "partial update shared source",
    );
}

fn require_device() -> bool {
    let available = hephaestus_metal::MetalDevice::try_default().is_ok();
    if !available {
        assert_ne!(
            std::env::var("HEPHAESTUS_METAL_REQUIRE_DEVICE").as_deref(),
            Ok("1"),
            "Metal CI requires an acquired device"
        );
    }
    available
}

fn assert_close(actual: &[f32], expected: &[f32], operation: &str) {
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        if expected.is_nan() {
            assert!(actual.is_nan(), "Metal {operation} expected NaN at {index}");
            continue;
        }
        if expected.is_infinite() {
            assert!(
                actual.is_infinite() && actual.is_sign_positive() == expected.is_sign_positive(),
                "Metal {operation} expected {expected} at {index}, got {actual}"
            );
            continue;
        }
        let tol = eunomia::CloseTolerance::from(eunomia::Tol::abs(f64::from(
            f32::EPSILON * 512.0 * expected.abs().max(1.0),
        )));
        if eunomia::CloseComparable::check_close(actual, expected, tol).is_err() {
            eunomia::assert_close!(
                &format!("Metal {operation}[{index}]"),
                actual,
                expected,
                tol
            );
        }
    }
}

fn assert_integer_comparisons<T>(backend: &Backend, lhs: &[T], rhs: &[T])
where
    T: Scalar + leto_ops::Scalar + Debug + PartialEq,
    coeus_metal::MetalProvider: coeus_accelerator::ElementwiseProvider<T>,
{
    let layout = Layout::new([lhs.len()].into());
    // SAFETY: the following `copy_to_device` initializes every element before any read.
    let mut device_lhs = unsafe { backend.allocate::<T>(lhs.len()) }
        .expect("invariant: test backend operation succeeds");
    // SAFETY: the following `copy_to_device` initializes every element before any read.
    let mut device_rhs = unsafe { backend.allocate::<T>(rhs.len()) }
        .expect("invariant: test backend operation succeeds");
    backend
        .copy_to_device(lhs, &mut device_lhs)
        .expect("invariant: test backend operation succeeds");
    backend
        .copy_to_device(rhs, &mut device_rhs)
        .expect("invariant: test backend operation succeeds");

    for operation in [
        BinaryOp::Eq,
        BinaryOp::Ne,
        BinaryOp::Lt,
        BinaryOp::Gt,
        BinaryOp::Le,
        BinaryOp::Ge,
    ] {
        let mut expected = vec![T::ZERO; lhs.len()];
        coeus_cpu::elementwise_binary_into(
            operation,
            &layout,
            lhs,
            &layout,
            rhs,
            &layout,
            &mut expected,
        )
        .expect("Leto integer comparison oracle failed");
        // SAFETY: the dispatched provider operation overwrites every logical output element before the buffer is read.
        let mut actual = unsafe { backend.allocate::<T>(lhs.len()) }
            .expect("invariant: test backend operation succeeds");
        backend
            .elementwise_binary(
                operation,
                &device_lhs,
                &layout,
                &device_rhs,
                &layout,
                &mut actual,
                &layout,
            )
            .expect("Metal integer comparison dispatch failed");
        let mut actual_values = vec![T::ZERO; lhs.len()];
        backend
            .copy_to_host(&actual, &mut actual_values)
            .expect("invariant: test backend operation succeeds");
        assert_eq!(
            actual_values, expected,
            "Metal integer {operation:?} mismatch"
        );
    }
}

#[path = "elementwise/extended.rs"]
mod extended;

#[test]
fn metal_elementwise_binary_update_unique_cow_and_aliasing() {
    if !require_device() {
        return;
    }

    let backend = Backend::new();
    let parent_layout = Layout::new([2, 3].into());
    let dst_layout = parent_layout.slice(&[(0, 2), (1, 3)]);
    let rhs_layout = Layout::new([2, 2].into());

    // SAFETY: `copy_to_device` initializes every element before any read.
    let mut dst = unsafe { backend.allocate::<f32>(6) }.expect("alloc dst");
    // SAFETY: `copy_to_device` initializes every element before any read.
    let mut rhs = unsafe { backend.allocate::<f32>(4) }.expect("alloc rhs");
    backend
        .copy_to_device(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &mut dst)
        .expect("upload dst");
    backend
        .copy_to_device(&[10.0, 20.0, 30.0, 40.0], &mut rhs)
        .expect("upload rhs");

    // 1. Unique ownership (`strong_count == 1`): zero copy_buffer / same allocation_id.
    assert!(dst.is_unique());
    let id_before = dst.allocation_id();
    backend
        .elementwise_binary_update(BinaryOp::Add, &mut dst, &dst_layout, &rhs, &rhs_layout)
        .expect("metal unique binary update");
    assert_eq!(
        dst.allocation_id(),
        id_before,
        "unique dst must update in place without reallocating or copying buffer"
    );
    let mut actual = [0.0_f32; 6];
    backend
        .copy_to_host(&dst, &mut actual)
        .expect("download dst");
    assert_close(
        &actual,
        &[1.0, 12.0, 23.0, 4.0, 35.0, 46.0],
        "unique binary_update",
    );

    // 2. Shared ownership (`strong_count > 1`): COW detaches without mutating shared clone.
    let shared = dst.clone();
    assert!(!dst.is_unique());
    backend
        .elementwise_binary_update(BinaryOp::Mul, &mut dst, &dst_layout, &rhs, &rhs_layout)
        .expect("metal shared COW binary update");
    assert_ne!(dst.allocation_id(), shared.allocation_id());
    backend
        .copy_to_host(&dst, &mut actual)
        .expect("download cow dst");
    assert_close(
        &actual,
        &[1.0, 120.0, 460.0, 4.0, 1050.0, 1840.0],
        "cow binary_update",
    );
    let mut shared_vals = [0.0_f32; 6];
    backend
        .copy_to_host(&shared, &mut shared_vals)
        .expect("download shared");
    assert_close(
        &shared_vals,
        &[1.0, 12.0, 23.0, 4.0, 35.0, 46.0],
        "shared binary_update untouched",
    );

    // 3. Aliasing (`dst` and `rhs` sharing backing storage): safe COW detachment.
    let rhs_alias = shared.clone();
    let mut dst_alias = shared;
    backend
        .elementwise_binary_update(
            BinaryOp::Sub,
            &mut dst_alias,
            &dst_layout,
            &rhs_alias,
            &dst_layout,
        )
        .expect("metal aliased binary update");
    backend
        .copy_to_host(&dst_alias, &mut actual)
        .expect("download aliased dst");
    assert_close(
        &actual,
        &[1.0, 0.0, 0.0, 4.0, 0.0, 0.0],
        "aliased binary_update",
    );
    backend
        .copy_to_host(&rhs_alias, &mut shared_vals)
        .expect("download rhs_alias");
    assert_close(
        &shared_vals,
        &[1.0, 12.0, 23.0, 4.0, 35.0, 46.0],
        "rhs_alias untouched",
    );
}

#[test]
fn metal_elementwise_identity_and_copy_into_strided_storage() {
    use coeus_ops::elementwise_identity;
    use coeus_tensor::Tensor;
    use eunomia::F16;

    if !require_device() {
        return;
    }

    let backend = Backend::new();

    // f32
    let src_f32 = Tensor::from_slice_on([2, 3], &[1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0], &backend)
        .expect("f32 src");
    let id_f32 = elementwise_identity(&src_f32.permute(&[1, 0]), &backend).expect("identity f32");
    assert!(id_f32.is_contiguous());
    assert_close(
        &id_f32.to_vec().expect("to_vec f32"),
        &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0],
        "identity f32",
    );

    // i32 & u32
    let src_i32 =
        Tensor::from_slice_on([2, 2], &[10_i32, -20, 30, -40], &backend).expect("i32 src");
    let id_i32 = elementwise_identity(&src_i32.permute(&[1, 0]), &backend).expect("identity i32");
    assert_eq!(id_i32.to_vec().expect("to_vec i32"), vec![10, 30, -20, -40]);

    let src_u32 = Tensor::from_slice_on([2, 2], &[7_u32, 8, 9, 10], &backend).expect("u32 src");
    let id_u32 = elementwise_identity(&src_u32.permute(&[1, 0]), &backend).expect("identity u32");
    assert_eq!(id_u32.to_vec().expect("to_vec u32"), vec![7, 9, 8, 10]);

    // Strided copy preserving outside elements + COW
    let dst_parent = Layout::new([2, 3].into());
    let dst_slice = dst_parent.slice(&[(0, 2), (1, 3)]);
    let mut dst_u32 = backend.allocate_zeroed::<u32>(6).expect("alloc dst u32");
    backend
        .copy_to_device(&[100, 1, 2, 200, 3, 4], &mut dst_u32)
        .expect("upload dst u32");
    let shared_u32 = dst_u32.clone();
    backend
        .copy_into_strided_storage(
            src_u32.storage(),
            src_u32.layout(),
            &mut dst_u32,
            &dst_slice,
        )
        .expect("copy_into_strided_storage u32");
    let mut actual_u32 = [0_u32; 6];
    backend
        .copy_to_host(&dst_u32, &mut actual_u32)
        .expect("download dst u32");
    assert_eq!(actual_u32, [100, 7, 8, 200, 9, 10]);
    backend
        .copy_to_host(&shared_u32, &mut actual_u32)
        .expect("download shared u32");
    assert_eq!(actual_u32, [100, 1, 2, 200, 3, 4]);

    // F16
    if coeus_metal::metal_supports_f16().unwrap_or(false) {
        let vals_f16: Vec<F16> = [1.5_f32, -2.5, 3.25, 4.5, -5.5, 6.25]
            .into_iter()
            .map(F16::from_f32)
            .collect();
        let src_f16 = Tensor::from_slice_on([2, 3], &vals_f16, &backend).expect("f16 src");
        let id_f16 =
            elementwise_identity(&src_f16.permute(&[1, 0]), &backend).expect("identity f16");
        let got: Vec<f32> = id_f16
            .to_vec()
            .expect("to_vec f16")
            .into_iter()
            .map(|v| v.to_f32())
            .collect();
        assert_close(&got, &[1.5, 4.5, -2.5, -5.5, 3.25, 6.25], "identity f16");
    }
}

#[test]
fn metal_embedding_scatter_add_unchecked_and_quest_select_into() {
    use coeus_ops::{EmbeddingOps, QuestSelectParams};
    use coeus_tensor::Tensor;
    use eunomia::F16;

    if !require_device() {
        return;
    }

    let backend = Backend::new();

    // 1. Embedding scatter_add_unchecked parity + OOB no-op
    let grad_out = Tensor::from_slice_on(
        [4, 2],
        &[1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        &backend,
    )
    .expect("grad_out");
    let indices = Tensor::from_slice_on([4], &[2_u32, 0, 2, 1], &backend).expect("indices");
    let checked = backend
        .embedding_scatter_add_storage(4, 2, indices.storage(), 4, grad_out.storage(), Some(1))
        .expect("checked metal scatter_add");
    let unchecked = backend
        .embedding_scatter_add_unchecked_storage(
            4,
            2,
            indices.storage(),
            4,
            grad_out.storage(),
            Some(1),
        )
        .expect("unchecked metal scatter_add");
    let mut checked_host = [0.0_f32; 8];
    let mut unchecked_host = [0.0_f32; 8];
    backend
        .copy_to_host(&checked, &mut checked_host)
        .expect("download checked");
    backend
        .copy_to_host(&unchecked, &mut unchecked_host)
        .expect("download unchecked");
    assert_close(&unchecked_host, &checked_host, "scatter_add_unchecked f32");

    // OOB index must be safely ignored by unchecked shader without error/panic/corruption.
    let oob_idx = Tensor::from_slice_on([2], &[1_u32, 99], &backend).expect("oob idx");
    let go_2 = Tensor::from_slice_on([2, 2], &[1.5_f32, 2.5, 9.0, 9.0], &backend).expect("go_2");
    let oob_out = backend
        .embedding_scatter_add_unchecked_storage(3, 2, oob_idx.storage(), 2, go_2.storage(), None)
        .expect("metal unchecked oob no-op");
    let mut oob_host = [0.0_f32; 6];
    backend
        .copy_to_host(&oob_out, &mut oob_host)
        .expect("download oob_out");
    assert_close(
        &oob_host,
        &[0.0, 0.0, 1.5, 2.5, 0.0, 0.0],
        "scatter_add_unchecked oob",
    );

    // 2. Quest select blocks _into parity + COW
    let params = QuestSelectParams {
        batch: 1,
        n_q: 4,
        n_kv: 2,
        d_head: 8,
        num_blocks: 6,
        top_k_blocks: 2,
        num_sink_blocks: 1,
        num_recent_blocks: 1,
        per_kv_head: false,
    };
    let q_vals: Vec<f32> = (0..params.batch * params.n_q * params.d_head)
        .map(|i| ((i as f32) * 0.13).sin())
        .collect();
    let k_min_vals: Vec<f32> = (0..params.batch * params.n_kv * params.num_blocks * params.d_head)
        .map(|i| ((i as f32) * 0.07).cos() - 0.5)
        .collect();
    let k_max_vals: Vec<f32> = k_min_vals.iter().map(|&v| v + 0.8).collect();
    let q = Tensor::from_slice_on([params.batch, params.n_q, params.d_head], &q_vals, &backend)
        .expect("q");
    let k_min = Tensor::from_slice_on(
        [params.batch, params.n_kv, params.num_blocks, params.d_head],
        &k_min_vals,
        &backend,
    )
    .expect("k_min");
    let k_max = Tensor::from_slice_on(
        [params.batch, params.n_kv, params.num_blocks, params.d_head],
        &k_max_vals,
        &backend,
    )
    .expect("k_max");

    let expected_buf = backend
        .try_quest_select_blocks_storage(q.storage(), k_min.storage(), k_max.storage(), params)
        .expect("metal quest_select supported")
        .expect("metal quest_select ok");
    let out_len = params.batch * params.n_kv * params.blocks_per_head();
    let mut into_buf = backend
        .allocate_zeroed::<u32>(out_len)
        .expect("alloc out_indices");
    let id_before = into_buf.allocation_id();
    backend
        .try_quest_select_blocks_into_storage(
            q.storage(),
            k_min.storage(),
            k_max.storage(),
            &mut into_buf,
            params,
        )
        .expect("metal quest_select_into supported")
        .expect("metal quest_select_into ok");
    assert_eq!(into_buf.allocation_id(), id_before);

    let mut exp_idx = vec![0_u32; out_len];
    let mut got_idx = vec![0_u32; out_len];
    backend
        .copy_to_host(&expected_buf, &mut exp_idx)
        .expect("download expected quest indices");
    backend
        .copy_to_host(&into_buf, &mut got_idx)
        .expect("download into quest indices");
    assert_eq!(got_idx, exp_idx);

    if coeus_metal::metal_supports_f16().unwrap_or(false) {
        let q16 = Tensor::from_slice_on(
            [params.batch, params.n_q, params.d_head],
            &q_vals
                .iter()
                .copied()
                .map(F16::from_f32)
                .collect::<Vec<_>>(),
            &backend,
        )
        .expect("q16");
        let k_min16 = Tensor::from_slice_on(
            [params.batch, params.n_kv, params.num_blocks, params.d_head],
            &k_min_vals
                .iter()
                .copied()
                .map(F16::from_f32)
                .collect::<Vec<_>>(),
            &backend,
        )
        .expect("k_min16");
        let k_max16 = Tensor::from_slice_on(
            [params.batch, params.n_kv, params.num_blocks, params.d_head],
            &k_max_vals
                .iter()
                .copied()
                .map(F16::from_f32)
                .collect::<Vec<_>>(),
            &backend,
        )
        .expect("k_max16");
        let expected_buf16 = backend
            .try_quest_select_blocks_storage(
                q16.storage(),
                k_min16.storage(),
                k_max16.storage(),
                params,
            )
            .expect("metal f16 quest_select supported")
            .expect("metal f16 quest_select ok");
        let shared_idx = into_buf.clone();
        backend
            .try_quest_select_blocks_into_storage(
                q16.storage(),
                k_min16.storage(),
                k_max16.storage(),
                &mut into_buf,
                params,
            )
            .expect("metal f16 quest_select_into supported")
            .expect("metal f16 quest_select_into ok");
        assert_ne!(into_buf.allocation_id(), shared_idx.allocation_id());
        let mut exp16 = vec![0_u32; out_len];
        let mut got16 = vec![0_u32; out_len];
        backend
            .copy_to_host(&expected_buf16, &mut exp16)
            .expect("download exp16");
        backend
            .copy_to_host(&into_buf, &mut got16)
            .expect("download got16");
        assert_eq!(got16, exp16);
    }
}

#[test]
fn metal_f16_binary_update_cow_alias_and_embedding_scatter_add_duplicates() {
    use coeus_core::CpuAddressableStorage;
    use coeus_ops::EmbeddingOps;
    use coeus_tensor::Tensor;
    use eunomia::F16;

    if !require_device() || !coeus_metal::metal_supports_f16().unwrap_or(false) {
        return;
    }
    let backend = Backend::new();
    let parent_layout = Layout::new([2, 3].into());
    let dst_layout = parent_layout.slice(&[(0, 2), (1, 3)]);
    let rhs_layout = Layout::new([2, 2].into());

    let to_f16 = |s: &[f32]| -> Vec<F16> { s.iter().copied().map(F16::from_f32).collect() };
    let mut dst = unsafe { backend.allocate::<F16>(6) }.expect("alloc dst f16");
    let mut rhs = unsafe { backend.allocate::<F16>(4) }.expect("alloc rhs f16");
    backend
        .copy_to_device(&to_f16(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), &mut dst)
        .expect("upload dst f16");
    backend
        .copy_to_device(&to_f16(&[10.0, 20.0, 30.0, 40.0]), &mut rhs)
        .expect("upload rhs f16");

    // Unique F16 in-place update
    let id_before = dst.allocation_id();
    backend
        .elementwise_binary_update(BinaryOp::Add, &mut dst, &dst_layout, &rhs, &rhs_layout)
        .expect("metal f16 unique binary_update");
    assert_eq!(dst.allocation_id(), id_before);

    // Shared F16 COW update + self-aliasing (`dst` and `rhs` share storage)
    let shared = dst.clone();
    backend
        .elementwise_binary_update(BinaryOp::Add, &mut dst, &dst_layout, &shared, &dst_layout)
        .expect("metal f16 aliased binary_update");
    assert_ne!(dst.allocation_id(), shared.allocation_id());

    let mut dst_host = [F16::ZERO; 6];
    let mut shared_host = [F16::ZERO; 6];
    backend
        .copy_to_host(&dst, &mut dst_host)
        .expect("download f16 dst");
    backend
        .copy_to_host(&shared, &mut shared_host)
        .expect("download f16 shared");
    let dst_f32: Vec<f32> = dst_host.iter().map(|v| v.to_f32()).collect();
    let shared_f32: Vec<f32> = shared_host.iter().map(|v| v.to_f32()).collect();
    assert_close(
        &shared_f32,
        &[1.0, 12.0, 23.0, 4.0, 35.0, 46.0],
        "f16 shared",
    );
    assert_close(
        &dst_f32,
        &[1.0, 24.0, 46.0, 4.0, 70.0, 92.0],
        "f16 aliased dst",
    );

    // F16 Embedding scatter_add_unchecked with padding_idx + duplicate indices vs CPU
    let cpu = coeus_core::MoiraiBackend::new();
    let go_vals: Vec<f32> = vec![1.5, -2.0, 0.5, 4.0, 2.5, 3.0, -1.0, 0.25, 0.75, 1.25];
    let go_f16 = to_f16(&go_vals);
    let idx_vals = [3_u32, 1, 3, 0, 1];
    let go_gpu = Tensor::from_slice_on([5, 2], &go_f16, &backend).expect("go_gpu f16");
    let idx_gpu = Tensor::from_slice_on([5], &idx_vals, &backend).expect("idx_gpu");
    let go_cpu = Tensor::from_slice_on([5, 2], &go_f16, &cpu).expect("go_cpu f16");
    let idx_cpu = Tensor::from_slice_on([5], &idx_vals, &cpu).expect("idx_cpu");

    let cpu_gw = cpu
        .embedding_scatter_add_unchecked_storage(
            4,
            2,
            idx_cpu.storage(),
            5,
            go_cpu.storage(),
            Some(1),
        )
        .expect("cpu f16 scatter_add_unchecked");
    let gpu_gw = backend
        .embedding_scatter_add_unchecked_storage(
            4,
            2,
            idx_gpu.storage(),
            5,
            go_gpu.storage(),
            Some(1),
        )
        .expect("metal f16 scatter_add_unchecked");
    let mut gpu_host = [F16::ZERO; 8];
    backend
        .copy_to_host(&gpu_gw, &mut gpu_host)
        .expect("download f16 gw");
    assert_eq!(
        gpu_host.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        cpu_gw
            .as_slice()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        "F16 Metal scatter_add_unchecked must match CPU bit-for-bit"
    );
}
