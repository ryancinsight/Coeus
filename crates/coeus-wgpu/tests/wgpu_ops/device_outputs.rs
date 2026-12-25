#[path = "../../../coeus-ops/tests/ops/ownership/device_outputs.rs"]
mod shared;
#[path = "../../../coeus-accelerator/tests/support/device_transfer.rs"]
mod transfer;

use coeus_accelerator::HephaestusBackend;
use coeus_wgpu::WgpuBackend;
use shared::{
    preserves_output_clones, rejects_invalid_output_write, scans_preserve_output_clones, Add,
    Negate, Product, Square, Sum,
};

#[test]
fn backend_rejects_invalid_device_transfer_without_detaching() {
    if !crate::availability::device_available("device transfer validation") {
        return;
    }
    let backend = WgpuBackend::new();
    transfer::rejects_invalid_device_transfer_without_detaching(&backend, |error| {
        matches!(
            error,
            coeus_wgpu::WgpuBackendError::Validation(
                coeus_core::BackendError::BufferLengthMismatch {
                    operation: "copy_to_device",
                    source_len: 1,
                    destination_len: 2,
                } | coeus_core::BackendError::BufferLengthMismatch {
                    operation: "copy_to_host",
                    source_len: 2,
                    destination_len: 1,
                }
            )
        )
    });
}

#[test]
fn backend_negate_preserves_output_clones() {
    if !crate::availability::device_available("device output ownership") {
        return;
    }
    preserves_output_clones(&WgpuBackend::new(), Negate, 1.0_f32);
    preserves_output_clones(&WgpuBackend::new(), Negate, 1_i32);
}

#[test]
fn backend_add_preserves_output_clones() {
    if !crate::availability::device_available("device output ownership") {
        return;
    }
    preserves_output_clones(&WgpuBackend::new(), Add, 1.0_f32);
    preserves_output_clones(&WgpuBackend::new(), Add, 1_i32);
    preserves_output_clones(&WgpuBackend::new(), Add, 1_u32);
}

#[test]
fn backend_sum_preserves_output_clones() {
    if !crate::availability::device_available("device output ownership") {
        return;
    }
    preserves_output_clones(&WgpuBackend::new(), Sum, 1.0_f32);
    preserves_output_clones(&WgpuBackend::new(), Sum, 1_i32);
    preserves_output_clones(&WgpuBackend::new(), Sum, 1_u32);
}

#[test]
fn backend_product_preserves_output_clones() {
    if !crate::availability::device_available("device output ownership") {
        return;
    }
    preserves_output_clones(&WgpuBackend::new(), Product, 1.0_f32);
    preserves_output_clones(&WgpuBackend::new(), Product, 1_i32);
    preserves_output_clones(&WgpuBackend::new(), Product, 1_u32);
}

#[test]
fn backend_invalid_output_requests_preserve_values() {
    if !crate::availability::device_available("device output ownership") {
        return;
    }
    rejects_invalid_output_write(&WgpuBackend::new(), Negate, 1.0_f32);
    rejects_invalid_output_write(&WgpuBackend::new(), Negate, 1_i32);
    rejects_invalid_output_write(&WgpuBackend::new(), Add, 1.0_f32);
    rejects_invalid_output_write(&WgpuBackend::new(), Add, 1_i32);
    rejects_invalid_output_write(&WgpuBackend::new(), Add, 1_u32);
    rejects_invalid_output_write(&WgpuBackend::new(), Sum, 1.0_f32);
    rejects_invalid_output_write(&WgpuBackend::new(), Sum, 1_i32);
    rejects_invalid_output_write(&WgpuBackend::new(), Sum, 1_u32);
    rejects_invalid_output_write(&WgpuBackend::new(), Product, 1.0_f32);
    rejects_invalid_output_write(&WgpuBackend::new(), Product, 1_i32);
    rejects_invalid_output_write(&WgpuBackend::new(), Product, 1_u32);
}

#[test]
fn provider_backend_negate_preserves_output_clones() {
    if !crate::availability::device_available("device output ownership") {
        return;
    }
    preserves_output_clones(&HephaestusBackend::<WgpuBackend>::new(), Negate, 1.0_f32);
    preserves_output_clones(&HephaestusBackend::<WgpuBackend>::new(), Negate, 1_i32);
}

#[test]
fn provider_backend_add_preserves_output_clones() {
    if !crate::availability::device_available("device output ownership") {
        return;
    }
    preserves_output_clones(&HephaestusBackend::<WgpuBackend>::new(), Add, 1.0_f32);
    preserves_output_clones(&HephaestusBackend::<WgpuBackend>::new(), Add, 1_i32);
    preserves_output_clones(&HephaestusBackend::<WgpuBackend>::new(), Add, 1_u32);
}

#[test]
fn provider_backend_sum_preserves_output_clones() {
    if !crate::availability::device_available("device output ownership") {
        return;
    }
    preserves_output_clones(&HephaestusBackend::<WgpuBackend>::new(), Sum, 1.0_f32);
    preserves_output_clones(&HephaestusBackend::<WgpuBackend>::new(), Sum, 1_i32);
    preserves_output_clones(&HephaestusBackend::<WgpuBackend>::new(), Sum, 1_u32);
}

#[test]
fn provider_backend_invalid_output_requests_preserve_values() {
    if !crate::availability::device_available("device output ownership") {
        return;
    }
    rejects_invalid_output_write(&HephaestusBackend::<WgpuBackend>::new(), Negate, 1.0_f32);
    rejects_invalid_output_write(&HephaestusBackend::<WgpuBackend>::new(), Negate, 1_i32);
    rejects_invalid_output_write(&HephaestusBackend::<WgpuBackend>::new(), Add, 1.0_f32);
    rejects_invalid_output_write(&HephaestusBackend::<WgpuBackend>::new(), Add, 1_i32);
    rejects_invalid_output_write(&HephaestusBackend::<WgpuBackend>::new(), Add, 1_u32);
    rejects_invalid_output_write(&HephaestusBackend::<WgpuBackend>::new(), Sum, 1.0_f32);
    rejects_invalid_output_write(&HephaestusBackend::<WgpuBackend>::new(), Sum, 1_i32);
    rejects_invalid_output_write(&HephaestusBackend::<WgpuBackend>::new(), Sum, 1_u32);
}

#[test]
fn backend_square_preserves_output_clones() {
    if !crate::availability::device_available("device output ownership") {
        return;
    }
    preserves_output_clones(&WgpuBackend::new(), Square, 1.0_f32);
    rejects_invalid_output_write(&WgpuBackend::new(), Square, 1.0_f32);
    preserves_output_clones(&HephaestusBackend::<WgpuBackend>::new(), Square, 1.0_f32);
    rejects_invalid_output_write(&HephaestusBackend::<WgpuBackend>::new(), Square, 1.0_f32);
}

#[test]
fn backend_scans_preserves_output_clones() {
    if !crate::availability::device_available("device output ownership") {
        return;
    }
    scans_preserve_output_clones(&WgpuBackend::new(), 1.0_f32);
    scans_preserve_output_clones(&WgpuBackend::new(), 1_i32);
    scans_preserve_output_clones(&WgpuBackend::new(), 1_u32);
    scans_preserve_output_clones(&HephaestusBackend::<WgpuBackend>::new(), 1.0_f32);
    scans_preserve_output_clones(&HephaestusBackend::<WgpuBackend>::new(), 1_i32);
    scans_preserve_output_clones(&HephaestusBackend::<WgpuBackend>::new(), 1_u32);
}

#[test]
fn wgpu_elementwise_binary_update_unique_cow_and_aliasing() {
    use coeus_core::{BinaryOp, ComputeBackend, Layout};
    use coeus_ops::ElementwiseOps;

    if !crate::availability::device_available("wgpu binary update") {
        return;
    }

    let parent_layout = Layout::new([2, 3].into());
    let dst_layout = parent_layout.slice(&[(0, 2), (1, 3)]);
    let rhs_layout = Layout::new([2, 2].into());

    // 1. HephaestusBackend::<WgpuBackend>: check allocation_id invariance on unique dst, COW, and aliasing.
    let h_backend = HephaestusBackend::<WgpuBackend>::new();
    // SAFETY: `copy_to_device` initializes all elements before read.
    let mut dst = unsafe { h_backend.allocate::<f32>(6) }.expect("alloc h_dst");
    // SAFETY: `copy_to_device` initializes all elements before read.
    let mut rhs = unsafe { h_backend.allocate::<f32>(4) }.expect("alloc h_rhs");
    h_backend
        .copy_to_device(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &mut dst)
        .expect("upload h_dst");
    h_backend
        .copy_to_device(&[10.0, 20.0, 30.0, 40.0], &mut rhs)
        .expect("upload h_rhs");

    assert!(dst.is_unique());
    let id_before = dst.allocation_id();
    h_backend
        .elementwise_binary_update(BinaryOp::Add, &mut dst, &dst_layout, &rhs, &rhs_layout)
        .expect("hephaestus wgpu unique binary update");
    assert_eq!(dst.allocation_id(), id_before);

    let shared = dst.clone();
    h_backend
        .elementwise_binary_update(BinaryOp::Mul, &mut dst, &dst_layout, &rhs, &rhs_layout)
        .expect("hephaestus wgpu cow binary update");
    assert_ne!(dst.allocation_id(), shared.allocation_id());
    let mut host = [0.0_f32; 6];
    h_backend.copy_to_host(&dst, &mut host).expect("dl dst");
    assert_eq!(host, [1.0, 120.0, 460.0, 4.0, 1050.0, 1840.0]);
    h_backend
        .copy_to_host(&shared, &mut host)
        .expect("dl shared");
    assert_eq!(host, [1.0, 12.0, 23.0, 4.0, 35.0, 46.0]);

    // 2. WgpuBackend: unique, COW, and aliased dst/rhs sharing storage.
    let w_backend = WgpuBackend::new();
    // SAFETY: `copy_to_device` initializes all elements before read.
    let mut w_dst = unsafe { w_backend.allocate::<f32>(6) }.expect("alloc w_dst");
    // SAFETY: `copy_to_device` initializes all elements before read.
    let mut w_rhs = unsafe { w_backend.allocate::<f32>(4) }.expect("alloc w_rhs");
    w_backend
        .copy_to_device(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &mut w_dst)
        .expect("upload w_dst");
    w_backend
        .copy_to_device(&[10.0, 20.0, 30.0, 40.0], &mut w_rhs)
        .expect("upload w_rhs");
    w_backend
        .elementwise_binary_update(BinaryOp::Add, &mut w_dst, &dst_layout, &w_rhs, &rhs_layout)
        .expect("wgpu unique binary update");
    let w_alias = w_dst.clone();
    w_backend
        .elementwise_binary_update(
            BinaryOp::Sub,
            &mut w_dst,
            &dst_layout,
            &w_alias,
            &dst_layout,
        )
        .expect("wgpu aliased binary update");
    w_backend.copy_to_host(&w_dst, &mut host).expect("dl w_dst");
    assert_eq!(host, [1.0, 0.0, 0.0, 4.0, 0.0, 0.0]);
    w_backend
        .copy_to_host(&w_alias, &mut host)
        .expect("dl w_alias");
    assert_eq!(host, [1.0, 12.0, 23.0, 4.0, 35.0, 46.0]);
}

#[test]
fn wgpu_elementwise_identity_and_copy_into_strided_storage() {
    use coeus_core::{ComputeBackend, Layout};
    use coeus_ops::{elementwise_identity, ElementwiseOps};
    use coeus_tensor::Tensor;

    if !crate::availability::device_available("wgpu identity and strided copy") {
        return;
    }

    let backend = WgpuBackend::new();
    let src_f32 = Tensor::from_slice_on([2, 3], &[1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0], &backend)
        .expect("f32 src");
    let id_f32 = elementwise_identity(&src_f32.permute(&[1, 0]), &backend).expect("identity f32");
    assert_eq!(
        id_f32.to_vec().expect("to_vec f32"),
        vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
    );

    let src_i32 =
        Tensor::from_slice_on([2, 2], &[10_i32, -20, 30, -40], &backend).expect("i32 src");
    let id_i32 = elementwise_identity(&src_i32.permute(&[1, 0]), &backend).expect("identity i32");
    assert_eq!(id_i32.to_vec().expect("to_vec i32"), vec![10, 30, -20, -40]);

    let src_u32 = Tensor::from_slice_on([2, 2], &[7_u32, 8, 9, 10], &backend).expect("u32 src");
    let id_u32 = elementwise_identity(&src_u32.permute(&[1, 0]), &backend).expect("identity u32");
    assert_eq!(id_u32.to_vec().expect("to_vec u32"), vec![7, 9, 8, 10]);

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
        .expect("wgpu copy_into_strided_storage u32");
    let mut got = [0_u32; 6];
    backend.copy_to_host(&dst_u32, &mut got).expect("dl dst");
    assert_eq!(got, [100, 7, 8, 200, 9, 10]);
    backend
        .copy_to_host(&shared_u32, &mut got)
        .expect("dl shared");
    assert_eq!(got, [100, 1, 2, 200, 3, 4]);
}

#[test]
fn wgpu_quest_select_blocks_into_storage_parity_and_cow() {
    use coeus_core::ComputeBackend;
    use coeus_ops::{ElementwiseOps, QuestSelectParams};
    use coeus_tensor::Tensor;

    if !crate::availability::device_available("wgpu quest into") {
        return;
    }

    let w_backend = WgpuBackend::new();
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
    let q = Tensor::from_slice_on(
        [params.batch, params.n_q, params.d_head],
        &q_vals,
        &w_backend,
    )
    .expect("q");
    let k_min = Tensor::from_slice_on(
        [params.batch, params.n_kv, params.num_blocks, params.d_head],
        &k_min_vals,
        &w_backend,
    )
    .expect("k_min");
    let k_max = Tensor::from_slice_on(
        [params.batch, params.n_kv, params.num_blocks, params.d_head],
        &k_max_vals,
        &w_backend,
    )
    .expect("k_max");
    let expected = w_backend
        .try_quest_select_blocks_storage(q.storage(), k_min.storage(), k_max.storage(), params)
        .expect("wgpu quest_select supported")
        .expect("wgpu quest_select ok");
    let out_len = params.batch * params.n_kv * params.blocks_per_head();
    let mut into_buf = w_backend
        .allocate_zeroed::<u32>(out_len)
        .expect("alloc out_indices");
    let shared_idx = into_buf.clone();
    w_backend
        .try_quest_select_blocks_into_storage(
            q.storage(),
            k_min.storage(),
            k_max.storage(),
            &mut into_buf,
            params,
        )
        .expect("wgpu quest_select_into supported")
        .expect("wgpu quest_select_into ok");
    let mut exp_idx = vec![0_u32; out_len];
    let mut got_idx = vec![0_u32; out_len];
    let mut shared_vals = vec![99_u32; out_len];
    w_backend
        .copy_to_host(&expected, &mut exp_idx)
        .expect("dl expected");
    w_backend
        .copy_to_host(&into_buf, &mut got_idx)
        .expect("dl into");
    w_backend
        .copy_to_host(&shared_idx, &mut shared_vals)
        .expect("dl shared");
    assert_eq!(got_idx, exp_idx);
    assert_eq!(shared_vals, vec![0_u32; out_len]);
}
