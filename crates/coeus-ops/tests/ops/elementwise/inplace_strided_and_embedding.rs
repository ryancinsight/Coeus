use coeus_core::{BinaryOp, ComputeBackend, CpuAddressableStorage, Layout, MoiraiBackend};
use coeus_ops::{
    elementwise_identity, embedding_backward_on_device, embedding_backward_on_device_unchecked,
    ElementwiseOps, EmbeddingOps, QuestSelectParams,
};
use coeus_tensor::Tensor;
use eunomia::F16;

#[test]
fn cpu_binary_update_preserves_outside_elements_cow_and_aliasing() {
    let backend = MoiraiBackend::new();
    let parent_layout = Layout::new([2, 3].into());
    let dst_layout = parent_layout.slice(&[(0, 2), (1, 3)]);
    let rhs_layout = Layout::new([2, 2].into());

    // SAFETY: `copy_to_device` initializes all elements before read.
    let mut dst = unsafe { backend.allocate::<f32>(6) }.expect("allocate dst");
    backend
        .copy_to_device(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &mut dst)
        .expect("upload dst");
    // SAFETY: `copy_to_device` initializes all elements before read.
    let mut rhs = unsafe { backend.allocate::<f32>(4) }.expect("allocate rhs");
    backend
        .copy_to_device(&[10.0, 20.0, 30.0, 40.0], &mut rhs)
        .expect("upload rhs");

    let shared = dst.clone();
    backend
        .elementwise_binary_update(BinaryOp::Add, &mut dst, &dst_layout, &rhs, &rhs_layout)
        .expect("cpu binary update with shared clone");
    let mut actual = [0.0_f32; 6];
    backend
        .copy_to_host(&dst, &mut actual)
        .expect("download dst");
    assert_eq!(actual, [1.0, 12.0, 23.0, 4.0, 35.0, 46.0]);

    let mut orig = [0.0_f32; 6];
    backend
        .copy_to_host(&shared, &mut orig)
        .expect("download shared");
    assert_eq!(orig, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

    // Same backing buffer shared between dst and rhs.
    let rhs_alias = dst.clone();
    backend
        .elementwise_binary_update(
            BinaryOp::Sub,
            &mut dst,
            &dst_layout,
            &rhs_alias,
            &dst_layout,
        )
        .expect("cpu binary update with aliased rhs");
    backend
        .copy_to_host(&dst, &mut actual)
        .expect("download dst after alias");
    assert_eq!(actual, [1.0, 0.0, 0.0, 4.0, 0.0, 0.0]);
    backend
        .copy_to_host(&rhs_alias, &mut orig)
        .expect("download rhs_alias");
    assert_eq!(orig, [1.0, 12.0, 23.0, 4.0, 35.0, 46.0]);
}

#[test]
fn cpu_elementwise_identity_and_copy_into_strided_storage_multi_dtype() {
    let backend = MoiraiBackend::new();

    // f32 transposed source -> compact identity
    let src_f32 = Tensor::from_slice_on([2, 3], &[1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0], &backend)
        .expect("f32 src");
    let transposed_f32 = src_f32.permute(&[1, 0]);
    let id_f32 = elementwise_identity(&transposed_f32, &backend).expect("identity f32");
    assert!(id_f32.is_contiguous());
    assert_eq!(id_f32.shape(), &[3, 2]);
    assert_eq!(id_f32.as_slice(), &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);

    // F16 transposed source -> compact identity
    let vals_f16: Vec<F16> = [1.5_f32, -2.5, 3.25, 4.5, -5.5, 6.25]
        .into_iter()
        .map(F16::from_f32)
        .collect();
    let src_f16 = Tensor::from_slice_on([2, 3], &vals_f16, &backend).expect("f16 src");
    let id_f16 = elementwise_identity(&src_f16.permute(&[1, 0]), &backend).expect("identity f16");
    assert_eq!(
        id_f16
            .as_slice()
            .iter()
            .map(|v| v.to_f32())
            .collect::<Vec<_>>(),
        vec![1.5, 4.5, -2.5, -5.5, 3.25, 6.25]
    );

    // i32 & u32 identity + strided destination preserving outside elements and COW
    let src_i32 =
        Tensor::from_slice_on([2, 2], &[10_i32, -20, 30, -40], &backend).expect("i32 src");
    let id_i32 = elementwise_identity(&src_i32.permute(&[1, 0]), &backend).expect("identity i32");
    assert_eq!(id_i32.as_slice(), &[10, 30, -20, -40]);

    let src_u32 = Tensor::from_slice_on([2, 2], &[7_u32, 8, 9, 10], &backend).expect("u32 src");
    let id_u32 = elementwise_identity(&src_u32.permute(&[1, 0]), &backend).expect("identity u32");
    assert_eq!(id_u32.as_slice(), &[7, 9, 8, 10]);

    let dst_parent = Layout::new([2, 3].into());
    let dst_slice = dst_parent.slice(&[(0, 2), (1, 3)]);
    let mut dst_buf = backend.allocate_zeroed::<u32>(6).expect("alloc u32");
    backend
        .copy_to_device(&[100, 1, 2, 200, 3, 4], &mut dst_buf)
        .expect("upload u32 dst");
    let shared_dst = dst_buf.clone();
    backend
        .copy_into_strided_storage(
            src_u32.storage(),
            src_u32.layout(),
            &mut dst_buf,
            &dst_slice,
        )
        .expect("copy_into_strided_storage u32");
    let mut host_dst = [0_u32; 6];
    backend
        .copy_to_host(&dst_buf, &mut host_dst)
        .expect("download dst_buf");
    assert_eq!(host_dst, [100, 7, 8, 200, 9, 10]);
    let mut host_shared = [0_u32; 6];
    backend
        .copy_to_host(&shared_dst, &mut host_shared)
        .expect("download shared_dst");
    assert_eq!(host_shared, [100, 1, 2, 200, 3, 4]);
}

#[test]
fn cpu_embedding_scatter_add_unchecked_parity_and_quest_into_default() {
    let backend = MoiraiBackend::new();
    let grad_out = Tensor::from_slice_on(
        [4, 2],
        &[1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        &backend,
    )
    .expect("grad_out");
    let indices = Tensor::from_slice_on([4], &[2_u32, 0, 2, 1], &backend).expect("indices");

    let checked = embedding_backward_on_device(&grad_out, &indices, 4, Some(1), &backend)
        .expect("checked scatter_add");
    let unchecked =
        embedding_backward_on_device_unchecked(&grad_out, &indices, 4, Some(1), &backend)
            .expect("unchecked scatter_add");
    assert_eq!(checked.as_slice(), unchecked.as_slice());
    assert_eq!(
        unchecked.as_slice(),
        &[3.0, 4.0, 0.0, 0.0, 6.0, 8.0, 0.0, 0.0]
    );

    // Unchecked storage safely ignores an out-of-range index without panicking.
    let oob_indices = Tensor::from_slice_on([2], &[1_u32, 99], &backend).expect("oob indices");
    let go_2 = Tensor::from_slice_on([2, 2], &[1.5_f32, 2.5, 9.0, 9.0], &backend).expect("go_2");
    let oob_res = backend
        .embedding_scatter_add_unchecked_storage(
            3,
            2,
            oob_indices.storage(),
            2,
            go_2.storage(),
            None,
        )
        .expect("unchecked oob ignores invalid row");
    assert_eq!(oob_res.as_slice(), &[0.0, 0.0, 1.5, 2.5, 0.0, 0.0]);

    // Default `try_quest_select_blocks_into_storage` returns None on CPU.
    let q = backend.allocate_zeroed::<f32>(4).expect("q");
    let k_min = backend.allocate_zeroed::<f32>(4).expect("k_min");
    let k_max = backend.allocate_zeroed::<f32>(4).expect("k_max");
    let mut out_idx = backend.allocate_zeroed::<u32>(1).expect("out_idx");
    let params = QuestSelectParams {
        batch: 1,
        n_q: 1,
        n_kv: 1,
        d_head: 4,
        num_blocks: 1,
        top_k_blocks: 1,
        num_sink_blocks: 0,
        num_recent_blocks: 1,
        per_kv_head: true,
    };
    assert!(backend
        .try_quest_select_blocks_into_storage(&q, &k_min, &k_max, &mut out_idx, params)
        .is_none());
}
