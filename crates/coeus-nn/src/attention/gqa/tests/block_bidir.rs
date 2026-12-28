use super::super::dispatch::{
    block_bidir_end_pos, build_block_bidirectional_mask_var, build_head_tiered_causal_mask_var,
};
use super::super::kv_cache::KvCache;
use super::super::layer::GroupedQueryAttention;
use crate::positional::RotaryEmbedding;
use coeus_autograd::{sum_axis, Var};
use coeus_core::MoiraiBackend;
use coeus_tensor::Tensor;

#[test]
fn block_bidir_mask_allows_intra_block_and_blocks_future_blocks() {
    let backend = MoiraiBackend;
    // prefix=2 (causal: 0,1), block_size=3 (blocks: [2,3,4], [5,6,7]).
    assert_eq!(block_bidir_end_pos(0, Some((2, 3))), 1);
    assert_eq!(block_bidir_end_pos(1, Some((2, 3))), 2);
    assert_eq!(block_bidir_end_pos(2, Some((2, 3))), 5);
    assert_eq!(block_bidir_end_pos(4, Some((2, 3))), 5);
    assert_eq!(block_bidir_end_pos(5, Some((2, 3))), 8);

    let q_pos: Vec<usize> = (0..8).collect();
    let mask =
        build_block_bidirectional_mask_var::<f32, MoiraiBackend>(&q_pos, 8, 0, 0, 2, 3, &backend)
            .unwrap();
    let vals = mask.tensor.to_vec().unwrap();
    let is_open = |q: usize, k: usize| vals[q * 8 + k] == 0.0;
    assert!(is_open(0, 0) && !is_open(0, 1));
    assert!(is_open(1, 0) && is_open(1, 1) && !is_open(1, 2));
    // Intra-block bidirectional inside [2,3,4], blocked on future block [5,6,7].
    assert!(is_open(2, 4) && !is_open(2, 5));
    assert!(is_open(4, 2) && is_open(4, 4) && !is_open(4, 5));
    // Second block sees prefix + block 0 + block 1.
    assert!(is_open(5, 7) && is_open(5, 0) && is_open(5, 4));

    // Head-tiered mask matches shared=full block and routed=windowed over block end.
    let hm = build_head_tiered_causal_mask_var::<f32, MoiraiBackend>(
        4,
        2,
        8,
        &q_pos,
        0,
        0,
        1,
        3,
        1,
        Some((2, 3)),
        &backend,
    )
    .unwrap();
    let hvals = hm.tensor.to_vec().unwrap();
    // Shared kv head 0 (q heads 0,1): q=2 sees k=4 (same block) and k=0 (prefix).
    assert_eq!(hvals[2 * 8 + 4], 0.0);
    assert_eq!(hvals[2 * 8], 0.0);
    assert!(hvals[2 * 8 + 5].is_infinite());
    // Routed kv head 1 (q head 2): q=2 has end_pos=5, sink=[0..1), win=[2..5), so k=1 is masked while k=4 is open!
    let rh = 2 * 8 * 8;
    assert_eq!(hvals[rh + 2 * 8], 0.0);
    assert!(hvals[rh + 2 * 8 + 1].is_infinite());
    assert_eq!(hvals[rh + 2 * 8 + 4], 0.0);
    assert!(hvals[rh + 2 * 8 + 5].is_infinite());

    // Partial trailing block clamps `end_pos` to `max_end_pos = seq_k + evicted`.
    // prefix=2, block_size=3, seq_k=6, evicted=0 -> q=5 clamps end_pos 8 -> 6, win=[3..6).
    let partial_q: Vec<usize> = (0..6).collect();
    let pm = build_head_tiered_causal_mask_var::<f32, MoiraiBackend>(
        4,
        2,
        6,
        &partial_q,
        0,
        0,
        1,
        3,
        0,
        Some((2, 3)),
        &backend,
    )
    .unwrap();
    let pvals = pm.tensor.to_vec().unwrap();
    let prh = 2 * 6 * 6;
    assert_eq!(pvals[prh + 5 * 6 + 3], 0.0);
    assert_eq!(pvals[prh + 5 * 6 + 4], 0.0);
    assert_eq!(pvals[prh + 5 * 6 + 5], 0.0);
    assert!(pvals[prh + 5 * 6 + 2].is_infinite());

    // block_size=0 degrades safely to 1 (causal) and evicted>0 + sink_len>0 maps key positions.
    assert_eq!(block_bidir_end_pos(3, Some((2, 0))), 4);
    let em = build_head_tiered_causal_mask_var::<f32, MoiraiBackend>(
        4,
        2,
        4,
        &[10],
        1,
        7,
        1,
        2,
        1,
        Some((8, 3)),
        &backend,
    )
    .unwrap();
    let evals = em.tensor.to_vec().unwrap();
    // max_end_pos = 4 + 7 = 11, block [8..11) -> end_pos=11; sink=0, keys=[0, 8, 9, 10].
    let erh = 2 * 4;
    assert_eq!(evals[erh], 0.0); // sink key 0
    assert!(evals[erh + 1].is_infinite()); // key 8 < win_start=9
    assert_eq!(evals[erh + 2], 0.0); // key 9
    assert_eq!(evals[erh + 3], 0.0); // key 10
}

#[test]
fn gqa_block_bidir_dense_tiered_and_shared_kv_gradients_are_finite() {
    let backend = MoiraiBackend;
    let gqa = GroupedQueryAttention::<f32, MoiraiBackend>::new(16, 4, 2, 4, false, false, 1e-6, 42)
        .unwrap();
    let rope = RotaryEmbedding::<f32, MoiraiBackend>::new(16, 4, 10000.0).unwrap();
    let x_data: Vec<f32> = (0..8 * 16).map(|i| ((i as f32) * 0.13).sin()).collect();
    let x = Var::new(
        Tensor::from_slice_on([1, 8, 16], &x_data, &backend).unwrap(),
        true,
    )
    .unwrap();

    // Dense causal vs dense block-bidirectional (`prefix=2, K=3`).
    let y_causal = gqa
        .forward_with_rope_cache_mask_scale_head_weights_tier_and_block_bidir(
            &x, &rope, 0, None, None, 1.0, None, None, None,
        )
        .unwrap();
    let y_bidir = gqa
        .forward_with_rope_cache_mask_scale_head_weights_tier_and_block_bidir(
            &x,
            &rope,
            0,
            None,
            None,
            1.0,
            None,
            None,
            Some((2, 3)),
        )
        .unwrap();
    let yc = y_causal.tensor.to_vec().unwrap();
    let yb = y_bidir.tensor.to_vec().unwrap();
    // Prefix positions 0..2 match causal identically.
    for i in 0..(2 * 16) {
        assert!((yc[i] - yb[i]).abs() < 1e-5, "prefix mismatch at {i}");
    }
    // Position 2 sees future intra-block tokens 3 and 4, so output differs.
    let diff2: f32 = (0..16)
        .map(|c| (yc[2 * 16 + c] - yb[2 * 16 + c]).abs())
        .sum();
    assert!(
        diff2 > 1e-3,
        "expected intra-block bidirectional diff, got {diff2}"
    );

    // Finite backward gradient on block-bidirectional dense path.
    let loss = sum_axis(&sum_axis(&sum_axis(&y_bidir, 2).unwrap(), 1).unwrap(), 0).unwrap();
    loss.backward().unwrap();
    let gx = x.grad().unwrap().to_vec().unwrap();
    assert!(gx.iter().all(|v| v.is_finite()) && gx.iter().any(|&v| v.abs() > 1e-6));

    // Head-tiered MoH + Shared-KV read-only block-bidirectional forward & backward.
    let mut cache = KvCache::<f32, MoiraiBackend>::new();
    let x_no_grad = Var::new(x.tensor.clone(), false).unwrap();
    let _ = gqa
        .forward_with_rope_cache_mask_scale_head_weights_tier_and_block_bidir(
            &x_no_grad,
            &rope,
            0,
            Some(&mut cache),
            None,
            1.0,
            None,
            Some((1, 3, 1)),
            Some((2, 3)),
        )
        .unwrap();
    let x2 = Var::new(x.tensor.clone(), true).unwrap();
    let y_skv = gqa
        .forward_with_rope_shared_kv_batch_row_head_weights_tier_and_block_bidir(
            &x2,
            &rope,
            0,
            None,
            &cache,
            None,
            1.0,
            None,
            Some((1, 3, 1)),
            Some((2, 3)),
        )
        .unwrap();
    let ysv = y_skv.tensor.to_vec().unwrap();
    assert!(ysv.iter().all(|v| v.is_finite()));
    let loss2 = sum_axis(&sum_axis(&sum_axis(&y_skv, 2).unwrap(), 1).unwrap(), 0).unwrap();
    loss2.backward().unwrap();
    let gx2 = x2.grad().unwrap().to_vec().unwrap();
    assert!(gx2.iter().all(|v| v.is_finite()) && gx2.iter().any(|&v| v.abs() > 1e-6));
}

#[test]
fn prebuilt_masks_match_unmasked_and_ignore_mismatched_shapes() {
    use super::super::dispatch::{
        build_block_bidirectional_attention_mask, build_head_tiered_attention_mask,
    };

    let backend = MoiraiBackend;
    let gqa = GroupedQueryAttention::<f32, MoiraiBackend>::new(16, 4, 2, 4, false, false, 1e-6, 77)
        .unwrap();
    let rope = RotaryEmbedding::<f32, MoiraiBackend>::new(16, 4, 10000.0).unwrap();
    let x_data: Vec<f32> = (0..8 * 16).map(|i| ((i as f32) * 0.17).cos()).collect();
    let x = Var::new(
        Tensor::from_slice_on([1, 8, 16], &x_data, &backend).unwrap(),
        false,
    )
    .unwrap();
    let q_pos: Vec<usize> = (0..8).collect();
    let mask_3d =
        build_block_bidirectional_attention_mask::<f32, _>(&q_pos, 8, 0, 0, 2, 3, &backend)
            .unwrap();
    let mask_4d = build_head_tiered_attention_mask::<f32, _>(
        4,
        2,
        8,
        &q_pos,
        0,
        0,
        1,
        3,
        1,
        Some((2, 3)),
        &backend,
    )
    .unwrap();
    let wrong_shape = Var::new(
        Tensor::from_slice_on([1, 4, 8], &[0.0_f32; 32], &backend).unwrap(),
        false,
    )
    .unwrap();

    // 3D forward parity + mismatched shape fallback (4D passed to 3D path, wrong seq_q).
    let ref_3d = gqa
        .forward_with_rope_cache_mask_scale_head_weights_tier_and_block_bidir(
            &x,
            &rope,
            0,
            None,
            None,
            1.0,
            None,
            None,
            Some((2, 3)),
        )
        .unwrap()
        .tensor
        .to_vec()
        .unwrap();
    let pre_3d = gqa
        .forward_with_rope_cache_mask_scale_head_weights_tier_and_block_bidir(
            &x,
            &rope,
            0,
            None,
            Some(&mask_3d),
            1.0,
            None,
            None,
            Some((2, 3)),
        )
        .unwrap()
        .tensor
        .to_vec()
        .unwrap();
    let fb_3d = gqa
        .forward_with_rope_cache_mask_scale_head_weights_tier_and_block_bidir(
            &x,
            &rope,
            0,
            None,
            Some(&mask_4d),
            1.0,
            None,
            None,
            Some((2, 3)),
        )
        .unwrap()
        .tensor
        .to_vec()
        .unwrap();
    let fb_wrong = gqa
        .forward_with_rope_cache_mask_scale_head_weights_tier_and_block_bidir(
            &x,
            &rope,
            0,
            None,
            Some(&wrong_shape),
            1.0,
            None,
            None,
            Some((2, 3)),
        )
        .unwrap()
        .tensor
        .to_vec()
        .unwrap();
    assert_eq!(ref_3d, pre_3d);
    assert_eq!(ref_3d, fb_3d);
    assert_eq!(ref_3d, fb_wrong);

    // 4D head-tiered forward + shared_kv parity + mismatched 3D mask fallback.
    let mut cache = KvCache::<f32, MoiraiBackend>::new();
    let ref_4d = gqa
        .forward_with_rope_cache_mask_scale_head_weights_tier_and_block_bidir(
            &x,
            &rope,
            0,
            Some(&mut cache),
            None,
            1.0,
            None,
            Some((1, 3, 1)),
            Some((2, 3)),
        )
        .unwrap()
        .tensor
        .to_vec()
        .unwrap();
    let pre_4d = gqa
        .forward_with_rope_cache_mask_scale_head_weights_tier_and_block_bidir(
            &x,
            &rope,
            0,
            None,
            Some(&mask_4d),
            1.0,
            None,
            Some((1, 3, 1)),
            Some((2, 3)),
        )
        .unwrap()
        .tensor
        .to_vec()
        .unwrap();
    assert_eq!(ref_4d, pre_4d);

    let skv_ref_4d = gqa
        .forward_with_rope_shared_kv_batch_row_head_weights_tier_block_bidir_and_mask(
            &x,
            &rope,
            0,
            None,
            &cache,
            None,
            1.0,
            None,
            Some((1, 3, 1)),
            Some((2, 3)),
            None,
        )
        .unwrap()
        .tensor
        .to_vec()
        .unwrap();
    let skv_pre_4d = gqa
        .forward_with_rope_shared_kv_batch_row_head_weights_tier_block_bidir_and_mask(
            &x,
            &rope,
            0,
            None,
            &cache,
            None,
            1.0,
            None,
            Some((1, 3, 1)),
            Some((2, 3)),
            Some(&mask_4d),
        )
        .unwrap()
        .tensor
        .to_vec()
        .unwrap();
    let skv_fb_4d = gqa
        .forward_with_rope_shared_kv_batch_row_head_weights_tier_block_bidir_and_mask(
            &x,
            &rope,
            0,
            None,
            &cache,
            None,
            1.0,
            None,
            Some((1, 3, 1)),
            Some((2, 3)),
            Some(&mask_3d),
        )
        .unwrap()
        .tensor
        .to_vec()
        .unwrap();
    assert_eq!(skv_ref_4d, skv_pre_4d);
    assert_eq!(skv_ref_4d, skv_fb_4d);

    let skv_ref_3d = gqa
        .forward_with_rope_shared_kv_batch_row_head_weights_tier_block_bidir_and_mask(
            &x,
            &rope,
            0,
            None,
            &cache,
            None,
            1.0,
            None,
            None,
            Some((2, 3)),
            None,
        )
        .unwrap()
        .tensor
        .to_vec()
        .unwrap();
    let skv_pre_3d = gqa
        .forward_with_rope_shared_kv_batch_row_head_weights_tier_block_bidir_and_mask(
            &x,
            &rope,
            0,
            None,
            &cache,
            None,
            1.0,
            None,
            None,
            Some((2, 3)),
            Some(&mask_3d),
        )
        .unwrap()
        .tensor
        .to_vec()
        .unwrap();
    assert_eq!(skv_ref_3d, skv_pre_3d);
}
