use super::super::{log_length_attention_scale, GroupedQueryAttention, KvCache, KV_BLOCK_SIZE};
use crate::attention::sparse::{KvCachePolicy, SinkRopeMode};
use crate::positional::RotaryEmbedding;
use coeus_autograd::Var;
use coeus_core::MoiraiBackend;
use coeus_tensor::Tensor;

    #[test]
    fn log_length_attention_scale_bounds() {
        assert!((log_length_attention_scale(100, 4096, 0.1) - 1.0).abs() < 1e-12);
        assert!((log_length_attention_scale(4096, 4096, 0.1) - 1.0).abs() < 1e-12);
        assert!((log_length_attention_scale(8192, 4096, 0.0) - 1.0).abs() < 1e-12);
        assert!((log_length_attention_scale(8192, 4096, -0.5) - 1.0).abs() < 1e-12);
        assert!((log_length_attention_scale(8192, 0, 0.1) - 1.0).abs() < 1e-12);
        assert!((log_length_attention_scale(8192, 4096, f64::NAN) - 1.0).abs() < 1e-12);

        let s_2x = log_length_attention_scale(8192, 4096, 0.1);
        let exp_2x = 1.0 + 0.1 * 2.0_f64.ln();
        assert!((s_2x - exp_2x).abs() < 1e-12);

        let s_1m = log_length_attention_scale(1_048_576, 4096, 0.1);
        assert!(s_1m.is_finite() && s_1m > s_2x);
    }

    #[test]
    fn shared_kv_readonly_prefill_and_decode_parity() {
        let backend = MoiraiBackend;
        let d_model = 16;
        let n_heads = 4;
        let n_kv_heads = 2;
        let d_head = 4;
        let seq_len = 6;
        let rope = RotaryEmbedding::<f32, MoiraiBackend>::new(64, d_head, 10_000.0).unwrap();
        let gqa = GroupedQueryAttention::<f32, MoiraiBackend>::new(
            d_model, n_heads, n_kv_heads, d_head, false, true, 1e-6, 42,
        )
        .unwrap();

        let x_vals: Vec<f32> = (0..seq_len * d_model)
            .map(|i| ((i as f32) * 0.17).sin() * 0.5)
            .collect();
        let x = Var::new(
            Tensor::from_slice_on([1, seq_len, d_model], &x_vals, &backend).unwrap(),
            false,
        )
        .unwrap();

        let mut cache = KvCache::<f32, MoiraiBackend>::new();
        assert!(cache.snapshot_kv().unwrap().is_none());

        // Loop 0 populates KV cache for all prefill tokens.
        let out_loop0 = gqa
            .forward_with_rope_and_cache(&x, &rope, 0, Some(&mut cache))
            .unwrap();
        assert_eq!(cache.total_seen(), seq_len);
        assert_eq!(cache.seq_len(), seq_len);

        // Loops 1..3 read-only Shared-KV attend on the exact same cache without mutating it.
        let out0_vec = out_loop0.tensor.to_vec().unwrap();
        for _loop_idx in 1..4 {
            let out_ro = gqa
                .forward_with_rope_shared_kv(&x, &rope, 0, None, &cache, 1.0)
                .unwrap();
            assert_eq!(cache.total_seen(), seq_len);
            assert_eq!(cache.seq_len(), seq_len);
            let ro_vec = out_ro.tensor.to_vec().unwrap();
            let max_diff = out0_vec
                .iter()
                .zip(ro_vec.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(max_diff < 1e-5, "prefill shared-KV max_diff={max_diff}");
        }

        // Explicit subset positions (MoD top-cap style): indices [1, 3, 5] must match full rows.
        let subset_idx = [1_usize, 3, 5];
        let mut sub_vals = Vec::with_capacity(subset_idx.len() * d_model);
        for &idx in &subset_idx {
            sub_vals.extend_from_slice(&x_vals[idx * d_model..(idx + 1) * d_model]);
        }
        let x_sub = Var::new(
            Tensor::from_slice_on([1, subset_idx.len(), d_model], &sub_vals, &backend).unwrap(),
            false,
        )
        .unwrap();
        let out_sub = gqa
            .forward_with_rope_shared_kv(&x_sub, &rope, 0, Some(&subset_idx), &cache, 1.0)
            .unwrap();
        assert_eq!(cache.total_seen(), seq_len);
        let sub_vec = out_sub.tensor.to_vec().unwrap();
        for (row, &orig_idx) in subset_idx.iter().enumerate() {
            for col in 0..d_model {
                let diff =
                    (sub_vec[row * d_model + col] - out0_vec[orig_idx * d_model + col]).abs();
                assert!(diff < 1e-5, "subset pos {orig_idx} col {col} diff={diff}");
            }
        }

        // Decode step (seq == 1): loop 0 appends, loops 1..3 read-only attend.
        let d_vals: Vec<f32> = (0..d_model)
            .map(|i| ((i as f32) * 0.23).cos() * 0.4)
            .collect();
        let xd = Var::new(
            Tensor::from_slice_on([1, 1, d_model], &d_vals, &backend).unwrap(),
            false,
        )
        .unwrap();
        let dec0 = gqa
            .forward_with_rope_and_cache(&xd, &rope, seq_len, Some(&mut cache))
            .unwrap();
        assert_eq!(cache.total_seen(), seq_len + 1);
        let dec0_vec = dec0.tensor.to_vec().unwrap();
        for _ in 1..4 {
            let dec_ro = gqa
                .forward_with_rope_shared_kv(&xd, &rope, seq_len, None, &cache, 1.0)
                .unwrap();
            assert_eq!(cache.total_seen(), seq_len + 1);
            let dro_vec = dec_ro.tensor.to_vec().unwrap();
            let max_diff = dec0_vec
                .iter()
                .zip(dro_vec.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(max_diff < 1e-5, "decode shared-KV max_diff={max_diff}");
        }

        // Verify attn_scale_multiplier != 1.0 changes scores identically on both regular and shared-KV paths.
        let mut cache_s = KvCache::<f32, MoiraiBackend>::new();
        let out_scaled = gqa
            .forward_with_rope_cache_mask_and_scale_dispatched(
                &x,
                &rope,
                0,
                Some(&mut cache_s),
                None,
                1.5,
            )
            .unwrap();
        let out_ro_scaled = gqa
            .forward_with_rope_shared_kv(&x, &rope, 0, None, &cache_s, 1.5)
            .unwrap();
        let s_vec = out_scaled.tensor.to_vec().unwrap();
        let rs_vec = out_ro_scaled.tensor.to_vec().unwrap();
        let scaled_parity = s_vec
            .iter()
            .zip(rs_vec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            scaled_parity < 1e-5,
            "scaled shared-KV max_diff={scaled_parity}"
        );
        let scale_delta = out0_vec
            .iter()
            .zip(s_vec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            scale_delta > 1e-4,
            "expected attn_scale_multiplier=1.5 to change output"
        );

        // Verify BlockSparse snapshot_kv concatenates retained blocks + tail, and empty zero-window SWA returns None.
        let empty_swa = KvCache::<f32, MoiraiBackend>::with_policy(KvCachePolicy::SlidingWindow {
            window_size: 0,
            num_sink_tokens: 0,
            rope_mode: SinkRopeMode::Absolute,
        });
        assert!(empty_swa.snapshot_kv().unwrap().is_none());

        let mut sparse_cache =
            KvCache::<f32, MoiraiBackend>::with_policy(KvCachePolicy::BlockSparse {
                top_k_blocks: 1,
                num_sink_blocks: 0,
                num_recent_blocks: 1,
            });
        let sp_out = gqa
            .forward_with_rope_and_cache(&x, &rope, 0, Some(&mut sparse_cache))
            .unwrap();
        let sp_ro = gqa
            .forward_with_rope_shared_kv(&x, &rope, 0, None, &sparse_cache, 1.0)
            .unwrap();
        let sp_diff = sp_out
            .tensor
            .to_vec()
            .unwrap()
            .iter()
            .zip(sp_ro.tensor.to_vec().unwrap().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(sp_diff < 1e-5, "BlockSparse shared-KV max_diff={sp_diff}");
    }

    #[test]
    fn shared_kv_fused_decode_matches_materialized_across_policies() {
        let backend = MoiraiBackend;
        let d_model = 16;
        let n_heads = 4;
        let n_kv_heads = 2;
        let d_head = 4;
        let gqa = GroupedQueryAttention::<f32, MoiraiBackend>::new(
            d_model, n_heads, n_kv_heads, d_head, false, true, 1e-5, 77,
        )
        .unwrap();
        let rope = RotaryEmbedding::<f32, MoiraiBackend>::new(256, d_head, 10_000.0).unwrap();

        // Single-tier, exact boundary (`tail_k: None`), two-tier (`seq > KV_BLOCK_SIZE`),
        // rolling-tail SWA (`window_size < KV_BLOCK_SIZE`), zero-window SWA with sinks,
        // BlockSparse with non-unit scale, and batch > 1.
        let policies = [
            ("full_short", 1usize, KvCachePolicy::Full, 12usize, 1.0_f64),
            (
                "full_exact_block",
                1usize,
                KvCachePolicy::Full,
                KV_BLOCK_SIZE,
                1.0_f64,
            ),
            (
                "full_two_tier",
                1usize,
                KvCachePolicy::Full,
                KV_BLOCK_SIZE + 5,
                1.0_f64,
            ),
            (
                "full_batch2",
                2usize,
                KvCachePolicy::Full,
                KV_BLOCK_SIZE + 3,
                1.1_f64,
            ),
            (
                "swa_absolute",
                1usize,
                KvCachePolicy::SlidingWindow {
                    window_size: 20,
                    num_sink_tokens: 4,
                    rope_mode: SinkRopeMode::Absolute,
                },
                KV_BLOCK_SIZE + 9,
                1.25_f64,
            ),
            (
                "swa_rolling_tail",
                1usize,
                KvCachePolicy::SlidingWindow {
                    window_size: 8,
                    num_sink_tokens: 4,
                    rope_mode: SinkRopeMode::Absolute,
                },
                KV_BLOCK_SIZE + 7,
                1.0_f64,
            ),
            (
                "swa_zero_window_sinks",
                1usize,
                KvCachePolicy::SlidingWindow {
                    window_size: 0,
                    num_sink_tokens: 4,
                    rope_mode: SinkRopeMode::Absolute,
                },
                10usize,
                1.0_f64,
            ),
            (
                "block_sparse_scaled",
                1usize,
                KvCachePolicy::BlockSparse {
                    top_k_blocks: 2,
                    num_sink_blocks: 0,
                    num_recent_blocks: 1,
                },
                KV_BLOCK_SIZE + 7,
                1.5_f64,
            ),
        ];

        for (label, batch, policy, prefill_len, scale_mult) in policies {
            let p_vals: Vec<f32> = (0..batch * prefill_len * d_model)
                .map(|i| ((i as f32) * 0.13).sin() * 0.35)
                .collect();
            let xp = Var::new(
                Tensor::from_slice_on([batch, prefill_len, d_model], &p_vals, &backend).unwrap(),
                false,
            )
            .unwrap();
            let mut cache = KvCache::<f32, MoiraiBackend>::with_policy(policy);
            let _ = gqa
                .forward_with_rope_cache_mask_and_scale_dispatched(
                    &xp,
                    &rope,
                    0,
                    Some(&mut cache),
                    None,
                    scale_mult,
                )
                .unwrap();

            let d_vals: Vec<f32> = (0..batch * d_model)
                .map(|i| ((i as f32) * 0.29).cos() * 0.4)
                .collect();
            let xd = Var::new(
                Tensor::from_slice_on([batch, 1, d_model], &d_vals, &backend).unwrap(),
                false,
            )
            .unwrap();

            // Check both loop>0 invariant (`prefill_len - 1`, where `offset + 1 == total_seen`)
            // and next-token decode offset (`prefill_len`).
            for q_pos in [prefill_len - 1, prefill_len] {
                let ref_out = gqa
                    .forward_with_rope_shared_kv(&xd, &rope, q_pos, None, &cache, scale_mult)
                    .unwrap()
                    .tensor
                    .to_vec()
                    .unwrap();
                let fused_out = {
                    let _ng = coeus_autograd::no_grad_guard();
                    gqa.forward_with_rope_shared_kv(&xd, &rope, q_pos, None, &cache, scale_mult)
                        .unwrap()
                        .tensor
                        .to_vec()
                        .unwrap()
                };
                let max_diff = ref_out
                    .iter()
                    .zip(fused_out.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_diff < 1e-4,
                    "{label} (q_pos={q_pos}): fused shared-KV decode max_diff={max_diff}"
                );
            }
            assert_eq!(cache.total_seen(), prefill_len);
        }
    }
