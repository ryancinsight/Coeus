use super::super::dispatch::slice_window_kv_dim1;
use super::super::kernels::{
    unmasked_single_tier_attention_windowed, unmasked_two_tier_attention,
};
use super::super::kv_cache::ops::concat_dim2;
use super::super::{GroupedQueryAttention, KvCache, KV_BLOCK_SIZE};
use crate::attention::sparse::{select_top_k_blocks, KvCachePolicy, SinkRopeMode};
use crate::positional::RotaryEmbedding;
use coeus_autograd::Var;
use coeus_core::MoiraiBackend;
use coeus_tensor::Tensor;

    #[test]
    fn sliding_window_sink_bounds_memory_and_supports_absolute_and_cache_relative_rope() {
        let _guard = coeus_autograd::no_grad_guard();
        let backend = MoiraiBackend;
        let d_model = 16usize;
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let d_head = 4usize;
        let max_len = 24usize;
        let gqa = GroupedQueryAttention::<f32, MoiraiBackend>::new(
            d_model, n_heads, n_kv_heads, d_head, false, true, 1e-6, 303,
        )
        .unwrap();
        let rope = RotaryEmbedding::<f32, MoiraiBackend>::new(max_len, d_head, 10_000.0).unwrap();

        // 1. Absolute SWA + sink: exact parity within window, bounded past window, total_seen monotonic.
        let mut swa_abs = KvCache::with_policy(KvCachePolicy::SlidingWindow {
            window_size: 8,
            num_sink_tokens: 2,
            rope_mode: SinkRopeMode::Absolute,
        });
        let mut full = KvCache::new();
        for t in 0..max_len {
            let data: Vec<f32> = (0..d_model)
                .map(|i| (((t * 17 + i * 7) % 41) as f32 - 20.0) * 0.05)
                .collect();
            let xt = Var::new(
                Tensor::from_slice_on([1, 1, d_model], &data, &backend).unwrap(),
                false,
            )
            .unwrap();
            let y_swa = gqa
                .forward_with_rope_and_cache(&xt, &rope, t, Some(&mut swa_abs))
                .unwrap();
            let y_full = gqa
                .forward_with_rope_and_cache(&xt, &rope, t, Some(&mut full))
                .unwrap();
            assert_eq!(swa_abs.total_seen(), t + 1);
            assert!(
                swa_abs.seq_len() <= 2 + 8,
                "expected bounded memory <= 10 at t={t}, got {}",
                swa_abs.seq_len()
            );
            if t < 10 {
                for (&a, &b) in y_swa
                    .tensor
                    .as_slice()
                    .iter()
                    .zip(y_full.tensor.as_slice().iter())
                {
                    assert!((a - b).abs() < 1e-5, "t={t}: got={a} want={b}");
                }
            }
        }
        assert_eq!(swa_abs.total_seen(), max_len);
        assert_eq!(swa_abs.seq_len(), 10);

        // 2. CacheRelative (StreamingLLM): runs strictly PAST rope.max_len with finite output!
        let mut swa_rel = KvCache::with_policy(KvCachePolicy::SlidingWindow {
            window_size: 8,
            num_sink_tokens: 2,
            rope_mode: SinkRopeMode::CacheRelative,
        });
        for t in 0..(max_len + 16) {
            let data: Vec<f32> = (0..d_model)
                .map(|i| (((t * 19 + i * 5) % 37) as f32 - 18.0) * 0.05)
                .collect();
            let xt = Var::new(
                Tensor::from_slice_on([1, 1, d_model], &data, &backend).unwrap(),
                false,
            )
            .unwrap();
            let y_rel = gqa
                .forward_with_rope_and_cache(&xt, &rope, t, Some(&mut swa_rel))
                .unwrap();
            assert_eq!(swa_rel.total_seen(), t + 1);
            assert!(swa_rel.seq_len() <= 10);
            assert!(y_rel.tensor.as_slice().iter().all(|v| v.is_finite()));
        }
        assert_eq!(swa_rel.total_seen(), max_len + 16);
    }

    #[test]
    fn quest_block_sparse_retrieves_planted_needle_block_with_exact_upper_bound() {
        let _guard = coeus_autograd::no_grad_guard();
        let backend = MoiraiBackend;
        let d_model = 16usize;
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let n_rep = n_heads / n_kv_heads;
        let d_head = 4usize;
        let num_blocks = 5usize; // 5 * 64 = 320 sealed tokens
        let total = num_blocks * KV_BLOCK_SIZE;
        let needle_block = 2usize;
        let needle_pos = needle_block * KV_BLOCK_SIZE + 17;

        let mut cache = KvCache::with_policy(KvCachePolicy::BlockSparse {
            top_k_blocks: 1,
            num_sink_blocks: 1,
            num_recent_blocks: 1,
        });

        let mut k_data = vec![0.0_f32; n_kv_heads * total * d_head];
        for h in 0..n_kv_heads {
            for t in 0..total {
                for d in 0..d_head {
                    let base = (h * total + t) * d_head + d;
                    k_data[base] = (((t * 13 + d * 7 + h * 3) % 19) as f32 - 9.0) * 0.02;
                }
            }
            // Plant a strong needle key inside middle block #2.
            let n_base = (h * total + needle_pos) * d_head;
            k_data[n_base] = 10.0;
            k_data[n_base + 1] = -8.0;
            k_data[n_base + 2] = 6.0;
            k_data[n_base + 3] = 4.0;
        }
        let k_all =
            Tensor::from_slice_on([1, n_kv_heads, total, d_head], &k_data, &backend).unwrap();
        let v_all = Tensor::zeros_on([1, n_kv_heads, total, d_head], &backend).unwrap();
        cache.append_into_tiers(&k_all, &v_all).unwrap();
        assert_eq!(cache.num_sealed_blocks(), num_blocks);
        assert_eq!(cache.total_seen(), total);

        // Query aligned with the planted needle key.
        let mut q_data = Vec::with_capacity(n_kv_heads * n_rep * d_head);
        for _ in 0..n_kv_heads * n_rep {
            q_data.extend_from_slice(&[10.0_f32, -8.0, 6.0, 4.0]);
        }
        let q_group =
            Tensor::from_slice_on([n_kv_heads, n_rep, d_head], &q_data, &backend).unwrap();
        let (selected, scores) = cache
            .select_sparse_blocks(&q_group, 1, n_kv_heads, n_rep, d_head, &backend)
            .unwrap();

        // Sink (0), needle (2), and recent (4) must be selected.
        assert_eq!(selected, vec![0, needle_block, 4]);

        // Verify Quest upper bound >= true dot product for every key in every block.
        let needle_q = [10.0_f64, -8.0, 6.0, 4.0];
        for (blk_idx, blk) in cache.blocks.iter().enumerate() {
            let summary = blk.summary.as_ref().unwrap();
            let lo = summary.k_min.as_slice();
            let hi = summary.k_max.as_slice();
            let k_slice = blk.k.as_slice();
            let mut sum_ub = 0.0_f64;
            for h in 0..n_kv_heads {
                let lo_h: Vec<f64> = lo[h * d_head..(h + 1) * d_head]
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect();
                let hi_h: Vec<f64> = hi[h * d_head..(h + 1) * d_head]
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect();
                let ub = crate::attention::sparse::quest_upper_bound_dot(&needle_q, &lo_h, &hi_h);
                sum_ub += ub;
                for t in 0..KV_BLOCK_SIZE {
                    let off = (h * KV_BLOCK_SIZE + t) * d_head;
                    let true_dot: f64 = needle_q
                        .iter()
                        .zip(&k_slice[off..off + d_head])
                        .map(|(&qd, &kd)| qd * f64::from(kd))
                        .sum();
                    assert!(
                        ub + 1e-6 >= true_dot,
                        "blk={blk_idx} h={h} t={t}: Quest UB {ub} < true dot {true_dot}"
                    );
                }
            }
            assert!((scores[blk_idx] - sum_ub).abs() < 1e-6);
        }

        // Verify end-to-end GQA single-token decode under BlockSparse runs cleanly.
        let gqa = GroupedQueryAttention::<f32, MoiraiBackend>::new(
            d_model, n_heads, n_kv_heads, d_head, false, true, 1e-6, 404,
        )
        .unwrap();
        let rope = RotaryEmbedding::<f32, MoiraiBackend>::new(total + 8, d_head, 10_000.0).unwrap();
        let x_next = Var::new(
            Tensor::from_slice_on([1, 1, d_model], &[0.1_f32; 16], &backend).unwrap(),
            false,
        )
        .unwrap();
        let y = gqa
            .forward_with_rope_and_cache(&x_next, &rope, total, Some(&mut cache))
            .unwrap();
        assert_eq!(y.tensor.shape(), &[1, 1, d_model]);
        assert!(y.tensor.as_slice().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn sliding_window_lt_block_size_stays_bounded_past_kv_block_size_64() {
        let _guard = coeus_autograd::no_grad_guard();
        let backend = MoiraiBackend;
        let d_model = 16usize;
        let gqa = GroupedQueryAttention::<f32, MoiraiBackend>::new(
            d_model, 4, 2, 4, false, true, 1e-6, 7,
        )
        .unwrap();
        let rope = RotaryEmbedding::<f32, MoiraiBackend>::new(200, 4, 10_000.0).unwrap();
        let mut cache = KvCache::with_policy(KvCachePolicy::SlidingWindow {
            window_size: 8,
            num_sink_tokens: 2,
            rope_mode: SinkRopeMode::Absolute,
        });
        for t in 0..160usize {
            let data: Vec<f32> = (0..d_model).map(|i| ((t + i) % 13) as f32 * 0.05).collect();
            let xt = Var::new(
                Tensor::from_slice_on([1, 1, d_model], &data, &backend).unwrap(),
                false,
            )
            .unwrap();
            let _ = gqa
                .forward_with_rope_and_cache(&xt, &rope, t, Some(&mut cache))
                .unwrap();
            assert_eq!(cache.num_sealed_blocks(), 0);
            assert!(
                cache.seq_len() <= 10,
                "t={t}: window_size<64 spiked seq_len() to {}",
                cache.seq_len()
            );
            assert_eq!(cache.total_seen(), t + 1);
        }
    }

    #[test]
    fn sliding_window_prefill_gt_window_preserves_exact_causality_both_rope_modes() {
        let _guard = coeus_autograd::no_grad_guard();
        let backend = MoiraiBackend;
        let d_model = 16usize;
        let seq = 20usize; // strictly > sink (2) + window (6) = 8
        let gqa = GroupedQueryAttention::<f32, MoiraiBackend>::new(
            d_model, 4, 2, 4, false, true, 1e-6, 9,
        )
        .unwrap();
        let rope = RotaryEmbedding::<f32, MoiraiBackend>::new(64, 4, 10_000.0).unwrap();

        let base_data: Vec<f32> = (0..seq * d_model)
            .map(|i| (((i * 19 + 3) % 43) as f32 - 21.0) * 0.04)
            .collect();
        let mut future_mut = base_data.clone();
        // Perturb future token t=12..20 dramatically.
        for v in &mut future_mut[12 * d_model..] {
            *v += 5.0;
        }
        let x_base = Var::new(
            Tensor::from_slice_on([1, seq, d_model], &base_data, &backend).unwrap(),
            false,
        )
        .unwrap();
        let x_mut = Var::new(
            Tensor::from_slice_on([1, seq, d_model], &future_mut, &backend).unwrap(),
            false,
        )
        .unwrap();
        let y_ref = gqa
            .forward_with_rope_and_cache(&x_base, &rope, 0, None)
            .unwrap();

        for mode in [SinkRopeMode::Absolute, SinkRopeMode::CacheRelative] {
            let mut c_base = KvCache::with_policy(KvCachePolicy::SlidingWindow {
                window_size: 6,
                num_sink_tokens: 2,
                rope_mode: mode,
            });
            let mut c_mut = KvCache::with_policy(KvCachePolicy::SlidingWindow {
                window_size: 6,
                num_sink_tokens: 2,
                rope_mode: mode,
            });
            let y_base = gqa
                .forward_with_rope_and_cache(&x_base, &rope, 0, Some(&mut c_base))
                .unwrap();
            let y_mut = gqa
                .forward_with_rope_and_cache(&x_mut, &rope, 0, Some(&mut c_mut))
                .unwrap();

            // After prefill, cache MUST be bounded to sink + window = 8.
            assert_eq!(c_base.seq_len(), 8);
            assert_eq!(c_base.total_seen(), seq);

            // Output matches full un-evicted causal prefill EXACTLY on all tokens 0..seq.
            for (i, (&a, &b)) in y_base
                .tensor
                .as_slice()
                .iter()
                .zip(y_ref.tensor.as_slice().iter())
                .enumerate()
            {
                assert!(
                    (a - b).abs() < 1e-4,
                    "mode={mode:?} idx={i}: prefill {a} != ref {b}"
                );
            }
            // Modifying tokens >= 12 must NOT affect outputs at tokens 0..12.
            for (i, (&a, &b)) in y_base.tensor.as_slice()[..12 * d_model]
                .iter()
                .zip(y_mut.tensor.as_slice()[..12 * d_model].iter())
                .enumerate()
            {
                assert!(
                    (a - b).abs() < 1e-5,
                    "mode={mode:?} causality leak at {i}: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn quest_block_sparse_edge_cases_and_disagreeing_gqa_replicas() {
        let backend = MoiraiBackend;
        // 1. top_k_blocks == 0 pins only sink + recent blocks.
        let sel0 = select_top_k_blocks(&[1.0, 99.0, 50.0, 2.0, 3.0], 5, 0, 1, 1);
        assert_eq!(sel0, vec![0, 4]);
        // 2. num_blocks <= sink + top_k + recent selects all blocks.
        let sel_all = select_top_k_blocks(&[1.0, 2.0, 3.0], 3, 2, 1, 1);
        assert_eq!(sel_all, vec![0, 1, 2]);

        // 3. batch = 2, disagreeing query head replicas (n_rep = 2): max across replicas
        // picks the block favored by replica 1 even when replica 0 prefers a different block.
        let batch = 2usize;
        let n_kv = 1usize;
        let n_rep = 2usize;
        let d_head = 2usize;
        let mut cache = KvCache::with_policy(KvCachePolicy::BlockSparse {
            top_k_blocks: 1,
            num_sink_blocks: 0,
            num_recent_blocks: 0,
        });
        // Block 0: keys along +e0; Block 1: keys along +e1 (magnitude 10).
        let mut k0 = vec![0.0_f32; batch * n_kv * KV_BLOCK_SIZE * d_head];
        let mut k1 = vec![0.0_f32; batch * n_kv * KV_BLOCK_SIZE * d_head];
        for b in 0..batch {
            for t in 0..KV_BLOCK_SIZE {
                k0[(b * KV_BLOCK_SIZE + t) * d_head] = 1.0;
                k1[(b * KV_BLOCK_SIZE + t) * d_head + 1] = 10.0;
            }
        }
        let v_zero = Tensor::zeros_on([batch, n_kv, KV_BLOCK_SIZE, d_head], &backend).unwrap();
        cache
            .append_into_tiers(
                &Tensor::from_slice_on([batch, n_kv, KV_BLOCK_SIZE, d_head], &k0, &backend)
                    .unwrap(),
                &v_zero,
            )
            .unwrap();
        cache
            .append_into_tiers(
                &Tensor::from_slice_on([batch, n_kv, KV_BLOCK_SIZE, d_head], &k1, &backend)
                    .unwrap(),
                &v_zero,
            )
            .unwrap();
        // Replica 0 wants +e0 (score 2 on block 0, 0 on block 1);
        // Replica 1 wants +e1 (score 0 on block 0, 100 on block 1).
        let q_data = [
            2.0_f32, 0.0, 0.0, 10.0, // batch 0
            2.0, 0.0, 0.0, 10.0, // batch 1
        ];
        let q = Tensor::from_slice_on([batch * n_kv, n_rep, d_head], &q_data, &backend).unwrap();
        let (sel, scores) = cache
            .select_sparse_blocks(&q, batch, n_kv, n_rep, d_head, &backend)
            .unwrap();
        assert_eq!(sel, vec![1]);
        assert!(scores[1] > scores[0]);
    }

    #[test]
    fn swa_absolute_committed_plus_tail_matches_materialize_and_cache_relative_stays_none() {
        let backend = MoiraiBackend::new();
        let batch = 2usize;
        let n_kv = 2usize;
        let d_head = 4usize;

        for &(window_size, num_sink_tokens, total_len) in &[
            (128usize, 4usize, 200usize),
            (24, 4, 40),
            (64, 0, 129),
            (0, 4, 12),
        ] {
            let mut cache =
                KvCache::<f32, MoiraiBackend>::with_policy(KvCachePolicy::SlidingWindow {
                    window_size,
                    num_sink_tokens,
                    rope_mode: SinkRopeMode::Absolute,
                });
            let k_data: Vec<f32> = (0..(batch * n_kv * total_len * d_head))
                .map(|i| ((i as f32) * 0.03).sin())
                .collect();
            let v_data: Vec<f32> = (0..(batch * n_kv * total_len * d_head))
                .map(|i| ((i as f32) * 0.05).cos())
                .collect();
            let k_t =
                Tensor::from_slice_on([batch, n_kv, total_len, d_head], &k_data, &backend).unwrap();
            let v_t =
                Tensor::from_slice_on([batch, n_kv, total_len, d_head], &v_data, &backend).unwrap();
            cache.append_into_tiers(&k_t, &v_t).unwrap();

            let k_len = cache.k.as_ref().map_or(0, |t| t.shape()[2]);
            let tail_len = cache.tail_len;
            assert_eq!(
                k_len + tail_len,
                cache.seq_len(),
                "w={window_size}, s={num_sink_tokens}, t={total_len}"
            );

            let (mat_k, mat_v) = cache.materialize().unwrap();
            let active_tail = cache.active_tail_tensors();
            let (raw_k, raw_v) = match (
                &cache.k,
                &cache.v,
                active_tail.as_ref().map(|(tk, _)| tk),
                active_tail.as_ref().map(|(_, tv)| tv),
            ) {
                (Some(hk), Some(hv), Some(tk), Some(tv)) => {
                    (concat_dim2(hk, tk).unwrap(), concat_dim2(hv, tv).unwrap())
                }
                (Some(hk), Some(hv), None, None) => (hk.clone(), hv.clone()),
                (None, None, Some(tk), Some(tv)) => (tk.clone(), tv.clone()),
                _ => panic!("unexpected empty SlidingWindow tiers"),
            };
            let bh = batch * n_kv;
            let raw_len = raw_k.shape()[2];
            let (win_k, win_v) = slice_window_kv_dim1(
                &raw_k.reshape([bh, raw_len, d_head]),
                &raw_v.reshape([bh, raw_len, d_head]),
                Some(window_size),
                num_sink_tokens,
                &backend,
            )
            .unwrap();
            assert_eq!(win_k.as_slice(), mat_k.as_slice());
            assert_eq!(win_v.as_slice(), mat_v.as_slice());
        }

        // CacheRelative skips committed (k, v) maintenance completely.
        let mut rel = KvCache::<f32, MoiraiBackend>::with_policy(KvCachePolicy::SlidingWindow {
            window_size: 128,
            num_sink_tokens: 4,
            rope_mode: SinkRopeMode::CacheRelative,
        });
        let k_rel = Tensor::zeros_on([1, 1, 70, 4], &backend).unwrap();
        rel.append_into_tiers(&k_rel, &k_rel).unwrap();
        assert!(rel.k.is_none());
        assert!(rel.v.is_none());
        assert_eq!(rel.seq_len(), 70);
    }

    #[test]
    fn append_into_tiers_rejects_empty_swa_and_is_atomic_on_error() {
        let backend = MoiraiBackend::new();
        let mut empty_swa =
            KvCache::<f32, MoiraiBackend>::with_policy(KvCachePolicy::SlidingWindow {
                window_size: 0,
                num_sink_tokens: 0,
                rope_mode: SinkRopeMode::Absolute,
            });
        let t1 = Tensor::zeros_on([1, 1, 2, 4], &backend).unwrap();
        assert!(empty_swa.append_into_tiers(&t1, &t1).is_err());
        assert_eq!(empty_swa.total_seen(), 0);
        assert_eq!(empty_swa.seq_len(), 0);

        let mut cache = KvCache::<f32, MoiraiBackend>::new();
        cache.append_into_tiers(&t1, &t1).unwrap();
        assert_eq!(cache.total_seen(), 2);
        let bad = Tensor::zeros_on([1, 2, 3, 4], &backend).unwrap();
        assert!(cache.append_into_tiers(&bad, &bad).is_err());
        assert_eq!(cache.total_seen(), 2);
        assert_eq!(cache.seq_len(), 2);

        // Corrupted committed length is rejected before mutation.
        let mut sparse = KvCache::<f32, MoiraiBackend>::with_policy(KvCachePolicy::BlockSparse {
            top_k_blocks: 1,
            num_sink_blocks: 1,
            num_recent_blocks: 1,
        });
        let blk = Tensor::zeros_on([1, 1, KV_BLOCK_SIZE, 4], &backend).unwrap();
        sparse.append_into_tiers(&blk, &blk).unwrap();
        sparse.summary_k_min = Some(Tensor::zeros_on([1, 1, 2, 4], &backend).unwrap());
        assert!(sparse.append_into_tiers(&t1, &t1).is_err());
        assert_eq!(sparse.total_seen(), KV_BLOCK_SIZE);
    }

    #[test]
    fn windowed_zero_visible_returns_zeros() {
        let backend = MoiraiBackend::new();
        let q = Tensor::from_slice_on([1, 2, 4], &[1.0_f32; 8], &backend).unwrap();
        let k1 = Tensor::from_slice_on([1, 4, 4], &[2.0_f32; 16], &backend).unwrap();
        let v1 = Tensor::from_slice_on([1, 4, 4], &[3.0_f32; 16], &backend).unwrap();
        let scale_t = Tensor::full_on([1], 0.5_f32, &backend).unwrap();
        let dims = [1, 2, 1, 4];

        let out1 = unmasked_single_tier_attention_windowed(
            &q,
            &k1,
            &v1,
            4,
            &scale_t,
            0.5_f32,
            dims,
            Some(0),
            0,
            &backend,
        )
        .unwrap();
        assert_eq!(out1.as_slice(), &[0.0_f32; 8]);

        let out2 = unmasked_two_tier_attention(
            &q,
            &k1,
            &v1,
            &k1,
            &v1,
            4,
            &scale_t,
            0.5_f32,
            dims,
            Some(0),
            0,
            &backend,
        )
        .unwrap();
        assert_eq!(out2.as_slice(), &[0.0_f32; 8]);
    }

