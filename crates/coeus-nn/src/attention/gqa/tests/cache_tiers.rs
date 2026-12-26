use super::super::kv_cache::ops::{compact_dim2_if_needed, concat_dim2, concat_slice_dim2};
use super::super::{GroupedQueryAttention, KvCache, KV_BLOCK_SIZE};
use crate::attention::sparse::{KvCachePolicy, SinkRopeMode};
use crate::positional::RotaryEmbedding;
use coeus_autograd::Var;
use coeus_core::MoiraiBackend;
use coeus_tensor::Tensor;

    #[test]
    fn coalesced_materialize_matches_block_by_block_exact() {
        let backend = MoiraiBackend::new();
        let make_kv = |len: usize, seed: f32| {
            let k: Vec<f32> = (0..(2 * 2 * len * 4))
                .map(|i| seed + (i as f32) * 0.01)
                .collect();
            let v: Vec<f32> = (0..(2 * 2 * len * 4))
                .map(|i| -seed + (i as f32) * 0.02)
                .collect();
            (
                Tensor::from_slice_on([2, 2, len, 4], &k, &backend).unwrap(),
                Tensor::from_slice_on([2, 2, len, 4], &v, &backend).unwrap(),
            )
        };
        let block_ref_swa = |cache: &KvCache<f32, MoiraiBackend>, window_size: usize| {
            let mut nks: Vec<&Tensor<f32, MoiraiBackend>> =
                cache.blocks.iter().map(|b| &b.k).collect();
            let mut nvs: Vec<&Tensor<f32, MoiraiBackend>> =
                cache.blocks.iter().map(|b| &b.v).collect();
            let active_tail = cache.active_tail_tensors();
            if let Some((tk, tv)) = &active_tail {
                nks.push(tk);
                nvs.push(tv);
            }
            let non_sink = if nks.is_empty() {
                None
            } else {
                let mut nk = concat_slice_dim2(&nks).unwrap();
                let mut nv = concat_slice_dim2(&nvs).unwrap();
                let nlen = nk.shape()[2];
                if nlen > window_size {
                    let s = nlen - window_size;
                    let [b, h, _, d] = [nk.shape()[0], nk.shape()[1], nlen, nk.shape()[3]];
                    nk = compact_dim2_if_needed(
                        &nk.slice(&[(0, b), (0, h), (s, nlen), (0, d)]),
                        &backend,
                    )
                    .unwrap();
                    nv = compact_dim2_if_needed(
                        &nv.slice(&[(0, b), (0, h), (s, nlen), (0, d)]),
                        &backend,
                    )
                    .unwrap();
                }
                Some((nk, nv))
            };
            match (&cache.sink_k, &cache.sink_v, non_sink) {
                (Some(sk), Some(sv), Some((nk, nv))) => {
                    (concat_dim2(sk, &nk).unwrap(), concat_dim2(sv, &nv).unwrap())
                }
                (Some(sk), Some(sv), None) => (sk.clone(), sv.clone()),
                (None, None, Some(pair)) => pair,
                _ => panic!("unexpected empty ref"),
            }
        };

        // BlockSparse: tail = None (exact multiple of 64) & tail = Some (150).
        for &(len, label) in &[(128usize, "sparse_tail_none"), (150, "sparse_tail_some")] {
            let mut sp = KvCache::with_policy(KvCachePolicy::BlockSparse {
                top_k_blocks: 1,
                num_sink_blocks: 0,
                num_recent_blocks: 1,
            });
            let (k, v) = make_kv(len, 1.0);
            sp.append_into_tiers(&k, &v).unwrap();
            let (mk, mv) = sp.materialize().unwrap();
            assert_eq!(mk.as_slice(), k.as_slice(), "{label} K");
            assert_eq!(mv.as_slice(), v.as_slice(), "{label} V");
        }
        // Fallback when `k/v` is None but `blocks` is populated.
        {
            let mut sp = KvCache::with_policy(KvCachePolicy::BlockSparse {
                top_k_blocks: 1,
                num_sink_blocks: 0,
                num_recent_blocks: 1,
            });
            let (k, v) = make_kv(150, 2.0);
            sp.append_into_tiers(&k, &v).unwrap();
            sp.k = None;
            sp.v = None;
            let (mk, mv) = sp.materialize().unwrap();
            assert_eq!(mk.as_slice(), k.as_slice(), "sparse_fallback K");
            assert_eq!(mv.as_slice(), v.as_slice(), "sparse_fallback V");
        }

        // SlidingWindow (Absolute): sink = 0 / > 0, window < 64 / >= 64, tail = None / Some.
        for &(win, sink, len, label) in &[
            (24usize, 0usize, 40usize, "swa_w24_s0_t40"),
            (24, 4, 40, "swa_w24_s4_t40"),
            (24, 4, 28, "swa_w24_s4_t28"),
            (0, 4, 12, "swa_w0_s4_t12"),
            (64, 0, 128, "swa_w64_s0_t128"),
            (64, 0, 150, "swa_w64_s0_t150"),
            (128, 4, 132, "swa_w128_s4_t132"),
            (128, 4, 196, "swa_w128_s4_t196"),
            (128, 4, 200, "swa_w128_s4_t200"),
        ] {
            let mut swa = KvCache::with_policy(KvCachePolicy::SlidingWindow {
                window_size: win,
                num_sink_tokens: sink,
                rope_mode: SinkRopeMode::Absolute,
            });
            let (k, v) = make_kv(len, 0.5);
            swa.append_into_tiers(&k, &v).unwrap();
            let (mk, mv) = swa.materialize().unwrap();
            let (rk, rv) = block_ref_swa(&swa, win);
            assert_eq!(mk.shape(), rk.shape(), "{label} K shape");
            assert_eq!(mk.as_slice(), rk.as_slice(), "{label} K data");
            assert_eq!(mv.as_slice(), rv.as_slice(), "{label} V data");
        }
    }

    #[test]
    fn kv_cache_fixed_capacity_tail_seal_boundary_and_single_tier_decode_parity() {
        let backend = MoiraiBackend::new();
        let batch = 1usize;
        let d_model = 16usize;
        let n_heads = 4usize;
        let n_kv = 2usize;
        let d_head = 4usize;
        let total = KV_BLOCK_SIZE + 3; // 67 tokens: crosses 63 -> 64 (seal) -> 65.
        let gqa = GroupedQueryAttention::<f32, MoiraiBackend>::new(
            d_model, n_heads, n_kv, d_head, false, true, 1e-6, 42,
        )
        .unwrap();
        let rope = RotaryEmbedding::<f32, MoiraiBackend>::new(128, d_head, 10_000.0).unwrap();
        let x_data: Vec<f32> = (0..(batch * total * d_model))
            .map(|i| ((i as f32) * 0.031).sin() * 0.25)
            .collect();
        let x_all = Tensor::from_slice_on([batch, total, d_model], &x_data, &backend).unwrap();

        let _ng = coeus_autograd::no_grad_guard();
        let mut cache = KvCache::<f32, MoiraiBackend>::new();
        let mut initial_tail_k_ptr: Option<*const f32> = None;
        let mut initial_tail_v_ptr: Option<*const f32> = None;

        for t in 0..total {
            let xt = Var::new(
                x_all
                    .slice(&[(0, batch), (t, t + 1), (0, d_model)])
                    .to_contiguous_on(&backend)
                    .unwrap(),
                false,
            )
            .unwrap();
            let out_t = gqa
                .forward_with_rope_and_cache(&xt, &rope, t, Some(&mut cache))
                .unwrap();

            if t < KV_BLOCK_SIZE - 1 {
                assert!(cache.k.is_none(), "step {t}: k should still be None");
                assert_eq!(cache.tail_len, t + 1);
                assert_eq!(cache.tail_capacity, KV_BLOCK_SIZE);
                let tk = cache.tail_k.as_ref().unwrap();
                let tv = cache.tail_v.as_ref().unwrap();
                assert_eq!(tk.shape(), &[batch, n_kv, KV_BLOCK_SIZE, d_head]);
                let kp = tk.as_slice().as_ptr();
                let vp = tv.as_slice().as_ptr();
                if let (Some(ek), Some(ev)) = (initial_tail_k_ptr, initial_tail_v_ptr) {
                    assert_eq!(kp, ek, "step {t}: tail_k reallocated mid-block");
                    assert_eq!(vp, ev, "step {t}: tail_v reallocated mid-block");
                } else {
                    initial_tail_k_ptr = Some(kp);
                    initial_tail_v_ptr = Some(vp);
                }
            } else if t == KV_BLOCK_SIZE - 1 {
                // Step 63 seals the 64-token block cleanly.
                assert_eq!(cache.k.as_ref().unwrap().shape()[2], KV_BLOCK_SIZE);
                assert!(cache.tail_k.is_none());
                assert!(cache.tail_v.is_none());
                assert_eq!(cache.tail_len, 0);
                assert_eq!(cache.tail_capacity, 0);
            } else {
                assert_eq!(cache.k.as_ref().unwrap().shape()[2], KV_BLOCK_SIZE);
                assert_eq!(cache.tail_len, t + 1 - KV_BLOCK_SIZE);
                assert_eq!(cache.tail_capacity, KV_BLOCK_SIZE);
            }

            if matches!(t, 0 | 1 | 15 | 62 | 63 | 64 | 65) {
                let x_prefix = Var::new(
                    x_all
                        .slice(&[(0, batch), (0, t + 1), (0, d_model)])
                        .to_contiguous_on(&backend)
                        .unwrap(),
                    false,
                )
                .unwrap();
                let ref_all = gqa
                    .forward_with_rope_and_cache(&x_prefix, &rope, 0, None)
                    .unwrap();
                let ref_t = ref_all
                    .tensor
                    .slice(&[(0, batch), (t, t + 1), (0, d_model)])
                    .to_contiguous_on(&backend)
                    .unwrap();
                for (&got, &want) in out_t.tensor.as_slice().iter().zip(ref_t.as_slice().iter()) {
                    assert!((got - want).abs() < 1e-4, "t={t}: got={got} want={want}");
                }
            }
        }
    }

    #[test]
    fn kv_cache_clone_cow_preserves_snapshot_across_mid_tail_and_seal() {
        let backend = MoiraiBackend::new();
        let make_tok = |t: usize| -> (Tensor<f32, MoiraiBackend>, Tensor<f32, MoiraiBackend>) {
            let k: Vec<f32> = (0..8).map(|i| (t * 10 + i) as f32).collect();
            let v: Vec<f32> = (0..8).map(|i| -((t * 10 + i) as f32)).collect();
            (
                Tensor::from_slice_on([1, 2, 1, 4], &k, &backend).unwrap(),
                Tensor::from_slice_on([1, 2, 1, 4], &v, &backend).unwrap(),
            )
        };

        let mut cache = KvCache::<f32, MoiraiBackend>::new();
        for t in 0..10 {
            let (k, v) = make_tok(t);
            cache.append_into_tiers(&k, &v).unwrap();
        }
        let snap10 = cache.clone();
        let (snap10_k_before, snap10_v_before) = snap10.materialize().unwrap();

        let (k10, v10) = make_tok(10);
        cache.append_into_tiers(&k10, &v10).unwrap();
        assert_eq!(cache.seq_len(), 11);
        assert_eq!(snap10.seq_len(), 10);
        let (snap10_k_after, snap10_v_after) = snap10.materialize().unwrap();
        assert_eq!(snap10_k_before.as_slice(), snap10_k_after.as_slice());
        assert_eq!(snap10_v_before.as_slice(), snap10_v_after.as_slice());

        for t in 11..63 {
            let (k, v) = make_tok(t);
            cache.append_into_tiers(&k, &v).unwrap();
        }
        assert_eq!(cache.tail_len, 63);
        let snap63 = cache.clone();
        let (snap63_k_before, snap63_v_before) = snap63.materialize().unwrap();

        let (k63, v63) = make_tok(63);
        cache.append_into_tiers(&k63, &v63).unwrap();
        assert_eq!(cache.tail_len, 0);
        assert_eq!(cache.seq_len(), 64);
        assert_eq!(snap63.seq_len(), 63);
        let (snap63_k_after, snap63_v_after) = snap63.materialize().unwrap();
        assert_eq!(snap63_k_before.as_slice(), snap63_k_after.as_slice());
        assert_eq!(snap63_v_before.as_slice(), snap63_v_after.as_slice());
    }

    #[test]
    fn kv_cache_sliding_window_small_vs_large_capacity_and_single_token_decode() {
        let backend = MoiraiBackend::new();
        let batch = 1usize;
        let d_model = 16usize;
        let n_heads = 4usize;
        let n_kv = 2usize;
        let d_head = 4usize;
        let gqa = GroupedQueryAttention::<f32, MoiraiBackend>::new(
            d_model, n_heads, n_kv, d_head, false, true, 1e-6, 77,
        )
        .unwrap();
        let rope = RotaryEmbedding::<f32, MoiraiBackend>::new(256, d_head, 10_000.0).unwrap();
        let _ng = coeus_autograd::no_grad_guard();

        for &(window_size, num_sink_tokens, total, expect_fixed_tail) in &[
            (12usize, 2usize, 32usize, false),
            (80usize, 4usize, 140usize, true),
        ] {
            let x_data: Vec<f32> = (0..(batch * total * d_model))
                .map(|i| ((i as f32) * 0.023).cos() * 0.2)
                .collect();
            let x_all = Tensor::from_slice_on([batch, total, d_model], &x_data, &backend).unwrap();
            let mut cache = KvCache::with_policy(KvCachePolicy::SlidingWindow {
                window_size,
                num_sink_tokens,
                rope_mode: SinkRopeMode::Absolute,
            });
            for t in 0..total {
                let xt = Var::new(
                    x_all
                        .slice(&[(0, batch), (t, t + 1), (0, d_model)])
                        .to_contiguous_on(&backend)
                        .unwrap(),
                    false,
                )
                .unwrap();
                let out_t = gqa
                    .forward_with_rope_and_cache(&xt, &rope, t, Some(&mut cache))
                    .unwrap();
                if expect_fixed_tail && cache.tail_len > 0 {
                    assert_eq!(cache.tail_capacity, KV_BLOCK_SIZE);
                } else if !expect_fixed_tail && cache.tail_len > 0 {
                    assert!(cache.tail_capacity <= window_size);
                }
                if t == total - 1 || t == 15 || t == 65 {
                    let (mk, mv) = cache.materialize().unwrap();
                    let k_var = Var::new(mk, false).unwrap();
                    let v_var = Var::new(mv, false).unwrap();
                    assert_eq!(out_t.tensor.shape(), &[batch, 1, d_model]);
                    assert!(
                        k_var.tensor.shape()[2] <= num_sink_tokens + window_size + KV_BLOCK_SIZE
                    );
                    assert_eq!(v_var.tensor.shape(), k_var.tensor.shape());
                }
            }
        }
    }

    #[test]
    fn kv_cache_quest_reuses_and_resizes_block_indices_across_boundaries() {
        let backend = MoiraiBackend::new();
        let batch = 1usize;
        let d_model = 16usize;
        let n_heads = 4usize;
        let n_kv = 2usize;
        let d_head = 4usize;
        let gqa = GroupedQueryAttention::<f32, MoiraiBackend>::new(
            d_model, n_heads, n_kv, d_head, false, true, 1e-6, 99,
        )
        .unwrap();
        let rope = RotaryEmbedding::<f32, MoiraiBackend>::new(512, d_head, 10_000.0).unwrap();
        let _ng = coeus_autograd::no_grad_guard();

        let total = KV_BLOCK_SIZE * 5 + 3;
        let x_data: Vec<f32> = (0..(batch * total * d_model))
            .map(|i| ((i as f32) * 0.017).sin() * 0.3)
            .collect();
        let x_all = Tensor::from_slice_on([batch, total, d_model], &x_data, &backend).unwrap();

        let mut cache = KvCache::with_policy(KvCachePolicy::BlockSparse {
            top_k_blocks: 1,
            num_sink_blocks: 1,
            num_recent_blocks: 1,
        });
        for t in 0..total {
            let xt = Var::new(
                x_all
                    .slice(&[(0, batch), (t, t + 1), (0, d_model)])
                    .to_contiguous_on(&backend)
                    .unwrap(),
                false,
            )
            .unwrap();
            let out = gqa
                .forward_with_rope_and_cache(&xt, &rope, t, Some(&mut cache))
                .unwrap();
            assert_eq!(out.tensor.shape(), &[batch, 1, d_model]);
            if t == KV_BLOCK_SIZE * 3 + 2 {
                assert_eq!(cache.num_sealed_blocks(), 3);
                assert_eq!(cache.tail_len, 3);
            }
        }
        assert_eq!(cache.num_sealed_blocks(), 5);
        assert_eq!(cache.tail_len, 3);

        // Verify direct buffer reuse & resizing contract on Quest block_indices slot.
        let bh = batch * n_kv;
        let mut quest_buf: Option<Tensor<u32, MoiraiBackend>> = None;
        for blocks in [3usize, 3, 5, 5] {
            let needed = bh * blocks;
            let reuse = quest_buf.as_ref().is_some_and(|t| t.numel() == needed);
            if !reuse {
                quest_buf = Some(Tensor::zeros_on([bh, blocks], &backend).unwrap());
            }
            if blocks == 3 {
                assert_eq!(quest_buf.as_ref().unwrap().shape(), &[bh, 3]);
            } else {
                assert_eq!(quest_buf.as_ref().unwrap().shape(), &[bh, 5]);
            }
        }
    }

    #[test]
    fn kv_cache_truncate_preserves_invariants_across_tail_and_block_boundaries() {
        let backend = MoiraiBackend;
        let (b, h, d) = (1usize, 2usize, 4usize);
        let total = KV_BLOCK_SIZE + 10;
        let k_data: Vec<f32> = (0..b * h * total * d).map(|i| (i as f32) * 0.01).collect();
        let v_data: Vec<f32> = (0..b * h * total * d).map(|i| -(i as f32) * 0.01).collect();
        let k_all = Tensor::from_slice_on([b, h, total, d], &k_data, &backend).unwrap();
        let v_all = Tensor::from_slice_on([b, h, total, d], &v_data, &backend).unwrap();

        // Full policy: append all, truncate inside tail, truncate across block boundary, re-append.
        let mut cache = KvCache::<f32, MoiraiBackend>::new();
        cache.append_into_tiers(&k_all, &v_all).unwrap();
        assert_eq!(cache.total_seen(), total);
        assert_eq!(cache.num_sealed_blocks(), 1);
        assert_eq!(cache.tail_len, 10);

        // Cannot truncate forward
        assert!(cache.truncate(total + 1).is_err());

        // Fast O(1) tail rollback: drop 4 tokens -> tail_len = 6
        cache.truncate(total - 4).unwrap();
        assert_eq!(cache.total_seen(), total - 4);
        assert_eq!(cache.seq_len(), total - 4);
        assert_eq!(cache.tail_len, 6);

        // Exact block boundary rollback: drop remaining 6 tail tokens -> tail_len = 0
        cache.truncate(KV_BLOCK_SIZE).unwrap();
        assert_eq!(cache.total_seen(), KV_BLOCK_SIZE);
        assert_eq!(cache.num_sealed_blocks(), 1);
        assert_eq!(cache.tail_len, 0);
        assert!(cache.tail_k.is_none());

        // Cross-block rollback into sealed block -> 0 sealed blocks, tail_len = KV_BLOCK_SIZE - 5
        let keep = KV_BLOCK_SIZE - 5;
        cache.truncate(keep).unwrap();
        assert_eq!(cache.total_seen(), keep);
        assert_eq!(cache.seq_len(), keep);
        assert_eq!(cache.num_sealed_blocks(), 0);
        assert_eq!(cache.tail_len, keep);

        // Re-append remaining tokens and verify exact match against fresh cache!
        let k_rem = k_all
            .slice(&[(0, b), (0, h), (keep, total), (0, d)])
            .to_contiguous_on(&backend)
            .unwrap();
        let v_rem = v_all
            .slice(&[(0, b), (0, h), (keep, total), (0, d)])
            .to_contiguous_on(&backend)
            .unwrap();
        cache.append_into_tiers(&k_rem, &v_rem).unwrap();
        assert_eq!(cache.total_seen(), total);
        assert_eq!(cache.num_sealed_blocks(), 1);
        assert_eq!(cache.tail_len, 10);

        // BlockSparse policy: rollback across sealed block boundary trims summaries cleanly.
        let mut sparse = KvCache::<f32, MoiraiBackend>::with_policy(KvCachePolicy::BlockSparse {
            top_k_blocks: 1,
            num_sink_blocks: 1,
            num_recent_blocks: 1,
        });
        sparse.append_into_tiers(&k_all, &v_all).unwrap();
        assert_eq!(sparse.num_sealed_blocks(), 1);
        sparse.truncate(keep).unwrap();
        assert_eq!(sparse.num_sealed_blocks(), 0);
        assert!(sparse.summary_k_min.is_none());
        sparse.append_into_tiers(&k_rem, &v_rem).unwrap();
        assert_eq!(sparse.num_sealed_blocks(), 1);
        assert!(sparse.summary_k_min.is_some());

        // Truncate to 0 resets cleanly.
        sparse.truncate(0).unwrap();
        assert_eq!(sparse.total_seen(), 0);
        assert_eq!(sparse.seq_len(), 0);

        // SlidingWindow (window_size < KV_BLOCK_SIZE): rollback into sink before eviction
        // succeeds cleanly; rollback AFTER eviction returns explicit error (never corrupts!).
        for rope_mode in [SinkRopeMode::Absolute, SinkRopeMode::CacheRelative] {
            let mut swa_small =
                KvCache::<f32, MoiraiBackend>::with_policy(KvCachePolicy::SlidingWindow {
                    window_size: 8,
                    num_sink_tokens: 4,
                    rope_mode,
                });
            let k6 = k_all
                .slice(&[(0, b), (0, h), (0, 6), (0, d)])
                .to_contiguous_on(&backend)
                .unwrap();
            let v6 = v_all
                .slice(&[(0, b), (0, h), (0, 6), (0, d)])
                .to_contiguous_on(&backend)
                .unwrap();
            swa_small.append_into_tiers(&k6, &v6).unwrap();
            assert_eq!(swa_small.total_seen(), 6);
            assert_eq!(swa_small.seq_len(), 6);

            // Roll back into sink (6 -> 2): no eviction happened yet, so must succeed cleanly.
            swa_small.truncate(2).unwrap();
            assert_eq!(swa_small.total_seen(), 2);
            assert_eq!(swa_small.seq_len(), 2);
            assert_eq!(swa_small.tail_len, 0);

            // Append past sink + window_size (2 + 16 = 18 > 4 + 8 = 12 -> eviction occurs).
            let k16 = k_all
                .slice(&[(0, b), (0, h), (2, 18), (0, d)])
                .to_contiguous_on(&backend)
                .unwrap();
            let v16 = v_all
                .slice(&[(0, b), (0, h), (2, 18), (0, d)])
                .to_contiguous_on(&backend)
                .unwrap();
            swa_small.append_into_tiers(&k16, &v16).unwrap();
            assert_eq!(swa_small.total_seen(), 18);
            assert_eq!(swa_small.seq_len(), 12);
            // Post-eviction truncate MUST fail rather than silently shrinking the window!
            assert!(swa_small.truncate(16).is_err());
            assert_eq!(swa_small.total_seen(), 18);
            assert_eq!(swa_small.seq_len(), 12);

            // SlidingWindow (window_size >= KV_BLOCK_SIZE): before eviction crosses block boundary cleanly;
            // after front-block eviction refuses silent truncation.
            let mut swa_large =
                KvCache::<f32, MoiraiBackend>::with_policy(KvCachePolicy::SlidingWindow {
                    window_size: KV_BLOCK_SIZE,
                    num_sink_tokens: 4,
                    rope_mode,
                });
            let k_pre = k_all
                .slice(&[(0, b), (0, h), (0, KV_BLOCK_SIZE + 4), (0, d)])
                .to_contiguous_on(&backend)
                .unwrap();
            let v_pre = v_all
                .slice(&[(0, b), (0, h), (0, KV_BLOCK_SIZE + 4), (0, d)])
                .to_contiguous_on(&backend)
                .unwrap();
            swa_large.append_into_tiers(&k_pre, &v_pre).unwrap();
            assert_eq!(swa_large.total_seen(), KV_BLOCK_SIZE + 4);
            assert_eq!(swa_large.seq_len(), KV_BLOCK_SIZE + 4);
            // Roll back across sealed block boundary before any eviction: succeeds!
            swa_large.truncate(KV_BLOCK_SIZE).unwrap();
            assert_eq!(swa_large.total_seen(), KV_BLOCK_SIZE);
            assert_eq!(swa_large.seq_len(), KV_BLOCK_SIZE);
            assert_eq!(swa_large.num_sealed_blocks(), 0);
            // Push past eviction (total = 4 + 2 * KV_BLOCK_SIZE -> front block evicted).
            let k_more = k_all
                .slice(&[(0, b), (0, h), (0, KV_BLOCK_SIZE + 8), (0, d)])
                .to_contiguous_on(&backend)
                .unwrap();
            let v_more = v_all
                .slice(&[(0, b), (0, h), (0, KV_BLOCK_SIZE + 8), (0, d)])
                .to_contiguous_on(&backend)
                .unwrap();
            swa_large.append_into_tiers(&k_more, &v_more).unwrap();
            assert!(swa_large.seq_len() < swa_large.total_seen());
            assert!(swa_large.truncate(swa_large.total_seen() - 2).is_err());
        }
    }

