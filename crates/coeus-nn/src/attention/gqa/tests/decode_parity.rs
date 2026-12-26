use super::super::dispatch::explicit_sdp_attention;
use super::super::kernels::{
    overflow_safe_max_on_device, repeat_kv_tracked, two_segment_online_softmax_attention,
    two_segment_online_softmax_unmasked,
};
use super::super::kv_cache::ops::concat_dim2;
use super::super::{GroupedQueryAttention, KvCache, KV_BLOCK_SIZE};
use crate::module::{Module, ModuleError};
use crate::positional::RotaryEmbedding;
use coeus_autograd::{NullMask, Var};
use coeus_core::MoiraiBackend;
use coeus_tensor::Tensor;

    #[test]
    fn two_segment_online_softmax_handles_neg_inf_without_nan() {
        let backend = MoiraiBackend;
        let s1 = Var::new(
            Tensor::from_slice_on([2, 1, 3], &[f32::NEG_INFINITY; 6], &backend).unwrap(),
            false,
        )
        .unwrap();
        let v1 = Var::new(
            Tensor::from_slice_on([2, 3, 2], &[9.0_f32; 12], &backend).unwrap(),
            false,
        )
        .unwrap();
        let s2 = Var::new(
            Tensor::from_slice_on([2, 1, 2], &[1.0_f32, 3.0, -2.0, -2.0], &backend).unwrap(),
            false,
        )
        .unwrap();
        let v2 = Var::new(
            Tensor::from_slice_on(
                [2, 2, 2],
                &[1.0_f32, 2.0, 5.0, 6.0, 3.0, 4.0, 7.0, 8.0],
                &backend,
            )
            .unwrap(),
            false,
        )
        .unwrap();

        let out = two_segment_online_softmax_attention(&s1, &v1, &s2, &v2, &backend).unwrap();
        let expected =
            coeus_autograd::matmul(&coeus_autograd::softmax(&s2, 2).unwrap(), &v2).unwrap();
        for (i, (&a, &b)) in out
            .tensor
            .as_slice()
            .iter()
            .zip(expected.tensor.as_slice().iter())
            .enumerate()
        {
            assert!(a.is_finite(), "output[{i}] is non-finite: {a}");
            assert!((a - b).abs() < 1e-6, "output[{i}]: {a} vs {b}");
        }

        let s2_inf = Var::new(
            Tensor::from_slice_on([2, 1, 2], &[f32::NEG_INFINITY; 4], &backend).unwrap(),
            false,
        )
        .unwrap();
        let z_out = two_segment_online_softmax_attention(&s1, &v1, &s2_inf, &v2, &backend).unwrap();
        for &v in z_out.tensor.as_slice() {
            assert_eq!(v, 0.0_f32);
        }
    }

    #[test]
    fn unrepeated_gqa_decode_1tier_and_2tier_match_repeat_kv_reference() {
        let _guard = coeus_autograd::no_grad_guard();
        let backend = MoiraiBackend;
        let d_model = 24usize;
        let n_heads = 6usize;
        let n_kv_heads = 2usize;
        let d_head = 4usize;
        let max_len = 180usize;
        let gqa = GroupedQueryAttention::<f32, MoiraiBackend>::new(
            d_model, n_heads, n_kv_heads, d_head, false, true, 1e-6, 77,
        )
        .unwrap();
        let rope = RotaryEmbedding::<f32, MoiraiBackend>::new(max_len, d_head, 10_000.0).unwrap();

        for batch in [1usize, 2usize] {
            let total_tokens = 160usize;
            let x_all_data: Vec<f32> = (0..batch * total_tokens * d_model)
                .map(|i| (((i * 29 + 13) % 127) as f32 - 63.0) * 0.03)
                .collect();
            let x_all = Var::new(
                Tensor::from_slice_on([batch, total_tokens, d_model], &x_all_data, &backend)
                    .unwrap(),
                false,
            )
            .unwrap();
            let mut cache = KvCache::new();
            let mut saw_1tier = false;
            let mut saw_2tier = false;

            for t in 0..total_tokens {
                let x_t = Var::new(
                    x_all
                        .tensor
                        .slice(&[(0, batch), (t, t + 1), (0, d_model)])
                        .to_contiguous_on(&backend)
                        .unwrap(),
                    false,
                )
                .unwrap();
                let out_t = gqa
                    .forward_with_rope_and_cache(&x_t, &rope, t, Some(&mut cache))
                    .unwrap();
                match (&cache.k, &cache.tail_k) {
                    (Some(_), Some(_)) => saw_2tier = true,
                    (Some(_), None) | (None, Some(_)) => saw_1tier = true,
                    _ => {}
                }

                // Check across initial 1-tier, flush boundary (64), 2-tier, second flush (128), and >150 tokens.
                if matches!(t, 0 | 1 | 5 | 62 | 63 | 64 | 65 | 126 | 127 | 128 | 159) {
                    let x_prefix = Var::new(
                        x_all
                            .tensor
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
                    for (idx, (&got, &want)) in out_t
                        .tensor
                        .as_slice()
                        .iter()
                        .zip(ref_t.as_slice().iter())
                        .enumerate()
                    {
                        assert!(
                            (got - want).abs() < 1e-4,
                            "batch={batch} t={t} idx={idx}: got={got} want={want}"
                        );
                    }
                }
            }
            assert!(
                saw_1tier && saw_2tier,
                "expected both 1-tier and 2-tier paths to run"
            );
        }
    }

    #[test]
    fn grad_enabled_gqa_2tier_online_softmax_matches_reference_for_n_rep_gt_1() {
        let backend = MoiraiBackend;
        let d_model = 24usize;
        let n_heads = 6usize;
        let n_kv_heads = 2usize;
        let n_rep = n_heads / n_kv_heads;
        let d_head = 4usize;
        let batch = 2usize;
        let prefix_len = 69usize; // 64 committed + 5 hot tail => 2-tier populated.
        let total_len = prefix_len + 1; // seq_k = 70
        let gqa = GroupedQueryAttention::<f32, MoiraiBackend>::new(
            d_model, n_heads, n_kv_heads, d_head, false, true, 1e-6, 123,
        )
        .unwrap();
        let rope = RotaryEmbedding::<f32, MoiraiBackend>::new(80, d_head, 10_000.0).unwrap();

        let x_prefix_data: Vec<f32> = (0..batch * prefix_len * d_model)
            .map(|i| (((i * 19 + 7) % 101) as f32 - 50.0) * 0.03)
            .collect();
        let x_t_data: Vec<f32> = (0..batch * d_model)
            .map(|i| (((i * 31 + 5) % 97) as f32 - 48.0) * 0.04)
            .collect();
        let u_data: Vec<f32> = (0..batch * d_model)
            .map(|i| (((i * 13 + 3) % 43) as f32 - 21.0) * 0.05)
            .collect();
        let u_var = Var::new(
            Tensor::from_slice_on([batch, 1, d_model], &u_data, &backend).unwrap(),
            false,
        )
        .unwrap();

        // Populate 2-tier KV cache under no_grad: 64 committed + 5 hot tail.
        let mut cache = KvCache::new();
        {
            let _guard = coeus_autograd::no_grad_guard();
            let x_all =
                Tensor::from_slice_on([batch, prefix_len, d_model], &x_prefix_data, &backend)
                    .unwrap();
            let x_commit = Var::new(
                x_all
                    .slice(&[(0, batch), (0, KV_BLOCK_SIZE), (0, d_model)])
                    .to_contiguous_on(&backend)
                    .unwrap(),
                false,
            )
            .unwrap();
            let _ = gqa
                .forward_with_rope_and_cache(&x_commit, &rope, 0, Some(&mut cache))
                .unwrap();
            let x_tail = Var::new(
                x_all
                    .slice(&[(0, batch), (KV_BLOCK_SIZE, prefix_len), (0, d_model)])
                    .to_contiguous_on(&backend)
                    .unwrap(),
                false,
            )
            .unwrap();
            let _ = gqa
                .forward_with_rope_and_cache(&x_tail, &rope, KV_BLOCK_SIZE, Some(&mut cache))
                .unwrap();
        }
        assert!(
            cache.k.is_some() && cache.tail_k.is_some() && cache.seq_len() == prefix_len,
            "expected populated 2-tier cache of length {prefix_len}"
        );

        // Save detached committed+tail tensors for the single-tier reference.
        let (k_past_full, v_past_full) = cache.materialize().unwrap();

        // 1. Grad-enabled 2-tier GQA decode step (n_rep = 3 > 1).
        let x_t = Var::new(
            Tensor::from_slice_on([batch, 1, d_model], &x_t_data, &backend).unwrap(),
            true,
        )
        .unwrap();
        let out_2tier = gqa
            .forward_with_rope_and_cache(&x_t, &rope, prefix_len, Some(&mut cache))
            .unwrap();
        let loss_2tier =
            coeus_autograd::sum(&coeus_autograd::mul(&out_2tier, &u_var).unwrap()).unwrap();
        loss_2tier.backward().unwrap();
        let grad_2tier = x_t.grad().unwrap();

        // 2. Unchunked single-tier reference with identical detached history & live x_t.
        let x_ref = Var::new(
            Tensor::from_slice_on([batch, 1, d_model], &x_t_data, &backend).unwrap(),
            true,
        )
        .unwrap();
        let q = coeus_autograd::reshape(
            &gqa.q_proj.forward(&x_ref).unwrap(),
            [batch, 1, n_heads, d_head],
        )
        .unwrap();
        let k = coeus_autograd::reshape(
            &gqa.k_proj.forward(&x_ref).unwrap(),
            [batch, 1, n_kv_heads, d_head],
        )
        .unwrap();
        let v = coeus_autograd::reshape(
            &gqa.v_proj.forward(&x_ref).unwrap(),
            [batch, 1, n_kv_heads, d_head],
        )
        .unwrap();
        let q = gqa.q_norm.as_ref().unwrap().forward(&q).unwrap();
        let k = gqa.k_norm.as_ref().unwrap().forward(&k).unwrap();
        let q = rope.forward_with_offset(&q, prefix_len).unwrap();
        let k = rope.forward_with_offset(&k, prefix_len).unwrap();
        let q_h = coeus_autograd::permute(&q, &[0, 2, 1, 3]).unwrap();
        let k_h = coeus_autograd::permute(&k, &[0, 2, 1, 3]).unwrap();
        let v_h = coeus_autograd::permute(&v, &[0, 2, 1, 3]).unwrap();
        let k_full = Var::new(concat_dim2(&k_past_full, &k_h.tensor).unwrap(), false).unwrap();
        let v_full = Var::new(concat_dim2(&v_past_full, &v_h.tensor).unwrap(), false).unwrap();
        let k_rep = repeat_kv_tracked(&k_full, n_rep, gqa.zeros_rep_t.as_ref()).unwrap();
        let v_rep = repeat_kv_tracked(&v_full, n_rep, gqa.zeros_rep_t.as_ref()).unwrap();
        let q_flat = coeus_autograd::reshape(&q_h, [batch * n_heads, 1, d_head]).unwrap();
        let k_flat = coeus_autograd::reshape(&k_rep, [batch * n_heads, total_len, d_head]).unwrap();
        let v_flat = coeus_autograd::reshape(&v_rep, [batch * n_heads, total_len, d_head]).unwrap();
        let (attn_ref, _) = coeus_autograd::sdp_attention::<f32, MoiraiBackend, NullMask>(
            &q_flat, &k_flat, &v_flat, None, gqa.scale,
        )
        .unwrap();
        let merged_split = coeus_autograd::reshape(&attn_ref, [batch, n_heads, 1, d_head]).unwrap();
        let merged_perm = coeus_autograd::permute(&merged_split, &[0, 2, 1, 3]).unwrap();
        let merged = coeus_autograd::reshape(&merged_perm, [batch, 1, n_heads * d_head]).unwrap();
        let out_ref = gqa.o_proj.forward(&merged).unwrap();
        let loss_ref =
            coeus_autograd::sum(&coeus_autograd::mul(&out_ref, &u_var).unwrap()).unwrap();
        loss_ref.backward().unwrap();
        let grad_ref = x_ref.grad().unwrap();

        for (i, (&a, &b)) in out_2tier
            .tensor
            .as_slice()
            .iter()
            .zip(out_ref.tensor.as_slice().iter())
            .enumerate()
        {
            assert!(
                (a - b).abs() < 1e-4,
                "2-tier grad-enabled forward[{i}]: got={a} want={b}"
            );
        }
        let max_abs_grad: f32 = grad_ref
            .as_slice()
            .iter()
            .fold(0.0, |acc, &v| acc.max(v.abs()));
        assert!(max_abs_grad > 1e-4, "expected non-trivial reference grad");
        for (i, (&a, &b)) in grad_2tier
            .as_slice()
            .iter()
            .zip(grad_ref.as_slice().iter())
            .enumerate()
        {
            assert!(
                (a - b).abs() < 1e-4,
                "2-tier grad-enabled grad[{i}]: got={a} want={b}"
            );
        }
    }

    #[test]
    fn overflow_safe_max_and_two_segment_softmax_handle_extreme_f16() {
        use coeus_core::NumericElement;
        use eunomia::F16;

        let backend = MoiraiBackend;
        let cases = [
            (-35_000.0_f64, 35_000.0_f64, 35_000.0_f64),
            (65_504.0_f64, -32_768.0_f64, 65_504.0_f64),
            (65_504.0_f64, -64.0625_f64, 65_504.0_f64),
            (f64::NEG_INFINITY, 1.0_f64, 1.0_f64),
            (f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY),
        ];
        for (av, bv, expected) in cases {
            let af = F16::from_f64(av);
            let bf = F16::from_f64(bv);
            let ef = F16::from_f64(expected);
            let a = Tensor::from_slice_on([1, 1, 1], &[af], &backend).unwrap();
            let b = Tensor::from_slice_on([1, 1, 1], &[bf], &backend).unwrap();

            let max_ab = overflow_safe_max_on_device(&a, &b, &backend).unwrap();
            let max_ba = overflow_safe_max_on_device(&b, &a, &backend).unwrap();
            assert_eq!(
                max_ab.as_slice()[0].to_bits(),
                ef.to_bits(),
                "overflow_safe_max_on_device({av}, {bv}): got={}, expected={expected}",
                max_ab.as_slice()[0].to_f64()
            );
            assert_eq!(
                max_ba.as_slice()[0].to_bits(),
                ef.to_bits(),
                "overflow_safe_max_on_device({bv}, {av}): got={}, expected={expected}",
                max_ba.as_slice()[0].to_f64()
            );
        }

        let neg = F16::from_f64(-35_000.0);
        let pos = F16::from_f64(35_000.0);
        let s1 = Tensor::from_slice_on([1, 1, 2], &[neg, neg], &backend).unwrap();
        let v1 = Tensor::from_slice_on(
            [1, 2, 2],
            &[
                F16::from_f64(9.0),
                F16::from_f64(-9.0),
                F16::from_f64(9.0),
                F16::from_f64(-9.0),
            ],
            &backend,
        )
        .unwrap();
        let s2 = Tensor::from_slice_on([1, 1, 2], &[pos, pos], &backend).unwrap();
        let v2 = Tensor::from_slice_on(
            [1, 2, 2],
            &[
                F16::from_f64(1.0),
                F16::from_f64(3.0),
                F16::from_f64(5.0),
                F16::from_f64(7.0),
            ],
            &backend,
        )
        .unwrap();

        let out = two_segment_online_softmax_unmasked(&s1, &v1, &s2, &v2, &backend).unwrap();
        let vals = out.as_slice();
        assert!(vals.iter().all(|v| v.to_f64().is_finite()));
        assert!((vals[0].to_f64() - 3.0).abs() < 1e-1);
        assert!((vals[1].to_f64() - 5.0).abs() < 1e-1);
    }

    #[test]
    fn explicit_sdp_attention_rejects_seq_k_lt_seq_q_when_causal() {
        let backend = MoiraiBackend;
        let q = Var::new(
            Tensor::from_slice_on([1, 3, 2], &[0.1_f32; 6], &backend).unwrap(),
            false,
        )
        .unwrap();
        let k = Var::new(
            Tensor::from_slice_on([1, 2, 2], &[0.1_f32; 4], &backend).unwrap(),
            false,
        )
        .unwrap();
        let v = Var::new(
            Tensor::from_slice_on([1, 2, 2], &[0.1_f32; 4], &backend).unwrap(),
            false,
        )
        .unwrap();
        let err = match explicit_sdp_attention(&q, &k, &v, 0.5_f32, true) {
            Ok(_) => panic!("expected ShapeMismatch when seq_k < seq_q"),
            Err(e) => e,
        };
        assert!(
            matches!(err, ModuleError::ShapeMismatch { .. }),
            "expected ShapeMismatch, got {err:?}"
        );
    }

