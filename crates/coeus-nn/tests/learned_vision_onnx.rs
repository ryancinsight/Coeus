#![cfg(feature = "onnx")]
#![allow(clippy::unwrap_used, clippy::print_stderr)]
//! Opt-in end-to-end verification of real upstream `SuperPoint`, `XFeat`, and `LightGlue` `.onnx`
//! models executing natively in pure Rust on Atlas `coeus-nn`.
//!
//! Run with:
//! `THEIA_ONNX_CACHE=/tmp/theia-onnx-cache cargo test -p coeus-nn --features onnx --release --test learned_vision_onnx -- --ignored --nocapture`

use coeus_core::MoiraiBackend;
use coeus_nn::onnx::{OnnxModel, OnnxValue, OnnxWorkspace};
use coeus_tensor::Tensor;
use std::path::PathBuf;

fn make_textured_pair(w: usize, h: usize, dx: usize, dy: usize) -> (Vec<f32>, Vec<f32>) {
    let sample = |x: usize, y: usize| -> f32 {
        // High-contrast multi-scale checkerboard + corner dots so detectors fire strongly.
        let c1 = ((x / 16) + (y / 16)) % 2;
        let c2 = ((x / 8) ^ (y / 8)) & 1;
        let fx = (x as f32 * 0.13).sin() * (y as f32 * 0.17).cos();
        let dot = if (x % 24 < 6) && (y % 24 < 6) {
            0.8
        } else {
            0.0
        };
        (0.35 * c1 as f32 + 0.25 * c2 as f32 + 0.2 * fx + dot).clamp(0.0, 1.0)
    };
    let mut a = vec![0.0_f32; h * w];
    let mut b = vec![0.0_f32; h * w];
    for y in 0..h {
        for x in 0..w {
            a[y * w + x] = sample(x + dx, y + dy);
            b[y * w + x] = sample(x, y);
        }
    }
    (a, b)
}

fn cache_path(name: &str) -> PathBuf {
    let dir = std::env::var("THEIA_ONNX_CACHE").unwrap_or_else(|_| "/tmp/theia-onnx-cache".into());
    PathBuf::from(dir).join(name)
}

#[test]
#[ignore = "requires downloaded upstream ONNX checkpoints in THEIA_ONNX_CACHE"]
fn runs_real_superpoint_xfeat_matching_and_lightglue_onnx() {
    let backend = MoiraiBackend;
    let (w, h) = (256usize, 192usize);
    let (exp_dx, exp_dy, img0, img1) = if cache_path("graf_crop0.f32").exists() {
        let load = |n: &str| -> Vec<f32> {
            std::fs::read(cache_path(n))
                .unwrap()
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        (
            12.0_f32,
            8.0_f32,
            load("graf_crop0.f32"),
            load("graf_crop1.f32"),
        )
    } else {
        let (a, b) = make_textured_pair(w, h, 8, 6);
        (8.0_f32, 6.0_f32, a, b)
    };

    // 1. SuperPoint (v0.1.3, LightGlue-ONNX)
    let sp_bytes = std::fs::read(cache_path("superpoint.onnx")).expect("superpoint.onnx");
    let sp = OnnxModel::<MoiraiBackend>::from_bytes(&sp_bytes).expect("load superpoint.onnx");
    let mut sp_ws = OnnxWorkspace::new();
    let t0 = Tensor::from_slice_on([1, 1, h, w], &img0, &backend).unwrap();
    let t1 = Tensor::from_slice_on([1, 1, h, w], &img1, &backend).unwrap();
    let sp_out0 = sp
        .run_with_workspace(&[("image", OnnxValue::Float(t0))], &backend, &mut sp_ws)
        .expect("superpoint img0");
    let sp_out1 = sp
        .run_with_workspace(&[("image", OnnxValue::Float(t1))], &backend, &mut sp_ws)
        .expect("superpoint img1");
    eprintln!(
        "[superpoint.onnx] outputs={:?}",
        sp_out0
            .iter()
            .map(|(n, v)| (n.as_str(), v.shape()))
            .collect::<Vec<_>>()
    );
    let sp_k0 = sp_out0
        .iter()
        .find(|(n, _)| n == "keypoints")
        .unwrap()
        .1
        .to_f32_vec(&backend)
        .unwrap();
    let sp_d0 = sp_out0
        .iter()
        .find(|(n, _)| n == "descriptors")
        .unwrap()
        .1
        .to_f32_vec(&backend)
        .unwrap();
    let sp_k1 = sp_out1
        .iter()
        .find(|(n, _)| n == "keypoints")
        .unwrap()
        .1
        .to_f32_vec(&backend)
        .unwrap();
    let sp_d1 = sp_out1
        .iter()
        .find(|(n, _)| n == "descriptors")
        .unwrap()
        .1
        .to_f32_vec(&backend)
        .unwrap();
    let sp_s0 = sp_out0
        .iter()
        .find(|(n, _)| n == "scores")
        .unwrap()
        .1
        .to_f32_vec(&backend)
        .unwrap();
    let sp_s1 = sp_out1
        .iter()
        .find(|(n, _)| n == "scores")
        .unwrap()
        .1
        .to_f32_vec(&backend)
        .unwrap();
    let n0 = sp_k0.len() / 2;
    let n1 = sp_k1.len() / 2;
    assert!(
        n0 > 10 && n1 > 10,
        "superpoint detected too few keypoints: {n0}, {n1}"
    );
    assert!(sp_d0.iter().all(|v| v.is_finite()));

    // 2. SuperPoint + LightGlue (v0.1.3, LightGlue-ONNX) — pick top-128 by score
    let lg_bytes =
        std::fs::read(cache_path("superpoint_lightglue.onnx")).expect("superpoint_lightglue.onnx");
    let lg = OnnxModel::<MoiraiBackend>::from_bytes(&lg_bytes).expect("load lightglue");
    let mut lg_ws = OnnxWorkspace::new();
    let cap = 128.min(n0).min(n1);
    let top_indices = |scores: &[f32], cnt: usize| -> Vec<usize> {
        let mut idx: Vec<usize> = (0..scores.len()).collect();
        idx.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        idx.truncate(cnt);
        idx
    };
    let idx0 = top_indices(&sp_s0, cap);
    let idx1 = top_indices(&sp_s1, cap);
    let pack_k = |raw: &[f32], ids: &[usize]| -> Vec<f32> {
        let s = 0.5 * (w.max(h) as f32);
        let mut out = Vec::with_capacity(ids.len() * 2);
        for &i in ids {
            out.push((raw[2 * i] - 0.5 * w as f32) / s);
            out.push((raw[2 * i + 1] - 0.5 * h as f32) / s);
        }
        out
    };
    let pack_d = |raw: &[f32], ids: &[usize]| -> Vec<f32> {
        let mut out = Vec::with_capacity(ids.len() * 256);
        for &i in ids {
            out.extend_from_slice(&raw[i * 256..(i + 1) * 256]);
        }
        out
    };
    let lk0 = Tensor::from_slice_on([1, cap, 2], &pack_k(&sp_k0, &idx0), &backend).unwrap();
    let lk1 = Tensor::from_slice_on([1, cap, 2], &pack_k(&sp_k1, &idx1), &backend).unwrap();
    let ld0 = Tensor::from_slice_on([1, cap, 256], &pack_d(&sp_d0, &idx0), &backend).unwrap();
    let ld1 = Tensor::from_slice_on([1, cap, 256], &pack_d(&sp_d1, &idx1), &backend).unwrap();
    let lg_out = lg
        .run_with_workspace(
            &[
                ("kpts0", OnnxValue::Float(lk0)),
                ("kpts1", OnnxValue::Float(lk1)),
                ("desc0", OnnxValue::Float(ld0)),
                ("desc1", OnnxValue::Float(ld1)),
            ],
            &backend,
            &mut lg_ws,
        )
        .expect("lightglue forward");
    eprintln!(
        "[superpoint_lightglue.onnx] outputs={:?}",
        lg_out
            .iter()
            .map(|(n, v)| (n.as_str(), v.shape()))
            .collect::<Vec<_>>()
    );
    let m0 = lg_out
        .iter()
        .find(|(n, _)| n == "matches0")
        .unwrap()
        .1
        .to_i64_vec(&backend)
        .unwrap();
    let ms0 = lg_out
        .iter()
        .find(|(n, _)| n == "mscores0")
        .unwrap()
        .1
        .to_f32_vec(&backend)
        .unwrap();
    let valid_matches = m0.iter().filter(|&&v| v >= 0).count();
    let mut accurate = 0usize;
    for (qi, &ti) in m0.iter().enumerate() {
        if ti >= 0 {
            let ri0 = idx0[qi];
            let ri1 = idx1[ti as usize];
            let ex = (sp_k1[2 * ri1] - sp_k0[2 * ri0] - exp_dx).abs();
            let ey = (sp_k1[2 * ri1 + 1] - sp_k0[2 * ri0 + 1] - exp_dy).abs();
            if ex <= 2.0 && ey <= 2.0 {
                accurate += 1;
            }
            if qi < 6 {
                eprintln!(
                    "  LG match {qi}->{} d=({:.1},{:.1}) score={:.3}",
                    ti,
                    sp_k1[2 * ri1] - sp_k0[2 * ri0],
                    sp_k1[2 * ri1 + 1] - sp_k0[2 * ri0 + 1],
                    ms0[qi]
                );
            }
        }
    }
    eprintln!(
        "[superpoint_lightglue.onnx] valid_matches={valid_matches}/{cap} shift_accurate(<=2px)={accurate}/{valid_matches}"
    );
    assert!(valid_matches > 0, "expected >= 1 LightGlue match");
    if cache_path("graf_crop0.f32").exists() {
        assert!(
            accurate * 10 >= valid_matches * 8,
            "expected >= 80% accurate LightGlue matches on shifted graf1 crop, got {accurate}/{valid_matches}"
        );
    }

    // 3. XFeat (V1.0.0, XFeat-ONNX)
    let xf_bytes = std::fs::read(cache_path("xfeat.onnx")).expect("xfeat.onnx");
    let xf = OnnxModel::<MoiraiBackend>::from_bytes(&xf_bytes).expect("load xfeat.onnx");
    let mut xf_ws = OnnxWorkspace::new();
    let mut rgb0 = vec![0.0_f32; 3 * h * w];
    let mut rgb1 = vec![0.0_f32; 3 * h * w];
    for c in 0..3 {
        rgb0[c * h * w..(c + 1) * h * w].copy_from_slice(&img0);
        rgb1[c * h * w..(c + 1) * h * w].copy_from_slice(&img1);
    }
    let xt0 = Tensor::from_slice_on([1, 3, h, w], &rgb0, &backend).unwrap();
    let xt1 = Tensor::from_slice_on([1, 3, h, w], &rgb1, &backend).unwrap();
    let xf_out0 = xf
        .run_with_workspace(&[("images", OnnxValue::Float(xt0))], &backend, &mut xf_ws)
        .expect("xfeat img0");
    let xf_out1 = xf
        .run_with_workspace(&[("images", OnnxValue::Float(xt1))], &backend, &mut xf_ws)
        .expect("xfeat img1");
    eprintln!(
        "[xfeat.onnx] outputs={:?}",
        xf_out0
            .iter()
            .map(|(n, v)| (n.as_str(), v.shape()))
            .collect::<Vec<_>>()
    );
    let xk0 = xf_out0
        .iter()
        .find(|(n, _)| n == "keypoints")
        .unwrap()
        .1
        .to_f32_vec(&backend)
        .unwrap();
    let xd0 = xf_out0
        .iter()
        .find(|(n, _)| n == "descriptors")
        .unwrap()
        .1
        .to_f32_vec(&backend)
        .unwrap();
    let xk1 = xf_out1
        .iter()
        .find(|(n, _)| n == "keypoints")
        .unwrap()
        .1
        .to_f32_vec(&backend)
        .unwrap();
    let xd1 = xf_out1
        .iter()
        .find(|(n, _)| n == "descriptors")
        .unwrap()
        .1
        .to_f32_vec(&backend)
        .unwrap();
    assert!(!xk0.is_empty() && xd0.iter().all(|v| v.is_finite()));

    // 4. XFeat matching.onnx (V1.0.0, XFeat-ONNX)
    let mt_bytes = std::fs::read(cache_path("matching.onnx")).expect("matching.onnx");
    let mt = OnnxModel::<MoiraiBackend>::from_bytes(&mt_bytes).expect("load matching.onnx");
    let mut mt_ws = OnnxWorkspace::new();
    let xn0 = xk0.len() / 2;
    let xn1 = xk1.len() / 2;
    let mt_out = mt
        .run_with_workspace(
            &[
                (
                    "kpts0",
                    OnnxValue::Float(Tensor::from_slice_on([xn0, 2], &xk0, &backend).unwrap()),
                ),
                (
                    "feats0",
                    OnnxValue::Float(Tensor::from_slice_on([xn0, 64], &xd0, &backend).unwrap()),
                ),
                (
                    "kpts1",
                    OnnxValue::Float(Tensor::from_slice_on([xn1, 2], &xk1, &backend).unwrap()),
                ),
                (
                    "feats1",
                    OnnxValue::Float(Tensor::from_slice_on([xn1, 64], &xd1, &backend).unwrap()),
                ),
            ],
            &backend,
            &mut mt_ws,
        )
        .expect("matching.onnx forward");
    let mk0 = mt_out
        .iter()
        .find(|(n, _)| n == "mkpts0")
        .unwrap()
        .1
        .to_f32_vec(&backend)
        .unwrap();
    let mk1 = mt_out
        .iter()
        .find(|(n, _)| n == "mkpts1")
        .unwrap()
        .1
        .to_f32_vec(&backend)
        .unwrap();
    let nm = mk0.len() / 2;
    let mut xf_acc = 0usize;
    let mut xf_neg_acc = 0usize;
    let mut xf_yx_acc = 0usize;
    for i in 0..nm {
        let dx = mk1[2 * i] - mk0[2 * i];
        let dy = mk1[2 * i + 1] - mk0[2 * i + 1];
        if (dx - exp_dx).abs() <= 2.0 && (dy - exp_dy).abs() <= 2.0 {
            xf_acc += 1;
        }
        if (dx + exp_dx).abs() <= 2.0 && (dy + exp_dy).abs() <= 2.0 {
            xf_neg_acc += 1;
        }
        if (dx - exp_dy).abs() <= 2.0 && (dy - exp_dx).abs() <= 2.0 {
            xf_yx_acc += 1;
        }
        if i < 8 {
            eprintln!(
                "  XF match {i}: ({:.1},{:.1})->({:.1},{:.1}) d=({dx:.1},{dy:.1})",
                mk0[2 * i],
                mk0[2 * i + 1],
                mk1[2 * i],
                mk1[2 * i + 1]
            );
        }
    }
    eprintln!(
        "[matching.onnx] outputs={:?} shift(+{exp_dx},+{exp_dy})={xf_acc}/{nm} neg={xf_neg_acc}/{nm} swapped={xf_yx_acc}/{nm}",
        mt_out
            .iter()
            .map(|(n, v)| (n.as_str(), v.shape()))
            .collect::<Vec<_>>()
    );
    eprintln!(
        "[xfeat.onnx] first 3 kpts: {:?}",
        xk0.chunks_exact(2).take(3).collect::<Vec<_>>()
    );
    assert!(nm > 0);
}
