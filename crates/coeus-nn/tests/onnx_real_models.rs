//! Opt-in real-model ONNX parity and latency benchmark against `cv2.dnn` reference fixtures.
//!
//! Run with:
//! ```text
//! COEUS_ONNX_MODELS_DIR=/tmp/opensdt-theia-coeus/assets/models/facial \
//! COEUS_ONNX_REF_DIR=/tmp/coeus-onnx-bench \
//! cargo +1.97.0 test --release -p coeus-nn --features onnx --test onnx_real_models -- --ignored --nocapture
//! ```

#![cfg(feature = "onnx")]

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::time::Instant;

use coeus_core::{
    Backend, CpuAddressableStorage, CpuAddressableStorageMut, MoiraiBackend, SequentialBackend,
};
use coeus_nn::onnx::{OnnxModel, OnnxValue};
use coeus_ops::BackendOps;
use coeus_tensor::Tensor;

fn read_f32_file(path: &Path) -> Vec<f32> {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert!(
        bytes.len().is_multiple_of(4),
        "non-f32 byte length in {}",
        path.display()
    );
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

struct RefManifest {
    input_shape: Vec<usize>,
    input_file: String,
    outputs: Vec<(String, Vec<usize>, String)>,
    cv2_median_ms: f64,
}

fn read_manifest(path: &Path) -> RefManifest {
    let text = fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let mut input_shape = Vec::new();
    let mut input_file = String::new();
    let mut outputs = Vec::new();
    let mut cv2_median_ms = 0.0;
    for line in text.lines() {
        let parts: Vec<&str> = line.split('\t').collect();
        match parts.first().copied() {
            Some("input") => {
                input_file = parts[1].to_owned();
                input_shape = parts[2]
                    .split(',')
                    .map(|s| s.parse().expect("dim"))
                    .collect();
            }
            Some("output") => {
                let name = parts[1].to_owned();
                let file = parts[2].to_owned();
                let shape = parts[3]
                    .split(',')
                    .map(|s| s.parse().expect("dim"))
                    .collect();
                outputs.push((name, shape, file));
            }
            Some("cv2_median_ms") => {
                cv2_median_ms = parts[1].parse().expect("ms");
            }
            _ => {}
        }
    }
    RefManifest {
        input_shape,
        input_file,
        outputs,
        cv2_median_ms,
    }
}

#[expect(
    clippy::print_stderr,
    reason = "benchmark test emits parity and latency summary"
)]
fn bench_model<B>(
    label: &str,
    backend_name: &str,
    model_path: &Path,
    ref_dir: &Path,
    manifest_name: &str,
    backend: &B,
    runs: usize,
) where
    B: BackendOps<f32> + Backend + Default,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    let manifest = read_manifest(&ref_dir.join(manifest_name));
    let model_bytes = fs::read(model_path).expect("read model");
    let t_load = Instant::now();
    let model = OnnxModel::<B>::from_bytes(&model_bytes).expect("load model");
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let x_data = read_f32_file(&ref_dir.join(&manifest.input_file));
    let x_tensor = Tensor::from_slice_on(manifest.input_shape.clone(), &x_data, backend)
        .expect("input tensor");
    let in_name = model.input_names()[0].clone();

    // Warmup
    let mut last_outs = Vec::new();
    for _ in 0..2 {
        last_outs = model
            .run(
                &[(in_name.as_str(), OnnxValue::Float(x_tensor.clone()))],
                backend,
            )
            .expect("warmup run");
    }

    // Verify numerical parity vs cv2.dnn reference
    let mut out_map: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::new();
    for (name, val) in last_outs {
        let shape = val.shape().to_vec();
        let data = val.to_f32_vec(backend).expect("output to_f32_vec");
        out_map.insert(name, (shape, data));
    }
    let mut worst_abs = 0.0_f32;
    let mut worst_rel = 0.0_f32;
    let mut worst_name = String::new();
    for (oname, ref_shape, ref_file) in &manifest.outputs {
        let (got_shape, got_data) = out_map
            .get(oname)
            .unwrap_or_else(|| panic!("{label}: missing output '{oname}'"));
        assert_eq!(got_shape, ref_shape, "{label}: shape mismatch on '{oname}'");
        let ref_data = read_f32_file(&ref_dir.join(ref_file));
        assert_eq!(got_data.len(), ref_data.len());
        let mut max_abs = 0.0_f32;
        let mut max_rel = 0.0_f32;
        for (&g, &r) in got_data.iter().zip(ref_data.iter()) {
            let d = (g - r).abs();
            let rel = d / r.abs().max(1.0);
            if !g.is_finite() || d > max_abs {
                max_abs = if g.is_finite() { d } else { f32::INFINITY };
            }
            if !g.is_finite() || rel > max_rel {
                max_rel = if g.is_finite() { rel } else { f32::INFINITY };
            }
        }
        if max_rel > worst_rel {
            worst_rel = max_rel;
            worst_abs = max_abs;
            worst_name.clone_from(oname);
        }
    }

    let mut times_ms = Vec::with_capacity(runs);
    let mut ws = coeus_nn::onnx::OnnxWorkspace::new();
    for _ in 0..runs {
        let t0 = Instant::now();
        let _ = model
            .run_with_workspace(
                &[(in_name.as_str(), OnnxValue::Float(x_tensor.clone()))],
                backend,
                &mut ws,
            )
            .expect("timed workspace run");
        times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    times_ms.sort_by(f64::total_cmp);
    let med = times_ms[times_ms.len() / 2];
    let min = times_ms[0];
    let max = times_ms[times_ms.len() - 1];
    eprintln!(
        "[{label:8} | {backend_name:10}] load={load_ms:6.2}ms  ws_med={med:6.2}ms  min={min:6.2}ms  max={max:6.2}ms  cv2={:.2}ms ({:.2}x)  max_abs={worst_abs:.3e}  max_rel={worst_rel:.3e} ({worst_name})",
        manifest.cv2_median_ms,
        med / manifest.cv2_median_ms.max(1e-9),
    );
    assert!(
        worst_rel < 1e-4,
        "{label} ({backend_name}): max_rel {worst_rel:.3e} (max_abs {worst_abs:.3e}) on '{worst_name}' exceeds 1e-4"
    );
}

#[test]
#[ignore = "requires COEUS_ONNX_MODELS_DIR and COEUS_ONNX_REF_DIR"]
fn real_models_parity_and_latency() {
    let models_dir = std::env::var("COEUS_ONNX_MODELS_DIR").expect("COEUS_ONNX_MODELS_DIR");
    let ref_dir = std::env::var("COEUS_ONNX_REF_DIR").expect("COEUS_ONNX_REF_DIR");
    let models_path = Path::new(&models_dir);
    let ref_path = Path::new(&ref_dir);

    let seq = SequentialBackend::new();
    let moi = MoiraiBackend::new();

    for (label, model_file, manifest) in [
        ("yunet", "face_detection_yunet_2026may.onnx", "yunet.tsv"),
        ("facemesh", "face_mesh_468.onnx", "facemesh.tsv"),
    ] {
        let mp = models_path.join(model_file);
        bench_model(label, "sequential", &mp, ref_path, manifest, &seq, 10);
        bench_model(label, "moirai", &mp, ref_path, manifest, &moi, 10);
    }
}
