//! Full-model measurements and workspace state checks.
use super::{
    fixture::{Fixture, Manifest},
    parity, trace,
};
use coeus_core::{
    Backend, CpuAddressableStorage, CpuAddressableStorageMut, MoiraiBackend, SequentialBackend,
};
use coeus_nn::onnx::{OnnxModel, OnnxValue, OnnxWorkspace};
use coeus_ops::BackendOps;
use coeus_tensor::Tensor;

use std::{fs, path::Path, time::Instant};
use tracing::info_span;

fn bench_model<B>(
    label: &str,
    backend_name: &str,
    model: &OnnxModel<B>,
    fixture: &Fixture,
    backend: &B,
    load_ms: f64,
) -> String
where
    B: BackendOps<f32> + Backend + Default,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + CpuAddressableStorageMut<f32>,
{
    let _model = info_span!("inference", label, backend_name).entered();
    let [input_name] = model.input_names() else {
        panic!("expected a single graph input")
    };
    let names = model.output_names();
    let input = |data: &[f32]| {
        [(
            input_name.as_str(),
            OnnxValue::Float(
                Tensor::from_slice_on(fixture.input.shape.clone(), data, backend)
                    .expect("input tensor"),
            ),
        )]
    };
    let inputs = info_span!("arrange").in_scope(|| input(&fixture.input.values));
    let mut errors = parity::Errors::default();
    let mut verify = |outputs| {
        info_span!("assert").in_scope(|| {
            errors.include(check(names, &outputs, &fixture.outputs, backend));
        })
    };
    for run in 0..2 {
        verify(info_span!("act", run).in_scope(|| model.run(&inputs, backend).expect("warmup")));
    }
    let mut workspace = OnnxWorkspace::new();
    let mut times = [0.; 10];
    for (run, time) in times.iter_mut().enumerate() {
        let outputs = info_span!("act", run).in_scope(|| {
            let start = Instant::now();
            let outputs = model
                .run_with_workspace(&inputs, backend, &mut workspace)
                .expect("workspace inference");
            *time = start.elapsed().as_secs_f64() * 1000.;
            outputs
        });
        verify(outputs);
    }

    // A -> B -> A exercises the same workspace without changing the timed workload.
    let alternate = info_span!("arrange").in_scope(|| {
        let mut data = fixture.input.values.clone();
        data.reverse();
        input(&data)
    });
    let (fresh, reused) = info_span!("act").in_scope(|| {
        (
            model.run(&alternate, backend).expect("fresh alternate"),
            model
                .run_with_workspace(&alternate, backend, &mut workspace)
                .expect("reuse alternate"),
        )
    });
    info_span!("assert")
        .in_scope(|| check_transition(names, &fresh, &reused, &fixture.outputs, backend));
    verify(info_span!("act").in_scope(|| {
        model
            .run_with_workspace(&inputs, backend, &mut workspace)
            .expect("restore original")
    }));

    times.sort_by(f64::total_cmp);
    let median = (times[4] + times[5]) / 2.;
    format!("[{label} | {backend_name}] load={load_ms:.2}ms ws_med={median:.2}ms min={:.2}ms max={:.2}ms cv2={:.2}ms ({:.2}x) max_abs={:.3e} max_scaled={:.3e}",
        times[0],times[9],fixture.median,median/fixture.median,errors.absolute,errors.scaled)
}

#[test]
#[ignore = "requires COEUS_ONNX_MODELS_DIR and COEUS_ONNX_REF_DIR"]
fn real_models_parity_and_latency() {
    let _guard = trace();
    let models_dir = std::env::var("COEUS_ONNX_MODELS_DIR").expect("COEUS_ONNX_MODELS_DIR");
    let ref_dir = std::env::var("COEUS_ONNX_REF_DIR").expect("COEUS_ONNX_REF_DIR");
    let dir = Path::new(&ref_dir);
    let mut summaries = Vec::new();
    for (label, file) in [
        ("yunet", "face_detection_yunet_2026may.onnx"),
        ("facemesh", "face_mesh_468.onnx"),
    ] {
        let (manifest, bytes) = info_span!("arrange", label).in_scope(|| {
            let text = fs::read_to_string(dir.join(format!("{label}.tsv"))).expect("manifest");
            (
                Manifest::parse(&text).expect("invalid reference manifest"),
                fs::read(Path::new(&models_dir).join(file)).expect("model"),
            )
        });
        let start = Instant::now();
        let sequential =
            OnnxModel::<SequentialBackend>::from_bytes(&bytes).expect("sequential model");
        let sequential_ms = start.elapsed().as_secs_f64() * 1000.;
        let start = Instant::now();
        let parallel = OnnxModel::<MoiraiBackend>::from_bytes(&bytes).expect("parallel model");
        let parallel_ms = start.elapsed().as_secs_f64() * 1000.;
        assert_eq!(sequential.output_names(), parallel.output_names());
        let fixture = manifest.load(dir, sequential.output_names());
        summaries.push(bench_model(
            label,
            "sequential",
            &sequential,
            &fixture,
            &SequentialBackend::new(),
            sequential_ms,
        ));
        summaries.push(bench_model(
            label,
            "moirai",
            &parallel,
            &fixture,
            &MoiraiBackend::new(),
            parallel_ms,
        ));
    }
    for summary in summaries {
        tracing::info!(%summary,"validated ONNX parity and latency");
    }
}

use super::{
    fixture::Array,
    parity::{compare, Errors},
};
use coeus_core::ComputeBackend;
type Outputs<B> = Vec<(String, OnnxValue<B>)>;

/// The executor promises graph order. Check names before indexing references.
/// Output tensors on these CPU backends borrow logical storage when contiguous.
fn check<B: ComputeBackend>(
    names: &[String],
    outputs: &Outputs<B>,
    expected: &[Array],
    backend: &B,
) -> Errors
where
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32>,
{
    assert_eq!(outputs.len(), names.len());
    assert_eq!(expected.len(), names.len());
    let mut errors = Errors::default();
    for ((name, (actual, value)), reference) in names.iter().zip(outputs).zip(expected) {
        assert_eq!(actual, name, "unexpected output order or name");
        assert_eq!(value.shape(), reference.shape, "shape of {name}");
        let values = value
            .as_float()
            .expect("fixture requires float output")
            .host_cow_on(backend)
            .expect("logical output");
        errors
            .include(compare(&values, &reference.values).unwrap_or_else(|e| panic!("{name}: {e}")));
    }
    errors
}

/// Fresh execution is a state oracle only. The same backend, graph and input
/// must produce identical bits with a recycled workspace. At least one output
/// must fall outside the original tolerance so replaying old data cannot pass.
fn check_transition<B: ComputeBackend>(
    names: &[String],
    fresh: &Outputs<B>,
    reused: &Outputs<B>,
    original: &[Array],
    backend: &B,
) where
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32>,
{
    assert_eq!(fresh.len(), names.len());
    assert_eq!(reused.len(), names.len());
    let mut changed = false;
    for (i, name) in names.iter().enumerate() {
        let (first, expected) = &fresh[i];
        let (second, got) = &reused[i];
        assert_eq!(first, name);
        assert_eq!(second, name);
        assert_eq!(expected.shape(), original[i].shape);
        assert_eq!(got.shape(), expected.shape());
        let expected = expected
            .as_float()
            .expect("float output")
            .host_cow_on(backend)
            .expect("fresh output");
        let actual = got
            .as_float()
            .expect("float output")
            .host_cow_on(backend)
            .expect("reused output");
        assert_eq!(expected.len(), original[i].values.len());
        assert_eq!(actual.len(), expected.len());
        for (j, (&a, &b)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(b.is_finite(), "{name}[{j}] nonfinite");
            assert_eq!(a.to_bits(), b.to_bits(), "{name}[{j}] stale output");
        }
        changed |= compare(&expected, &original[i].values).is_err();
    }
    assert!(changed, "alternate input did not discriminate stale output");
}
