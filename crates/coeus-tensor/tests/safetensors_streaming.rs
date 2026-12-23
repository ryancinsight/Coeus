#![expect(
    clippy::unwrap_used,
    reason = "test assertions surface failures immediately by design"
)]

use coeus_core::MoiraiBackend;
use coeus_tensor::{
    inspect_safetensors, load_safetensors, save_safetensors, StateDict, StateLimits, Tensor,
    Transpose,
};
use eunomia::{Bf16, F16};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::PathBuf;

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "coeus_safetensors_streaming_{}_{}",
        std::process::id(),
        name
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn streaming_save_and_scratch_load_roundtrip_f32_bf16_f16() {
    let dir = temp_dir("multi_dtype");

    // Multi-tensor F32 state with varying sizes and a non-contiguous transposed view.
    let f32_path = dir.join("model_f32.safetensors");
    let mut state = StateDict::<f32, MoiraiBackend>::new();
    let small = vec![1.0_f32, -2.5, 0.25];
    let large: Vec<f32> = (0..1024).map(|i| (i as f32) * 0.03125 - 16.0).collect();
    let mat_raw: Vec<f32> = (0..12).map(|i| (i as f32) * 0.5).collect();
    let mat_t = Tensor::<f32, MoiraiBackend>::from_slice([3, 4], &mat_raw)
        .unwrap()
        .transpose();
    state.insert("a_small", Tensor::from_slice([3], &small).unwrap());
    state.insert("z_large", Tensor::from_slice([32, 32], &large).unwrap());
    state.insert("m_transposed", mat_t.clone());

    let mut meta = BTreeMap::new();
    meta.insert("format".to_owned(), "streaming".to_owned());
    save_safetensors(&state, &f32_path, Some(meta)).unwrap();

    let header = inspect_safetensors(&f32_path, StateLimits::default()).unwrap();
    assert_eq!(header.tensors["a_small"].dtype, "F32");
    assert_eq!(header.tensors["m_transposed"].shape, vec![4, 3]);
    assert_eq!(header.tensors["z_large"].dtype, "F32");

    let loaded = load_safetensors::<f32, MoiraiBackend>(&f32_path, StateLimits::default()).unwrap();
    assert_eq!(loaded.get("a_small").unwrap().as_slice(), small.as_slice());
    assert_eq!(loaded.get("z_large").unwrap().as_slice(), large.as_slice());
    let expected_t = mat_t.to_contiguous().unwrap();
    assert_eq!(
        loaded.get("m_transposed").unwrap().as_slice(),
        expected_t.as_slice()
    );

    // BF16 roundtrip (varying sizes to exercise scratch growth + reuse).
    let bf16_path = dir.join("model_bf16.safetensors");
    let mut bf_state = StateDict::<Bf16, MoiraiBackend>::new();
    let bf_vals: Vec<Bf16> = [1.0, -2.0, 0.5, 3.25, -4.5, 0.125]
        .into_iter()
        .map(Bf16::from_f64)
        .collect();
    bf_state.insert("first", Tensor::from_slice([6], &bf_vals).unwrap());
    bf_state.insert("second", Tensor::from_slice([2], &bf_vals[..2]).unwrap());
    save_safetensors(&bf_state, &bf16_path, None).unwrap();

    let bf_loaded =
        load_safetensors::<f32, MoiraiBackend>(&bf16_path, StateLimits::default()).unwrap();
    assert_eq!(
        bf_loaded.get("first").unwrap().as_slice(),
        &[1.0, -2.0, 0.5, 3.25, -4.5, 0.125]
    );
    assert_eq!(bf_loaded.get("second").unwrap().as_slice(), &[1.0, -2.0]);

    // F16 roundtrip.
    let f16_path = dir.join("model_f16.safetensors");
    let mut f16_state = StateDict::<F16, MoiraiBackend>::new();
    let f16_vals: Vec<F16> = [1.5, -0.25, 4.0, -8.5]
        .into_iter()
        .map(F16::from_f64)
        .collect();
    f16_state.insert("big", Tensor::from_slice([4], &f16_vals).unwrap());
    f16_state.insert("tiny", Tensor::from_slice([1], &f16_vals[..1]).unwrap());
    save_safetensors(&f16_state, &f16_path, None).unwrap();

    let f16_loaded =
        load_safetensors::<f32, MoiraiBackend>(&f16_path, StateLimits::default()).unwrap();
    assert_eq!(
        f16_loaded.get("big").unwrap().as_slice(),
        &[1.5, -0.25, 4.0, -8.5]
    );
    assert_eq!(f16_loaded.get("tiny").unwrap().as_slice(), &[1.5]);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn load_safetensors_reads_out_of_order_header_offsets_sequentially() {
    let dir = temp_dir("out_of_order");
    let path = dir.join("unordered.safetensors");

    // Header alphabetically puts "a_second" after "z_first" in file byte order.
    let header_json = serde_json::json!({
        "a_second": { "dtype": "F32", "shape": [2], "data_offsets": [8, 16] },
        "z_first":  { "dtype": "F32", "shape": [2], "data_offsets": [0, 8] }
    });
    let header_bytes = serde_json::to_vec(&header_json).unwrap();
    let mut file = std::fs::File::create(&path).unwrap();
    file.write_all(&(header_bytes.len() as u64).to_le_bytes())
        .unwrap();
    file.write_all(&header_bytes).unwrap();
    for v in [10.0_f32, 20.0, 30.0, 40.0] {
        file.write_all(&v.to_le_bytes()).unwrap();
    }
    drop(file);

    let loaded = load_safetensors::<f32, MoiraiBackend>(&path, StateLimits::default()).unwrap();
    assert_eq!(loaded.get("z_first").unwrap().as_slice(), &[10.0, 20.0]);
    assert_eq!(loaded.get("a_second").unwrap().as_slice(), &[30.0, 40.0]);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn save_safetensors_handles_prefix_and_offset_slice_views() {
    let dir = temp_dir("slices");
    let path = dir.join("slices.safetensors");
    let base_data: Vec<f32> = (0..12).map(|i| (i as f32) + 1.0).collect();
    let base = Tensor::<f32, MoiraiBackend>::from_slice([4, 3], &base_data).unwrap();

    let mut state = StateDict::<f32, MoiraiBackend>::new();
    state.insert("prefix", base.slice(&[(0, 2), (0, 3)]));
    state.insert("offset", base.slice(&[(1, 3), (0, 3)]));
    save_safetensors(&state, &path, None).unwrap();

    let loaded = load_safetensors::<f32, MoiraiBackend>(&path, StateLimits::default()).unwrap();
    assert_eq!(
        loaded.get("prefix").unwrap().as_slice(),
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    );
    assert_eq!(
        loaded.get("offset").unwrap().as_slice(),
        &[4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
    );

    let _ = std::fs::remove_dir_all(&dir);
}
