// CudaBackend SDP attention parity differential tests.
//
// Every case exercises provider-owned Hephaestus kernels and asserts
// element-wise agreement with `SequentialBackend` within a derived tolerance.
// Skipped unless a live CUDA device/context exists.

use coeus_core::SequentialBackend;
use coeus_cuda::CudaBackend;
use coeus_ops::{scaled_dot_product_attention, scaled_dot_product_attention_backward};
use coeus_tensor::Tensor;

const BATCH: usize = 2;
const SEQ_Q: usize = 3;
const SEQ_K: usize = 4;
const D_K: usize = 5;
const D_V: usize = 3;

/// Accumulating-op tolerance: softmax (libm `expf` vs device `expf`) plus f32
/// dot-product roundoff over `d_k`/`seq_k`. The fma-based device dots match the
/// CPU `dot_slice` order, so the dominant term is the ~1e-6 relative `expf`
/// difference; 1e-3 is the reduction-order-sensitive bound shared with conv.
const TOL: f32 = 1e-3;

fn backends() -> Option<(SequentialBackend, CudaBackend)> {
    if !crate::availability::device_available() {
        return None;
    }
    Some((SequentialBackend::new(), CudaBackend::new()))
}

fn assert_close(label: &str, actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (index, (&got, &want)) in actual.iter().zip(expected).enumerate() {
        let tol =
            eunomia::CloseTolerance::from(eunomia::Tol::abs(f64::from(TOL * (1.0 + want.abs()))));
        if eunomia::CloseComparable::check_close(got, want, tol).is_err() {
            eunomia::assert_close!(&format!("{label}[{index}]"), got, want, tol);
        }
    }
}

fn inputs() -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let query = (0..BATCH * SEQ_Q * D_K)
        .map(|i| ((i as f32 + 1.0) * 0.125).sin())
        .collect();
    let key = (0..BATCH * SEQ_K * D_K)
        .map(|i| ((i as f32 + 3.0) * 0.09375).cos())
        .collect();
    let value = (0..BATCH * SEQ_K * D_V)
        .map(|i| (i as f32 % 7.0 - 3.0) * 0.25)
        .collect();
    let grad_out = (0..BATCH * SEQ_Q * D_V)
        .map(|i| (i as f32 % 5.0 - 2.0) * 0.375)
        .collect();
    (query, key, value, grad_out)
}

fn run_forward_case(is_causal: bool, label: &str) {
    let Some((seq, cuda)) = backends() else {
        return;
    };
    let (q, k, v, _) = inputs();
    let scale = 0.5f32;

    let q_cpu = Tensor::<f32, SequentialBackend>::from_slice([BATCH, SEQ_Q, D_K], &q)
        .expect("invariant: test backend operation succeeds");
    let k_cpu = Tensor::<f32, SequentialBackend>::from_slice([BATCH, SEQ_K, D_K], &k)
        .expect("invariant: test backend operation succeeds");
    let v_cpu = Tensor::<f32, SequentialBackend>::from_slice([BATCH, SEQ_K, D_V], &v)
        .expect("invariant: test backend operation succeeds");

    let q_g = q_cpu
        .to_backend_on(&seq, &cuda)
        .expect("invariant: test backend transfer succeeds");
    let k_g = k_cpu
        .to_backend_on(&seq, &cuda)
        .expect("invariant: test backend transfer succeeds");
    let v_g = v_cpu
        .to_backend_on(&seq, &cuda)
        .expect("invariant: test backend transfer succeeds");

    let (out_cpu, aw_cpu) =
        scaled_dot_product_attention(&q_cpu, &k_cpu, &v_cpu, None, is_causal, scale, &seq)
            .expect("CPU attention forward must succeed");
    let (out_g, aw_g) =
        scaled_dot_product_attention(&q_g, &k_g, &v_g, None, is_causal, scale, &cuda)
            .expect("CUDA attention forward must succeed");

    let out_g = out_g
        .to_backend_on(&cuda, &seq)
        .expect("invariant: test backend transfer succeeds");
    let aw_g = aw_g
        .to_backend_on(&cuda, &seq)
        .expect("invariant: test backend transfer succeeds");

    assert_eq!(out_g.shape(), out_cpu.shape());
    assert_eq!(aw_g.shape(), aw_cpu.shape());
    assert_close(
        &format!("{label}_out"),
        out_g.as_slice(),
        out_cpu.as_slice(),
    );
    assert_close(
        &format!("{label}_weights"),
        aw_g.as_slice(),
        aw_cpu.as_slice(),
    );
}

#[test]
fn test_cuda_attention_forward_nomask() {
    run_forward_case(false, "attn_fwd_nomask");
}

#[test]
fn test_cuda_attention_forward_causal() {
    run_forward_case(true, "attn_fwd_causal");
}

#[test]
fn test_cuda_attention_forward_preserves_native_f64() {
    let Some((seq, cuda)) = backends() else {
        return;
    };
    let query = Tensor::<f64, SequentialBackend>::from_slice([1, 2, 2], &[0.25, -0.5, 0.75, 0.125])
        .expect("invariant: test backend operation succeeds");
    let key = Tensor::<f64, SequentialBackend>::from_slice(
        [1, 3, 2],
        &[0.5, 0.25, -0.75, 1.0, 0.125, -0.25],
    )
    .expect("invariant: test backend operation succeeds");
    let value = Tensor::<f64, SequentialBackend>::from_slice(
        [1, 3, 2],
        &[1.0, -1.0, 0.5, 0.25, -0.75, 0.125],
    )
    .expect("invariant: test backend operation succeeds");
    let query_cuda = query
        .to_backend_on(&seq, &cuda)
        .expect("invariant: test backend transfer succeeds");
    let key_cuda = key
        .to_backend_on(&seq, &cuda)
        .expect("invariant: test backend transfer succeeds");
    let value_cuda = value
        .to_backend_on(&seq, &cuda)
        .expect("invariant: test backend transfer succeeds");

    let (expected, _) = scaled_dot_product_attention(&query, &key, &value, None, false, 0.5, &seq)
        .expect("CPU f64 attention forward must succeed");
    let (actual, _) =
        scaled_dot_product_attention(&query_cuda, &key_cuda, &value_cuda, None, false, 0.5, &cuda)
            .expect("CUDA f64 attention forward must succeed");
    let actual = actual
        .to_backend_on(&cuda, &seq)
        .expect("invariant: test backend transfer succeeds");

    for (index, (&got, &want)) in actual
        .as_slice()
        .iter()
        .zip(expected.as_slice())
        .enumerate()
    {
        let tolerance = 1024.0 * f64::EPSILON * (1.0 + want.abs());
        assert!(
            (got - want).abs() <= tolerance,
            "f64 attention output[{index}]: got {got}, expected {want}, tolerance {tolerance}",
        );
    }
}

fn run_masked_case(is_causal: bool, label: &str) {
    // One mask row broadcasts across both execution batches through the
    // provider's grouped keep-mask contract.
    let Some((seq, cuda)) = backends() else {
        return;
    };
    let (q, k, v, _) = inputs();
    let mask = vec![1.0f32, 1.0, 0.0, 1.0];
    let scale = 0.5f32;

    let q_cpu = Tensor::<f32, SequentialBackend>::from_slice([BATCH, SEQ_Q, D_K], &q)
        .expect("invariant: test backend operation succeeds");
    let k_cpu = Tensor::<f32, SequentialBackend>::from_slice([BATCH, SEQ_K, D_K], &k)
        .expect("invariant: test backend operation succeeds");
    let v_cpu = Tensor::<f32, SequentialBackend>::from_slice([BATCH, SEQ_K, D_V], &v)
        .expect("invariant: test backend operation succeeds");
    let m_cpu = Tensor::<f32, SequentialBackend>::from_slice([1, SEQ_K], &mask)
        .expect("invariant: test backend operation succeeds");

    let q_g = q_cpu
        .to_backend_on(&seq, &cuda)
        .expect("invariant: test backend transfer succeeds");
    let k_g = k_cpu
        .to_backend_on(&seq, &cuda)
        .expect("invariant: test backend transfer succeeds");
    let v_g = v_cpu
        .to_backend_on(&seq, &cuda)
        .expect("invariant: test backend transfer succeeds");
    let m_g = m_cpu
        .to_backend_on(&seq, &cuda)
        .expect("invariant: test backend transfer succeeds");

    let (out_cpu, aw_cpu) =
        scaled_dot_product_attention(&q_cpu, &k_cpu, &v_cpu, Some(&m_cpu), is_causal, scale, &seq)
            .expect("CPU masked attention forward must succeed");
    let (out_g, aw_g) =
        scaled_dot_product_attention(&q_g, &k_g, &v_g, Some(&m_g), is_causal, scale, &cuda)
            .expect("CUDA masked attention forward must succeed");

    let out_g = out_g
        .to_backend_on(&cuda, &seq)
        .expect("invariant: test backend transfer succeeds");
    let aw_g = aw_g
        .to_backend_on(&cuda, &seq)
        .expect("invariant: test backend transfer succeeds");
    assert_close(
        &format!("{label}_out"),
        out_g.as_slice(),
        out_cpu.as_slice(),
    );
    assert_close(
        &format!("{label}_weights"),
        aw_g.as_slice(),
        aw_cpu.as_slice(),
    );
}

#[test]
fn test_cuda_attention_forward_masked() {
    run_masked_case(false, "attn_masked");
}

#[test]
fn test_cuda_attention_forward_masked_causal() {
    run_masked_case(true, "attn_masked_causal");
}

#[test]
fn test_cuda_attention_backward() {
    let Some((seq, cuda)) = backends() else {
        return;
    };
    let (q, k, v, go) = inputs();
    let scale = 0.25f32;

    let q_cpu = Tensor::<f32, SequentialBackend>::from_slice([BATCH, SEQ_Q, D_K], &q)
        .expect("invariant: test backend operation succeeds");
    let k_cpu = Tensor::<f32, SequentialBackend>::from_slice([BATCH, SEQ_K, D_K], &k)
        .expect("invariant: test backend operation succeeds");
    let v_cpu = Tensor::<f32, SequentialBackend>::from_slice([BATCH, SEQ_K, D_V], &v)
        .expect("invariant: test backend operation succeeds");
    let go_cpu = Tensor::<f32, SequentialBackend>::from_slice([BATCH, SEQ_Q, D_V], &go)
        .expect("invariant: test backend operation succeeds");

    let q_g = q_cpu
        .to_backend_on(&seq, &cuda)
        .expect("invariant: test backend transfer succeeds");
    let k_g = k_cpu
        .to_backend_on(&seq, &cuda)
        .expect("invariant: test backend transfer succeeds");
    let v_g = v_cpu
        .to_backend_on(&seq, &cuda)
        .expect("invariant: test backend transfer succeeds");
    let go_g = go_cpu
        .to_backend_on(&seq, &cuda)
        .expect("invariant: test backend transfer succeeds");

    // Stored attention weights from the forward pass feed the backward.
    let (_, aw_cpu) =
        scaled_dot_product_attention(&q_cpu, &k_cpu, &v_cpu, None, false, scale, &seq)
            .expect("CPU attention forward must succeed");
    let (_, aw_g) = scaled_dot_product_attention(&q_g, &k_g, &v_g, None, false, scale, &cuda)
        .expect("CUDA attention forward must succeed");

    let mut gq_cpu = Tensor::<f32, SequentialBackend>::zeros_on([BATCH, SEQ_Q, D_K], &seq)
        .expect("invariant: test backend operation succeeds");
    let mut gk_cpu = Tensor::<f32, SequentialBackend>::zeros_on([BATCH, SEQ_K, D_K], &seq)
        .expect("invariant: test backend operation succeeds");
    let mut gv_cpu = Tensor::<f32, SequentialBackend>::zeros_on([BATCH, SEQ_K, D_V], &seq)
        .expect("invariant: test backend operation succeeds");
    scaled_dot_product_attention_backward(
        &go_cpu,
        &q_cpu,
        &k_cpu,
        &v_cpu,
        &aw_cpu,
        scale,
        Some(&mut gq_cpu),
        Some(&mut gk_cpu),
        Some(&mut gv_cpu),
        &seq,
    )
    .expect("CPU attention backward must succeed");

    let mut gq_g = Tensor::<f32, CudaBackend>::zeros_on([BATCH, SEQ_Q, D_K], &cuda)
        .expect("invariant: test backend operation succeeds");
    let mut gk_g = Tensor::<f32, CudaBackend>::zeros_on([BATCH, SEQ_K, D_K], &cuda)
        .expect("invariant: test backend operation succeeds");
    let mut gv_g = Tensor::<f32, CudaBackend>::zeros_on([BATCH, SEQ_K, D_V], &cuda)
        .expect("invariant: test backend operation succeeds");
    scaled_dot_product_attention_backward(
        &go_g,
        &q_g,
        &k_g,
        &v_g,
        &aw_g,
        scale,
        Some(&mut gq_g),
        Some(&mut gk_g),
        Some(&mut gv_g),
        &cuda,
    )
    .expect("CUDA attention backward must succeed");

    assert_close(
        "attn_bwd_grad_q",
        gq_g.to_backend_on(&cuda, &seq)
            .expect("invariant: test backend transfer succeeds")
            .as_slice(),
        gq_cpu.as_slice(),
    );
    assert_close(
        "attn_bwd_grad_k",
        gk_g.to_backend_on(&cuda, &seq)
            .expect("invariant: test backend transfer succeeds")
            .as_slice(),
        gk_cpu.as_slice(),
    );
    assert_close(
        "attn_bwd_grad_v",
        gv_g.to_backend_on(&cuda, &seq)
            .expect("invariant: test backend transfer succeeds")
            .as_slice(),
        gv_cpu.as_slice(),
    );
}
