//! WGPU fused unit-lower-triangular inversion tests.

use coeus_core::{ComputeBackend, Storage};
use coeus_ops::ElementwiseOps;
use coeus_wgpu::WgpuBackend;

fn make_strict_lower_batch(batch: usize, n: usize, scale: f32) -> Vec<f32> {
    let mut data = vec![0.0_f32; batch * n * n];
    for b in 0..batch {
        for r in 0..n {
            for c in 0..n {
                let idx = (b * n + r) * n + c;
                let seed = ((b * 131 + r * 37 + c * 17) as f32 * 0.27).sin();
                data[idx] = if c < r {
                    seed * scale
                } else {
                    42.0 + seed * 5.0
                };
            }
        }
    }
    data
}

fn max_identity_error(a: &[f32], t: &[f32], batch: usize, n: usize) -> f64 {
    let mut max_err = 0.0_f64;
    for b in 0..batch {
        let base = b * n * n;
        for r in 0..n {
            for c in 0..n {
                let mut acc = 0.0_f64;
                for k in 0..n {
                    let l_rk = if r == k {
                        1.0_f64
                    } else if k < r {
                        f64::from(a[base + r * n + k])
                    } else {
                        0.0_f64
                    };
                    acc += l_rk * f64::from(t[base + k * n + c]);
                }
                let expected = if r == c { 1.0_f64 } else { 0.0_f64 };
                max_err = max_err.max((acc - expected).abs());
            }
        }
    }
    max_err
}

#[test]
fn wgpu_invert_unit_lower_tri_f32_parity_and_boundaries() {
    let backend = WgpuBackend::new();

    for (batch, n, tol) in [(2, 4, 1e-5), (2, 17, 1e-4), (1, 64, 5e-4)] {
        let host_a = make_strict_lower_batch(batch, n, 0.12);
        // SAFETY: `copy_to_device` initializes every element before read.
        let mut dev_a = unsafe { backend.allocate::<f32>(host_a.len()) }
            .expect("allocate f32 input buffer");
        backend
            .copy_to_device(&host_a, &mut dev_a)
            .expect("upload f32 input");

        let dev_t = backend
            .try_invert_unit_lower_tri_storage(&dev_a, batch, n)
            .expect("WgpuBackend must expose try_invert_unit_lower_tri_storage for f32")
            .expect("fused invert_unit_lower_tri f32 dispatch must succeed");

        let mut host_t = vec![0.0_f32; host_a.len()];
        backend
            .copy_to_host(&dev_t, &mut host_t)
            .expect("download f32 output");

        let err = max_identity_error(&host_a, &host_t, batch, n);
        assert!(
            err < tol,
            "WGPU f32 L*T != I for batch={batch}, n={n}: max_err={err} >= tol={tol}"
        );
    }

    // Zero-dim cases must return empty Ok buffer.
    // SAFETY: zero-length buffer requires no initialization.
    let empty = unsafe { backend.allocate::<f32>(0) }.expect("allocate empty f32 buffer");
    for (batch, n) in [(0, 4), (3, 0)] {
        let out = backend
            .try_invert_unit_lower_tri_storage(&empty, batch, n)
            .expect("WgpuBackend must expose hook")
            .expect("zero-dim inversion must succeed");
        assert_eq!(out.len(), 0);
    }

    // n = 65 must return Err.
    // SAFETY: `copy_to_device` initializes every element before read.
    let mut oversized =
        unsafe { backend.allocate::<f32>(65 * 65) }.expect("allocate oversized buffer");
    backend
        .copy_to_device(&vec![0.0_f32; 65 * 65], &mut oversized)
        .expect("upload oversized");
    let err = match backend
        .try_invert_unit_lower_tri_storage(&oversized, 1, 65)
        .expect("WgpuBackend must expose hook")
    {
        Ok(_) => panic!("n = 65 must be rejected"),
        Err(err) => err,
    };
    assert!(
        err.to_string().contains("64"),
        "expected max-64 error message, got: {err}"
    );
}
