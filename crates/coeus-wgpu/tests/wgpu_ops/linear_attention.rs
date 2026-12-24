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
                    match idx % 4 {
                        0 => f32::NAN,
                        1 => f32::INFINITY,
                        2 => f32::NEG_INFINITY,
                        _ => 42.0 + seed * 5.0,
                    }
                };
            }
        }
    }
    data
}

fn verify_unit_lower_and_max_identity_error(a: &[f32], t: &[f32], batch: usize, n: usize) -> f64 {
    let mut max_err = 0.0_f64;
    for b in 0..batch {
        let base = b * n * n;
        for r in 0..n {
            for c in 0..n {
                let tv = t[base + r * n + c];
                assert!(
                    tv.is_finite(),
                    "non-finite output at (b={b}, r={r}, c={c}): {tv}"
                );
                if c == r {
                    assert_eq!(
                        tv, 1.0,
                        "expected exact unit diagonal at (b={b}, r={r}), got {tv}"
                    );
                } else if c > r {
                    assert_eq!(
                        tv, 0.0,
                        "expected exact zero strict-upper at (b={b}, r={r}, c={c}), got {tv}"
                    );
                }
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
                assert!(
                    acc.is_finite(),
                    "non-finite L*T product at (b={b}, r={r}, c={c}): {acc}"
                );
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

    for (batch, n, tol) in [
        (2, 1, 1e-6),
        (2, 4, 1e-5),
        (2, 17, 1e-4),
        (2, 32, 1e-4),
        (1, 64, 5e-4),
    ] {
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

        let err = verify_unit_lower_and_max_identity_error(&host_a, &host_t, batch, n);
        assert!(
            err < tol,
            "WGPU f32 L*T != I for batch={batch}, n={n}: max_err={err} >= tol={tol}"
        );
    }

    // Zero-dim cases must return empty Ok buffer.
    // SAFETY: zero-length buffer requires no initialization.
    let empty = unsafe { backend.allocate::<f32>(0) }.expect("allocate empty f32 buffer");
    for (batch, n) in [(0, 4), (3, 0), (0, 0)] {
        let out = backend
            .try_invert_unit_lower_tri_storage(&empty, batch, n)
            .expect("WgpuBackend must expose hook")
            .expect("zero-dim inversion must succeed");
        assert_eq!(out.len(), 0);
    }

    // (batch=0, n=65) rejected before zero-dim early return.
    assert!(matches!(
        backend
            .try_invert_unit_lower_tri_storage(&empty, 0, 65)
            .expect("WgpuBackend must expose hook"),
        Err(ref err) if err.to_string().contains("64")
    ));

    // Non-empty buffer with batch=0, n=0, or mismatched length rejected.
    // SAFETY: `copy_to_device` initializes every element before read.
    let mut non_empty =
        unsafe { backend.allocate::<f32>(15) }.expect("allocate non-empty f32 buffer");
    backend
        .copy_to_device(&[0.0_f32; 15], &mut non_empty)
        .expect("upload non-empty f32");
    for (batch, n) in [(0, 4), (3, 0), (1, 4)] {
        assert!(
            backend
                .try_invert_unit_lower_tri_storage(&non_empty, batch, n)
                .expect("WgpuBackend must expose hook")
                .is_err(),
            "expected length-mismatch error for a.len()=15, batch={batch}, n={n}"
        );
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
