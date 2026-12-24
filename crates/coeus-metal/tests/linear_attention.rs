//! Metal fused unit-lower-triangular inversion tests.

#![cfg(target_os = "macos")]

use coeus_accelerator::HephaestusBackend;
use coeus_core::{ComputeBackend, Storage};
use coeus_metal::MetalProvider;
use coeus_ops::ElementwiseOps;
use eunomia::F16;

type Backend = HephaestusBackend<MetalProvider>;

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
                    // Alternating NaN, +Inf, -Inf, and finite garbage on diagonal and
                    // strict-upper entries to verify the kernel strictly ignores them.
                    match idx % 4 {
                        0 => f32::NAN,
                        1 => f32::INFINITY,
                        2 => f32::NEG_INFINITY,
                        _ => 99.0 + seed * 10.0,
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
fn metal_invert_unit_lower_tri_f32_parity_and_boundaries() {
    let backend = Backend::new();

    for (batch, n, tol) in [
        (2, 1, 1e-6),
        (2, 4, 1e-5),
        (2, 17, 1e-4),
        (2, 32, 1e-4),
        (2, 64, 5e-4),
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
            .expect("MetalBackend must expose try_invert_unit_lower_tri_storage for f32")
            .expect("fused invert_unit_lower_tri f32 dispatch must succeed");

        let mut host_t = vec![0.0_f32; host_a.len()];
        backend
            .copy_to_host(&dev_t, &mut host_t)
            .expect("download f32 output");

        let err = verify_unit_lower_and_max_identity_error(&host_a, &host_t, batch, n);
        assert!(
            err < tol,
            "f32 L*T != I for batch={batch}, n={n}: max_err={err} >= tol={tol}"
        );
    }

    // Zero-dim cases must return empty Ok buffer without error.
    // SAFETY: zero-length buffer requires no initialization.
    let empty = unsafe { backend.allocate::<f32>(0) }.expect("allocate empty f32 buffer");
    for (batch, n) in [(0, 4), (3, 0), (0, 0)] {
        let out = backend
            .try_invert_unit_lower_tri_storage(&empty, batch, n)
            .expect("MetalBackend must expose hook")
            .expect("zero-dim inversion must succeed");
        assert_eq!(out.len(), 0);
    }

    // (batch=0, n=65) must still reject n > 64 before zero-dim early return.
    assert!(matches!(
        backend
            .try_invert_unit_lower_tri_storage(&empty, 0, 65)
            .expect("MetalBackend must expose hook"),
        Err(ref err) if err.to_string().contains("64")
    ));

    // Non-empty buffer with batch=0 or n=0 must be rejected.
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
                .expect("MetalBackend must expose hook")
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
        .expect("MetalBackend must expose hook")
    {
        Ok(_) => panic!("n = 65 must be rejected"),
        Err(err) => err,
    };
    assert!(
        err.to_string().contains("64"),
        "expected max-64 error message, got: {err}"
    );
}

#[test]
fn metal_invert_unit_lower_tri_f16_parity_and_boundaries() {
    let backend = Backend::new();

    for (batch, n, tol) in [
        (2, 1, 1e-6),
        (2, 4, 2e-2),
        (2, 17, 5e-2),
        (2, 32, 8e-2),
        (1, 64, 1e-1),
    ] {
        let host_a_f32 = make_strict_lower_batch(batch, n, 0.08);
        let host_a_f16: Vec<F16> = host_a_f32.iter().map(|&v| F16::from_f32(v)).collect();
        let rounded_a_f32: Vec<f32> = host_a_f16.iter().map(|v| v.to_f32()).collect();

        // SAFETY: `copy_to_device` initializes every element before read.
        let mut dev_a = unsafe { backend.allocate::<F16>(host_a_f16.len()) }
            .expect("allocate F16 input buffer");
        backend
            .copy_to_device(&host_a_f16, &mut dev_a)
            .expect("upload F16 input");

        let dev_t = backend
            .try_invert_unit_lower_tri_storage(&dev_a, batch, n)
            .expect("MetalBackend must expose try_invert_unit_lower_tri_storage for F16")
            .expect("fused invert_unit_lower_tri F16 dispatch must succeed");

        let mut host_t_f16 = vec![F16::from_f32(0.0); host_a_f16.len()];
        backend
            .copy_to_host(&dev_t, &mut host_t_f16)
            .expect("download F16 output");
        let host_t_f32: Vec<f32> = host_t_f16.iter().map(|v| v.to_f32()).collect();

        let err = verify_unit_lower_and_max_identity_error(&rounded_a_f32, &host_t_f32, batch, n);
        assert!(
            err < tol,
            "F16 L*T != I for batch={batch}, n={n}: max_err={err} >= tol={tol}"
        );
    }

    // Zero-dim F16 cases.
    // SAFETY: zero-length buffer requires no initialization.
    let empty = unsafe { backend.allocate::<F16>(0) }.expect("allocate empty F16 buffer");
    for (batch, n) in [(0, 8), (3, 0), (0, 0)] {
        let out = backend
            .try_invert_unit_lower_tri_storage(&empty, batch, n)
            .expect("MetalBackend must expose F16 hook")
            .expect("zero-dim F16 inversion must succeed");
        assert_eq!(out.len(), 0);
    }

    // (batch=0, n=65) rejected for F16.
    assert!(matches!(
        backend
            .try_invert_unit_lower_tri_storage(&empty, 0, 65)
            .expect("MetalBackend must expose F16 hook"),
        Err(ref err) if err.to_string().contains("64")
    ));

    // Non-empty F16 with batch=0, n=0, or mismatched length rejected.
    // SAFETY: `copy_to_device` initializes every element before read.
    let mut non_empty =
        unsafe { backend.allocate::<F16>(15) }.expect("allocate non-empty F16 buffer");
    backend
        .copy_to_device(&[F16::from_f32(0.0); 15], &mut non_empty)
        .expect("upload non-empty F16");
    for (batch, n) in [(0, 4), (3, 0), (1, 4)] {
        assert!(
            backend
                .try_invert_unit_lower_tri_storage(&non_empty, batch, n)
                .expect("MetalBackend must expose F16 hook")
                .is_err(),
            "expected length-mismatch error for F16 a.len()=15, batch={batch}, n={n}"
        );
    }

    // n = 65 must fail on F16 too.
    // SAFETY: `copy_to_device` initializes every element before read.
    let mut oversized =
        unsafe { backend.allocate::<F16>(65 * 65) }.expect("allocate oversized F16 buffer");
    backend
        .copy_to_device(&vec![F16::from_f32(0.0); 65 * 65], &mut oversized)
        .expect("upload oversized F16");
    let err = match backend
        .try_invert_unit_lower_tri_storage(&oversized, 1, 65)
        .expect("MetalBackend must expose F16 hook")
    {
        Ok(_) => panic!("n = 65 must be rejected for F16"),
        Err(err) => err,
    };
    assert!(
        err.to_string().contains("64"),
        "expected max-64 error message, got: {err}"
    );
}
