//! Separable 3-D DCT/DST values: direct references, roundtrips, adjoints.

#![expect(
    clippy::unwrap_used,
    reason = "test/bench/example code asserts and reports by design"
)]

use coeus_autograd::Var;
use coeus_core::{FloatElement, MoiraiBackend};
use coeus_fft::{
    dct2_3d, dct2_3d_var, dct3_3d, dct3_3d_var, dst2_3d, dst2_3d_var, dst3_3d, dst3_3d_var,
    idct2_3d, idct2_3d_var, idct3_3d, idct3_3d_var, idst2_3d, idst2_3d_var, idst3_3d, idst3_3d_var,
};
use coeus_tensor::Tensor;

fn assert_close(actual: f64, expected: f64, label: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= 1e-10,
        "{label}: actual={actual}, expected={expected}, diff={diff}"
    );
}

/// Direct O((nx·ny·nz)²) 3-D DCT-II reference on a [2,2,2] field.
fn direct_dct2_3d(signal: &[f64]) -> Vec<f64> {
    let (nx, ny, nz) = (2_usize, 2_usize, 2_usize);
    let mut out = vec![0.0; 8];
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let mut sum = 0.0;
                for (index, value) in signal.iter().enumerate() {
                    let p = index / (ny * nz);
                    let q = (index / nz) % ny;
                    let r = index % nz;
                    sum += value
                        * (std::f64::consts::PI * f64::from_count(i) * f64::from_count(2 * p + 1)
                            / f64::from_count(2 * nx))
                        .cos()
                        * (std::f64::consts::PI * f64::from_count(j) * f64::from_count(2 * q + 1)
                            / f64::from_count(2 * ny))
                        .cos()
                        * (std::f64::consts::PI * f64::from_count(k) * f64::from_count(2 * r + 1)
                            / f64::from_count(2 * nz))
                        .cos();
                }
                out[(i * ny + j) * nz + k] = sum;
            }
        }
    }
    out
}

/// Direct O((nx·ny·nz)²) 3-D DST-II reference on a [2,2,2] field.
fn direct_dst2_3d(signal: &[f64]) -> Vec<f64> {
    let (nx, ny, nz) = (2_usize, 2_usize, 2_usize);
    let mut out = vec![0.0; 8];
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let mut sum = 0.0;
                for (index, value) in signal.iter().enumerate() {
                    let p = index / (ny * nz);
                    let q = (index / nz) % ny;
                    let r = index % nz;
                    sum += value
                        * (std::f64::consts::PI
                            * f64::from_count(i + 1)
                            * f64::from_count(2 * p + 1)
                            / f64::from_count(2 * nx))
                        .sin()
                        * (std::f64::consts::PI
                            * f64::from_count(j + 1)
                            * f64::from_count(2 * q + 1)
                            / f64::from_count(2 * ny))
                        .sin()
                        * (std::f64::consts::PI
                            * f64::from_count(k + 1)
                            * f64::from_count(2 * r + 1)
                            / f64::from_count(2 * nz))
                        .sin();
                }
                out[(i * ny + j) * nz + k] = sum;
            }
        }
    }
    out
}

#[test]
fn dct2_3d_matches_direct_reference() {
    let data = [1.0, -2.0, 3.0, 0.5, -1.5, 2.0, 0.25, -0.5];
    let signal = Tensor::<f64, MoiraiBackend>::from_slice([2, 2, 2], &data)
        .expect("invariant: test backend operation succeeds");

    let spectrum = dct2_3d(&signal).expect("invariant: test FFT backend operation succeeds");
    let expected = direct_dct2_3d(&data);
    assert_eq!(spectrum.shape(), &[2, 2, 2]);
    for (index, (&actual, &want)) in spectrum.as_slice().iter().zip(expected.iter()).enumerate() {
        assert_close(actual, want, &format!("dct2_3d[{index}]"));
    }
}

#[test]
fn dst2_3d_matches_direct_reference() {
    let data = [1.0, -2.0, 3.0, 0.5, -1.5, 2.0, 0.25, -0.5];
    let signal = Tensor::<f64, MoiraiBackend>::from_slice([2, 2, 2], &data)
        .expect("invariant: test backend operation succeeds");

    let spectrum = dst2_3d(&signal).expect("invariant: test FFT backend operation succeeds");
    let expected = direct_dst2_3d(&data);
    assert_eq!(spectrum.shape(), &[2, 2, 2]);
    for (index, (&actual, &want)) in spectrum.as_slice().iter().zip(expected.iter()).enumerate() {
        assert_close(actual, want, &format!("dst2_3d[{index}]"));
    }
}

#[test]
fn dct_dst_3d_roundtrips() {
    let data = [1.0, -2.0, 3.0, 0.5, -1.5, 2.0, 0.25, -0.5];
    let signal = Tensor::<f64, MoiraiBackend>::from_slice([2, 2, 2], &data)
        .expect("invariant: test backend operation succeeds");

    let f2 = dct2_3d(&signal).expect("invariant: test FFT backend operation succeeds");
    let b2 = idct2_3d(&f2).expect("invariant: test FFT backend operation succeeds");
    for (index, (&actual, &want)) in b2.as_slice().iter().zip(data.iter()).enumerate() {
        assert_close(actual, want, &format!("idct2_3d[{index}]"));
    }

    let f3 = dct3_3d(&signal).expect("invariant: test FFT backend operation succeeds");
    let b3 = idct3_3d(&f3).expect("invariant: test FFT backend operation succeeds");
    for (index, (&actual, &want)) in b3.as_slice().iter().zip(data.iter()).enumerate() {
        assert_close(actual, want, &format!("idct3_3d[{index}]"));
    }

    let g2 = dst2_3d(&signal).expect("invariant: test FFT backend operation succeeds");
    let h2 = idst2_3d(&g2).expect("invariant: test FFT backend operation succeeds");
    for (index, (&actual, &want)) in h2.as_slice().iter().zip(data.iter()).enumerate() {
        assert_close(actual, want, &format!("idst2_3d[{index}]"));
    }

    let g3 = dst3_3d(&signal).expect("invariant: test FFT backend operation succeeds");
    let h3 = idst3_3d(&g3).expect("invariant: test FFT backend operation succeeds");
    for (index, (&actual, &want)) in h3.as_slice().iter().zip(data.iter()).enumerate() {
        assert_close(actual, want, &format!("idst3_3d[{index}]"));
    }
}

#[test]
fn dct2_3d_var_matches_separable_adjoint() {
    // Separable adjoint check: seed e_{0,0,0}; every lane contributes the
    // k=0 DCT-II bin of 1, so dx is uniformly 1.
    let x = Var::<f64, MoiraiBackend>::new(
        Tensor::from_slice([2, 2, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
            .expect("invariant: test backend operation succeeds"),
        true,
    )
    .expect("invariant: test backend operation succeeds");
    let y = dct2_3d_var(&x).expect("invariant: test FFT backend operation succeeds");
    let mut seed_data = vec![0.0; 8];
    seed_data[0] = 1.0;
    let seed = Tensor::from_slice([2, 2, 2], &seed_data)
        .expect("invariant: test backend operation succeeds");
    y.backward_with_seed(seed)
        .expect("invariant: valid autograd fixture completes backward");
    let grad = x.grad().unwrap();
    for (index, &actual) in grad.as_slice().iter().enumerate() {
        assert_close(actual, 1.0, &format!("ddct2_3d[{index}]"));
    }
}

#[test]
fn dst2_3d_var_matches_finite_differences() {
    let data = [0.5, -1.0, 2.0, 1.5, 0.25, -0.75, 3.0, -0.5];
    let x = Var::<f64, MoiraiBackend>::new(
        Tensor::from_slice([2, 2, 2], &data).expect("invariant: test backend operation succeeds"),
        true,
    )
    .expect("invariant: test backend operation succeeds");
    let y = dst2_3d_var(&x).expect("invariant: test FFT backend operation succeeds");
    let seed = Tensor::from_slice([2, 2, 2], &[0.0, 1.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0])
        .expect("invariant: test backend operation succeeds");
    y.backward_with_seed(seed)
        .expect("invariant: valid autograd fixture completes backward");
    let grad = x.grad().unwrap().as_slice().to_vec();

    let h = 1e-6;
    for position in 0..8 {
        let mut up = data.to_vec();
        let mut down = data.to_vec();
        up[position] += h;
        down[position] -= h;
        let dot = |v: Vec<f64>| {
            direct_dst2_3d(&v)
                .iter()
                .zip([0.0, 1.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0].iter())
                .map(|(a, b)| a * b)
                .sum::<f64>()
        };
        let numeric = (dot(up) - dot(down)) / (2.0 * h);
        let diff = (grad[position] - numeric).abs();
        assert!(
            diff <= 1e-8,
            "dst2_3d-gradcheck[{position}]: actual={}, expected={}, diff={diff}",
            grad[position],
            numeric
        );
    }
}

#[test]
fn idct2_3d_var_is_identity_adjoint() {
    // idct2_3d∘dct2_3d = I: seed e_{0,0,1} recovers e_{0,0,1}.
    let x = Var::<f64, MoiraiBackend>::new(
        Tensor::from_slice([2, 2, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
            .expect("invariant: test backend operation succeeds"),
        true,
    )
    .expect("invariant: test backend operation succeeds");
    let y = dct2_3d_var(&x).expect("invariant: test FFT backend operation succeeds");
    let z = idct2_3d_var(&y).expect("invariant: test FFT backend operation succeeds");
    let seed = Tensor::from_slice([2, 2, 2], &[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        .expect("invariant: test backend operation succeeds");
    z.backward_with_seed(seed)
        .expect("invariant: valid autograd fixture completes backward");
    let grad = x.grad().unwrap();
    for (index, &actual) in grad.as_slice().iter().enumerate() {
        let want = if index == 1 { 1.0 } else { 0.0 };
        assert_close(actual, want, &format!("idct2_3d[{index}]"));
    }
}

#[test]
fn idst3_3d_var_is_identity_adjoint() {
    // idst3_3d∘dst3_3d = I: seed e_{1,0,1} recovers e_{1,0,1} (index 5).
    let x = Var::<f64, MoiraiBackend>::new(
        Tensor::from_slice([2, 2, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
            .expect("invariant: test backend operation succeeds"),
        true,
    )
    .expect("invariant: test backend operation succeeds");
    let y = dst3_3d_var(&x).expect("invariant: test FFT backend operation succeeds");
    let z = idst3_3d_var(&y).expect("invariant: test FFT backend operation succeeds");
    let seed = Tensor::from_slice([2, 2, 2], &[0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
        .expect("invariant: test backend operation succeeds");
    z.backward_with_seed(seed)
        .expect("invariant: valid autograd fixture completes backward");
    let grad = x.grad().unwrap();
    for (index, &actual) in grad.as_slice().iter().enumerate() {
        let want = if index == 5 { 1.0 } else { 0.0 };
        assert_close(actual, want, &format!("idst3_3d[{index}]"));
    }
}

#[test]
fn dct3_3d_var_matches_separable_adjoint() {
    // Seed e_{0,0,0}; dx[p,q,r] = a_p·a_q·a_r with a = D3h row 0
    // = [1/2, cos(π/4)] for N = 2.
    let x = Var::<f64, MoiraiBackend>::new(
        Tensor::from_slice([2, 2, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
            .expect("invariant: test backend operation succeeds"),
        true,
    )
    .expect("invariant: test backend operation succeeds");
    let y = dct3_3d_var(&x).expect("invariant: test FFT backend operation succeeds");
    let mut seed_data = vec![0.0; 8];
    seed_data[0] = 1.0;
    let seed = Tensor::from_slice([2, 2, 2], &seed_data)
        .expect("invariant: test backend operation succeeds");
    y.backward_with_seed(seed)
        .expect("invariant: valid autograd fixture completes backward");
    let a = [0.5, (std::f64::consts::PI / 4.0).cos()];
    let grad = x.grad().unwrap();
    for (index, &actual) in grad.as_slice().iter().enumerate() {
        let (p, q, r) = (index / 4, (index / 2) % 2, index % 2);
        assert_close(actual, a[p] * a[q] * a[r], &format!("ddct3_3d[{index}]"));
    }
}

#[test]
fn idct3_3d_var_is_identity_adjoint() {
    // idct3_3d∘dct3_3d = I: seed e_{1,1,1} recovers e_{1,1,1} (index 7).
    let x = Var::<f64, MoiraiBackend>::new(
        Tensor::from_slice([2, 2, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
            .expect("invariant: test backend operation succeeds"),
        true,
    )
    .expect("invariant: test backend operation succeeds");
    let y = dct3_3d_var(&x).expect("invariant: test FFT backend operation succeeds");
    let z = idct3_3d_var(&y).expect("invariant: test FFT backend operation succeeds");
    let seed = Tensor::from_slice([2, 2, 2], &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        .expect("invariant: test backend operation succeeds");
    z.backward_with_seed(seed)
        .expect("invariant: valid autograd fixture completes backward");
    let grad = x.grad().unwrap();
    for (index, &actual) in grad.as_slice().iter().enumerate() {
        let want = if index == 7 { 1.0 } else { 0.0 };
        assert_close(actual, want, &format!("idct3_3d[{index}]"));
    }
}

#[test]
fn idst2_3d_var_is_identity_adjoint() {
    // idst2_3d∘dst2_3d = I: seed e_{0,0,0} recovers e_{0,0,0}.
    let x = Var::<f64, MoiraiBackend>::new(
        Tensor::from_slice([2, 2, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
            .expect("invariant: test backend operation succeeds"),
        true,
    )
    .expect("invariant: test backend operation succeeds");
    let y = dst2_3d_var(&x).expect("invariant: test FFT backend operation succeeds");
    let z = idst2_3d_var(&y).expect("invariant: test FFT backend operation succeeds");
    let seed = Tensor::from_slice([2, 2, 2], &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        .expect("invariant: test backend operation succeeds");
    z.backward_with_seed(seed)
        .expect("invariant: valid autograd fixture completes backward");
    let grad = x.grad().unwrap();
    for (index, &actual) in grad.as_slice().iter().enumerate() {
        let want = if index == 0 { 1.0 } else { 0.0 };
        assert_close(actual, want, &format!("idst2_3d[{index}]"));
    }
}
