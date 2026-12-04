#![expect(
    clippy::unwrap_used,
    reason = "test/bench/example code asserts and reports by design"
)]

//! Separable 2-D DCT/DST values: direct references, roundtrips, separable adjoints.

use coeus_autograd::Var;
use coeus_core::{MoiraiBackend, FloatElement};
use coeus_fft::{
    dct2_2d, dct2_2d_var, dct3_2d, dct3_2d_var, dst2_2d, dst2_2d_var, dst3_2d, dst3_2d_var,
    idct2_2d, idct2_2d_var, idct3_2d, idct3_2d_var, idst2_2d, idst2_2d_var, idst3_2d, idst3_2d_var,
};
use coeus_tensor::Tensor;

fn assert_close(actual: f64, expected: f64, label: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= 1e-10,
        "{label}: actual={actual}, expected={expected}, diff={diff}"
    );
}

/// Direct O((nx·ny)²) 2-D DCT-II reference.
fn direct_dct2_2d(signal: &[f64], nx: usize, ny: usize) -> Vec<f64> {
    let mut out = vec![0.0; nx * ny];
    for i in 0..nx {
        for j in 0..ny {
            let mut sum = 0.0;
            for (index, value) in signal.iter().enumerate() {
                let p = index / ny;
                let q = index % ny;
                sum += value
                    * (std::f64::consts::PI * f64::from_count(i) * f64::from_count(2 * p + 1)
                        / f64::from_count(2 * nx))
                    .cos()
                    * (std::f64::consts::PI * f64::from_count(j) * f64::from_count(2 * q + 1)
                        / f64::from_count(2 * ny))
                    .cos();
            }
            out[i * ny + j] = sum;
        }
    }
    out
}

/// Direct O((nx·ny)²) 2-D DST-II reference.
fn direct_dst2_2d(signal: &[f64], nx: usize, ny: usize) -> Vec<f64> {
    let mut out = vec![0.0; nx * ny];
    for i in 0..nx {
        for j in 0..ny {
            let mut sum = 0.0;
            for (index, value) in signal.iter().enumerate() {
                let p = index / ny;
                let q = index % ny;
                sum += value
                    * (std::f64::consts::PI * f64::from_count(i + 1) * f64::from_count(2 * p + 1)
                        / f64::from_count(2 * nx))
                    .sin()
                    * (std::f64::consts::PI * f64::from_count(j + 1) * f64::from_count(2 * q + 1)
                        / f64::from_count(2 * ny))
                    .sin();
            }
            out[i * ny + j] = sum;
        }
    }
    out
}

#[test]
fn dct2_2d_matches_direct_reference() {
    // Non-square [2,3] exercises both axis lengths at once.
    let data = [1.0, -2.0, 3.0, 0.5, 1.5, -0.5];
    let signal = Tensor::<f64, MoiraiBackend>::from_slice([2, 3], &data)
        .expect("invariant: test backend operation succeeds");

    let spectrum = dct2_2d(&signal).expect("invariant: test FFT backend operation succeeds");
    let expected = direct_dct2_2d(&data, 2, 3);
    assert_eq!(spectrum.shape(), &[2, 3]);
    for (index, (&actual, &want)) in spectrum.as_slice().iter().zip(expected.iter()).enumerate() {
        assert_close(actual, want, &format!("dct2_2d[{index}]"));
    }
}

#[test]
fn dst2_2d_matches_direct_reference() {
    let data = [1.0, -2.0, 3.0, 0.5, 1.5, -0.5];
    let signal = Tensor::<f64, MoiraiBackend>::from_slice([2, 3], &data)
        .expect("invariant: test backend operation succeeds");

    let spectrum = dst2_2d(&signal).expect("invariant: test FFT backend operation succeeds");
    let expected = direct_dst2_2d(&data, 2, 3);
    assert_eq!(spectrum.shape(), &[2, 3]);
    for (index, (&actual, &want)) in spectrum.as_slice().iter().zip(expected.iter()).enumerate() {
        assert_close(actual, want, &format!("dst2_2d[{index}]"));
    }
}

#[test]
fn dct_dst_2d_roundtrips() {
    let data = [1.0, -2.0, 3.0, 0.25, -0.5, 2.0];
    let signal = Tensor::<f64, MoiraiBackend>::from_slice([2, 3], &data)
        .expect("invariant: test backend operation succeeds");

    let f2 = dct2_2d(&signal).expect("invariant: test FFT backend operation succeeds");
    let b2 = idct2_2d(&f2).expect("invariant: test FFT backend operation succeeds");
    for (index, (&actual, &want)) in b2.as_slice().iter().zip(data.iter()).enumerate() {
        assert_close(actual, want, &format!("idct2_2d[{index}]"));
    }

    let f3 = dct3_2d(&signal).expect("invariant: test FFT backend operation succeeds");
    let b3 = idct3_2d(&f3).expect("invariant: test FFT backend operation succeeds");
    for (index, (&actual, &want)) in b3.as_slice().iter().zip(data.iter()).enumerate() {
        assert_close(actual, want, &format!("idct3_2d[{index}]"));
    }

    let g2 = dst2_2d(&signal).expect("invariant: test FFT backend operation succeeds");
    let h2 = idst2_2d(&g2).expect("invariant: test FFT backend operation succeeds");
    for (index, (&actual, &want)) in h2.as_slice().iter().zip(data.iter()).enumerate() {
        assert_close(actual, want, &format!("idst2_2d[{index}]"));
    }

    let g3 = dst3_2d(&signal).expect("invariant: test FFT backend operation succeeds");
    let h3 = idst3_2d(&g3).expect("invariant: test FFT backend operation succeeds");
    for (index, (&actual, &want)) in h3.as_slice().iter().zip(data.iter()).enumerate() {
        assert_close(actual, want, &format!("idst3_2d[{index}]"));
    }
}

#[test]
fn dct2_2d_var_matches_separable_adjoint() {
    // Separable adjoint check: seed e_{0,0}; dx[p,q] = D2[0,p]·D2[0,q] = 1.
    let x = Var::<f64, MoiraiBackend>::new(
        Tensor::from_slice([2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            .expect("invariant: test backend operation succeeds"),
        true,
    )
    .expect("invariant: test backend operation succeeds");
    let y = dct2_2d_var(&x).expect("invariant: test FFT backend operation succeeds");
    let mut seed_data = vec![0.0; 6];
    seed_data[0] = 1.0;
    let seed =
        Tensor::from_slice([2, 3], &seed_data).expect("invariant: test backend operation succeeds");
    y.backward_with_seed(seed)
        .expect("invariant: valid autograd fixture completes backward");
    let grad = x.grad().unwrap();
    for (index, &actual) in grad.as_slice().iter().enumerate() {
        assert_close(actual, 1.0, &format!("ddct2_2d[{index}]"));
    }
}

#[test]
fn dct3_2d_var_matches_separable_adjoint() {
    // Seed e_{0,0}; dx[p,q] = D3h[0,p]·D3h[0,q] with D3h[0,0] = 1/2,
    // D3h[0,1] = cos(π/4). Lane (0,0): 1/4. Lanes (0,1),(1,0): cos(π/4)/2.
    // Lane (1,1): cos²(π/4) = 1/2.
    let x = Var::<f64, MoiraiBackend>::new(
        Tensor::from_slice([2, 2], &[1.0, 2.0, 3.0, 4.0])
            .expect("invariant: test backend operation succeeds"),
        true,
    )
    .expect("invariant: test backend operation succeeds");
    let y = dct3_2d_var(&x).expect("invariant: test FFT backend operation succeeds");
    let mut seed_data = vec![0.0; 4];
    seed_data[0] = 1.0;
    let seed =
        Tensor::from_slice([2, 2], &seed_data).expect("invariant: test backend operation succeeds");
    y.backward_with_seed(seed)
        .expect("invariant: valid autograd fixture completes backward");
    let half_cos = 0.5 * (std::f64::consts::PI / 4.0).cos();
    let expected = [0.25, half_cos, half_cos, 0.5];
    let grad = x.grad().unwrap();
    for (index, (&actual, &want)) in grad.as_slice().iter().zip(expected.iter()).enumerate() {
        assert_close(actual, want, &format!("ddct3_2d[{index}]"));
    }
}

#[test]
fn dst3_2d_var_matches_finite_differences() {
    let data = [0.5, -1.0, 2.0, 1.5];
    let x = Var::<f64, MoiraiBackend>::new(
        Tensor::from_slice([2, 2], &data).expect("invariant: test backend operation succeeds"),
        true,
    )
    .expect("invariant: test backend operation succeeds");
    let y = dst3_2d_var(&x).expect("invariant: test FFT backend operation succeeds");
    let seed = Tensor::from_slice([2, 2], &[1.0, 0.0, 0.0, 0.5])
        .expect("invariant: test backend operation succeeds");
    y.backward_with_seed(seed)
        .expect("invariant: valid autograd fixture completes backward");
    let grad = x.grad().unwrap().as_slice().to_vec();

    // Direct 2-D DST-III reference (halved-last per axis): the frequency
    // index runs over the INPUT lanes (p, q) with weights on the last
    // input lane; the position index runs over the outputs (i, j).
    fn direct_dst3_2d(signal: &[f64]) -> Vec<f64> {
        let (nx, ny) = (2_usize, 2_usize);
        let mut out = vec![0.0; 4];
        for i in 0..nx {
            for j in 0..ny {
                let mut sum = 0.0;
                for (index, value) in signal.iter().enumerate() {
                    let p = index / ny;
                    let q = index % ny;
                    let w_p = if p + 1 == nx { 0.5 } else { 1.0 };
                    let w_q = if q + 1 == ny { 0.5 } else { 1.0 };
                    sum += value
                        * w_p
                        * (std::f64::consts::PI
                            * f64::from_count(p + 1)
                            * f64::from_count(2 * i + 1)
                            / f64::from_count(2 * nx))
                        .sin()
                        * w_q
                        * (std::f64::consts::PI
                            * f64::from_count(q + 1)
                            * f64::from_count(2 * j + 1)
                            / f64::from_count(2 * ny))
                        .sin();
                }
                out[i * ny + j] = sum;
            }
        }
        out
    }

    let h = 1e-6;
    for position in 0..4 {
        let mut up = data.to_vec();
        let mut down = data.to_vec();
        up[position] += h;
        down[position] -= h;
        let dot = |v: Vec<f64>| {
            direct_dst3_2d(&v)
                .iter()
                .zip([1.0, 0.0, 0.0, 0.5].iter())
                .map(|(a, b)| a * b)
                .sum::<f64>()
        };
        let numeric = (dot(up) - dot(down)) / (2.0 * h);
        let diff = (grad[position] - numeric).abs();
        assert!(
            diff <= 1e-9,
            "dst3_2d-gradcheck[{position}]: actual={}, expected={}, diff={diff}",
            grad[position],
            numeric
        );
    }
}

#[test]
fn dst2_2d_var_matches_finite_differences() {
    let data = [0.5, -1.0, 2.0, 1.5, 0.25, -0.75];
    let x = Var::<f64, MoiraiBackend>::new(
        Tensor::from_slice([2, 3], &data).expect("invariant: test backend operation succeeds"),
        true,
    )
    .expect("invariant: test backend operation succeeds");
    let y = dst2_2d_var(&x).expect("invariant: test FFT backend operation succeeds");
    let seed = Tensor::from_slice([2, 3], &[0.0, 1.0, 0.0, 0.0, 0.5, 0.0])
        .expect("invariant: test backend operation succeeds");
    y.backward_with_seed(seed)
        .expect("invariant: valid autograd fixture completes backward");
    let grad = x.grad().unwrap().as_slice().to_vec();

    let h = 1e-6;
    for position in 0..6 {
        let mut up = data.to_vec();
        let mut down = data.to_vec();
        up[position] += h;
        down[position] -= h;
        let dot = |v: Vec<f64>| {
            direct_dst2_2d(&v, 2, 3)
                .iter()
                .zip([0.0, 1.0, 0.0, 0.0, 0.5, 0.0].iter())
                .map(|(a, b)| a * b)
                .sum::<f64>()
        };
        let numeric = (dot(up) - dot(down)) / (2.0 * h);
        let diff = (grad[position] - numeric).abs();
        assert!(
            diff <= 1e-9,
            "dst2_2d-gradcheck[{position}]: actual={}, expected={}, diff={diff}",
            grad[position],
            numeric
        );
    }
}

#[test]
fn idct3_2d_var_is_identity_adjoint() {
    // idct3_2d∘dct3_2d = I on [2,2]: seed e_{1,1} recovers e_{1,1}.
    let x = Var::<f64, MoiraiBackend>::new(
        Tensor::from_slice([2, 2], &[1.0, 2.0, 3.0, 4.0])
            .expect("invariant: test backend operation succeeds"),
        true,
    )
    .expect("invariant: test backend operation succeeds");
    let y = dct3_2d_var(&x).expect("invariant: test FFT backend operation succeeds");
    let z = idct3_2d_var(&y).expect("invariant: test FFT backend operation succeeds");
    let seed = Tensor::from_slice([2, 2], &[0.0, 0.0, 0.0, 1.0])
        .expect("invariant: test backend operation succeeds");
    z.backward_with_seed(seed)
        .expect("invariant: valid autograd fixture completes backward");
    let grad = x.grad().unwrap();
    for (index, &actual) in grad.as_slice().iter().enumerate() {
        let want = if index == 3 { 1.0 } else { 0.0 };
        assert_close(actual, want, &format!("idct3_2d[{index}]"));
    }
}

#[test]
fn idst2_2d_var_is_identity_adjoint() {
    // idst2_2d∘dst2_2d = I on [2,2]: seed e_{0,0} recovers e_{0,0}.
    let x = Var::<f64, MoiraiBackend>::new(
        Tensor::from_slice([2, 2], &[1.0, 2.0, 3.0, 4.0])
            .expect("invariant: test backend operation succeeds"),
        true,
    )
    .expect("invariant: test backend operation succeeds");
    let y = dst2_2d_var(&x).expect("invariant: test FFT backend operation succeeds");
    let z = idst2_2d_var(&y).expect("invariant: test FFT backend operation succeeds");
    let seed = Tensor::from_slice([2, 2], &[1.0, 0.0, 0.0, 0.0])
        .expect("invariant: test backend operation succeeds");
    z.backward_with_seed(seed)
        .expect("invariant: valid autograd fixture completes backward");
    let grad = x.grad().unwrap();
    for (index, &actual) in grad.as_slice().iter().enumerate() {
        let want = if index == 0 { 1.0 } else { 0.0 };
        assert_close(actual, want, &format!("idst2_2d[{index}]"));
    }
}

#[test]
fn idct2_2d_var_is_identity_adjoint() {
    // idct2_2d∘dct2_2d = I on [2,2]: seed e_{0,1} recovers e_{0,1}.
    let x = Var::<f64, MoiraiBackend>::new(
        Tensor::from_slice([2, 2], &[1.0, 2.0, 3.0, 4.0])
            .expect("invariant: test backend operation succeeds"),
        true,
    )
    .expect("invariant: test backend operation succeeds");
    let y = dct2_2d_var(&x).expect("invariant: test FFT backend operation succeeds");
    let z = idct2_2d_var(&y).expect("invariant: test FFT backend operation succeeds");
    let seed = Tensor::from_slice([2, 2], &[0.0, 1.0, 0.0, 0.0])
        .expect("invariant: test backend operation succeeds");
    z.backward_with_seed(seed)
        .expect("invariant: valid autograd fixture completes backward");
    let grad = x.grad().unwrap();
    for (index, &actual) in grad.as_slice().iter().enumerate() {
        let want = if index == 1 { 1.0 } else { 0.0 };
        assert_close(actual, want, &format!("idct2_2d[{index}]"));
    }
}

#[test]
fn idst3_2d_var_is_identity_adjoint() {
    // idst3_2d∘dst3_2d = I on [2,2]: seed e_{1,0} recovers e_{1,0}.
    let x = Var::<f64, MoiraiBackend>::new(
        Tensor::from_slice([2, 2], &[1.0, 2.0, 3.0, 4.0])
            .expect("invariant: test backend operation succeeds"),
        true,
    )
    .expect("invariant: test backend operation succeeds");
    let y = dst3_2d_var(&x).expect("invariant: test FFT backend operation succeeds");
    let z = idst3_2d_var(&y).expect("invariant: test FFT backend operation succeeds");
    let seed = Tensor::from_slice([2, 2], &[0.0, 0.0, 1.0, 0.0])
        .expect("invariant: test backend operation succeeds");
    z.backward_with_seed(seed)
        .expect("invariant: valid autograd fixture completes backward");
    let grad = x.grad().unwrap();
    for (index, &actual) in grad.as_slice().iter().enumerate() {
        let want = if index == 2 { 1.0 } else { 0.0 };
        assert_close(actual, want, &format!("idst3_2d[{index}]"));
    }
}
