#![expect(
    clippy::unwrap_used,
    reason = "test/bench/example code asserts and reports by design"
)]

//! 1-D DCT-II/DCT-III values: direct references, roundtrips, transpose oracles.

use coeus_autograd::Var;
use coeus_core::{FloatElement, MoiraiBackend};
use coeus_fft::{dct2, dct2_var, dct3, dct3_var, idct2, idct2_var, idct3, idct3_var};
use coeus_tensor::Tensor;

fn assert_close(actual: f64, expected: f64, label: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= 1e-10,
        "{label}: actual={actual}, expected={expected}, diff={diff}"
    );
}

/// Direct O(N²) DCT-II reference: `Y[k] = Σ_n x[n]·cos(πk(2n+1)/2N)`.
fn direct_dct2(signal: &[f64]) -> Vec<f64> {
    let n = signal.len();
    (0..n)
        .map(|k| {
            signal
                .iter()
                .enumerate()
                .map(|(index, value)| {
                    value
                        * (std::f64::consts::PI
                            * f64::from_count(k)
                            * f64::from_count(2 * index + 1)
                            / f64::from_count(2 * n))
                        .cos()
                })
                .sum()
        })
        .collect()
}

/// Direct O(N²) DCT-III reference (halved-zero):
/// `Y[n] = y[0]/2 + Σ_{k≥1} y[k]·cos(πk(2n+1)/2N)`.
fn direct_dct3(signal: &[f64]) -> Vec<f64> {
    let n = signal.len();
    (0..n)
        .map(|position| {
            signal
                .iter()
                .enumerate()
                .map(|(k, value)| {
                    let weight = if k == 0 { 0.5 } else { 1.0 };
                    weight
                        * value
                        * (std::f64::consts::PI
                            * f64::from_count(k)
                            * f64::from_count(2 * position + 1)
                            / f64::from_count(2 * n))
                        .cos()
                })
                .sum()
        })
        .collect()
}

#[test]
fn dct2_matches_direct_reference() {
    // Odd length exercises the asymmetric Makhoul reorder (no Nyquist bin).
    let data = [1.0, 2.0, 3.0, 0.5, -1.0];
    let signal = Tensor::<f64, MoiraiBackend>::from_slice([5], &data)
        .expect("invariant: test backend operation succeeds");

    let spectrum = dct2(&signal).expect("invariant: test FFT backend operation succeeds");
    let expected = direct_dct2(&data);
    assert_eq!(spectrum.shape(), &[5]);
    for (index, (&actual, &want)) in spectrum.as_slice().iter().zip(expected.iter()).enumerate() {
        assert_close(actual, want, &format!("dct2[{index}]"));
    }
}

#[test]
fn dct3_matches_direct_reference() {
    let data = [2.0, -1.0, 0.5, 3.0, 1.0, -0.5];
    let signal = Tensor::<f64, MoiraiBackend>::from_slice([6], &data)
        .expect("invariant: test backend operation succeeds");

    let spectrum = dct3(&signal).expect("invariant: test FFT backend operation succeeds");
    let expected = direct_dct3(&data);
    assert_eq!(spectrum.shape(), &[6]);
    for (index, (&actual, &want)) in spectrum.as_slice().iter().zip(expected.iter()).enumerate() {
        assert_close(actual, want, &format!("dct3[{index}]"));
    }
}

#[test]
fn dct_roundtrips_through_scaled_inverse() {
    // idct2(dct2(x)) == x and idct3(dct3(x)) == x: the (2/N) scale is exact.
    let data = [1.0, -2.0, 3.0, 0.25, -0.5, 2.0, 1.5];
    let signal = Tensor::<f64, MoiraiBackend>::from_slice([7], &data)
        .expect("invariant: test backend operation succeeds");

    let forward2 = dct2(&signal).expect("invariant: test FFT backend operation succeeds");
    let back2 = idct2(&forward2).expect("invariant: test FFT backend operation succeeds");
    for (index, (&actual, &want)) in back2.as_slice().iter().zip(data.iter()).enumerate() {
        assert_close(actual, want, &format!("idct2[{index}]"));
    }

    let forward3 = dct3(&signal).expect("invariant: test FFT backend operation succeeds");
    let back3 = idct3(&forward3).expect("invariant: test FFT backend operation succeeds");
    for (index, (&actual, &want)) in back3.as_slice().iter().zip(data.iter()).enumerate() {
        assert_close(actual, want, &format!("idct3[{index}]"));
    }
}

#[test]
fn dct2_var_matches_transpose_oracle() {
    // dx = D2ᵀ·g with g = e₀: dx[n] = D2[0,n] = cos(0) = 1 for every lane.
    // The doubled-zero-lane fix (h[0] = 2) feeds dct3 exactly the input
    // whose halved zero lane reproduces this.
    let x = Var::<f64, MoiraiBackend>::new(
        Tensor::from_slice([4], &[1.0, 2.0, 3.0, 4.0])
            .expect("invariant: test backend operation succeeds"),
        true,
    )
    .expect("invariant: test backend operation succeeds");
    let y = dct2_var(&x).expect("invariant: test FFT backend operation succeeds");
    let seed = Tensor::from_slice([4], &[1.0, 0.0, 0.0, 0.0])
        .expect("invariant: test backend operation succeeds");
    y.backward_with_seed(seed)
        .expect("invariant: valid autograd fixture completes backward");
    let grad = x.grad().unwrap();
    for (index, &actual) in grad.as_slice().iter().enumerate() {
        assert_close(actual, 1.0, &format!("ddct2[{index}]"));
    }
}

#[test]
fn dct3_var_matches_transpose_oracle() {
    // dx = D3ᵀ·g with g = e₀: dx[0] = 1/2, dx[k≥1] = cos(πk/8) for N = 4.
    // The backward computes dct2(g) then halves the zero lane.
    let x = Var::<f64, MoiraiBackend>::new(
        Tensor::from_slice([4], &[1.0, 2.0, 3.0, 4.0])
            .expect("invariant: test backend operation succeeds"),
        true,
    )
    .expect("invariant: test backend operation succeeds");
    let y = dct3_var(&x).expect("invariant: test FFT backend operation succeeds");
    let seed = Tensor::from_slice([4], &[1.0, 0.0, 0.0, 0.0])
        .expect("invariant: test backend operation succeeds");
    y.backward_with_seed(seed)
        .expect("invariant: valid autograd fixture completes backward");
    let expected = [
        0.5,
        (std::f64::consts::PI / 8.0).cos(),
        (std::f64::consts::PI / 4.0).cos(),
        (3.0 * std::f64::consts::PI / 8.0).cos(),
    ];
    let grad = x.grad().unwrap();
    for (index, (&actual, &want)) in grad.as_slice().iter().zip(expected.iter()).enumerate() {
        assert_close(actual, want, &format!("ddct3[{index}]"));
    }
}

#[test]
fn dct2_var_matches_finite_differences() {
    // Interior seed exercises the twiddle path: compare against central
    // differences of the forward transform.
    let data = [0.5, -1.0, 2.0, 1.5];
    let x = Var::<f64, MoiraiBackend>::new(
        Tensor::from_slice([4], &data).expect("invariant: test backend operation succeeds"),
        true,
    )
    .expect("invariant: test backend operation succeeds");
    let y = dct2_var(&x).expect("invariant: test FFT backend operation succeeds");
    let seed = Tensor::from_slice([4], &[0.0, 1.0, 0.0, 0.5])
        .expect("invariant: test backend operation succeeds");
    y.backward_with_seed(seed)
        .expect("invariant: valid autograd fixture completes backward");
    let grad = x.grad().unwrap().as_slice().to_vec();

    let h = 1e-6;
    for position in 0..4 {
        let mut up = data.to_vec();
        let mut down = data.to_vec();
        up[position] += h;
        down[position] -= h;
        let dot = |v: Vec<f64>| {
            direct_dct2(&v)
                .iter()
                .zip([0.0, 1.0, 0.0, 0.5].iter())
                .map(|(a, b)| a * b)
                .sum::<f64>()
        };
        let numeric = (dot(up) - dot(down)) / (2.0 * h);
        // Central differences at h = 1e-6 carry ~1e-10 truncation + rounding
        // noise; the transpose-oracle tests above pin exactness, so this
        // bound only needs to catch a wrong adjoint (which would miss by O(1)).
        let diff = (grad[position] - numeric).abs();
        assert!(
            diff <= 1e-9,
            "dct2-gradcheck[{position}]: actual={}, expected={}, diff={diff}",
            grad[position],
            numeric
        );
    }
}

#[test]
fn idct2_var_is_identity_adjoint() {
    // idct2∘dct2 = I, so backprop through the pair is the identity:
    // seed e₁ through dct2 then idct2 recovers e₁.
    let x = Var::<f64, MoiraiBackend>::new(
        Tensor::from_slice([4], &[1.0, 2.0, 3.0, 4.0])
            .expect("invariant: test backend operation succeeds"),
        true,
    )
    .expect("invariant: test backend operation succeeds");
    let y = dct2_var(&x).expect("invariant: test FFT backend operation succeeds");
    let z = idct2_var(&y).expect("invariant: test FFT backend operation succeeds");
    let seed = Tensor::from_slice([4], &[0.0, 1.0, 0.0, 0.0])
        .expect("invariant: test backend operation succeeds");
    z.backward_with_seed(seed)
        .expect("invariant: valid autograd fixture completes backward");
    let grad = x.grad().unwrap();
    for (index, &actual) in grad.as_slice().iter().enumerate() {
        let want = if index == 1 { 1.0 } else { 0.0 };
        assert_close(actual, want, &format!("idct2∘dct2[{index}]"));
    }
}

#[test]
fn idct3_var_is_identity_adjoint() {
    let x = Var::<f64, MoiraiBackend>::new(
        Tensor::from_slice([4], &[1.0, 2.0, 3.0, 4.0])
            .expect("invariant: test backend operation succeeds"),
        true,
    )
    .expect("invariant: test backend operation succeeds");
    let y = dct3_var(&x).expect("invariant: test FFT backend operation succeeds");
    let z = idct3_var(&y).expect("invariant: test FFT backend operation succeeds");
    let seed = Tensor::from_slice([4], &[0.0, 0.0, 1.0, 0.0])
        .expect("invariant: test backend operation succeeds");
    z.backward_with_seed(seed)
        .expect("invariant: valid autograd fixture completes backward");
    let grad = x.grad().unwrap();
    for (index, &actual) in grad.as_slice().iter().enumerate() {
        let want = if index == 2 { 1.0 } else { 0.0 };
        assert_close(actual, want, &format!("idct3∘dct3[{index}]"));
    }
}
