#![expect(
    clippy::unwrap_used,
    reason = "test/bench/example code asserts and reports by design"
)]

//! 1-D DST-II/DST-III values: direct references, roundtrips, transpose oracles.

use coeus_autograd::Var;
use coeus_core::{FloatElement, MoiraiBackend};
use coeus_fft::{dst2, dst2_var, dst3, dst3_var, idst2, idst2_var, idst3, idst3_var};
use coeus_tensor::Tensor;

fn assert_close(actual: f64, expected: f64, label: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= 1e-10,
        "{label}: actual={actual}, expected={expected}, diff={diff}"
    );
}

/// Direct O(N²) DST-II reference: `Y[k] = Σ_n x[n]·sin(π(k+1)(2n+1)/2N)`.
fn direct_dst2(signal: &[f64]) -> Vec<f64> {
    let n = signal.len();
    (0..n)
        .map(|k| {
            signal
                .iter()
                .enumerate()
                .map(|(index, value)| {
                    value
                        * (std::f64::consts::PI
                            * f64::from_count(k + 1)
                            * f64::from_count(2 * index + 1)
                            / f64::from_count(2 * n))
                        .sin()
                })
                .sum()
        })
        .collect()
}

/// Direct O(N²) DST-III reference (halved-last):
/// `Y[n] = Σ_{k<N−1} y[k]·sin(π(k+1)(2n+1)/2N) + (y[N−1]/2)·(−1)ⁿ`.
fn direct_dst3(signal: &[f64]) -> Vec<f64> {
    let n = signal.len();
    (0..n)
        .map(|position| {
            signal
                .iter()
                .enumerate()
                .map(|(k, value)| {
                    let weight = if k + 1 == n { 0.5 } else { 1.0 };
                    weight
                        * value
                        * (std::f64::consts::PI
                            * f64::from_count(k + 1)
                            * f64::from_count(2 * position + 1)
                            / f64::from_count(2 * n))
                        .sin()
                })
                .sum()
        })
        .collect()
}

#[test]
fn dst2_matches_direct_reference() {
    let data = [1.0, 2.0, 3.0, 0.5, -1.0];
    let signal = Tensor::<f64, MoiraiBackend>::from_slice([5], &data)
        .expect("invariant: test backend operation succeeds");

    let spectrum = dst2(&signal).expect("invariant: test FFT backend operation succeeds");
    let expected = direct_dst2(&data);
    assert_eq!(spectrum.shape(), &[5]);
    for (index, (&actual, &want)) in spectrum.as_slice().iter().zip(expected.iter()).enumerate() {
        assert_close(actual, want, &format!("dst2[{index}]"));
    }
}

#[test]
fn dst3_matches_direct_reference() {
    let data = [2.0, -1.0, 0.5, 3.0, 1.0, -0.5];
    let signal = Tensor::<f64, MoiraiBackend>::from_slice([6], &data)
        .expect("invariant: test backend operation succeeds");

    let spectrum = dst3(&signal).expect("invariant: test FFT backend operation succeeds");
    let expected = direct_dst3(&data);
    assert_eq!(spectrum.shape(), &[6]);
    for (index, (&actual, &want)) in spectrum.as_slice().iter().zip(expected.iter()).enumerate() {
        assert_close(actual, want, &format!("dst3[{index}]"));
    }
}

#[test]
fn dst_roundtrips_through_scaled_inverse() {
    // idst2(dst2(x)) == x and idst3(dst3(x)) == x: the (2/N) scale is exact.
    let data = [1.0, -2.0, 3.0, 0.25, -0.5, 2.0, 1.5];
    let signal = Tensor::<f64, MoiraiBackend>::from_slice([7], &data)
        .expect("invariant: test backend operation succeeds");

    let forward2 = dst2(&signal).expect("invariant: test FFT backend operation succeeds");
    let back2 = idst2(&forward2).expect("invariant: test FFT backend operation succeeds");
    for (index, (&actual, &want)) in back2.as_slice().iter().zip(data.iter()).enumerate() {
        assert_close(actual, want, &format!("idst2[{index}]"));
    }

    let forward3 = dst3(&signal).expect("invariant: test FFT backend operation succeeds");
    let back3 = idst3(&forward3).expect("invariant: test FFT backend operation succeeds");
    for (index, (&actual, &want)) in back3.as_slice().iter().zip(data.iter()).enumerate() {
        assert_close(actual, want, &format!("idst3[{index}]"));
    }
}

#[test]
fn dst2_var_matches_transpose_oracle() {
    // dx = D2sᵀ·g with g = e₀: dx[n] = sin(π(2n+1)/8) for N = 4.
    // The backward computes dct3 of the doubled-zero reversed seed.
    let x = Var::<f64, MoiraiBackend>::new(
        Tensor::from_slice([4], &[1.0, 2.0, 3.0, 4.0])
            .expect("invariant: test backend operation succeeds"),
        true,
    )
    .expect("invariant: test backend operation succeeds");
    let y = dst2_var(&x).expect("invariant: test FFT backend operation succeeds");
    let seed = Tensor::from_slice([4], &[1.0, 0.0, 0.0, 0.0])
        .expect("invariant: test backend operation succeeds");
    y.backward_with_seed(seed)
        .expect("invariant: valid autograd fixture completes backward");
    let expected = [
        (std::f64::consts::PI / 8.0).sin(),
        (3.0 * std::f64::consts::PI / 8.0).sin(),
        (5.0 * std::f64::consts::PI / 8.0).sin(),
        (7.0 * std::f64::consts::PI / 8.0).sin(),
    ];
    let grad = x.grad().unwrap();
    for (index, (&actual, &want)) in grad.as_slice().iter().zip(expected.iter()).enumerate() {
        assert_close(actual, want, &format!("ddst2[{index}]"));
    }
}

#[test]
fn dst3_var_matches_transpose_oracle() {
    // dx = D3sᵀ·e₃ = row 3 of D3s (outputs index the rows):
    // [sin(7π/8), sin(7π/4), sin(21π/8) = sin(5π/8), −1/2].
    let x = Var::<f64, MoiraiBackend>::new(
        Tensor::from_slice([4], &[1.0, 2.0, 3.0, 4.0])
            .expect("invariant: test backend operation succeeds"),
        true,
    )
    .expect("invariant: test backend operation succeeds");
    let y = dst3_var(&x).expect("invariant: test FFT backend operation succeeds");
    let seed = Tensor::from_slice([4], &[0.0, 0.0, 0.0, 1.0])
        .expect("invariant: test backend operation succeeds");
    y.backward_with_seed(seed)
        .expect("invariant: valid autograd fixture completes backward");
    let expected = [
        (7.0 * std::f64::consts::PI / 8.0).sin(),
        (7.0 * std::f64::consts::PI / 4.0).sin(),
        (5.0 * std::f64::consts::PI / 8.0).sin(),
        -0.5,
    ];
    let grad = x.grad().unwrap();
    for (index, (&actual, &want)) in grad.as_slice().iter().zip(expected.iter()).enumerate() {
        assert_close(actual, want, &format!("ddst3[{index}]"));
    }
}

#[test]
fn dst2_var_matches_finite_differences() {
    let data = [0.5, -1.0, 2.0, 1.5];
    let x = Var::<f64, MoiraiBackend>::new(
        Tensor::from_slice([4], &data).expect("invariant: test backend operation succeeds"),
        true,
    )
    .expect("invariant: test backend operation succeeds");
    let y = dst2_var(&x).expect("invariant: test FFT backend operation succeeds");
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
            direct_dst2(&v)
                .iter()
                .zip([0.0, 1.0, 0.0, 0.5].iter())
                .map(|(a, b)| a * b)
                .sum::<f64>()
        };
        let numeric = (dot(up) - dot(down)) / (2.0 * h);
        let diff = (grad[position] - numeric).abs();
        assert!(
            diff <= 1e-9,
            "dst2-gradcheck[{position}]: actual={}, expected={}, diff={diff}",
            grad[position],
            numeric
        );
    }
}

#[test]
fn idst2_var_is_identity_adjoint() {
    // idst2∘dst2 = I, so backprop through the pair is the identity.
    let x = Var::<f64, MoiraiBackend>::new(
        Tensor::from_slice([4], &[1.0, 2.0, 3.0, 4.0])
            .expect("invariant: test backend operation succeeds"),
        true,
    )
    .expect("invariant: test backend operation succeeds");
    let y = dst2_var(&x).expect("invariant: test FFT backend operation succeeds");
    let z = idst2_var(&y).expect("invariant: test FFT backend operation succeeds");
    let seed = Tensor::from_slice([4], &[0.0, 1.0, 0.0, 0.0])
        .expect("invariant: test backend operation succeeds");
    z.backward_with_seed(seed)
        .expect("invariant: valid autograd fixture completes backward");
    let grad = x.grad().unwrap();
    for (index, &actual) in grad.as_slice().iter().enumerate() {
        let want = if index == 1 { 1.0 } else { 0.0 };
        assert_close(actual, want, &format!("idst2∘dst2[{index}]"));
    }
}

#[test]
fn idst3_var_is_identity_adjoint() {
    let x = Var::<f64, MoiraiBackend>::new(
        Tensor::from_slice([4], &[1.0, 2.0, 3.0, 4.0])
            .expect("invariant: test backend operation succeeds"),
        true,
    )
    .expect("invariant: test backend operation succeeds");
    let y = dst3_var(&x).expect("invariant: test FFT backend operation succeeds");
    let z = idst3_var(&y).expect("invariant: test FFT backend operation succeeds");
    let seed = Tensor::from_slice([4], &[0.0, 0.0, 1.0, 0.0])
        .expect("invariant: test backend operation succeeds");
    z.backward_with_seed(seed)
        .expect("invariant: valid autograd fixture completes backward");
    let grad = x.grad().unwrap();
    for (index, &actual) in grad.as_slice().iter().enumerate() {
        let want = if index == 2 { 1.0 } else { 0.0 };
        assert_close(actual, want, &format!("idst3∘dst3[{index}]"));
    }
}
