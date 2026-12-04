#![expect(
    clippy::unwrap_used,
    reason = "test/bench/example code asserts and reports by design"
)]

//! Half-spectrum FFT values: prefixes, roundtrips, mirrored adjoints, folds.

use coeus_autograd::Var;
use coeus_core::{Complex, MoiraiBackend};
use coeus_fft::{
    fft_2d, irfft_1d, irfft_1d_var, irfft_2d, irfft_2d_var, irfft_3d, irfft_3d_var, rfft_1d,
    rfft_1d_var, rfft_2d, rfft_2d_var, rfft_3d, rfft_3d_var,
};
use coeus_tensor::Tensor;

fn assert_close(actual: f64, expected: f64, label: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= 1e-10,
        "{label}: actual={actual}, expected={expected}, diff={diff}"
    );
}

#[test]
fn rfft_1d_matches_full_spectrum_prefix_and_roundtrips() {
    // Half spectrum of [1,2,3,4] is the first three bins of the full DFT:
    // X = [10, -2+2i, -2, -2-2i]; half keeps [10, -2+2i, -2].
    let signal = Tensor::<f64, MoiraiBackend>::from_slice([4], &[1.0, 2.0, 3.0, 4.0])
        .expect("invariant: test backend operation succeeds");
    let half = rfft_1d(&signal).expect("invariant: test FFT backend operation succeeds");
    assert_eq!(half.shape(), &[3]);
    let expected = [
        Complex::new(10.0, 0.0),
        Complex::new(-2.0, 2.0),
        Complex::new(-2.0, 0.0),
    ];
    for (index, (&actual, &want)) in half.as_slice().iter().zip(expected.iter()).enumerate() {
        assert_close(actual.re, want.re, &format!("rfft[{index}].re"));
        assert_close(actual.im, want.im, &format!("rfft[{index}].im"));
    }

    let reconstructed = irfft_1d(&half, 4).expect("invariant: test FFT backend operation succeeds");
    for (index, (&actual, &want)) in reconstructed
        .as_slice()
        .iter()
        .zip(signal.as_slice())
        .enumerate()
    {
        assert_close(actual, want, &format!("irfft[{index}]"));
    }
}

#[test]
fn rfft_1d_odd_length_roundtrips() {
    // Odd n = 5: half holds 3 bins; the Nyquist bin has no mirror image.
    let data: Vec<f64> = (0..5).map(|i| (i as f64 * 0.37).sin() - 0.2).collect();
    let signal = Tensor::<f64, MoiraiBackend>::from_slice([5], &data)
        .expect("invariant: test backend operation succeeds");
    let half = rfft_1d(&signal).expect("invariant: test FFT backend operation succeeds");
    assert_eq!(half.shape(), &[3]);
    let reconstructed = irfft_1d(&half, 5).expect("invariant: test FFT backend operation succeeds");
    for (index, (&actual, &want)) in reconstructed.as_slice().iter().zip(data.iter()).enumerate() {
        assert_close(actual, want, &format!("irfft5[{index}]"));
    }
}

#[test]
fn rfft_1d_var_accumulates_mirrored_adjoint_gradient() {
    // Seed only the DC half-bin: dx = N*ifft(mirror([1,0,0])) is constant 1s.
    let x = Var::<f64, MoiraiBackend>::new(
        Tensor::from_slice([4], &[1.0, 2.0, 3.0, 4.0])
            .expect("invariant: test backend operation succeeds"),
        true,
    )
    .expect("invariant: test backend operation succeeds");
    let y = rfft_1d_var(&x).expect("invariant: test FFT backend operation succeeds");
    let seed = Tensor::from_slice(
        [3],
        &[
            Complex::new(1.0, 0.0),
            Complex::new(0.0, 0.0),
            Complex::new(0.0, 0.0),
        ],
    )
    .expect("invariant: test backend operation succeeds");
    y.backward_with_seed(seed)
        .expect("invariant: valid autograd fixture completes backward");
    let grad = x.grad().unwrap();
    for (index, &actual) in grad.as_slice().iter().enumerate() {
        assert_close(actual, 1.0, &format!("drfft_dx[{index}]"));
    }
}

#[test]
fn irfft_1d_var_folds_mirror_lanes_into_half_gradient() {
    // Seed a delta at output position 0 with n = 4: the full adjoint is
    // uniform 1/4 per bin, and the fold doubles the interior bin (k=1 gets
    // its own lane plus its mirror's conjugate).
    let half = Var::<Complex<f64>, MoiraiBackend>::new(
        Tensor::from_slice(
            [3],
            &[
                Complex::new(0.3, 0.0),
                Complex::new(0.1, 0.2),
                Complex::new(-0.4, 0.0),
            ],
        )
        .expect("invariant: test backend operation succeeds"),
        true,
    )
    .expect("invariant: test backend operation succeeds");
    let y = irfft_1d_var(&half, 4).expect("invariant: test FFT backend operation succeeds");
    let seed = Tensor::from_slice([4], &[1.0, 0.0, 0.0, 0.0])
        .expect("invariant: test backend operation succeeds");
    y.backward_with_seed(seed)
        .expect("invariant: valid autograd fixture completes backward");
    let grad = half.grad().unwrap();
    // fft([1,0,0,0]) = [1,1,1,1]; fold gives [1/4, (1+1)/4, 1/4] = [0.25, 0.5, 0.25].
    let expected = [0.25, 0.5, 0.25];
    for (index, (&actual, &want)) in grad.as_slice().iter().zip(expected.iter()).enumerate() {
        assert_close(actual.re, want, &format!("dirfft[{index}].re"));
        assert_close(actual.im, 0.0, &format!("dirfft[{index}].im"));
    }
}

#[test]
fn rfft_2d_matches_full_prefix_and_roundtrips() {
    // Even-width [2,2] field: half width is 2/2 + 1 = 2, so no truncation;
    // this pins the row-major bin layout and the DC bin exactly.
    // Full 2-D DFT of [[1,2],[3,4]]: X = [[10,-2],[-4,0]].
    let signal = Tensor::<f64, MoiraiBackend>::from_slice([2, 2], &[1.0, 2.0, 3.0, 4.0])
        .expect("invariant: test backend operation succeeds");
    let half = rfft_2d(&signal).expect("invariant: test FFT backend operation succeeds");
    assert_eq!(half.shape(), &[2, 2]);
    let expected = [
        Complex::new(10.0, 0.0),
        Complex::new(-2.0, 0.0),
        Complex::new(-4.0, 0.0),
        Complex::new(0.0, 0.0),
    ];
    // NOTE: this expectation pins the row-major full-spectrum layout of the
    // half bins (the last axis is the truncated one). If Apollo ever changes
    // which axis it halves, this test names the new layout rather than passing
    // silently.
    for (index, (&actual, &want)) in half.as_slice().iter().zip(expected.iter()).enumerate() {
        assert_close(actual.re, want.re, &format!("rfft2d[{index}].re"));
        assert_close(actual.im, want.im, &format!("rfft2d[{index}].im"));
    }

    let reconstructed =
        irfft_2d(&half, 2, 2).expect("invariant: test FFT backend operation succeeds");
    for (index, (&actual, &want)) in reconstructed
        .as_slice()
        .iter()
        .zip(signal.as_slice())
        .enumerate()
    {
        assert_close(actual, want, &format!("irfft2d[{index}]"));
    }
}

#[test]
fn rfft_2d_truncates_last_axis_like_full_prefix() {
    // Odd-width [2,3] field: half width is 3/2 + 1 = 2. The half spectrum
    // must equal the full spectrum's [.., 0..2] prefix bin for bin; this is
    // the defining contract of the truncation.
    let data: Vec<f64> = (0..6).map(|i| (i as f64 * 0.37).sin() - 0.2).collect();
    let signal = Tensor::<f64, MoiraiBackend>::from_slice([2, 3], &data)
        .expect("invariant: test backend operation succeeds");
    let half = rfft_2d(&signal).expect("invariant: test FFT backend operation succeeds");
    assert_eq!(half.shape(), &[2, 2]);
    let full = fft_2d(&signal).expect("invariant: test FFT backend operation succeeds");
    let full_slice = full.as_slice();
    for row in 0..2 {
        for (lane, &got) in half.as_slice()[row * 2..row * 2 + 2].iter().enumerate() {
            let want = full_slice[row * 3 + lane];
            assert_close(got.re, want.re, &format!("prefix[{row},{lane}].re"));
            assert_close(got.im, want.im, &format!("prefix[{row},{lane}].im"));
        }
    }
}

#[test]
fn rfft_2d_rectangular_roundtrips() {
    // Non-square [2, 3]: half width is 3/2 + 1 = 2.
    let data: Vec<f64> = (0..6).map(|i| (i as f64 * 0.37).sin() - 0.2).collect();
    let signal = Tensor::<f64, MoiraiBackend>::from_slice([2, 3], &data)
        .expect("invariant: test backend operation succeeds");
    let half = rfft_2d(&signal).expect("invariant: test FFT backend operation succeeds");
    assert_eq!(half.shape(), &[2, 2]);
    let reconstructed =
        irfft_2d(&half, 2, 3).expect("invariant: test FFT backend operation succeeds");
    for (index, (&actual, &want)) in reconstructed.as_slice().iter().zip(data.iter()).enumerate() {
        assert_close(actual, want, &format!("irfft2d[{index}]"));
    }
}

#[test]
fn rfft_3d_dc_bin_is_sum_and_roundtrips() {
    // X[0,0,0] = sum of all 8 inputs = 36.
    let signal = Tensor::<f64, MoiraiBackend>::from_slice(
        [2, 2, 2],
