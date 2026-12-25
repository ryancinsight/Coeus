//! Verification for the differentiable selective scan (Mamba/S6 recurrence).
//!
//! Two independent oracles:
//!   * Value: a small `L = 3`, `state_dim = 2` recurrence unrolled by hand. The
//!     expected `h_t` follow directly from `h_t = a_bar_t ⊙ h_{t-1} + u_t`
//!     (`h_0 = u_0`), independent of the implementation's loop structure.
//!   * Gradient: central finite differences w.r.t. EACH input (`a_bar`, `u`).
//!     `loss = sum(h)` is a *linear* function of each individual input scalar
//!     (holding the others fixed) — `h_t` is linear in each earlier `a_bar` and
//!     every `u`, and the sum preserves linearity — so the central-difference
//!     truncation error is exactly zero and the only residual is `f32` round-off
//!     `~ eps * |loss| / h`. With `|loss| < ~10`, `eps_f32 = 1.19e-7`, and
//!     `h = 1/64`, that floor is `~ 1.19e-7 * 10 / (1/64) ~= 7.6e-5`; the `1e-3`
//!     tolerance is that floor with a >10x margin for accumulation across the
//!     length-3 temporal reduction. `length = 3` exercises the full temporal
//!     gradient chain (`a_bar` at `t` feeds every later `h`).

use coeus_autograd::{selective_scan, sum, Var};
use coeus_core::MoiraiBackend;
use coeus_tensor::Tensor;

#[test]
fn value_matches_hand_unrolled_recurrence() {
    let backend = MoiraiBackend;
    // Shape [batch=1, length=3, state=2]; two independent channels along axis 2.
    // channel 0: a = 0.5, 0.8, 0.3 ; u = 1.0, 2.0, -0.5
    //   h0 = 1.0 ; h1 = 0.8*1.0 + 2.0 = 2.8 ; h2 = 0.3*2.8 - 0.5 = 0.34
    // channel 1: a = 0.1, 0.2, 0.9 ; u = -1.0, 0.5, 1.5
    //   h0 = -1.0 ; h1 = 0.2*(-1.0) + 0.5 = 0.3 ; h2 = 0.9*0.3 + 1.5 = 1.77
    let a_data = [0.5, 0.1, 0.8, 0.2, 0.3, 0.9];
    let u_data = [1.0, -1.0, 2.0, 0.5, -0.5, 1.5];
    let expected = [1.0f32, -1.0, 2.8, 0.3, 0.34, 1.77];

    let a_bar = Var::new(
        Tensor::from_slice_on([1, 3, 2], &a_data, &backend)
            .expect("invariant: test backend operation succeeds"),
        false,
    )
    .expect("invariant: test backend operation succeeds");
    let u = Var::new(
        Tensor::from_slice_on([1, 3, 2], &u_data, &backend)
            .expect("invariant: test backend operation succeeds"),
        false,
    )
    .expect("invariant: test backend operation succeeds");
    let h = selective_scan(&a_bar, &u).expect("invariant: test operation succeeds");

    let got = h.tensor.as_slice();
    for (i, (&value, &want)) in got.iter().zip(expected.iter()).enumerate() {
        assert!(
            (value - want).abs() <= 1e-6,
            "h[{i}]: got {value}, expected {want}"
        );
    }
}

// Shape [batch=2, length=3, state=2] — batch > 1 exercises the outer flattening.
const SHAPE: [usize; 3] = [2, 3, 2];
const A_DATA: [f32; 12] = [
    0.5, -0.4, 0.8, 0.2, 0.3, -0.9, 0.6, 0.1, -0.7, 0.4, 0.9, -0.2,
];
const U_DATA: [f32; 12] = [
    1.0, -1.0, 2.0, 0.5, -0.5, 1.5, 0.3, -0.8, 1.2, -0.6, 0.7, -1.1,
];

/// Scalar loss `sum(selective_scan(a_bar, u))` with grad tracking off.
fn loss(a_data: &[f32], u_data: &[f32]) -> f64 {
    let backend = MoiraiBackend;
    let a_bar = Var::new(
        Tensor::from_slice_on(SHAPE, a_data, &backend)
            .expect("invariant: test backend operation succeeds"),
        false,
    )
    .expect("invariant: test backend operation succeeds");
    let u = Var::new(
        Tensor::from_slice_on(SHAPE, u_data, &backend)
            .expect("invariant: test backend operation succeeds"),
        false,
    )
    .expect("invariant: test backend operation succeeds");
    let h = selective_scan(&a_bar, &u).expect("invariant: test operation succeeds");
    h.tensor.as_slice().iter().map(|&v| f64::from(v)).sum()
}

#[test]
fn a_bar_gradient_matches_central_difference() {
    let backend = MoiraiBackend;
    let a_bar = Var::new(
        Tensor::from_slice_on(SHAPE, &A_DATA, &backend)
            .expect("invariant: test backend operation succeeds"),
        true,
    )
    .expect("invariant: test backend operation succeeds");
    let u = Var::new(
        Tensor::from_slice_on(SHAPE, &U_DATA, &backend)
            .expect("invariant: test backend operation succeeds"),
        true,
    )
    .expect("invariant: test backend operation succeeds");
    let h = selective_scan(&a_bar, &u).expect("invariant: test operation succeeds");
    sum(&h)
        .expect("invariant: test operation succeeds")
        .backward()
        .expect("invariant: valid autograd fixture completes backward");
    let analytic = a_bar.grad().expect("tracked a_bar gradient");
    let analytic = analytic.as_slice();

    let step = 1.0f64 / 64.0;
    for i in 0..A_DATA.len() {
        let mut plus = A_DATA;
        let mut minus = A_DATA;
        plus[i] += step as f32;
        minus[i] -= step as f32;
        let fd = (loss(&plus, &U_DATA) - loss(&minus, &U_DATA)) / (2.0 * step);
        assert!(
            (f64::from(analytic[i]) - fd).abs() <= 1e-3,
            "a_bar[{i}]: analytic {}, finite-diff {fd}",
            analytic[i]
        );
    }
}

#[test]
fn u_gradient_matches_central_difference() {
    let backend = MoiraiBackend;
    let a_bar = Var::new(
        Tensor::from_slice_on(SHAPE, &A_DATA, &backend)
            .expect("invariant: test backend operation succeeds"),
        true,
    )
    .expect("invariant: test backend operation succeeds");
    let u = Var::new(
        Tensor::from_slice_on(SHAPE, &U_DATA, &backend)
            .expect("invariant: test backend operation succeeds"),
        true,
    )
    .expect("invariant: test backend operation succeeds");
    let h = selective_scan(&a_bar, &u).expect("invariant: test operation succeeds");
    sum(&h)
        .expect("invariant: test operation succeeds")
        .backward()
        .expect("invariant: valid autograd fixture completes backward");
    let analytic = u.grad().expect("tracked u gradient");
    let analytic = analytic.as_slice();

    let step = 1.0f64 / 64.0;
    for i in 0..U_DATA.len() {
        let mut plus = U_DATA;
        let mut minus = U_DATA;
        plus[i] += step as f32;
        minus[i] -= step as f32;
        let fd = (loss(&A_DATA, &plus) - loss(&A_DATA, &minus)) / (2.0 * step);
        assert!(
            (f64::from(analytic[i]) - fd).abs() <= 1e-3,
            "u[{i}]: analytic {}, finite-diff {fd}",
            analytic[i]
        );
    }
}

/// Reproducible values in `[-0.5, 0.5)` with full mantissas, so that a changed
/// evaluation order shows in the last bit.
fn values(count: usize, seed: u32) -> Vec<f32> {
    let mut state = seed | 1;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state >> 8) as f32 / 16_777_216.0 - 0.5
        })
        .collect()
}

/// Output and both gradients of `sum(selective_scan(a, u) ⊙ seed)`, one channel
/// at a time.
fn per_channel(
    [outer, length, inner]: [usize; 3],
    a: &[f32],
    u: &[f32],
    seed: &[f32],
) -> [Vec<f32>; 3] {
    let mut h = vec![0.0f32; a.len()];
    let mut grad_a = vec![0.0f32; a.len()];
    let mut grad_u = vec![0.0f32; a.len()];
    let at = |o: usize, t: usize, i: usize| (o * length + t) * inner + i;
    for o in 0..outer {
        for i in 0..inner {
            for t in 0..length {
                h[at(o, t, i)] = if t == 0 {
                    u[at(o, t, i)]
                } else {
                    a[at(o, t, i)] * h[at(o, t - 1, i)] + u[at(o, t, i)]
                };
            }
            let mut feedback = 0.0f32;
            for t in (0..length).rev() {
                let g = seed[at(o, t, i)] + feedback;
                grad_u[at(o, t, i)] = g;
                if t > 0 {
                    grad_a[at(o, t, i)] = g * h[at(o, t - 1, i)];
                }
                feedback = a[at(o, t, i)] * g;
            }
        }
    }
    [h, grad_a, grad_u]
}

fn tensor(shape: [usize; 3], values: &[f32]) -> Tensor<f32, MoiraiBackend> {
    Tensor::from_slice_on(shape, values, &MoiraiBackend)
        .expect("invariant: test backend operation succeeds")
}

#[test]
fn memory_order_matches_the_per_channel_recurrence_bit_for_bit() {
    // Channel counts on both sides of the vector widths, with single-step
    // sequences and more than one batch entry.
    for shape in [
        [1, 1, 5],
        [2, 7, 1],
        [2, 6, 3],
        [3, 5, 4],
        [2, 9, 17],
        [1, 33, 64],
    ] {
        let count = shape.iter().product();
        let (a, u, seed) = (values(count, 3), values(count, 5), values(count, 7));
        let [h, grad_a, grad_u] = per_channel(shape, &a, &u, &seed);
        for (track_a, track_u) in [(true, true), (true, false), (false, true)] {
            let a = Var::new(tensor(shape, &a), track_a).expect("invariant: valid fixture");
            let u = Var::new(tensor(shape, &u), track_u).expect("invariant: valid fixture");
            let output = selective_scan(&a, &u).expect("invariant: test operation succeeds");
            assert_eq!(output.tensor.as_slice(), h);
            output
                .backward_with_seed(tensor(shape, &seed))
                .expect("invariant: valid autograd fixture completes backward");
            for (var, tracked, expected) in [(&a, track_a, &grad_a), (&u, track_u, &grad_u)] {
                assert_eq!(
                    var.grad().map(|grad| grad.as_slice().to_vec()),
                    tracked.then(|| expected.clone())
                );
            }
        }
    }
}

#[test]
fn one_variable_as_both_inputs_adds_both_gradients() {
    let shape = [2, 5, 6];
    let (x, seed) = (values(60, 11), values(60, 13));
    let [h, grad_a, grad_u] = per_channel(shape, &x, &x, &seed);
    let var = Var::new(tensor(shape, &x), true).expect("invariant: valid fixture");
    let output = selective_scan(&var, &var).expect("invariant: test operation succeeds");
    assert_eq!(output.tensor.as_slice(), h);
    output
        .backward_with_seed(tensor(shape, &seed))
        .expect("invariant: valid autograd fixture completes backward");
    let expected: Vec<f32> = grad_a.iter().zip(&grad_u).map(|(a, u)| a + u).collect();
    assert_eq!(
        var.grad().expect("tracked gradient").as_slice(),
        expected.as_slice()
    );
}

#[test]
fn permuted_inputs_scan_in_logical_order() {
    let stored = [4, 6, 3];
    let a = tensor(stored, &values(72, 17)).permute(&[2, 1, 0]);
    let u = tensor(stored, &values(72, 19)).permute(&[2, 1, 0]);
    let dense = |view: &Tensor<f32, MoiraiBackend>| {
        view.to_contiguous()
            .expect("invariant: test backend operation succeeds")
            .as_slice()
            .to_vec()
    };
    let [h, ..] = per_channel([3, 6, 4], &dense(&a), &dense(&u), &[0.0; 72]);
    let a = Var::new(a, false).expect("invariant: valid fixture");
    let u = Var::new(u, false).expect("invariant: valid fixture");
    let output = selective_scan(&a, &u).expect("invariant: test operation succeeds");
    assert_eq!(output.tensor.as_slice(), h);
}

#[test]
fn a_gradient_of_another_shape_is_refused_and_nothing_is_written() {
    let shape = [2, 5, 6];
    for installed in [vec![2, 6, 5], vec![60], vec![1, 5, 6], vec![2, 2, 5, 6]] {
        let a = Var::new(tensor(shape, &values(60, 3)), true).expect("invariant: valid fixture");
        let u = Var::new(tensor(shape, &values(60, 5)), true).expect("invariant: valid fixture");
        let output = selective_scan(&a, &u).expect("invariant: test operation succeeds");
        u.set_grad(
            Tensor::zeros_on(installed.clone(), &MoiraiBackend)
                .expect("invariant: test backend operation succeeds"),
        );
        output
            .backward_with_seed(tensor(shape, &values(60, 7)))
            .expect_err("the installed gradient has the wrong shape");
        let grad_a = a.grad().expect("tracked gradient");
        assert!(grad_a.as_slice().iter().all(|&g| g == 0.0), "{installed:?}");
    }
}
