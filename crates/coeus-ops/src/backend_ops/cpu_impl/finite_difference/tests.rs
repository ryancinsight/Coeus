//! Contract tests for the CPU finite-difference seam.
//!
//! These run through a real backend rather than the provider directly, because
//! the backend is what a consumer calls. The oracles are the provider's own
//! result (bitwise, since the seam is supposed to be a borrow and not a
//! recomputation) and the adjoint identity the FDTD leapfrog rests on.

#![expect(
    clippy::unwrap_used,
    reason = "test assertions surface failures immediately by design"
)]

use super::*;
use crate::backend_ops::traits::{FiniteDifference3DOps, StaggeredPairOps};
use crate::Spacing3;
use aequitas::systems::si::dimensions::Length as LengthDimension;
use aequitas::systems::si::quantities::Length;
use aequitas::systems::si::units::{Meter, Millimeter};
use aequitas::unit::Unit;
use coeus_core::{BackendError, ComputeBackend, CpuAddressableStorage, Layout, SequentialBackend};

const SHAPE: [usize; 3] = [6, 5, 7];

/// Three spacings in one aequitas length unit, named in axis order.
fn in_unit<U: Unit<LengthDimension>>(x: f64, y: f64, z: f64) -> Spacing3<f64> {
    Spacing3::new(
        Length::from_unit::<U>(x),
        Length::from_unit::<U>(y),
        Length::from_unit::<U>(z),
    )
}

fn layout() -> Layout {
    Layout::new(SHAPE.to_vec().into())
}

fn leto_layout() -> LetoLayout<3> {
    LetoLayout::<3>::try_new(
        SHAPE,
        [(SHAPE[1] * SHAPE[2]) as isize, SHAPE[2] as isize, 1],
        0,
    )
    .expect("row-major layout over a non-empty shape")
}

/// A non-separable field, so an axis mix-up cannot pass unnoticed.
fn field() -> Vec<f64> {
    let mut values = Vec::with_capacity(SHAPE[0] * SHAPE[1] * SHAPE[2]);
    for i in 0..SHAPE[0] {
        for j in 0..SHAPE[1] {
            for k in 0..SHAPE[2] {
                let x = i as f64 * 0.37;
                let y = j as f64 * 0.53;
                let z = k as f64 * 0.71;
                values.push(x.sin() * y.cos() + z.sin() * 0.75);
            }
        }
    }
    values
}

fn on_device(
    backend: &SequentialBackend,
    values: &[f64],
) -> <SequentialBackend as ComputeBackend>::DeviceBuffer<f64> {
    // SAFETY: `copy_to_device` initializes every element before the test reads the buffer.
    let mut buffer = unsafe { backend.allocate::<f64>(values.len()) }
        .expect("invariant: test backend storage operation succeeds");
    backend
        .copy_to_device(values, &mut buffer)
        .expect("invariant: test backend storage operation succeeds");
    buffer
}

/// The seam computes what the provider computes, bitwise — because it is the
/// provider's kernel writing into the caller's own storage. Any difference
/// would mean the adaptation copied, reordered, or reimplemented something.
fn assert_pair_matches_provider(order: usize, spacing: Spacing3<f64>) {
    use leto::{Array3, ArrayView3 as View};

    let backend = SequentialBackend;
    let host = field();
    let pair = backend.prepare_staggered_pair(order, spacing).unwrap();
    let reference = StaggeredLeapfrog3D::<f64>::new(order, spacing).unwrap();

    for axis in [Axis::X, Axis::Y, Axis::Z] {
        for divergence in [false, true] {
            let input = on_device(&backend, &host);
            let mut output = backend
                .allocate_zeroed::<f64>(host.len())
                .expect("invariant: test backend storage operation succeeds");
            if divergence {
                backend
                    .staggered_divergence(&pair, axis, &input, &layout(), &mut output, &layout())
                    .unwrap();
            } else {
                backend
                    .staggered_gradient(&pair, axis, &input, &layout(), &mut output, &layout())
                    .unwrap();
            }

            let mut expected = Array3::<f64>::zeros(SHAPE);
            let view = View::try_new(leto_layout(), host.as_slice()).unwrap();
            if divergence {
                reference
                    .divergence_into(axis, view, &mut expected.view_mut())
                    .unwrap();
            } else {
                reference
                    .gradient_into(axis, view, &mut expected.view_mut())
                    .unwrap();
            }

            let operator = if divergence { "divergence" } else { "gradient" };
            for (index, &value) in output.as_slice().iter().enumerate() {
                let i = index / (SHAPE[1] * SHAPE[2]);
                let j = (index / SHAPE[2]) % SHAPE[1];
                let k = index % SHAPE[2];
                assert_eq!(
                    value,
                    expected[[i, j, k]],
                    "{operator}, axis {axis:?}, cell ({i}, {j}, {k})"
                );
            }
        }
    }
}

#[test]
fn the_staggered_pair_matches_the_provider_bitwise() {
    assert_pair_matches_provider(4, Spacing3::from_metres(1.5e-3, 2.5e-3, 0.5e-3));
}

#[test]
fn millimetre_spacing_matches_the_provider_bitwise() {
    assert_pair_matches_provider(4, in_unit::<Millimeter>(0.1, 0.2, 0.4));
}

/// The adjoint identity survives the seam. This is the property a conservative
/// leapfrog rests on, asserted through the backend because that is what a
/// consumer calls.
#[test]
fn the_pair_stays_a_negative_adjoint_through_the_seam() {
    let backend = SequentialBackend;
    let p = field();
    let u: Vec<f64> = field().iter().rev().map(|v| v * 0.6 + 0.1).collect();
    let pair = backend
        .prepare_staggered_pair(6, Spacing3::from_metres(1.0, 1.0, 1.0))
        .unwrap();

    for axis in [Axis::X, Axis::Y, Axis::Z] {
        let p_device = on_device(&backend, &p);
        let mut grad = backend
            .allocate_zeroed::<f64>(p.len())
            .expect("invariant: test backend storage operation succeeds");
        backend
            .staggered_gradient(&pair, axis, &p_device, &layout(), &mut grad, &layout())
            .unwrap();

        let u_device = on_device(&backend, &u);
        let mut div = backend
            .allocate_zeroed::<f64>(u.len())
            .expect("invariant: test backend storage operation succeeds");
        backend
            .staggered_divergence(&pair, axis, &u_device, &layout(), &mut div, &layout())
            .unwrap();

        let left: f64 = grad.as_slice().iter().zip(&u).map(|(a, b)| a * b).sum();
        let right: f64 = -p
            .iter()
            .zip(div.as_slice())
            .map(|(a, b)| a * b)
            .sum::<f64>();
        // Both sides sum the same products in different orders, so the bound is
        // the accumulated rounding of a length-N sum.
        let bound = 64.0 * f64::EPSILON * left.abs().max(right.abs()) * p.len() as f64;
        assert!(
            (left - right).abs() <= bound,
            "axis {axis:?}: {left:e} vs {right:e} (bound {bound:e})"
        );
        assert!(
            left.abs() > 1e-6,
            "axis {axis:?}: the identity held trivially"
        );
    }
}

#[test]
fn the_fixed_schemes_reach_every_axis() {
    let backend = SequentialBackend;
    // A constant field differentiates to zero under every central scheme, walls
    // included, on every axis.
    let flat = vec![2.75_f64; SHAPE[0] * SHAPE[1] * SHAPE[2]];
    for scheme in [
        FiniteDifference3DScheme::CentralSecondOrder,
        FiniteDifference3DScheme::CentralFourthOrder,
    ] {
        for axis in [Axis::X, Axis::Y, Axis::Z] {
            let input = on_device(&backend, &flat);
            let mut output = backend
                .allocate_zeroed::<f64>(flat.len())
                .expect("invariant: test backend storage operation succeeds");
            backend
                .finite_difference(
                    scheme,
                    axis,
                    Spacing3::from_metres(1.0, 1.0, 1.0),
                    &input,
                    &layout(),
                    &mut output,
                    &layout(),
                )
                .unwrap();
            for &value in output.as_slice() {
                assert_eq!(value, 0.0, "{scheme:?} on {axis:?}");
            }
        }
    }
}

/// A layout the stencils cannot serve is refused by name at the boundary, not
/// mis-swept inside a kernel.
#[test]
fn a_layout_the_stencils_cannot_serve_is_refused() {
    let backend = SequentialBackend;
    let host = field();
    let pair = backend
        .prepare_staggered_pair(2, Spacing3::from_metres(1.0, 1.0, 1.0))
        .unwrap();
    let input = on_device(&backend, &host);
    let mut output = backend
        .allocate_zeroed::<f64>(host.len())
        .expect("invariant: test backend storage operation succeeds");

    let rank2 = Layout::new(vec![SHAPE[0], SHAPE[1] * SHAPE[2]].into());
    assert!(backend
        .staggered_gradient(&pair, Axis::X, &input, &rank2, &mut output, &layout())
        .is_err());
    assert!(backend
        .staggered_gradient(&pair, Axis::X, &input, &layout(), &mut output, &rank2)
        .is_err());
}

#[test]
fn preparation_rejects_orders_the_derivation_does_not_cover() {
    let backend = SequentialBackend;
    let metres = Spacing3::from_metres(1.0, 1.0, 1.0);
    assert!(backend.prepare_staggered_pair(3, metres).is_err());
    assert!(backend.prepare_staggered_pair(0, metres).is_err());
    assert!(backend
        .prepare_staggered_pair(2, Spacing3::from_metres(0.0, 1.0, 1.0))
        .is_err());
    assert!(backend.prepare_staggered_pair(8, metres).is_ok());
}

/// The seam reports the provider's own rejection. A second local check would
/// be free to drift from `StaggeredLeapfrog3D::new`.
#[test]
fn preparation_forwards_the_provider_rejection() {
    let backend = SequentialBackend;
    let cases = [
        (3, Spacing3::from_metres(1.0, 1.0, 1.0)),
        (0, Spacing3::from_metres(1.0, 1.0, 1.0)),
        (2, Spacing3::from_metres(0.0, 1.0, 1.0)),
        (2, Spacing3::from_metres(f64::NAN, 1.0, 1.0)),
        (2, in_unit::<Millimeter>(0.0, 0.1, 0.1)),
        (2, in_unit::<Millimeter>(-0.1, 0.1, 0.1)),
    ];
    for (order, spacing) in cases {
        let provider = StaggeredLeapfrog3D::new(order, spacing).unwrap_err();
        match backend.prepare_staggered_pair(order, spacing).unwrap_err() {
            BackendError::Storage { operation, reason } => {
                assert_eq!(operation, "prepare_staggered_pair");
                assert_eq!(reason, provider.to_string());
            }
            other => panic!("expected a provider rejection, got {other:?}"),
        }
    }
}

/// 0.1 mm and 0.1 m are different lengths. The x-gradient scales by the
/// aequitas ratio of those lengths.
#[test]
fn a_millimetre_grid_is_a_different_length_from_the_same_number_of_metres() {
    let millimetres = in_unit::<Millimeter>(0.1, 0.1, 0.1);
    let metres = in_unit::<Meter>(0.1, 0.1, 0.1);
    let ratio = metres.x.into_base() / millimetres.x.into_base();
    assert!(ratio > 10.0, "metre/millimetre ratio {ratio}");

    let backend = SequentialBackend;
    let host = field();
    let gradient = |spacing| {
        let pair = backend.prepare_staggered_pair(4, spacing).unwrap();
        let input = on_device(&backend, &host);
        let mut output = backend
            .allocate_zeroed::<f64>(host.len())
            .expect("invariant: test backend storage operation succeeds");
        backend
            .staggered_gradient(&pair, Axis::X, &input, &layout(), &mut output, &layout())
            .unwrap();
        output.as_slice().to_vec()
    };
    let fine = gradient(millimetres);
    let coarse = gradient(metres);
    assert!(
        fine.iter().any(|value| value.abs() > 1.0e-6),
        "millimetre gradient was identically zero"
    );
    for (index, (&fine, &coarse)) in fine.iter().zip(&coarse).enumerate() {
        let expected = coarse * ratio;
        let scale = expected.abs().max(fine.abs()).max(1.0);
        let bound = 16.0 * f64::EPSILON * scale;
        assert!(
            (fine - expected).abs() <= bound,
            "cell {index}: {fine} vs {expected} (ratio {ratio}, bound {bound:e})"
        );
    }
}

/// Naming `x` and `z` is what the x-gradient reads. Swapping those fields
/// changes the derivative.
#[test]
fn swapping_named_axes_changes_the_x_gradient() {
    let named = Spacing3::from_metres(2.0e-4, 1.0e-4, 0.5e-4);
    let swapped = Spacing3 {
        x: named.z,
        y: named.y,
        z: named.x,
    };
    let backend = SequentialBackend;
    let host = field();
    let gradient = |spacing: Spacing3<f64>| {
        let pair = backend.prepare_staggered_pair(2, spacing).unwrap();
        let input = on_device(&backend, &host);
        let mut output = backend
            .allocate_zeroed::<f64>(host.len())
            .expect("invariant: test backend storage operation succeeds");
        backend
            .staggered_gradient(&pair, Axis::X, &input, &layout(), &mut output, &layout())
            .unwrap();
        output.as_slice().to_vec()
    };
    assert_ne!(gradient(named), gradient(swapped));
}

#[test]
fn fixed_scheme_millimetre_spacing_matches_the_provider() {
    use leto::{Array3, ArrayView3 as View};

    let backend = SequentialBackend;
    let host = field();
    let spacing = in_unit::<Millimeter>(0.5, 0.25, 1.0);
    let scheme = FiniteDifference3DScheme::CentralSecondOrder;
    let operator = FiniteDifference3D::new(scheme, spacing).unwrap();
    let input = on_device(&backend, &host);
    let mut output = backend
        .allocate_zeroed::<f64>(host.len())
        .expect("invariant: test backend storage operation succeeds");
    backend
        .finite_difference(
            scheme,
            Axis::X,
            spacing,
            &input,
            &layout(),
            &mut output,
            &layout(),
        )
        .unwrap();

    let mut expected = Array3::<f64>::zeros(SHAPE);
    let view = View::try_new(leto_layout(), host.as_slice()).unwrap();
    operator
        .apply_x_into(view, &mut expected.view_mut())
        .unwrap();
    for (index, &value) in output.as_slice().iter().enumerate() {
        let i = index / (SHAPE[1] * SHAPE[2]);
        let j = (index / SHAPE[2]) % SHAPE[1];
        let k = index % SHAPE[2];
        assert_eq!(value, expected[[i, j, k]], "cell ({i}, {j}, {k})");
    }
}

/// Leto's factor is `Δt · c / Δx`. At one metre per second the product with
/// the x spacing is a time, and its seconds equal the raw product.
#[test]
fn unit_wave_speed_step_is_the_courant_factor_times_x_spacing() {
    use aequitas::systems::si::quantities::{Time, Velocity};

    let spacing = Spacing3::from_metres(1.5e-3_f64, 2.5e-3, 0.5e-3);
    let operator = StaggeredLeapfrog3D::new(4, spacing).unwrap();
    let factor = operator.cfl_limit(3);
    let speed = Velocity::from_base(1.0);
    let step: Time<f64> = spacing.x / speed * factor;
    assert_eq!(step.into_base(), factor * spacing.x.into_base());
}
