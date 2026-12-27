//! Independent SciPy reference and rank/geometry contracts.
use aequitas::systems::si::{
    quantities::Length,
    units::{Meter, Millimeter},
};
use coeus_spatial::morphology::{Operation::*, Plan, Samples::*};
use gaia_cartesian::CartesianSampling;

fn compare<const D: usize>(
    shape: [usize; D],
    size: [usize; D],
    anchor: [usize; D],
    rows: &mut std::str::Lines<'_>,
) {
    let mask: Vec<_> = (0..size.iter().product::<usize>())
        .map(|i| (i * 7 + 2) % 11 < 5)
        .collect();
    let plan = Plan::new(shape, size, &mask, anchor).expect("plan");
    let grey: Vec<_> = (0..shape.iter().product::<usize>())
        .map(|i| ((i * 19 + 5) % 47) as f32 - 23.)
        .collect();
    let binary: Vec<_> = grey
        .iter()
        .map(|v| if v.rem_euclid(5.) < 2. { -3. } else { 0. })
        .collect();
    for op in [Erode, Dilate, Open, Close] {
        for (image, mode) in [
            (&binary, Binary),
            (&grey, Grayscale),
            (&grey, Constant(-9.)),
        ] {
            let expected: Vec<f32> = rows
                .next()
                .expect("fixture")
                .split_whitespace()
                .map(|s| s.parse().expect("number"))
                .collect();
            let actual = plan.apply(image, op, mode).expect("morphology");
            assert_eq!(expected, actual, "{shape:?} {op:?} {mode:?}");
        }
    }
}

#[test]
fn scipy_off_center_even_footprints() {
    let mut rows = include_str!("data/morphology_reference.txt").lines();
    compare([5, 7], [2, 3], [0, 2], &mut rows);
    compare([3, 4, 5], [3, 2, 3], [1, 1, 0], &mut rows);
    assert!(rows.next().is_none());
}

#[test]
fn physical_ball_respects_thick_slices_and_units() {
    let grid = CartesianSampling::<f64, Millimeter, 3>::try_new(
        [3, 5, 5],
        [3., 1., 0.5].map(Length::from_unit::<Millimeter>),
    )
    .expect("geometry");
    let plan = Plan::ball(grid, Length::from_unit::<Meter>(0.001)).expect("ball");
    let mut data = [0.; 75];
    data[37] = 4.;
    let out = plan.apply(&data, Dilate, Binary).expect("dilation");
    let sites: Vec<_> = out
        .iter()
        .enumerate()
        .filter_map(|(i, v)| (*v > 0.).then_some(i))
        .collect();
    assert_eq!(sites, [32, 35, 36, 37, 38, 39, 42]);
    assert!(Plan::ball(grid, Length::from_unit::<Meter>(-1.)).is_err());
}

#[test]
fn repeated_reflection_and_singletons_at_higher_rank() {
    let plan = Plan::new(
        [1, 2, 1, 2],
        [1, 1, 1, 7],
        &[true, false, false, false, false, false, false],
        [0, 0, 0, 3],
    )
    .expect("plan");
    let src = [2., -3., 4., 1.];
    assert_eq!(
        plan.apply(&src, Erode, Grayscale).expect("erosion"),
        [-3., -3., 1., 1.]
    );
    assert_eq!(
        plan.apply(&src, Dilate, Grayscale).expect("dilation"),
        [2., 2., 4., 4.]
    );
    let one = Plan::new([1], [3], &[true; 3], [1]).expect("rank one");
    assert_eq!(one.apply(&[1.], Erode, Binary).expect("outside"), [0.]);
}

#[test]
fn invalid_inputs_are_rejected_before_mutating_storage() {
    assert!(Plan::new([], [], &[true], []).is_err());
    assert!(Plan::new([1], [1], &[false], [0]).is_err());
    assert!(Plan::new([1], [1], &[true], [1]).is_err());
    assert!(Plan::new([usize::MAX, 2], [1, 1], &[true], [0, 0]).is_err());
    let p = Plan::new([2], [1], &[true], [0]).expect("plan");
    let mut out = [2.; 2];
    let mut tmp = [3.; 2];
    assert!(p
        .apply_into(&[1., f32::NAN], Open, Binary, &mut out, &mut tmp)
        .is_err());
    assert!(p
        .apply_into(&[1.; 2], Close, Grayscale, &mut out, &mut [])
        .is_err());
    assert!(p
        .apply_into(&[1.; 2], Erode, Constant(f32::INFINITY), &mut out, &mut tmp)
        .is_err());
    assert_eq!(out, [2.; 2]);
    assert_eq!(tmp, [3.; 2]);
}

#[test]
fn physical_ball_includes_a_boundary_rounded_down_by_division() {
    let grid = CartesianSampling::<f64, Meter, 1>::try_new([9], [Length::from_unit::<Meter>(0.39)])
        .expect("grid");
    let ball = Plan::ball(grid, Length::from_unit::<Meter>(1.17)).expect("ball");
    let mut impulse = [0.; 9];
    impulse[4] = 1.;
    assert_eq!(
        ball.apply(&impulse, Dilate, Binary).expect("dilation"),
        [0., 1., 1., 1., 1., 1., 1., 1., 0.]
    );
}
