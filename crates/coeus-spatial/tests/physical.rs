//! Independent physical distance, marching and active-band regressions.
use aequitas::systems::si::{
    quantities::Length,
    units::{Meter, Millimeter},
};
use coeus_spatial::{distance_map, maintain_distance, upwind_band, Grid3, Measure};
use gaia_cartesian::CartesianSampling;

#[test]
fn gaia_sampling_keeps_units_and_axis_order() {
    let axes = CartesianSampling::<f64, Millimeter, 3>::try_new(
        [2, 3, 4],
        [0.003, 0.001, 0.00025].map(Length::from_unit::<Meter>),
    )
    .expect("sample lattice");
    let grid = Grid3::from_sampling(axes).expect("physical grid");
    assert_eq!(grid.spacing(), [3., 1., 0.25]);
    let mut mask = [false; 24];
    mask[0] = true;
    let dst = distance_map(&mask, grid, Measure::Euclidean).expect("map");
    assert_eq!([dst[12], dst[4], dst[1]], [3., 1., 0.25]);
}

#[test]
fn exhaustive_coordinates_match_the_envelope_in_all_three_modes() {
    for dims in [[1, 7, 11], [4, 5, 9], [5, 1, 7], [2, 3, 1], [1, 1, 1]] {
        let [_, ny, nx] = dims;
        let xyz = |i: usize| [i / (ny * nx), i / nx % ny, i % nx];
        for h in [[2.5, 1., 0.125], [0.4, 3., 1.1], [1.; 3]] {
            let grid = Grid3::new(dims, h).expect("grid");
            for period in [2, 5, 13, 97] {
                let mask: Vec<_> = (0..grid.count())
                    .map(|i| (i * 37 + 11) % period == 0)
                    .collect();
                for mode in [Measure::Euclidean, Measure::Signed, Measure::Squared] {
                    let result = distance_map(&mask, grid, mode).expect("validated grid");
                    for (i, &actual) in result.iter().enumerate() {
                        let inside = mode == Measure::Signed && mask[i];
                        let squared = (0..mask.len())
                            .filter(|&j| mask[j] != inside)
                            .map(|j| {
                                (0..3)
                                    .map(|a| (xyz(i)[a].abs_diff(xyz(j)[a]) as f64 * h[a]).powi(2))
                                    .sum::<f64>()
                            })
                            .fold(f64::INFINITY, f64::min);
                        let expected = if inside {
                            -squared.sqrt()
                        } else if mode == Measure::Squared {
                            squared
                        } else {
                            squared.sqrt()
                        };
                        assert_eq!(actual, expected as f32, "{dims:?} {h:?} {mode:?} {i}");
                    }
                }
            }
        }
    }
}

#[test]
fn rejects_bad_shapes_and_invalid_band_without_mutating_input() {
    assert!(Grid3::new([1, 0, 1], [1.; 3]).is_err());
    assert!(Grid3::new([usize::MAX, 2, 1], [1.; 3]).is_err());
    assert!(Grid3::new([1, 1, 1], [1., f64::NAN, 1.]).is_err());
    let grid = Grid3::new([1, 1, 3], [1.; 3]).expect("grid");
    assert!(distance_map(&[true; 2], grid, Measure::Signed).is_err());
    let mut phi = [-1., 0., 1.];
    assert!(maintain_distance(&mut phi, &mut [0.; 2], grid).is_err());
    assert_eq!(phi, [-1., 0., 1.]);
    let mut out = [7.];
    assert!(upwind_band(&phi, grid, &[3], &[1.], &mut out).is_err());
    assert_eq!(out, [7.]);
    assert_eq!(
        distance_map(&[true; 3], grid, Measure::Signed).expect("all inside"),
        [f32::NEG_INFINITY; 3]
    );
}

#[test]
fn active_band_preserves_order_ridges_and_reversed_speed() {
    let g = Grid3::new([1, 1, 6], [1., 1., 2.]).expect("grid");
    // An unrelated nonfinite sample outside the band and its halo is never read.
    let values = [-2., 0., 2., 0., -2., f64::NAN];
    let mut out = [0.; 4];
    upwind_band(&values, g, &[2, 1, 2, 0], &[1., 1., -1., -1.], &mut out).expect("active");
    assert_eq!(out, [2_f64.sqrt(), 1., 0., 1.]);
}

#[test]
fn distorted_plane_recovers_physical_distance_without_extra_fields() {
    for axis in 0..3 {
        let mut dims = [3; 3];
        dims[axis] = 15;
        let mut h = [0.5; 3];
        h[axis] = 3.;
        let grid = Grid3::new(dims, h).expect("grid");
        let stride = [dims[1] * dims[2], dims[2], 1][axis];
        let exact = |i: usize| (i / stride % 15) as f64 * 3.0 - 18.75;
        let mut scratch = vec![0.; grid.count()];
        for scale in [0.001, -1000.] {
            let mut phi: Vec<_> = (0..grid.count()).map(|i| exact(i) * scale).collect();
            maintain_distance(&mut phi, &mut scratch, grid).expect("restore");
            for (i, &v) in phi.iter().enumerate() {
                assert_eq!(v < 0., exact(i) * scale < 0.);
                if exact(i).abs() < 10. {
                    assert!((v - exact(i) * scale.signum()).abs() < 1e-10);
                }
            }
        }
    }
}

#[test]
fn a_late_invalid_neighbour_preserves_the_entire_destination() {
    let g = Grid3::new([1, 1, 6], [1.; 3]).expect("grid");
    let mut out = [7., 8.];
    let field = [-1., 0., 1., 2., 3., f64::NAN];
    assert!(upwind_band(&field, g, &[0, 4], &[1., 1.], &mut out).is_err());
    assert_eq!(out, [7., 8.]);
}

#[test]
fn tied_envelope_sites_give_the_true_minimum() {
    let grid = Grid3::new([1, 18, 14], [1., 0.3, 0.3]).expect("grid");
    let sites = [(0_usize, 13_usize), (16, 5), (17, 0)];
    let mut mask = [false; 252];
    for (y, x) in sites {
        mask[y * 14 + x] = true;
    }
    let values = distance_map(&mask, grid, Measure::Euclidean).expect("map");
    for (i, &value) in values.iter().enumerate() {
        let expected = sites
            .iter()
            .map(|&(y, x)| {
                (0.3 * (i / 14).abs_diff(y) as f64).hypot(0.3 * (i % 14).abs_diff(x) as f64)
            })
            .fold(f64::INFINITY, f64::min);
        assert_eq!(value, expected as f32);
    }
}

#[test]
fn oblique_seed_uses_the_uncut_tangent_and_preserves_zero() {
    let grid = Grid3::new([1, 9, 9], [1., 0.5, 1.]).expect("grid");
    let mut phi: Vec<_> = (0..81)
        .map(|i| 7. * (0.3 * ((i / 9) as f64 - 4.) + 0.8 * ((i % 9) as f64 - 4.) - 0.35))
        .collect();
    phi[0] = 0.;
    maintain_distance(&mut phi, &mut [0.; 81], grid).expect("restore");
    assert_eq!(phi[0], 0.);
    assert!((phi[40] + 0.35).abs() < 1e-12 && (phi[41] - 0.45).abs() < 1e-12);
}

#[test]
fn signed_distances_match_scipy_on_the_whole_rectangular_volume() {
    let grid = Grid3::new([3, 5, 7], [2.25, 0.7, 1.125]).expect("grid");
    let sites: Vec<_> = (0..grid.count()).map(|i| (i * 19 + 7) % 31 < 11).collect();
    let result = distance_map(&sites, grid, Measure::Signed).expect("map");
    let reference: Vec<_> = include_str!("data/scipy_reference.txt")
        .lines()
        .map(|s| s.parse::<f32>().expect("SciPy reference"))
        .collect();
    assert_eq!(result, reference);
}

#[test]
fn exact_zero_at_a_boundary_seeds_both_signs() {
    let grid = Grid3::new([1, 1, 5], [1.; 3]).expect("grid");
    for sign in [-1., 1.] {
        let mut phi = [0., 9., 18., 27., 36.].map(|v| sign * v);
        maintain_distance(&mut phi, &mut [0.; 5], grid).expect("signed restoration");
        // The local map saturates two voxels from the front on this short grid.
        assert_eq!(phi, [0., 1., 2., 2., 2.].map(|v| sign * v));
    }
}

#[test]
fn an_axis_without_a_neighbour_is_none() {
    use coeus_spatial::{arrival, seed_distance, KernelError};

    let spacing = [2.0, 1.0, 0.5];
    assert_eq!(arrival([None; 3], spacing, 1.0), None);
    // One neighbour: its time plus the spacing over the speed.
    let one = arrival([Some(3.0), None, None], spacing, 4.0).expect("one axis");
    assert!((one - 3.5).abs() < 1e-12);
    // A later neighbour does not take part.
    assert_eq!(
        arrival([Some(3.0), Some(9.0), None], spacing, 4.0),
        Some(one)
    );
    // Times above f32::MAX are ordinary times.
    assert_eq!(arrival([Some(1e39), None, None], spacing, 1.0), Some(1e39));

    assert_eq!(seed_distance([None; 3]), None);
    let two = seed_distance([Some(3.0), None, Some(4.0)]).expect("two axes");
    assert!((two - 2.4).abs() < 1e-12);

    let refused = Grid3::new([1, 0, 1], spacing).expect_err("empty axis");
    assert_eq!(refused, KernelError::Grid);
}
