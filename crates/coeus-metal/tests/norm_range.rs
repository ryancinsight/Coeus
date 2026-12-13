//! Require a real Metal device whenever this qualification is selected.
#![cfg(target_os = "macos")]

use coeus_accelerator::HephaestusBackend;
use coeus_autograd::{norm, norm_p, norm_p_axis, Var};
use coeus_metal::MetalProvider;
use coeus_tensor::Tensor;
use tracing::info_span;

type Backend = HephaestusBackend<MetalProvider>;

#[test]
fn resident_euclidean_forward_and_seeded_backward() {
    let subscriber = tracing_subscriber::fmt()
        .with_test_writer()
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
        .finish();
    tracing::subscriber::with_default(subscriber, || {
        let backend = Backend::new();
        hephaestus_metal::MetalDevice::try_default().expect("native Metal device");
        let small = 2.0_f32.powi(-100);
        let large = 2.0_f32.powi(100);
        for (value, g) in [
            (0., -3.),
            (-small, large),
            (large, -small),
            (25., f32::MAX),
            (f32::MAX, 2.),
        ] {
            for p in [false, true] {
                let (x, seed) = info_span!("arrange", p, value, g).in_scope(|| {
                    let data = Tensor::from_slice_on([2, 2], &[0., value, 0., 0.], &backend)
                        .expect("data");
                    let seed = Tensor::from_slice_on([1], &[g], &backend).expect("seed");
                    (Var::new(data, true).expect("leaf"), seed)
                });
                let y = info_span!("act").in_scope(|| {
                    let y = if p { norm_p(&x, 2.) } else { norm(&x) }.expect("norm");
                    y.backward_with_seed(seed).expect("backward");
                    y
                });
                info_span!("assert").in_scope(|| {
                    let expected = if value == 0. { 0. } else { g * value.signum() };
                    assert_eq!(y.tensor.to_vec_on(&backend).expect("result"), [value.abs()]);
                    assert_eq!(
                        x.grad()
                            .expect("gradient")
                            .to_vec_on(&backend)
                            .expect("readback"),
                        [0., expected, 0., 0.]
                    );
                });
            }
        }
        let x = info_span!("arrange", axis = 1).in_scope(|| {
            let data = Tensor::from_slice_on(
                [3, 2],
                &[0., 0., 3. * small, -4. * small, large, small],
                &backend,
            )
            .expect("data");
            Var::new(data, true).expect("leaf")
        });
        let y = info_span!("act").in_scope(|| {
            let y = norm_p_axis(&x, 2., 1).expect("axis norm");
            y.backward_with_seed(
                Tensor::from_slice_on([3, 1], &[7., -5., large], &backend).expect("seeds"),
            )
            .expect("backward");
            y
        });
        info_span!("assert").in_scope(|| {
            assert_eq!(
                y.tensor.to_vec_on(&backend).expect("result"),
                [0., 5. * small, large]
            );
            assert_eq!(
                x.grad()
                    .expect("gradient")
                    .to_vec_on(&backend)
                    .expect("readback"),
                [0., 0., -3., 4., large, small]
            );
        });
    });
}

#[test]
fn full_device_reduction_preserves_every_lane_with_a_unit_seed() {
    let subscriber = tracing_subscriber::fmt()
        .with_test_writer()
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
        .finish();
    tracing::subscriber::with_default(subscriber, || {
        let backend = Backend::new();
        hephaestus_metal::MetalDevice::try_default().expect("native Metal device");
        // Twice the workgroup width in each dimension exceeds the
        // single-workgroup final-pass capacity. Every sum and root is exact.
        let side = 2 * hephaestus_core::BlockWidth::DEFAULT.get() as usize;
        let n = side * side;
        let scale = 2.0_f32.powi(-100);
        let root = f32::from(u16::try_from(side).expect("provider workgroup width"));
        let x = info_span!("arrange", n).in_scope(|| {
            let data = Tensor::full_on([side, side], -scale, &backend).expect("data");
            Var::new(data, true).expect("leaf")
        });
        let y = info_span!("act").in_scope(|| {
            let y = norm(&x).expect("norm");
            y.backward().expect("unit seed");
            y
        });
        info_span!("assert").in_scope(|| {
            assert_eq!(y.tensor.to_vec_on(&backend).expect("norm"), [root * scale]);
            let grad = x
                .grad()
                .expect("gradient")
                .to_vec_on(&backend)
                .expect("readback");
            assert_eq!(grad.len(), n);
            assert!(grad.iter().all(|&g| g == -1. / root));
        });
    });
}

#[test]
fn strided_device_views_use_the_nonfinal_reduced_coordinate() {
    let subscriber = tracing_subscriber::fmt()
        .with_test_writer()
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
        .finish();
    tracing::subscriber::with_default(subscriber, || {
        let backend = Backend::new();
        hephaestus_metal::MetalDevice::try_default().expect("native Metal device");
        let small = 2.0_f32.powi(-100);
        let large = 2.0_f32.powi(100);
        let (x, g) = info_span!("arrange").in_scope(|| {
            let data = Tensor::from_slice_on(
                [3, 2],
                &[3. * small, 4. * small, 0., 0., -4. * large, 3. * large],
                &backend,
            )
            .expect("data");
            let seed = Tensor::from_slice_on([3, 2], &[7., -5., 11., 13., -3., 10.], &backend)
                .expect("seed")
                .slice(&[(0, 3), (1, 2)])
                .t();
            (Var::new(data.t(), true).expect("leaf"), seed)
        });
        let y = info_span!("act").in_scope(|| {
            let y = norm_p_axis(&x, 2., 0).expect("axis norm");
            y.backward_with_seed(g).expect("backward");
            y
        });
        info_span!("assert").in_scope(|| {
            assert_eq!(
                y.tensor.to_vec_on(&backend).expect("norm"),
                [5. * small, 0., 5. * large]
            );
            assert_eq!(
                x.grad()
                    .expect("gradient")
                    .to_vec_on(&backend)
                    .expect("readback"),
                [-3., 0., -8., -4., 0., 6.]
            );
        });
    });
}
