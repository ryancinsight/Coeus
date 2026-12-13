//! Public L2 regressions for https://github.com/ryancinsight/Coeus/issues/747.
use coeus_autograd::{norm, norm_p, norm_p_axis, Var};
use coeus_core::{MoiraiBackend, SequentialBackend};
use coeus_tensor::Tensor;
use tracing::info_span;

fn traced(test: impl FnOnce()) {
    let subscriber = tracing_subscriber::fmt()
        .with_test_writer()
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
        .finish();
    tracing::subscriber::with_default(subscriber, test);
}

#[test]
fn origin_adds_zero_to_a_nonzero_accumulator() {
    traced(|| {
        for p in [false, true] {
            let x = info_span!("arrange", p).in_scope(|| {
                let x = Var::<f32, SequentialBackend>::new(
                    Tensor::from_slice([2, 2], &[0., -0., 0., -0.]).expect("signed zeros"),
                    true,
                )
                .expect("leaf");
                x.set_grad(Tensor::from_slice([2, 2], &[2., -3., 0., 9.]).expect("accumulator"));
                x
            });
            let y = info_span!("act", p).in_scope(|| {
                let y = if p { norm_p(&x, 2.) } else { norm(&x) }.expect("forward");
                y.backward().expect("unit seed");
                y.backward_with_seed(Tensor::from_slice([1], &[-7.]).expect("seed"))
                    .expect("second backward");
                y
            });
            info_span!("assert", p).in_scope(|| {
                assert_eq!(y.tensor.shape(), &[1]);
                assert_eq!(y.tensor.as_slice(), &[0.]);
                assert_eq!(
                    x.grad().expect("accumulator").as_slice(),
                    &[2., -3., 0., 9.]
                );
            });
        }
    });
}

fn singleton(p: bool, value: f32, upstream: f32) {
    let (x, seed) = info_span!("arrange", p, value, upstream).in_scope(|| {
        let data = Tensor::<f32, MoiraiBackend>::from_slice([2], &[value, 0.]).expect("data");
        (
            Var::new(data, true).expect("leaf"),
            Tensor::from_slice([1], &[upstream]).expect("seed"),
        )
    });
    let y = info_span!("act").in_scope(|| {
        let y = if p { norm_p(&x, 2.) } else { norm(&x) }.expect("forward");
        y.backward_with_seed(seed).expect("seeded backward");
        y
    });
    info_span!("assert").in_scope(|| {
        let g = x.grad().expect("gradient");
        assert_eq!(
            y.tensor.as_slice(),
            &[value.abs()],
            "x={value:e}, g={:?}",
            g.as_slice()
        );
        assert_eq!(
            g.as_slice(),
            &[upstream * value.signum(), 0.],
            "x={value:e}, seed={upstream:e}"
        );
    });
}

#[test]
fn tiny_and_large_norms_are_not_their_squares() {
    traced(|| {
        for x in [
            1e-30_f32,
            -1e30,
            f32::MIN_POSITIVE,
            f32::from_bits(1),
            -f32::MAX,
        ] {
            for value in [x.next_down(), x, x.next_up()] {
                if value != 0. && value.is_finite() {
                    singleton(false, value, -2.5);
                }
            }
        }
    });
}

#[test]
fn explicit_order_two_preserves_the_full_range() {
    traced(|| {
        for x in [-1e30_f32, 1e-30, f32::from_bits(1), f32::MAX] {
            singleton(true, x, 3.);
        }
    });
}

#[test]
fn upstream_divided_first_would_overflow_or_underflow() {
    traced(|| {
        // Both squares are normal. Only the evaluation order can fail here.
        for p in [false, true] {
            singleton(p, -2.0_f32.powi(-60), 2.0_f32.powi(100));
            singleton(p, 2.0_f32.powi(60), -2.0_f32.powi(-100));
            singleton(p, -2.0_f32.powi(-60), 0.);
        }
    });
}

#[test]
fn mixed_exponents_recover_a_representable_weighted_component() {
    traced(|| {
        // A unit vector rounded before weighting would lose the second lane.
        let large = 2.0_f64.powi(800);
        let small = 2.0_f64.powi(-800);
        for p in [false, true] {
            let x = info_span!("arrange", p).in_scope(|| {
                let data = Tensor::<f64, SequentialBackend>::from_slice([2], &[large, -small])
                    .expect("data");
                Var::new(data, true).expect("leaf")
            });
            let y = info_span!("act").in_scope(|| {
                let y = if p { norm_p(&x, 2.) } else { norm(&x) }.expect("forward");
                y.backward_with_seed(Tensor::from_slice([1], &[-large]).expect("seed"))
                    .expect("backward");
                y
            });
            info_span!("assert").in_scope(|| {
                assert_eq!(y.tensor.as_slice(), &[large]);
                assert_eq!(x.grad().expect("gradient").as_slice(), &[-large, small]);
            });
        }
    });
}

#[test]
fn strided_axis_slices_have_independent_scales_and_seeds() {
    traced(|| {
        let a = 2.0_f64.powi(-900);
        let b = 2.0_f64.powi(900);
        let x = info_span!("arrange").in_scope(|| {
            let t = Tensor::<f64, SequentialBackend>::from_slice(
                [2, 4],
                &[9., 0., 3. * a, -4. * b, 7., -0., -4. * a, 3. * b],
            )
            .expect("data");
            Var::new(t.slice(&[(0, 2), (1, 4)]).t(), true).expect("leaf")
        });
        let y = info_span!("act").in_scope(|| {
            let y = norm_p_axis(&x, 2., 1).expect("axis norm");
            y.backward_with_seed(Tensor::from_slice([3, 1], &[8., -5., 10.]).expect("seed"))
                .expect("backward");
            y
        });
        info_span!("assert").in_scope(|| {
            assert_eq!(y.tensor.shape(), &[3, 1]);
            assert_eq!(y.tensor.as_slice(), &[0., 5. * a, 5. * b]);
            assert_eq!(
                x.grad().expect("gradient").as_slice(),
                &[0., 0., -3., 4., -8., 6.]
            );
        });
    });
}

#[test]
fn rounded_norm_does_not_determine_the_direction() {
    traced(|| {
        for value in [f64::from_bits(1), f64::MAX] {
            let x = info_span!("arrange", value).in_scope(|| {
                let t =
                    Tensor::<f64, MoiraiBackend>::from_slice([2], &[value, -value]).expect("data");
                Var::new(t, true).expect("leaf")
            });
            let y = info_span!("act").in_scope(|| {
                let y = norm(&x).expect("norm");
                y.backward().expect("backward");
                y
            });
            info_span!("assert").in_scope(|| {
                assert_eq!(y.tensor.as_slice(), &[value.hypot(value)]);
                let unit = std::f64::consts::FRAC_1_SQRT_2;
                for (&actual, expected) in x
                    .grad()
                    .expect("gradient")
                    .as_slice()
                    .iter()
                    .zip([unit, -unit])
                {
                    // One rounding each for sqrt, division and the independent constant.
                    assert!((actual - expected).abs() <= 3. * f64::EPSILON * unit);
                }
            });
        }
    });
}

#[test]
fn interior_norm_receives_the_accumulated_seed() {
    traced(|| {
        let x = info_span!("arrange").in_scope(|| {
            let data = Tensor::<f32, SequentialBackend>::from_slice([2], &[3., -4.]).expect("data");
            Var::new(data, true).expect("leaf")
        });
        let y = info_span!("act").in_scope(|| {
            let y = norm(&x).expect("norm");
            let left = coeus_autograd::scalar_mul(&y, -7.).expect("left");
            let right = coeus_autograd::scalar_mul(&y, 2.).expect("right");
            coeus_autograd::add(&left, &right)
                .expect("loss")
                .backward()
                .expect("backward");
            y
        });
        info_span!("assert").in_scope(|| {
            assert_eq!(y.grad().expect("accumulated seed").as_slice(), &[-5.]);
            assert_eq!(x.grad().expect("leaf gradient").as_slice(), &[-3., 4.]);
        });
    });
}

#[test]
fn nonfinal_axis_keeps_the_logical_order_of_seed_views() {
    traced(|| {
        let (x, g) = info_span!("arrange").in_scope(|| {
            let t = Tensor::<f64, SequentialBackend>::from_slice(
                [2, 2, 2],
                &[3., 0., -4., -2., 0., 12., 0., 5.],
            )
            .expect("data");
            let g = Tensor::from_slice([2, 1, 2], &[5., 19., -2., -13.])
                .expect("seeds")
                .permute(&[2, 1, 0]);
            (Var::new(t, true).expect("leaf"), g)
        });
        let y = info_span!("act").in_scope(|| {
            let y = norm_p_axis(&x, 2., 1).expect("axis");
            y.backward_with_seed(g).expect("backward");
            y
        });
        info_span!("assert").in_scope(|| {
            assert_eq!(y.tensor.as_slice(), &[5., 2., 0., 13.]);
            assert_eq!(
                x.grad().expect("leaf gradient").as_slice(),
                &[3., 0., -4., 2., 0., -12., 0., -5.]
            );
        });
    });
}

#[test]
fn scalar_empty_and_no_grad_are_distinct() {
    traced(|| {
        for shape in [vec![], vec![2, 0, 3]] {
            let x = info_span!("arrange", ?shape).in_scope(|| {
                let data =
                    Tensor::<f32, SequentialBackend>::full(shape.clone(), -1e-30).expect("data");
                Var::new(data, true).expect("leaf")
            });
            let (y, detached) = info_span!("act").in_scope(|| {
                let y = norm(&x).expect("norm");
                y.backward().expect("backward");
                let _guard = coeus_autograd::no_grad_guard();
                (y, norm(&x).expect("detached norm"))
            });
            info_span!("assert").in_scope(|| {
                let expected = if shape.is_empty() { 1e-30 } else { 0. };
                assert_eq!(y.tensor.as_slice(), &[expected]);
                assert_eq!(detached.tensor.as_slice(), &[expected]);
                assert!(detached.creator.is_none() && detached.grad().is_none());
                let grad = x.grad().expect("leaf gradient");
                assert_eq!(grad.shape(), shape);
                assert_eq!(
                    grad.as_slice(),
                    if shape.is_empty() { &[-1.][..] } else { &[] }
                );
            });
        }
    });
}

#[test]
fn reduced_formats_preserve_a_single_tiny_lane_and_long_equal_rows() {
    fn check<T>()
    where
        T: coeus_core::Float + coeus_core::FloatElement + leto_ops::Scalar,
        SequentialBackend: coeus_ops::BackendOps<T>,
    {
        // 65,536 ones exceed the largest finite binary16 square sum.
        // The norm 256 and its reciprocal are exact in both formats.
        for (n, v, expected, derivative) in [
            (1, T::MIN_POSITIVE, T::MIN_POSITIVE, T::ONE),
            (65536, T::ONE, T::from_f64(256.), T::from_f64(1. / 256.)),
        ] {
            let x = info_span!("arrange", n, scalar = std::any::type_name::<T>()).in_scope(|| {
                let data = Tensor::<T, SequentialBackend>::full([n], v).expect("data");
                Var::new(data, true).expect("leaf")
            });
            let y = info_span!("act").in_scope(|| {
                let y = norm(&x).expect("norm");
                y.backward().expect("backward");
                y
            });
            info_span!("assert").in_scope(|| {
                assert_eq!(y.tensor.as_slice(), &[expected]);
                assert_eq!(x.grad().expect("gradient").as_slice(), vec![derivative; n]);
            });
        }
    }
    traced(|| {
        check::<eunomia::F16>();
        check::<eunomia::Bf16>();
    });
}

#[test]
fn subnormal_lanes_recover_before_large_weighting() {
    traced(|| {
        // 3 min-subnormals / (3/4) is exact. A single min-subnormal
        // requires rounding 4/3 only after the large seed has lifted it.
        let seed = 2.0_f64.powi(1000);
        let x = info_span!("arrange").in_scope(|| {
            let data = Tensor::<f64, SequentialBackend>::from_slice(
                [3],
                &[0.75, f64::from_bits(1), f64::from_bits(3)],
            )
            .expect("data");
            Var::new(data, true).expect("leaf")
        });
        info_span!("act").in_scope(|| {
            norm(&x)
                .expect("norm")
                .backward_with_seed(Tensor::from_slice([1], &[seed]).expect("seed"))
                .expect("backward");
        });
        info_span!("assert").in_scope(|| {
            let scaled = 2.0_f64.powi(-74);
            assert_eq!(
                x.grad().expect("gradient").as_slice(),
                &[seed, scaled / 0.75, 4. * scaled]
            );
        });
    });
}

#[test]
fn tensor_apis_match_the_scaled_triangle_and_reject_wrong_seeds() {
    use coeus_ops::reduction::EuclideanNorm;
    traced(|| {
        let backend = SequentialBackend::new();
        for k in [-100, 100] {
            let a = 2.0_f32.powi(k);
            let t = info_span!("arrange", k).in_scope(|| {
                Tensor::<f32, SequentialBackend>::from_slice([2, 2], &[8., 3. * a, 9., -4. * a])
                    .expect("data")
                    .slice(&[(0, 2), (1, 2)])
            });
            let (l2, p, axis, saved, wrong) = info_span!("act").in_scope(|| {
                let saved = EuclideanNorm::reduce(&t, None, &backend).expect("global");
                let wrong = Tensor::from_slice([1, 1], &[1.]).expect("wrong shape");
                (
                    coeus_ops::norm(&t, &backend).expect("l2"),
                    coeus_ops::norm_p(&t, 2., &backend).expect("p"),
                    coeus_ops::norm_p_axis(&t, 2., 0, &backend).expect("axis"),
                    saved,
                    wrong,
                )
            });
            info_span!("assert").in_scope(|| {
                assert_eq!(l2, 5. * a);
                assert_eq!(p, 5. * a);
                assert_eq!(axis.shape(), &[1, 1]);
                assert_eq!(axis.as_slice(), &[5. * a]);
                assert_eq!(saved.value().as_slice(), &[5. * a]);
                assert!(matches!(
                    saved.pullback(&wrong, &backend),
                    Err(coeus_core::BackendError::ShapeMismatch { .. })
                ));
            });
        }
    });
}
