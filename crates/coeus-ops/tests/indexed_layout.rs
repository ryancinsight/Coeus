use coeus_core::SequentialBackend;
use coeus_ops::{gather, index_select, scatter_add};
use coeus_tensor::Tensor;
use tracing::info_span;

type CpuTensor = Tensor<f64, SequentialBackend>;

fn tensor(shape: &[usize], values: &[f64]) -> CpuTensor {
    CpuTensor::from_slice(shape, values).expect("CPU tensor")
}

fn trace(test: impl FnOnce()) {
    let subscriber = tracing_subscriber::fmt()
        .with_test_writer()
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
        .finish();
    tracing::subscriber::with_default(subscriber, test);
}

#[test]
#[should_panic(expected = "scatter_add: index 3")]
fn scatter_checks_indices_even_for_zero_updates() {
    trace(|| {
        let (input, index, src) = info_span!("arrange").in_scope(|| {
            (
                tensor(&[3], &[1., 2., 3.]),
                tensor(&[1], &[3.]),
                tensor(&[1], &[0.]),
            )
        });
        info_span!("act").in_scope(|| {
            let _ = scatter_add(&input, 0, &index, &src, &SequentialBackend::new());
        });
    });
}

#[test]
#[should_panic(expected = "index_select: index 2")]
fn index_select_checks_indices_on_empty_suffix() {
    trace(|| {
        let (input, index) =
            info_span!("arrange").in_scope(|| (tensor(&[2, 0], &[]), tensor(&[1], &[2.])));
        info_span!("act").in_scope(|| {
            let _ = index_select(&input, 0, &index, &SequentialBackend::new());
        });
    });
}

#[test]
#[should_panic(expected = "scatter_add: shape mismatch")]
fn scatter_rejects_non_axis_extent_instead_of_aliasing_next_row() {
    trace(|| {
        let (input, index, src) = info_span!("arrange").in_scope(|| {
            (
                tensor(&[2, 2], &[1., 2., 3., 4.]),
                tensor(&[1, 3], &[0., 0., 0.]),
                tensor(&[1, 3], &[5., 6., 7.]),
            )
        });
        info_span!("act").in_scope(|| {
            let _ = scatter_add(&input, 0, &index, &src, &SequentialBackend::new());
        });
    });
}

#[test]
fn scatter_applies_zero_with_ieee_signed_zero() {
    trace(|| {
        let (input, index, src) = info_span!("arrange").in_scope(|| {
            (
                tensor(&[2], &[-0., -0.]),
                tensor(&[1], &[1.]),
                tensor(&[1], &[0.]),
            )
        });
        let result = info_span!("act").in_scope(|| {
            scatter_add(&input, 0, &index, &src, &SequentialBackend::new()).expect("scatter")
        });
        info_span!("assert").in_scope(|| {
            assert!(result.as_slice()[0].is_sign_negative());
            assert!(result.as_slice()[1].is_sign_positive());
            assert!(input.as_slice()[1].is_sign_negative());
        });
    });
}

#[test]
fn strided_views_obey_selection_and_duplicate_scatter() {
    trace(|| {
        let (input, index, axis_indices, updates) = info_span!("arrange").in_scope(|| {
            (
                tensor(&[2, 4], &[88., 10., 20., 30., 99., 40., 50., 60.])
                    .t()
                    .slice(&[(1, 4), (0, 2)]),
                tensor(&[2, 2], &[2., 0., 1., 1.]).t(),
                tensor(&[3], &[99., 2., 2.]).slice(&[(1, 3)]),
                tensor(&[2, 2], &[2., 3., 5., 7.]).t(),
            )
        });
        let (gathered, selected, scattered) = info_span!("act").in_scope(|| {
            let backend = SequentialBackend::new();
            (
                gather(&input, 0, &index, &backend).expect("gather"),
                index_select(&input, 0, &axis_indices, &backend).expect("index_select"),
                scatter_add(&input, 0, &index, &updates, &backend).expect("scatter_add"),
            )
        });
        info_span!("assert").in_scope(|| {
            assert_eq!(gathered.shape(), &[2, 2]);
            assert_eq!(gathered.as_slice(), &[30., 50., 10., 50.]);
            assert_eq!(selected.shape(), &[2, 2]);
            assert_eq!(selected.as_slice(), &[30., 60., 30., 60.]);
            assert_eq!(scattered.shape(), &[3, 2]);
            assert_eq!(scattered.as_slice(), &[13., 40., 20., 62., 32., 60.]);
        });
    });
}

#[test]
fn gather_and_scatter_satisfy_adjoint_with_broadcast_index() {
    trace(|| {
        let (input, index, seed, zeros) = info_span!("arrange").in_scope(|| {
            (
                tensor(&[3, 2], &[1., 4., -2., 5., 3., 7.]).t(),
                tensor(&[1, 3], &[2., 0., 2.]).broadcast([2, 3]),
                tensor(&[3, 2], &[3., -1., 2., 5., -4., 7.]).t(),
                tensor(&[2, 3], &[0.; 6]),
            )
        });
        let (gathered, scattered) = info_span!("act").in_scope(|| {
            let backend = SequentialBackend::new();
            (
                gather(&input, 1, &index, &backend).expect("gather"),
                scatter_add(&zeros, 1, &index, &seed, &backend).expect("scatter"),
            )
        });
        info_span!("assert").in_scope(|| {
            assert_eq!(gathered.as_slice(), &[3., 1., 3., 7., 4., 7.]);
            assert_eq!(scattered.as_slice(), &[2., 0., -1., 5., 0., 6.]);
            let dot =
                |lhs: &[f64], rhs: &[f64]| lhs.iter().zip(rhs).map(|(x, y)| x * y).sum::<f64>();
            assert_eq!(dot(gathered.as_slice(), &[3., 2., -4., -1., 5., 7.]), 61.0);
            assert_eq!(dot(&[1., -2., 3., 4., 5., 7.], scattered.as_slice()), 61.0);
        });
    });
}

#[test]
fn duplicate_scatter_retains_row_major_addition_order() {
    trace(|| {
        let (input, index, src) = info_span!("arrange").in_scope(|| {
            let two_to_53 = 2.0f64.powi(53);
            (
                tensor(&[1], &[two_to_53]),
                tensor(&[3], &[0.; 3]),
                tensor(&[3], &[1., -two_to_53, 2.]),
            )
        });
        let out = info_span!("act").in_scope(|| {
            scatter_add(&input, 0, &index, &src, &SequentialBackend::new()).expect("scatter")
        });
        info_span!("assert").in_scope(|| {
            // The first addition rounds to the even representable value.
            assert_eq!(out.as_slice(), &[2.]);
        });
    });
}
