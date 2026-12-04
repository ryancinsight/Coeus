//! Value and allocation witnesses at the Apollo host boundary.

use coeus_autograd::Var;
use coeus_core::{Complex, ComputeBackend, MoiraiBackend, SequentialBackend};
use coeus_fft::{fft_1d, fft_1d_var, fft_energy, ifft_1d, FftScalar};
use coeus_tensor::Tensor;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::f64::consts::TAU;
use tracing::info_span;

thread_local! {
    static COUNT: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
}

struct CountInput;

// SAFETY: allocation and release pass the original arguments to System.
// The thread-local counter performs no allocation and does not change pointers.
unsafe impl GlobalAlloc for CountInput {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = COUNT.try_with(|counter| {
            let (bytes, calls) = counter.get();
            if layout.size() == bytes {
                counter.set((bytes, calls.saturating_add(1)));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountInput = CountInput;

fn measured<T>(bytes: usize, run: impl FnOnce() -> T) -> (T, usize) {
    COUNT.set((bytes, 0));
    let result = run();
    (result, COUNT.replace((0, 0)).1)
}

fn trace(test: impl FnOnce()) {
    let subscriber = tracing_subscriber::fmt()
        .with_test_writer()
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
        .finish();
    tracing::subscriber::with_default(subscriber, test);
}

fn close(actual: f64, expected: f64, magnitude: f64, n: usize) {
    // The input L1 norm keeps the absolute tolerance meaningful when a bin
    // cancels to zero. Account for both the direct oracle's arithmetic and
    // the provider's butterflies and twiddles.
    let n = f64::from(u32::try_from(n).expect("small DFT fixture"));
    let tolerance = 64.0 * n * f64::EPSILON * magnitude;
    assert!(
        (actual - expected).abs() <= tolerance,
        "actual {actual}, expected {expected}, tolerance {tolerance}"
    );
}

fn roots(n: usize, k: usize, j: usize) -> (f64, f64) {
    let phase = u32::try_from((k * j) % n).expect("small DFT fixture");
    let n = u32::try_from(n).expect("small DFT fixture");
    (TAU * f64::from(phase) / f64::from(n)).sin_cos()
}

fn signal_views<B: ComputeBackend>(input: &[f64], backend: &B) -> [Tensor<f64, B>; 3] {
    let n = input.len();
    let padded: Vec<_> = [291.0].into_iter().chain(input.iter().copied()).collect();
    let interleaved: Vec<_> = input.iter().flat_map(|&sample| [431.0, sample]).collect();
    [
        Tensor::from_slice_on([n], input, backend).expect("dense input"),
        Tensor::from_slice_on([n + 1], &padded, backend)
            .expect("offset backing")
            .slice(&[(1, n + 1)]),
        Tensor::from_slice_on([n, 2], &interleaved, backend)
            .expect("strided backing")
            .slice(&[(0, n), (1, 2)])
            .squeeze(1),
    ]
}

fn check_dft<B: ComputeBackend + Default>(backend: &B) {
    let data = [0.25, -1.0, 0.5, 2.0, -0.75, 1.25, -0.5, 0.125];
    for n in [5, 6, 8] {
        let input = &data[..n];
        let views = info_span!("arrange", n).in_scope(|| signal_views(input, backend));
        for view in views {
            let (bins, recovered) = info_span!("act").in_scope(|| {
                let bins = fft_1d(&view).expect("forward");
                let recovered = ifft_1d(&bins).expect("normalized inverse");
                assert_eq!(bins.shape(), &[n]);
                assert_eq!(recovered.shape(), &[n]);
                (
                    bins.to_vec_on(backend).expect("bins"),
                    recovered.to_vec_on(backend).expect("signal"),
                )
            });
            info_span!("assert").in_scope(|| {
                let magnitude = input.iter().map(|v| v.abs()).sum();
                for (k, bin) in bins.iter().enumerate() {
                    let (re, im) =
                        input
                            .iter()
                            .enumerate()
                            .fold((0.0, 0.0), |(re, im), (j, &x)| {
                                let (sin, cos) = roots(n, k, j);
                                (re + x * cos, im - x * sin)
                            });
                    close(bin.re, re, magnitude, n);
                    close(bin.im, im, magnitude, n);
                }
                for (&value, &expected) in recovered.iter().zip(input) {
                    close(value, expected, magnitude, n);
                }
            });
        }
        let (x, loss) = info_span!("arrange", n).in_scope(|| {
            let x = Var::new(signal_views(input, backend)[2].clone(), true)
                .expect("tracked strided input");
            let loss = fft_energy(&x).expect("energy");
            (x, loss)
        });
        info_span!("act").in_scope(|| loss.backward().expect("Parseval adjoint"));
        info_span!("assert").in_scope(|| {
            let n_exact = f64::from(u32::try_from(n).expect("small fixture"));
            let expected_energy = n_exact * input.iter().map(|x| x * x).sum::<f64>();
            close(
                loss.tensor.to_vec_on(backend).expect("energy")[0],
                expected_energy,
                expected_energy,
                n,
            );
            let gradient = x
                .grad()
                .expect("input gradient")
                .to_vec_on(backend)
                .expect("host gradient");
            assert_eq!(gradient.len(), n);
            let bound = input.iter().map(|x| x.abs()).sum::<f64>() * 2.0 * n_exact;
            for (&actual, &x) in gradient.iter().zip(input) {
                close(actual, 2.0 * n_exact * x, bound, n);
            }
        });
    }
}

#[test]
fn prime_and_composite_views_match_direct_dft_and_parseval() {
    trace(|| {
        check_dft(&SequentialBackend::new());
        check_dft(&MoiraiBackend::new());
    });
}

fn check_general_inverse<T: FftScalar, B: ComputeBackend + Default>(backend: &B) {
    let (spectrum, x) = info_span!("arrange").in_scope(|| {
        // An upper-only bin is legal in a general complex cotangent.
        let mut bins = [Complex::new(T::ZERO, T::ZERO); 4];
        bins[3] = Complex::new(T::from_count(2), T::from_count(3));
        let spectrum = Tensor::from_slice_on([4], &bins, backend).expect("spectrum");
        let signal = [1, 2, 4, 8].map(T::from_count);
        let input = Tensor::from_slice_on([4], &signal, backend).expect("signal");
        let x = Var::new(input, true).expect("tracked signal");
        (spectrum, x)
    });
    let (inverse, gradient) = info_span!("act").in_scope(|| {
        let inverse = ifft_1d(&spectrum).expect("inverse");
        fft_1d_var(&x)
            .expect("forward")
            .backward_with_seed(spectrum)
            .expect("pullback");
        (inverse, x.grad().expect("gradient"))
    });
    info_span!("assert").in_scope(|| {
        // The radix-four quarter-turns only swap or negate components.
        // Their real parts are 2, 3, -2, -3, scaled by 1/4 for the inverse.
        let [two, three, four] = [2, 3, 4].map(T::from_count);
        let expected = [two, three, -two, -three];
        assert_eq!(inverse.shape(), &[4]);
        assert_eq!(gradient.shape(), &[4]);
        assert_eq!(
            inverse.to_vec_on(backend).expect("inverse values"),
            expected.map(|value| value / four)
        );
        assert_eq!(
            gradient.to_vec_on(backend).expect("pullback values"),
            expected
        );
    });
}

#[test]
fn general_inverse_and_fft_pullback_include_upper_bins() {
    trace(|| {
        let sequential = SequentialBackend::new();
        let moirai = MoiraiBackend::new();
        check_general_inverse::<f32, _>(&sequential);
        check_general_inverse::<f64, _>(&sequential);
        check_general_inverse::<f32, _>(&moirai);
        check_general_inverse::<f64, _>(&moirai);
    });
}

#[test]
fn rank_two_inputs_are_rejected_at_the_wrapper() {
    trace(|| {
        let x = info_span!("arrange").in_scope(|| {
            Tensor::<_, SequentialBackend>::from_slice([2, 2], &[1.0f64, 2.0, 3.0, 4.0])
                .expect("rank two")
        });
        let y = Tensor::<_, SequentialBackend>::from_slice([2, 2], &[Complex::new(1.0f64, 2.0); 4])
            .expect("rank two");
        let (forward, inverse) = info_span!("act").in_scope(|| {
            (
                std::panic::catch_unwind(|| drop(fft_1d(&x))),
                std::panic::catch_unwind(|| drop(ifft_1d(&y))),
            )
        });
        info_span!("assert").in_scope(|| {
            for (outcome, operation) in [(forward, "fft_1d"), (inverse, "ifft_1d")] {
                let payload = outcome.expect_err("rank-two input must panic");
                let reason = payload
                    .downcast_ref::<String>()
                    .map(String::as_str)
                    .or_else(|| payload.downcast_ref::<&str>().copied())
                    .expect("rank panic must carry a message");
                assert!(reason.contains(&format!("{operation} requires 1-D input")));
            }
        });
    });
}

#[test]
fn host_forward_borrows_dense_and_offset_inputs() {
    trace(|| {
        let backend = SequentialBackend::new();
        const LENGTH: usize = 254;
        let (values, views) = info_span!("arrange").in_scope(|| {
            let values = [0.625f64; LENGTH];
            (values, signal_views(&values, &backend))
        });
        let bytes = LENGTH * size_of::<f64>();
        let reference = || {
            let bins = f64::fft_1d_impl(&values);
            Tensor::from_slice_on([LENGTH], &bins, &backend).expect("provider output")
        };
        let _ = reference();
        for view in &views {
            let _ = fft_1d(view).expect("warm staging path");
        }
        let ((expected, provider), allocations) = info_span!("act").in_scope(|| {
            (
                measured(bytes, reference),
                views.map(|view| measured(bytes, || fft_1d(&view).expect("transform"))),
            )
        });
        info_span!("assert").in_scope(|| {
            let [dense, offset, strided] = allocations;
            for actual in [&dense.0, &offset.0, &strided.0] {
                assert_eq!(actual.as_slice(), expected.as_slice());
            }
            assert_eq!(
                [dense.1, offset.1, strided.1],
                [provider, provider, provider + 1],
                "input-sized allocations for dense, offset, and strided layouts",
            );
        });
    });
}

#[test]
fn dense_two_dimensional_forward_borrows_provider_input() {
    use coeus_fft::{fft_2d, Fft2DScalar};

    trace(|| {
        let backend = SequentialBackend::new();
        const COLUMNS: usize = 127;
        const LENGTH: usize = 2 * COLUMNS;
        let (values, signal) = info_span!("arrange").in_scope(|| {
            let mut values = [0.0f64; LENGTH];
            values[0] = 1.0;
            values[COLUMNS] = 2.0;
            let signal =
                Tensor::from_slice_on([2, COLUMNS], &values, &backend).expect("dense input");
            (values, signal)
        });
        let reference = || {
            let bins = f64::fft_2d_impl(&values, 2, COLUMNS);
            Tensor::from_slice_on([2, COLUMNS], &bins, &backend).expect("provider output")
        };
        let _ = reference();
        let _ = fft_2d(&signal).expect("warm FFT");
        let ((expected, provider), (actual, wrapper)) = info_span!("act").in_scope(|| {
            let bytes = LENGTH * size_of::<f64>();
            (
                measured(bytes, reference),
                measured(bytes, || fft_2d(&signal).expect("2-D FFT")),
            )
        });
        info_span!("assert").in_scope(|| {
            assert_eq!(actual.as_slice(), expected.as_slice());
            for (bin, row) in actual.as_slice().chunks_exact(COLUMNS).zip([3.0, -1.0]) {
                for value in bin {
                    close(value.re, row, 3.0, COLUMNS);
                    close(value.im, 0.0, 3.0, COLUMNS);
                }
            }
            assert_eq!(wrapper, provider, "dense 2-D input staging");
        });
    });
}
