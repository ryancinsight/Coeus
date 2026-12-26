#[path = "least_squares/nist.rs"]
mod nist;
use coeus_optim::{
    batched_levenberg_marquardt, levenberg_marquardt, BatchedLeastSquaresProblem,
    LeastSquaresProblem, LevenbergMarquardtConfig, ProblemError,
};
use nist::{Meyer, Misra};

fn certify(
    problem: &impl LeastSquaresProblem<f64>,
    start: &[f64],
    reference: &[f64],
    rss: f64,
    limit: usize,
) {
    let fit = levenberg_marquardt(
        problem,
        start,
        &LevenbergMarquardtConfig {
            max_iterations: limit,
            ..Default::default()
        },
    )
    .expect("valid model");
    assert!(
        fit.termination.is_converged() && fit.iterations <= limit,
        "{fit:?}"
    );
    for (p, target) in fit.parameters.iter().zip(reference) {
        assert!((p / target - 1.).abs() < 1e-5, "{fit:?}");
    }
    let mut r = vec![0.; problem.residual_count()];
    problem
        .residuals(&fit.parameters, &mut r)
        .expect("solution");
    let observed = r.iter().map(|v| v * v).sum::<f64>();
    assert!((observed / rss - 1.).abs() < 1e-7, "{fit:?}");
    assert!((2. * fit.cost / observed - 1.).abs() < 1e-13);
    let mut j = vec![0.; r.len() * start.len()];
    problem.jacobian(&fit.parameters, &mut j).expect("solution");
    let g = (0..start.len())
        .map(|k| {
            j[k..]
                .iter()
                .step_by(start.len())
                .zip(&r)
                .map(|(a, b)| a * b)
                .sum::<f64>()
                .abs()
        })
        .fold(0., f64::max);
    assert!(
        (fit.gradient_norm - g).abs() < 1e-12 * g.max(1.),
        "{fit:?} vs {g}"
    );
}

#[test]
fn nist_meyer() {
    for (start, budget) in [([2., 400000., 25000.], 100), ([0.02, 4000., 250.], 150)] {
        certify(
            &Meyer,
            &start,
            &[5.6096364710e-3, 6181.3463463, 345.22363462],
            87.945855171,
            budget,
        );
    }
}

#[test]
fn nist_misra1a() {
    for start in [[500., 0.0001], [250., 0.0005]] {
        certify(
            &Misra,
            &start,
            &[238.94212918, 5.5015643181e-4],
            0.12455138894,
            34,
        );
    }
}

struct Batch(usize);
impl BatchedLeastSquaresProblem<f64> for Batch {
    fn parameter_count(&self) -> usize {
        2
    }
    fn residual_count(&self) -> usize {
        3
    }
    fn problem_count(&self) -> usize {
        self.0
    }
    fn residuals(&self, i: usize, p: &[f64], r: &mut [f64]) -> Result<(), ProblemError> {
        let u = p[0] - (i + 1) as f64;
        let v = p[1] + 1.;
        r.copy_from_slice(&[u, v, u + v]);
        Ok(())
    }
    fn jacobian(&self, _: usize, _: &[f64], j: &mut [f64]) -> Result<(), ProblemError> {
        j.copy_from_slice(&[1., 0., 0., 1., 1., 1.]);
        Ok(())
    }
}
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::time::Instant;
#[derive(Clone, Copy, Default)]
struct AllocationCount {
    calls: usize,
    bytes: usize,
}

thread_local! {
    static ALLOCATIONS: Cell<Option<AllocationCount>> = const { Cell::new(None) };
}

struct CountingAllocator;

fn record(bytes: usize) {
    let _ = ALLOCATIONS.try_with(|allocations| {
        if let Some(mut count) = allocations.get() {
            count.calls += 1;
            count.bytes += bytes;
            allocations.set(Some(count));
        }
    });
}

// SAFETY: every request is forwarded to System with the same pointer and
// layout. The thread-local counter holds only integers and does not allocate.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        // SAFETY: the caller supplies System's required layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        // SAFETY: the caller supplies System's required layout.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        record(size);
        // SAFETY: the caller supplies the original System allocation and layout.
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the caller supplies the original System allocation and layout.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;
fn measured<R>(run: impl FnOnce() -> R) -> (R, AllocationCount) {
    ALLOCATIONS.set(Some(AllocationCount::default()));
    let result = run();
    (result, ALLOCATIONS.take().expect("counter installed"))
}

#[test]
#[ignore = "run with --release -- --ignored --nocapture to compare revisions"]
#[allow(clippy::print_stdout)]
fn profile_fits() {
    fn profile<R: std::fmt::Debug>(name: &str, repeats: usize, run: impl Fn() -> R) {
        let (out, count) = measured(&run);
        let mut samples = [0; 11];
        for ns in &mut samples {
            let start = Instant::now();
            for _ in 0..repeats {
                std::hint::black_box(run());
            }
            *ns = start.elapsed().as_nanos() / repeats as u128;
        }
        samples.sort_unstable();
        println!(
            "{name}: {} calls {} bytes {} ns median {:?} {out:?}",
            count.calls, count.bytes, samples[5], samples
        );
    }
    let cfg = LevenbergMarquardtConfig::default();
    profile("Meyer", 10, || {
        levenberg_marquardt(
            &Meyer,
            &[2., 400000., 25000.],
            &LevenbergMarquardtConfig {
                max_iterations: 2500,
                ..cfg
            },
        )
        .expect("fit")
    });
    profile("Misra", 500, || {
        levenberg_marquardt(&Misra, &[500., 0.0001], &cfg).expect("fit")
    });
    profile("linear x64", 200, || {
        let reports = batched_levenberg_marquardt(&Batch(64), &[0.; 128], &cfg).expect("batch");
        (reports[0].iterations, reports[63].parameters[0])
    });
}

#[test]
fn batch_reuses_scratch_and_matches_independent_fits() {
    let cfg = LevenbergMarquardtConfig::default();
    let (reports, alloc) =
        measured(|| batched_levenberg_marquardt(&Batch(64), &[0.; 128], &cfg).expect("batch"));
    // One result vector, one owned parameter vector per fit, and a
    // constant scratch allowance. No per-step allocations for this shape.
    assert!(
        alloc.calls <= 64 + 12 && alloc.bytes <= 6144,
        "{} calls, {} bytes",
        alloc.calls,
        alloc.bytes
    );
    struct One(usize);
    impl LeastSquaresProblem<f64> for One {
        fn parameter_count(&self) -> usize {
            2
        }
        fn residual_count(&self) -> usize {
            3
        }
        fn residuals(&self, p: &[f64], r: &mut [f64]) -> Result<(), ProblemError> {
            Batch(64).residuals(self.0, p, r)
        }
        fn jacobian(&self, p: &[f64], j: &mut [f64]) -> Result<(), ProblemError> {
            Batch(64).jacobian(self.0, p, j)
        }
    }
    assert_eq!(reports.len(), 64);
    for (i, report) in reports.iter().enumerate() {
        let one = levenberg_marquardt(&One(i), &[0.; 2], &cfg).expect("independent fit");
        assert!(report.termination.is_converged() && report.cost < 1e-14);
        assert_eq!(report.parameters, one.parameters);
        assert_eq!(report.gradient_norm, one.gradient_norm);
        assert_eq!(report.cost, one.cost);
        assert_eq!(report.iterations, one.iterations);
        assert_eq!(report.termination, one.termination);
    }
}

#[test]
fn meyer_allocation_budget_includes_qr_factors() {
    let (fit, count) = measured(|| {
        levenberg_marquardt(
            &Meyer,
            &[2., 400000., 25000.],
            &LevenbergMarquardtConfig::default(),
        )
        .expect("fit")
    });
    assert!(fit.termination.is_converged());
    // Leto owns packed QR, reflector heads and coefficients for each trial.
    assert!(
        count.calls <= 12 + 3 * fit.iterations && count.bytes <= 55000,
        "{} calls, {} bytes",
        count.calls,
        count.bytes
    );
}
