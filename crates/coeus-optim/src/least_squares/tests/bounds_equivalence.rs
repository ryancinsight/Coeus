//! Bounded-solver equivalence and edge cases (coeus #787).
//!
//! Bounds that never activate must reproduce the unbounded solver bit for
//! bit; bounds that are not a box must be refused; and MGH10 records what
//! bounds can and cannot do on a step-control failure (coeus #786).

use super::fixtures::{
    gaussian_problem, DecayProblem, LinearProblem, Mgh10Problem, RecordingProblem,
};
use super::*;
use coeus_core::{FloatElement, NumericElement};

fn f<T: FloatElement>(value: f64) -> T {
    <T as FloatElement>::from_f64(value)
}

fn unbounded_bounds_reproduce_the_unbounded_solve_bit_for_bit<T: LeastSquaresScalar>() {
    // Infinite bounds: the bounded entry point must be the unbounded solver,
    // not an approximation of it — same parameters, cost, and iteration count.
    let b_values: Vec<T> = [0.0, 200.0, 400.0, 700.0, 1000.0, 1500.0, 2000.0, 3000.0]
        .map(<T as FloatElement>::from_f64)
        .to_vec();
    let s0: T = f(1000.0);
    let measured: Vec<T> = b_values
        .iter()
        .map(|b| <T as FloatElement>::from_f64((-(NumericElement::to_f64(*b)) * 7e-4).exp()) * s0)
        .collect();
    let problem = DecayProblem { b_values, measured };
    let start = [f(500.0), f(2e-3)];
    let config = LevenbergMarquardtConfig::default();

    let unbounded = levenberg_marquardt(&problem, &start, &config).expect("solvable");
    let bounded =
        levenberg_marquardt_bounded(&problem, &start, &config, &ParameterBounds::unbounded(2))
            .expect("solvable");

    assert_eq!(bounded.parameters, unbounded.parameters);
    assert_eq!(bounded.cost, unbounded.cost);
    assert_eq!(bounded.iterations, unbounded.iterations);
    assert_eq!(bounded.termination, unbounded.termination);
    assert_eq!(bounded.active_bounds, vec![None, None]);
}

fn inactive_finite_bounds_reproduce_the_unbounded_solve_bit_for_bit<T: LeastSquaresScalar>() {
    // Finite bounds the trajectory never touches must not perturb a single
    // bit: the active set stays empty and no step is ever clamped.
    let problem = LinearProblem::<T> {
        matrix: [1.0, 0.0, 0.0, 1.0, 1.0, 1.0].map(f).to_vec(),
        target: [2.0, -1.0, 1.0].map(f).to_vec(),
        parameters: 2,
    };
    let start = [T::ZERO, T::ZERO];
    let config = LevenbergMarquardtConfig::default();
    let bounds = ParameterBounds::new(vec![f(-10.0), f(-10.0)], vec![f(10.0), f(10.0)]);

    let unbounded = levenberg_marquardt(&problem, &start, &config).expect("solvable");
    let bounded =
        levenberg_marquardt_bounded(&problem, &start, &config, &bounds).expect("solvable");

    assert_eq!(bounded.parameters, unbounded.parameters);
    assert_eq!(bounded.cost, unbounded.cost);
    assert_eq!(bounded.iterations, unbounded.iterations);
    assert_eq!(bounded.active_bounds, vec![None, None]);
}

fn invalid_bounds_are_rejected<T: LeastSquaresScalar>() {
    let problem = gaussian_problem::<T>();
    let start = [f(0.4), f(0.0), f(1.5)];
    let config = LevenbergMarquardtConfig::default();

    let inverted = ParameterBounds::new(vec![f(1.0); 3], vec![f(0.0); 3]);
    let error = levenberg_marquardt_bounded(&problem, &start, &config, &inverted)
        .expect_err("a lower bound above its upper bound is not a box");
    assert!(
        matches!(error, SolverError::InvalidBounds { .. }),
        "must name the bounds contract, got {error}"
    );

    let short = ParameterBounds::new(vec![f(0.0); 2], vec![f(1.0); 2]);
    let error = levenberg_marquardt_bounded(&problem, &start, &config, &short)
        .expect_err("bounds must cover every parameter");
    assert!(matches!(error, SolverError::InvalidBounds { .. }));

    let nan = ParameterBounds::new(vec![f(f64::NAN); 3], vec![f(1.0); 3]);
    let error = levenberg_marquardt_bounded(&problem, &start, &config, &nan)
        .expect_err("a NaN bound fences nothing and must be refused");
    assert!(matches!(error, SolverError::InvalidBounds { .. }));
}

#[test]
fn mgh10_start1_bounded_stays_feasible() {
    // MGH10's natural bounds: every Meyer parameter is a positive physical
    // quantity (b3 keeps x + b3 > 0 on the data range), so the box is
    // [0, ∞)³. Bounds are not step control — coeus #786's ridge lock-up is a
    // trust-region problem — so this test asserts only the guarantee bounds
    // themselves make: every evaluated point and the result stay feasible.
    //
    // It deliberately does NOT assert the bounded RSS matches the unbounded
    // run, because measured it does not: the bounded run ends at RSS
    // 1.25e9 against the unbounded 1.46e6 (both printed below; certified
    // 87.945855171). Clamped trials on the Meyer ridge interact with the
    // fixed ×10/÷10 damping badly enough to cost orders of magnitude —
    // evidence that bounds are no substitute for #786's step control, and
    // recorded here rather than asserted away.
    let problem = RecordingProblem::new(Mgh10Problem::<f64>::nist());
    let start = [2.0, 400_000.0, 25_000.0];
    let config = LevenbergMarquardtConfig {
        max_iterations: 2500,
        ..LevenbergMarquardtConfig::default()
    };

    let unbounded = levenberg_marquardt(&problem.inner, &start, &config).expect("solvable");
    let bounds = ParameterBounds::new(vec![0.0; 3], vec![f64::INFINITY; 3]);
    let bounded =
        levenberg_marquardt_bounded(&problem, &start, &config, &bounds).expect("solvable");

    for point in problem.evaluated.borrow().iter() {
        for (index, value) in point.iter().enumerate() {
            assert!(
                *value >= 0.0,
                "the bounded MGH10 solve evaluated parameter {index} at {value}"
            );
        }
    }
    for value in &bounded.parameters {
        assert!(*value >= 0.0, "the bounded result must be feasible");
    }
    assert!(
        bounded.cost.is_finite(),
        "the bounded MGH10 result must at least be a finite point"
    );
    // The measured comparison, asserted as ranges so the numbers stay on
    // record in the failure message if the trajectory ever changes:
    // unbounded RSS 1.464829e6 (IterationLimit, 2500 iters), bounded RSS
    // 1.250071e9 (StepTolerance, 5 iters), certified 87.945855171.
    assert!(
        2.0 * unbounded.cost > 1.0e6 && 2.0 * bounded.cost > 1.0e9,
        "MGH10 record drifted: unbounded RSS {:.6e} ({:?}, {} iters), \
         bounded RSS {:.6e} ({:?}, {} iters), certified 87.945855171",
        2.0 * unbounded.cost,
        unbounded.termination,
        unbounded.iterations,
        2.0 * bounded.cost,
        bounded.termination,
        bounded.iterations
    );
}

macro_rules! scalar_suite {
    ($module:ident, $scalar:ty) => {
        mod $module {
            #[test]
            fn unbounded_bounds_reproduce_the_unbounded_solve_bit_for_bit() {
                super::unbounded_bounds_reproduce_the_unbounded_solve_bit_for_bit::<$scalar>();
            }

            #[test]
            fn inactive_finite_bounds_reproduce_the_unbounded_solve_bit_for_bit() {
                super::inactive_finite_bounds_reproduce_the_unbounded_solve_bit_for_bit::<$scalar>(
                );
            }

            #[test]
            fn invalid_bounds_are_rejected() {
                super::invalid_bounds_are_rejected::<$scalar>();
            }
        }
    };
}

scalar_suite!(single_precision, f32);
scalar_suite!(double_precision, f64);
