//! elastix's ASGD parameter estimation: formulas, gradient sampling, and an
//! estimated run.

use std::cell::RefCell;

use coeus_core::{FloatElement, NumericElement};

use super::fixtures::{assert_near, NoisyBowl, ScaledBowl};
use crate::minimize::normal::NormalVariates;
use crate::minimize::{
    sample_gradient_statistics, AdaptiveStochasticGradientDescent, ConfigError, GradientStatistics,
    JacobianTerms, Minimizer, MinimizerError, NoObserver,
};
use crate::ObjectiveScalar;

fn of<T: ObjectiveScalar>(value: f64) -> T {
    <T as FloatElement>::from_f64(value)
}

fn close<T: ObjectiveScalar>(actual: T, expected: f64, relative: f64) {
    let actual = NumericElement::to_f64(actual);
    assert!(
        (actual - expected).abs() <= relative * expected.abs(),
        "expected {expected} within {relative:e} relative, got {actual}"
    );
}

fn bowl() -> ScaledBowl {
    ScaledBowl {
        weights: vec![1.0, 4.0],
        centre: vec![3.0, -1.0],
    }
}

fn noisy(noise: f64, seed: u64) -> NoisyBowl {
    NoisyBowl {
        bowl: bowl(),
        noise,
        deviates: RefCell::new(NormalVariates::new(seed)),
    }
}

/// Klein et al. 2009 §4 by hand: `TrC = 4`, `TrCC = 8`, `maxJJ = 9`,
/// `maxJCJ = 16`, `gg = 1`, `ee = 3`, `δ = 1`, `ζ = 0.1`, `A = 20` give
/// `σ₁ = ½`, `σ₃ = √3/2`, `a_max = 20·1/(½·4) = 10`, noise factor ¼, so
/// `a = 2.5`, `f_min = −0.99 + 0.245`, `ω = 0.1·¾·√8`; 16 measurements and
/// `σ = ⅓`.
fn formulas<T: ObjectiveScalar>() {
    let jacobian = JacobianTerms {
        trace: of::<T>(4.0),
        squared_frobenius: of(8.0),
        max_jj: of(9.0),
        max_jcj: of(16.0),
    };
    assert_eq!(jacobian.gradient_measurements(), 16);
    close(jacobian.perturbation_sigma(T::ONE), 1.0 / 3.0, 1e-6);

    let gradients = GradientStatistics {
        exact_squared_norm: of(1.0),
        error_squared_norm: of(3.0),
    };
    let estimated = AdaptiveStochasticGradientDescent::<T>::default().with_estimated_parameters(
        &jacobian,
        &gradients,
        T::ONE,
        of(0.1),
    );
    close(estimated.step_gain, 2.5, 1e-6);
    close(estimated.gain_decay, 1.0, 0.0);
    close(estimated.sigmoid_max, 1.0, 0.0);
    close(estimated.sigmoid_min, -0.745, 1e-6);
    close(estimated.sigmoid_scale, 0.075 * 8.0_f64.sqrt(), 1e-6);
    estimated
        .validate()
        .expect("estimated parameters are valid");

    // No gradient signal leaves a = 0, which validation rejects.
    let flat = AdaptiveStochasticGradientDescent::<T>::default().with_estimated_parameters(
        &jacobian,
        &GradientStatistics {
            exact_squared_norm: T::ZERO,
            error_squared_norm: T::ZERO,
        },
        T::ONE,
        of(0.1),
    );
    assert!(matches!(
        flat.minimize(&bowl(), &[T::ZERO, T::ZERO], &mut NoObserver),
        Err(MinimizerError::Config(ConfigError::NotPositive {
            field: "step_gain",
            ..
        }))
    ));
}

#[test]
fn applies_the_published_formulas() {
    formulas::<f32>();
    formulas::<f64>();
}

fn sampling<T: ObjectiveScalar>() {
    // At the minimum with perturbation σ, gⱼ = 2wⱼ·σ·zⱼ/√sⱼ, so the
    // preconditioned E‖g/√s‖² = 4σ²·Σ(wⱼ/sⱼ)², and the noise adds
    // E‖n/√s‖² = noise²·Σ 1/sⱼ.
    let sigma = 0.5;
    let scales = [T::ONE, of(2.0)];
    let statistics = sample_gradient_statistics(
        (&bowl(), &noisy(0.3, 11)),
        &[of(3.0), of(-1.0)],
        Some(&scales),
        (of(sigma), 20_000, 5),
    )
    .expect("finite");
    close(
        statistics.exact_squared_norm,
        4.0 * sigma * sigma * (1.0 + 4.0),
        0.05,
    );
    close(statistics.error_squared_norm, 0.09 * 1.5, 0.05);

    let exact = sample_gradient_statistics(
        (&bowl(), &bowl()),
        &[T::ZERO, T::ZERO],
        None,
        (of(sigma), 8, 5),
    )
    .expect("finite");
    close(exact.error_squared_norm, 0.0, 0.0);

    assert!(matches!(
        sample_gradient_statistics(
            (&bowl(), &bowl()),
            &[T::ZERO, T::ZERO],
            None,
            (T::ONE, 0, 5)
        ),
        Err(MinimizerError::Config(ConfigError::ZeroCount {
            field: "measurements"
        }))
    ));
}

#[test]
fn samples_gradient_statistics() {
    sampling::<f32>();
    sampling::<f64>();
}

fn estimated_run<T: ObjectiveScalar>() {
    // A translation: every sample's Jacobian is the 2 × 2 identity, so
    // C = I, TrC = TrCC = 2 and maxJJ = maxJCJ = 2 + 2√2·√2 = 6.
    let jacobian = JacobianTerms {
        trace: of::<T>(2.0),
        squared_frobenius: of(2.0),
        max_jj: of(6.0),
        max_jcj: of(6.0),
    };
    let start = [T::ZERO, T::ZERO];
    let delta = T::ONE;
    let gradients = sample_gradient_statistics(
        (&bowl(), &noisy(2.0, 3)),
        &start,
        None,
        (
            jacobian.perturbation_sigma(delta),
            jacobian.gradient_measurements(),
            9,
        ),
    )
    .expect("finite");
    let optimizer = AdaptiveStochasticGradientDescent {
        max_iterations: 2_000,
        ..AdaptiveStochasticGradientDescent::default()
    }
    .with_estimated_parameters(&jacobian, &gradients, delta, of(0.1));
    let report = optimizer
        .minimize(&noisy(2.0, 7), &start, &mut NoObserver)
        .expect("solvable");
    assert_near(&report.parameters, &[3.0, -1.0], 0.2);
}

#[test]
fn an_estimated_run_reaches_a_noisy_minimum() {
    estimated_run::<f32>();
    estimated_run::<f64>();
}
