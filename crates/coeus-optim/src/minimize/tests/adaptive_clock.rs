//! `AdaptiveStochasticGradientDescent`'s clock against elastix's
//! `UpdateCurrentTime`, worked independently in elastix's scaled space.

use std::cell::Cell;
use std::ops::ControlFlow;

use coeus_core::{FloatElement, NumericElement};

use super::fixtures::{Analytic, ScaledBowl};
use crate::minimize::{AdaptiveStochasticGradientDescent, IterationEvent, Minimizer};
use crate::{ObjectiveError, ObjectiveScalar, SmoothObjective};

fn of<T: ObjectiveScalar>(value: f64) -> T {
    <T as FloatElement>::from_f64(value)
}

/// The gain the observer sees at each iteration.
fn gains<T, P>(optimizer: &AdaptiveStochasticGradientDescent<T>, problem: &P) -> Vec<f64>
where
    T: ObjectiveScalar,
    P: SmoothObjective<T>,
{
    let mut seen = Vec::new();
    let mut observer = |event: &IterationEvent<'_, T>| {
        seen.push(NumericElement::to_f64(event.step));
        ControlFlow::Continue(())
    };
    let start = vec![T::ZERO; problem.parameter_count()];
    optimizer
        .minimize(problem, &start, &mut observer)
        .expect("the case is solvable");
    seen
}

fn assert_gains(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (iteration, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= 1e-4 * e.abs(),
            "iteration {iteration}: expected gain {e}, got {a}"
        );
    }
}

/// elastix's ASGD on `bowl`, in elastix's own terms: parameters scaled by
/// `sₑ = √s`, gradients `g/sₑ`, the clock fed `−Σ g̃ᵢg̃′ᵢ` through
/// `itk::Functor::Sigmoid` with `β = ω·ln(−max/min)`, skipped at iteration 0.
fn elastix_gains(bowl: &ScaledBowl, scales: &[f64], settings: [f64; 6], count: usize) -> Vec<f64> {
    let [a, offset, decay, max, min, width] = settings;
    let elastix_scales: Vec<f64> = scales.iter().map(|s| s.sqrt()).collect();
    let mut scaled = vec![0.0; bowl.centre.len()];
    let mut previous = vec![0.0; scaled.len()];
    let mut time = 0.0_f64;
    let beta = width * (-max / min).ln();
    let mut gains = Vec::new();
    for iteration in 0..count {
        let parameters: Vec<f64> = scaled
            .iter()
            .zip(&elastix_scales)
            .map(|(x, s)| x / s)
            .collect();
        let mut gradient = vec![0.0; scaled.len()];
        let _ = bowl.evaluate(&parameters, &mut gradient);
        let scaled_gradient: Vec<f64> = gradient
            .iter()
            .zip(&elastix_scales)
            .map(|(g, s)| g / s)
            .collect();
        let gain = a / (offset + time + 1.0).powf(decay);
        gains.push(gain);
        for (x, g) in scaled.iter_mut().zip(&scaled_gradient) {
            *x -= gain * g;
        }
        if iteration > 0 {
            let product: f64 = previous
                .iter()
                .zip(&scaled_gradient)
                .map(|(p, g)| p * g)
                .sum();
            time += (max - min) / (1.0 + ((product + beta) / width).exp()) + min;
            time = time.max(0.0);
        }
        previous = scaled_gradient;
    }
    gains
}

fn scaled_clock<T: ObjectiveScalar>() {
    // Unequal scales put the clock's inner product in elastix's space
    // `Σ gᵢg′ᵢ/sᵢ`; the stiff axis oscillates, so the sigmoid of width 1
    // grades the clock by the product's size.
    let bowl = ScaledBowl {
        weights: vec![1.0, 1.0],
        centre: vec![1.0, -1.0],
    };
    let scales = [0.5, 2.0];
    let optimizer = AdaptiveStochasticGradientDescent::<T> {
        step_gain: of(0.4),
        gain_offset: T::ZERO,
        gain_decay: T::ONE,
        sigmoid_scale: T::ONE,
        max_iterations: 12,
        scales: Some(scales.iter().map(|s| of(*s)).collect()),
        ..AdaptiveStochasticGradientDescent::default()
    };
    let expected = elastix_gains(&bowl, &scales, [0.4, 0.0, 1.0, 1.0, -0.8, 1.0], 12);
    assert_gains(&gains(&optimizer, &bowl), &expected);
}

#[test]
fn the_clock_matches_elastix_with_unequal_scales() {
    scaled_clock::<f32>();
    scaled_clock::<f64>();
}

/// Unit gradients along alternating axes: every successive inner product is
/// exactly zero.
struct Alternating {
    calls: Cell<usize>,
}

impl Analytic for Alternating {
    fn count(&self) -> usize {
        2
    }

    fn evaluate(&self, _: &[f64], gradient: &mut [f64]) -> Result<f64, ObjectiveError> {
        let call = self.calls.get();
        self.calls.set(call + 1);
        gradient.fill(0.0);
        gradient[call % 2] = 1.0;
        Ok(0.0)
    }
}

fn clocks<T: ObjectiveScalar>() {
    let base = AdaptiveStochasticGradientDescent::<T> {
        step_gain: T::ONE,
        gain_decay: T::ONE,
        sigmoid_scale: of(0.5),
        max_iterations: 8,
        ..AdaptiveStochasticGradientDescent::default()
    };

    // β = ω·ln(−f_max/f_min) makes f(0) = 0: orthogonal gradients leave the
    // clock at t₀ = 0, so the gain stays a/(A + 1).
    let alternating = Alternating {
        calls: Cell::new(0),
    };
    assert_gains(&gains(&base, &alternating), &[1.0 / 21.0; 8]);

    // Without adaptive steps the clock drifts by (f_max + f_min)/2 = 0.1 per
    // iteration from the first, elastix's "almost Robbins–Monro".
    let drifting = AdaptiveStochasticGradientDescent {
        adaptive_step_sizes: false,
        ..base
    };
    let expected: Vec<f64> = (0..8).map(|k| 1.0 / (21.0 + 0.1 * f64::from(k))).collect();
    let bowl = ScaledBowl {
        weights: vec![1.0, 1.0],
        centre: vec![1.0, -1.0],
    };
    assert_gains(&gains(&drifting, &bowl), &expected);
}

#[test]
fn orthogonal_gradients_hold_the_clock_and_the_plain_clock_drifts() {
    clocks::<f32>();
    clocks::<f64>();
}

fn defaults<T: ObjectiveScalar>() {
    let elastix = AdaptiveStochasticGradientDescent::<T>::default();
    let settings = [
        elastix.step_gain,
        elastix.gain_offset,
        elastix.gain_decay,
        elastix.sigmoid_max,
        elastix.sigmoid_min,
        elastix.sigmoid_scale,
        elastix.initial_time,
    ]
    .map(NumericElement::to_f64);
    let expected = [400.0, 20.0, 0.602, 1.0, -0.8, 1e-8, 0.0];
    for (actual, wanted) in settings.iter().zip(expected) {
        assert!((actual - wanted).abs() <= 1e-6 * wanted.abs());
    }
    assert!(elastix.adaptive_step_sizes && !elastix.constant_step);
    assert_eq!((elastix.max_iterations, elastix.scales), (500, None));
}

#[test]
fn defaults_are_elastix_without_estimation() {
    defaults::<f32>();
    defaults::<f64>();
}
