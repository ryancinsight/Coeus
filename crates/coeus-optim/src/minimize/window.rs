//! ITK's windowed energy-profile convergence monitor.

use std::collections::VecDeque;

use crate::objective::ObjectiveScalar;

/// ITK `WindowConvergenceMonitoringFunction`.
///
/// Keeps the last `size` objective values, each normalized by the running sum
/// of `|value|` over every value ever added, places them at `t = n/(size − 1)`
/// on `[0, 1]`, fits a linear B-spline with two control points by the
/// single-level Lee–Wolberg–Shin scattered-data approximation (ITK's
/// `BSplineScatteredDataPointSetToImageFilter` with one level, order 1 and two
/// control points), and reports the negated slope of that fit at `t = 1`. A
/// profile still falling steeply reports a large positive value; a flat or
/// rising one reports zero or less.
pub(crate) struct ConvergenceWindow<T> {
    values: VecDeque<T>,
    size: usize,
    total_energy: T,
}

impl<T: ObjectiveScalar> ConvergenceWindow<T> {
    /// A monitor over the last `size ≥ 2` values.
    pub(crate) fn new(size: usize) -> Self {
        Self {
            values: VecDeque::with_capacity(size + 1),
            size,
            total_energy: T::ZERO,
        }
    }

    pub(crate) fn push(&mut self, value: T) {
        self.values.push_back(value);
        if self.values.len() > self.size {
            self.values.pop_front();
        }
        self.total_energy += value.abs_val();
    }

    /// The convergence value, or `None` until the window is full.
    pub(crate) fn convergence_value(&self) -> Option<T> {
        if self.values.len() < self.size || self.total_energy <= T::ZERO {
            return None;
        }
        // Lee, Wolberg & Shin 1997, "Scattered data interpolation with
        // multilevel B-splines", eqs. 5–6, for the hat basis (1 − t, t): each
        // point proposes φₖ = wₖ·z / Σw², and each control point takes the
        // w²-weighted mean of its proposals.
        let last = <T as coeus_core::FloatElement>::from_f64((self.size - 1) as f64);
        let mut numerators = [T::ZERO; 2];
        let mut denominators = [T::ZERO; 2];
        for (index, value) in self.values.iter().enumerate() {
            let t = <T as coeus_core::FloatElement>::from_f64(index as f64) / last;
            let weights = [T::ONE - t, t];
            let squared_sum = weights[0] * weights[0] + weights[1] * weights[1];
            let normalized = *value / self.total_energy;
            for k in 0..2 {
                let squared = weights[k] * weights[k];
                numerators[k] += squared * weights[k] * normalized / squared_sum;
                denominators[k] += squared;
            }
        }
        let control = [
            numerators[0] / denominators[0],
            numerators[1] / denominators[1],
        ];
        Some(control[0] - control[1])
    }
}
