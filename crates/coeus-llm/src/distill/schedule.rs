//! Temperature and divergence annealing schedules for knowledge distillation.

use coeus_autograd::DivergenceKind;
use std::f64::consts::PI;

/// Softmax temperature schedule evaluated at each 1-based optimizer step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TemperatureSchedule {
    /// Fixed constant temperature throughout training.
    Constant(f64),
    /// Linear interpolation from `start` (step 1) to `end` (final step).
    Linear {
        /// Initial temperature at step 1 (`> 0`).
        start: f64,
        /// Final temperature at `total_steps` (`> 0`).
        end: f64,
    },
    /// Cosine annealing from `start` (step 1) to `end` (final step).
    Cosine {
        /// Initial temperature at step 1 (`> 0`).
        start: f64,
        /// Final temperature at `total_steps` (`> 0`).
        end: f64,
    },
}

impl Default for TemperatureSchedule {
    fn default() -> Self {
        Self::Constant(2.0)
    }
}

impl TemperatureSchedule {
    /// Validate that all configured temperatures are finite and strictly positive.
    ///
    /// # Errors
    ///
    /// Returns an error string if any temperature is non-finite or `<= 0`.
    pub fn validate(&self) -> Result<(), String> {
        match *self {
            Self::Constant(t) => validate_positive(t, "temperature"),
            Self::Linear { start, end } | Self::Cosine { start, end } => {
                validate_positive(start, "temperature start")?;
                validate_positive(end, "temperature end")
            }
        }
    }

    /// Whether this schedule produces a constant temperature across all steps.
    #[must_use]
    pub fn is_constant(&self) -> bool {
        match *self {
            Self::Constant(_) => true,
            Self::Linear { start, end } | Self::Cosine { start, end } => {
                (start - end).abs() <= 1e-12
            }
        }
    }

    /// Evaluate the active temperature for a 1-based `step` over `total_steps`.
    #[must_use]
    pub fn at(&self, step: usize, total_steps: usize) -> f64 {
        let p = progress(step, total_steps);
        match *self {
            Self::Constant(t) => t,
            Self::Linear { start, end } => start + (end - start) * p,
            Self::Cosine { start, end } => {
                let cosine = 0.5 * (1.0 + (PI * p).cos());
                end + (start - end) * cosine
            }
        }
    }
}

/// Divergence schedule evaluated at each 1-based optimizer step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DivergenceSchedule {
    /// Use a fixed divergence kind throughout training.
    Fixed(DivergenceKind),
    /// Cosine-anneal the mixing weight `beta` of [`DivergenceKind::GeneralizedJsd`]
    /// from `start_beta` (e.g., `0.9`, mean-seeking forward-KL heavy) to
    /// `end_beta` (e.g., `0.1`, mode-seeking reverse-KL heavy).
    JsdBetaCosine {
        /// Initial JSD `beta` at step 1 in `(0, 1)`.
        start_beta: f64,
        /// Final JSD `beta` at `total_steps` in `(0, 1)`.
        end_beta: f64,
    },
}

impl Default for DivergenceSchedule {
    fn default() -> Self {
        Self::Fixed(DivergenceKind::ReverseKl)
    }
}

impl DivergenceSchedule {
    /// Validate that all configured JSD `beta` weights lie strictly in `(0, 1)`.
    ///
    /// # Errors
    ///
    /// Returns an error string if any `beta` is non-finite or outside `(0, 1)`.
    pub fn validate(&self) -> Result<(), String> {
        match *self {
            Self::Fixed(DivergenceKind::GeneralizedJsd { beta }) => validate_beta(beta, "beta"),
            Self::Fixed(DivergenceKind::ForwardKl | DivergenceKind::ReverseKl) => Ok(()),
            Self::JsdBetaCosine {
                start_beta,
                end_beta,
            } => {
                validate_beta(start_beta, "start_beta")?;
                validate_beta(end_beta, "end_beta")
            }
        }
    }

    /// Evaluate the active [`DivergenceKind`] for a 1-based `step` over `total_steps`.
    #[must_use]
    pub fn at(&self, step: usize, total_steps: usize) -> DivergenceKind {
        match *self {
            Self::Fixed(kind) => kind,
            Self::JsdBetaCosine {
                start_beta,
                end_beta,
            } => {
                let p = progress(step, total_steps);
                let cosine = 0.5 * (1.0 + (PI * p).cos());
                let beta = end_beta + (start_beta - end_beta) * cosine;
                DivergenceKind::GeneralizedJsd { beta }
            }
        }
    }
}

#[inline]
fn progress(step: usize, total_steps: usize) -> f64 {
    if total_steps <= 1 {
        return 1.0;
    }
    let idx = step.saturating_sub(1).min(total_steps - 1);
    (idx as f64) / ((total_steps - 1) as f64)
}

#[inline]
fn validate_positive(val: f64, label: &str) -> Result<(), String> {
    if !val.is_finite() || val <= 0.0 {
        return Err(format!("{label} must be finite and > 0, got {val}"));
    }
    Ok(())
}

#[inline]
fn validate_beta(val: f64, label: &str) -> Result<(), String> {
    if !val.is_finite() || val <= 0.0 || val >= 1.0 {
        return Err(format!("{label} must be finite and in (0, 1), got {val}"));
    }
    Ok(())
}
