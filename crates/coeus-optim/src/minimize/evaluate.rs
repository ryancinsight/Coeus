//! Counted objective evaluation and configuration validation, shared by every
//! minimizer so they agree on what a rejected point and a valid setting are.

use coeus_core::{FloatElement, NumericElement};

use super::report::{ConfigError, MinimizerError};
use crate::dense::is_finite;
use crate::objective::{Objective, ObjectiveError, ObjectiveScalar, SmoothObjective};

/// `+∞` in `T`: the value a rejected trial point ranks as.
pub(crate) fn infinity<T: ObjectiveScalar>() -> T {
    <T as FloatElement>::from_f64(f64::INFINITY)
}

/// A problem with an evaluation counter, so every report counts the same way.
pub(crate) struct Counted<'a, P: ?Sized> {
    problem: &'a P,
    pub(crate) evaluations: usize,
}

impl<'a, P: ?Sized> Counted<'a, P> {
    pub(crate) fn new(problem: &'a P) -> Self {
        Self {
            problem,
            evaluations: 0,
        }
    }

    /// The value at a trial point the optimizer chose.
    ///
    /// A domain error ranks the point `+∞`, worse than every defined point,
    /// and so does a returned `+∞` — the two ways a caller can fence off an
    /// infeasible region. NaN and `-∞` are errors: neither can be ranked.
    pub(crate) fn value<T>(
        &mut self,
        parameters: &[T],
        iteration: usize,
    ) -> Result<T, MinimizerError>
    where
        T: ObjectiveScalar,
        P: Objective<T>,
    {
        self.evaluations += 1;
        match self.problem.value(parameters) {
            Ok(value) if is_finite(value) || value == infinity() => Ok(value),
            Ok(_) => Err(MinimizerError::NonFinite {
                evaluation: "objective",
                iteration,
            }),
            Err(ObjectiveError::Domain { .. }) => Ok(infinity()),
            Err(error) => Err(error.into()),
        }
    }

    /// Value and gradient at an iterate a gradient method must step from.
    ///
    /// No step direction exists without a gradient, so here a domain error is
    /// fatal and every value and gradient entry must be finite.
    pub(crate) fn value_and_gradient<T>(
        &mut self,
        parameters: &[T],
        gradient: &mut [T],
        iteration: usize,
    ) -> Result<T, MinimizerError>
    where
        T: ObjectiveScalar,
        P: SmoothObjective<T>,
    {
        self.evaluations += 1;
        let value = self.problem.value_and_gradient(parameters, gradient)?;
        if !is_finite(value) {
            return Err(MinimizerError::NonFinite {
                evaluation: "objective",
                iteration,
            });
        }
        if !gradient.iter().all(|entry| is_finite(*entry)) {
            return Err(MinimizerError::NonFinite {
                evaluation: "gradient",
                iteration,
            });
        }
        Ok(value)
    }
}

/// Check the start against the problem and resolve the per-parameter scales.
///
/// `None` is the identity. Scales follow the ITK v4 convention: a gradient
/// method divides each gradient component by its scale, and a
/// derivative-free method measures parameter `j` in units of `1 / scale[j]`,
/// so a parameter with a large scale moves less.
pub(crate) fn prepare<T, P>(
    problem: &P,
    initial: &[T],
    scales: Option<&[T]>,
) -> Result<Vec<T>, MinimizerError>
where
    T: ObjectiveScalar,
    P: Objective<T> + ?Sized,
{
    let expected = problem.parameter_count();
    if initial.len() != expected {
        return Err(MinimizerError::ParameterCount {
            expected,
            actual: initial.len(),
        });
    }
    let Some(scales) = scales else {
        return Ok(vec![T::ONE; expected]);
    };
    if scales.len() != expected {
        return Err(ConfigError::LengthMismatch {
            field: "scales",
            expected,
            actual: scales.len(),
        }
        .into());
    }
    if let Some((index, value)) = scales
        .iter()
        .enumerate()
        .find(|(_, scale)| !(is_finite(**scale) && **scale > T::ZERO))
    {
        return Err(ConfigError::InvalidScale {
            index,
            value: NumericElement::to_f64(*value),
        }
        .into());
    }
    Ok(scales.to_vec())
}

fn finite<T: ObjectiveScalar>(field: &'static str, value: T) -> Result<f64, ConfigError> {
    if is_finite(value) {
        Ok(NumericElement::to_f64(value))
    } else {
        Err(ConfigError::NonFinite { field })
    }
}

/// `value` must be finite and strictly positive.
pub(crate) fn positive<T: ObjectiveScalar>(
    field: &'static str,
    value: T,
) -> Result<(), ConfigError> {
    let value = finite(field, value)?;
    if value > 0.0 {
        Ok(())
    } else {
        Err(ConfigError::NotPositive { field, value })
    }
}

/// `value` must be finite and non-negative.
pub(crate) fn non_negative<T: ObjectiveScalar>(
    field: &'static str,
    value: T,
) -> Result<(), ConfigError> {
    let value = finite(field, value)?;
    if value >= 0.0 {
        Ok(())
    } else {
        Err(ConfigError::Negative { field, value })
    }
}

/// `value` must be finite and lie strictly inside `(lower, upper)`.
pub(crate) fn within<T: ObjectiveScalar>(
    field: &'static str,
    value: T,
    lower: f64,
    upper: f64,
) -> Result<(), ConfigError> {
    let value = finite(field, value)?;
    if value > lower && value < upper {
        Ok(())
    } else {
        Err(ConfigError::OutOfRange {
            field,
            value,
            lower,
            upper,
        })
    }
}

/// `count` must be at least one.
pub(crate) fn nonzero(field: &'static str, count: usize) -> Result<(), ConfigError> {
    if count == 0 {
        Err(ConfigError::ZeroCount { field })
    } else {
        Ok(())
    }
}
