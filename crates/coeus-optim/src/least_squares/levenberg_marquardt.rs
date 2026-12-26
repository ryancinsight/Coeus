//! Damped Gauss-Newton (Levenberg-Marquardt) for small dense problems.

use super::model::Model;
use coeus_core::{FloatElement, Scalar};
use leto_ops::RealScalar;

use crate::dense::{dot, infinity_norm, machine_epsilon};

use super::config::{LeastSquaresReport, LevenbergMarquardtConfig, Termination};
use super::problem::{LeastSquaresProblem, ProblemError};

/// Failure modes of the solver itself, as distinct from the problem's.
#[derive(Debug, thiserror::Error)]
pub enum SolverError {
    /// The initial parameter vector length disagrees with the problem.
    #[error("expected {expected} parameters, got {actual}")]
    ParameterCount {
        /// What the problem declares.
        expected: usize,
        /// What the caller supplied.
        actual: usize,
    },

    /// A least-squares problem needs at least as many residuals as parameters.
    ///
    /// With fewer, `JᵀJ` is singular by construction and the fit is
    /// underdetermined: damping would mask that rather than solve it.
    #[error("underdetermined: {residuals} residuals for {parameters} parameters")]
    Underdetermined {
        /// Residual count.
        residuals: usize,
        /// Parameter count.
        parameters: usize,
    },

    /// The problem reported an unrecoverable evaluation failure.
    #[error(transparent)]
    Problem(#[from] ProblemError),

    /// No representable damped system could be constructed.
    #[error("unable to form or solve the damped least-squares system")]
    Singular,

    /// The model produced a non-finite residual or Jacobian entry.
    #[error("non-finite value in {evaluation} at iteration {iteration}")]
    NonFinite {
        /// Which evaluation produced it.
        evaluation: &'static str,
        /// Iteration it appeared at.
        iteration: usize,
    },
}

/// Scalars this solver operates on.
///
/// Composes coeus's element vocabulary with leto's dense-linear-algebra
/// vocabulary, the same bridge `AttentionScalar` uses in `coeus-cpu`: the
/// solver's arithmetic is coeus's, and the augmented QR solve is leto's.
pub trait LeastSquaresScalar: Scalar + RealScalar + FloatElement {}

impl<T: Scalar + RealScalar + FloatElement> LeastSquaresScalar for T {}

/// Solve `min 0.5‖r(p)‖²` by damped Gauss-Newton from `initial_parameters`.
///
/// QR factors the augmented, column-scaled system (Leto Householder
/// for general problems, direct orthogonalization for separated pairs)
/// without forming JᵀJ. Each trial compares the observed decrease with
/// the linear model prediction. Nielsen's cubic damping update rewards
/// agreement, while poor agreement shrinks the next step even on a
/// downhill trial. A rejection reuses the accepted linearization.
///
/// See H. B. Nielsen, *Damping Parameter in Marquardt's Method* (1999).
///
/// Convergence is decided by the derived criteria in
/// [`LevenbergMarquardtConfig`]; the iteration cap is a runaway guard and is
/// reported as a non-converged [`Termination::IterationLimit`].
///
/// # Errors
///
/// [`SolverError`] for a malformed problem, an unrecoverable evaluation
/// failure, a non-finite model value, or a Jacobian degenerate enough that
/// damping cannot produce a solvable system.
pub fn levenberg_marquardt<T, P>(
    problem: &P,
    initial_parameters: &[T],
    config: &LevenbergMarquardtConfig<T>,
) -> Result<LeastSquaresReport<T>, SolverError>
where
    T: LeastSquaresScalar,
    P: LeastSquaresProblem<T>,
{
    let parameter_count = problem.parameter_count();
    let residual_count = problem.residual_count();

    if initial_parameters.len() != parameter_count {
        return Err(SolverError::ParameterCount {
            expected: parameter_count,
            actual: initial_parameters.len(),
        });
    }
    Workspace::new(residual_count, parameter_count)?.solve(problem, initial_parameters, config)
}

pub(super) struct Workspace<T> {
    model: Model<T>,
    epsilon: T,
    residuals: Vec<T>,
    trial_residuals: Vec<T>,
    trial_parameters: Vec<T>,
}

impl<T: LeastSquaresScalar> Workspace<T> {
    pub fn new(m: usize, n: usize) -> Result<Self, SolverError> {
        if m < n {
            return Err(SolverError::Underdetermined {
                residuals: m,
                parameters: n,
            });
        }
        Ok(Self {
            model: Model::new(m, n)?,
            epsilon: machine_epsilon::<T>(),
            residuals: vec![T::ZERO; m],
            trial_residuals: vec![T::ZERO; m],
            trial_parameters: vec![T::ZERO; n],
        })
    }

    pub fn solve<P: LeastSquaresProblem<T>>(
        &mut self,
        problem: &P,
        initial: &[T],
        config: &LevenbergMarquardtConfig<T>,
    ) -> Result<LeastSquaresReport<T>, SolverError> {
        let mut parameters = initial.to_vec();
        check_finite(initial, "initial parameters", 0)?;
        problem.residuals(initial, &mut self.residuals)?;
        check_finite(&self.residuals, "residuals", 0)?;
        let mut cost = half_sum_of_squares(&self.residuals);
        check_finite(&[cost], "cost", 0)?;
        let mut control = Control::new(config, self.epsilon);
        let mut iterations = 0;
        let mut stop = None;
        loop {
            // Refresh once per accepted point, including the returned one.
            problem.jacobian(&parameters, &mut self.model.jacobian)?;
            check_finite(&self.model.jacobian, "jacobian", iterations)?;
            if !parameters.is_empty() {
                self.model.update_gradient(&self.residuals);
            }
            check_finite(&self.model.gradient, "gradient", iterations)?;
            let gradient_norm = infinity_norm(&self.model.gradient);
            if let Some(termination) = stop {
                return Ok(report(
                    parameters,
                    cost,
                    gradient_norm,
                    iterations,
                    termination,
                ));
            }
            if iterations == config.max_iterations {
                return Ok(report(
                    parameters,
                    cost,
                    gradient_norm,
                    iterations,
                    Termination::IterationLimit,
                ));
            }
            if parameters.is_empty() || gradient_norm <= config.gradient_tolerance {
                return Ok(report(
                    parameters,
                    cost,
                    gradient_norm,
                    iterations,
                    Termination::GradientTolerance,
                ));
            }
            self.model.prepare(&parameters, &self.residuals)?;
            loop {
                iterations += 1;
                if let Some((trial_cost, rho, predicted)) =
                    self.acceptable_trial(problem, &parameters, cost, control.lambda)?
                {
                    control.accept(rho, config);
                    if self.model.small_step(&parameters, config.step_tolerance) {
                        stop = Some(Termination::StepTolerance);
                    } else if (cost - trial_cost).max_scalar(predicted)
                        <= config.cost_tolerance * cost
                    {
                        stop = Some(Termination::CostTolerance);
                    }
                    std::mem::swap(&mut parameters, &mut self.trial_parameters);
                    std::mem::swap(&mut self.residuals, &mut self.trial_residuals);
                    cost = trial_cost;
                    break;
                }
                if iterations == config.max_iterations {
                    return Ok(report(
                        parameters,
                        cost,
                        gradient_norm,
                        iterations,
                        Termination::IterationLimit,
                    ));
                }
                control.reject(config);
            }
        }
    }

    /// A malformed trial, domain rejection or poor model agreement leaves
    /// both the accepted point and its linearization untouched.
    fn acceptable_trial<P: LeastSquaresProblem<T>>(
        &mut self,
        problem: &P,
        parameters: &[T],
        cost: T,
        lambda: T,
    ) -> Result<Option<(T, T, T)>, SolverError> {
        let Some(predicted_rss) = self
            .model
            .trial(lambda, parameters, &mut self.trial_parameters)
        else {
            return Ok(None);
        };
        match problem.residuals(&self.trial_parameters, &mut self.trial_residuals) {
            Ok(()) => {
                let trial_cost = half_sum_of_squares(&self.trial_residuals);
                let predicted = predicted_rss / (T::ONE + T::ONE);
                let rho = (cost - trial_cost) / predicted;
                // Standard LM acceptance threshold. A positive but negligible
                // fraction of the predicted decrease does not justify a step.
                Ok(
                    (rho.is_finite() && rho > <T as FloatElement>::from_f64(1e-4))
                        .then_some((trial_cost, rho, predicted)),
                )
            }
            Err(ProblemError::Domain { .. }) => Ok(None),
            Err(error) => Err(error.into()),
        }
    }
}

struct Control<T> {
    lambda: T,
    growth: T,
    floor: T,
    ceiling: T,
}

impl<T: LeastSquaresScalar> Control<T> {
    fn new(config: &LevenbergMarquardtConfig<T>, epsilon: T) -> Self {
        // QR sees sqrt(lambda); keep the regularizing rows representable.
        let floor = epsilon * epsilon;
        let ceiling = T::ONE / epsilon;
        Self {
            lambda: config.initial_damping.max_scalar(floor).min_scalar(ceiling),
            growth: T::ONE + T::ONE,
            floor,
            ceiling,
        }
    }
    fn accept(&mut self, rho: T, config: &LevenbergMarquardtConfig<T>) {
        let two = T::ONE + T::ONE;
        let t = two * rho.min_scalar(T::ONE) - T::ONE;
        let decrease = config.damping_decrease.max_scalar(T::ONE);
        let factor = (T::ONE - t * t * t).max_scalar(T::ONE / decrease);
        self.lambda = (self.lambda * factor)
            .max_scalar(self.floor)
            .min_scalar(self.ceiling);
        self.growth = two;
    }
    fn reject(&mut self, config: &LevenbergMarquardtConfig<T>) {
        let multiplier = self
            .growth
            .min_scalar(config.damping_increase.max_scalar(T::ONE));
        self.lambda = (self.lambda * multiplier).min_scalar(self.ceiling);
        self.growth = (multiplier + multiplier).min_scalar(self.ceiling);
    }
}

fn half_sum_of_squares<T: Scalar + FloatElement>(values: &[T]) -> T {
    dot(values, values) / <T as FloatElement>::from_f64(2.0)
}

fn check_finite<T: Scalar + FloatElement>(
    values: &[T],
    evaluation: &'static str,
    iteration: usize,
) -> Result<(), SolverError> {
    if values.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(SolverError::NonFinite {
            evaluation,
            iteration,
        })
    }
}

fn report<T>(
    parameters: Vec<T>,
    cost: T,
    gradient_norm: T,
    iterations: usize,
    termination: Termination,
) -> LeastSquaresReport<T> {
    LeastSquaresReport {
        parameters,
        cost,
        gradient_norm,
        iterations,
        termination,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gain_controls_damping_and_resets_rejection_growth() {
        let cfg = LevenbergMarquardtConfig::<f64>::default();
        let mut control = Control::new(&cfg, f64::EPSILON);
        control.reject(&cfg);
        control.reject(&cfg);
        assert_eq!(control.lambda, 8. * cfg.initial_damping);
        let before = control.lambda;
        control.accept(0.25, &cfg);
        assert_eq!(control.lambda, before * 1.125);
        let after = control.lambda;
        control.reject(&cfg);
        assert_eq!(control.lambda, 2. * after);
        control.accept(1., &cfg);
        assert!((control.lambda / (2. * after) - 1. / 3.).abs() < f64::EPSILON);
    }
}
