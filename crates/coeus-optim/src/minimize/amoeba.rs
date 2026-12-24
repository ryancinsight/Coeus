//! The Nelder–Mead downhill simplex.

use coeus_core::FloatElement;

use super::coefficients::Coefficients;
use super::evaluate::{non_negative, positive, prepare, Counted};
use super::observer::{Minimizer, Observer};
use super::report::{ConfigError, MinimizerError, MinimizerReport, StopReason};
use super::simplex::Simplex;
use crate::objective::{Objective, ObjectiveScalar};

/// Derivative-free minimization by the Nelder–Mead downhill simplex.
///
/// ITK `AmoebaOptimizerv4`'s contract (scaled search space, automatic initial
/// simplex, parameter and function tolerances) over the standard iteration of
/// Lagarias et al. 1998 (SIAM J. Optim. 9(1) 112–147), as MATLAB's
/// `fminsearch` runs it. ITK's `vnl_amoeba` accepts a contraction only when it
/// beats the best vertex, and so shrinks far more often.
///
/// The search runs on `x̃ⱼ = pⱼ · scaleⱼ`. Vertex `j + 1` of the initial
/// simplex offsets `x̃ⱼ` by [`Self::initial_simplex_delta`]`[j]`, or by ITK's
/// automatic 5 % of `x̃ⱼ` (`0.00025` where `|x̃ⱼ| ≤ 0.00025`). The run stops
/// once every vertex is within the parameter tolerance of the best (scaled
/// infinity norm) and every value within the function tolerance. An
/// iteration is one simplex step; the observer sees the best vertex with the
/// simplex size as [`IterationEvent::step`](super::IterationEvent::step).
#[derive(Clone, Debug)]
pub struct Amoeba<T> {
    /// Initial simplex offsets in scaled units; `None` is ITK's automatic one.
    pub initial_simplex_delta: Option<Vec<T>>,
    /// Largest scaled distance from the best vertex at convergence.
    pub parameters_convergence_tolerance: T,
    /// Largest value spread across the simplex at convergence.
    pub function_convergence_tolerance: T,
    /// Simplex-step cap.
    pub max_iterations: usize,
    /// Reflection, expansion, contraction and shrink coefficients.
    pub coefficients: Coefficients<T>,
    /// Per-parameter scales multiplying the search coordinates.
    pub scales: Option<Vec<T>>,
}

impl<T: ObjectiveScalar> Default for Amoeba<T> {
    /// ITK's defaults: automatic simplex, parameter tolerance `10⁻⁸`, function
    /// tolerance `10⁻⁴`, 500 iterations; the standard coefficients.
    fn default() -> Self {
        Self {
            initial_simplex_delta: None,
            parameters_convergence_tolerance: <T as FloatElement>::from_f64(1e-8),
            function_convergence_tolerance: <T as FloatElement>::from_f64(1e-4),
            max_iterations: 500,
            coefficients: Coefficients::standard(),
            scales: None,
        }
    }
}

impl<T: ObjectiveScalar> Amoeba<T> {
    /// Check every setting.
    ///
    /// # Errors
    ///
    /// [`ConfigError`] naming the first invalid field.
    pub fn validate(&self) -> Result<(), ConfigError> {
        non_negative(
            "parameters_convergence_tolerance",
            self.parameters_convergence_tolerance,
        )?;
        non_negative(
            "function_convergence_tolerance",
            self.function_convergence_tolerance,
        )?;
        self.coefficients.validate()
    }

    fn initial_delta(&self, start: &[T]) -> Result<Vec<T>, MinimizerError> {
        if let Some(delta) = &self.initial_simplex_delta {
            if delta.len() != start.len() {
                return Err(ConfigError::LengthMismatch {
                    field: "initial_simplex_delta",
                    expected: start.len(),
                    actual: delta.len(),
                }
                .into());
            }
            for value in delta {
                positive("initial_simplex_delta", value.abs_val())?;
            }
            return Ok(delta.clone());
        }
        let zero_term = <T as FloatElement>::from_f64(0.00025);
        let relative = <T as FloatElement>::from_f64(0.05);
        Ok(start
            .iter()
            .map(|x| {
                if x.abs_val() > zero_term {
                    relative * *x
                } else {
                    zero_term
                }
            })
            .collect())
    }
}

impl<T, P> Minimizer<T, P> for Amoeba<T>
where
    T: ObjectiveScalar,
    P: Objective<T> + ?Sized,
{
    fn minimize<O: Observer<T>>(
        &self,
        problem: &P,
        initial: &[T],
        observer: &mut O,
    ) -> Result<MinimizerReport<T>, MinimizerError> {
        self.validate()?;
        let scales = prepare(problem, initial, self.scales.as_deref())?;
        let start: Vec<T> = initial.iter().zip(&scales).map(|(p, s)| *p * *s).collect();
        let delta = self.initial_delta(&start)?;
        let mut counted = Counted::new(problem);
        let mut simplex = Simplex::new(&start, &scales);
        let mut iteration = 0;

        let converged = simplex.run(self, &delta, &mut counted, &mut iteration, observer)?;
        let (best, best_value) = (simplex.best().to_vec(), simplex.best_value());

        let stop_reason = match converged {
            Some(true) => StopReason::SimplexTolerance,
            Some(false) => StopReason::IterationLimit,
            None => StopReason::ObserverStopped,
        };
        Ok(MinimizerReport {
            parameters: best.iter().zip(&scales).map(|(x, s)| *x / *s).collect(),
            value: best_value,
            iterations: iteration,
            evaluations: counted.evaluations,
            step: simplex.size(),
            stop_reason,
        })
    }
}
