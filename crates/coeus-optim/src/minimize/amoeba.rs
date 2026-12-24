//! The Nelder–Mead downhill simplex.

use coeus_core::FloatElement;

use super::coefficients::{Coefficients, SimplexRule};
use super::evaluate::{non_negative, positive, prepare, Counted};
use super::normal::NormalVariates;
use super::observer::{Minimizer, Observer};
use super::report::{ConfigError, MinimizerError, MinimizerReport, StopReason};
use super::simplex::Simplex;
use crate::objective::{Objective, ObjectiveScalar};

/// Derivative-free minimization by the Nelder–Mead downhill simplex.
///
/// ITK `AmoebaOptimizerv4`'s contract (scaled search space, automatic initial
/// simplex, `vnl_amoeba`'s tolerances and evaluation budget, restarts) over
/// the step [`Self::rule`] selects: by default the standard iteration of
/// Lagarias et al. 1998, as MATLAB's `fminsearch` runs it, or
/// [`SimplexRule::Vnl`] for ITK's own `vnl_amoeba` step.
///
/// The search runs on `x̃ⱼ = pⱼ · scaleⱼ`. Vertex `j + 1` of the initial
/// simplex offsets `x̃ⱼ` by [`Self::initial_simplex_delta`]`[j]`, or by ITK's
/// automatic 5 % of `x̃ⱼ` (`0.00025` where `|x̃ⱼ| ≤ 0.00025`). As in
/// `vnl_amoeba`, a run stops once the simplex diameter (the largest scaled
/// infinity-norm gap between vertices adjacent in value order) is strictly
/// under the parameter tolerance and the value spread strictly under the
/// function tolerance, or before a step once its steps have spent
/// [`Self::max_evaluations`] evaluations (vnl's `maxiter`: the initial
/// simplex is not charged, and a step that crosses the budget finishes).
/// With [`Self::restarts`] it then restarts from the best vertex with ITK's
/// shrinking, randomly signed offsets until a restart moves neither the best
/// point nor its value by the tolerances or more, each restart's budget being
/// what remains of [`Self::max_evaluations`] after every evaluation so far
/// (ITK's `m_CurrentIteration`, which also charges one re-evaluation of each
/// run's result; that evaluation is charged here but not repeated).
/// Iterations count simplex steps; the observer sees the best vertex with
/// the simplex diameter as [`IterationEvent::step`](super::IterationEvent::step).
#[derive(Clone, Debug)]
pub struct Amoeba<T> {
    /// Initial simplex offsets in scaled units; `None` is ITK's automatic one.
    pub initial_simplex_delta: Option<Vec<T>>,
    /// Largest scaled distance from the best vertex at convergence.
    pub parameters_convergence_tolerance: T,
    /// Largest value spread across the simplex at convergence.
    pub function_convergence_tolerance: T,
    /// Function-evaluation budget, ITK `NumberOfIterations` (vnl `maxiter`),
    /// shared across restarts.
    pub max_evaluations: usize,
    /// The step's acceptance rule.
    pub rule: SimplexRule,
    /// Reflection, expansion, contraction and shrink coefficients.
    pub coefficients: Coefficients<T>,
    /// Restart from the best vertex after convergence, as ITK's
    /// `OptimizeWithRestarts`.
    pub restarts: bool,
    /// Seed of the restart offsets' random sign.
    pub seed: u64,
    /// Per-parameter scales multiplying the search coordinates.
    pub scales: Option<Vec<T>>,
}

impl<T: ObjectiveScalar> Default for Amoeba<T> {
    /// ITK's defaults: automatic simplex, parameter tolerance `10⁻⁸`, function
    /// tolerance `10⁻⁴`, 500 evaluations, no restarts; the standard
    /// coefficients with the Lagarias step; seed 1.
    fn default() -> Self {
        Self {
            initial_simplex_delta: None,
            parameters_convergence_tolerance: <T as FloatElement>::from_f64(1e-8),
            function_convergence_tolerance: <T as FloatElement>::from_f64(1e-4),
            max_evaluations: 500,
            rule: SimplexRule::Lagarias,
            coefficients: Coefficients::standard(),
            restarts: false,
            seed: 1,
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
        let mut delta = self.initial_delta(&start)?;
        let mut counted = Counted::new(problem);
        let mut simplex = Simplex::new(&start, &scales);
        let mut iteration = 0;

        let mut converged = simplex.run(
            self,
            &delta,
            (&mut counted, self.max_evaluations),
            &mut iteration,
            observer,
        )?;
        let (mut best, mut best_value) = (simplex.best().to_vec(), simplex.best_value());
        // ITK charges a re-evaluation of each run's result to the budget.
        let mut runs = 1;
        let spent = |counted: &Counted<'_, P>, runs: usize| counted.evaluations + runs;
        if self.restarts && converged == Some(true) {
            let mut signs = NormalVariates::new(self.seed);
            let mut halvings = 1_i32;
            while spent(&counted, runs) < self.max_evaluations {
                let factor = <T as FloatElement>::from_f64(signs.sign() / 2_f64.powi(halvings));
                for offset in &mut delta {
                    *offset *= factor;
                }
                let budget = self.max_evaluations - spent(&counted, runs);
                simplex = Simplex::new(&best, &scales);
                converged = simplex.run(
                    self,
                    &delta,
                    (&mut counted, budget),
                    &mut iteration,
                    observer,
                )?;
                runs += 1;
                let stayed = simplex.best().iter().zip(&best).all(|(now, then)| {
                    (*now - *then).abs_val() < self.parameters_convergence_tolerance
                });
                let settled = (simplex.best_value() - best_value).abs_val()
                    < self.function_convergence_tolerance;
                if simplex.best_value() < best_value {
                    best.copy_from_slice(simplex.best());
                    best_value = simplex.best_value();
                }
                if converged != Some(true) || (stayed && settled) {
                    break;
                }
                halvings += 1;
            }
        }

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
