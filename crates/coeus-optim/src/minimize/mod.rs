//! Named single-valued optimizers over a parameter vector.
//!
//! The family mirrors ITK v4's `Optimizersv4` set, so an image-registration
//! method can compose, swap and observe its optimizer the way ITK's
//! `ImageRegistrationMethodv4` does. Every member shares one surface:
//!
//! - the problem is an [`Objective`](crate::Objective) (derivative-free
//!   members) or a [`SmoothObjective`](crate::SmoothObjective) (gradient
//!   members);
//! - each optimizer's configuration type implements [`Minimizer`], validates
//!   itself into a [`ConfigError`], and takes optional per-parameter scales
//!   with ITK v4 semantics;
//! - every run returns one [`MinimizerReport`] with one [`StopReason`]
//!   vocabulary, and reports each iteration to an [`Observer`] that may stop
//!   it, as ITK's `IterationEvent` observers do.
//!
//! A trial point where the objective reports
//! [`ObjectiveError::Domain`](crate::ObjectiveError::Domain), or returns
//! `+∞`, ranks worse than every defined point, so a caller fences off an
//! infeasible region (a bounded rigid search, a transform outside the image)
//! without the optimizer knowing about bounds.

mod adaptive;
mod amoeba;
mod coefficients;
mod estimation;
mod evaluate;
mod evolutionary;
mod line;
mod line_search_descent;
mod normal;
mod observer;
mod powell;
mod regular_step;
mod report;
mod simplex;
mod window;

#[cfg(test)]
mod tests;

pub use adaptive::AdaptiveStochasticGradientDescent;
pub use amoeba::Amoeba;
pub use coefficients::{Coefficients, SimplexRule};
pub use estimation::{sample_gradient_statistics, GradientStatistics, JacobianTerms};
pub use evolutionary::OnePlusOneEvolutionary;
pub use line_search_descent::GradientDescentLineSearch;
pub use observer::{IterationEvent, Minimizer, NoObserver, Observer};
pub use powell::Powell;
pub use regular_step::{RegularStepGradientDescent, ReversalProduct};
pub use report::{ConfigError, MinimizerError, MinimizerReport, StopReason};
