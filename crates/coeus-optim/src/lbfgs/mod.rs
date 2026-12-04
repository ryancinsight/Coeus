//! Limited-memory BFGS for small dense smooth problems.
//!
//! The optimizers elsewhere in this crate step on gradients accumulated into
//! parameters, which is the shape network training takes. Fitting a model or
//! minimizing a smooth objective with re-evaluation at trial points is a
//! different problem: the solver builds its own curvature history from
//! successive gradients and decides step acceptance by re-evaluating the
//! objective, rather than consuming a gradient someone else accumulated.
//!
//! This module owns that shape. Define a [`SmoothObjective`] and solve it
//! with [`lbfgs`].

mod config;
mod problem;
mod search;
mod solver;
mod vector;

#[cfg(test)]
mod tests;

pub use config::{LbfgsConfig, LbfgsReport, LbfgsTermination};
pub use problem::{ObjectiveError, SmoothObjective};
pub use solver::{lbfgs, LbfgsError, LbfgsScalar};
