//! First-order optimizers and dense second-order solvers for the Coeus stack.
//!
//! # Optimizer trait
//! [`Optimizer<T, B>`](traits::Optimizer) requires `step`, `zero_grad`, `set_lr`,
//! and `clip_grad_norm`. Concrete optimizers own named [`coeus_autograd::Parameter`]s
//! (constructed from a module's named inventory) and update their variables in place
//! on `step()` via fused [`BackendOps`](coeus_ops::BackendOps) kernel calls;
//! gradient buffers are `Arc`-shared with the autograd graph, so `backward()`
//! populates exactly the gradients the optimizer reads.
//!
//! # Implementations
//! - [`SGD`] — stochastic gradient descent with momentum.
//! - [`Adam`] — adaptive moment estimation (β₁, β₂, ε).
//! - [`AdamW`] — Adam with decoupled weight decay.
//! - [`RMSProp`] — root mean square propagation.
//! - [`AdaGrad`] — adaptive gradient accumulator.
//!
//! # Dense solvers
//! - [`least_squares`] — Levenberg-Marquardt for residual/Jacobian problems.
//! - [`mod@lbfgs`] — limited-memory BFGS for smooth value-and-gradient problems
//!   ([`SmoothObjective`]), with a Wolfe line search; entry point [`lbfgs()`].
//!
//! - [`minimize`] — the named optimizer family mirroring ITK v4's
//!   `Optimizersv4`, behind one [`Minimizer`](minimize::Minimizer) surface
//!   with shared reports, stop reasons and per-iteration observers.
//!
//! The objective-driven solvers share one problem contract in [`objective`]:
//! [`Objective`] for the value alone and [`SmoothObjective`] for the value
//! with its gradient.
//!
//! # Utilities
//! - [`clip_grad_norm`] — global gradient norm clipping.
//! - [`scheduler`] — [`LrScheduler`] implementations: [`StepDecay`], [`CosineAnneal`], [`LinearWarmup`], [`WarmupCosine`].

#![deny(missing_docs)]

mod adagrad;
mod adam;
mod adamw;
/// Gradient-clipping utilities.
pub mod clip;
mod dense;
pub mod lbfgs;
pub mod least_squares;
pub mod minimize;
pub mod objective;
mod rmsprop;
/// Learning-rate schedulers and schedule strategies.
pub mod scheduler;
mod sgd;
/// The [`Optimizer`] trait and its method contract.
pub mod traits;

pub use adagrad::AdaGrad;
pub use adam::Adam;
pub use adamw::{AdamW, AdamWParamGroup};
pub use clip::clip_grad_norm;
pub use lbfgs::{lbfgs, LbfgsConfig, LbfgsError, LbfgsReport, LbfgsTermination};
pub use least_squares::{
    batched_levenberg_marquardt, levenberg_marquardt, levenberg_marquardt_bounded, ActiveBound,
    BatchedLeastSquaresProblem, BatchedSolverError, LeastSquaresProblem, LeastSquaresReport,
    LeastSquaresScalar, LevenbergMarquardtConfig, ParameterBounds, ProblemError, SolverError,
    Termination,
};
pub use objective::{Objective, ObjectiveError, ObjectiveScalar, SmoothObjective};
pub use rmsprop::RMSProp;
pub use scheduler::{
    CosineAnneal, LinearWarmup, LrScheduler, SchedulerStrategy, StepDecay, WarmupCosine,
};
pub use sgd::SGD;
pub use traits::Optimizer;
