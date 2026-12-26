# coeus-optim

Optimization algorithms for [Coeus](../../README.md).

Optimizers implement a common `Optimizer` trait and update
[`coeus-autograd`](../coeus-autograd/README.md) parameters through fused
`BackendOps` kernels, so the step runs on whichever backend holds the tensors.

## What is here

- **Optimizers** — SGD, Adam, AdamW, RMSProp, AdaGrad.
- **Gradient clipping** — `clip_grad_norm`.
- **Learning-rate schedulers** — `StepDecay`, `CosineAnneal`, `LinearWarmup`,
  `WarmupCosine`.
- **`least_squares`** — Levenberg–Marquardt for residual/Jacobian problems.
- **`lbfgs`** — limited-memory BFGS for smooth value-and-gradient problems.
- **`minimize`** — named optimizers over a parameter vector, mirroring ITK v4's
  `Optimizersv4` behind one `Minimizer` surface with shared reports, stop
  reasons, per-parameter scales and per-iteration observers:
  `RegularStepGradientDescent`, `GradientDescentLineSearch`, `Powell`,
  `OnePlusOneEvolutionary`, `Amoeba` (Nelder–Mead) and elastix's
  `AdaptiveStochasticGradientDescent` with its parameter estimation.

The solvers share one problem contract in `objective`: `Objective` for the
value alone, `SmoothObjective` for the value with its gradient.

## Dense nonlinear least squares

`levenberg_marquardt` and `batched_levenberg_marquardt` use the same
scaled, augmented QR solve. Each batch member starts with its own damping
state and shares scratch storage with the next fit. The two-column path
orthogonalizes directly when the columns are well separated. Other cases
use Leto's Householder QR. The factorization owns temporary storage.

The solver accepts a trial when its actual reduction exceeds `1e-4` times
the positive predicted reduction. Rejected trials consume the iteration
budget and reuse the last accepted Jacobian. The damping settings now cap
the growth and reduction factors. The default maximum decrease is three.
The step criterion measures the step and current parameters in the same
scaled coordinates. Cost convergence requires both reductions to be small.
The reported gradient is evaluated at the returned parameters.

To run the NIST StRD Meyer and Misra1a regressions and allocation budgets,
use `cargo test --locked -p coeus-optim --test least_squares`. To compare
timings on the same machine, run the same harness on both revisions with
`cargo test --locked --release -p coeus-optim --test least_squares profile_fits -- --ignored --nocapture`.
The byte counts measure cumulative requests on the calling thread.

## Documentation

API docs: <https://docs.rs/coeus-optim>

## License

Licensed under either of [Apache License, Version 2.0](../../LICENSE-APACHE) or
[MIT license](../../LICENSE-MIT) at your option.
