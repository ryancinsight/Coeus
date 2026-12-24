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

## Documentation

API docs: <https://docs.rs/coeus-optim>

## License

Licensed under either of [Apache License, Version 2.0](../../LICENSE-APACHE) or
[MIT license](../../LICENSE-MIT) at your option.
