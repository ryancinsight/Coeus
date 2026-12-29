//! Modular CLI implementation for `coeus-llm loop-distill`, supporting:
//! - Weight-tied recurrent-depth (`prelude -> core × R -> coda`) distillation & GRPO RL
//! - Stability-focused Mixture-of-Heads (`--moh*`) and Sparse Mixture-of-Experts (`--moe*`)
//! - Quantized fused Metal evaluation & lockstep batched benchmarking (`--dtype q4|q8`,
//!   `--batch-size 1..=32`) via [`coeus_llm::LoopedQ4FusedMetalLm`].

mod args;
#[cfg(test)]
mod args_tests;
mod config;
mod eval;
mod grpo;
mod router_warmup;
mod run;
mod teacher;

pub(crate) use args::{parse_loop_distill_args, LOOP_DISTILL_USAGE};
pub(crate) use run::run_loop_distill_on;
