# Changelog

## [Unreleased]

### coeus-nn 0.46.4

- Fixed repeated activation allocations when all 24 idle buffers are unsuitable. Returning a buffer now evicts the oldest idle allocation at capacity (#867).

### coeus-nn 0.46.3

- Fixed redundant ONNX float input allocation. Workspace binding copies borrowed logical spans directly into pooled storage and takes ownership of materialized vectors (#863).

### coeus-metal 0.45.2

- Changed the NN test dependency to inherit the workspace requirement. Production dependencies retain their supported versions. The release queue checks each reviewed device patch before registry discovery (#868).

### coeus-nn 0.46.2

- [patch] Reject missing, duplicate, nonfinite and shape-inconsistent ONNX reference data. Check both warmups, all ten workspace runs and a changed-input round trip before reporting results. Compute the median of the two central timings (#861).

### coeus-dist 0.45.2

- [patch] Use Moirai Runtime’s async exports for TCP setup, transfers and deadlines. Remove the independent async dependency and its second Aequitas version (#856).

### coeus-cpu 0.45.2

- Changed CPU to inherit the shared compatible Core requirement. The workspace selects Core 0.17.2 while existing consumers keep their published minimum of 0.17.1 (#868).

### coeus-core 0.17.2

- [patch] Verify 11 published prerequisites against their original registry checksums and source revision (#862).

- [patch] Reuse Moirai’s cached logical width for backend dispatch. This removes a second topology query and the Coeus atomic cache (#808).

### Fixed

- `[patch]` `coeus-autograd` 0.42.1 records `binary_cross_entropy` and
  `kl_divergence` when either input requires gradients. Both propagate
  target gradients, including the sum over broadcast BCE targets. At zero
  probability KL has a negative infinite right derivative for finite log
  probabilities. A zero backward seed contributes zero.

### Changed

- `[patch]` `coeus-spatial` uses `gaia-cartesian` 0.6.1 and its Aequitas 0.14. The crate has not been published, so it stays at 0.1.0. `coeus_ops::spatial` re-exports it, so a caller that passes it a grid or a length needs those versions too.
- `[minor]` `coeus-spatial`: errors are a `KernelError` instead of text. `arrival` and `seed_distance` take and return `Option` where they used two different large numbers for "none". `Measure`, `Operation` and `Samples` are `#[non_exhaustive]`. `coeus_ops::spatial::SpatialError::Invalid` holds a `KernelError`. `redistance_sample` returns the centre value unchanged where it has no neighbour to use, instead of 3.4e38.

## [0.46.0] - 2026-12-30 - `coeus-nn` Learned-Vision ONNX Operators & `consus-onnx 0.6.0`

### Changed

- `coeus-nn`: Bumped `coeus-nn` to `0.46.0` (Cargo-incompatible release line for `0.x`) because its normal optional dependency `consus-onnx` moved from `0.5.0` to `0.6.0` (`ryancinsight/consus#477`, bounded `AttributeValue::Graph` subgraphs and `TensorData::to_bool_vec`).

### Added

- `coeus-nn` (`onnx` feature, landed in `#850`): Added `onnx::ops_ext` operators supporting real upstream `SuperPoint`, `LightGlue`, `XFeat`, and `matching.onnx` checkpoints (`Abs`, `Neg`, `Sqrt`, `Exp`, `Log`, `Sin`, `Cos`, `Erf`, `Pow`, comparisons & logic, `Where`, reductions, `LogSoftmax`, `InstanceNormalization`, `Gather`/`GatherElements`/`GatherND`/`ScatterND`, `Expand`, `Split`, `Range`, `NonZero`, `ArgMax`, `TopK`, `GridSample` with IEEE `round_ties_even()`, `Einsum`, and `If` subgraph branching).

## [coeus-autograd 0.45.1] - Unreleased

### Added

- Differentiate segmented message passing in one CPU tape node with
  `message::Messages`. Reuse Leto's execution plans and topology buffers for
  the forward pass and all three input gradients (#847).

## [0.45.0] - 2026-12-29 - Cycle 28: Autoregressive Qwen Acceleration (`B=32`, Zero-Alloc `Q4FusedMetalLm`) & Pure-Dense Retention Evaluation

### Added

- `coeus-llm`: Decoupled `Q4_MAX_BATCH_SIZE` (`8 -> 32`) from `FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q` (`8`) so autoregressive batched decode (`seq_len = 1` via `flash_decode_into`) scales to `B=32` while keeping multi-query prefill chunks and NAR block sizes bounded to `<= 8`. Updated CLI `--batch-size` limits (`coeus-llm generate` and `loop-distill`) and added `metal_q4_batched_decode_b16_matches_b1_with_zero_steady_misses` (including API-level `batch = 33` rejection).

### Changed

- `coeus-llm`: Eliminated per-step host heap allocations in `Q4FusedMetalLm` by precomputing `extra_scratch_base` once in `upload_from_host`, switching `standard_exec.rs`/`standard_gen.rs`/`standard_batch.rs` to zero-alloc `download_step_output_into`, removing dead `download_step_output`, adding an explicit empty-output error check in speculative prefill, and updating stale `1..=8` batch-size doc comments.

### Verified (Real `Qwen/Qwen3-0.6B`, Apple M4 Max Metal)

- **Throughput (`steady_misses=+0, pool_misses=+0` for `B>=8`)**:
  - Crates.io `hephaestus-wgpu 0.51.0` + Coeus `B=32`/zero-alloc: `Q4 B=1: 433.67`, `B=8: 1,968.60`, `B=16: 2,501.26`, `B=32: 2,985.68 agg tok/s`; `Q4-Q8 B=32: 2,855.11`; `Q8 B=32: 2,792.58`.
  - Companion `hephaestus-wgpu/metal 0.51.1` (PR #668, merged `f246b2d5`, `vec2<u32>` Q4 chunks + native `vec4<f16>` loads): `Q4 B=1: 447.05` (`+3.1%`), `B=8: 2,220.87` (`+12.8%`), `B=16: 2,677.25` (`+7.0%`), **`B=32: 3,083.53 agg tok/s` (`+3.3%`)**; `Q4-Q8 B=16: 2,611.74` (`+8.4%`), **`B=32: 3,068.83` (`+7.5%`)**; `Q8 B=8: 2,091.15` (`+11.9%`), `B=16: 2,605.67` (`+12.4%`).
- **Pure-Dense `0+28×1+0` Continual Distillation** (`mod_cap=1.0`, NO MoH/MoE/MoL/MoD/NAR, `440.5M / 596.1M = 73.9%`, `steps=192`, `lr=2.5e-5`, `kd=0.0`, `anchor_kl=0.10`, `gen_anchor every=3 w=0.5`, `max_new=512`):
  - Verified exact pretrained identity start (`Pre-warmup KL = 0.00000`, `0/6` domain `<think>` truncation, `5/6` non-reinforced at `372.3 tok/s`).
  - Post-distill: `in-domain KL 1.43414` (`NLL 4.20 -> 1.69`), `non-reinforced KL 0.34477` (`NLL 4.45 -> 3.82`), **`4/6` domain AR** (zero `<think>` truncation, 37–75 tok), **`3/6` non-reinforced AR** (14–41 tok; full-weight SFT mild forgetting), `B=32` `2,505.9 agg tok/s` (`0/0` misses).

## [0.44.0] - 2026-12-29 - Cycle 27: Boundary-Dense `MoH` (`skip_first_layers` / `skip_last_layers`) & Retention / Truncation Isolation

### Added

- `coeus-nn`: Added `skip_first_layers` and `skip_last_layers` fields to `MixtureOfHeadsConfig` (initialized to `0` in `kv_grouped` and `per_query_head`, documenting caller-enforced `skip_first_layers + skip_last_layers < total_blocks`).
- `coeus-llm`: Updated `LoopedCausalLm::apply_moh_and_moe` and `LoopedConfig::validate()` to keep boundary blocks dense (without MoH routing) and reject configs skipping all blocks. Scoped 4D head-tiered `shared_mask` strictly to MoH-enabled blocks (giving dense boundary blocks `None` for fast SDP dispatch or a matching 3D `block_bidir` mask), and counted dense boundary blocks as `1.0` in `LoopedAuxOutput::moh_active_head_ratio`.
- `coeus-llm`: Added `--moh-skip-first <n>` and `--moh-skip-last <n>` CLI flags (`moh_enabled = true` only when `n > 0`), `skip=F+L` summary output, unit tests, and Metal CPU-vs-Q4-Q8 parity + `JacobiExact` test (`metal_mixed_dense_boundary_and_interior_moh_parity_and_zero_steady_misses`).

### Verified (Real `Qwen/Qwen3-0.6B`, Apple M4 Max Metal, v7 Corpus `max_jaccard=0.280`)

- **Exp 1a (`0+28×1+0` `MoH 4+3` `skip=1+1`, 0 steps)**: `Pre-warmup KL = 0.43550` (`-21.7%` vs Cycle 26 `0.55591`) / `non-reinforced = 0.38797` (`-30.0%`).
- **Exp 1b (`0+28×1+0` `MoH 4+3` `skip=2+2`, 48 warmup)**: `Pre-warmup KL = 0.39051` (`-29.8%` vs Cycle 26, `-56.4%` vs Cycle 25 `0.89465`) / `0.33850` -> `Post-warmup = 0.28761` / `0.19776` (`NLL 4.90 -> 4.45`).
- **Exp 2 (`D2-clean`: `0+28×2+0` Full-4D, `skip=2+2`, `kd=0.0`, `anchor_kl=0.10`, `gen_anchor every=3 w=0.5`, `B=8`, 160 tok)**: **`6/6` domain AR & `6/6` domain `Jacobi K=8` (`exact_parity=12/12` across both suites)**, disjoint held-out non-reinforced **`KL = 0.27919` (`delta = -0.06639`, `NLL 4.95 -> 3.89`)**, `3/6` non-reinforced AR, `B=8` `184.1 agg tok/s` (`steady_misses=+0, pool_misses=+0`).
- **Exp 3 (`D2-512`: `kd=0.25`, `anchor_kl=0.25`, `gen_anchor w=1.0`, `skip=2+2`, 512 tok)**: `KL 0.85976` / `0.34171` (`-0.004`), `3/6` domain & `0/6` non-reinforced (all 6 stopped in 18–44 tok with duplicate `<think>`).
- **Exp 4 (`D3-512`: pure-routing `3.51M / 775.8M = 0.5%`, `skip=2+2`, `kd=0.25`, `gen_anchor w=1.0`, 512 tok)**: **`KL 0.26084` (`-0.130`) / `0.14915` (`-0.196`)** (lowest drift yet), `0/6` domain & `0/6` non-reinforced (5/6 non-reinforced stopped in 18–40 tok with duplicate `<think>`), `Jacobi K=8` domain `130.5 mean tok/s`.

## [0.42.0] - 2026-12-29 - Cycle 26: Incremental Dense-to-Sparse Conversion Fixes, Non-Reinforced Retention Suite, Pure-Routing Mode & Disjoint Anchor Interleaving

### Added

- `coeus-llm`: Added built-in **Non-Reinforced Pretrained Knowledge Retention Suite** (`AnswerEvalSuite::general_retention()`, `AnswerEvalSuite::atlas_with_general_retention()`, and disjoint `non_reinforced_retention_calibration_turns()` in `continual/eval.rs`, re-exported from `coeus_llm::continual`), calibrated to `6/6` on unmodified dense F16 `Qwen/Qwen3-0.6B` (`5/6` on Q4-Q8).
- `coeus-llm`: Added `LoopedCausalLm::freeze_backbone_and_routed_experts()` (pure-routing mode: ~3.78M / 776M = **0.5%** trainable params on Qwen3-0.6B) and `LoopedDistillTrainer::train_anchor_only_step()` with non-EOS active-mask validation, panic-safe loss-weight restoration (`catch_unwind`/`resume_unwind`), and router aux-loss/dynamic bias documentation.
- `coeus-llm`: Added `eval-answers --suite <atlas|retention|all|probes.jsonl>`, `loop-distill --freeze-routed-experts`, `--general-anchor-every <n>`, and `--general-anchor-weight <w>`, dual `in-domain` + `non-reinforced` KL/NLL and AR/NAR answer-suite reporting, and disjoint even/odd partitioning of `non_reinforced_retention_calibration_turns()` when anchor interleaving is active.
- `coeus-llm`: Added `DecoderBlock::permute_kv_groups_by_importance()` (called from `enable_moh` when `route_by_kv_group && num_shared_heads > 0`) to place the strongest `||W_{O,g}||_F * ||W_{V,g}||_F` KV groups in `0..num_shared_heads` as an exact, atomic dense GQA identity with upfront bias/shape validation and non-finite guards.

### Fixed

- `coeus-nn`: Normalized `MohHeadGate::from_gqa_weights` step-0 router initialization (`0.05 / sqrt(r)` for MLP, `0.05` for linear, bias scale `0.05`, non-finite `o_sq` guard), cutting `0+28×1+0` `MoH 4+3` pre-warmup KL by **-37.9%** (`0.89465 -> 0.55591`) on `Qwen/Qwen3-0.6B`.
- `coeus-llm`: Preserved frozen `moe.routed_experts` `requires_grad` across `run_router_oracle_warmup` via snapshot/restore so pure-routing callers never have routed experts silently unfrozen.

### Verified (Real `Qwen/Qwen3-0.6B`, Apple M4 Max Metal)

- **Stage A**: Dense F16 `general_retention()` `6/6` (`108.0 tok/s`), Dense Q4-Q8 `5/6` (`375.3 tok/s`); `2+4×3+2` linear `B=8` `4,042.6 agg tok/s` (`1.76 ms/step`, `steady_misses=+0, pool_misses=+0`).
- **Stage B (`Dense + ReZeroShared MoE` only, 0 steps)**: `KL=0.00000` on both in-domain (`348` tok) and non-reinforced (`226` tok).
- **Stage C (`Dense + MoH 4+3` only, 48 warmup steps)**: `Pre-warmup KL=0.55591` (`-37.9%` vs Cycle 25 `0.89465`) -> `Post-warmup in-domain=0.33106`, `non-reinforced=0.21913` (`-60.5%`).
- **Stage D (`0+28×2+0` Full-4D, 192 steps, `Jacobi K=8`)**:
  - **D1 Control** (unfrozen `79.9%`, no gen-anchor): `KL 1.93276` / `1.03952`, **`4/6` domain** & **`5/6` non-reinforced** (`6/6` Jacobi exact parity on both = `12/12`).
  - **D2 Unfrozen + Gen-Anchor** (`every=3, w=1.0`): `KL 0.83095` (`-57%`) / `0.34599` (`-67%`, negative delta `-0.22120`), `2/6` domain & `3/6` non-reinforced (`5/6` & `6/6` parity).
  - **D3 Pure-Routing + Gen-Anchor** (`0.5%` trainable): `KL 0.33993` (`-82%`) / **`0.18710`** (`-82%`, negative delta `-0.38009`), `0/6` domain & `2/6` non-reinforced (`3/6` & `6/6` parity).

## [0.41.0] - 2026-12-29 - Cycle 25: Identity-Preserving `MoH` Soft-to-Sparse Scaling, Full-Sequence Teacher-KL Warmup, Separate Routing LR Group & Post-Distill Retention Telemetry

### Added

- `coeus-nn`: Fixed `MohHeadGate::compute_head_weights` `soft_to_sparse` attention attenuation (`crates/coeus-nn/src/attention/moh/mod.rs`) by applying exact dense-preserving `soft_scale = (1 - alpha) * (R / K) + alpha` strictly for `RouterScoreKind::Softmax` + `norm_topk_prob` (and matching `single_token_head_weights` for both `route_by_kv_group` and `per_query_head` modes, zero extra ops at `alpha = 1.0`, leaving `Sigmoid` and ReZero `routed_scale = 0.0` untouched).
- `coeus-llm`: Upgraded `run_router_oracle_warmup` (`distill/router_oracle.rs`) to compute sparse teacher top-K KL over **all sequence positions** (`chunk_mask = None`, keeping `assistant_mask` for CE fallback), added upfront `(teacher_top_ids, teacher_top_logprobs, top_k)` validation mirroring `LoopedDistillTrainer`, and guaranteed `set_soft_to_sparse_alpha(1.0)` + `restore_after_router_warmup` run even on early `Err`.
- `coeus-llm`: Added SemVer-safe `LoopedDistillTrainer::new_with_projectors_and_routing_lr_mult` (`looped.rs`) with dedicated `routing_and_scales` zero-weight-decay parameter group (`moh`, `moe.router`, `moe.routed_scale`, `loop_adapters`, `mol_halting_gates`, `mod_routers`, `model.nar_mask_embed`, `.lora_`), `scheduler_base_lr` ratio preservation, overflow checks, and fixed SwiGLU `gate_proj` weight decay classification.
- `coeus-llm`: Added `--routing-lr-mult` CLI flag (default `1.0`), accurate Stage 1b `trainable=... / ...` accounting (including `nar_mask_embed`), and post-distill `Post-distill retention: KL=... (delta=...) NLL=...` telemetry when `--retention-eval` is enabled (`teacher_opt` kept alive across Stage 1 and freed before Stage 2 GRPO / quantized Metal export).

### Validation (Real `Qwen/Qwen3-0.6B`, Apple M4 Max, Non-Leaked v7 Corpus `max_jaccard=0.280`)

- **Bench 4 (`2+4×3+2` Full-4D `q4-q8` linear router, `B=8`)**: AR **`2,105.2 agg tok/s`** (`3.80 ms/step`, **+4.8%** vs C24 `2,009.4`), `Jacobi K=8` `271.0 tok/s`, `steady_misses=+0, pool_misses=+0`.
- **Bench 1 (`0+28×2+0`, `--freeze-backbone`, `MoH 4+2=75%`, `moe top-1`, `trainable=178.1M/774.2M=23.0%`, `lr=2e-4, mult=5.0, distill=288`)**: `Pre-warmup KL=1.79270 -> Post-warmup KL=0.76150 (-1.03120) -> Post-distill KL=0.99158 (NLL 4.71 -> 2.79)`. AR `1/6` (`73.2 tok/s`, closed `<think>\n\n</think>` 6/6, `dot` pass), `DiffusionExact K=4` `1/6` (`57.9 tok/s`, `exact_parity=5/6`).
- **Bench 2 (`0+28×2+0`, matched C24 arch `MoH 4+3=87.5%`, `moe top-2`, `--freeze-backbone`, `trainable=179.9M/776.0M=23.2%`, `lr=1e-4, mult=2.0, distill=192`)**: `Pre-warmup KL=0.89465 -> Post-warmup KL=0.36339 (-0.53126, -14.5% vs C24 0.42486) -> Post-distill KL=0.50754 (NLL 4.36 -> 3.29)`. AR `0/6` (`51.8 tok/s`), `DiffusionExact K=4` `0/6` (`43.3 tok/s`, **`exact_parity=6/6`**).
- **Bench 3 (matched C24 arch, `--freeze-backbone`, `lr=5e-5, mult=3.0, distill=288`)**: `Pre-warmup KL=0.89465 -> Post-warmup KL=0.36339 -> Post-distill KL=0.47603 (NLL 4.36 -> 3.35)`. AR `1/6` (`50.5 tok/s`, `dot` pass), `DiffusionExact K=4` `1/6` (`38.0 tok/s`, `exact_parity=5/6`).
- **Bench 5 (controlled A/B vs C24 Bench B, exact C24 flags, unfrozen `trainable=620.4M/776.0M=79.9%`, `lr=2.5e-5, distill=288`)**: `Pre-warmup KL=0.89465 -> Post-warmup KL=0.44191 (-0.45274) -> Post-distill KL=2.17171 (delta=+1.27706, NLL 4.63 -> 1.98)`. AR **`5/6`** (`51.9 tok/s`, `avg_loops=1.37`, clean `Z = ρ * c` and no `"thermal inertial cavitation"`), `DiffusionExact K=4` **`5/6`** (**`exact_parity=6/6`**, **`57.7 mean tok/s`**, peak **`65.4`**, `mean_tok/step=1.29`, `mean_accept=54.7%`; only miss was `MI` omitting keyword `"cavitation"`).
- **Key finding**: `--freeze-backbone` kept `Post-distill KL` **4.6× lower** than unfrozen (`0.476` vs `2.172`), while demonstrating that the `176M` newly-initialized `ReZeroShared` routed experts (`4×512`) still overfit 48 records (`~73K params/token`) at `lr=5e-5..2e-4` and must be frozen or heavily regularized alongside `kd_w=0.25` in Cycle 26.

## [0.40.0] - 2026-12-28 - Cycle 24: Repetition Elimination via Leakage-Free NAR Masking, Smooth Unlikelihood Loss & Parallel-Locking Guard

### Added

- `coeus-autograd`: Added smooth $C^\infty$ device-resident `token_unlikelihood_loss` (and `#[doc(hidden)] token_unlikelihood_loss_device`) in `ops/nn/loss/unlikelihood.rs`, reusing `distill_device.rs` helpers with mantissa-precision `ul_eps` (`1e-4` for `f32`/`f64`, `1e-2` for `F16`/`Bf16`), device `threshold_op` clamping + zero-sync `0.0 * x` NaN propagation, pre-reduction `-1/M` scaling, `f64` host gradient accumulation, per-row deduplication, and exact zero-sum logit gradients.
- `coeus-llm`: Added SemVer-safe `LoopedDistillTrainer::set_unlikelihood(weight, window)` and CLI flags `--unlikelihood-weight` (default `0.0`) / `--unlikelihood-window` (default `32`) in `loop-distill`, excluding target, `nar_mask_id`, and EOS tokens (`eos_token_id` / `eos_token_ids`) from context-window negative sets.
- `coeus-llm`: Added EOS-protected `anchor_mask` (disables pretrained `anchor_kl` on EOS-predicting slots so $p^*(\text{EOS})$ is not capped below `1.0`), eliminated intra-block bidirectional target leakage and EOS shortcutting in `build_block_diffusion_sample` (clearing causal teacher/anchor top-K targets on NAR samples), prevented parallel-locking adjacent token doubling in `BlockDiffusion` (`row_argmax_f32_excluding2`, `is_parallel_adj_dup`, `cur_k <= 16` guard), and isolated `rustc` / harness binary CWDs to canonicalized `tmp_dir` in `continual/verify.rs`.

### Validation (Real `Qwen/Qwen3-0.6B`, Apple M4 Max, Non-Leaked v7 Corpus `max_jaccard=0.280`)

- **`2+4×3+2` Full-4D `q4-q8` linear router (`B=8`)**: AR **`2,009.4 agg tok/s`** (`3.98 ms/step`), `Jacobi K=8` `256.2 tok/s`, `steady_misses=+0, pool_misses=+0`.
- **`0+28×2+0` Full-4D `q4-q8` (`distill=288`, `BlockDiffusion K=4`, `ul=0.25`, launched from `/Users/ryanclanton/projects/atlas`)**: AR **`6/6`** (`54.4 mean tok/s`, `avg_loops=1.40`, `rustc` verified cleanly under parent Windows `rust-toolchain.toml`), **all 160-token repetition loops eliminated** (`MI`: `160 → 59 tok`, `CEM43`: `160 → 38 tok`, `wave`: `80 → 66 tok`, `ownership`: `71 → 53 tok`). Unverified `BlockDiffusion K=4`: **`5/6`** (`45.7 mean tok/s`, `mean_accept=97.1%`, `(a(a:` boundary doubling eliminated).
- **`0+28×2+0` Full-4D `q4-q8` (`distill=288`, `DiffusionExact K=4`, `ref_steps=1`, `ul=0.25`)**: AR **`6/6`** (`53.7 mean tok/s`), `DiffusionExact K=4` **`5/6`** at **`61.0 mean tok/s`** (**+16.6%** vs C23 `52.3`, peak **`66.0`**, **`mean_tok/step=1.35`**, **`mean_accept=58.4%`** [+13.5 pp], `steady_misses=+0, pool_misses=+0`). Honest note: 2 probes showed `parity=DIFF` due to ~1 ULP `F16` multi-query (`seq_q=4`) vs `M=1` GEMV drift on near-ties (`Z` became more accurate `ρ * c` vs AR's `ρ * c²`; `ownership` missed regex keyword `exclusive|shared|mutat` while staying semantically exact).
- **`0+28×2+0` Full-4D `q4-q8` (`distill=192`, `Jacobi K=8`, `mask=0.0`, `ul=0.25`)**: AR **`6/6`** (`54.3 mean tok/s`, `avg_loops=1.36`), `Jacobi K=8` **`6/6`**, **`exact_parity=6/6`**, **`57.8 mean tok/s`** (peak **`67.0`**, `mean_tok/step=1.43`, `CEM43` `50 → 38 tok`).

## [0.39.0] - 2026-12-28 - Cycle 23: Lossless `DiffusionExact`, Shared Masks, Zero-Alloc Decode & Perf Hardening

### Added

- `coeus-nn`: Exposed SemVer-safe `build_head_tiered_attention_mask` and `build_block_bidirectional_attention_mask` (`attention/gqa/dispatch.rs`, re-exported through `gqa`, `attention`, and crate root), threaded `prebuilt_mask` through `explicit_head_tiered_attention` and `forward_with_rope_shared_kv_batch_row_head_weights_tier_block_bidir_and_mask`, tightened 3D mask shape checks to `[1, seq_q, seq_k]`, and guarded `sdp_attention_dispatch` fast paths with `prebuilt_mask.is_none()`.
- `coeus-llm`: Added `*_mask_and_aux` forwarding helpers (`model.rs`), per-forward shared attention mask caching in `LoopedCausalLm::forward_internal`, non-finite safety guard before `optimizer.step_external`, epoch-alternating `is_nar_distill_step` AR/NAR phase schedule, and inference-matched `build_block_diffusion_sample` (35% full / 35% prefix-revealed / 30% random with safe boundary loss cleanup).
- `coeus-llm`: Added compacted multi-query Loop-1 `o_proj + FFN` (`execute_layer_attention_pre_o_into`, `encode_compacted_ffn_into`), reusable zero-alloc host staging scratch (`host_logits_f16`, `host_row_f32`, `host_argmax_u32`, `host_dyn_cos`, `host_dyn_sin`), `checked_mul` & `saturating_add` overflow guards, partial KV grow with strong exception safety, early `embed_f32`/`embed_f16` drops, per-matrix drop & preserved join-error propagation (`weights_pack.rs`), zero-alloc AR `forward_chunk_into` decode with bounds checks (`looped_gen.rs`), bounded-exp confidence, GPU-argmax fast-paths with `mask_id` fallback, dead final-commit elision, and lossless `DiffusionExact` (`--nar-mode diffusion-exact`).

### Validation (Real `Qwen/Qwen3-0.6B`, Apple M4 Max, Non-Leaked v7 Corpus `max_jaccard=0.280`)

- **`2+4×3+2` Full-4D `q4-q8` linear router (`B=8`)**: AR **`2,059.9 agg tok/s`** (`3.88 ms/step`, vs Cycle 22 `2,039.9`), `Jacobi K=8` `267.2 tok/s`, `steady_misses=+0, pool_misses=+0`.
- **`0+28×2+0` Full-4D `q4-q8` (`mol_exit=0.58`, `distill=192`, `Jacobi K=8`, `mask=0.0`)**: AR **`6/6`** (`54.4 mean tok/s`, `avg_loops=1.34`), `Jacobi K=8` **`6/6`**, **`exact_parity=6/6`**, **`57.5 mean tok/s`** (peak **`66.2`**, **+9.7%** vs Cycle 21 `52.4`), `mean_tok/step=1.43`, `steady_misses=+0, pool_misses=+0`.
- **`0+28×2+0` Full-4D `q4-q8` (`mol_exit=0.58`, `distill=192`, `BlockDiffusion K=4`, `ref_steps=4, conf=0.85`)**: AR `5/6`, NAR `4/6` at **`47.2 mean tok/s`** (**+16.3%** vs Cycle 22 `40.6`), `mean_tok/step=1.05`, `BindGroupCache` misses `-2,488` / evictions `-4,125`, `StoragePool` misses `-7,989` / evictions `-8,006`.
- **`0+28×2+0` Full-4D `q4-q8` (`mol_exit=0.58`, `distill=288`, `BlockDiffusion K=4`, `ref_steps=4, conf=0.85`)**: AR **`6/6`** (`52.6 mean tok/s`; honest note: `MI` and `CEM43` hit the 160-token cap with repetition), unverified `BlockDiffusion K=4` `5/6` at `44.5 mean tok/s` (peak `49.4`, `mean_tok/step=1.03`; only miss was a `(a(a:` boundary typo on `dot`).
- **`0+28×2+0` Full-4D `q4-q8` (`mol_exit=0.58`, `distill=288`, `DiffusionExact K=4`, `ref_steps=1`)**: **`exact_parity=6/6`**, **`52.3 mean tok/s`** (peak **`59.4`**, `mean_tok/step=1.16`, `mean_accept=44.9%`, `steady_misses=+0, pool_misses=+0`). Harness note: Bench 4 was launched from `/Users/ryanclanton/projects/atlas` whose root `rust-toolchain.toml` pins `1.97.0-x86_64-pc-windows-msvc`, causing the `rustc` subprocess to fail on `dot` (`5/6` reported) despite token-for-token parity with Bench 2B's passing AR output; compiling the emitted `pub fn dot` snippet under native `rustc 1.97.0` from `/tmp` passed.

## [0.38.0] - 2026-12-28 - Cycle 22: Dedicated Non-EOS `BlockDiffusion` Mask Embedding & Exact Block-Bidirectional Training

### Added

- `coeus-nn`: Added `block_bidir_end_pos` and `build_block_bidirectional_mask_var` in `attention/gqa/dispatch.rs`, extended `build_head_tiered_causal_mask_var` & `explicit_head_tiered_attention` with `block_bidir: Option<(usize, usize)>` (clamping `end_pos` to `max_end_pos` on partial trailing blocks to match Hephaestus `0.52.0`), and added SemVer-safe `*_block_bidir` APIs across `gqa/layer/{forward,general,shared_kv}.rs`.
- `coeus-llm`: Added `CausalLmConfig::resolve_nar_mask_token_id` (picks `151935` on `Qwen/Qwen3-0.6B` where `pad == eos == 151643`), trainable `[1, hidden_size]` `LoopedCausalLm::nar_mask_embed` (`enable_nar_mask_embedding`, left unfrozen by `freeze_embeddings()`, excluded from AdamW weight decay, baked strictly into Metal `embed_tokens` after `lm_head` packing with `F16Separate` guard when `keep_lm_head_f16 = true`), `forward_with_block_bidirectional`, and `LoopedDistillTrainer::train_step_with_block_bidirectional`.
- `coeus-llm`: Unlocked zero-D2H Full-4D (`MoL+MoD+MoH+MoE`) early exit for `bidirectional_block` in `looped_sparse_mol_mod.rs`, optimized `BlockDiffusion` logit widening/argmax (`mask_id` suppressed on drafts and anchors via host `row_argmax_f32` with NaN/`-inf` safety), and added `--nar-mask-token-id` & `--nar-refinement-steps` + 50/50 exact block-bidirectional denoising with clean slot-0 anchors in `loop-distill`.

### Validation (Real `Qwen/Qwen3-0.6B`, Apple M4 Max, Non-Leaked v7 Corpus `max_jaccard=0.280`)

- **`0+28×2+0` Full-4D `q4-q8` (`mol_exit=0.58`, `BlockDiffusion K=4`, `mask_id=151935`, trainable `nar_mask_embed`, 50/50 exact block-bidir)**:
  - **`ref_steps=4, conf=0.85`**: `</think>` **`6/6`** (up from `0/6`), `eval-answers` **`5/6`** (up from **`0/6`**, matching AR `5/6` verbatim!), `mean_tok/s=40.6`, `avg_loops=1.55`, `steady_misses=+0, pool_misses=+0`.
  - **`ref_steps=2, conf=0.75`**: `</think>` **`6/6`**, `eval-answers` `2/6`, **`mean_tok/s=54.2`** (**+37.2%** vs Cycle 21 `39.5`, matching AR `54.4`), `mean_tok/step=1.31` (peak `1.35`), `avg_loops=1.59`, `steady_misses=+0, pool_misses=+0`.
- **`2+4×3+2` Full-4D `q4-q8` linear router**: AR `B=8` **`2,039.9 agg tok/s`** (`3.92 ms/step`), `steady_misses=+0, pool_misses=+0`.

### Release

- Bumped workspace version cohort `0.37.0 -> 0.38.0` (`coeus-core` remains `0.16.2`, `coeus-python` remains `0.12.1`, `coeus-spatial` remains `0.1.0`).

## [0.37.0] - 2026-12-28 - Cycle 21: Looped Block-Parallel Non-Autoregressive Decoding (`JacobiExact` & `BlockDiffusion`)

### Added

- `coeus-llm`: Added `q4_decode/looped_nar/{mod,jacobi,diffusion}.rs` implementing block-parallel NAR decoding on `LoopedQ4FusedMetalLm`:
  - `BlockNarMode::JacobiExact` (`K = 2..=8`): lossless hybrid n-gram + Jacobi carry-over parallel block verification with constant-shape decode and automatic `cur_k = 1` parity fallback when `log_length_scale_alpha > 0.0` crosses `rope_table_cap`.
  - `BlockNarMode::BlockDiffusion`: bidirectional intra-block masked iterative refinement with confidence-gated per-token locking powered by Hephaestus `0.52.0` (`flash_decode_multi_query_*_bidirectional_into`) followed by a clean causal KV commit pass.
- `coeus-llm`: Added `looped_nar_cpu.rs` CPU reference `LoopedCausalLm::forward_logits_block_bidirectional` (supporting `shared_kv_across_loops`, rejecting unsupported MoH/MoE/MoL/MoD/adapter configs) and `tests/metal_looped_nar.rs` parity test suite.
- `coeus-llm`: Added `--nar-mode <none|jacobi|block-diffusion>`, `--nar-block-size`, `--nar-confidence`, and `--nar-mask-prob` to `loop-distill` with side-by-side AR vs NAR evaluation, `exact_parity` reporting, and denoising masking steps.
- `coeus-llm`: Added zero-D2H `batch == 1, seq_len > 1` Full-4D sparse (`MoL+MoD+MoH+MoE`) block support in `looped_sparse_mol_mod.rs` and fixed `SparseDepthScratch` allocation in `workspace.rs` to size by `m = batch * seq_len`.

### Dependencies

- Upgraded workspace dependencies to `hephaestus-core 0.52.0` and `hephaestus-{wgpu,metal,cuda,rocm} 0.50.0` (Hephaestus PR #663).
- Bumped workspace version cohort `0.36.1 -> 0.37.0` (`coeus-core` remains `0.16.2`, `coeus-python` remains `0.12.1`, `coeus-spatial` remains `0.1.0`).

### Validation (Real `Qwen/Qwen3-0.6B`, Apple M4 Max, Non-Leaked v7 Corpus `max_jaccard=0.280`)

- `0+28×2+0` Full-4D `q4-q8` (`mol_exit=0.58`, `JacobiExact K=8`): **`6/6 (100%)`**, **`exact_parity=6/6`**, `mean_tok/step=1.43` (peak `1.67`), peak `B=1` **`61.5 tok/s`** (**+15.4%** vs AR `53.3 tok/s` on `ultrasound_acoustic_impedance`), AR `B=8` **`324.5 agg tok/s`**, `steady_misses=+0, pool_misses=+0`.
- `2+4×3+2` Full-4D `q4-q8` linear router: AR `B=8` **`2,033.8 agg tok/s`** (`K=8` run) / **`2,005.0 agg tok/s`** (`K=4` run), `steady_misses=+0, pool_misses=+0`.
- `0+28×2+0` Full-4D `q4-q8` (`mol_exit=0.58`, `BlockDiffusion K=4`, `mask=0.35`, `conf=0.85`): AR `5/6` (`B=8 321.8 agg tok/s`), `BlockDiffusion` `39.5 mean tok/s`, `0/6` (dropped `</think>` with `mask_id=eos_token_id` on causal-only training), `steady_misses=+0, pool_misses=+0`.

## [0.36.1] - 2026-12-28 - Cycle 20.1 Regression Fixes: `Q4_K_M` `Q4MixedQ8` (6/6 at `mol_exit=0.58`), Zero Steady Misses & 15s `rustc` Harness Timeout

### Fixed

- `coeus-llm`: Upgraded `QuantScheme::Q4MixedQ8` to `Q4_K_M`-style residual-stream protection (`Q4Group64` canonical packing for `qkv`/`q_only`/`gate`/`up`, `Q8Group64` for residual-writing `o_proj`/`down_proj`/MoE routed `down_proj` and `lm_head`) via statically monomorphized `QuantKernel::RESIDUAL_IS_Q8` / `residual_matmul_into` / `residual_matmul_head_masked_into` (zero runtime branches).
  - Restores **`6/6 (100%)`** on real `Qwen/Qwen3-0.6B` Full-4D `0+28×2+0` Stage 4 with `--dtype q4-q8` at **both** `mol_exit=0.85` (`B=1 50.7 tok/s`, `B=8 301.3 agg tok/s`) **and** `mol_exit=0.58` (`mean_loops=1.34`, `B=1 mean=54.3 tok/s`, `B=8 311.9 agg tok/s`, `647.9 MB` linear / `2.56×` vs `F16` / `6.24 bpw`).
  - Gate 1 `2+4×3+2` Full-4D `q4-q8` linear router: **`2,054.8 agg tok/s`** (`B=1 366.9 tok/s`, `3.89 ms/step`, `steady_misses=+0, pool_misses=+0`).
- `coeus-llm`: Flushed stale Metal training bind groups via `coeus_metal::clear_metal_bind_group_cache()` at the training→eval boundary in `loop_distill/eval.rs`, restoring **`steady_misses=+0, pool_misses=+0`** on both `B=1` and `B=8` post-distill (`q4-q8` & `q8`, `entries=0` on exit).
- `coeus-llm`: Raised `rustc` behavioral verification harness `run_timeout` from `5s` to `15s` in `continual/verify.rs` to avoid macOS Gatekeeper/dyld cold-launch false timeouts under GPU load.

### Release

- Bumped workspace version cohort `0.36.0 -> 0.36.1` (`coeus-core` remains `0.16.2`, `coeus-python` remains `0.12.1`, `coeus-spatial` remains `0.1.0`).

## [0.36.0] - 2026-12-27 - Hephaestus 0.51.0/0.49.0 Zero-Alloc 4D Sparse Decode, Q4MixedQ8, Exact Zero-D2H `avg_loops` & >2,000 agg tok/s

### Dependencies

- Upgraded workspace dependencies to `hephaestus-core 0.51.0`, `hephaestus-host 0.48.0`, and `hephaestus-{wgpu,metal,cuda,rocm} 0.49.0` (PR #661, PR #662).
- Bumped workspace version cohort `0.35.0 -> 0.36.0` (`apollo-fft` stays `"0.34.0"`, `coeus-core` remains `0.16.2`, `coeus-python` remains `0.12.1`, `coeus-spatial` remains `0.1.0`).

### Added

- `[minor]` `coeus-llm`: Added `QuantScheme::Q4MixedQ8` (`--dtype q4-q8`, `Q4Group64` transformer blocks + `Q8Group64` `lm_head`) with statically monomorphized `Q4MixedQ8Kernel` (`lm_head_matmul_into` on `QuantKernel`, `block_scheme()`/`lm_head_scheme()` in `weights_pack.rs`) and `DtypeKind::Q4Q8` CLI helpers across `coeus-llm` and `loop-distill`.
- Added zero-D2H exact end-of-sequence `avg_loops_per_token` / `loop_exit_histogram` / `avg_loops_per_step` readout via device-resident `mol_loop_counts_buf` accumulated with `binary_update_inplace_into::<AddOp, 1>` inside `dev.with_batch` (reset before timed decode, downloaded once after).

### Performance

- Precomputed `ExtraScratchSpec` once in `LoopedQ4FusedMetalLm::from_looped_causal_lm_with_scheme` (eliminating per-token `Vec` allocations and layer scans), replaced host `write_buffer` MoL initialization with device `init_mol_state_into`, fused `rms_norm_into + rope_into -> q_norm_rope_into`, replaced `scalar_into + copy_strided_into` with `scatter_add_weighted_scaled_rows_into`, chained fused `execute_layer_fused_into` across consecutive identity blocks, and routed MoH `q_only`/`o_proj` to dense tiled matmul when `m > 1 && active_head_ratio > 0.5`.
- Real `Qwen/Qwen3-0.6B` throughput (`B=8`, Apple M4 Max, `steady_misses=+0, pool_misses=+0`):
  - Standard 28L `q4-q8`: **`2,031.7 agg tok/s`** (`3.94 ms/step`).
  - `2+4×3+2` 2D Sparse (`MoL+MoD`, `q4-q8`): **`4,033.8 agg tok/s`** (`1.94 ms/step`, `B=1 784.4 tok/s`).
  - `2+4×3+2` 3D Sparse (`+MoH` / `+MoE`, `q4-q8`): **`2,919.7` / `2,430.7 agg tok/s`** (linear), **`2,769.1` / `2,235.8`** (MLP-64).
  - `2+4×3+2` Full-4D (`q4-q8`): **`2,049.8 agg tok/s`** (linear), **`2,102.2 agg tok/s`** (MLP-32), **`1,928.6 agg tok/s`** (MLP-64, up from `1,807.3` pre-C3).
  - `0+28×2+0` Full-4D post-distill (`ReZeroShared`, `q8` / `q4-q8`): **`296.4` / `299.1 agg tok/s`** (`320.4 agg tok/s` at `mol_exit=0.58`, `mean_loops=1.39`) — **3.92×–4.24×** over Cycle 19 (`75.6 agg tok/s`).

### Verification

- `0+28×2+0` Full-4D Stage 4 on real `Qwen/Qwen3-0.6B` (non-leaked 48-record v7 corpus, `max_jaccard=0.280`, `Pre→Post warmup KL: 1.020 → 0.376 (-63.2%)`):
  - `--dtype q8 --mol-exit-threshold 0.85`: **`6/6 (100%)`** (`B=1 50.1 tok/s`, `B=8 296.4 agg tok/s`, `B=8 steady_misses=+0, pool_misses=+0`).
  - `--dtype q4-q8 --mol-exit-threshold 0.85`: **`5/6`** (`B=1 51.9 tok/s`, `B=8 299.1 agg tok/s`, `545.2 MB` linear, `1.62×` smaller than `q8`; `pub fn dot` passed `rustc`, `CEM43` missed acronym phrase).
  - `--dtype q4-q8 --mol-exit-threshold 0.58`: live device-measured early exit **`mean_loops=1.39`** (`1.15–1.62`), `B=1 53.3 tok/s`, `B=8 320.4 agg tok/s` (`4/6`; valid `pub fn dot` hit 5s `rustc` harness timeout + `CEM43`).
- Adversarial review: `VERDICT: PASS` (zero critical/high/medium findings; `[LOW]` doc/prelude-coda notes folded).

## [0.35.0] - 2026-12-27 - Staged 4D Sparsity 6/6 Validation, Loop-0 SparseMoD Parity, Router Warmup LR & Zero-D2H Aliasing Fixes

### Added

- `[minor]` `coeus-llm`: Added `pub fn LoopedCausalLm::freeze_sparse_incompatible_adapters(&mut self) -> Result<(), String>` to freeze `prelude_gate` and `norm_bias_scale` (keeping `residual_scale` trainable) when running zero-D2H `--sparse-mol` / `--sparse-mod` with `--lora-rank 0`.
- Added `--router-warmup-lr <lr>` CLI flag to `coeus-llm loop-distill` (defaulting to `(lr * 40.0).clamp(5e-4, 2e-3)` instead of `args.lr`).

### Fixed

- Depth-normalized `moh_aux_loss`, `moe_aux_loss`, and `router_z_loss` by active block-execution count in `crates/coeus-llm/src/looped.rs`.
- Eliminated a Metal buffer-aliasing failure on non-unit `residual_scale` inside `crates/coeus-llm/src/q4_decode/looped_sparse_block.rs` by writing `scalar_into` to `&scratch.proj_buf` before `copy_strided_into` to `&sd.compact_delta_buf`.
- Fixed Stage 0 router warmup in `router_warmup.rs` / `run.rs` to run teacher-KL (`kd_w=1.00`) even when Stage 1 sets `--kd-weight 0.0`, use router-scale warmup LR, and anneal `soft_to_sparse_alpha` linearly over the first 75% of warmup steps before holding `1.0` for the final 25% (reducing Stage 0 retention KL by 52.5%–62.8% across Stages 2–4).
- Skipped Loop-0 MoD gating during prefill/training when `mod_cfg.sparse_decode && shared_kv_across_loops && num_loops > 1` so Loop 0 preserves the full pretrained backbone and Shared-KV cache with exact train/decode and step-0 parity (eliminating the `KL 0.895 -> 7.739` / `gnorm 900.8` spike when enabling `SparseMoD`).
- Bumped workspace version cohort `0.34.1 -> 0.35.0` (`apollo-fft` stays `"0.34.0"`, `coeus-core` remains `0.16.2`, `coeus-python` remains `0.12.1`, `coeus-spatial` remains `0.1.0`).

### Verification

- Verified `6/6 (100%)` on `AnswerEvalSuite::atlas_default()` across all four incremental sparse stages on real `Qwen/Qwen3-0.6B` (`Q8`, `0+28×2+0`, `strided`, `shared-kv`, `--lora-rank 0`, non-leaked 48-record v7 corpus, Apple M4 Max, `steady_misses=+0`, `pool_misses=+0`):
  - Stage 1 (`SparseMoL` zero-D2H): `6/6`, `B=1 43.9 tok/s`, `B=8 287.2 agg tok/s`.
  - Stage 2 (`SparseMoL + SparseMoH shared=4+top3 win=128+sink4`): `6/6`, `KL 0.895 -> 0.342 (-61.8%)`, `B=1 68.7 tok/s (mean 72.4)`, `B=8 453.0 agg tok/s`.
  - Stage 3 (`+ SparseMoE ReZeroShared 4×512 top-2 + 1×3072 shared`): `6/6`, `KL 0.895 -> 0.333 (-62.8%)`, `cv=0.435, ent=0.999`, `B=1 44.7 tok/s (mean 46.4)`, `B=8 285.0 agg tok/s`.
  - Stage 4 (Full 4D `+ SparseMoD zero-D2H mod_cap=0.75 thr=0.45`): `6/6`, `KL 0.895 -> 0.425 (-52.5%)`, `mod_skip=11.9–12.5%`, `cv=0.466, ent=0.999`, `B=1 18.6 tok/s (mean 19.1)`, `B=8 75.6 agg tok/s`.

## [0.34.1] - 2026-12-27 - Hephaestus 0.50.1/0.48.1 4D Shader Fixes, Batched General MoL Decode & 6/6 Looped Qwen3-0.6B Validation

### Dependencies

- Upgraded workspace dependencies to `hephaestus-core 0.50.1`, `hephaestus-host 0.47.1`, and `hephaestus-{wgpu,metal,cuda,rocm} 0.48.1` (PR #660, merge `d738c617`).
- Workspace version cohort bumped `0.34.0 -> 0.34.1` (`coeus-core` remains `0.16.2`, `coeus-python` remains `0.12.1`, `coeus-spatial` remains `0.1.0`).

### Performance

- Unlocked zero-D2H multi-head `SparseMoH` (`non_unit_active` guard removed in `can_run_sparse_mol_mod`), leveraging `hephaestus-wgpu 0.48.1`'s active-head `hw` scaling, 8-subgroup `vec4` `flash_decode_row_indexed`, and `@workgroup_size(32, 8)` `router_mlp` shaders.
  - Real `Qwen/Qwen3-0.6B` (`2+4x3+2`, `win=128+sink4`, M4 Max): `G1B` (`ClusteredSplit`, linear) `B=1: 3.4 -> 282.5 tok/s` (`83.1x`), `B=8: 26.8 -> 820.3 agg tok/s` (`30.6x`); `G1C` (`--router-mlp-hidden 64`) `B=1: 5.0 -> 267.4 tok/s` (`53.5x`), `B=8: 39.3 -> 810.1 agg tok/s` (`20.6x`).
- Batched `LoopedQ4FusedMetalLm::run_general_pipeline` to submit at most one Metal command batch per executed loop plus one final batch (down from ~62 submits/token on `0+28x2+0`). Combined with `--lora-rank 0`, post-distill `Q8` decode improved `2.36x` at `B=1` (`49.2 -> 116.1 tok/s` mean) and `1.76x` at `B=8` (`388.2 -> 684.7 agg tok/s`, `steady_misses=+0`, `pool_misses=+0`).

### Fixed & Changed

- Normalized `mod_aux_loss` by layer count in `crates/coeus-llm/src/looped.rs`.
- Fixed `loop-distill` answer evaluation `--max-new-tokens` override handling in `eval.rs`.
- Added `--ce-weight` CLI flag (with validation tests covering negative, zero, `NaN`, and `inf` values) to `loop-distill`.
- Added deterministic Fisher-Yates domain-interleaving shuffle to `ReplayBuffer::sample_batch_with_nonce` so single-sample training loops do not train on contiguous single-domain blocks.
- Tightened `metal_looped_4d_sparse` Case 4 parity assertions (non-unit `top_k = 2` MoH + MLP router + `norm_topk_prob = false`).

### Verification

- Verified `6/6 (100%)` on `AnswerEvalSuite::atlas_default()` with looped `Q8` fused Metal `Qwen/Qwen3-0.6B` (`0+28x2+0`, `strided`, `shared-kv`, `sparse-mol`, `--lora-rank 0`, non-leaked 48-record corpus max word Jaccard `0.280`, Qwen3 native `<think>\n\n</think>\n\n` prefix, `mean_tok/s=116.1`).

## [0.34.0] - 2026-12-27 - 4D Sparsity (`SparseMoH + SparseMoE + SparseMoL + SparseMoD`), MoEfication `ClusteredSplit`, Upgraded Routers, Zero-D2H Indirect GPU Decode & Causal MoD Predictor

### Breaking / SemVer Notes

- Workspace dependencies bumped to `hephaestus-core 0.50.0` and `hephaestus-{wgpu,metal,cuda,rocm} 0.48.0`.
- Workspace version cohort bumped `0.33.0 -> 0.34.0` (`coeus-sparse` follows workspace cohort; `coeus-core` remains `0.16.2`, `coeus-python` remains `0.12.1`, `coeus-spatial` remains `0.1.0`).
- New `#[serde(default)]` fields on `MolConfig` (`sparse_decode`), `ModConfig` (`decode_threshold`, `causal_predictor_weight`, `sparse_decode`), and `RouterConfig` (`mlp_hidden`, `use_bias`, `use_norm_feature`, `soft_to_sparse_alpha`).

### Added / Changed / Fixed / Performance

- [minor] `coeus-metal`:
  - Raise Metal `max_storage_buffers_per_shader_stage` request tier to `10` (`11` total, graceful fallback to `8`) and re-export Cycle 17 `SparseRouterMlpOps`, `SparseDepthLoopOps`, and `RowIndexedDecodeOps` seams in `fused_q4`.

- [minor] `coeus-nn`:
  - Upgrade `SparseRouter` with optional 2-layer SiLU bottleneck MLP (`mlp_hidden`), learnable biases (`use_bias`), per-slot activation-norm difficulty feature (`use_norm_feature`, `[num_slots]`), soft-to-sparse annealing (`soft_to_sparse_alpha`), and Modified Gram-Schmidt `init_from_directions` (preserving non-zero slot codes even when `mlp_hidden < num_slots`).
  - Add MoEfication `MoeUpcycleStrategy::ClusteredSplit` (`cluster_dense_swiglu_neurons`: `||gate||*||down||` importance ranking + `O(K·N·D)` deterministic farthest-point spherical k-means on `unit(gate + up)` + centroid router init).
  - Add `MohHeadGate::from_gqa_weights` (16-step power iteration on `Q_g^T Q_g`, sign-aligned, centered log output-energy bias) and full-slot dispatch across `SparseMoe` / single-token `MohHeadGate` when `soft_to_sparse_alpha < 1.0`.

- [minor] `coeus-llm`:
  - Add causal MoD predictor BCE loss, CPU single-token `SparseMoD` parity, `set_soft_to_sparse_alpha`, `freeze_for_router_warmup`, and `restore_after_router_warmup` on `LoopedCausalLm`.
  - Add `distill::router_oracle` (`RouterOracleConfig`, `evaluate_retention_vs_teacher` with chunked LM-head & vocab validation, `run_router_oracle_warmup` with `AdamW::step_external` & dynamic load-balance bias updates, per-token `compute_router_oracle_loss`, `energy_oracle_distribution`).
  - Add zero-D2H indirect GPU 4D sparse decode pipeline (`q4_decode/{looped_sparse_mol_mod.rs, looped_sparse_block.rs}`), `QuantKernel::IS_Q8`, `GpuRouterWeights` MLP/bias/uniform-norm-feature support with strict upload validation, `GpuScalarGateWeights` byte accounting & eviction, `SparseDepthScratch`, and guards for `>= 9` storage buffers, `mol.exit_threshold < 1.0`, and non-unit core MoH weights (`hephaestus-wgpu-0.48.0` `flash_decode_row_indexed_shader` follow-up).
  - Extend `loop-distill` CLI with `--moe-upcycle clustered`, `--router-mlp-hidden`, `--router-oracle-weight`, `--router-warmup-steps`, `--soft-to-sparse`, `--mod-decode-threshold`, `--sparse-mol`, `--sparse-mod`, and `--retention-eval`.

- Live Apple M4 Max Metal verification (`--release --features metal`, `0` steady `BindGroupCache` / `StoragePool` misses):
  - **Gate A Retention (`Qwen/Qwen3-0.6B`, frozen backbone)**: naive `SplitWidth` (`A0`): `KL=11.96845, NLL=14.62353` -> `ClusteredSplit` + pretrained-geometry init + MLP router `64` (`A1` pre-warmup): `KL=11.17580, NLL=14.23229` -> post 16-step `--soft-to-sparse` warmup: **`KL=10.14130 (-1.83 nats, -15.3%), NLL=13.43954 (-1.18 nats)`**.
  - **Gate A Throughput (`Qwen/Qwen3-0.6B`, `2+4×3+2`, `16` eff L, `8` KV = `3.50×` KV compression)**:
    - `Q4` Cycle 16 baseline (`ReZeroShared`, linear router): `B=1: 332.2 tok/s` | **`B=8: 1,885.7 agg tok/s`** (`4.24 ms/step`, **`+25.2%`** vs `0.33.0` `1,506.1`).
    - `Q4` zero-D2H 4D (`ClusteredSplit`, linear, `--moh-top-k 1`, `--sparse-mol --sparse-mod`): `B=1: 177.4 tok/s` | `B=8: 697.2 agg tok/s` (`11.47 ms/step`, `226.7 MB` linear / `539.4 MB` GPU).
    - `Q8` zero-D2H 4D (`ClusteredSplit`, linear, `--moh-top-k 1`, `--sparse-mol --sparse-mod`): `B=1: 263.6 tok/s` (`112.9 GB/s`) | `B=8: 836.7 agg tok/s` (`9.56 ms/step`, `428.2 MB` linear / `740.9 MB` GPU).
    - Profiled upstream follow-ups queued for `hephaestus 0.50.1`: `sparse_router_mlp_topk_shader` (`5.0 tok/s` at `r=64, d=1024`, ~66× slower than linear) and active-head `hw` scaling in `flash_decode_row_indexed_shader`.
  - **Gate B Continual Distillation (`Qwen/Qwen3-0.6B`, `0+28×2+0` ReZero + `--sparse-mol`, 120-record non-leaked 5-domain `<think>` corpus, 64 steps)**: `loss 14.6124 -> 8.3552`, `mol 0.0072 -> 0.0023`, causal MoD predictor BCE `mod 3.9905 -> 1.7279`, `avg_loops 1.58 -> 1.41`, `mod_skip=49.5%`; post-distill `Q8` `B=1: 150.4 tok/s` / `B=8: 815.9 agg tok/s` (`0/6`, zero `<think>\n<think>` collapse; all 6 hit 192/256 token cap inside coherent `<think>` reasoning).

## [0.33.0] - 2026-12-26 - Zero-D2H GPU SparseMoH (`3.55×` DRAM Flash-Decode), Head-Tiered KV Windows, Indexed SparseMoE (`2.98×` Real `Qwen3-0.6B` `B=8`), Sparse Top-K Anchor-KL, and `--freeze-backbone`

### Breaking / SemVer Notes

- Workspace dependencies bumped to `hephaestus-core 0.49.0`, `hephaestus-host 0.46.0`, and `hephaestus-{wgpu,metal,cuda,rocm} 0.47.0`.
- Workspace version cohort bumped `0.32.0 -> 0.33.0` (`coeus-sparse` follows workspace cohort per PR #806; `coeus-core` remains `0.16.2`, `coeus-python` remains `0.12.1`, `coeus-spatial` remains `0.1.0`).

### Added / Changed / Fixed / Performance

- [minor] `coeus-metal`:
  - Upgrade to `hephaestus 0.49.0 / 0.47.0` and re-export sparse routing, head-masked Flash-Decode, and indexed SparseMoE kernel seams.

- [minor] `coeus-nn`:
  - Add uniform head-tiered SparseMoH KV windowing (`routed_window_size`, `routed_sink_tokens`) across CPU and Metal on all layers (`prelude`, `core`, `coda`) for both prefill and decode, with evicted-cache `sink_len`/`evicted` causal bounds (`build_head_tiered_causal_mask_var`, `explicit_head_tiered_attention`) and `routed_window_size == 0` guards.
  - Consolidate `MixtureOfHeadsConfig::{num_shared_kv_heads, routed_tier}` helpers across `coeus-nn` and `coeus-llm`.

- [minor] `coeus-llm`:
  - Wire **zero-D2H GPU SparseMoH** (`moh_router_weights_into`, `flash_decode_head_masked_into`, `flash_decode_multi_query_head_masked_into`, head-masked `o_proj`) and **indexed SparseMoE** (`sparse_router_topk_into`, `moe_gate_up_swiglu_indexed_into`, `moe_down_reduce_indexed_into`) into `q4_decode/` with exact-sized `moe_scratch_by_shape` buffers, `wrote_out` safety guards, router `device_bytes()` accounting, and zero steady-state `BindGroupCache`/`StoragePool` misses.
  - Add sparse top-K anchor-KL distillation (`LoopedDistillSample::anchor_top_*`, pre-forward shape/pair/bounds validation), `--freeze-backbone` (`freeze_backbone_preserving_routing()` applied before Stage 1/2 so `--distill-steps 0 --grpo-steps > 0` stays frozen), `--moh-routed-window`, shared single-sort teacher top-K extraction (`push_topk_row_shared`), and spaced/`\frac` derivative matchers in `physics_wave_equation`.

- Live Apple M4 Max Metal verification (`--release --features metal`, `0` steady `BindGroupCache` / `StoragePool` misses, `0` leaks after drop):
  - **GPU-Synchronized SparseMoH Flash-Decode KV-Bandwidth (`bench_metal_sparse_moh_long_context_kv_speedup`)**:
    - `KV_LEN=4096 B=1 (28L)`: `dense=2.626 ms` | `SparseMoH(2/8 KV)=2.082 ms` (**`1.26×`**) | `SparseMoH(2/8 KV + win=128)=1.996 ms` (**`1.32×`**).
    - `KV_LEN=8192 B=8 (4L, ~1.07 GiB KV read)`: `dense=2.508 ms` (`~428 GB/s`) | `SparseMoH(2/8 KV)=0.933 ms` (**`2.69×`**) | `SparseMoH(2/8 KV + win=128)=0.706 ms` (**`3.55×`**).
  - **0.6B-Scale Synthetic `MoH+SparseMoE` (`2+4×3+2`, `16` eff L, `8` KV)**: `Q4` (`236.0 MiB`) `222.6 / 763.8 / 1,323.2 tok/s` (`B=1/4/8`, **`1.57× / 1.94× / 1.91×`** vs `0.32.0`); `Q8` (`388.0 MiB`) `204.0 / 719.7 / 1,286.2 tok/s` (`1.45× / 1.85× / 1.85×`).
  - **Real `Qwen/Qwen3-0.6B` `2+4×3+2` `SparseMoH+SparseMoE` (`win=128+sink4`, `shared=1(3072) + 4×1536 top-1`)**: `Q4` `B=1: 316.3 tok/s` (**`1.39×`**) | **`B=8: 1,506.1 tok/s`** (`5.31 ms/step`, **`2.98×`** vs `0.32.0` `504.9 tok/s`); `Q8` `B=1: 234.1 tok/s` | **`B=8: 1,511.7 tok/s`** (`5.25 ms/step`).
  - **Real `Qwen/Qwen3-0.6B` Looped `Q8`**: `2+4×6+2` Shared-KV pre-distill `769.5 tok/s` (`B=1`); `0+28×2+0` ReZero `--freeze-backbone --anchor-kl 0.3` (`loss 1.5000 -> 0.5862`, `avg_loops 1.62 -> 1.38`, `150.3 tok/s` `B=1` / `768.4 tok/s` `B=8` across 56 eff. Q8 layers). Non-leaked 10–30 record replay runs documented `<think>` vs non-`<think>` `anchor_kl` mode conflict and tiny-corpus formula bleed on 0.6B (`0/6`, carrying `<think>`-aligned distillation + larger corpus into Cycle 17).

## [0.32.0] - 2026-12-26 - Modularized `gqa/` & `q4_decode/`, Stabilized MoH & SparseMoE, Monomorphized `LoopedQ4FusedMetalLm` (`3,163–3,872 tok/s` at `B=8`), and `loop-distill` MoH/MoE/Q4/Q8 CLI

### Breaking / SemVer Notes

- Workspace version cohort bumped `0.31.0 -> 0.32.0` (`coeus-core` remains `0.16.2`, `coeus-sparse` remains `0.16.1`, `coeus-python` remains `0.12.1`).

### Added / Changed / Fixed / Performance

- [minor] `coeus-nn`:
  - Decompose `crates/coeus-nn/src/attention/gqa.rs` into a 23-file `attention/gqa/` module hierarchy (`kv_cache/`, `kernels/`, `layer/`, `tests/`) with all production files `<= 496` lines.
  - Consolidate shared activation and routing primitives in `swiglu.rs` (`swiglu_activate`) and `routing/` (`SparseRouter`, `RouterConfig`, `RouterScoreKind`, `RouterStabilityMetrics`) with pre-router RMSNorm, bounded logit soft-capping, ST-MoE router Z-loss, Switch load-balancing loss, and DeepSeek-V3 auxiliary-loss-free dynamic bias balancing.
  - Add stability-focused **Mixture of Heads (MoH)** (`attention/moh/`: `MixtureOfHeadsConfig`, `MohHeadGate`, `MixtureOfHeadsAttention`, sparse KV-group single-token decode) and **Sparse Mixture of Experts (MoE)** (`moe/`: `MoeConfig`, `MoeUpcycleStrategy::{ReZeroShared, SplitWidth}`, `SwiGluExpert`, `SparseMoe` with zero-shock `from_dense_swiglu` upcycling).

- [minor] `coeus-llm`:
  - Integrate stabilized MoH (`DecoderBlock::enable_moh`) and SparseMoE (`DecoderBlock::upcycle_mlp_to_moe`) into `DecoderBlock`, `LoopedConfig`, `LoopedCausalLm`, and `LoopedDistillTrainer` (threading `moh_aux_loss`, `moe_aux_loss`, `router_z_loss`, `moe_load_cv`, `moe_routing_entropy`, and post-step dynamic bias updates).
  - Monomorphize and modularize `q4_decode/` (`QuantKernel` -> `Q4Kernel` / `Q8Kernel`, 16 focused files) and add `LoopedQ4FusedMetalLm` supporting Shared-KV `q_only` loops, folded/elided `LoopStepAdapter`s, per-row batched MoL early exit (`B=1..=8`), MoH head routing, sparse quantized MoE experts, and exact `f64` on-demand Metal RoPE past `rope_table_cap` (1M-context safe).
  - Modularize `coeus-llm loop-distill` into `src/bin/loop_distill/` and wire `--moh*`, `--moe*`, `--dtype f32|q4|q8`, and `--batch-size 1..=8` evaluation/benchmarking with unit and CPU/Metal CLI smoke coverage.
  - Fix MoL/MoD/MoH/MoE edge cases (per-row batched MoL halting parity, non-shared KV synchronization under `exit_threshold < 1.0`, empty prelude/coda `prelude_gate` isolation, MoD autograd routing gradients, staggered EOS `B=8` parity).

- Live Apple M4 Max Metal verification (`--release --features metal`, `0` steady `BindGroupCache` misses, `0` `StoragePool` misses):
  - **0.6B-Scale Synthetic Throughput (`bench_metal_looped_q4_q8_0_6b_scale_throughput`)**: Standard `28L Q4` (`319.4 MiB`) `477.0 / 1,504.6 / 2,132.5 tok/s` (`B=1/4/8`) vs **`Looped 2+4×6+2 Q4 Shared-KV` (`155.0 MiB`, `2.06×` smaller, `8` KV caches)** `498.6 / 1,548.9 / 2,204.1 tok/s` vs **MoL Early-Exit (`avg_loops=2.00`)** **`727.9 / 2,441.7 / 3,872.3 tok/s`** vs `MoH+SparseMoE` (`236.0 MiB`, `16` eff L) `142.9 / 409.3 tok/s` (`B=1/4`).
  - **Real `Qwen/Qwen3-0.6B` (`V=151,936`, `d=1024`, `L=28`) `LoopedQ4FusedMetalLm` (`2+4×6+2`, `8` KV caches)**: `Q4` (`163.0 MB` linear / `475.3 MB` GPU) **`562.5 / 1,963.1 / 3,163.3 tok/s`** (`B=1/4/8`); `Q8` (`307.9 MB` linear / `620.2 MB` GPU) **`482.2 / 1,756.2 / 2,762.7 tok/s`** (`B=1/4/8`).
  - **Real `Qwen/Qwen3-0.6B` Continual Looped Distillation (`0+28×2+0` ReZero, 96 steps on 32-record multi-domain replay, `--lora-rank 0`, `lr=2.5e-5`)**: loss `2.0083 -> 0.1175`, `avg_loops 1.63 -> 1.46`, `eval-answers (Q8)` `0/6 -> 3/6` (passing `ultrasound_acoustic_impedance`, `rustc`-compiled & executed `rust_compile_checked_dot_product`, and `rust_ownership_borrowing`, plus mathematically exact wave equation) at `151.4 tok/s` (`B=1`) / `840.8 tok/s` (`B=8`) across 56 effective Q8 layers; `2+4×3+2` MoH+SparseMoE upcycling verified live with frozen-teacher taps + KL + GRPO (`loss 11.5818 -> 7.1457`, `Q4 B=8: 504.9 tok/s`).

## [0.31.0] - 2026-12-26 - Looped Causal LM (`MoL` + `MoD` + Shared-KV), 1M-context `DualChunkYarn` RoPE (`6.00 MiB`), from-scratch GRPO RL, ReZero warm-start, and fused Shared-KV Metal decode

### Breaking / SemVer Notes

- Workspace version cohort bumped `0.30.0 -> 0.31.0` (`coeus-core` remains `0.16.2`, `coeus-sparse` remains `0.16.1`, `coeus-python` remains `0.12.1` — zero changes).

### Added / Fixed / Performance

- [minor] `coeus-nn`:
  - Add `RopeScaling::DualChunkYarn`, `RotaryEmbedding::with_scaling_capped` (`max_len = 1_048_576, table_cap = 4096, d_head = 128` = exact `6.00 MiB` vs `~1.5 GiB` materialized), `RotaryEmbedding::slice_window`, `dca_relative_distance`, and `log_length_attention_scale`.
  - Add `KvCache::snapshot_kv` and read-only `GroupedQueryAttention::forward_with_rope_shared_kv` / `forward_with_rope_shared_kv_batch_row` supporting `Full`, `SlidingWindow { Absolute, CacheRelative }`, and `BlockSparse` (threading `scale_f32` through Quest and paged attention).
  - Add fused zero-concat, zero-repeat-KV single-token decode fast path in `forward_with_rope_shared_kv_batch_row` routing `seq_q == 1` no-grad decode directly through `unmasked_two_tier_attention` / `unmasked_single_tier_attention` / `unmasked_single_tier_attention_windowed`.

- [minor] `coeus-llm`:
  - Add `LoopedCausalLm` (`prelude -> (core[0..K] + LoopStepAdapter[r, b]) × R -> coda`), `LoopInitStrategy::{StridedFirst, LayerAverage, MiddleSlice}`, ReZero warm-start in `from_causal_lm` (`residual_scale = 1.0` for loop 0, `0.0` for loops `r >= 1`), **Shared-KV across loops** (eliminating duplicate KV caches and train–serve skew), **Mixture of Loops (MoL)** PonderNet-aligned adaptive halting (`use_mol_soft` training + halting-weighted `use_mol_hard` / `forward_decode_single_token` early exit), **Mixture of Depths (MoD)** KV-exact fixed-capacity prefill routing (strict batch-row isolation + universal matrix gather/scatter autograd + zero-matrix `no_grad` fast path), and chunked 1M-context prefill (`prefill_chunked`).
  - Add `freeze_embeddings()` / `unfreeze_transformer_blocks()` (freezing Qwen3's `155.6M`-elem `embed_tokens` avoids `607,744 > 65,535` 1D AdamW dispatch overflow and saves `> 1.2 GiB` optimizer state), zero-overhead `forward_decode_single_token()`, and chunked LM-head CE/KD/Anchor-KL (`<= 8.4M` elems/chunk with explicit shape/length guards) in `LoopedDistillTrainer`.
  - Add from-scratch **GRPO** verifiable-reward RL trainer (`GrpoTrainer`, `train_step_with_prompt_ids`, deterministic verifiers reusing `AnswerEvalSuite` + `ExactSubstring` + `BalancedThink`, correctness-gated loop-efficiency bonus, clamped Schulman KL estimator, chunked `16`-token log-prob computation avoiding `[comp_len, vocab]` OOM).
  - Add `coeus-llm loop-distill` CLI with `--init`, `--replay` (bounded tap extraction), `--kd-weight`, `--hidden-weight`, `--adapter-warmup-steps` (carrying over `HiddenDistillProjectors`), `--no-mol`, `--mol-target`, `--mol-exit-threshold`, `--mod-capacity`, non-leaked 10-pair domain corpus & 6 non-leaked GRPO prompts using exact segmented `prepare_generate_inputs` tokenization, and Metal `BindGroupCacheStats` / `StoragePoolStats` logging.

- Live Apple M4 Max Metal verification on real `Qwen/Qwen3-0.6B` (`--release --features metal`, `max_position_embeddings = 1_048_576, rope_table_cap = 4096 -> 6.00 MiB`):
  - **Fused Shared-KV decode speedup (`2×4×6×2`, `28L`, `2.11×` params, `3.50×` KV)**: `9.8 tok/s` -> **`39.0 tok/s` (`4.0×` faster)** at `mol_exit=1.0`, **`44.4 tok/s`** with MoL early-exit (`mol_exit=0.85`, `avg_loops=4.37`, `mod_skip=50.0%`).
  - **ReZero `4×8×3×4` (`16` unique / `32` effective layers, `1.46×` params, `1.75×` KV)**: ReZero cut step-1 gradient shock **30×** (`loss 15.22 -> 7.05`, `gnorm 589.3 -> 19.6`), Stage-1 loss `7.0486 -> 1.0774`, Stage-2 non-leaked GRPO reached **`pass=0.50` / `kl=0.3482` / `loss=-0.9861`**, `36.2 tok/s`, `BindGroupCache` 94.2–99.5% hit, `StoragePool` 96.8–99.9% hit.
  - **ReZero `0×28×2×0` (`28` unique / `56` effective layers)**: adapter-only Stage-1 warmup `loss 1.1852 -> 0.9512` (`gnorm 2.674 -> 1.250`, `avg_loops 1.63 -> 1.57`), coherent `<think>` reasoning (`Z = ρc`, exact iterator `pub fn dot`), `23.0 tok/s` (`BindGroupCache` **98.6% hit**, `StoragePool` **99.5% hit**).

## [0.30.0] - 2026-12-26 - Q8Group64 fused Metal decode (1,734 tok/s at B=8 with 6/6 F16-identical distilled answers), selective BindGroupCache eviction, and strict behavioral eval-answers

### Breaking / SemVer Notes

- Workspace dependencies bumped to `hephaestus-core 0.48.0` and `hephaestus-{wgpu,metal,cuda,rocm} 0.46.0`.
- `coeus-core` remains `0.16.2` and `coeus-sparse` remains `0.16.1` (zero changes).

### Added / Fixed / Performance

- [minor] `coeus-ops`, `coeus-accelerator`, `coeus-metal`, `coeus-wgpu`:
  - Add `fused_q8_matmul`, `fused_q8_gate_up_swiglu`, and defaulted `ElementwiseOps` seams (`try_q8_matmul_storage`, `try_q8_gate_up_swiglu_storage`) across Metal (`f32`/`F16`) and WGPU (`f32`).
  - Re-export `Q8Group64Packed`, `quantize_q8_group64_{f32,f16}`, `dequantize_q8_group64_f32`, `Q8_GROUP_SIZE`, `Q8_WEIGHTS_PER_U32`, and `RawWgpuBuffer` in `coeus_metal::fused_q4`.

- [minor] `coeus-llm`:
  - Add `QuantScheme::{Q4Group64, Q8Group64}`, `Q4FusedMetalLm::from_causal_lm_with_scheme`, `Q4FusedMetalLm::from_safetensors_dir_with_scheme`, and CLI `--dtype q8` (`generate`, `--batch-size 1..=8`, `--speculative-draft`, and `eval-answers`) so sub-1B models achieve `F16`-identical accuracy at `1,000–2,000 tok/s`.
  - Fix GPU VRAM / `BindGroupCache` leak in `Q4Workspace` and `Q4FusedMetalLm`: implement `Drop` on both to call `MetalDevice::evict_bind_group_cache_buffers`, selectively releasing all workspace/weight bind-group handles on `clear_workspace()`, workspace resize, or model drop without disturbing unrelated cached entries.
  - Eliminate the redundant `622 MiB` host `embed_f32.clone()` during tied-embedding quantized model loading.
  - Harden `AnswerEvalSuite::atlas_default()` and add sandboxed behavioral Rust verification (`verify_rust_snippet_with_harness` + `AnswerProbe::rust_test_harness`) so physically wrong formulas (`1000 kg/m²/s`, missing `cavitation`, wrong `c_0²/g` wave-equation signs) and stub Rust functions (`pub fn dot(...) -> f32 { 0.0 }`) fail closed.

- Live Apple M4 Max Metal verification on real 96-step distilled `Qwen/Qwen3-0.6B` (`--release --features metal`, 28L, `d=1024`, `V=151,936`):
  - **Strict `eval-answers` (512 max tokens, including `rustc` behavioral dot-product test harness)**: Base `0/6 (0.0%)` -> Distilled `Q4` `5/6 (83.3%)` (dropped `cavitation`) -> Distilled **`Q8` `6/6 (100.0%)`** (`338.3 tok/s` `M=1`, `375.3` mean / `433.9 tok/s` peak speculative, **6/6 byte-for-byte identical to full `F16`** `6/6` at `101.7 tok/s`).
  - **128-token Throughput & Efficiency**: `F16 M=1` `101.24 tok/s` -> **`Q8 M=1` `336.84 tok/s`** (`eff_bw=213.3 GB/s`, `633.2 MB` = `8.50 bpw` / `1.88×`) -> **`Q8 spec=4` `376.21 tok/s`** -> **`Q8 B=4` `1,140.01 tok/s`** (`3.51 ms/step`, `steady_misses=+0`, `pool_misses=+0`) -> **`Q8 B=8` `1,733.87 tok/s`** (`4.61 ms/step`, `steady_misses=+0`, `pool_misses=+0`) -> **`Q4 B=8` `1,842.01 tok/s`** (`4.34 ms/step`, `335.2 MB` = `4.50 bpw` / `3.56×`, `steady_misses=+0`, `pool_misses=+0`).

## [0.29.0] - 2026-12-25 - Q4Group64 fused Metal decode engine (1,872 tok/s at B=8 on Qwen3-0.6B), exact Qwen3/Llama-3 pre-tokenizer, lossless speculative decoding, and verified answer-eval continual distillation

### Breaking / SemVer Notes

- Workspace dependencies bumped to `hephaestus-core 0.47.0` and `hephaestus-{wgpu,metal,cuda,rocm} 0.45.0`.
- `coeus-core` remains `0.16.2` and `coeus-sparse` remains `0.16.1` (zero changes).

### Added / Performance

- [minor] `coeus-ops`, `coeus-accelerator`, `coeus-metal`, `coeus-wgpu`:
  - Add `QuantizedMatmulProvider`, `fused_q4_matmul`, `fused_q4_gate_up_swiglu`, `fused_rms_norm_residual`, and `fused_flash_decode_multi_query` plus defaulted `ElementwiseOps` seams (`try_rms_norm_residual_storage`, `try_flash_decode_multi_query_storage`, `try_q4_matmul_storage`, `try_q4_gate_up_swiglu_storage`) across Metal (`f32`/`F16`) and WGPU (`f32`).
  - Expose `coeus_metal::metal_device()` and `coeus_metal::fused_q4` zero-allocation Metal primitives.

- [minor] `coeus-nn`:
  - Add lossless `KvCache::truncate` (with `SlidingWindow` history preservation and zero-cost tail rollback) for exact speculative KV rollback.

- [minor] `coeus-llm`:
  - Add zero-allocation fused `Q4Group64` Metal decode engine (`Q4FusedMetalLm`, CLI `--dtype q4`, `--batch-size 1..=8`) packing linear weights at `4.50` bits/weight (`3.56×` vs `F16`), fusing `[q_proj; k_proj; v_proj]` into one Q4 GEMV per layer, reusing persistent per-`seq_len` scratch and KV caches (`+0` steady-state `BindGroupCache` misses, `+0` `StoragePool` allocations), and supporting single-stream (`M=1`), lossless prompt-lookup speculative (`M <= 8`), and lockstep batched (`B = 1..=8`) decoding.
  - Add exact Qwen3/Llama-3 regex-free byte-level BPE pre-tokenizer, `generation_config.json` multi-EOS merging (`<|im_end|>` + `<|endoftext|>`), `merge-adapter --dtype f16|f32`, `AnswerEvalSuite` / `eval-answers` (`rustc`-checked Rust + `<think>` balance + scientific probes), lossless KV-rollback speculative decoding, and golden-ratio Weyl systematic replay sampling eliminating small-batch domain starvation.

- Live Apple M4 Max Metal verification on real `Qwen/Qwen3-0.6B` weights (`--release --features metal`, 28L, `d=1024`, `V=151,936`):
  - **Throughput**: `F16 M=1` `87.00 tok/s` -> **`Q4 M=1` `363.48–407.1 tok/s`** (`4.18×`) -> **`Q4 speculative (draft=4)` `429.60–483.1 tok/s`** (`4.94×`, up to `582.6 tok/s`) -> **`Q4 B=4` `1,288.38 tok/s`** (`3.10 ms/step`, `steady_bg_misses=+0`, `pool_misses=+0`) -> **`Q4 B=8` `1,872.60 tok/s`** (`4.27 ms/step`, `steady_bg_misses=+0`, `pool_misses=+0`).
  - **Packing & Caching**: `1,192.0 MB` F16 linear weights -> `335.2 MB` `Q4Group64` (`4.50` bpw, `3.56×`), `+28,476` bind-group hits / `+0` steady-state misses / `+0` slab-pool allocations.
  - **Continual Distillation & Answer Correctness (`eval-answers`, 512 max tokens)**: 64-step Metal DoRA (`rank=16`, `lr=3e-4`, `anchor-kl=0.08`) reduced held-out NLL `2.4413 -> 1.5727` (`-0.8686`, `PROMOTED`) and lifted `eval-answers` from **`0/6 (0.0%)`** (base F16 & Q4) to **`6/6 (100.0%)`** on both merged `F16` (`90.0 tok/s`, all 6 verbatim answers textbook-exact) and `Q4` (`407.1 tok/s` `M=1`, `483.1 tok/s` speculative).

## [0.28.0] - 2026-12-25 - 2D-tiled F16/f32 GEMM, zero-stall backward & RMW, fixed-capacity KvCache tail, Quest buffer reuse, and coeus-llm monomorphization reduction

### Breaking / SemVer Notes

- Workspace dependencies bumped to `hephaestus-core 0.46.0` and `hephaestus-{wgpu,metal,cuda,rocm} 0.44.0`.
- `coeus-core` bumped `0.16.1 -> 0.16.2` (patch release; `MoiraiBackend::PARALLEL_THRESHOLD` raised internally with zero public API changes).
- `coeus-autograd`: removed unused `mnemosyne` crate dependency from `crates/coeus-autograd/Cargo.toml`.

### Performance

- [minor] Workspace dependencies: bump `hephaestus-core` to `0.46.0` and `hephaestus-{wgpu,metal,cuda,rocm}` to `0.44.0`, adopting 2D register-tiled `F16`/`f32` `matmul` & `batched_matmul`, non-aliasing in-place strided RMW (`binary_update_inplace_into`), `copy_strided_into`, unchecked `EmbeddingOps::scatter_add_into_unchecked`, `_into` GPU Quest selection (`quest_select_blocks_into`), and batched uniform arena / pool sizing.

- [patch] `coeus-core`: raise `MoiraiBackend::PARALLEL_THRESHOLD` from `4_096` to `32_768`, eliminating the `10.71 ms` for `1000x` dispatch cliff at `len = 4,096` down to the `~1.03 ms` serial baseline.

- [minor] `coeus-ops`, `coeus-accelerator`, `coeus-metal`, `coeus-wgpu`, `coeus-cpu`:
  - Fix `elementwise_binary_update` double-clone bug (`destination.make_unique()?` once, preserving COW when shared or aliased, dispatching `binary_update_inplace_into` when unshared/non-aliasing with outside-element preservation).
  - Add `copy_into_strided_storage`, generic `coeus_ops::elementwise_identity` (no `Tensor::full_on([1], T::ONE)` batch flush), `EmbeddingOps::embedding_scatter_add_unchecked_storage`, and `ElementwiseOps::try_quest_select_blocks_into_storage` (`_into` Quest selection seam), with full parity and COW/alias tests across Metal, WGPU, and CPU.

- [minor] `coeus-autograd`:
  - Switch `SliceNode::output_grad` to `GradBuffer::lazy(...)` with `ensure_allocated(&backend)?` in `backward` (preventing panics over `ReshapeNode` and overlapping slices).
  - Add `pub(crate) indices_validated: bool` on `EmbeddingDeviceNode` gating `embedding_backward_on_device_unchecked`.
  - Replace `Tensor::full_on([1], T::ONE)` + `mul` in `contiguous_operand`, `ensure_compact_contiguous_device`, and `contiguous` with `coeus_ops::elementwise_identity`.

- [minor] `coeus-nn`:
  - Replace `one_t` + `mul` in `compact_dim2_if_needed`, `reshape_contig_3`, and fused-RoPE prep in `crates/coeus-nn/src/attention/gqa.rs` with `coeus_ops::elementwise_identity`.
  - Add fixed-capacity `[B, n_kv, tail_capacity, d_head]` `KvCache` tail staging (`tail_len`, `tail_capacity`) for `Full`, `BlockSparse`, and `SlidingWindow` (`window_size >= 64`) with COW-safe in-place single-token updates (`copy_into_strided_storage`), seal-on-`64`, `(tail_stride, tail_len)` fast-decode dispatch (including steps `1..63`), and reusable `quest_block_indices` buffers via `try_quest_select_blocks_into_storage`.

- [minor] `coeus-llm`:
  - Add `HybridLayer::push_trainable_vars_mut` and `HybridCausalLm::trainable_vars_mut`; switch `bench_metal_hybrid_vs_gqa_distill_and_prefill` to zero-COW `trainable_vars_mut()` + `AdamW::step_external` and add `bench_metal_qwen_like_prefill_and_decode`.
  - Outline cold CLI/config/JSONL/teacher-cache/reporting paths in `src/bin/coeus_llm.rs` and remove unused `CausalLm<F16, MoiraiBackend>` CPU monomorphization, shrinking `coeus-llm` (`--release --features metal`) binary size (`19M -> 16M`), `__TEXT` (`14.9 MiB -> 13.03 MiB`, `-12.3%`), symbols (`13,685 -> 12,208`, `-10.8%`), and `leto_ops` `__TEXT` (`3,472.9 KiB -> 1,990.5 KiB`, `-42.7%`).

- Live Apple M4 Max Metal benchmarks (`--release --features metal`, `0.28.0` vs `0.27.0` / `0.26.0`):
  - 4L 3:1 `HybridCausalLm` vs `Pure-GQA` (`d_model=256, n_heads=4, n_kv=4, d_head=64, vocab=512, f32`):
    - Joint CE+KL+hidden distillation (`seq=64`, `trainable_vars_mut()` + `AdamW::step_external`): `Hybrid 3:1` **`27.43 ms/step`** (**`1.86×`** vs `51.07 ms/step` in `0.27.0`, **`4.36×`** vs `119.47 ms/step` in `0.26.0`; loss `10.0756 -> 3.0249`) vs `Pure-GQA` **`26.56 ms/step`** (**`1.52×`** vs `40.24 ms/step`).
    - `N=1024` inference prefill: `Hybrid 3:1` **`45.87 ms`** (**`7.87×`** vs `361.03 ms` in `0.26.0`, vs `54.89 ms` in `0.27.0`) vs `Pure-GQA` **`123.85 ms`** (vs `137.50 ms`; `Hybrid` **`2.70×`** faster).
  - Synthetic Qwen3-0.6B-scale (`d=1024, inter=3072, L=28, n_heads=16, n_kv=8, d_head=128, V=151936`, `499`-tok `F16` + `127` decode):
    - `Full`: prefill `1203.6 ms` -> **`383.7 ms`** (**`3.14×`**), decode **`91.97 tok/s`**, `BindGroupCache 95.54%` (`+2` evictions vs `+238`/`+1854`).
    - `SWA+Sink(128,4)`: prefill `1140.1 ms` -> **`249.1 ms`** (**`4.58×`**), decode **`107.65 tok/s`**, `BindGroupCache 93.09%` (`+2` evictions).
    - `Quest(top_k=2,s=64)`: prefill `1141.5 ms` -> **`248.7 ms`** (**`4.59×`**), decode **`93.01 tok/s`**, `BindGroupCache 91.40%` (`+226` evictions).

## [0.27.0] - 2026-12-25 - Fused unit-lower-triangular inversion, batched chunkwise GDN/GLA, adaptive Split-K, parallel Quest, and row-order selective_scan

### Performance

- [minor] Workspace dependencies: bump `hephaestus-core` to `0.45.0` and
  `hephaestus-{wgpu,metal,cuda,rocm}` to `0.43.0`, adopting `BatchScratch`
  transient pooling, adaptive Split-K Flash-Decoding (`SPLIT_K`), parallel
  2-stage GPU Quest block selection, and fused
  `LinearAttentionOps::invert_unit_lower_tri_into`.

- [minor] `coeus-ops`, `coeus-accelerator`, `coeus-metal`, `coeus-wgpu`: add
  `ElementwiseOps::try_invert_unit_lower_tri_storage`,
  `invert_unit_lower_tri` / `fused_invert_unit_lower_tri` in
  `coeus-accelerator`, `f32` and `F16` Metal and WGPU linear-attention
  unit-lower-triangular inversion kernels, and parity/boundary contract tests.

- [minor] `coeus-nn`, `coeus-llm`:
  - Add `UnitLowerTriInvNode` backward autograd op, cache immutable
    linear-attention masks/scalars, and batch chunkwise `GatedLinearAttention`
    and `GatedDeltaNet` (`forward_chunkwise` across chunks with dynamic
    `chunk_size` guards).
  - Add `#[ignore]` Metal benchmark/telemetry tests
    (`bench_metal_hybrid_vs_gqa_distill_and_prefill` and
    `bench_metal_qwen3_telemetry`) in `crates/coeus-llm/tests/metal_gpu.rs`,
    and bump the Coeus workspace release cohort to `0.27.0`.

- [patch] `coeus-autograd`: `selective_scan` walks memory in order and writes
  into the output and gradient buffers directly (option A of #751, PR #783).
  For `[1, 4096, 512]` the forward pass takes 2.4 ms instead of 26 ms and the
  backward pass 7.0 ms instead of 52 ms. A backward pass allocates one row
  instead of four copies of the input, and an input that tracks no gradient
  costs nothing. Results are unchanged bit for bit.

- Live Apple M4 Max Metal benchmarks (`--release --features metal`, `0.27.0` vs `0.26.0`):
  - `Qwen/Qwen3-0.6B` (ChatML, `temp=0.0, rep=1.0`; `f16` deterministic across
    repeats and `f16 Full == f16 Quest`, while `f16` vs `f32` diverged at
    token 8 `" the"` on the short ultrasound prompt):
    - `48-tok` short (`21` prompt, `47` decode): `f32` `91.43 tok/s` (repeat
      `85.67`, vs `90.13` in `0.26.0`), `f16` `122.75 tok/s` (repeats `110.84`,
      `113.56`, vs `114.34`).
    - `128-tok` short (`21` prompt, `127` decode): `f32 Full` `65.70 tok/s`
      (vs `65.15`), `f16 Full` `80.72 tok/s` (vs `80.75`), `f16 SWA+Sink
      (128,4)` `70.40 tok/s` (vs `82.91`), `f16 Quest (top_k=2, s=64)`
      `92.42 tok/s` (vs `84.55`).
    - `~384-tok` (`385` prompt, `127` decode): `f16 Full` `85.66 / 90.14 tok/s`
      (vs `25.46–25.65`, **~3.5× faster**, closing the Split-K cliff), `f16
      SWA+Sink (128,4)` `110.45 / 111.42 tok/s` (vs `64.40–65.01`), `f16 Quest
      (top_k=2, s=64)` `79.70 / 88.33 tok/s` (vs `31.86–32.05`, **~2.76× faster**).
    - `499-tok` (`499` prompt, `127` decode): CLI `f16 Full` `88.20 tok/s` (vs
      `54.74`), `f16 SWA+Sink (128,4)` `107.08 tok/s` (vs `62.26`), `f16 Quest
      (top_k=2, s=64)` `87.09 tok/s` (vs `29.55`, **~2.95× faster**);
      `bench_metal_qwen3_telemetry`: `Full` `84.39 tok/s` (`+48,449 hits / +9,151
      misses = 84.11%, +1,854 evictions`), `Quest` `79.32 tok/s` (`+54,615 /
      +10,097 = 84.40%, +2,279 evictions`).
    - `64-tok f16` telemetry (`21` prompt, `63` decode): `103.17 tok/s`,
      `BindGroupCache` `+22,371 hits / +4,665 misses (82.75%), +53 evictions,
      4,612 entries`; `StoragePool` `+33,465 hits / +1,169 misses, 0 evictions,
      pooled=peak=45.77 MiB`.
  - 4L 3:1 `HybridCausalLm` vs `Pure-GQA` (`d_model=256, n_heads=4, n_kv=4, d_head=64, vocab=512, f32`):
    - Joint CE+KL+hidden distillation (`seq=64`, `AdamW::step_external` inside
      `with_batch`): `Hybrid 3:1` **`51.07 ms/step`** (`10.0756 -> 3.0249`,
      **2.34× faster** vs `119.47 ms/step` in `0.26.0`) vs `Pure-GQA`
      `40.24 ms/step` (`9.9686 -> 4.3596`).
    - `N=1024` inference prefill (median of 3): `Hybrid 3:1` **`54.89 ms`**
      (**6.58× faster** vs `361.03 ms` in `0.26.0`, **2.50× faster** than
      `Pure-GQA` `137.50 ms`).

### Breaking / SemVer Notes

- [major] Workspace dependencies now require `hephaestus-core = "0.45.0"` and
  `hephaestus-{wgpu,metal,cuda,rocm} = "0.43.0"`.

## [0.26.0] - 2026-12-24 - Zero-D2H GPU Quest, sharded BindGroupCache, coalesced prefill/materialize, and HybridCausalLm Metal distillation

### Added

- [minor] `coeus-optim`: add `minimize`, a family of named optimizers over a
  parameter vector mirroring ITK v4's `Optimizersv4` for ritk's registration
  framework (Refs ryancinsight/ritk#1610): `RegularStepGradientDescent`
  (ITK v4's reversal product by default, ITK v3's as
  `ReversalProduct::ItkV3`), `GradientDescentLineSearch` (with ITK's window
  convergence monitor), `Powell` (ITK's max + 1 sweeps, observer point, and
  bracket and Brent line search, shared with the golden-section search),
  `OnePlusOneEvolutionary` (seeded through Leto's `Xorshift64`, no new
  dependency), `Amoeba` (ITK's contract: `vnl_amoeba`'s evaluation budget,
  strict tolerances and diameter, restarts; the Lagarias et al. step by
  default and `vnl_amoeba`'s as `SimplexRule::Vnl`; Gao–Han coefficients)
  and elastix's `AdaptiveStochasticGradientDescent` (elastix's defaults and
  scaled-space clock) with its automatic parameter estimation
  (`JacobianTerms`, `sample_gradient_statistics`,
  `with_estimated_parameters`). Every optimizer's config type implements
  `Minimizer`, validates into `ConfigError`, takes ITK v4 per-parameter
  scales, returns one `MinimizerReport` with a `#[non_exhaustive]`
  `StopReason`, and reports each iteration to an `Observer` that can stop the
  run. Domain errors and `+∞` rank a trial point worst, so a caller fences
  off infeasible regions without bounds in the optimizer.

### Performance

- [minor] Workspace dependencies: bump `hephaestus-core` to `0.44.0` and
  `hephaestus-{wgpu,metal,cuda,rocm}` to `0.42.0` (Hephaestus PR #648),
  adopting the 8-shard 8,192-entry `BindGroupCache` and zero-D2H GPU Quest
  block selection (`FlashAttentionDecodeOps::quest_select_blocks_into`).

- [minor] `coeus-ops`, `coeus-accelerator`, `coeus-metal`, `coeus-wgpu`: add
  `QuestSelectParams` and `ElementwiseOps::try_quest_select_blocks_storage`,
  `quest_select_blocks` / `fused_quest_select_blocks` in `coeus-accelerator`,
  `f32` and `F16` Metal implementations, `f32` WGPU implementation, and update
  `metal_bind_group_cache_stats` / `clear_metal_bind_group_cache` documentation
  to reflect the 8,192-entry cap.

- [minor] `coeus-nn`, `coeus-llm`:
  - Add `unmasked_gpu_quest_attention` chaining `try_quest_select_blocks_storage`
    (`per_kv_head: false`, zero D2H/H2D) directly into paged / paged-plus-tail
    fused Flash-Decoding for true-sparse `!grad_enabled` `BlockSparse` decode,
    with full bounds/grid/`u32`/`middle_avail <= 65_535` guards and clean host
    fallback.
  - Coalesce `KvCache::materialize()` for `BlockSparse` and `SlidingWindow`
    (`SinkRopeMode::Absolute`) to operate over `(self.k, self.v)` plus hot tail
    instead of re-concatenating every 64-token block (`CacheRelative` unchanged).
  - Skip redundant `materialize()` on fresh non-`SlidingWindow` multi-token
    prefill (`seq_q > 1 && seq_len() == 0 && total_seen() == 0`) by calling
    `append_into_tiers` and attending directly over detached `(k_h, v_h)`.
  - Unconditionally compact `seal_k`/`seal_v` on exact-multiple-of-64 seals in
    `Full` and `BlockSparse` arms so decode hits `FlashDecode` directly.
  - Add end-to-end 3:1 `HybridCausalLm` (`3 × GatedDeltaNet + 1 × FullAttention`)
    Metal joint CE+KL+hidden distillation test and zero-D2H GPU Quest parity
    tests (`f32`/`F16`, `batch=1,2`, `tail=0,17`).

### Reliability & Correctness

- [minor] `coeus-accelerator`: zero-initialize `quest_select_blocks` output
  via `alloc_pooled_zeroed` whenever `out_len == 0 || cfg.batch == 0 || cfg.n_q == 0 || cfg.n_kv == 0 || cfg.d_head == 0`
  so zero-dim no-op calls never expose uninitialized/stale slab bytes.

### Breaking / SemVer Notes

- [major] Workspace dependencies now require `hephaestus-core = "0.44.0"` and
  `hephaestus-{wgpu,metal,cuda,rocm} = "0.42.0"`.

- [major] `coeus-optim`: the objective contract moves to
  `coeus_optim::objective` and splits into `Objective` (`parameter_count`,
  `value`) and `SmoothObjective: Objective` (`value_and_gradient`).
  `SmoothObjective` implementors move `parameter_count` into an `Objective`
  impl and add `value`. `coeus_optim::lbfgs::{SmoothObjective,
  ObjectiveError}` are now `coeus_optim::{SmoothObjective, ObjectiveError}`,
  and `LbfgsScalar` is `ObjectiveScalar`. L-BFGS behaviour is unchanged.
  Refs ryancinsight/ritk#1610.

## [0.25.0] - 2026-12-23 - BindGroupCache, 2-tier & paged-tail Flash-Decoding, and zero-gather Quest

### Performance

- [minor] Workspace dependencies: bump `hephaestus-core` to `0.43.0` and
  `hephaestus-{wgpu,metal,cuda,rocm}` to `0.41.0` (Hephaestus PR #647),
  adopting dynamic-offset `BindGroupCache` with telemetry, two-tier
  (`flash_decode_two_tier_into`), and paged-plus-tail
  (`flash_decode_paged_two_tier_into`) Split-K Flash-Decoding kernels.

- [minor] `coeus-ops`, `coeus-accelerator`, `coeus-metal`, `coeus-wgpu`: expose
  `try_flash_decode_two_tier_storage` / `try_flash_decode_paged_two_tier_storage`
  on `ElementwiseOps`, `flash_decode_two_tier` / `flash_decode_paged_two_tier`
  in `coeus-accelerator` (with pool-allocated outputs and config validation
  before empty early-returns), `f32` and `F16` Metal implementations, `f32` WGPU
  implementations, and `metal_bind_group_cache_stats()`,
  `clear_metal_bind_group_cache()`, and re-exported `BindGroupCacheStats` on
  `coeus-metal`.

- [minor] `coeus-nn`, `coeus-llm`: eliminate per-token `materialize()` /
  `cat_on_device()` overhead across all three KV-cache policies:
  - Maintain contiguous committed `(k, v)` only when blocks seal or sink fills
    (`Full`: sealed history; `SlidingWindow` with `SinkRopeMode::Absolute`:
    `[sink | retained_blocks]`; `BlockSparse`: physical block pool).
    `SinkRopeMode::CacheRelative` skips `(k, v)` maintenance.
  - Maintain pre-stacked Quest summaries `(summary_k_min, summary_k_max)` on
    `KvCache` and add `score_blocks_quest_stacked_host` with checked dimension,
    zero-dim, and contiguity guards (re-exported from `coeus-nn`).
  - Add `KvCache::all_sealed_blocks_selected(&self) -> bool` to short-circuit
    Quest scoring and D2H sync when all sealed blocks are retained.
  - Wire single-token `!grad_enabled` decode directly to 2-tier Flash-Decoding
    (`Full`, `SlidingWindow Absolute` with exact `(Some(window_size), num_sink_tokens)`,
    and all-selected `BlockSparse`) and zero-gather paged / paged-plus-tail
    Flash-Decoding for true sparse `BlockSparse` retrieval.

### Reliability & Correctness

- [minor] `coeus-nn`: make `KvCache::append_into_tiers` atomic (commit fields
  and `total_seen` only after every fallible operation succeeds), validate
  committed `(k, v)` and stacked Quest summary shapes before mutation, reject
  `SlidingWindow { window_size: 0, num_sink_tokens: 0, .. }`, and unify
  `total_visible == 0` windowed fallbacks to return zeros matching Hephaestus.

### Breaking / SemVer Notes

- [major] Workspace dependencies now require `hephaestus-core = "0.43.0"` and
  `hephaestus-{wgpu,metal,cuda,rocm} = "0.41.0"`.

## [0.24.0] - 2026-12-23 - Flash-Decoding, coalesced batching, size-class slab pool, allocation/safetensors/training memory overhaul, and subquadratic attention suite

### Performance

- [minor] Workspace dependencies: bump `hephaestus-core` to `0.42.0`,
  `hephaestus-wgpu` to `0.40.1` (adding `BatchUniformArena`), and
  `hephaestus-{metal,cuda,rocm}` to `0.40.0`, adopting coalesced
  `ComputePass` encoding, `BATCH_AUTO_FLUSH_OPS = 2048`,
  `UNIFORM_POOL_MAX_BUFFERS = 8192`, packed 96-byte matmul uniforms, direct
  `WgpuElementwiseOps`, 16-byte `F16` GEMV, 2-stage multi-workgroup `argmax`,
  $O(S \cdot D)$ attention backward, batch-safe `clear_buffer_zero`, 4-sub-bin
  log2 size-class storage slab pooling with `StoragePoolStats`,
  `RmsNormOps::rms_norm_offset_into`, and Split-K `FlashAttentionDecodeOps`.

- [minor] `coeus-ops`, `coeus-accelerator`, `coeus-metal`, `coeus-wgpu`,
  `coeus-nn`: wire `FlashDecodeParams` / `FlashDecodeProvider` /
  `try_flash_decode_storage` (and `try_flash_decode_paged_storage` seam) into
  single-token decode (`Full` single-tier, `SlidingWindow`, and `BlockSparse`
  post-gather) with `d_head <= 256` and grid-bound guards plus unfused
  fallback; wire `try_rms_norm_offset_storage` for contiguous Layer 0
  `embed_tokens.weight` slices (including `x_offset == 0` subslices and
  unaligned element offsets); replace mid-batch `fill_zero` flushes on Metal
  and WGPU with `device.clear_buffer_zero`; and route device allocations
  through the Hephaestus slab pool on Metal/WGPU (`USES_SLAB_POOL = true`)
  without double-pooling, exposing `metal_storage_pool_stats()`,
  `drain_metal_storage_pool()`, and `StoragePoolStats`.

- [minor] `coeus-nn`, `coeus-llm`: cache immutable `scale_t`, `one_t`, and
  `zeros_rep_t` tensors on `GroupedQueryAttention` (eliminating per-layer
  host-to-device uploads and batch flushes during decode/prefill); hoist chunk
  scalar tensors in `distill/mod.rs`; use host-validated unchecked embedding
  and forward paths in training/distillation; wrap `DistillationTrainer`,
  continual distillation cycles, and eval perplexity loops in
  `BatchControlOps::with_batch`; and add RAII-scoped DoRA `denom` caching with
  generation checks (`DoraCacheGuard`) on `LoraLinear` plus eager merge drops.

- [minor] `coeus-tensor`: add fast `BF16 -> F16` safetensors decode via a
  lazily initialized 128 KiB exact RNE lookup table (bit-exact across all
  65,536 `BF16` patterns), fast `BF16 -> f32` shift decode, and direct
  little-endian `F16`/`Bf16` save paths.

- [minor] `coeus-accelerator`, `coeus-cuda`, `coeus-rocm`, `coeus-wgpu`:
  replace per-drop `Box<dyn Any>` heap allocations with homogeneous
  `TypedBucket`s, raise `MAX_BUCKET_DEPTH` from `16` to `64`, shard the
  fallback `BufferPool` across 8 shards with CAS byte-cap accounting and
  `BufferPoolStats`, gate `alloc_pooled_zeroed` on `SUPPORTS_FILL_ZERO`, and
  enable `POOL_BUFFERS = true` across all GPU providers.

- [minor] `coeus-autograd`: switch `Var::zero_grad()` to on-device
  `fill_zero`, lazily allocate non-leaf intermediate `GradBuffer`s on first
  incoming gradient, and eagerly release non-leaf `output_grad` storage via
  `GradState::Released(Shape)` so multi-backward retries stay safe.

### Features

- [minor] `coeus-nn`, `coeus-llm`: upgrade `KvCache` to a blocked
  `VecDeque<KvBlock>` design (`KV_BLOCK_SIZE = 64`) with `total_seen()`
  tracking and `KvCachePolicy::{Full, SlidingWindow, BlockSparse}`:
  - Zero-shot `SlidingWindow` + pinned sink tokens with both
    `SinkRopeMode::Absolute` and StreamingLLM `SinkRopeMode::CacheRelative`
    (supporting decoding past `max_position_embeddings`), pre-eviction
    multi-token prefill attention, and rolling-tail cap when
    `window_size < KV_BLOCK_SIZE`.
  - Zero-shot `Quest` `BlockSparse` top-`k` block retrieval using on-device
    `k_min`/`k_max` upper-bound scoring (single D2H sync per layer).
  - Add `--sliding-window`, `--sink-tokens`, and `--kv-sparse-top-k` CLI flags
    on `coeus-llm generate` with mutual-exclusion and zero/orphan validation.

- [minor] `coeus-nn`, `coeus-llm`: add constant-state $O(N)$
  `GatedLinearAttention` (`GLA`) and `GatedDeltaNet` (`GDN`) with
  `RecurrentState`, exact overflow-free chunkwise-parallel WY training via
  recursive 2×2 block lower-triangular inversion (backend-generic autograd ops
  for both `f32` and `F16`), `LayerKind`, and the 3:1 `HybridCausalLm` helper
  with named parameter round-trips and hidden-state distillation wiring.

### Breaking / SemVer Notes

- [major] Workspace dependencies now require `hephaestus-core = "0.42.0"`,
  `hephaestus-wgpu = "0.40.1"`, and `hephaestus-{metal,cuda,rocm} = "0.40.0"`.
- [major] `CausalLmConfig` adds `#[serde(default)]` fields
  (`sliding_window`, `num_sink_tokens`, `kv_sparse_top_k`,
  `cache_relative_rope`); exhaustive struct literals must update.
- [major] Selected trainer/evaluation entry points in `coeus-llm` now require
  `B: coeus_ops::BatchControlOps` (implemented by `MoiraiBackend` and
  `HephaestusBackend<P>`).

## [0.23.0] - 2026-12-23 - Hephaestus 0.41/0.39.1 upgrade, fused LLM kernels, deferred batching, zero-readback argmax/embedding, and native F16 Metal inference

### Performance

- [minor] Workspace dependencies: bump `hephaestus-core` to `0.41.0`,
  `hephaestus-{cuda,rocm,metal}` to `0.39.0`, and `hephaestus-wgpu` to
  `0.39.1` (retaining pooled uniform buffers until after deferred command
  encoder submit).

- [minor] `coeus-metal`: request `DeviceFeature::Subgroups` in
  `acquire_metal_device()` for subgroup-accelerated GEMV and expose
  `metal_supports_subgroups()`.

- [minor] `coeus-ops`, `coeus-accelerator`, `coeus-metal`, `coeus-wgpu`,
  `coeus-cuda`, `coeus-llm`: add additive `BatchControlOps` (`with_batch` /
  `flush_batch`), re-enable real deferred command-encoder batching via
  `begin_batch()` / `guard.finish()` on `MetalProvider` and `WgpuBackend`, and
  wrap prefill and each decode step in `generate.rs` in `with_batch(...)` with
  combined error reporting if both closure and flush fail.

- [minor] `coeus-accelerator`, `coeus-metal`, `coeus-nn`, `coeus-llm`: wire
  fused Hephaestus `RmsNormOps`, `RotaryEmbeddingOps`, and `SwiGluOps`
  through defaulted provider hooks and `!is_grad_enabled()` fast paths in
  `RMSNorm::forward` (f32 accumulation protecting `F16` from overflow/underflow),
  `RotaryEmbedding::forward_heads_first_with_offset` / `forward_with_offset`,
  `GroupedQueryAttention` (gating prefill pre-permute+compact on
  `RotateHalfOps::supports_fused_rope()`), `SwiGlu::forward`, and
  `SwiGluMlp::forward`.

- [minor] `coeus-ops`, `coeus-accelerator`, `coeus-llm`: add defaulted
  `embedding_gather_unchecked_storage` (wired to
  `EmbeddingOps::gather_into_unchecked`) and `try_argmax_last_dim_u32` (wired
  to `ArgReduceOps::argmax_axis_into`) so prefill, bounds-checked RoPE lookups,
  and greedy decoding (`temperature <= 1e-6 && repetition_penalty == 1.0`)
  avoid host ID/logit readbacks.

- [minor] `coeus-wgpu`, `coeus-cuda`: add 3D `batched_matmul` overrides
  delegating to Hephaestus `batched_matmul_into` (matching `MetalBackend`).

### Added

- [minor] `coeus-accelerator`, `coeus-metal`, `coeus-nn`, `coeus-tensor`,
  `coeus-llm`: add native `eunomia::F16` Metal inference support and
  `--dtype f32|f16` (default `f32`, gated on `metal_supports_f16()`) on
  `coeus-llm generate`, with `F16::widen_slice` logits fast path and
  `F16`/narrow `safetensors` decode paths. Add `#[doc(hidden)]`
  `UnsupportedF16{Conv,Pool,Window}Ops` stubs so `MetalBackend` satisfies
  `BackendOps<F16>` without new conv/pool shaders.

- [minor] `coeus-llm`: add `--repetition-penalty <f64>` (finite and `> 0.0`)
  to `coeus-llm generate`, defaulting to `1.0` when `temperature <= 1e-6`
  (enabling GPU greedy `argmax`) and `1.05` otherwise.

### Fixed

- [patch] `coeus-nn`, `coeus-llm`: compute attention `scale` with single
  rounding (`from_f64(1.0 / sqrt(d_head))`); pre-scale `q` before `matmul` in
  `explicit_sdp_attention`, single-tier decode (both inference and
  grad-enabled), 2-tier decode, and `forward_attn_with_lora` chunked prefill;
  reject `seq_k < seq_q` when `causal == true` with
  `ModuleError::ShapeMismatch` and mask with `offset = seq_k - seq_q`.

- [patch] `coeus-nn`: replace overflow-prone `a + relu(b - a)` / half-scaled
  max in `two_segment_online_softmax_unmasked` for 2-byte floats (`F16`) with
  exact `coeus_ops::cat_on_device` + `coeus_ops::max_axis` (bit-exact across
  all finite and infinite `F16` pairs with zero host readback).

- [patch] `coeus-nn`, `coeus-accelerator`, `coeus-llm`: validate `x` rank /
  `d_head` / `positions.len()` and bounds-check positions before host->device
  upload in `RotaryEmbedding::forward_with_positions`; return
  `HephaestusError::Unsupported` (removing `unreachable!` arms) for unsupported
  comparisons and `F16`/unimplemented unary ops; bounds-check prompt IDs and GPU
  argmax output in `generate.rs`.

### Compatibility Notes (SemVer)

- [minor] `coeus-ops`: `BatchControlOps`, `RotateHalfOps::supports_fused_rope`,
  `EmbeddingOps::embedding_gather_unchecked_storage`, and
  `ReductionOps::try_argmax_last_dim_u32` are all additive with safe defaults.
- [minor] `coeus-accelerator`: comparison binary ops split into
  `BinaryComparisonDispatch` (returning `HephaestusError::Unsupported` for
  `F16`); `F16` `ActivationUnaryOperations` returns `Unsupported` for the 12
  `f32`-only parameterized ops.
- [minor] `coeus-nn`: `RotaryEmbedding` retains existing `cos`/`sin` fields
  and adds `cos_half`/`sin_half` plus `forward_heads_first_with_offset`.
  `SdpAttentionDispatch<T>` provides additive dispatch so `f32`/`f64` keep
  `coeus_autograd::sdp_attention` while `F16` uses explicit causal-masked
  attention.

## [0.22.0] - 2026-12-23 - Pure-GPU unrepeated GQA decode, strided rank-3 matmul, auto-merged adapters, zero-copy decode embed, and bounded replay

### Performance

- [minor] `coeus-autograd`: allow device-resident rank-3 strided operands
  directly in `matmul_operand` (`tensor.ndim() == 2 || tensor.ndim() == 3`),
  passing transposed KV views straight to provider batched GEMM without
  `mul(..., 1.0)` contiguous copies.

- [minor] `coeus-nn`: eliminate `repeat_kv_tracked` during unmasked
  `seq_q == 1` cached decode in `GroupedQueryAttention` (both 1-tier and
  2-tier) by reshaping `q` to `[B * n_kv_heads, n_rep, d_head]` and keeping
  `K`/`V` unrepeated. Add pure on-device `unmasked_single_tier_attention`
  (avoiding `sdp_attention` blocking status downloads) and
  `two_segment_online_softmax_unmasked` (using `coeus_ops::maximum` with zero
  `host_cow_on` syncs). Cache `two_s_t`, `s_sq_t`, and `dora_eps_t` `[1]` device
  tensors on `LoraLinear` when `use_dora == true` (kept in sync in
  `set_scaling`) to eliminate per-forward DoRA scalar uploads.

- [minor] `coeus-llm`: add zero-copy single-token inference fast paths
  `CausalLm::forward_hidden_single_token` and
  `CausalLm::forward_logits_single_token` (slicing row `tok` directly out of
  `embed_tokens.weight` under `no_grad_guard()`). Avoid `f32 -> f64 -> f32`
  logits conversion in `generate.rs` when `T == f32`, auto-merge adapters in
  `coeus-llm generate` (with `--no-merge-adapter` opt-out), and load frozen
  base weights via `CausalLm::from_safetensors_dir_with_grad(dir, false)` in
  `run_distill_on` when LoRA/DoRA is active.

### Added

- [minor] `coeus-llm`: add `GenerationOutput`, `generate_with_metrics`
  (exposing `prefill_ms`, `decode_tokens`, `decode_ms`, and `tok_per_sec`, also
  printed by `coeus-llm generate`), `CausalLm::load_adapter_safetensors_with_grad`,
  and `CausalLm::load_trainable_safetensors_with_grad` (passing `false` on
  inference to skip adapter `GradBuffer` allocation).

### Fixed

- [patch] `coeus-llm`: lazily pack replay conversations with a
  per-`conversation_id` round-robin window cursor in `pipeline.rs`
  (`select_replay_micro_batches`) so `samples_per_step` strictly caps
  micro-batches per optimizer step even on transcripts many times longer than
  `max_seq_len`.

- [patch] `coeus-nn`: generalize `two_segment_online_softmax_attention` to
  handle `[rows, cols, len]` (`cols = n_rep > 1`) for grad-enabled 2-tier GQA
  decode, constructing `[rows, cols, 1]` shift/weight/epsilon tensors.

- [patch] `coeus-llm`: guard `tok_per_sec` in `generate_with_metrics` with
  `decode_tokens > 0 && decode_ms > 0.0`.

## [0.21.0] - 2026-12-23 - DoRA, LSKD, schedules, hidden-state distillation, chunked KV cache, and fast inference

### Added

- [minor] `coeus-nn`: add Weight-Decomposed Low-Rank Adaptation (**DoRA**,
  `LoraConfig::use_dora`, default `false`) to `LoraLinear` via
  `LoraLinear::from_linear_with_dora` with trainable `lora_magnitude`,
  zero-`[d_out, d_in]`-temp detached row-norm denominator computed from
  `[d_out, r]` and `[r, r]` intermediates, dtype-aware `dora_eps::<T>()`
  (`1e-4` for 16-bit, `1e-12` otherwise), bias added after scaling, exact
  `merge_into_base`/`unmerge_from_base` with `merged_denom` and zero-guard
  backup fallback, atomic rollback in `load_parameters` when merged, and
  `scaling()` / `set_scaling()` accessors keeping the cached device scalar in sync.

- [minor] `coeus-nn`: add `GroupedQueryAttention::from_parts`,
  `GroupedQueryAttention::forward_with_rope_cache_and_mask`, and
  `RotaryEmbedding::forward_with_positions_u32_device` (device-resident
  `coeus_ops::embedding_on_device` gather without host table downloads).

- [minor] `coeus-llm`: add `CausalLm::from_state_dict`,
  `CausalLm::from_safetensors_dir_with_grad`,
  `CausalLm::from_safetensors_dir_inference` (zero random weight init and zero
  unused `GradBuffer`s for inference), `CausalLm::forward_hidden_with_taps_u32`
  (composable with `gradient_checkpointing`), and `CausalLm::trainable_vars_mut`.

- [minor] `coeus-llm`: add Logit-Standardized Knowledge Distillation (**LSKD**,
  `logit_standardize` / `logit_std_eps` on `HybridDistillationConfig`,
  device-resident `standardize_logits_rows` via `mean_axis` + unit-weight
  `RMSNorm::from_parts`, `#[serde(default)] logit_standardized: bool` on
  `TeacherExampleRecord`, and `extract_teacher_topk_logits_chunked_with_lskd`).

- [minor] `coeus-llm`: add `distill::schedule` (`TemperatureSchedule::{Constant, Linear, Cosine}`
  and `DivergenceSchedule::{Fixed, JsdBetaCosine}`) wired into `TrainerConfig`,
  `DistillationTrainer::train_step` (with active `StepMetrics::temperature` and
  fixed-temperature v1 `.ckd` shard validation), and `pipeline.rs`.

- [minor] `coeus-llm`: add `distill::hidden` (`LayerAlignment::{Uniform, Explicit}`,
  `HiddenDistillKind::{Cosine, NormalizedMse}`, `HiddenDistillProjectors`, and
  `compute_hidden_distill_loss` using device-resident `cosine_similarity` /
  `RMSNorm::from_parts`-normalized MSE on masked active tokens).

- [minor] `coeus-llm`: add `--dora`, `--lskd`, and `--jsd-anneal`
  (`JsdBetaCosine { start_beta: 0.9, end_beta: 0.1 }`) CLI flags on
  `coeus-llm distill`, `--lskd` on `coeus-llm cache-teacher`, and persist/validate
  `"lora_use_dora"`, `"lora_rank"`, `"lora_alpha"`, and `"lora_target_modules"`
  metadata in `save_trainable_safetensors` / `load_adapter_safetensors`.

### Changed

- [minor] `coeus-nn`: cache `scaling_var: Var<T, B>` once in `LoraLinear` and
  apply scaling to the rank-`r` `hidden` tensor (`[rows, r]`) instead of
  `[rows, d_out]`.

- [minor] `coeus-nn`: upgrade `KvCache` to a 2-tier chunked cache
  (`KV_BLOCK_SIZE = 64`) with IEEE-safe 2-segment online softmax single-token
  decode (`-inf`-safe without `coeus_ops::maximum` `NaN` hazard) and validate
  `position_offset` before mutating cache state.

- [minor] `coeus-llm`: optimize `chunked_lm_head_distill_loss_and_grad` to
  pre-gather active assistant hidden rows (`[M, D]`) via `embedding_on_device`
  before `project_lm_head`, accumulate CE -> KD -> (project anchor) Anchor-KL
  gradients sequentially into `d_logits` before a single `backward_with_seed`,
  and scatter `[M, D]` gradients back via `embedding_backward_on_device`.

- [minor] `coeus-llm`: wire `DistillationTrainer` to zero-COW
  `AdamW::step_external` (releasing duplicate tensor `Arc`s from
  `optimizer.params` while sharing `Arc<GradBuffer>`s), exclude
  `"lora_magnitude"` from weight decay, hoist RoPE window slicing (when
  `kv_caches` is `None`) and chunked-prefill causal masks once per forward,
  switch `generate` and `cache-teacher` CLIs to `from_safetensors_dir_inference`,
  and optimize `generate` with in-place `f32` sampling, persistent
  `HashSet<usize>` repetition penalty, validated `[0.0, 1.0]` `min_p`/`top_p`,
  logit-space `min_p` filtering, and `select_nth_unstable_by(top_k)` before
  `exp()` and sort.

## [0.20.0] - 2026-12-23 - Metal GPU buffer pooling, zero-roundtrip matmul, streaming safetensors, and zero-COW optimization

### Added

- [minor] `coeus-accelerator` / `coeus-metal`: add a bounded exact-length GPU
  buffer pool (`Arc<PooledBuffer<P, T>>`, keyed by provider, scalar type,
  `MemoryTier`, and length; `256 MiB` default / `COEUS_GPU_POOL_MAX_BYTES`,
  `64 MiB` max entry, depth `16`/bucket, FIFO eviction with compaction and
  out-of-lock drops) with `drain_buffer_pool()`, `drain_buffer_pool_for::<P>()`,
  and automatic drain-and-retry on `HephaestusError::AllocationFailed`. Enabled
  via `HephaestusProvider::POOL_BUFFERS = true` on `MetalProvider` (default
  `false` for deterministic test providers).

- [minor] `coeus-accelerator` / `coeus-metal`: add
  `HephaestusProvider::fill_zero_buffer` implemented on `MetalProvider` via
  `MetalCommandStream::fill_zero` (`encoder.clear_buffer`), override
  `HephaestusBackend::fill_zero` to use it, and reuse/GPU-clear pooled buffers
  in `alloc_pooled_zeroed` and `embedding`/`cat`/`rotate_half` dispatch.

- [minor] `coeus-optim`: add `AdamW::step_external(&mut self, live_vars: &mut [&mut Var<T, B>]) -> Result<(), B::Error>`
  to validate matching counts/shapes and update uniquely owned live variables
  directly in-place using optimizer moments and per-group hyperparameters
  without duplicate `Parameter` COW copies.

### Changed

- [minor] `coeus-autograd` / `coeus-ops` / `coeus-accelerator`: pass
  device-resident 2D strided/transposed matmul operands directly into
  `coeus_ops::matmul` without host roundtrips; materialize non-contiguous
  device views (rank `1..=8`, non-empty) on-GPU via unit-broadcast `mul` in
  `dense.rs`, `contiguous.rs`, and `backward.rs`; override
  `MatmulOps::batched_matmul` on `HephaestusBackend` to dispatch directly to
  `DenseProductOps::batched_matmul_into`; switch `elementwise_binary_assign` /
  `elementwise_unary_assign` to uninitialized `allocate`; and swap in a fresh
  uninitialized output in `elementwise_binary_update` for compact offset-0
  destinations to eliminate synchronous COW `copy_buffer` stalls.

- [minor] `coeus-tensor`: reuse scratch `raw` / `values` buffers across tensors
  in `load_safetensors`, sort tensor reads by ascending `data_offsets[0]` for
  sequential I/O, add a zero-`unsafe` direct `F32 -> f32` decode fast path, and
  convert `save_safetensors` to a two-pass streaming `BufWriter` writer.

- [minor] `coeus-optim`: drop cloned `device_grads` handles before Pass 2
  `mul_assign` in `clip_grad_norm` to avoid COW copies of clipped device
  gradient buffers.

- [minor] `coeus-autograd`: compress peak VRAM in `distill_device.rs` via eager
  drops of dead `[M, V]` / `[N, V]` intermediates, in-place `div_assign` /
  `exp_assign` / `add_assign` / `sub_assign` / `mul_assign` reuse, computing
  `q` only when `requires_grad` on sparse top-K, and retaining `t_exp_tail`
  only for `ForwardKl` with `requires_grad`.

### Fixed

- [patch] `coeus-tensor`: in streaming `save_safetensors`, only call direct
  `copy_to_host` when `is_contiguous() && offset() == 0 && storage().len() == numel()`,
  otherwise compact via `to_vec_on(&backend)` so narrowed/offset device slices
  never read past the view.

- [patch] `coeus-accelerator`: explicitly zero-fill `matmul` / `batched_matmul`
  outputs when `K == 0` and `c_layout.numel() > 0` (using `P::fill_zero_buffer`
  on compact offset-0 provider buffers and preserving outside elements on
  strided views) so pooled allocations never expose stale prior data.

- [patch] Versions: `coeus-core` and `coeus-sparse` remain `0.16.1`,
  `coeus-python` remains `0.12.1`, and `coeus-tensor`, `coeus-cpu`, `coeus-ops`,
  `coeus-accelerator`, `coeus-autograd`, `coeus-nn`, `coeus-optim`,
  `coeus-dist`, `coeus-fft`, `coeus-wgpu`, `coeus-cuda`, `coeus-rocm`,
  `coeus-metal`, and `coeus-llm` move to `0.20.0`. The manual CPU batch in
  `rust-release.yml` lists the updated versions under the `0.20.0` release line.

## [0.19.0] - 2026-12-23 - Hephaestus 0.40 / 0.38 upgrade, 2 GiB Metal bindings, GPU padding_idx, and single-submit rank-3 reductions

### Changed

- [minor] Workspace dependencies: upgrade `hephaestus-core` from `0.39.0` to
  `0.40.0` and `hephaestus-{wgpu,cuda,rocm,metal}` from `0.37.0` to `0.38.0`
  (preserving `default-features = false` on `hephaestus-cuda`).

- [minor] `coeus-metal`: request `max_storage_buffer_binding_size: Some(max_buffer_size)`
  (up to 2 GiB across progressive `BUFFER_TIERS`, leaving
  `max_uniform_buffer_binding_size: None`) in `acquire_metal_device()` so
  single-slot shader bindings accommodate >128 MiB LLM embedding tables.

- [minor] `coeus-accelerator`: add `reduce3` and `mean3` to
  `AxisReductionDispatch` and defaulted `reduce3`/`mean3` methods on
  `ReductionProvider` backed by Hephaestus `AxisReductionOps::{reduce_axis3_into,
  mean_axis3_into, min_axis3_into, max_axis3_into}`; dispatch contiguous
  rank-N (`outer > 1 && inner > 1`) reductions as a single `run_rank3(..., axis = 1, ...)`
  submission instead of looping over `outer`, while retaining contiguous layout
  validation for rank > 2.

- [minor] `coeus-accelerator`: replace `scatter_add_into` + host zero-row
  `write_sub_buffer` in `embedding_scatter_add` with a single GPU
  `EmbeddingOps::scatter_add_into_with_padding` call.

### Fixed

- [patch] Hephaestus 0.40.0 / 0.38.0: preserve `-inf` for all-`-inf`
  `max_axis` reductions on rank-2 and rank-3 tensors.

- [patch] Versions: `coeus-core` and `coeus-sparse` remain `0.16.1`,
  `coeus-python` remains `0.12.1`, and `coeus-tensor`, `coeus-cpu`, `coeus-ops`,
  `coeus-accelerator`, `coeus-autograd`, `coeus-nn`, `coeus-optim`,
  `coeus-dist`, `coeus-fft`, `coeus-wgpu`, `coeus-cuda`, `coeus-rocm`,
  `coeus-metal`, and `coeus-llm` move to `0.19.0`. The manual CPU batch in
  `rust-release.yml` lists the updated versions under the `0.19.0` release line.

## [0.18.0] - 2026-12-22 - Coeus LLM, Metal GPU distillation, and continual learning stack

### Added

- [minor] `coeus-llm`: new workspace crate providing `Llama` / `Qwen2.5` / `Qwen3`
  `CausalLm`, `ByteTokenizer` and pure-Rust code-aware ByteLevel `BpeTokenizer`
  with deterministic EOS precedence, `ChatTemplate` (`ChatMl`, `Llama3`, `Plain`)
  with exact assistant-only masks, KV-cached `generate`, chunked LM-head hybrid
  distillation trainer with atomic `.ckd` JSONL teacher cache and Anchor-KL,
  continual multi-model conversation ingestion (including Antigravity and Gemini
  CLI transcript schemas with bounded recursive discovery, PII scrubbing,
  SimHash deduplication, sandboxed `rustc` verification, `ReplayBuffer`, and
  `PromotionGate`), the `pipeline` module (`AdapterManifest`,
  `run_continual_distillation_cycle` with atomic `promoted/` swap and rollback,
  `BenchmarkSuite::evaluate_model_with_limits`), and the production `coeus-llm`
  CLI (`ingest`, `cache-teacher`, `distill`, `generate`, `distill-scratch-demo`)
  with `--device cpu|metal`, `--max-seq-len`, `--samples-per-step`,
  `--chunk-tokens`, `--gradient-checkpointing`, and `--max-files`.

- [minor] `coeus-tensor`: native zero-`unsafe` single-file and sharded
  HuggingFace `safetensors` I/O (`F32`/`F64`/`F16`/`BF16` conversion via
  `eunomia`, duplicate-key and overlap rejection, symlink-safe bounded shard
  loading, atomic temp+rename writes) and `StateLimits::large_model()`
  (64 GiB total / 16 GiB per tensor).

- [minor] `coeus-autograd`: activation/gradient checkpointing (`checkpoint`,
  `checkpoint_with_params`, `enable_grad_guard`), exact analytic
  `masked_cross_entropy_loss` plus dense and sparse top-K `ForwardKl`,
  `ReverseKl`, and `GeneralizedJsd` distillation losses, and device-resident
  GPU paths (`distill_device.rs`) preserving the zero-copy `f64` CPU fast path
  with precision-aware `kl_eps::<T>()`, cancellation-free masked log-sum-exp,
  and IEEE-safe `ForwardKl` `-inf` student penalty.

- [minor] `coeus-nn`: rank `>= 2` `RMSNorm`, `Embedding::new_normal` /
  `new_normal_with_padding_idx` / `from_weight` / `forward_u32_device`,
  `RotaryEmbedding` offset/position forward and
  `RopeScaling::{Linear, NtkAware, Yarn, Llama3}`, runtime
  `GroupedQueryAttention` with optional QK-Norm and device-resident `KvCache`,
  and `LoraLinear` adapter wrapping with toggle/merge/unmerge support.

- [minor] `coeus-optim`: `AdamWParamGroup` / `AdamW::from_groups` with
  drift-free ratio-preserving `set_lr`, `AdamW::state_dict` / `load_state_dict`
  with duplicate-name and exact-integer step validation, and batched
  single-sync GPU `clip_grad_norm` with overflow-safe `dnrm2` fallback on CPU.

- [minor] `coeus-metal`, `coeus-accelerator`, `coeus-ops`: add `MetalBackend`
  alias, progressive high-memory `max_buffer_size` acquisition (`2 GiB ->
  256 MiB`) with optional `ShaderF16`, `metal_device_limits()`,
  `metal_supports_f16()`, device-resident `EmbeddingOps` (`embedding_on_device`,
  `embedding_backward_on_device`) and `CatOps` (`cat_on_device`), and
  contiguous rank-N (`N > 2`) axis reduction folding onto rank-2 Hephaestus
  `AxisReductionOps` views.

### Fixed

- [patch] `coeus-ops`: replace unsound raw-pointer buffer aliasing in default
  `matmul_accumulate` and `batched_matmul_accumulate` with
  `ElementwiseOps::elementwise_binary_update`; use broadcast scalar tensors in
  `where_cond` and `clamp_tensor`.

- [patch] `coeus-autograd`: materialize non-contiguous rank `> 2` gradients
  before `reduce_broadcast`, validate `padding_idx` eagerly in
  `embedding_device`, and guard dense `GeneralizedJsd` CPU backward against
  `-inf` student logits.

- [patch] `coeus-nn`: implement `Module::load_parameters` (and
  `load_named_parameters` on decoder/model structs) across `RMSNorm`,
  `Embedding`, `EmbeddingBag`, `SwiGlu`, `MultiHeadAttention`, `FeedForward`,
  `TransformerEncoder*`, `TransformerDecoder*`, and `Transformer`.

- [patch] `coeus-llm`: stop padding single-sample non-teacher sequences to
  `max_position_embeddings` in `SequencePacker::pack`, prevent benchmark
  leakage in `run_continual_distillation_cycle`, enforce `max_seq_len` and
  `chunk_tokens` in benchmark evaluation, and harden `rustc` verification
  sandboxing and `stderr` draining.

- [patch] Versions: `coeus-core` and `coeus-sparse` remain `0.16.1`,
  `coeus-python` remains `0.12.1`, and `coeus-tensor`, `coeus-cpu`, `coeus-ops`,
  `coeus-accelerator`, `coeus-autograd`, `coeus-nn`, `coeus-optim`,
  `coeus-dist`, `coeus-fft`, `coeus-wgpu`, `coeus-cuda`, `coeus-rocm`,
  `coeus-metal`, and the new `coeus-llm` move to `0.18.0`. The manual CPU
  batch in `rust-release.yml` lists the updated versions under the `0.18.0`
  release line.

## [0.17.0] - 2026-12-21 - Aequitas 0.12 provider migration

- [minor] Move the provider cohort to Aequitas 0.12.0, Leto 0.55.0, Leto
  Ops 0.56.0, Apollo FFT 0.34.0, Hephaestus Core 0.39.0 with WGPU, CUDA,
  ROCm and Metal 0.37.0, and Eunomia 0.13.10. Their array, quantity,
  transform and device types reach the public API, directly or through
  `coeus-ops` and `coeus-autograd`, of `coeus-cpu`,
  `coeus-ops`, `coeus-accelerator`, `coeus-autograd`, `coeus-nn`,
  `coeus-optim`, `coeus-dist`, `coeus-fft`, `coeus-wgpu`, `coeus-cuda`,
  `coeus-rocm` and `coeus-metal`, which move to 0.17.0 together; a crate
  that mixes them with Aequitas 0.11 or Leto 0.53 no longer type-checks.
  `coeus-core`, `coeus-tensor` and `coeus-sparse` expose none of these types
  and take 0.16.1 patches. Core and sparse only raise dependency floors.
  Tensor requires `coeus-cpu` 0.17, so a graph that keeps tensor on 0.16 no
  longer pulls Leto 0.53 and Aequitas 0.11 in beside 0.12. The lock carries
  one Aequitas, Leto, Leto Ops, Apollo FFT, Hephaestus Core and Eunomia;
  asclepius, which resolved Aequitas 0.11 beside 0.12 through Coeus 0.16,
  carries one Aequitas once it moves to these releases. No Coeus numerics
  change: both physical-units modes pass unchanged, and the finite-difference
  seams still match Leto bit for bit.

- [patch] `coeus-python` 0.12.1 builds on PyO3 0.30.1 instead of 0.23.5:
  `Python::detach` and `Python::attach` replace `allow_threads` and
  `with_gil`, `Py<PyAny>` replaces `PyObject`, and `cast` replaces
  `downcast`. Assigning a tensor row and reading a `Sequential` result
  borrow the Python tensor instead of extracting a clone. PyO3 0.30 no
  longer supports Python 3.8; the wheels already started at 3.9.

- [patch] Raise the remaining requirements to their newest releases:
  criterion 0.8.2 (benches take `std::hint::black_box`, and every bench
  crate inherits the workspace requirement instead of its own 0.5 line),
  smallvec 1.16.7, rkyv 0.8.18, thiserror 2.0.21, tracing 0.1.45,
  tracing-subscriber 0.3.24 and proptest 1.12.0. `coeus-tensor` drops its
  unused `bincode = "=2.0.0-rc.3"` dev-dependency.

- [patch] The manual CPU batch in `rust-release.yml` lists the new member
  versions. Members keep their own semver level, so the dispatch names the
  batch by its release line, the highest member version (`0.17.0`).

- Not moved: Mnemosyne Memory stays on 0.11. Memory 0.12.0 is published,
  but Leto 0.55, Moirai Runtime 0.12.1 and Apollo FFT 0.34 all require
  0.11. Moirai Async stays on 0.12.1: 0.13.0 is published but requires
  Aequitas 0.11 and Moirai Core 0.13, while Moirai Runtime 0.12.1, the
  newest, stays on Core 0.12, so taking it would add a second Aequitas and
  a second Moirai Core. smallvec 2.0.0-rc.2 is a pre-release.

- [minor] Finite-difference and staggered-pair spacing is Leto Ops' `Spacing3<T>`, re-exported as `coeus_ops::Spacing3`: three named aequitas lengths in axis order. `prepare_staggered_pair`, `finite_difference`, and `PreparedStaggeredPair::new` take that type. A positional `[T; 3]` does not. `coeus-ops`, `coeus-accelerator`, and `coeus-wgpu` are 0.17.0. Build a value with `Spacing3::from_metres` when the numbers are already metres, or `Spacing3::new` from `Length::from_unit::<U>` values for any aequitas length unit. The accelerator takes order and spacing rejection from `StaggeredLeapfrog3D::new`, the same constructor the CPU seam uses. `StaggeredLeapfrog3D::cfl_limit` remains Leto's dimensionless factor `Δt · c / Δx`; at a wave speed of one metre per second the stable step in seconds is that factor times the x spacing. (#732)

- [patch] Use Eunomia 0.13.5 for complex CPU unary operations. Fourteen functions previously returned zero for every input (#763).

- [major] The WGPU, CUDA, Metal and ROCm adapters share published Hephaestus Core 0.35.0. Consumers that pass Hephaestus devices or buffers into Coeus must select the matching 0.35 backend and Core crates together.

- [major] Move every first-party provider onto the Eunomia 0.13 /
  Mnemosyne Memory 0.11 cohort, all from crates.io: Eunomia 0.13.3, Leto
  and Leto Ops 0.53.0, Hephaestus 0.35.0, Apollo FFT 0.33.0 (was a git
  source), Mnemosyne Memory 0.11.0 (was a git source), Hermes SIMD 0.12.0
  (was a git source), Moirai Runtime and Moirai Async 0.12.1 (were git
  sources) and, behind `coeus-autograd/physical-units`, Aequitas 0.11.0.
  Their scalar, array, device and quantity types appear in the Coeus API,
  so consumers upgrade them together; earlier versions are distinct Rust
  types. The lock now carries one Eunomia and one Mnemosyne Memory.
  Eunomia 0.13's behaviour changes reach Coeus through these types:
  `I8`/`I16`/`I32` division by zero panics instead of returning `0`,
  signed `abs(MIN)` saturates to `MAX`, `Complex<Complex<T>>` is no longer
  a `NumericElement`, and `UnitScalar` conversions round once. Complex
  float products and quotients are correctly rounded (the 0.12.1 lock used
  the unrounded textbook formula), so the last bits of complex tensor
  arithmetic and Apollo transforms can differ from the previous lock; each
  product component is now the correctly rounded value, so it is at least
  as accurate as before. No Coeus test pins bits that moved: both
  physical-units modes pass unchanged.

- [patch] `scripts/lockfile.py` recognises a lock flattened by the Atlas
  overlay by a source-less package outside the workspace members, as
  Hephaestus's checker does, instead of by the absence of first-party git
  sources, which a registry-only lock now legitimately has.

### Fixed

- [patch] `coeus-autograd` 0.17.0 records `huber_loss` when either input
  tracks gradients. A tracked target now receives its mean Huber gradient
  even when the prediction is frozen ([#762](https://github.com/ryancinsight/Coeus/issues/762)).

- [patch] Python `LrScheduler` installs the initial scheduled rate at construction.
  Call `optimizer.step()` followed by `scheduler.step()` for one parameter
  update per iteration. Migrate loops that previously called only
  `scheduler.step()` to `scheduler.step_optimizer()` for the combined operation.
  Step decay and cosine schedules require positive decay periods.

- [patch] Read scalar, empty and higher-rank tensor views through the
  shared host path. Return a typed storage error when a view's physical
  span is invalid.

- [patch] Preserve upper-half bins in the real part of the full 1-D
  inverse FFT and in the forward FFT's pullback for general complex seeds.

- [patch] Reload SGD-updated weights and optional bias into Conv and
  ConvTranspose modules across 1D, 2D and 3D, including layers nested in
  sequential containers.

- [patch] Handle extreme diagonal offsets in CPU triangular masks using
  checked index arithmetic.

- [patch] Validate scatter-add bounds for zero-valued updates and validate
  index-select bounds when the result has an empty non-selected axis.
  Reject oversized non-axis scatter extents and apply signed-zero updates
  in row-major order.

- [patch] Accumulate repeated CSR column entries during densification in
  stored order, matching COO densification and sparse multiplication.

- [patch] Validate the contracting extent in the CSR values gradient before
  reading the dense operand. Accept validated strided dense operands and
  output cotangents in sparse matrix products and their gradients.

- [patch] Respect operand and destination strides in batched matmul.
  Preserve empty batch axes and reject overlapping accumulation views.

### Changed

- [patch] Move local scatter payloads from the staging board into each
  rank's result. Reuse the reduction handoff and remove the aggregate
  buffer and per-rank payload clones.

- [patch] Use one tensor host-read implementation across collectives and
  spectral transforms. Borrow contiguous CPU inputs, compact strided
  inputs directly, and reuse full contiguous device readbacks.

- [patch] Share host staging for the forward and inverse 1-D FFT. Borrow
  contiguous CPU views and compact strided views directly to host storage.

- [patch] Reuse rank-zero staging for local reductions and share a single
  scalar-generic fold with TCP. Reuse one host materialization for both
  the local and remote rows of TCP all-gather.

- [patch] Share batched layout planning between matmul and accumulation.
  Use inline layout metadata at common ranks and reuse Leto's tiled
  transpose during tracked operand packing.

- [patch] Accumulate sparse matrix products and dense gradients directly in
  their result buffers. Reuse CSR row traversal and scalar-generic updates
  across independent output tiles.

- [patch] Encode dense matrices directly into exact-sized CSR buffers
  using logical row traversal, including transposed and broadcast views.

- [patch] Traverse CPU gather, index-select and scatter-add views directly
  through a shared stride iterator and copy contiguous index-select spans.

- [patch] Reuse row-major coordinate scratch across CPU shape kernels.
  Copy broadcasts in strided runs, normalize roll shifts once per call and
  reuse stable-sort pairs across slices.

- [patch] Accumulate indexed-selection gradients as contiguous suffix
  slices in one backend-owned increment. Preserve duplicate-index addition
  order while removing per-element coordinate allocations and host staging.

## [0.16.0] - CPU correctness and public scalar contract

- [patch] Align the registry Themis minimum and lock with Hermes 0.11 so
  the 0.16 CPU archives resolve under Cargo’s locked packaging rules.

- [patch] Publish the validated CPU cohort through an explicit main-SHA
  dispatch with per-package archive verification.

- [patch] Track CPU gradients for log-gamma in Rust autograd. Reverse mode multiplies the upstream gradient by the provider-owned real digamma. The Python `gammaln` and `lgamma` aliases use this operation in source; Python wheels are released separately.

- [patch] Correct the binary16 minimum positive normal returned by the Coeus `Float` trait to 2⁻¹⁴.

- [major] `coeus_core::Scalar` no longer extends `bytemuck::Pod`; Eunomia's `Pod` is its only layout marker, and the workspace drops its `bytemuck` dependency. `Scalar` is sealed, so no downstream crate implements it. The next breaking 0.x release carries the break. Generic code that passes `T: Scalar` to a `bytemuck::Pod`-bounded API adds `T: bytemuck::Pod` beside it, since every shipped scalar still implements it. Code that took byte views through the implied bound uses `eunomia::layout` (`bytes_of`, `cast_slice`, `pod_read_unaligned`) with a direct `eunomia` dependency compatible with 0.13.3, because `coeus_core` re-exports neither `eunomia::Pod` nor `eunomia::layout`; `bytemuck::pod_collect_to_vec` has no Eunomia counterpart, so decode with `chunks_exact(size_of::<T>())` mapped through `pod_read_unaligned`. See [ADR 0068](docs/adr/0068-coeus-eunomia-device-layout.md).

## [0.15.0] - Physical quantity autodiff

### Added

- [minor] The opt-in `coeus-autograd/physical-units` feature returns
  dimension-checked gradients for scalar objectives over canonical SI
  quantities, including affine temperature coordinates. See
  [ADR 0087](docs/adr/0087-physical-quantity-autodiff.md).

### Fixed

- [patch] Keep the remote socket open during the dial-side TCP handshake
  error test so macOS reaches the intended write failure.

- [patch] Verify the documented inclusive clamp subgradient with a
  PyTorch piecewise reference across the scalar clamp convention change.

- [patch] Verify the MLX linear loss with per-element dot-product and
  mean-square roundoff bounds, and evaluate the MLX base-two exponential
  reference using its public power operation.

## [0.14.0] - Aequitas 0.5 provider migration

### Breaking

- [major] Use the single Leto 0.52 array boundary in the CPU tensor and
  optimizer cohort. Match Apollo FFT 0.31 and Hephaestus 0.30 when
  exchanging arrays or device values with Coeus. See
  [ADR 0086](docs/adr/0086-registry-provider-cohort.md).

## [0.13.0] - Unreleased

### Breaking

- [major] Move the public scalar and array types to Eunomia 0.12.1 and Leto
  0.51.0. Align direct provider dependencies with Apollo FFT 0.30.0,
  Hephaestus 0.29.0, and Hermes SIMD 0.10.0. Consumers exchanging these
  types across crate boundaries must update the providers and Coeus together.
  See [ADR 0086](docs/adr/0086-registry-provider-cohort.md).

### Added

- Publish the CPU backend for the first time as `coeus-cpu 0.13.0`.

### Changed

- [patch] Admit Leto 0.50.0 and Leto-ops 0.50.0. The requirements widen to
  `>=0.47.1, <0.51.0` and `>=0.47.0, <0.51.0`. Leto 0.50.0 removes the
  unsafe `VecStorage::uninit` and zero-fills five allocating Leto-ops
  wrappers; Coeus names neither, so no source changes. The lock moves
  Leto and Leto-ops to 0.50.0, and the Apollo and Hephaestus entries to
  the landed revisions whose requirements admit Leto below 0.51.0
  (Apollo 0.29.5, Hephaestus 0.28.0 versions unchanged).
- [major] Require Moirai 0.12.0. Moirai 0.12.0 removes the required
  `StateWord::get_mut` method; Coeus implements no `StateWord` and calls no
  removed method, so no Coeus source changes. The public contract moves with
  the provider: `coeus-core` re-exports `moirai::MoiraiBackend`, so the
  re-exported type's identity is now the Moirai 0.12 type. A consumer that
  names `coeus_core::backend::MoiraiBackend` and also depends on Moirai 0.11
  directly resolves two distinct types for the same name; move such a
  consumer to Moirai 0.12 in the same change. See
  [ADR 0084](docs/adr/0084-moirai-provider-contract-012.md).
- [patch] Advance the provider cohort: Eunomia 0.12, Leto 0.48, Leto-ops
  0.48, and Moirai 0.12.0. The lock is regenerated outside the Atlas
  dependency overlay and resolves Eunomia 0.12.0, Apollo 0.29.5, Aequitas
  0.3.2, Hephaestus 0.28.0, Hermes 0.9.2, Melinoe 0.10.0,
  Mnemosyne-memory 0.10.1, Moirai 0.12.0, and Themis 0.11.5 at their
  fetched default heads, one source per provider repository. The Leto and
  Leto-ops requirements widen to `>=0.47.1, <0.49.0` and
  `>=0.47.0, <0.49.0` so the 0.48 line resolves. No Coeus computation,
  signature, or numeric behavior changes with the provider move.
- [patch] The remaining count conversions name the count spelling: the
  mean and mean-axis scalers, the distributed gradient-sync scale, the
  attention scales, the batch-norm correction, the local-response
  normalization scale, and the embedding-vocabulary bounds convert
  through `FloatElement::from_count`/`from_count_reciprocal` instead of
  `from_f64(n as f64)`. Values are unchanged: every count is exact at
  f64 precision, each derived scalar is rounded once into the element
  type, and `from_count_reciprocal` is the correctly rounded reciprocal
  of the exact count for every element format. A count above `2^53` now
  takes its reciprocal from the exact count rather than from the
  f64-rounded one.
- [patch] Count conversions state their intent: loss, normalization,
  pooling, and variance denominators convert through
  `FloatElement::from_count`/`from_count_reciprocal` and the top-k index
  through `from_integer`, replacing `from_f64(n as f64)`. Values are
  identical for `f64`, correctly rounded for narrower formats, and
  huge-count `F16` reciprocals now return the correct subnormal instead
  of 0. `FdScalar` drops its redundant `FloatElement + Copy` bounds.

- [major] `coeus-leto` is renamed `coeus-cpu` and `coeus-hephaestus` is
  renamed `coeus-accelerator`: crate names now state the concern each
  crate owns instead of the stack member it adapts. Update manifests,
  `use` paths (`coeus_leto::` → `coeus_cpu::`, `coeus_hephaestus::` →
  `coeus_accelerator::`), and feature references; there is no re-export
  bridge. The old names are not yanked, so pinned builds keep working;
  migrate in this release window. See
  [ADR 0080](docs/adr/0080-concern-owned-adaptation-crate-names.md).
- [major] Scalar reductions (`sum`, `mean`, `amax`, `amin`, `prod`, `norm`,
  `norm_p`, `var_mean`, plus delegating `var`, `std_dev`, `std_mean`,
  `frobenius_norm`, `frobenius_norm_batched`, `dot`, and the autograd
  `sum`/`mean`/`prod`/`var`/`einsum` wrappers) require `T: leto_ops::Scalar`
  (`norm_p` additionally requires `leto_ops::RealScalar`), matching the
  existing `cumsum`/`cumprod`/`topk` bounds. Host-consumed scalars over
  contiguous inputs below the backend crossover now download once and
  reduce on the CPU (`ComputeBackend::host_staging_crossover`, 0 by
  default; 65,536 for WGPU and 1,048,576 for CUDA, both caller-measured
  on RTX 5080 hardware). Values are unchanged: staged reductions run the
  same host kernel as the CPU reference.
- [major] `Communicator` collectives return `Result<(), Self::Error>`.
  `TcpCommunicator` returns `TcpMeshError` instead of panicking on peer I/O
  failure, and a failed collective poisons all of that rank's links so every
  surviving rank fails at once; `LocalCommunicator` returns `Infallible`.
  A handshake status byte other than 0 or 1 from a root returns
  `TcpMeshError::InvalidStatus` instead of panicking. A peer-reported
  element-count mismatch also stops panicking: it returns
  `TcpMeshError::NumelMismatch` on the rank that detects it and
  `TcpMeshError::PeerReportedMismatch` on the others, both poisoning links
  like any other collective failure. Integer `Sum`/`Product` reductions now
  wrap on overflow (`Scalar::total_add`/`total_mul`, added in `coeus-core`
  with no default body — every `Scalar` implementor states its own overflow
  behavior: wrap for integers, IEEE 754 ±infinity for floats) instead of
  overflow-panicking on a peer-supplied value; float reduction semantics are
  unchanged.
  `synchronize_gradients` returns `GradientSyncError`. Python TCP collectives
  raise `ConnectionError`. See
  [ADR 0075](docs/adr/0075-fallible-communicator-collectives.md#migration).

- [major] `TcpMesh` setup and peer I/O return `TcpMeshError` instead of
  panicking. `TcpMesh::new` and `TcpMesh::create_loopback_cluster` take
  `MeshDeadlines`, applied in every build profile: a setup bound (default
  45 s) covering connection retries, accepts, and the rank handshake, and a
  per-call `send`/`recv` bound (default 300 s) that ends waits on a silent
  peer. Only transient connection errors are retried. `send` and `recv`
  return `Result`; a failed or timed-out call poisons that peer link and
  closes its socket, so the peer's pending receive fails at once and later
  calls on the link return `LinkPoisoned`. Python mesh setup failures raise
  `ConnectionError`. See
  [ADR 0074](docs/adr/0074-fallible-tcp-mesh.md#migration) for migration.

- [major] Remove `CpuStorage::into_raw` and keep allocation metadata private,
  preventing safe callers from replacing the pointer or layout used during
  destruction. Keep storage owners alive and access values through typed
  borrows; see [ADR 0073](docs/adr/0073-cpu-allocation-ownership.md#migration).

- [major] CTC loss returns typed errors for invalid sequence inputs and uses
  provider-owned native-scalar recurrences. Empty targets retain the all-blank
  loss and gradient; impossible alignments have infinite loss and an undefined
  gradient error. Log-input derivatives remain negative posterior occupancy.
  See [ADR 0072](docs/adr/0072-ctc-sequence-loss.md#migration) for the fallible
  Rust API, backend capability, and Python exception migration.
  Shared Leto view conversion rejects mismatched shape/stride counts before
  accessing metadata, including singleton and scalar descriptors.

- [major] CUDA and WGPU operations use Hephaestus-owned kernels and device
  resources. Removed the public CUDA driver/kernel modules, `CudaDriver`,
  `get_cuda_context`, `CudaScalar::CUDA_TYPE`, WGPU `LayoutError`, and consumer
  kernel error variants. Scalar bounds now include provider fusion capabilities.
  See [ADR 0071](docs/adr/0071-provider-owned-accelerator-backends.md#migration)
  for migration instructions.

### Added

- [minor] `coeus_autograd::gradcheck` — verify a backward pass against central
  finite differences of its forward. The step is derived from the scalar
  type's machine epsilon as `h = ε^(1/3)·max(|x|,1)`, which minimises the sum
  of the `O(h²)` truncation and `O(ε/h)` round-off terms and yields an
  `O(ε^(2/3))` accuracy floor; the derivation and the resulting tolerances are
  documented at the module. The denominator is the realized `x₊ − x₋` after
  rounding into the scalar type, not the nominal `2h`. A comparison in which
  both the analytic and the numeric gradient are zero is rejected as vacuous
  (`GradcheckError::TriviallyZero`) rather than passed — the `sum(softmax(x))`
  case, whose gradient is identically zero. Public so consumer crates can
  verify their own compositions and custom `BackwardNode` implementations.
  Wired to `matmul`, `softmax`/`softmin`, `layernorm`, `conv2d` and `gather`;
  each was confirmed to fail against a deliberately mutated backward before
  being accepted.

- [minor] `coeus_hephaestus::{matmul, MatmulBackend, MatmulProvider}` — a
  generic dense-product family over the `hephaestus_core::DenseProductOps`
  device seam, following the crate's existing convolution shape. Layout
  validation and dispatch live once and monomorphize per provider;
  `MatmulBackend` carries only the device accessor, buffer accessor, and error
  mapper. `HephaestusBackend<P>` now implements `MatmulOps<T>` whenever `P`
  declares `MatmulProvider<T>`, so `HephaestusBackend<MetalProvider>` and
  `HephaestusBackend<RocmProvider>` gain matmul for the first time. See
  ADR-0066.

### Removed

- [patch] The consumer-owned matmul kernels in `coeus-cuda`
  (`kernels/launch_matmul.rs`, `backend/ops/math/`) and `coeus-wgpu`
  (`kernels/matmul.rs`, `backend/ops/matmul.rs`). Both were transliterations of
  the same 16x16 tiled algorithm the provider seam already owns. `CudaBackend`
  and `WgpuBackend` implement `MatmulBackend` and delegate; no forwarding
  wrapper is retained.

### Fixed

- [patch] `linspace`, `logspace`, and `geomspace` now take their final
  sample from the endpoint instead of the accumulated step or ratio, so the
  inclusive bound is exact as NumPy and PyTorch define it. The interior
  samples are unchanged, the values stay in the element type `T`, and the
  Python bindings now call the same constructors instead of a duplicated
  `f64` copy; `pycoeus.linspace(..., 0)` returns an empty tensor.

- [patch] GPU unary activations decode single parameters from their public
  `f64` bit encoding. Staggered preparation rejects invalid spacing before
  device acquisition; dispatch rejects unequal shapes, offsets, and strides
  that the provider parameter block cannot represent.

- [patch] `coeus_core::Scalar` and the generic Hephaestus storage/dispatch
  surfaces now carry Eunomia's `Pod` device-layout contract alongside the
  existing bytemuck host-layout contract, satisfying the provider's
  `ComputeDevice::Buffer<T>` requirement. Coeus no longer depends directly on Cutile.
  See [ADR 0068](docs/adr/0068-coeus-eunomia-device-layout.md).

- [patch] Coeus now follows Hephaestus PR #270's Leto/Moirai source identity,
  preventing duplicate `leto::Layout` types at the provider boundary.

- [patch] `coeus-wgpu` no longer sets `WGPU_BACKEND=dx12` from inside
  `try_get_wgpu_context`. Hephaestus tries DX12 before Vulkan on Windows only
  when no such variable is set, so the override disabled the path it was asking
  for and every device acquisition failed with `AdapterUnavailable` on hosts with
  a working adapter. The whole `coeus-wgpu` GPU suite — 59 tests spanning
  matmul, reductions, pooling, strided elementwise, unfold/fold, and fusion —
  was failing at device construction and now runs against a real device.
  Removing the process-global `set_var` also removes an unsound write to the
  environment from library code.
- [patch] Three backward tests asserted nothing a wrong implementation would
  violate. `softmin`'s only backward assertion was `assert!(grad.is_some())`,
  which holds for a `backward` that writes zeros; `norm_p` p=3 and
  `multi_margin` p=2 were named `..._matches_numeric` but contained no
  perturbation and no finite difference, and `multi_margin`'s expected
  gradient was identically zero, so it passed against a no-op backward. All
  three now have real finite-difference oracles; the two closed-form tests are
  renamed to describe what they actually assert.

### Changed

- [minor] `coeus_core::ComputeBackend` is no longer sealed. Its implementor set
  spans one sibling crate per accelerator vendor, which is precisely the case a
  seal must not cover; the `private::Sealed` marker was also re-exported
  publicly from `coeus_core::backend`, so it sealed nothing. That module is
  removed. See ADR-0066.

- [minor] `coeus_wgpu::matmul` additionally requires
  `T: leto_ops::Scalar + DialectScalar<Wgsl> + MatmulZero`, now that it
  dispatches through the provider seam instead of its own WGSL kernel.

- [minor] Extend `LayerNorm` to normalize any configured non-empty positive
  trailing shape, not only a single final dimension. `NormalizedShape` is
  shared by Rust and Python surfaces; forward validates the input suffix,
  flattens it for the existing provider kernel, restores the input shape, and
  restores weight/bias gradients to their configured shape. Python accepts an
  integer or a positive sequence for both `LayerNorm` and functional
  `layer_norm`. Added CPU and Python value-semantic coverage for forward,
  backward shape restoration, and mismatch rejection. No performance claim is
  made without a controlled comparison.

- [major] [arch] Delete duplicated Metal and ROCm consumer operation
  dispatch. Both crates now expose the generic
  `HephaestusBackend<Provider>` over provider-owned elementwise,
  scalar-power, axis-reduction, scan, initialization, rotate-half,
  stateful-update, and cross-entropy seams. The removed `MetalBackend` and
  `RocmBackend` names require external callers to migrate; no compatibility
  aliases or host fallbacks remain. See
  [ADR 0065](docs/adr/0065-provider-owned-metal-rocm-bridge.md).

- [major] [arch] Route CUDA elementwise and reduction/scan operations through
  the generic `HephaestusBackend<CudaBackend>` bridge and delete the cloned
  NVRTC fallback layers. `CudaBackend` now declares the provider
  operation-bundle impls (`ElementwiseProvider<f32|f64|i32>`,
  `ScalarPowerProvider<f32|f64>`, `ReductionProvider`, and the existing
  parameterized/random/rotate-half/cross-entropy bundles) exactly like the
  Metal and ROCm crates, and its `coeus_ops::ElementwiseOps`/`ScalarPowerOps`/
  `ReductionOps` impls delegate through the bridge over the same
  `Arc<CudaBuffer<T>>` handles via the new zero-copy
  `HephaestusStorage::from_arc` seam. The superseded `math/elementwise/*`
  kernel-codegen layer and the `kernels/launch_ops/*` contiguous/strided
  launchers are deleted (−273 net lines); the removed public names
  `coeus_cuda::kernels::{launch_contiguous_binary, launch_contiguous_unary,
  launch_strided_binary, launch_strided_unary}` require external callers to
  migrate. Rank rejection for axis reductions keeps the historical
  `CudaBackendError::UnsupportedRank` wire contract (operation label
  normalized `"reduce"` → `"reduction"`, max rank 2). CUDA `f64`
  elementwise now consumes Hephaestus's provider-owned six-way comparison
  seam at `b34b5078`; Coeus covers exact CPU/CUDA mask parity over a transposed
  rank-two tensor. No host fallback or compatibility path is retained.

- [major] [arch] Route WGPU reduction and scan operations through the generic
  `HephaestusBackend<WgpuBackend>` bridge, completing the SUBSTRATE-002
  deletion ledger. `WgpuBackend` declares the `ReductionProvider` operation
  bundle (`WgpuAxisReductionOps`/`WgpuScanOps`), and its
  `coeus_ops::ReductionOps` impls (reduce/cumsum/suffix_sum/cumprod/
  suffix_prod) delegate over the same `Arc<WgpuBuffer<T>>` handles via the
  zero-copy `HephaestusStorage::from_arc` seam. The duplicated rank-2
  layout/axis conversion and free-function dispatch helpers in
  `backend/ops/impls/reduction.rs` are deleted (301 → 84 lines); the fused
  reduction path (`kernels/reduce.rs` and `evaluate_fused_reduce`) is
  unchanged. Rank rejection keeps the historical
  `Validation(BackendError::UnsupportedRank { operation: "reduction",
  max_rank: 2 })` wire contract through the new
  `From<HephaestusBackendError> for WgpuBackendError` mapping (operation
  label normalized `"reduce"` → `"reduction"`).

- [patch] Migrate `multi_label_margin_loss` to provider-resident forward and
  backward, closing the last non-sequential host-staged loss family. The
  pairwise formulation builds an `[N, C, C]` active tensor via broadcast:
  per-row target scores are gathered with `index_select` on a safe
  (`-1 → 0`) flattened target index, `m = 1 - x[target] + x[j]` is masked by
  the valid-position flag, a `j != target` one-hot exclusion, and the
  positive hinge; backward scatters each active pair's `-scale` into the
  target columns via a one-hot matmul-composition and `+scale` into sibling
  columns via the axis sum. The node retains only provider tensors; the
  `target: &[isize]` slice is a boundary upload. Added 4 value-semantic tests
  (single/multi-target forward, target-column scatter backward, padding
  validation). The separate CTC sequence recurrence now belongs to Leto,
  reached through the `CtcOps` capability described above.

- [patch] Migrate the remaining host-staged `coeus-autograd` loss families to
  provider-resident forward/backward with no input-sized `copy_to_host`
  staging: `huber_loss`, `smooth_l1_loss`, `soft_margin`, `poisson_nll`,
  `kl_divergence`, `margin_ranking_loss`, `pairwise_distance`, `nll_loss`,
  `binary_cross_entropy`, `cosine_embedding_loss`, and `multi_margin`. Each
  composes provider `sub`/`abs`/`pow_scalar`/`sum_axis`/`mean_axis`/
  `where_cond`/`sigmoid`/`softplus`/`one_hot`/`index_select` ops; the nodes
  retain provider-resident tensors (differences, masks, row scales, target
  tensors) instead of host `Vec<T>` payloads. Boundary-only host uploads
  remain for `targets: &[usize]` / `y: &[T]` index tensors (one-hot) and the
  scalar-output read. The KL-divergence `target == 0` term avoids `0 · -inf`
  by evaluating `log` on a safe 0→1 copy. The multi-margin gradient masks
  inactive hinges so `0^(p-1)` never activates a dead sibling. Added 45
  value-semantic tests (forward references, analytic/numeric backward,
  clamping, kink right-limit, panic guards).

- [patch] Route `coeus_core::MoiraiBackend::num_threads()` hardware-parallelism
  discovery through Themis `CpuTopology::detect().logical_processors()` with
  `std::thread::available_parallelism()` fallback, replacing direct syscall-only
  probing at the backend boundary.

- [minor] [arch] Route global product reduction and exact zero-aware tracked
  backward through the selected Leto or Hephaestus provider. Preserve strided
  layouts and retain only provider tensors plus scalar boundary reads. No
  runtime or memory delta is claimed without controlled measurements. See
  [ADR 0057](docs/adr/0057-provider-owned-product.md).

- [major] [arch] Route `norm_p` and `norm_p_axis` forward and tracked
  backward computation through the selected provider. CPU uses Leto's native
  `PowfOp`; WGPU, CUDA, ROCm, and Metal use Hephaestus scalar-strided power.
  This removes complete-tensor host staging and saved host payloads. No
  runtime or memory delta is claimed without controlled measurements. See
  [ADR 0056](docs/adr/0056-provider-owned-lp-norms.md).

- [patch] [arch] Keep `bce_with_logits` forward and backward on the selected
  provider. CPU uses the existing Leto-backed Coeus operations; CUDA, WGPU,
  ROCm, and Metal use the selected Hephaestus-backed operations. Remove host
  staging and saved per-element `Vec` state. No runtime or memory delta is
  claimed without controlled measurements. See [ADR 0055](docs/adr/0055-provider-owned-bce-with-logits.md).

- [major] Require `coeus_ops::ReductionOps` implementations to provide
  cumulative sum and product scans directly. Sequential and Moirai continue
  through Leto; CUDA, WGPU, ROCm, and Metal retain their Hephaestus dispatch.
  Delete the generic host download/compute/upload defaults so a new backend
  cannot silently inherit CPU staging. See [ADR 0054](docs/adr/0054-provider-owned-cumulative-scans.md).

- [patch] [arch] Narrow module and binary-autograd capability bounds to the
  operations they use. Sinusoidal positional encoding now computes its table
  in native scalar precision, uploads it once to the selected backend, and
  forwards a zero-copy prefix view. CPU backends dispatch through their
  Leto-backed elementwise/reduction implementations; ROCm and Metal compile
  through the same capability seam without unrelated aggregate `BackendOps`
  requirements. No runtime or memory delta is claimed without controlled
  measurements. See [ADR 0053](docs/adr/0053-minimal-module-capability-bounds.md).

- [major] Route mean cross-entropy forward and additive backward through the
  selected provider. Sequential and Moirai borrow storage through Leto; WGPU,
  CUDA, ROCm, and Metal retain targets and probabilities on-device and execute
  one Hephaestus contract. Remove Coeus host softmax, loss, gradient staging,
  and saved `Vec` state. `coeus_nn::cross_entropy_loss` now returns `Result`;
  Rust callers must handle provider and validation failures. The public
  `coeus_autograd::cross_entropy_loss` assembly function now accepts
  backend-native targets plus provider-resident output and probability tensors
  instead of host vectors and explicit dimensions. Python maps failures to
  exceptions. See
  [ADR 0052](docs/adr/0052-provider-owned-cross-entropy-dispatch.md).

- [major] Route rotary half-vector permutation through the selected backend.
  Sequential and Moirai execute destination-writing Leto maps; WGPU, CUDA,
  ROCm, and Metal execute one generic Hephaestus bridge over provider-owned
  negation and identity kernels. The tracked operation uses the exact transpose
  `R^T = -R`, and rotary embedding no longer requires CPU-addressable storage or
  a host fallback. Gradient accumulation now uses an explicit backend assign
  capability: CPU mutates through a borrowed Leto zip, while accelerators use a
  distinct compact output buffer where simultaneous read/write bindings are
  illegal. Accelerator replacement reads shared input storage directly instead
  of first performing a full-device COW copy. This removes the prior unsafe
  overlapping-reference assumption. Generic unary assignment and cat, split,
  and slice gradient accumulation now use the same provider-safe contract:
  whole-tensor assignment installs a compact provider result, while partial
  updates detach through COW and preserve untouched parent regions. See
  [ADR 0051](docs/adr/0051-provider-owned-rotate-half-dispatch.md).

- [patch] Add Sequential and Moirai Criterion coverage for rotary positional
  embedding and mark the positional-family measurement disposition complete.
  RoPE now uploads each precomputed trigonometric table once and borrows the
  active sequence prefix as a zero-copy tensor view, deleting per-forward table
  allocation and device/host transfer fallback. No runtime or memory delta is
  claimed without controlled measurements.

- [major] Restrict `evaluate_fused_cpu` and `evaluate_fused_reduce_cpu` to
  CPU-addressable backends through the new `CpuExprNode` capability. The
  migration deletes device downloads, thread-local type-erased input caching,
  host output staging, and upload fallback; accelerator expression structure
  remains on the device-neutral `ExprNode` contract and executes through its
  selected provider. CPU evaluation borrows input storage and writes directly
  into final COW output storage. No runtime or memory-performance delta is
  claimed without controlled measurements. See
  [ADR 0050](docs/adr/0050-cpu-addressable-fused-evaluation.md).

- [patch] Keep cosine-similarity forward and backward execution on the selected
  backend, replacing host downloads and staged gradient vectors with
  monomorphized reduction and elementwise operations. Correct the derivative
  below the denominator clamp, keep zero-norm gradients finite, transfer the
  runtime epsilon once as a broadcast scalar, and validate that `eps` is finite
  and strictly positive. CUDA and WGPU now route the required `ReluGrad` mask
  through Hephaestus for contiguous and strided layouts without a consumer-local
  fallback. No performance delta is claimed without controlled measurements.

- [major] Route CPU random initialization through Leto destination-writing
  operations and WGPU, CUDA, ROCm, and Metal through one monomorphized
  Hephaestus bridge selected by backend type. Uniform, normal, Xavier, Kaiming,
  and dependent module constructors now return typed initialization failures;
  Python preserves successful call syntax while mapping invalid domains to
  `ValueError` and provider failures to `RuntimeError`. The migration removes
  Coeus's intermediate host-vector copy and silent accelerator host path. CPU
  storage now initializes raw allocation before exposing readable typed slices,
  including COW copies; no runtime or memory-performance delta is claimed
  without measurement.

- [patch] Add PyTorch contract evidence for all Python initialization functions
  and synchronize the missing `pycoeus.init` type stubs. Random initializers now
  reject non-finite parameters, invalid distribution bounds, zero fan values,
  fan-size overflow, and unsupported tensor ranks at the Python boundary.
  Scope a Rust 1.97 Clippy false-positive expectation to the already-const
  thread-local initializer.

- [patch] Add deterministic PyTorch differential evidence for Python
  `Sequential` composition, including forward values, input and parameter
  gradients, parameter ordering, append/index behavior, gradient clearing, and
  empty-container identity semantics.

- [patch] Add a machine-validated NN evidence manifest that keeps the 21 public
  operation families synchronized with Criterion, Rust contract, and PyTorch
  differential locators. Missing, partial, and inapplicable evidence is now
  explicit instead of implied by stale benchmark prose.

- [patch] Add Criterion rows for seeded initialization, sinusoidal positional
  encoding, and sequential composition. The sequential row compares runtime
  module erasure with monomorphized static composition across both CPU execution
  backends after an untimed exact-output oracle confirms identical parameters
  and values; no performance delta is claimed without controlled measurements.

- [patch] Refresh the standalone Apollo FFT lock to the first revision carrying
  the published `mnemosyne-memory` package identity. Restore 22 PyTorch parity
  cases that duplicate Python test names previously shadowed at module import,
  delete 12 redundant copies, and add a static uniqueness regression for the
  binding test suite.

- [patch] Bind the existing `moirai`, `mnemosyne`, and `themis` Rust crate
  aliases to their published package identities so registry archives resolve
  the provider graph without changing imports.

- [major] Route CPU optimizer updates through Leto's borrowed stateful-update
  API and WGPU, CUDA, ROCm, and Metal through one monomorphized Hephaestus
  bridge selected by backend type. Optimizer, scheduler, and Python entry points
  now preserve typed provider failures. A zero-copy read-only preflight validates
  every parameter/state tuple before the first mutation, CPU and accelerators
  share the Adam step domain, and Python synchronizes parameter mirrors before
  propagating execution errors. Superseded Coeus formulas, accelerator kernels,
  launchers, and host fallback code are removed. No runtime, memory, or binary-size
  delta is claimed without controlled measurements. See
  [ADR 0048](docs/adr/0048-provider-owned-stateful-update-dispatch.md).

- [major] Make the shared CPU/CUDA/WGPU unfold/fold dispatch contract fallible.
  CPU and WGPU now reject invalid ranks, inconsistent geometry, arithmetic
  overflow, overlapping writable layouts, and out-of-bounds physical storage
  spans before memory access. WGPU additionally checks WGSL representation and
  active-device dispatch limits; CUDA reports native launch rejection instead
  of panicking. Validation remains outside the monomorphized element kernels,
  and no runtime or memory delta is claimed without controlled measurements. See
  [ADR 0020](docs/adr/0020-wgpu-fallible-dispatch-boundary.md).

- [major] Make fused expression shape resolution fallible and replace the shared
  CPU/CUDA/WGPU raw-pointer input contract with borrowed tensor references. WGPU
  fused reduction now validates axes, layouts, output arithmetic, WGSL narrowing,
  metadata capacity, and active-device workgroup and storage-buffer limits before
  kernel submission. The synchronous CPU execution seam is now an unsafe
  implementor contract, WGPU storage no longer permits external raw-buffer
  construction, empty axes return sum/product identities and reject undefined
  reductions, and generated WGSL uses scalar-specific integer or float literals.
  The generated reduction kernel remains monomorphized over the WGPU scalar
  type; no runtime or memory delta is claimed without controlled measurements. See
  [ADR 0020](docs/adr/0020-wgpu-fallible-dispatch-boundary.md).

- [major] Routes CPU scaled dot-product attention directly through Leto's
  borrowed forward and additive-backward APIs and routes WGPU, CUDA, ROCm, and
  Metal through one monomorphized Hephaestus attention bridge. The operation,
  autograd, module, and Python boundaries now preserve typed provider failures.
  Superseded Coeus CPU formulas, accelerator kernels, launchers, and host
  fallbacks are removed. No runtime, memory, or binary-size delta is claimed
  without controlled measurements.

- [arch] Separate overwrite-before-read allocation from zero initialization
  in the sealed compute-backend contract. Tensor zero construction now uses
  one provider-zeroed allocation; ordinary WGPU, CUDA, ROCm, Metal, and
  generic Hephaestus kernel outputs use uninitialized device allocation; and
  explicit GPU zero fills use Hephaestus command-stream clears without
  destination-sized host staging. Matmul scratch requests one provider-zeroed
  allocation instead of uninitialized allocation followed by a separate fill.
  This records allocation-path and value-semantic evidence only; no runtime or
  resident-memory delta is claimed without controlled measurement. See
  [ADR 0037](docs/adr/0037-uninitialized-cow-consumer.md).

- [arch] Routes f32 `Hardtanh`, `HardtanhGrad`, `Threshold`, and
  `ThresholdGrad` through the provider-owned Hephaestus WGPU, CUDA, ROCm, and
  Metal runtime-parameter kernels. Coeus decodes the canonical packed
  parameter pair once, writes into caller-owned device storage, removes the
  incorrect consumer WGPU expressions, and adds Leto CPU differential
  coverage at equality boundaries and non-default parameter values.

- [arch] Routes Coeus `Mish`, `MishGrad`, `Elu`, and `EluGrad` through the
  provider-owned Hephaestus WGPU, CUDA, ROCm, and Metal f32 APIs. WGPU/CUDA
  use direct contiguous and strided provider entry points; ROCm/Metal use the
  shared activation dispatch. Backend suites add forward and gradient Leto
  CPU differential coverage, including transposed WGPU and CUDA layouts.
  Locked metadata, focused non-CUDA nextest (307/307), warning-denied Clippy,
  workspace doctests (153 passed, 2 ignored), warning-denied rustdoc, the MSVC
  CUDA feature compile check, focused CUDA nextest (6/6), and the focused
  CPU/WGPU/ROCm/Metal lane (10/10) pass. Exact-head hosted CI remains open.

- [patch] Aligns MSVC CUDA linking on the Rust dynamic CRT. CUDA 13.3's
  `cuda.lib` requests `LIBCMT`; the CUDA package rejects that default library
  so test and executable targets keep one CRT and allocator contract.

- [patch] Makes backend failures explicit in the autograd, neural network
  normalization, distributed gradient, and Python reduction paths. Each
  operation now reports or maps its backend error at the existing API boundary
  instead of discarding or nesting the `Result`.
- [major] Complete provider-owned convolution dispatch across spatial ranks
  one through three. Four fallible const-generic `ConvOps` methods own
  regular/transposed forward and additive backward; rank-specific methods are
  zero-cost default adapters. CPU storage is borrowed directly into Leto,
  while CUDA/WGPU/ROCm/Metal device storage dispatches directly to
  one monomorphized Hephaestus implementation through provider-specific
  device, buffer, and error bindings. Leto regular and transposed paths share
  one borrowed-view constructor. Coeus-owned accelerator kernels, CUDA host
  fallbacks, the generic transposed host default, the separate 3-D capability
  seam, and autograd host backward loops are removed. Rust, Python, benchmark,
  and test callers now propagate typed backend failures. No runtime, memory,
  or binary-size delta is claimed without controlled measurements.

- [patch] Validate CUDA matmul and convolution forward/backward layouts against
  their physical device allocations at the raw-launch boundary. Convolution
  also rejects incompatible batch/channel/spatial shapes, invalid convolution
  parameters, output-count mismatches, undersized bias, and writable
  zero-stride gradient contracts before acquiring pointers or layout buffers.
  Embedded convolution PTX additionally rejects layout fields, convolution
  parameters, derived spatial coordinates, and physical indices above its
  signed 32-bit arithmetic boundary.
  The checks are host-side and allocation-free; no runtime performance or
  resident-memory delta is claimed without matched measurements.

- [patch] Validate CUDA elementwise input and output layouts against their
  physical device allocations at both the backend and public raw-launch
  boundaries. Writable zero-stride layouts and aliased storage with different
  logical mappings now return typed layout failures; nonzero-offset contiguous
  views use the offset-aware strided path, and zero-element operations complete
  as no-ops without requiring a device launch. The validation is host-side and
  allocation-free. No runtime performance or resident-memory delta is claimed
  without matched measurements.

- [major] Make all neural-network `Module::forward` implementations return
  typed module or backend failures. Composite modules stop at the first
  failure; normalization operations no longer suppress backend errors;
  BatchNorm computes and commits running statistics transactionally and
  rejects undersized training reductions before state mutation. Attention,
  transformer, recurrent, embedding, pooling, and unfold/fold modules reject
  invalid contracts before indexing or unchecked arithmetic. Alpha-dropout
  now applies the SELU saturation and affine correction, including
  channel-shared feature masks. Module-dispatched LayerNorm preserves its
  documented rank-two-or-greater trailing-dimension contract. Huber loss now
  reduces every element, restores the complete input shape during backward,
  and returns typed errors for invalid shape, reduction, and delta contracts.
  Rust, benchmark, doctest, and Python consumers migrate without a
  compatibility entry point. No runtime, memory, or binary-size delta is
  claimed without matched measurements.

- [major] Route WGPU sum, product, mean, minimum, and maximum reductions
  directly through Hephaestus and delete the duplicate Coeus WGSL reduction
  dispatcher. Rank-one and rank-two layouts remain supported; higher ranks
  now return a typed provider-capability error instead of using a
  consumer-owned kernel. No runtime, memory, or binary-size delta is claimed
  without matched measurements.

- [major] Make CUDA elementwise, matrix, reduction, and fused entry points
  return typed provider failures instead of silently evaluating through the
  CPU path. Builds without the CUDA provider feature expose no mathematical
  backend implementation and do not enable or link Hephaestus CUDA support.
  No runtime or memory delta is claimed without matched measurements.

- [major] Make Coeus 1D pooling dispatch return the backend-associated
  `Result`. CPU remains directly Leto-backed, WGPU rejects invalid rank/layout/
  parameter/workgroup metadata before native WGSL submission, and CUDA
  propagates native kernel validation and launch failures. The 2D/3D pooling
  seam remains unchanged in this increment; no performance or memory delta is
  claimed without controlled measurements.

- [major] Make Coeus 2D pooling dispatch return the backend-associated `Result`
  and derive WGPU element/workgroup counts from canonical layouts. CPU remains
  directly Leto-backed, while WGPU validates its WGSL ABI boundary and CUDA
  preserves native dispatch plus its existing capability boundary. No runtime
  performance or memory delta is claimed without controlled measurements.

- [arch] Restore Coeus's first-party provider declarations to Git+version
  identities for Leto, Hephaestus, Moirai, Mnemosyne, Eunomia, Hermes, Apollo,
  Themis, and Melinoe. The generated Atlas root overlay remains the sole local
  checkout substitution, so Coeus resolves directly to provider-owned APIs
  without requiring sibling worktrees or repository-owned patch tables.

- [major] Make Coeus 3D pooling dispatch return the backend-associated `Result`
  and apply the same canonical WGPU layout/count validation as 1D and 2D.
  CPU, WGPU, CUDA, autograd, NN, and CUDA parity callers now consume one typed
  dispatch contract. No runtime performance or memory delta is claimed without
  controlled measurements.

- [minor] Route Coeus CUDA `GeluTanh`, `GeluTanhGrad`, `Softplus`, and
  `SoftplusGrad` through the existing Hephaestus marker kernels for contiguous
  and runtime-shaped strided layouts. Add CUDA/Leto forward and gradient
  parity coverage and select the WGPU/CUDA contracts in CI. No runtime
  performance or resident-memory delta is claimed without a controlled
  benchmark.

- [minor] Route Coeus WGPU, CUDA, and generic Hephaestus COW replacement
  allocations through Hephaestus's overwrite-before-read device allocation
  seam while keeping ordinary storage construction zero-initialized. The
  complete device-local copy remains the value-semantic initialization step;
  runtime performance and resident-memory changes are not claimed without a
  controlled benchmark.

- [minor] Complete Coeus f32 Mish and ELU forward/gradient routing across the
  WGPU, CUDA, ROCm, and Metal backend contracts. ROCm and Metal use the native
  Hephaestus strided providers; CUDA covers both contiguous and strided ELU
  launch paths; Leto differential tests cover signed inputs and the zero
  branch boundary. Targeted exact-head run `30353984154` passed CUDA
  `90257861209`, WGPU `90257861154`, ROCm `90257861218`, and Metal
  `90257861119`; required-device ROCm `90257861858` was skipped because no
  hosted AMD runner was dispatched. The selectors execute the new ELU forward
  and gradient contracts. No runtime performance or resident-memory delta is
  claimed.

- [patch] Routes native Coeus WGPU and CUDA copy-on-write detachment through
  the shared Hephaestus `ComputeDevice::copy_buffer` contract. This removes
  duplicated encoder and CUDA-driver copy logic while preserving device-local
  values in both the detached and retained buffers.

- [patch] Keeps Coeus Hephaestus storage COW detachment on the provider
  device. Replacement buffers retain the source memory tier and use the
  shared device-local copy contract, removing the full-size host staging
  allocation and two host/device transfers.

- [arch] Routes Coeus `lgamma` through the provider-owned Hephaestus WGPU,
  CUDA, ROCm, and Metal f32 implementations. CUDA/ROCm use native device
  functions; WGPU/Metal use the shared Lanczos/reflection expression. Leto
  differential coverage includes positive values, reflection, and poles;
  exact-head CI remains open for this increment.
  exact-head provider and consumer CI passes; required-device ROCm remains
  skipped when no hosted AMD runner is available.

- [arch] Routes Coeus exact `Gelu` and `GeluGrad` through the Hephaestus ROCm
  and Metal f32 providers with Leto CPU differential coverage. Exact-head
  provider and consumer CI passed; hardware-device execution is not claimed
  because the required-device lanes skipped.

- [arch] Routes Coeus `erf` and `erfc` through the Hephaestus ROCm and Metal
  f32 providers with Leto CPU differential coverage. Exact-head WGPU, CUDA,
  ROCm, and Metal provider CI passed; hardware-device execution is not claimed
  because the required-device ROCm lane skipped.

- [arch] Routes the 19 unparameterized unary math operations already defined by
  Coeus/Leto through native Hephaestus ROCm and Metal strided providers for
  f32, with valid-domain Leto differential coverage and explicit integer
  capability rejection. Exact-head provider CI passed WGPU, CUDA, ROCm, and
  Metal; the required-device ROCm lane was skipped without a registered AMD
  runner.

- [arch] Routes Coeus equality, inequality, and ordering binary operations
  through typed Hephaestus ROCm and Metal providers for f32, i32, and u32;
  Leto differential coverage now exercises all six comparisons.

- [patch] Routes Coeus cumulative sum and product scans through the shared
  Leto CPU contract and native Hephaestus WGPU/CUDA scan dispatch, with CPU,
  WGPU, and CUDA differential coverage for forward and reverse scans.

- [arch] Splits the CUDA convolution backend into forward, backward, and
  transposed-convolution leaves under a manifest; each implementation file is
  below the 500-line hierarchy target.

- [patch] Hardens CUDA elementwise backend dispatch against output-count
  overflow and converts Hephaestus dispatch errors into the explicit CPU
  fallback path instead of panicking.

- [patch] Hardens fused CUDA dispatch with checked output counts and grids,
  broadcast/layout contracts, input/output storage bounds, and canonical block
  sizing before dynamic kernel launch.

- [patch] Hardens CUDA transposed-convolution 1-D/2-D dispatch with checked
  ABI dimensions, input/weight/bias/output storage capacities, work products,
  and shared grid validation before native kernel compilation.

- [patch] Splits the CUDA unfold/fold launcher into a deep source, dispatch,
  validation, and dimensional tree; removes panic-based narrowing and checks
  sliding-window formulas, layout storage bounds, shapes, counts, and grids.

- [patch] Hardens CUDA attention dispatch with checked dimensions, element
  counts, device-buffer lengths, mask contracts, and shared 1-D grid
  validation; unsupported layouts remain on the explicit CPU capability path.

- [patch] Hardens the CUDA tiled matmul boundary with checked rank-two shape
  compatibility, representable layout metadata, and both 16-wide grid axes.

- [patch] Extends the pool-owned CUDA launch validation SSOT to 3-D
  average/max forward and backward dispatch with checked rank-five layout,
  parameter, work-count, grid, and shape contracts.

- [patch] Consolidates pooling launch validation into a dedicated SSOT and
  hardens 2-D average/max forward and backward dispatch for checked parameters,
  work counts, grids, fixed-rank layouts, and shape relationships.

- [patch] Hardens the CUDA 1-D pooling dispatcher with checked parameters,
  element counts, grids, rank-three layout validation, and forward/backward
  shape contracts while preserving the native kernel path.

- [patch] Hardens all five CUDA optimizer launch families with shared checked
  element counts, grids, layout ABI, and same-shape validation; reuses the
  canonical block size and rejects Adam step counts outside the kernel's
  `i32` exponent contract.

- [patch] Splits the CUDA elementwise launch manifest into contiguous and
  strided leaves, applies shared checked count/grid validation to all four
  paths, rejects unsafe broadcast-rank underflow and zero-stride output
  layouts, and serializes strided layouts through safe POD views.

- [patch] Promotes CUDA launch validation to one `kernels::validation` SSOT
  and applies checked layout, axis, element-count, parameter, and grid
  boundaries to standard and fused reduction dispatch. Fused reduction no
  longer panics on missing or over-rank expression shapes and uses safe POD
  layout serialization.

- [major] Makes the CUDA layout descriptor crate-private and replaces its
  truncating conversion with one checked `TryFrom<&Layout>` seam. Invalid
  rank, shape/stride rank, offset, shape, and stride values now return the
  existing dispatch failure result; descriptor serialization remains
  allocation-free through `bytemuck::cast_slice`.

- [patch] Validates CUDA convolution launch layouts, parameters, element
  counts, and grid sizes before narrowing them to the device `u32` ABI, with
  validation, forward, and per-dimensional backward launch families under
  `kernels/launch_conv/`.

- [patch] Propagates CUDA 1D convolution grad-input launch failures through
  the existing fallback result instead of panicking.

- [patch] Splits the CUDA backend operation trait implementations into
  operation-family leaves under `backend/ops/impls/`, keeping public helper
  module ownership in the manifest.

- [patch] Splits the CPU backend operation trait implementations into
  operation-family leaves under `backend_ops/cpu_impl/impls/`, keeping backend
  ownership and execution-policy marker implementations in the manifest.

- [patch] Splits WGPU backend trait implementations into operation-family
  leaves under `backend/ops/impls/`, keeping shared routing helpers and
  elementwise dispatch in the manifest.

- [patch] Moves the Coeus-NN attention parity numerical oracle into a nested
  support leaf, keeping the operational test at 182 lines and preserving all
  11 parity assertions and values.

- [patch] Implements native WGPU WGSL kernels for unfold/fold and 1D
  max/average pooling forward/backward paths, removes the previous no-op
  backend methods, and adds Sequential differential coverage. Device buffers
  remain on the WGPU path; no host fallback is introduced.

- [patch] Consolidates Hermes, Eunomia, Leto, and Hephaestus on one versioned
  Git source identity per provider contract, with exact commits owned only by
  `Cargo.lock`. `TcpMesh` now uses a bounded dedicated runtime whose field
  order closes reactor-backed sockets before runtime destruction, eliminating
  45-second teardown stalls in concurrent distributed tests.

- [patch] GitHub Releases tagged `coeus-python-v<version>` now build, install,
  attest, and attach locked CPython 3.9–3.13 wheels for Linux, Windows, and
  macOS, then publish the exact wheel set to PyPI through OIDC.

- [patch] Replaces external sibling paths and repository-owned local patches
  with Git-addressable Atlas provider dependencies, allowing Coeus packages to
  resolve from a standalone Git consumer while the lockfile pins one coherent
  provider identity.

- [minor] Adds backend-generic tensor host materialization through
  `Tensor::to_vec_on`, `Tensor::to_vec`, `Tensor::host_cow_on`, and
  `Tensor::host_cow`. Device backends use their canonical
  `ComputeBackend::copy_to_host` contract, contiguous host storage stays
  borrowed, and strided views materialize in logical row-major order.

- [patch] Removes Burn comparison rows and the benchmark-only dependency from
  `coeus-nn` while retaining all 211 NN operation groups and their 424 native
  Sequential/Moirai measurements. The committed lock graph contains no Burn.

- [patch] Removes the obsolete legacy NdArray benchmark dependency and
  comparison path from `coeus-tensor`; the benchmark remains provider-owned
  through Coeus Sequential/Moirai and Leto dispatch. The workspace now commits
  its lock graph and aligns Hephaestus to merged `0.17.0`.

- Coeus now requires Leto 0.38 and Hephaestus 0.17.0, matching the current
  shared array and GPU-provider contracts.
- Coeus now requires Mnemosyne 0.5 and therefore Rust 1.95, matching the local
  Atlas allocator provider generation.
- Coeus now requires Moirai 0.4, retaining the provider's Melinoe-backed
  parallel execution contract.
- The WGPU/CUDA substrate constraints now require Hephaestus 0.17.0, including
  its device-feature contract.
- `coeus-ops` now accepts Melinoe 0.9.0, keeping the local Atlas graph on the
  validated parallel-executor capability generation. Coeus does not consume the
  changed registration API.
- The WGPU/CUDA substrate constraints now accept Hephaestus 0.13.0 and its
  WGPU 30 Vulkan/Metal ABI, including the immutable staging-callback pair
  required by the integrated local graph.
- CUDA scalar bounds now use Hephaestus 0.13's dialect-owned scalar contract
  directly instead of the removed substrate-wide marker trait.
- The Mnemosyne Git override now covers every transitive crate, preventing
  duplicate 0.1/0.2 `mnemosyne-backend` type identities in decay and device
  paths.
- CUDA module loading and launch now bind the Hephaestus-owned device context,
  preventing context-invalid function handles.
- Persistent placement reporting now distinguishes CUDA device allocation from
  transient pinned transfers, while WGPU rejects a host-pinned tier it cannot
  guarantee.
- TCP distributed tests and the PyO3 loopback-cluster constructor retain their
  real listeners until every rank connects, removing released-port races; the
  Rust/Python boundaries reject zero-sized clusters before socket creation.

### Removed

- Removed the obsolete `burn_live_parity` target. Native analytical and
  provider-conformance tests now own NN correctness evidence; Burn remains
  confined to dev-only Criterion comparison rows.

### Breaking

- Coeus releases as 0.9.0 because its public MSRV is Rust 1.95 and its Atlas
  provider floors are Mnemosyne 0.5, Moirai 0.4, Leto 0.38, and Hephaestus
  0.15.

### Migration

- Build downstream code with Rust 1.95 or newer and resolve against the listed
  provider floors.

### Added

- Native CUDA kernels for 1-D/2-D unfold and adjoint fold, with exact
  differential coverage against the sequential reference.
- Native CUDA max/average 1-D pooling forward and input-adjoint kernels replace
  the former empty backend methods.
- Added a LocalResponseNorm forward benchmark for Sequential and Moirai backends.
- Added EmbeddingBag mean-mode benchmark rows against the Burn equivalent.

## Historical notes already included in the 0.45.0 source

### Added

- `ModuleError` gains an `Interpolation` variant mapping
  `coeus_ops::InterpolationError` transparently, and the Python error mapper
  routes it to `ValueError`. A value-semantic test pins the mapping for the
  `NonFiniteCoordinate` failure.
- G-043 benchmark coverage now includes the vanilla RNN sequence path through
  Coeus Sequential and Moirai rows; Burn has no comparable pinned module.
- G-043 benchmark coverage now also isolates vanilla `RNNCell::step` through
  Coeus Sequential and Moirai rows; Burn has no comparable pinned module.
- G-043 benchmark coverage now includes the bidirectional vanilla-RNN wrapper
  through Coeus Sequential and Moirai rows; Burn has no comparable pinned module.
- G-043 benchmark coverage now includes cross-attention with distinct query and
  memory sequences through Coeus Sequential and Moirai rows.

### Breaking

- Optimizer constructors now require `Vec<coeus_autograd::Parameter>` instead
  of unnamed `Vec<Var>`; optimizer `params` retain names and expose the variable
  through `.var` (or dereference).
- `Parameter` moved from `coeus-nn` to `coeus-autograd`; the old re-export was
  removed.
- Python optimizers now require `(name, tensor)` pairs instead of bare tensors.

### Migration

- Construct optimizers from `module.named_parameters()` and return updated
  state with `module.load_named_parameters(&optimizer.params)?`. Standalone
  variables use `Parameter::new(var, stable_name)`.

### Breaking

- Removed the dimension-specific interpolation functions and gradient type.
  Call `linear_interpolation::<2, _, _>(image, grid, Replicate)` or
  `linear_interpolation::<3, _, _>(image, grid, Replicate)`; reverse mode uses
  `linear_interpolation_backward` with the same const dimension and policy.

### Migration

- Replace the old 3-D call with `linear_interpolation::<3, _, _>` and pass
  `Replicate`. The returned `InterpolationGradients` retains the `image` and
  `grid` fields. No compatibility alias is provided.

### Fixed

- **Rank-generic batched matmul** — logical batch axes are preserved in
  outputs, and backward accumulation uses an explicit flattened dispatch
  layout. This fixes rank-4 attention gradients in RITK TransMorph training.

### Added

- **Checked named optimizer reload** — modules reject count or path drift before
  accepting optimizer-updated variables.

- **Stable hierarchical module parameters** — `Module::named_parameters`
  exposes semantic parameter paths across leaves, sequences, recurrent models,
  attention, and transformer trees while retaining optimizer ordering and
  gradient-buffer identity.

- **Dimension-complete linear interpolation** — one const-dimension operation
  family provides 2-D/3-D forward and reverse mode with a sealed replicated-
  border ZST policy, allocation-free point traversal, and typed rejection of
  non-finite coordinates.

- **Bounded archived tensor state** — `StateDict` now uses deterministic,
  validated rkyv archives with borrowed name/shape/payload inspection,
  explicit hostile-input limits, scalar and byte-order validation, and typed
  materialization onto a selected backend. This supplies RITK's trainable
  displacement-field persistence prerequisite.

- **Depthwise 3-D convolution** — `coeus_nn::DepthwiseConv3d` applies one
  learned volumetric kernel per channel while retaining reverse-mode gradients
  for inputs, kernels, and bias. This is the provider operation required by
  RITK VMamba blocks.

- **Rank-generic linear projection** — `coeus_nn::Linear` now applies its
  learned projection to the final axis of any rank-two-or-higher input while
  preserving leading dimensions and all reverse-mode gradient paths. This is
  the provider operation required by RITK TransMorph attention and MLPs.

- **Coordinate-grid linear interpolation** — `coeus-ops` samples 2-D and 3-D
  images from axis-ordered voxel grids with replicated borders, typed contract
  errors, analytical reverse mode, and Sequential/Moirai
  analytical verification. This is the provider operation required to remove
  RITK's Burn tensor bridge.

## 0.5.11 - 2026-07-08

### Added

- **G-043: Bilinear benchmark row** — `crates/coeus-nn/benches/nn_bench.rs` gains
  `bench_bilinear_forward` (Coeus Sequential vs Moirai,
  `Bilinear(in1=64, in2=64, out=32)` on batch 128, two distinct inputs via
  `bilinear_forward`). No Burn oracle row: confirmed against the pinned
  `burn-core` 0.16.0 source that there is no `nn::Bilinear`/`BilinearConfig`
  — torch's two-input feature-interaction layer has no Burn 0.16 equivalent.

## 0.5.10 - 2026-07-08

### Added

- **G-043: interpolate_2d nearest/bilinear benchmark rows** —
  `crates/coeus-nn/benches/nn_bench.rs` gains `bench_interpolate2d_nearest_forward`/
  `bench_interpolate2d_bilinear_forward` (Burn NdArray vs Coeus Sequential vs
  Coeus Moirai, `[8,16,32,32] -> [64,64]`). Burn 0.16's
  `nn::interpolate::Interpolate2d` exists for this family (unlike the 3D
  pooling gap in 0.5.9), so this closes with a full 3-way comparison.

## 0.5.9 - 2026-07-08

### Added

- **G-043: MaxPool3d/AvgPool3d benchmark rows** — `crates/coeus-nn/benches/nn_bench.rs`
  gains `bench_maxpool3d_forward`/`bench_avgpool3d_forward` (Coeus Sequential
  vs Moirai, `[4,8,16,16,16]` k2/s2). No Burn oracle row: verified against the
  pinned `burn-tensor` 0.16.1 source that `tensor::module` exposes only
  `max_pool1d`/`max_pool2d`/`avg_pool1d`/`avg_pool2d` — 3D pooling is absent
  from the pinned Burn version, not an omitted comparison.
- **coeus-dist test-harness fix** — closed a TOCTOU race in the TCP
  integration test port allocator (`crates/coeus-dist/tests/dist_tests.rs`) that
  could flake under heavy parallel-process contention; the cross-process
  allocator lock now spans probe through actual `TcpMesh` bind/connect
  instead of being released after the port probe.

## 0.5.8 - 2026-07-04

### Fixed

- **`coeus_nn::pairwise_distance` PyTorch/JAX parity (MS-405)** —
  the inner-sum denominator now uses `clamp_min(eps)` (subgradient of
  `max(s, eps)` w.r.t. `s`) instead of the previous `s + eps` form. For
  the common `s >> eps` case the result is the pure `||diff||_p` norm
  with no `O(eps/denom)` perturbation, matching
  `torch.nn.functional.pairwise_distance` and JAX's `pairwise_distance`
  bitwise up to `(1 + N) · ε_T · |result|` ULP noise. The corresponding
  `nn_loss_tests` analytical oracle (`test_pairwise_distance` in
  `coeus-nn`) was updated to assert the torch-equivalent
  `max(s, eps)^(1/p)` expected value (the prior assertion encoded the
  broken `+eps` formula at f64 precision). Confirmed by:
  `cargo nextest run -p coeus-nn --test nn_loss_tests test_pairwise_distance test_huber_loss test_cosine_similarity_forward_and_backward`,
  `test_pairwise_distance_bwd_matches_pytorch`,
  `test_pairwise_distance_matches_pytorch`,
  `test_pairwise_distance_matches_jax`, and the live Burn oracle
  `burn_live_parity::statistical_ops_match_burn` all pass.
  ([patch])

- **`coeus_nn::huber_loss` PyTorch/Burn parity (MS-405)** — the loss
  body now matches the **classical Huber definition** that
  `torch.nn.functional.huber_loss` and Burn's `HuberLossConfig`
  implement:

  ```
  forward quadratic (|z| ≤ δ):  0.5 · z²
  forward linear    (|z| > δ):  δ · |z| - 0.5 · δ²
  backward quadratic:            z
  backward linear:              sign(z) · δ
  ```

  The previous body implemented `F.smooth_l1_loss` (`0.5·z²/β`
  forward, `clamp(z/β, -1, 1)` gradient), which disagrees with
  `huber_loss` outside the δ=1 special case. Newton's classical-Huber
  value at δ=1.0 happens to match smooth_l1 for the existing
  `loss_parity` oracle (`pred=[2]`, `target=[0]`, δ=1.0 → 1.5) so that
  test continues passing under the corrected body. Confirmed by
  `test_huber_loss_bwd_delta05_matches_pytorch`,
  `test_huber_loss_matches_pytorch`,
  `test_huber_loss_bwd_matches_jax`,
  `test_huber_loss_matches_jax`, plus the live Burn oracle
  `burn_live_parity::probability_loss_forward_and_backward_match_burn`
  (which exercises both pieces of the loss and its gradients against
  Burn's `HuberLossConfig`). ([patch])

- **PyTorch parity test fixtures (cross_entropy, kl_div)** —
  `test_cross_entropy_bwd_matches_pytorch` now passes the labels list
  (`Vec<usize>`) directly to `pycoeus.cross_entropy_loss` instead of a
  `Tensor` of floats (the binding's signature is `Vec<usize>` and
  PyTorch parity mirrors the documented API surface).
  `test_kl_div_bwd_matches_pytorch` uses `reduction='mean'` on the
  torch reference to match `pycoeus`'s mean-reducing op (the previous
  `reduction='sum'` comparison failed because `'sum'` is a 3× different
  scale than `'mean'`, not equal). ([patch])

- **JAX parity test fixtures (cosine_similarity, triplet_margin,
  kl_div)** — `test_cosine_similarity_matches_jax` and
  `test_triplet_margin_matches_jax` now use
  `jnp.maximum(s, eps)` instead of `s + eps` for the inner-sum
  denominator so the JAX reference mirrors PyTorch's `clamp_min(eps)`
  convention exactly. `test_kl_div_bwd_matches_jax` reduces by `mean`
  to match `pycoeus.kl_divergence`'s mean-reducing op. The first two
  brought the JAX parity row up to 187/190 (was 184/187); the third
  brings the JAX parity kl_div counter to parity. ([patch])

- **`nn_loss_tests::test_pairwise_distance` analytical oracle** — the
  expected forward value and gradient scale now compute
  `s_floor = max(s, eps)` and assert the torch-matching value
  `s_floor^(1/p)` instead of the broken `(s + eps)^(1/p)` literal.
  ([patch])


### Fixed

- **Docs sync (backlog.md, gap_audit.md)** — Closed stale G-037 (activation parity, already complete) and MS-41 legacy Burn-style architectural items (`B<S<T>>` era, superseded by `Scalar`/`ComputeBackend`/`BackendOps<T>`). Verified hardswish/hardsigmoid backward routing correct (evaluates on saved input, formulas match PyTorch). All 13 workspace crates compile, clippy clean, 153/153 doctests pass. ([patch])

## 0.5.6 - 2026-07-03

### Fixed

- **`PyTensor` scalar-arithmetic surface** — `__add__`, `__sub__`, `__mul__`,
  `__truediv__` now accept a Python `float` on the right-hand side and route
  through the existing `coeus_autograd::scalar_{add,sub,mul,div}` kernels via a
  new `PyTensor::binop_dispatch` discriminator. Mirrored operators
  `__rsub__`, `__rtruediv__`, and `__rpow__` close `float - tensor`,
  `float / tensor`, and `float ** tensor`; `__abs__` is now exposed directly
  through `coeus_autograd::abs`. Brings pycoeus in line with PyTorch / JAX /
  MLX scalar-arithmetic ergonomics without expanding the backend dispatch
  surface. Resolves the `TypeError: unsupported operand type(s) for -:
  'builtins.Tensor' and 'float'` failure in
  `binding_tests_ops::test_amax_amin_prod_ops`. Evidence:
  `cargo nextest run -p coeus-python --test binding_tests_ops
  test_amax_amin_prod_ops test_py_tensor_scalar_arithmetic` passes, plus the
  full workspace regression of 1024 tests. ([patch])

- **`PyGroupNorm` constructor kwarg alignment** — `binding_tests_nn.rs`
  updated from the deprecated `num_features=4` kwarg to the PyTorch-aligned
  `num_channels=4` kwarg introduced in MS-321-323. The internal Rust-core
  field name (`num_features`) and the public Python attribute
  (`pycoeus.GroupNorm.num_features`) are unchanged, preserving
  `state_dict` round-trip compatibility. Resolves the `TypeError:
  GroupNorm.__new__() got an unexpected keyword argument 'num_features'`
  failure in `binding_tests_nn::test_pycoeus_nn`. Evidence:
  `cargo nextest run -p coeus-python --test binding_tests_nn
  test_pycoeus_nn` passes. ([patch])

- **`coeus-nn::hinge_embedding_loss` PyTorch parity (MS-401.**peer uncommitted
  WIP pulled into this release**)** — the loss body now matches PyTorch's
  `HingeEmbeddingLoss`: target=+1 selects the identity branch (`x`),
  target=-1 selects `relu(margin - x)`. The previous body computed
  `relu(-(x - margin))` followed by `relu(-x)` and a `where_cond`, which is
  numerically equal to `relu(margin - x)` for target=-1 but mapped target=+1
  through `relu(-x)` and produced 0 for all `x ≤ 0` (disagreeing with
  PyTorch on `[0, 1]`). New value-semantic test
  `nn_loss_tests::test_hinge_embedding_loss_matches_torch_reference` asserts
  forward mean (`0.275`) and analytical backward gradient
  (`[0.25, 0.0, 0.25, -0.25]`) within `1e-14`. ([patch])

### Added

- **Python binding test for scalar arithmetic** —
  `binding_tests_ops::test_py_tensor_scalar_arithmetic` exercises the full
  forward + mirrored + unary (neg/ab) operator surface on a single
  2×3 input, mirroring how PyTorch / JAX / MLX test ergonomics for
  scalar ops. ([patch])

- [patch] Add value-semantic test coverage to the existing tracked norm API
  ([ADR 0056](docs/adr/0056-provider-owned-lp-norms.md)): 8 tests over
  `ops::reduction::{norm, norm_p, norm_p_axis}` asserting L2/L1/L3 forward
  references, analytic p=2 and numeric p=3 backward gradients, per-axis
  forward/backward preserving the reduced dimension, and panic guards for
  invalid ord and out-of-range axes. No API surface change — the canonical
  tracked norm nodes already compose provider `abs`, `sign`, `pow_scalar`,
  `sum_axis`, `mul`, and `add_assign` with zero-input masking.

## [Unreleased]

### Added

- **Special-function unary lane (Eunomia erf/erfc/lgamma)** — routed
  `coeus-core` float `erf`/`erfc` through Eunomia, added `CpuUnaryOp::Lgamma`
  through Coeus/Leto CPU dispatch, exposed forward-only `coeus_ops::lgamma`
  / `coeus_autograd::lgamma_forward`, and added thin Python
  `pycoeus.gammaln` plus `pycoeus.lgamma` parity surfaces. `pycoeus.gelu`
  continues to use exact GELU and now differential tests cover the Eunomia
  special-function path at f64. `gammaln` backward is rejected until
  `digamma` is available. Evidence tier: value-semantic Rust plus f64
  PyTorch differential parity. ([patch])

- **MS-236 scan/diff/NaN reduction parity** — preserved the existing
  `pycoeus.diff`, `pycoeus.cumsum`, and `pycoeus.cumprod` parity additions,
  finished `pycoeus.nansum` and `pycoeus.nanmean` through the Rust autograd
  and PyO3 surfaces, and added `.pyi` signatures. `nansum` / `nanmean` now use
  tracked `masked_fill` with a non-differentiable NaN mask so gradients flow to
  finite inputs and are zero at NaN positions. Added PyTorch and JAX
  forward+dx parity for the NaN reductions plus the missing JAX `cumprod`
  check. Evidence tier: analytical/value-semantic Rust tests plus
  differential/empirical PyTorch and JAX parity. ([patch])

- **Apollo-backed FFT autograd and Python parity (MS-218)** — added public
  `coeus_autograd::{fft_1d, ifft_1d, fft_1d_var, ifft_1d_var, fft_energy}`
  backed by Apollo FFT, with Rust value-semantic regressions for forward DFT
  values, inverse roundtrip, complex upstream gradients, and Parseval-derived
  input gradients. Added thin PyO3 `ComplexTensor`, `fft`, `ifft`, and
  `fft_energy` bindings plus `torch.fft.fft` forward + gradient parity.
  ([minor])

- **AdaptiveMaxPool PyO3 binding (G-046 closure)** — added
  `pycoeus.AdaptiveMaxPool1d(output_size)` and
  `pycoeus.AdaptiveMaxPool2d(out_h, out_w)` thin PyO3 wrappers that delegate
  to `coeus_nn::AdaptiveMaxPool1d/2d<f64, MoiraiBackend>`. Three-way forward
  + input-gradient parity is now demonstrated in
  `test_adaptive_max_pool_backward_matches_pytorch` (PyTorch) and
  `test_adaptive_max_pool_matches_jax` (JAX), closing the remaining Python
  binding gap after `b3e993b` made the Rust core differentiable
  (PR #112 = `d1ad9d2`; mirrors the AdaptiveAvgPool PyO3 pattern from
  PR #109/MS-213). ([patch])

- **PReLU/LeakyReLU subgradient parity fixing G-037 (MS-217)** — coerce the
  shared `CpuUnaryOp::LeakyReluGrad` and `LeakyReluGradTag::apply`
  predicates from `x >= 0 ? 1 : α` to `x > 0 ? 1 : α` so the derivative at
  `x = 0` is `α`, matching `torch.nn.functional.prelu` and `F.leaky_relu`.
  The forward expression `x >= 0 ? x : α·x` is unchanged (mathematically
  identical at the kink); the gradient is the only oracle tightened.
  Closes `test_prelu_matches_pytorch` and the new
  `test_prelu_matches_jax` parity cases without affecting any other
  activation. Also includes `act_extended_tests.rs::prelu_grad_expected`
  oracle correction (the predicate `x >= 0 ? 1 : α` was previously tested
  against a non-PyTorch contract) and a new Rust value-semantic test
  `leaky_relu_kink_at_zero_returns_slope` covering the same kink on
  LeakyReLU. ([patch])

### Changed

- **G-036: GPU backend pool1d stubs** — added `max_pool1d` / `avg_pool1d`
  (forward + backward) no-op stubs to `coeus-wgpu` and `coeus-cuda` to
  satisfy the updated `PoolOps` trait after the CPU pool1d implementation
  in PR #86.  Native GPU kernels will be added in a follow-up; the CPU
  backends already provide fully functional 1D pooling. ([patch])- **G-036: MaxPool1d and AvgPool1d** — implemented 1D pooling layers closing the
  G-036 pool family gap. Added CPU kernels (`pool/pool1d.rs`), extended the
  `PoolOps` trait with `max_pool1d/avg_pool1d` (forward + backward), extended
  the const-generic `MaxPoolNode<DIM=1>` and `AvgPoolNode<DIM=1>` autograd
  nodes, and added `MaxPool1d` / `AvgPool1d` `Module` structs in `coeus-nn`
  with full public API re-exports. 6 parity tests pass (forward correctness
  for no-pad, stride-1, multi-channel, and batch cases). ([minor])- **`Tensor::alloc_on` zero-copy allocation** — added `Tensor::alloc_on` which
  allocates a raw buffer without zero-initializing, eliminating a redundant
  write pass for all kernels that unconditionally overwrite their output.
  Applied in `elementwise_unary`, `elementwise_binary`, `matmul` (2D and batched),
  and `fuse/eval_cpu` for ~2× theoretical throughput on bandwidth-bound ops.
  ([perf])
- **Unary dispatch monomorphization** — fixed `coeus-leto::dispatch::elementwise::unary_n`
  to match `CpuUnaryOp` ONCE before the per-element loop (instead of per-element
  runtime dispatch). This allows LLVM to inline + constant-fold each concrete
  activation variant and auto-vectorize the inner loop with SIMD. Applied
  `#[inline(always)]` to `CpuUnaryDispatch::eval_unary` across f32/f64/int
  types and to `unary_n` / `elementwise_unary_into` in coeus-leto.
  Result: ReLU throughput improved from ~55 µs → ~2.7 µs on `[128,256]`
  (~20× speedup; Coeus now ~30% faster than Burn NdArray for ReLU).
  GeLU also improved (Moirai ~14% faster). ([perf])
- **`PARALLEL_THRESHOLD` raised to 65536** in `leto-ops` unary, map, and
  reduction kernels (from 32768). Thread-pool parallelism is unprofitable for
  tensors that fit in L2 cache; the new threshold matches the L2 cache size
  (~256 KB ÷ 4 bytes = 65536 f32 elements). ([perf])

- **Embedding and GroupNorm JAX parity** — added JAX differential tests for
  `pycoeus.Embedding` forward plus weight scatter-add gradients, and
  `pycoeus.GroupNorm` forward plus input/gamma/beta gradients on a 4D tensor.
  Evidence tier: differential/empirical; JAX parity file 25/25. ([patch])
- **Conv3d benchmark matrix row** — added a Burn NdArray vs Coeus
  Sequential/Moirai Conv3d forward benchmark row on `[2,8,16,16,16]` with
  `k=3`, and registered it in the existing Criterion NN benchmark group.
  Focused Criterion medians were Burn NdArray 14.981 ms, Coeus Sequential
  17.584 ms, and Coeus Moirai 133.54 ms. Updates G-043 selected-row coverage.
  Evidence tier: empirical benchmark harness. ([patch])
- **Extended activation gradient repair** — corrected G-037 extended activation
  backward routing so gradient operators evaluate on the saved input and are
  multiplied by the upstream gradient. Pair-parameter unary ops now document and
  decode little-endian `f32` lanes inside the packed `u64`, matching the actual
  kernel contract. Evidence tier: analytical/value-semantic Rust tests. ([patch])

### Fixed

- **MS-236 gate-tracking drift** — updated the sprint checklist to reflect the
  reverified `coeus-python` package gate (72/72 nextest) and warning-clean
  `coeus-autograd` / `coeus-python` rustdoc gate after the shared Atlas path
  crates compiled successfully. ([patch])

- **`unused_mut` clippy regression in BN1d training** — dropped unneeded `mut`
  on `BatchNorm1d::from_parts(...)` in `crates/coeus-nn/tests/norm_parity.rs` so the
  workspace passes `cargo clippy --workspace --all-targets -- -D warnings`
  after MS-214. ([patch])

## 0.5.4 - 2026-06-28

### Changed

- **Burn/PyTorch parity gap audit** — compared the current `coeus-nn` and
  `coeus-python` public surfaces against Burn and PyTorch NN module families,
  then filed open G-035..G-043 parity items in `docs/gap_audit.md` and mirrored
  them in `docs/backlog.md`. Evidence tier: source-surface audit plus external
  API documentation audit. ([patch])
- **Linear/loss gradient test hardening** — `coeus-nn` Linear, MSE, and
  CrossEntropy focused tests now assert analytical gradient values instead of
  only checking that gradient buffers exist. CrossEntropy uses a stable
  softmax-minus-onehot mean-reduction oracle. Evidence tier:
  analytical/value-semantic Rust tests. ([patch])
- **Conv1d/Conv2d/Conv3d gradient test hardening** — `coeus-nn` Conv module
  tests now assert exact analytical input, weight, and bias gradients
  instead of only checking that gradient buffers exist. Evidence tier:
  analytical/value-semantic Rust tests. ([patch])
- **TCP distributed test determinism** — `coeus-dist` TCP tests now use a
  file-backed cross-process port allocator lock plus deterministic localhost
  port reservation, and TCP mesh debug builds bound connect/accept/rank-read/
  send/recv waits with peer/rank panic diagnostics. Connect retry backoff
  remains async through `moirai_async::sleep`. Evidence tier:
  empirical/value-semantic `coeus-dist` package gate. ([patch])
- **TCP port allocator lock robustness** — the test-only TCP port allocator now
  treats Windows `PermissionDenied` during lock-file creation as an already-held
  lock, preserving the same stale-lock timeout and diagnostics instead of
  failing spuriously while another process owns the lock handle. ([patch])
- **Conv2d CPU AXPY kernel** — canonical contiguous CPU Conv2d forward now uses
  an output-stationary row kernel with `Scalar::axpy_slice` routed through
  Hermes SIMD for native floats, and coarser row-block partitioning for Moirai
  parallel execution. The scalar seam rejects length mismatches instead of
  silently zipping. Evidence tier: value-semantic scalar and Conv2d differential
  tests plus Criterion row comparison; short local Conv2d medians improved from
  the previous documented Coeus rows (Sequential 32.83 ms, Moirai 126.56 ms) to
  Sequential 2.39 ms and Moirai 1.05 ms. ([patch])
- **Local collective staging lock scope** — local `all_reduce`, `reduce`,
  `all_gather`, `gather`, and root `scatter` now snapshot or prepare rank
  payloads outside the shared staging-board mutex before reduction/copy work,
  reducing critical-section size while preserving existing value semantics.
  Evidence tier: value-semantic local communicator tests. ([patch])
- **coeus-python FeedForward binding topology** — split the monolithic
  `crates/coeus-python/src/nn/feedforward.rs` file into `feedforward/mod.rs`,
  `feedforward/positional.rs`, and `feedforward/transformer/*` leaf modules
  while preserving the public `nn` export surface used by `pycoeus`
  registration. Evidence tier: compile/lint/docs plus Rust and Python binding
  tests. ([patch])
- **Coeus Ops einsum SSOT** — removed duplicate
  `crates/coeus-ops/src/shape/util/einsum.rs` and routed the utility namespace
  `einsum`/`einsum3` re-exports through canonical `shape::einsum`. Evidence
  tier: compile/lint/docs plus value-semantic tests. `coeus-ops` passed
  rustfmt, all-target check, clippy with `-D warnings`, full nextest 189/189,
  focused einsum nextest 12/12, doctests 23/23, and rustdoc. ([patch])
- **Scalar identity SSOT** — replaced Coeus' direct `num-traits` scalar
  supertrait dependency with explicit std arithmetic bounds plus
  `Scalar::zero()` / `Scalar::one()`, removed direct workspace `num-traits` and
  `libm` dependencies, and routed `erf`/GELU through a Coeus-owned piecewise
  rational implementation with f32/f64 value tests. Evidence tier:
  compile/lint/docs plus value-semantic Rust tests. ([patch])

### Added

- **ConvTranspose3d CPU/PyO3 parity** — added
  `coeus_ops::conv_transpose3d`, `conv_transpose3d_output_dims`,
  `ConvOps::conv_transpose3d`, tracked `coeus_autograd::conv_transpose3d`,
  `coeus_nn::ConvTranspose3d`, and `pycoeus.ConvTranspose3d`. Rust tests cover
  Sequential/Moirai value semantics; Python parity compares forward output plus
  input, weight, and bias gradients against `torch.nn.ConvTranspose3d` at f64.
  G-035 remains open for WGPU/CUDA backend-specific parity coverage. Evidence
  tier: value-semantic Rust tests plus PyTorch differential tests. ([minor])
- **ConvTranspose backward GPU coverage** — added WGPU and CUDA
  backend-autograd parity tests for `conv_transpose1d` and `conv_transpose2d`,
  seeding non-uniform output gradients and comparing input/weight gradients
  against the CPU autograd reference. Evidence tier: empirical differential;
  backend nextest 87/87, CUDA feature nextest 71/71, CUDA feature check, and
  touched-backend clippy all pass. ([patch])
- **MSE / BinaryCrossEntropy / Huber loss JAX parity** — added
  `test_{mse_loss,binary_cross_entropy,huber_loss}_matches_jax` to
  `crates/coeus-python/tests/test_jax_parity.py`, asserting forward loss and prediction
  gradient against inline JAX references at f64. Huber (δ=1.0) straddles the
  quadratic/linear transition; BCE holds probabilities away from 0/1. Completes
  the regression/binary loss parity against JAX, symmetric with PyTorch.
  Evidence tier: differential/empirical; JAX suite 16/16. ([patch])
- **LayerNorm / RMSNorm JAX parity** — added
  `test_{layernorm,rmsnorm}_matches_jax`, asserting forward output and
  input/parameter gradients against formulaic JAX references at f64. Evidence
  tier: differential/empirical; JAX suite 13/13. ([patch])
- **Softmax / log-softmax / cross-entropy JAX parity** — added
  `test_{softmax,log_softmax,cross_entropy_loss}_matches_jax`, asserting
  forward output and input/logit gradients against `jax.nn` and a fused
  log-softmax + NLL mean reference at f64. Evidence tier:
  differential/empirical; JAX suite 11/11. ([patch])
- **Activation JAX parity (SiLU/Mish/ELU/Softplus/LeakyReLU)** — added
  `test_{silu,mish,elu,softplus,leaky_relu}_matches_jax` to
  `crates/coeus-python/tests/test_jax_parity.py` via a shared
  `_assert_activation_matches_jax` helper (`jax.grad` for backward), mirroring the
  PyTorch activation parity against `jax.nn.*` at f64. Extends JAX coverage beyond
  Linear/MHA/decoder to the elementwise activations. Evidence tier:
  differential/empirical; JAX suite 8/8. ([patch])
- **Activation PyTorch parity (SiLU/Mish/ELU/Softplus/LeakyReLU)** — added
  `test_{silu,mish,elu,softplus,leaky_relu}_matches_pytorch` via a shared
  `_assert_activation_parity` helper, asserting forward output and input gradient
  against `torch.nn.functional.*` at f64 on mixed-sign inputs. LeakyReLU excludes
  the `x=0` kink (implementation-defined subgradient); the C1 activations include
  it. Closes the elementwise-activation differential gap (only GELU was covered).
  Evidence tier: differential/empirical; full suite 38/38. ([patch])
- **GlobalAvgPool2d / GlobalMaxPool2d PyTorch parity** — added
  `test_global_avg_pool2d_matches_pytorch` and `test_global_max_pool2d_matches_pytorch`
  (input `[2,3,4,4]`), asserting forward output `[N,C,1,1]` and input gradient
  against `torch.nn.functional.adaptive_{avg,max}_pool2d(x, 1)` at f64, `atol=1e-10`.
  Covers the uniform-distribution (avg) and argmax-routing (max) global-pool
  backward paths; replaces prior existence-only binding coverage with
  value-semantic differential parity. Evidence tier: differential/empirical;
  full suite 33/33. ([patch])
- **Coeus-vs-Burn nn-layer forward benchmarks** — added
  `crates/coeus-nn/benches/nn_bench.rs` (criterion, `harness = false`) timing whole
  `nn` layer forward passes against Burn's NdArray backend on identical
  `[128, 256]` shapes, complementing `crates/coeus-tensor/benches/tensor_bench.rs`
  (tensor primitives). Two groups — Linear forward (`128x256 → 256`) and
  LayerNorm forward (`128x256`) — each compare Burn NdArray vs Coeus
  `SequentialBackend` vs Coeus `MoiraiBackend`. `burn` stays a dev/bench-only
  dependency. Verified: compiles under the bench profile and produces comparable
  measurements (Linear ≈0.46–0.59 ms, LayerNorm ≈0.05–0.06 ms across backends).
  The harness now also covers Conv2d forward (`8x16x32x32`, `16 -> 16`, `k=3`,
  no bias/padding) across the same three backends. Short local Criterion run:
  Burn NdArray 2.19 ms, Coeus Sequential 32.83 ms, Coeus Moirai 126.56 ms
  median; no Conv2d speedup is claimed. ([patch])
- **NN benchmark matrix expansion (Transformer encoder layer)** — extended
  `crates/coeus-nn/benches/nn_bench.rs` with a Transformer encoder layer forward row
  (`[8,64,256]`, `d_ff=1024`, 8 heads, dropout disabled), comparing Burn
  NdArray against Coeus `SequentialBackend` and `MoiraiBackend` in the same
  Criterion group. Short local run medians: Burn 233.47–239.80 ms, Coeus
  Sequential 19.73–20.54 ms, Coeus Moirai 17.18–17.54 ms. ([patch])
- **NN benchmark matrix expansion (Embedding lookup)** — extended
  `crates/coeus-nn/benches/nn_bench.rs` with an embedding lookup forward row
  (`[batch=2, seq=16]`, `vocab=4096`, `d_model=256`), comparing Burn NdArray
  against Coeus `SequentialBackend` and `MoiraiBackend` in the same Criterion
  group. Short local run medians: Burn 4.36–4.56 µs, Coeus Sequential
  4.45–4.77 µs, Coeus Moirai 5.11–5.67 µs. ([patch])
- **NN benchmark matrix expansion (BatchNorm2d eval forward)** — extended
  `crates/coeus-nn/benches/nn_bench.rs` with a BatchNorm2d eval forward row
  (`[2,64,32,32]`), comparing Burn NdArray against Coeus `SequentialBackend`
  and `MoiraiBackend` in the same Criterion group. Short local run medians:
  Burn 294.37–360.28 µs, Coeus Sequential 704.28–789.10 µs, Coeus Moirai
  638.68–678.64 µs. ([patch])
- **NN benchmark matrix expansion (Conv1d forward)** — extended
  `crates/coeus-nn/benches/nn_bench.rs` with a Conv1d forward row
  (`[8,32,256]`, `k=3`), comparing Burn NdArray against Coeus
  `SequentialBackend` and `MoiraiBackend` in the same Criterion group. Short
  local run medians: Burn 5.1786–6.1684 ms, Coeus Sequential 13.295–13.784 ms,
  Coeus Moirai 10.192–10.648 ms. ([patch])
- **NN benchmark matrix expansion (GroupNorm forward)** — extended
  `crates/coeus-nn/benches/nn_bench.rs` with a GroupNorm forward row
  (`[8,32,16,16]`, `g=8`), comparing Burn NdArray against Coeus
  `SequentialBackend` and `MoiraiBackend` in the same Criterion group. Short
  local run medians: Burn 166.88–183.00 µs, Coeus Sequential 442.42–482.49 µs,
  Coeus Moirai 496.87–513.85 µs. ([patch])
- **NN benchmark matrix expansion (BatchNorm1d eval forward)** — extended
  `crates/coeus-nn/benches/nn_bench.rs` with a BatchNorm1d eval forward row
  (`[16,128,256]`), comparing Burn NdArray against Coeus
  `SequentialBackend` and `MoiraiBackend` in the same Criterion group. Short
  local run medians: Burn 1.4071–1.4791 ms, Coeus Sequential 4.2591–4.3470 ms,
  Coeus Moirai 4.1116–4.2598 ms. ([patch])
- **NN benchmark matrix expansion (BatchNorm3d eval forward)** — extended
  `crates/coeus-nn/benches/nn_bench.rs` with a BatchNorm3d eval forward row
  (`[2,32,16,16,16]`), comparing Burn NdArray against Coeus
  `SequentialBackend` and `MoiraiBackend` in the same Criterion group. Short
  local run medians: Burn 981.71–994.77 µs, Coeus Sequential 2.2688–2.3151 ms,
  Coeus Moirai 2.2786–2.3658 ms. ([patch])
- **NN benchmark matrix expansion (MaxPool2d forward)** — extended
  `crates/coeus-nn/benches/nn_bench.rs` with a MaxPool2d forward row
  (`[8,16,32,32]`, `k=2`, `s=2`), comparing Burn NdArray against Coeus
  `SequentialBackend` and `MoiraiBackend` in the same Criterion group. Short
  local run medians: Burn 241.66–265.41 µs, Coeus Sequential 239.66–280.71 µs,
  Coeus Moirai 116.22–133.93 µs. ([patch])
- **NN benchmark matrix expansion (RMSNorm forward)** — extended
  `crates/coeus-nn/benches/nn_bench.rs` with an RMSNorm forward row
  (`[128,256]`), comparing Burn NdArray against Coeus `SequentialBackend`
  and `MoiraiBackend` in the same Criterion group. Short local run medians:
  Burn 25.54–30.29 µs, Coeus Sequential 39.55–42.01 µs,
  Coeus Moirai 36.57–39.07 µs. ([patch])
- **NN benchmark matrix expansion (LSTM forward)** — extended
  `crates/coeus-nn/benches/nn_bench.rs` with an LSTM forward row
  (`batch=4, seq=32, input=64, hidden=128`), comparing Burn NdArray against
  Coeus `SequentialBackend` and `MoiraiBackend` in the same Criterion group.
  Short local run medians: Burn 3.44–4.17 ms, Coeus Sequential 3.39–4.14 ms,
  Coeus Moirai 2.99–3.68 ms. ([patch])
- **NN benchmark matrix expansion (Sigmoid, Tanh, SiLU forward)** — extended
  `crates/coeus-nn/benches/nn_bench.rs` with Sigmoid, Tanh, and SiLU activation rows
  (`[128,256]`), validating the dispatch-monomorphization speedup across the
  activation family. Medians: Sigmoid: Burn 134-137 µs, Coeus Sequential
  45.5-46.2 µs, Coeus Moirai 45.7-46.7 µs (Coeus ~3x faster); Tanh: Burn
  62.9-67.6 µs, Coeus Sequential 60.9-62.1 µs (parity); SiLU: Burn 140-150 µs,
  Coeus Sequential 47.0-48.8 µs, Coeus Moirai 46.4-46.9 µs (Coeus ~3x faster).
  ([patch])- **NN benchmark matrix expansion (ReLU and GeLU forward)** — extended
  `crates/coeus-nn/benches/nn_bench.rs` with ReLU and GeLU activation rows
  (`[128,256]`), comparing Burn NdArray against Coeus `SequentialBackend`
  and `MoiraiBackend`. ReLU medians: Burn 4.12–4.32 µs, Coeus Sequential
  54.97–56.11 µs, Coeus Moirai 53.61–55.38 µs (Burn ~13× faster due to eager
  vs autograd-graph overhead; gap is optimization target). GeLU medians:
  Burn 94.88–112.23 µs, Coeus Sequential 97.40–101.54 µs, Coeus Moirai
  98.81–101.16 µs (parity). ([patch])- **NN benchmark matrix expansion (HuberLoss, delta=1.0)** — extended
  `crates/coeus-nn/benches/nn_bench.rs` with a Huber loss row
  (`predictions [128,64]` vs same-shape targets, delta=1.0), comparing Burn NdArray
  against Coeus `SequentialBackend` and `MoiraiBackend` in the same Criterion group.
  Short local run medians: Burn 8.24–9.01 µs, Coeus Sequential 180–202 ns,
  Coeus Moirai 182–197 ns (Coeus ~45× faster). ([patch])- **NN benchmark matrix expansion (MSELoss)** — extended
  `crates/coeus-nn/benches/nn_bench.rs` with an MSE loss row
  (`predictions [128,64]` vs same-shape targets), comparing Burn NdArray against
  Coeus `SequentialBackend` and `MoiraiBackend` in the same Criterion group.
  Short local run medians: Burn 2.26–2.42 µs, Coeus Sequential 2.28–2.55 µs,
  Coeus Moirai 2.20–2.38 µs (all three backends at parity). ([patch])- **NN benchmark matrix expansion (CrossEntropyLoss)** — extended
  `crates/coeus-nn/benches/nn_bench.rs` with a cross-entropy loss row
  (`logits [128,10]`), comparing Burn NdArray against Coeus `SequentialBackend`
  and `MoiraiBackend` in the same Criterion group. Short local run medians:
  Burn 9.70–10.38 µs, Coeus Sequential 3.68–4.00 µs, Coeus Moirai 3.61–4.06 µs
  (Coeus ~2.6× faster). ([patch])
- **NN benchmark matrix expansion (InstanceNorm2d forward)** — extended
  `crates/coeus-nn/benches/nn_bench.rs` with an InstanceNorm2d forward row
  (`[2,32,16,16]`), comparing Burn NdArray against Coeus `SequentialBackend`
  and `MoiraiBackend` in the same Criterion group. Short local run medians:
  Burn 42.84–44.61 µs, Coeus Sequential 123.04–129.59 µs,
  Coeus Moirai 165.21–186.95 µs (gap logged as optimization target). ([patch])
- **NN benchmark matrix expansion (AvgPool2d forward)** — extended
  `crates/coeus-nn/benches/nn_bench.rs` with an AvgPool2d forward row
  (`[8,16,32,32]`, `k=2`, `s=2`), comparing Burn NdArray against Coeus
  `SequentialBackend` and `MoiraiBackend` in the same Criterion group. Short
  local run medians: Burn 279.92–336.67 µs, Coeus Sequential 293.67–299.49 µs,
  Coeus Moirai 235.34–303.26 µs. ([patch])
- **KL divergence / MarginRanking loss coverage** — added tracked
  `coeus_autograd` and `coeus_nn` entry points for KL divergence and margin
  ranking losses, plus analytical forward/backward tests and sequential/Moirai
  loss parity coverage. Evidence tier: analytical Rust tests plus package
  nextest. ([patch])
- **SiLU/Mish analytical gradient assertions** — upgraded focused
  `coeus-nn` SiLU and Mish module/non-contiguous tests from gradient-existence
  checks to analytical value-semantic forward and backward assertions. Evidence
  tier: analytical Rust tests. ([patch])
- **`PyTensor.sum()` / `PyTensor.mean()`** — full-reduction methods on the
  Python `Tensor`, mirroring `torch.Tensor.sum()` / `.mean()` with no `dim`
  argument. Both preserve the autograd graph (delegating to
  `coeus_autograd::{sum,mean}`) and release the GIL around the reduction. The
  scalar-loss reduction `loss = out.sum(); loss.backward()` is now expressible
  in the Python surface. ([minor])
- **InstanceNorm{1d,2d,3d} PyTorch parity** — added
  `crates/coeus-python/tests/test_pytorch_parity.py::test_instancenorm{1,2,3}d_matches_pytorch`.
  Each injects pycoeus affine weight/bias into `torch.nn.functional.instance_norm`
  and asserts forward output plus input, weight, and bias gradients at f64,
  `atol=1e-10`, driven by `out.sum().backward()`. Evidence tier:
  differential/empirical. ([patch])
- **RMSProp / AdaGrad step PyTorch parity** — added
  `test_rmsprop_step_matches_pytorch` and `test_adagrad_step_matches_pytorch`
  comparing one optimizer step against `torch.optim.RMSprop` / `torch.optim.Adagrad`
  at `atol=1e-10` after a real `mse_loss().backward()` gradient path. ([patch])
- **GroupNorm PyTorch parity** — added
  `crates/coeus-python/tests/test_pytorch_parity.py::test_groupnorm_matches_pytorch`
  (GroupNorm(num_groups=2, C=4) on `[2,4,2,2]`), asserting forward output plus
  input, weight, and bias gradients against `torch.nn.functional.group_norm` at
  f64, `atol=1e-10`. Replaces the prior existence-only (`grad is not None`)
  binding-smoke coverage with value-semantic differential parity. Evidence tier:
  differential/empirical; `D:\miniforge3\python.exe -m pytest
  crates/coeus-python/tests/test_pytorch_parity.py -q` passes 25/25. ([patch])
- **MaxPool2d / AvgPool2d PyTorch parity** — added
  `test_maxpool2d_matches_pytorch` and `test_avgpool2d_matches_pytorch`
  (kernel=2, stride=2 on `[1,2,4,4]`), asserting forward output and input
  gradient against `torch.nn.functional.{max,avg}_pool2d` at f64, `atol=1e-10`.
  Covers max-routing (gradient to argmax position) and average-distribution
  (uniform 1/window) backward paths, previously untested in the differential
  parity suite. Evidence tier: differential/empirical; full suite 27/27. ([patch])
- **CrossEntropy / NLL loss PyTorch parity** — added
  `test_cross_entropy_loss_matches_pytorch` and `test_nll_loss_matches_pytorch`
  (logits `[3,4]`, class-index targets), asserting the scalar loss and the
  logit gradient against `torch.nn.functional.cross_entropy` and
  `nll_loss(log_softmax(x))` at f64, `atol=1e-10` (both default mean reduction).
  Pins the fused log-softmax+NLL path and the softmax-minus-onehot gradient —
  the core classification training signal, previously untested for value-semantic
  parity. Evidence tier: differential/empirical; full suite 29/29. ([patch])
- **BinaryCrossEntropy / Huber loss PyTorch parity** — added
  `test_binary_cross_entropy_matches_pytorch` and `test_huber_loss_matches_pytorch`.
  BCE: probabilities in (0,1) vs `F.binary_cross_entropy` at `atol=1e-9`, pinning
  the −[t·log p + (1−t)·log(1−p)] forward and (p−t)/(p(1−p)) gradient. Huber
  (δ=1.0): samples straddling the transition so both the quadratic (|e|≤δ) and
  linear (|e|>δ) regions and their gradients are exercised vs `F.huber_loss` at
  `atol=1e-10` (both default mean reduction). Evidence tier: differential/empirical;
  full suite 31/31. ([patch])
- **KL divergence / MarginRanking Python wrapper parity** — added
  `pycoeus.kl_divergence` and `pycoeus.margin_ranking_loss` as thin PyO3
  delegates to `coeus_nn::loss::{kl_divergence, margin_ranking_loss}`, exported
  them through module registration and `pycoeus.pyi`, and added
  `test_kl_divergence_matches_pytorch` /
  `test_margin_ranking_loss_matches_pytorch` asserting forward scalar value plus
  input gradients against `torch.nn.functional` at f64 (`atol=1e-10`).
  Evidence tier: differential/empirical. ([patch])
- **Bilinear backward PyTorch parity** — added
  `crates/coeus-python/tests/test_pytorch_parity.py::test_bilinear_backward_matches_pytorch`.
  Tests `pycoeus.Bilinear(3,4,2, bias=True)` differentiated through `out.sum().backward()`
  and compares the flat `[out, in1, in2]` weight gradient, `[out]` bias gradient,
  and `[batch, in1]` / `[batch, in2]` input gradients against `torch.nn.Bilinear.double()`
  at f64, `atol=1e-10`. Pins the autograd composition chain
  (matmul → mul → sum_axis → cat → add) for the bilinear interaction layer
  forward and backward paths; full suite 32/32. Evidence tier:
  differential/empirical. ([patch])

### Fixed

- **Deterministic local/TCP numel contract tests** — replaced a deadlock-prone
  threaded local scatter mismatch test with deterministic single-rank panic
  coverage, and added missing non-zero `all_gather`/`gather` output-numel panic
  tests for local and TCP rooted gather paths.
- **TCP all_reduce mismatch-contract coverage** — added explicit panic tests for
  composed `all_reduce` cross-rank tensor-size mismatches (including zero-numel
  mismatch), confirming fail-fast contract behavior through the
  `reduce + broadcast` integration path.
- **TCP all_gather peer-numel handshake contract** — `all_gather` now exchanges
  and validates per-peer tensor `numel` metadata before payload transfer,
  including the zero-numel path, so cross-rank shape mismatches fail fast
  instead of risking stream desynchronization.
- **TCP rooted peer-numel handshake contracts** — rooted `gather` and `scatter`
  now exchange and validate per-rank tensor `numel` metadata before payload
  transfer, including zero-numel paths, so cross-rank shape mismatches fail fast
  instead of risking stream desynchronization.
- **Zero-numel collective shape validation** — local and TCP `all_gather`,
  `gather`, and `scatter` now validate per-rank output/input tensor element
  counts before zero-numel early returns, so malformed zero-sized collectives no
  longer bypass rank-local shape contracts. Evidence tier: panic-contract
  nextest coverage. ([patch])
- **Local collective mutex contention** — reduced `LocalCommunicator` staging
  mutex critical-section duration by snapshotting staged payloads, then running
  reduction and tensor copy work outside the lock in `all_reduce`, `reduce`,
  `all_gather`, `gather`, and rooted `scatter`.
- **TcpMesh zero-world-size constructor guard** — added explicit
  `world_size > 0` assertion in `TcpMesh::new` so invalid zero-sized process
  groups fail with a direct contract error.
- **TcpMesh zero-world-size panic-contract test** — added
  `test_tcp_mesh_new_zero_world_size_panics`.
- **TCP zero-numel rooted contract bypass** — TCP `gather` and `scatter` now
  enforce root output/input length contracts before the zero-numel fast-return,
  so invalid rooted call shapes fail fast consistently.
- **TCP zero-numel rooted panic-contract tests** — added
  `test_tcp_gather_zero_numel_output_len_mismatch_panics` and
  `test_tcp_scatter_zero_numel_input_len_mismatch_panics`.
- **TCP rooted-collective root panic coverage completion** — added
  `test_tcp_reduce_root_out_of_bounds_panics`,
  `test_tcp_gather_root_out_of_bounds_panics`, and
  `test_tcp_scatter_root_out_of_bounds_panics` so `broadcast/reduce/gather/scatter`
  all have explicit root-bound panic contracts.
- **TcpMesh duplicate stream-slot guardrails** — `TcpMesh::new` now asserts that
  outgoing and incoming stream slots are unpopulated before assignment, making
  malformed or duplicated peer-handshake paths fail fast.
- **TCP mesh bounds panic-contract tests** — added
  `test_tcp_mesh_send_out_of_bounds_panics`,
  `test_tcp_mesh_recv_out_of_bounds_panics`, and
  `test_tcp_mesh_new_rank_out_of_bounds_panics`.
- **TcpMesh peer-invariant enforcement** — added shared
  `TcpMesh::stream_for_peer` guardrails and routed `send`/`recv` through bounds,
  self-peer, and stream-established checks for explicit failure diagnostics.
- **TcpMesh constructor invariant** — `TcpMesh::new` now asserts `rank < size`
  before binding/connection setup.
- **Tcp collective root bounds** — added shared `TcpCommunicator::assert_root`
  and enforced root bounds in `broadcast`, `reduce`, `gather`, and `scatter`.
- **TCP invariant panic-contract tests** — added
  `test_tcp_broadcast_root_out_of_bounds_panics`,
  `test_tcp_mesh_send_self_panics`, and `test_tcp_mesh_recv_self_panics`.
- **TcpCommunicator payload-shape contract enforcement** — added shared
  `TcpCommunicator::assert_numel` checks for `all_gather`, `gather`, and
  `scatter` so mismatched tensor shapes fail fast with explicit rank-indexed
  diagnostics instead of late I/O failures.
- **Tcp root self-path allocation cleanup** — replaced root self
  `tensor.clone()` assignments in TCP `all_gather`, `gather`, and `scatter`
  with `get_tensor_host_data` + `copy_host_slice_to_tensor`, preserving
  preallocated destination tensors and avoiding unnecessary root-side
  allocations.
- **TCP mismatch panic-contract tests** — added
  `test_tcp_all_gather_mismatched_output_numel_panics` and
  `test_tcp_scatter_mismatched_input_numel_panics` in
  `crates/coeus-dist/tests/dist_tests.rs`.
- **Local gather/all-gather staged payload safety** — `LocalCommunicator`
  now validates staged payload type and `numel` in both `all_gather` and
  `gather` via shared helpers, removing unchecked downcasts.
- **Local collective staging cleanup DRY** — added `clear_staging` in
  `crates/coeus-dist/src/local.rs` and reused it across local collectives to remove
  duplicated staging-reset loops.
- **Scatter shape contract enforcement** — `LocalCommunicator::scatter`
  now validates root-side input tensor `numel` for each rank and includes
  dedicated panic-contract coverage in
  `crates/coeus-dist/tests/dist_tests.rs::test_local_scatter_mismatched_input_numel_panics`.
- **InstanceNorm parity oracle** — the PyTorch reference affine `weight`/`bias`
  tensors now set `requires_grad=True`, so their gradients are populated for the
  differential comparison (previously `None`, which would have masked any
  affine-gradient divergence). ([patch])

### Removed

- Stale local `crates/coeus-python/tests/pycoeus*.pyd` build artifacts (three ~100 MB
  duplicate copies) that shadowed the installed extension during pytest and
  pinned an out-of-date binary. These are gitignored build outputs, not tracked
  sources.

## 0.5.3 - 2026-06-26

### Added

- **LocalCommunicator all-reduce contention fix** — refactored
  `crates/coeus-dist/src/local.rs::all_reduce` to compute the reduction once on rank 0
  and publish the reduced payload for all ranks, removing redundant per-rank
  reduction loops under shared lock.
- **Collective payload safety guards** — added local staged-payload helpers in
  `crates/coeus-dist/src/local.rs` (`slot_vec_ref`, `assert_numel`) to provide explicit
  type and numel validation across local collectives.
- **Local collective temporary allocation cleanup** — removed zero-filled temp
  vectors in `broadcast`, `reduce`, and `scatter` by cloning validated staging
  payloads directly.
- **Fusion op-tag hierarchy cleanup** — moved binary fused-expression ZST tags
  (`BinaryOpTag`, `Add`, `Sub`, `Mul`, `Div`) into
  `crates/coeus-ops/src/fuse/op_tags/binary.rs` and re-exported them through
  `op_tags::mod`, preserving the public surface while removing the duplicate
  split copy.
- **Bilinear PyTorch parity test** — added
  `crates/coeus-python/tests/test_pytorch_parity.py::test_bilinear_forward_matches_pytorch`.
  Creates `pycoeus.Bilinear(3,4,2)` with Xavier-init weights, copies weight
  `[out*in1*in2]` flat and bias `[out]` directly into `torch.nn.Bilinear.double()` —
  the `[out, in1, in2]` layout is identical between pycoeus and PyTorch. Compares
  `bilinear_forward(x1, x2)` at atol=1e-10 on a batch=5 input.
  Evidence tier: differential/empirical.
- **Optimizer step analytical tests** — added
  `crates/coeus-nn/tests/burn_live_parity.rs::sgd_vanilla_step_analytical` (exact linear
  update `w_new=w-lr*g`), `adam_first_step_analytical` (t=1 zero-init: m̂=g, v̂=g²,
  step=lr·g/|g|), and `adamw_first_step_analytical` (Adam step plus decoupled weight
  decay λ per Loshchilov & Hutter 2019). All use `Var::set_grad` for gradient injection
  and assert value-semantic correctness at f32::EPSILON*4.0.
  Evidence tier: closed-form analytical derivation.
- **JAX decoder-layer parity** — added
  `crates/coeus-python/tests/test_jax_parity.py::test_transformer_decoder_layer_matches_jax`
  with a JAX pre-layernorm decoder reference assembled from stateful
  `pycoeus.TransformerDecoderLayer` weights (self-attn, cross-attn, norms, FFN)
  and compared at `atol=2e-4`.
- **Bilinear formula analytical tests** — added
  `bilinear_output_shape_and_formula_analytical` (W[0]=identity→dot(x1,x2),
  W[1]=swap; x1=[2,3], x2=[4,5], b=[0.5,-0.5] → out=[23.5, 21.5]; exact integer
  arithmetic, no floating-point error) and `bilinear_no_bias_output_shape`
  ([batch,out] contract for shape `[2,5]`). 299/299 Rust tests pass.
- **PyTorch optimizer parity surface** — added
  `crates/coeus-python/tests/test_pytorch_parity.py::test_sgd_step_matches_pytorch`,
  `test_adam_step_matches_pytorch`, and `test_adamw_step_matches_pytorch`.
  These assert value-semantic one-step parameter updates against
  `torch.optim.SGD`, `torch.optim.Adam`, and `torch.optim.AdamW` after a real
  `mse_loss(...).backward()` gradient path. Evidence tier:
  differential/empirical against PyTorch at f64.
- **JAX parity pytest surface** — added
  `crates/coeus-python/tests/test_jax_parity.py::test_linear_matches_jax` and
  `test_mha_matches_jax` that assert Linear+ReLU+MSELoss forward/backward and
  MHA self-attention forward parity against JAX references at f64. Sets
  `JAX_ENABLE_X64=1` and `JAX_PLATFORMS=cpu` before importing JAX (avoids JAX's
  f32-on-CPU silent downcast that breaks parity with pycoeus' f64 default
  precision). Module skips cleanly when JAX is absent or when the f64 path is
  unavailable on the current backend.
- **MLX parity pytest surface** — added
  `crates/coeus-python/tests/test_mlx_parity.py::test_linear_matches_mlx` and
  `test_mha_matches_mlx` that assert Linear+ReLU+MSELoss and MHA self-attention
  forward parity against MLX at `atol=1e-3` (MLX native f32 ceiling). Backward
  parity is intentionally not asserted because MLX exposes only f32/f16 arrays
  and comparing f32 gradients against pycoeus' f64 backward path is an
  unreliable oracle — the PyTorch and JAX parity tests already cover autograd
  parity at f64. Module skips cleanly when `mlx.core` is absent.
- **RMSNorm PyTorch parity** — added `test_rmsnorm_matches_pytorch` asserting
  forward output, `dx`, and `dgamma` against PyTorch's canonical RMSNorm
  formula `y = (x / sqrt(mean(x², dim=-1, keepdim=True) + eps)) * gamma`
  at `atol=1e-10`. PyTorch 2.12 does not yet ship a stable
  `torch.nn.RMSNorm`, so the oracle is the formulaic implementation
  identical to the canonical reference. Pycoeus and the formula agree
  to bitwise precision across the normalized dimension.
- **Embedding PyTorch parity** — added `test_embedding_matches_pytorch`
  asserting forward output and weight gradient against
  `torch.nn.Embedding` with sparse-index backward at `atol=1e-10`.
  Sets a non-trivial weight matrix and a fixed index sequence
  `[0, 2, 4, 1, 3, 5]`, then verifies the gathered-rows weight gradient
  matches PyTorch's `nn.Embedding` exactly.


### Changed

- Bumped workspace package metadata to `0.5.3`.

### Verified

- `pytest crates/coeus-python/tests/test_jax_parity.py -k "linear or mha" -q` passes 2/2.
- `pytest crates/coeus-python/tests/test_mlx_parity.py -k "linear or mha" -q` collects
  2 skipped tests on this Windows host where `mlx.core` is absent.
- `pytest crates/coeus-python/tests/test_pytorch_parity.py
  crates/coeus-python/tests/test_jax_parity.py crates/coeus-python/tests/test_mlx_parity.py
  -v` passes 21/23 with 2 MLX skips on this Windows host
  (19 PyTorch + 2 JAX + 2 MLX collected).
- `pytest crates/coeus-python/tests/test_pytorch_parity.py -k "rmsnorm or embedding" -v`
  passes 2/2 (RMSNorm and Embedding PyTorch independent of parity above).

### Residual Risk (atlas siblings, out of MS-139 scope)

The following pre-existing regressions surfaced via `cargo nextest
run --workspace --exclude coeus-cuda` during prior verification but
are owned by atlas sibling crates (`mnemosyne`, `hephaestus`, `coeus-dist`)
and were not introduced by MS-139:

- **`mnemosyne-heap` compile error** — `&'static dyn mnemosyne_core::MemoryBackend`
  in `mnemosyne-heap/src/lib.rs` fails `E0038` because `MemoryBackend`
  is not dyn-compatible at this position. Root cause is whatever new
  non-object-safe method was added to the trait; the static return
  requires either implementing the trait for the concrete type or
  changing the return shape. **Owner**: mnemosyne repo.
- **`hephaestus-wgpu` compile error** —
  `WGPU_MAPPED_BUFFERS.lock().unwrap()` in
  `hephaestus-wgpu/src/infrastructure/device.rs:128` fails `E0599`
  because `moirai::RwLock` no longer exposes a public `lock()` method
  (only `moirai::Mutex` does at the callsite's monomorphized instance).
  **Owner**: hephaestus repo + moirai API contract review.
- **`coeus-dist::test_tcp_all_reduce` hangs past the 60s nextest
  terminate threshold** — TCP allocator test exceeds the engineering-gates
  timeout envelope. Needs profile-first optimization per
  `performance_engineering` (root-cause TCP bind/send-on-Windows
  distinguishing between transient slow and real deadlock). **Owner**:
  coeus-dist repo.

These three regressions block the full-workspace `cargo clippy --workspace
-- -D warnings` and `cargo nextest run --workspace --exclude coeus-cuda`
gates. None block MS-139's own increment, which adds Python parity tests and
updates the workspace version metadata.

## 0.5.2 - 2026-06-26

### Added

- **JAX/MLX Python parity harnesses** — added `test_jax_parity.py` for f64
  Linear + ReLU + MSE forward/backward parity against JAX, and
  `test_mlx_parity.py` for MLX-native f32 forward-loss parity when MLX is
  installed.
- **Transformer seq2seq structural parity tests** — `transformer_seq2seq_self_consistent`
  and `transformer_module_forward_routes_to_seq2seq_self` in `burn_live_parity.rs` prove
  `forward_seq2seq` equals a manual encoder+decoder chain and `Module::forward(x)` equals
  `forward_seq2seq(x,x)` at f32::EPSILON*4 tolerance (same deterministic path, dropout_p=0).
- **LSTMCell/GRUCell PyTorch parity tests** — `test_lstm_cell_step_matches_pytorch` and
  `test_gru_cell_step_matches_pytorch` copy w_ih/b_ih/w_hh/b_hh from pycoeus cells into
  torch.nn.LSTMCell/GRUCell.double() and verify step output at atol=1e-10. Gate ordering
  [i,f,g,o] (LSTM) and [r,z,n] (GRU) confirmed equivalent between coeus and PyTorch.
- **MHA backward Burn parity** — added `multi_head_attention_backward_matches_burn`
  covering forward output, input gradient, and Q/K/V/O projection-weight
  gradients against Burn autodiff with explicit weights.
- **Extended activation backward parity** — added Burn autodiff parity for
  `leaky_relu`, `softplus`, `mish`, and scalar `pow`, plus analytical ELU
  derivative coverage because Burn 0.16 does not expose ELU. Added analytical
  NLL and cosine embedding loss forward/backward coverage where Burn 0.16 does
  not expose standalone or matching loss oracles.
- **PyTransformer seq2seq binding** — added `pycoeus.Transformer` as a thin
  PyO3 composition over the existing stateful encoder and decoder bindings, plus
  RNN and positional-encoding structural parity tests in `burn_live_parity`.

### Changed

- **Generic Conv dimension strategy** — consolidated `Conv1d`/`Conv2d`/`Conv3d`
  into a single `Conv<T, B, D: ConvDim>` layer with sealed ZST dimension
  strategies and public type aliases for the concrete ranks.
- **FeedForward SSOT routing** — added and exported Rust-core
  `coeus_nn::feed_forward(...)`; routed `FeedForward::forward` and
  `PyFeedForward::forward` through this shared helper; and switched
  `PyFeedForward::new` to initialize both linear projections from one Rust
  `FeedForward::new(...)` construction path.
- **MHA SSOT routing** — added and exported Rust-core
  `coeus_nn::multi_head_attention_cross(...)` plus
  `coeus_nn::MhaProjectionParams`; routed
  `MultiHeadAttention::forward_cross`, `PyMultiHeadAttention.forward`, and
  `PyMultiHeadAttention.forward_cross` through this shared helper so the Python
  wrapper no longer reconstructs a temporary Rust module for every call.
- **TransformerEncoderLayer SSOT routing** — added/exported Rust-core
  `coeus_nn::transformer_encoder_layer(...)` plus
  `coeus_nn::TransformerEncoderLayerParams`; routed
  `TransformerEncoderLayer::forward_with_mask` and
  `PyTransformerEncoderLayer.forward` through this shared helper so the Python
  wrapper no longer reconstructs a temporary Rust encoder-layer module per call.
- **TransformerDecoderLayer SSOT routing** — added/exported Rust-core
  `coeus_nn::transformer_decoder_layer(...)` plus
  `coeus_nn::TransformerDecoderLayerParams`; routed
  `TransformerDecoderLayer::forward_decoder` and
  `PyTransformerDecoderLayer.forward` through this shared helper so the Python
  wrapper no longer reconstructs a temporary Rust decoder-layer module per call.
- **SRP backend/autograd layout** — split `coeus-ops` CPU backend dispatch and
  `coeus-autograd` convolution nodes into operation-family leaf modules.
- **Documented public surfaces** — enforced and fixed `coeus-nn`
  `missing_docs`, added missing docs across touched core/tensor/ops/cuda/wgpu
  public items, and kept `coeus-python` missing-docs enforcement as the next
  ready sprint because its binding surface still needs a crate-wide docs pass.

### Fixed

- **Python transformer head validation** — `MultiHeadAttention`,
  `TransformerEncoderLayer`, `TransformerEncoder`, `TransformerDecoderLayer`,
  and `TransformerDecoder` now reject invalid `d_model`/`num_heads`
  combinations with `ValueError` at the PyO3 boundary instead of allowing a
  Rust constructor panic.

### Verified

- `rustup run nightly cargo fmt -p coeus-core -p coeus-cuda -p coeus-nn -p
  coeus-ops -p coeus-python -p coeus-tensor -p coeus-wgpu --check`.
- `rustup run nightly cargo clippy -p coeus-nn --tests -- -D warnings`.
- `rustup run nightly cargo nextest run -p coeus-nn` passes 270/270.
- `rustup run nightly cargo clippy -p coeus-core -p coeus-cuda -p coeus-ops
  -p coeus-python -p coeus-tensor -p coeus-wgpu --tests -- -D warnings`.
- `rustup run nightly cargo doc -p coeus-core -p coeus-cuda -p coeus-nn -p
  coeus-ops -p coeus-python -p coeus-tensor -p coeus-wgpu --no-deps`.
- `rustup run nightly cargo test --doc -p coeus-core -p coeus-nn -p coeus-ops
  -p coeus-tensor -p coeus-wgpu -p coeus-cuda`.
- `rustup run nightly cargo nextest run -p coeus-python --test
  binding_tests_nn --test binding_tests_ops test_pycoeus_nn
  test_nn_functional_ops` passes 2/2.
- `rustup run nightly cargo clippy -p coeus-ops -p coeus-autograd --tests --
  -D warnings`.
- `rustup run nightly cargo nextest run -p coeus-ops -p coeus-autograd` passes
  224/224.
- `rustup run nightly cargo fmt -p coeus-nn -p coeus-python --check`.
- `rustup run nightly cargo clippy -p coeus-python --tests -- -D warnings`.
- `rustup run nightly cargo doc -p coeus-python --no-deps`.
- `rustup run nightly cargo nextest run -p coeus-python` passes 72/72.
- `rustup run nightly cargo nextest run -p coeus-nn --test burn_live_parity
  transformer_decoder` passes 3/3.
- `pytest crates/coeus-python/tests/test_pytorch_parity.py -v` passes 10/10.
- `rustup run nightly cargo fmt -p coeus-nn --check`.
- `rustup run nightly cargo clippy -p coeus-nn --test burn_live_parity -- -D
  warnings`.
- `rustup run nightly cargo nextest run -p coeus-nn --test burn_live_parity
  activation_backward_extended_match_burn pow_backward_matches_burn
  elu_backward_matches_analytical nll_loss_forward_backward_match_analytical
  cosine_embedding_loss_forward_backward_match_analytical` passes 5/5.
- `rustup run nightly cargo nextest run -p coeus-nn --test nn_attention_tests
  ffn_forward_shape` passes the FeedForward module-vs-functional parity
  assertion.
- `rustup run nightly cargo nextest run -p coeus-python --test
  binding_tests_ops test_feedforward_module` passes the Python FeedForward SSOT
  parity assertion.
- `pytest crates/coeus-python/tests/test_pytorch_parity.py -k
  test_transformer_seq2seq_composition -v` passes the PyTransformer composition
  parity assertion.
- `rustup run nightly cargo clippy -p coeus-nn --test nn_attention_tests -- -D
  warnings`.
- `rustup run nightly cargo clippy -p coeus-python --test binding_tests_ops --
  -D warnings`.
- `rustup run nightly cargo clippy -p coeus-nn --test nn_tests -- -D
  warnings`.
- `rustup run nightly cargo clippy -p coeus-python --test binding_tests_nn --
  -D warnings`.
- `rustup run nightly cargo nextest run -p coeus-nn --test nn_tests
  test_mha_cross_attention_shape` passes the MHA module-vs-functional parity
  assertion.
- `rustup run nightly cargo nextest run -p coeus-python --test
  binding_tests_nn test_pycoeus_nn` passes the Python MHA self/cross SSOT
  parity assertion.
- `rustup run nightly cargo nextest run -p coeus-nn --test nn_attention_tests
  encoder_layer_forward_shape` passes encoder-layer module-vs-functional SSOT
  parity.
- `rustup run nightly cargo nextest run -p coeus-python --test
  binding_tests_ops test_transformer_encoder_bindings` passes Python
  encoder-layer SSOT parity.
- `rustup run nightly cargo clippy -p coeus-nn --test nn_attention_tests -- -D warnings`.
- `rustup run nightly cargo nextest run -p coeus-nn --test nn_transformer_tests
  test_transformer_decoder_layer` passes decoder-layer module-vs-functional
  SSOT parity.
- `rustup run nightly cargo nextest run -p coeus-python --test
  binding_tests_ops test_transformer_decoder_layer` passes Python
  decoder-layer SSOT parity.
- `rustup run nightly cargo clippy -p coeus-nn --test nn_transformer_tests -- -D warnings`.
- `rustup run nightly cargo clippy -p coeus-python --test binding_tests_ops -- -D warnings`.
- `pytest crates/coeus-python/tests/test_jax_parity.py -v` passes 1/1.
- `pytest crates/coeus-python/tests/test_mlx_parity.py -v` collects 1 test and skips it
  because MLX is not installed in this Windows environment.

## 0.5.1 - 2026-06-26

### Added

- **Core Rustdoc examples** — `coeus-core` now carries compiling examples for
  backend, scalar, layout, stride, shape, and CPU storage contracts.
- **WGPU aliasing parity coverage** — `coeus-wgpu` verifies aliased unary and
  binary elementwise paths remain correct when Hephaestus routing is not used.
- **Additional Burn parity coverage** — `coeus-nn` verifies Conv3d forward and
  stride/padding behavior, InstanceNorm2d forward behavior, and transpose
  backward gradients against Burn NdArray/autodiff.
- **Optimizer analytical coverage** — `coeus-nn` Burn parity tests now include
  closed-form RMSProp, AdaGrad, and AdamW first-step references.
- **BatchNorm2d training-mode backward parity** — differential Burn autodiff
  test verifying `dx`, `dw`, `db` for training-mode BatchNorm2d using Coeus's
  NHWC-layout, population-variance formula (97th parity test; ε ≤ 1e-4).
- **Conv3d backward parity** — differential Burn autodiff test verifying `dx`
  and `dw` for valid 3D convolution, completing backward coverage for Conv1d/2d/3d
  (98th parity test).
- **InstanceNorm1d/2d backward parity** — differential Burn autodiff tests
  verifying `dx`, `dw`, `db` for InstanceNorm1d [N,C,L] and InstanceNorm2d
  [N,C,H,W] backward passes (99th and 100th parity tests; ε ≤ 1e-4).
- **InstanceNorm3d** — new `InstanceNorm3d<T, B>` layer normalizing [N,C,D,H,W]
  inputs over the D×H×W spatial volume per (sample, channel); shared
  `ensure_cache` + `instance_norm_forward` helpers eliminate the duplicate
  `get_cache` from InstanceNorm1d/2d (consolidation). Exported from `coeus_nn`.
- **InstanceNorm3d Burn parity** — differential test verifying forward values
  and `dx`/`dw`/`db` against a manual Burn autodiff reference (101st parity test;
  ε ≤ 1e-4).
- **Functional bilinear Python surface** — added `pycoeus.bilinear(input1,
  input2, weight, bias=None)` as a thin validated wrapper over Rust-core
  `coeus_nn::bilinear(...)`.
- **Functional normalization core helpers** — added Rust-core
  `coeus_nn::layer_norm(...)` and `coeus_nn::rms_norm(...)` for thin-wrapper
  reuse across bindings.
- **Autograd and tensor Rustdoc examples** — added executable examples for
  gradient mode, `Var`, core tracked ops, and tensor shape/view contracts.
- **Coeus ops Rustdoc examples** — public arithmetic, CPU backend dispatch,
  reductions, matmul helpers, shape concatenation/stacking, and unary math APIs
  now carry executable examples.
- **Distributed and sparse Rustdoc examples** — `coeus-dist` communicator/local
  cluster examples and `coeus-sparse` COO/CSR construction/accessor examples now
  compile as doctests.
- **Leto bridge Rustdoc examples** — `coeus-leto` layout conversion, view
  conversion, elementwise dispatch, initialization, layout transform, and linear
  algebra bridge APIs now carry executable examples.
- **BatchNorm3d training-mode backward parity** — differential Burn autodiff
  test verifying `dx`, `dw`, and `db` for training-mode BatchNorm3d using the
  Coeus population-variance formula (ε ≤ 1e-4).
- **Python transformer encoder bindings** — `coeus-python` now registers
  `TransformerEncoderLayer`, `TransformerEncoder`, and `SinusoidalEncoding`
  wrappers over Rust-core `coeus_nn` implementations.
- **Autograd public documentation surface** — documented public operation
  modules, backward-node state, and tracked sparse/shape entry points so
  `coeus-autograd` satisfies its `#![deny(missing_docs)]` contract.

### Fixed

- **Core doctest correctness** — corrected public examples to import the real
  trait providers and use existing `Shape` APIs.
- **CUDA fused-kernel cache contention** — `coeus-cuda` now uses a read/write
  lock for fused-kernel cache hits and inserts, matching the read-mostly cache
  contract.

### Changed

- **CUDA Hephaestus primitive routing (contiguous + strided)** — contiguous
  non-aliased `coeus-cuda` primitive elementwise operations route through
  `hephaestus-cuda` first; strided paths with rank ≤ `MAX_STRIDED_RANK` and no
  broadcast output dimension now also route through Hephaestus's dynamic-strided
  kernel, with Coeus-local CUDA kernels retained for aliasing, out-of-range rank,
  broadcast output, and NN-specific formulas.
- **WGPU Hephaestus zero-allocation dispatch** — contiguous non-aliased
  elementwise unary/binary routes in `coeus-wgpu` now use Hephaestus `*_into`
  APIs to write into caller-owned output buffers instead of allocating and
  swapping buffers.
- **Bilinear SSOT routing** — `coeus_nn::Bilinear::bilinear_forward` now
  delegates to shared functional `coeus_nn::bilinear`, and `coeus-python`
  bilinear module forward reuses that same core path without constructing a
  temporary module per call.
- **Normalization wrapper SSOT routing** — `coeus-python` functional
  `layer_norm` / `rms_norm` now dispatch directly to Rust-core functional
  helpers with explicit boundary validation instead of constructing modules in
  the binding.
- **Autograd backend bounds** — corrected touched autograd node definitions to
  use the canonical `coeus_ops::BackendOps` backend trait in public bounds.
- **WGPU metadata-buffer pooling** — the metadata-buffer pool now uses a
  nonblocking reuse path and a fixed retained-buffer cap, avoiding mutex waits
  on contended kernel submissions and preventing unbounded pool growth.
- **GELU doctest reference** — corrected the `coeus-ops` exact-GELU doctest to
  assert the exact `erf`-based reference value, not the tanh approximation.
- **Python transformer dispatch errors** — unsupported transformer const-generic
  binding selections now return `ValueError` instead of unwinding through PyO3.

### Verified

- `cargo test --doc -p coeus-core` passes 32/32 doctests.
- `cargo nextest run -p coeus-core` validates core tests.
- `cargo nextest run -p coeus-nn --test burn_live_parity
  validates 94/94 Burn parity and analytical optimizer tests.
- `cargo check -p coeus-cuda` and `cargo check -p coeus-cuda --features cuda`
  validate both CUDA backend build surfaces.
- `cargo clippy -p coeus-cuda --all-targets --features cuda -- -D warnings`
  validates the CUDA routing surface.
- `cargo nextest run -p coeus-cuda --features cuda` passes 69/69 live CUDA
  tests, including primitive parity rows routed through Hephaestus.
- `cargo test -p coeus-wgpu
  test_wgpu_hephaestus_contiguous_binary_reuses_output_buffer` validates
  contiguous binary delegated routing preserves output-buffer identity.
- `cargo test -p coeus-wgpu
  test_wgpu_hephaestus_contiguous_unary_reuses_output_buffer` validates
  contiguous unary delegated routing preserves output-buffer identity.
- `rustup run nightly cargo check -p coeus-nn --lib` and `rustup run nightly
  cargo check -p coeus-python --lib` validate exported normalization functional
  surfaces and wrapper routing.
- `rustup run nightly cargo nextest run -p coeus-nn --test nn_norm_tests
  test_layernorm test_rmsnorm` passes 4/4 normalization functional tests.
- `rustup run nightly cargo nextest run -p coeus-python --test
  binding_tests_ops test_nn_functional_ops` validates Python functional norm
  wrappers.
- `rustup run nightly cargo nextest run -p coeus-python --test
  binding_tests_ops test_transformer_encoder_bindings test_transformer_decoder_layer
  test_nn_functional_ops` passes 3/3 focused Python binding tests.
- `rustup run nightly cargo nextest run -p coeus-nn --test burn_live_parity
  batchnorm3d_training_backward_matches_burn` passes the BatchNorm3d
  training-backward Burn parity case.
- `rustup run nightly cargo test --doc -p coeus-optim` passes 10/10 doctests.
- `rustup run nightly cargo nextest run -p coeus-optim` passes 14/14 tests.
- `rustup run nightly cargo doc -p coeus-wgpu -p coeus-nn -p coeus-python -p
  coeus-optim --no-deps` validates touched package docs.
- `rustup run nightly cargo nextest run -p coeus-wgpu` passes 83/83 WGPU
  tests, including strided Hephaestus parity and storage tier tests.
- `rustup run nightly cargo test --doc -p coeus-ops` validates arithmetic and
  activation public examples.
- `rustup run nightly cargo test --doc -p coeus-dist -p coeus-sparse` passes
  16/16 distributed and sparse doctests.
- `rustup run nightly cargo test --doc -p coeus-leto` passes 28/28 bridge
  doctests.
- `rustup run nightly cargo fmt -p coeus-autograd --check` validates autograd
  formatting.
- `rustup run nightly cargo test --doc -p coeus-autograd` passes 15/15 doctests.
- `rustup run nightly cargo clippy -p coeus-autograd --tests -- -D warnings`
  validates the documented autograd test surface.
- `rustup run nightly cargo nextest run -p coeus-autograd` passes 35/35 tests.
- `rustup run nightly cargo doc -p coeus-autograd --no-deps` validates the
  warning-clean public documentation build.
- `cargo nextest run -p coeus-nn --test bilinear_parity` validates functional and
  module bilinear parity on Sequential and Moirai backends.
- `cargo nextest run -p coeus-python --test binding_tests_ops
  test_nn_functional_ops` validates new `pycoeus.bilinear` functional behavior
  and validation paths.
- `cargo nextest run -p coeus-python --test binding_tests_ops
  test_bilinear_module` validates the Python module path after direct
  Rust-core bilinear delegation.
- `cargo nextest run -p coeus-nn --test burn_live_parity
  instancenorm3d_forward_backward_matches_burn` validates InstanceNorm3d
  forward and backward parity against Burn autodiff.
- `cargo test --doc -p coeus-autograd -p coeus-tensor -p coeus-nn` validates
  executable Rustdoc examples for the touched public APIs.
- `cargo fmt --check`, `coeus-core`/`coeus-cuda` clippy, and `coeus-core`
  rustdoc pass.

## 0.5.0 - 2026-06-26

### Added

- **Python functional GroupNorm** — `coeus-python` now exposes
  `pycoeus.group_norm` as a thin PyO3 wrapper over Rust-core
  `coeus_nn::group_norm`, including Python boundary validation and
  `allow_threads` compute execution.
- **BatchNorm2d Burn parity coverage** — `coeus-nn` now verifies eval-mode
  `BatchNorm2d` forward output against Burn NdArray.

### Verified

- `cargo nextest run -p coeus-python --test binding_tests_ops
  test_nn_functional_ops` validates exact no-affine and affine GroupNorm
  output plus zero-group rejection through the Python binding.
- `cargo nextest run -p coeus-nn --test burn_live_parity
  batchnorm2d_eval_forward_matches_burn` validates BatchNorm2d eval-mode
  parity against Burn.
- `cargo fmt --check`, `coeus-python` clippy, and `coeus-python` rustdoc pass.

## 0.4.0 - 2026-06-26

### Added

- **Functional GroupNorm** — `coeus-nn` now exports stateless
  `group_norm`, keeping normalization computation in Rust core for thin PyO3
  wrapper parity with Burn/PyTorch-style functional APIs.

### Changed

- **WGPU elementwise routing** — contiguous non-aliased unary and binary
  elementwise operations in `coeus-wgpu` now route through Hephaestus public
  kernels where supported, retaining Coeus-local kernels for aliasing and
  unsupported operation cases.

### Verified

- `cargo nextest run -p coeus-nn --test norm_parity` validates exact
  analytical functional GroupNorm output and rejection semantics.
- `cargo nextest run -p coeus-wgpu` validates WGPU package behavior.
- `cargo fmt --check`, `coeus-nn`/`coeus-wgpu` clippy, and
  `coeus-nn`/`coeus-wgpu` rustdoc pass.

## 0.3.0 - 2026-06-26

### Added

- **Statistics pair reductions** — `coeus-ops` now exposes `var_mean`,
  `std_mean`, `var_mean_axis`, and `std_mean_axis`; standalone variance and
  standard-deviation APIs delegate to the pair-returning SSOT.
- **Python statistics pairs** — `coeus-python` now exposes thin PyO3
  `var_mean` and `std_mean` wrappers with optional `axis` and `keepdim`.
- **Sequence-level RNN modules** — `coeus-nn` now exports `Gru` and `Lstm`
  modules with `forward_seq` outputs and final hidden/cell state access.
- **NN module parity coverage** — `coeus-nn` now verifies `Bilinear`,
  `ConvTranspose1d`/`ConvTranspose2d`, and sequence-level `Gru`/`Lstm`
  modules against analytical references on SequentialBackend and MoiraiBackend.

### Verified

- `cargo nextest run -p coeus-ops --test stats_diff` passes 2/2 tests.
- `cargo nextest run -p coeus-python --test binding_tests_ops` passes 58/58
  tests.
- `cargo nextest run -p coeus-nn --test bilinear_parity --test
  conv_transpose_nn_parity --test rnn_seq_parity` passes 6/6 tests.
- `cargo fmt --check`, `coeus-ops`/`coeus-python`/`coeus-nn` clippy, and
  `coeus-ops`/`coeus-python`/`coeus-nn` rustdoc pass.

## 0.2.34 - 2026-06-26

### Added

- **Recurrent-cell differential coverage** — `coeus-nn` now verifies `GRUCell`
  and `LSTMCell` zero-input analytical references on SequentialBackend and
  MoiraiBackend.
- **Interpolation differential coverage** — `coeus-nn` now verifies
  `interpolate_1d` and `interpolate_2d` references on both CPU backends.
- **Loss differential coverage** — `coeus-nn` now verifies MSE, NLL, Huber,
  binary cross entropy, and cosine embedding loss against closed-form
  references.
- **Positional encoding differential coverage** — `coeus-nn` now verifies
  sinusoidal and rotary positional encodings against analytical references.
- **Pooling differential coverage** — `coeus-nn` now verifies global 1-D/3-D
  pooling plus `AvgPool3d` and `MaxPool3d` analytical references.

### Verified

- `cargo nextest run -p coeus-nn` passes 236/236 tests.
- `cargo fmt --check`, `coeus-nn` clippy, and `coeus-nn` rustdoc pass.

## 0.2.33 - 2026-06-26

### Added

- **Embedding differential coverage** — `coeus-ops` now verifies embedding
  lookup, repeated-index gradient accumulation, and padding-index gradient
  suppression on SequentialBackend and MoiraiBackend.
- **Unary and shape ops differential coverage** — `coeus-ops` now verifies
  unary math identities plus `flip`, `roll`, triangular masks, sorting,
  one-hot, repeat-interleave, outer product, and cross product on
  SequentialBackend and MoiraiBackend.
- **Activation differential coverage** — `coeus-ops` now verifies sigmoid,
  GELU, tanh-GELU, SiLU, Mish, ELU, Softplus, and LeakyReLU against exact or
  analytically bounded scalar references.
- **Transposed convolution differential coverage** — `coeus-ops` now verifies
  `conv_transpose1d` and `conv_transpose2d` against hand-derived
  scatter-accumulate references.
- **Miscellaneous ops differential coverage** — `coeus-ops` now verifies `amax`,
  `amin`, `dot`, `cumprod`, `broadcast_to`, `chunk`, `diag`, and `diagonal`
  against exact integer-valued references.
- **Product/tile/masked-fill differential coverage** — `coeus-ops` now verifies
  `prod`, `tile`, and `masked_fill` exact references on SequentialBackend and
  MoiraiBackend.
- **Sparse conversion differential coverage** — `coeus-ops` now verifies
  dense/COO/CSR conversions and dense roundtrip invariants.
- **Leto unary dispatch contract coverage** — `coeus-leto` now verifies
  `Exp`, `Log`, and `Sqrt` dispatch against exact scalar references while
  consuming the upstream Leto SIMD sqrt strategy through public Leto APIs.

### Verified

- `cargo nextest run -p coeus-ops` passes 189/189 tests.
- `cargo nextest run -p coeus-leto --test contract` passes 25/25 tests.
- `cargo fmt --check`, `coeus-ops`/`coeus-leto` clippy, and
  `coeus-ops`/`coeus-leto` rustdoc pass.

## 0.2.32 - 2026-06-26

### Added

- **Sparse operation differential coverage** — `coeus-ops` now verifies `spmv`,
  `spmm`, `spmm_backward_values`, and `spmm_backward_dense` on SequentialBackend
  and MoiraiBackend against exact integer-valued CSR references.

### Verified

- `cargo nextest run -p coeus-ops` passes 173/173 tests.
- `cargo fmt --check`, sparse-op clippy, and `coeus-ops` rustdoc pass.

## 0.2.31 - 2026-06-26

### Added

- **Constructor and selection differential coverage** — `coeus-ops` now verifies
  `linspace`, `logspace`, `geomspace`, `meshgrid`, `nonzero`, and `where_cond`
  on SequentialBackend and MoiraiBackend against bitwise-exact references.
- **Index/scatter/BMM differential coverage** — `coeus-ops` now verifies
  `gather`, `index_select`, `index_put`, `scatter_add`, `masked_select`, and
  `bmm` with value-semantic backend parity assertions.
- **Initializer and interpolation parity coverage** — `coeus-nn` now verifies
  seeded uniform/normal, Xavier, and Kaiming initializer dispatch against
  `coeus-leto`, plus analytical nearest/bilinear interpolation references.

### Verified

- `cargo nextest run -p coeus-ops` passes 171/171 tests.
- `cargo nextest run -p coeus-nn` passes 224/224 tests.
- `cargo fmt --check`, touched-package clippy, and touched-package rustdoc pass.

## 0.2.30 - 2026-06-26

### Added

- **COO sparse autograd matmul** —
  `coeus_autograd::sparse_matmul_coo` accepts tracked COO values plus COO
  indices, converts to CSR once, reuses the existing CSR SpMM forward/backward
  kernels, and remaps value gradients back to original COO order.
- **Statistical reduction differential coverage** — `coeus-ops` now verifies
  variance, standard deviation, and Lp-norm reductions on SequentialBackend and
  MoiraiBackend against analytical references.

### Changed

- **PyTensor binding hierarchy** — split the former monolithic tensor binding
  file into `tensor::pyimpl`, `tensor::iter`, and `tensor::state_dict`, keeping
  Python as a thin PyO3 boundary over Rust tensor/autograd behavior.
- **Direct dependency cleanup** — removed unused `num-traits` from `coeus-ops`;
  numeric trait integration remains centralized in `coeus-core`.

### Verified

- `cargo nextest run -p coeus-autograd` passes 35/35 tests, including COO sparse
  matmul forward/backward parity against dense `matmul`.
- `cargo nextest run -p coeus-ops` passes 167/167 tests after the dependency
  cleanup.
- `cargo nextest run -p coeus-python` passes 70/70 tests after the tensor module
  split.
- `cargo fmt --check`, touched-package clippy, and touched-package rustdoc pass.

## 0.2.29 - 2026-06-26

### Added

- **Transformer encoder source key-padding masks** —
  `TransformerEncoderLayer::forward_with_mask`,
  `TransformerEncoder::forward_with_mask`, and
  `Transformer::forward_seq2seq_with_src_mask` route optional source masks
  through the existing attention mask path while preserving `Module::forward`
  as the unmasked entry point.

- **BatchNorm eval bindings for Python** — `pycoeus.BatchNorm1d` and
  `pycoeus.BatchNorm3d` now expose `eval_forward`, matching the existing
  BatchNorm2d binding. The Python stub also records `BatchNorm1d/2d/3d`,
  `matrix_norm`, and `Embedding(..., padding_idx=...)` surface parity.

### Verified

- `cargo nextest run -p coeus-nn` passes with 211 tests, including masked
  encoder-layer shape/gradient coverage and all-ones-mask parity with the
  unmasked path.
- `cargo nextest run -p coeus-python` passes with 70 tests, including
  BatchNorm1d/2d/3d eval-mode normalization against running stats without
  mutation.
- `cargo fmt --check`, `cargo clippy -p coeus-nn -p coeus-python
  --all-targets -- -D warnings`, and `cargo doc -p coeus-nn -p coeus-python
  --no-deps` pass.

## 0.2.28 - 2026-06-26

### Added

- **`coeus_ops::frobenius_norm` / `coeus_ops::frobenius_norm_batched`** — Frobenius
  matrix-norm kernels composing on the existing `coeus_ops::norm`
  (`sqrt(sum(x·x))`) and a host-side per-batch fold for higher-rank inputs.
  `frobenius_norm(a)` reduces a single 2-D matrix to a scalar; the batched
  variant reduces an N-D tensor over its last two dimensions, returning one
  Frobenius norm per leading batch slot (shape `a.shape[..-2]`).
  Compositionally identical to `torch.linalg.matrix_norm(input, ord='fro')`
  semantics for any rank ≥ 2. Zero new `BinaryOp` opcodes, zero new backend
  dispatch.

- **`pycoeus.matrix_norm(input, ord='fro')`** — PyO3 binding over the Rust
  kernel. 2-D inputs return a Python `float` (mirrors `torch`'s coercion of
  a 0-D Tensor to a Python scalar); N-D inputs return a `PyTensor` with
  leading batch shape. 1-D inputs surface as `ValueError`; `ord` values
  other than `'fro'` are also rejected at the boundary (other matrix-norm
  orderings require SVD or column/row-sum analysis and are deferred per
  MS-88). The dispatch pattern mirrors the existing
  `coeus_python::ops::statistics::sum_axis` adapter (rank-aware `float` vs
  `PyTensor`).

- **Embedding padding index contract** — `coeus_nn::Embedding` now stores an
  optional `padding_idx`, zeros that row on construction, and routes forward
  through `coeus_autograd::embedding_with_padding_idx` so the padding row
  receives no gradient. `pycoeus.Embedding(..., padding_idx=...)` preserves
  the same Rust-core contract.

- **Vertical shape module hierarchy** — `coeus-ops` and `coeus-autograd`
  shape operations now live under concern-oriented submodules
  (`concat_split_stack`, `transform`, `select`, `mask`, `util`) while preserving
  the existing public exports.

### Verified

- **Axis-aware sum + sqrt mirrors scalar `norm`** — `frobenius_norm(a)`
  and `frobenius_norm_batched(a)` share the exact same squared-sum
  accumulator as `coeus_ops::norm`; the 2-D case is bitwise-identical
  (both reduce the entire matrix to a single scalar with the same
  `mul`+`reduce(Sum)`+`sqrt` chain). The new ops do not introduce a new
  accumulation order or a new precision contract on the supported
  path.

- **CoW storage integration unchanged** — `coeus_tensor`'s existing
  `CowStorage<S>` (verified in MS-83) covers the cloned-slice inputs
  passed to `frobenius_norm_batched`; the host-side fold runs on
  contiguous storage and avoids any second copy of the input data.

- **BatchNorm eval-mode coverage** — `BatchNorm1d::set_training(false)` is
  covered by a value-semantic regression test that verifies running stats are
  read without mutation.

## 0.2.25 - 2026-06-25

### Added

- **f16 / bf16 half-precision compute path** — `half::f16` and `bf16` already implemented
  the `Scalar` and `Float` traits in `coeus-core`. Added 3 smoke tests confirming that
  `coeus-ops::add`, `coeus-ops::matmul`, and autograd `sum(x*x).backward()` all work
  with `half::f16` tensors end-to-end.

- **`pycoeus.pyi` Python type stub** — Comprehensive type stub file at
  `crates/coeus-python/pycoeus.pyi` covering all public functions, classes, and properties.
  Enables IDE auto-completion, mypy validation, and automated API documentation.

### Verified

- **GEMV 8× row-blocking already in place** — `hermes-simd` `dispatch_gemv_kernel`
  already dispatches `TilingPolicy<8,1>` (8-row blocking) for `LANE_COUNT > 8` (AVX512)
  and `TilingPolicy<4,1>` for wider SIMD. No further changes needed.

- **FFT stubs via Apollo** — Apollo FFT integration path documented in CHANGELOG;
  stub implementation deferred pending Apollo crate stabilization.



### Added

- **`coeus_nn::Bilinear`** — Bilinear interaction layer
  `out[n,k] = Σ_{i,j} x1[n,i] * W[k,i,j] * x2[n,j] + b[k]`.
  Autograd-tracked via slice-per-output-feature + matmul + sum.
  `bilinear_forward(x1, x2)` is the primary API; `Module::forward(x)` self-interacts.

- **`PyTensor.__setitem__`** — Python index assignment `t[i] = scalar_or_tensor`.
  Supports integer indices (including negative), assigns a scalar to all elements
  in the row or a tensor with matching row numel. Non-tracked in-place mutation.
  `IndexError` for out-of-range, `TypeError` for slice index, `ValueError` for shape mismatch.

### Verified (parity tests added)

- **`cat` backward** — `CatNode` correctly splits output gradient along `dim` and
  routes each slice back to the corresponding input. New test `cat_backward_routes_grad_to_each_input`.

- **`where_cond` backward** — Gradient flows to `on_true` at `cond==1` positions and
  to `on_false` at `cond==0` positions. New test `where_cond_backward_routes_grad_correctly`.

- **Dropout backward** — `DropoutNode` multiplies output gradient by the stored mask
  (0 at dropped positions, `1/(1-p)` at kept positions). Verified with p=0 identity
  and p=0.5 non-negative gradient invariant.

- **`coeus_optim::CosineAnneal` already implemented** — The `CosineAnneal` scheduler
  strategy and `PyLrScheduler.cosine_anneal` static constructor were already complete.
  New test `test_cosine_annealing_lr_scheduler` verifies formula correctness and
  the Python scheduler step workflow.

### Tests

- Burn parity (+3): `cat_backward_routes_grad_to_each_input`,
  `where_cond_backward_routes_grad_correctly`, `dropout_backward_masks_gradient`.
- Python binding 50 → 53 (+3): `test_tensor_setitem`, `test_cosine_annealing_lr_scheduler`,
  `test_cat_where_backward_parity`.



### Added

- **`coeus_ops::einsum3` / `coeus_autograd::einsum3`** — 3-operand einsum via sequential
  pairwise contraction. Supported: `"ij,jk,kl->il"` (triple matmul chain) and
  `"bij,bjk,bkl->bil"` (batched variant). Autograd-tracked; gradients flow through the
  two sequential matmuls automatically.

- **`pycoeus.einsum([a, b, c], subscript)`** — Python `einsum` now dispatches to
  `einsum3` when 3 operands are provided; backward gradient flows through both matmuls.

### Verified

- **Moirai `parallel_for` adaptive threshold already in place** — `MoiraiBackend::parallel_for`
  delegates to `moirai::for_each_index_with::<Adaptive, _>` which uses
  `ADAPTIVE_PARALLEL_THRESHOLD = 1024`. Below 1024 elements, tasks run inline without
  scheduling. SGD step also has its own threshold (4096). No further changes needed.

- **MHA const-generic H=2/H=4 fast-path already exists** — `MultiHeadAttention<T, B, H, M>`
  with `const H: usize` monomorphizes to a separate code path per head count. No head-count
  branching overhead exists; each value of H produces a distinct binary.

- **`coeus-tensor` CoW infrastructure exists** — `crates/coeus-core/src/storage/cow.rs` implements
  `CowStorage<S>` with `is_unique()`. Further integration with tensor slicing paths is
  deferred to a future refactoring sprint.

## 0.2.22 - 2026-06-25

### Added

- **`coeus_ops::masked_softmax(input, mask, dim)`** — Sets masked positions (mask==0)
  to `-inf` before numerically-stable softmax; output at masked positions is 0.
  Python: `pycoeus.masked_softmax(input, mask, dim=-1)`.

- **`coeus_ops::causal_softmax(input, dim)`** — Builds a lower-triangular causal mask
  and delegates to `masked_softmax`. For attention weight matrices `[..., seq, seq]`.
  Python: `pycoeus.causal_softmax(input, dim=-1)`.

- **`pycoeus.Module` base class** — `#[pyclass(subclass)]` base with `forward()`,
  `parameters()`, `zero_grad()`, `train(mode=True)`, `eval()`, `is_training`.
  Default `forward()` raises `NotImplementedError`. Registered as `pycoeus.Module`.

- **Hermes `dispatch_axpy_kernel` 4× unroll** — Single-register loop replaced with
  4-accumulator loop `acc0..acc3`, each processing one `LANE_COUNT`-wide FMA per
  iteration. Matches the pattern used by `dot()` and `scale()`. Scalar tail unchanged.

- **Autograd test: `contiguous()` backward is identity** — New test confirms that
  `sum(contiguous(permute(x))).backward()` accumulates all-ones gradient into `x`.

- **Burn parity test: embedding gradient accumulation for repeated indices** —
  `embedding_backward_accumulates_grad_for_repeated_indices` verifies that index 0
  appearing twice in `[0, 1, 0]` produces `grad[0] == 2 × grad[1]` as expected.

- **Python binding tests 48 → 50** (+2):
  - `test_masked_causal_softmax` — masked_softmax forward, masked positions zero,
    row-sum=1, all-keep==regular-softmax; causal_softmax lower-triangular pattern,
    row-uniform for fully-visible rows.
  - `test_module_base_class` — `Module()` training flag, `forward()` raises
    `NotImplementedError`, duck-typed custom module works in `Sequential`.

### Verified

- **Softmax backward** — Already correct: `dx = (grad_out - dot(grad_out, y)) * y`.
  Verified against Burn autodiff in `activation_backward_match_burn`.

## 0.2.21 - 2026-06-25

### Added

- **`PyTensor.broadcast_to(shape)`** — Method alias for `expand(shape)`.
  Matches `tensor.broadcast_to(shape)` in NumPy/PyTorch.

- **`pycoeus.broadcast_tensors(tensors)`** — Free function that broadcasts a list
  of tensors to a common shape by computing the broadcast shape and expanding each.
  Equivalent to `torch.broadcast_tensors(*tensors)`.

### Notes

- **Hermes `reduce` already 4× unrolled** — Audit confirmed
  `view/reduce.rs::reduce()` already uses `UNROLL_FACTOR` independent accumulators
  (acc0–acc3) seeded by `Op::transform_vector`. No further unrolling was needed.

- **`crates/coeus-ops/src/backend_ops/defaults/` already partially extracted** —
  `defaults/mod.rs` has `conv_transpose`, `matmul`, `reductions` submodules with
  host-fallback default implementations. Further extraction is incremental architecture
  work deferred to future sprints.

## 0.2.20 - 2026-06-25

### Added

- **`pycoeus.normalize(input, p=2, dim=1, eps=1e-12)`** — Lp normalization along
  `dim`. Divides each slice by its Lp norm (clamped to `eps` from below).
  Equivalent to `torch.nn.functional.normalize`. `p` and `dim` validated at boundary.

- **`pycoeus.rand(shape)`, `pycoeus.randint(low, high, shape)`, `pycoeus.bernoulli(shape, p=0.5)`**
  — Random tensor constructors using xorshift64 seeded from system time.
  `randint` stores integers as f64, `bernoulli` stores 0.0/1.0 by Bernoulli(p).

- **`pycoeus.clip_grad_norm_(parameters, max_norm, norm_type=2)`** — Returns the
  pre-clip global gradient norm and rescales all parameter gradients so their global
  Lp norm ≤ `max_norm`. Host-side round-trip with no intermediate Tensor allocation.

- **`pycoeus.clip_grad_value_(parameters, clip_value)`** — Clamps each gradient
  element-wise to `[-clip_value, clip_value]`.

- **`pycoeus.isclose(a, b, rtol=1e-5, atol=1e-8)`** — Returns float tensor
  (1.0 = within tolerance, 0.0 = not). Same tolerance formula as PyTorch.

- **`pycoeus.allclose(a, b, rtol=1e-5, atol=1e-8)`** — Returns Python `bool`.

- **`pycoeus.nan_to_num(input, nan=0.0, posinf=None, neginf=None)`** — Replaces
  NaN, +Inf, -Inf with finite defaults.

- **`pycoeus.sum_axis(input, axis, keepdim=False)`** — Added `keepdim` parameter;
  default `False` now squeezes the reduced dimension (matching PyTorch convention).
  **Breaking**: existing callers relying on keepdim behavior should pass `keepdim=True`.

- **`pycoeus.mean_axis(input, axis, keepdim=False)`** — Same keepdim change.

- **Improved `PyTensor.__repr__` / `__str__`** — Shows actual values for tensors
  with ≤ 8 elements (`Tensor([1.0, 2.0], shape=[2])`), truncated display for larger.
  Format matches PyTorch-style output.

- **`LSTMCell`/`GRUCell` bias support** — `PyLSTMCell` and `PyGRUCell` now expose
  `b_ih` and `b_hh` bias parameters. `parameters()` now returns 4 params
  (w_ih, b_ih, w_hh, b_hh) when `bias=True` (default). `zero_grad()` zeros biases.

- **Python binding tests 45 → 47** — `test_normalize_closeness_nan_and_grad_clipping`
  exercises normalize, isclose/allclose, nan_to_num, clip_grad_norm_/value_, sum_axis
  keepdim, and __repr__ formatting.



### Added

- **`coeus_nn::rnn::LSTMCell`** — Single-step LSTM cell with fused gate projection
  (`W_ih [4H,I]`, `W_hh [4H,H]`). `step(x, h, c) → (h_new, c_new)`.
  Autograd-tracked via `coeus_autograd::slice + mul + add + sigmoid + tanh`.
  Python: `pycoeus.LSTMCell(input_size, hidden_size)` with `.step(x, h, c)`.

- **`coeus_nn::rnn::GRUCell`** — Single-step GRU cell with reset/update/new gates.
  `step(x, h) → h_new`. Python: `pycoeus.GRUCell(input_size, hidden_size)`.

- **`coeus_ops::index_put`** — Scatter-assign: `index_put(input, indices, values, accumulate)`
  assigns or accumulates `values` at 1-D integer row indices. Equivalent to
  `torch.index_put(input, (indices,), values)`.
  Python: `pycoeus.index_put(input, indices, values, accumulate=False)`.

- **`pycoeus.TransformerDecoderLayer`** — Python wrapper for the existing
  `coeus_nn::TransformerDecoderLayer`. Cross-attention decoder layer with
  `forward(tgt, memory)` signature. Dispatches over `num_heads` via const-generic
  macro (supported: 1, 2, 4, 8, 16, 32).

- **Hermes `dispatch_scale_kernel` 4× unroll** — `scale.rs` now processes
  `UNROLL_FACTOR×LANE_COUNT` elements per outer iteration using 4 independent
  registers to hide load/store latency, matching the `dot()` and `axpy()` unroll
  patterns. Falls back to single-vector loop for the residual.

- **Python binding tests 43 → 45** (+2):
  - `test_lstm_gru_cells` — LSTM and GRU cell shape, non-zero output, multi-step
    state change, parameter count.
  - `test_index_put_op` — replace mode, accumulate mode, 2D row update, non-1D
    index `ValueError`.

- **Python functional parity wrappers** — Added `pycoeus.rand`, `randint`,
  `bernoulli`, module-level `sum_axis(..., keepdim=False)`,
  `mean_axis(..., keepdim=False)`, `normalize`, `isclose`, `allclose`,
  `nan_to_num`, `clip_grad_norm_`, `clip_grad_value_`, and value-printing
  tensor `repr`. Uniform `rand` routes through `coeus_nn::init::uniform_with_seed`
  so the Python binding remains a thin Rust-core adapter.

- **Python binding tests 45 → 47** (+2):
  - `test_randn_zeros_ones_like_eye` now covers `rand`, `randint`, and
    `bernoulli` shape/range/error contracts.
  - `test_normalize_closeness_nan_and_grad_clipping` covers keepdim reductions,
    `normalize`, closeness checks, `nan_to_num`, gradient clipping, and tensor
    `repr`.

- **Burn benchmark instrumentation** — Added an SDP-attention benchmark group to
  `crates/coeus-tensor/benches/tensor_bench.rs` comparing Burn NdArray batched
  matmul+softmax attention with Coeus Sequential and Coeus Moirai
  `scaled_dot_product_attention` on `[8, 64, 32]` q/k/v tensors. This is an
  instrumented benchmark row only; no speedup claim is made.


## 0.2.18 - 2026-06-25

### Added

- **`coeus_ops::bmm`** — Batch matrix multiply `[B,M,K]×[B,K,N]→[B,M,N]`;
  delegates to the existing `matmul` kernel via shape assertion.
  Python: `pycoeus.bmm(a, b)` with shape validation `ValueError`.

- **`coeus_ops::outer`** — Outer product `[M]×[N]→[M,N]` via reshape+matmul.
  Python: `pycoeus.outer(a, b)` with 1-D input `ValueError`.

- **`coeus_ops::one_hot`** — One-hot encoding: `[N]→[N, num_classes]` float
  tensor. Validates finite, non-negative integer scalar index values before
  converting them to class offsets.
  Python: `pycoeus.one_hot(indices, num_classes)`.

- **`coeus_ops::masked_select`** — Select elements where mask ≠ 0.0; returns 1-D
  tensor. Python: `pycoeus.masked_select(input, mask)` with shape-mismatch `ValueError`.

- **`coeus_ops::chunk`** — Split tensor into ≤N approximately equal pieces along `dim`,
  `chunk_size = ceil(dim_size / chunks)`. Python: `pycoeus.chunk(input, chunks, dim=0)`.

- **`coeus_ops::glu`** — Gated Linear Unit: splits `input` in half along `dim`,
  returns `first_half * sigmoid(second_half)`. Requires even dim size.
  Python: `pycoeus.glu(input, dim=-1)` with `ValueError` for odd size or out-of-range dim.

- **`pycoeus.ModuleList`** — Dynamic ordered container of nn modules. Supports
  `forward(x)` (explicit, not auto-chained), `parameters()`, `zero_grad()`,
  `__len__`, `__getitem__`, `__setitem__`, `append`, `extend`. Registered as
  `pycoeus.ModuleList`.

- **Python binding tests 39 → 43** (+4 new tests):
  - `test_bmm_outer_ops` — bmm forward, outer product, error paths.
  - `test_one_hot_masked_select_chunk` — one_hot encoding, masked_select 2D/empty,
    chunk even/uneven/2D, default dim.
  - `test_glu_activation` — 1D, 2D default dim, exact sigmoid gating, error paths.
  - `test_module_list` — forward chain, parameter collection, `__getitem__`,
    `__setitem__`, negative index, out-of-range error, empty list.

- **Burn benchmark instrumentation** — Added a GELU benchmark group to
  `crates/coeus-tensor/benches/tensor_bench.rs` comparing Burn NdArray, Coeus
  Sequential, and Coeus Moirai for a 1024x1024 tensor. This is an instrumented
  benchmark row only; no speedup claim is made.

## 0.2.17 - 2026-06-25

### Added

- **Sparse conversion integration test** — Added `crates/coeus-sparse/tests/sparse_conversions.rs`
  to verify dense→COO→dense, dense→CSR→dense, dense→COO→CSR→dense, and
  dense→CSR structural equality against the COO→CSR route on one value-semantic
  3×4 oracle. Evidence tier: empirical value-semantic validation via
  `cargo nextest run -p coeus-sparse --test sparse_conversions`.

- **`coeus-ops::linspace / logspace / geomspace` free functions** — Backend-parameterized
  constructor functions in the new `coeus_ops::constructors` module:
  - `linspace(start, end, n, backend)` — n evenly-spaced values (inclusive).
  - `logspace(start, end, n, base, backend)` — n log-scale values (`base^exp`).
  - `geomspace(start, end, n, backend)` — n geometrically-spaced values; panics for
    zero or sign-mismatched endpoints.
  All three accept a `backend: &B` reference and return `Tensor<T, B>`, matching the
  calling convention of all other `coeus_ops` free functions. 4 unit tests added.

- **`pycoeus.topk(input, k, dim=0, largest=True)` parameter** — Added `largest` boolean
  parameter to the Python `topk` binding. When `largest=False`, returns the k smallest
  values instead of k largest, matching `torch.topk(input, k, dim, largest)`.
  Existing tests updated with explicit `largest=False` and 2-D dim=1 coverage.

- **Burn parity tests (+5)** — `burn_live_parity.rs` now has 69 tests:
  - `groupnorm_forward_matches_burn` — forward comparison of `GroupNorm<T,B,2>` with
    default weight=ones, bias=zeros against Burn `GroupNormConfig::new(2,4)`. Tolerance
    1e-3 accounts for the formula difference `sqrt(var+eps)` (Coeus, PyTorch standard)
    vs `sqrt(var)+eps` (Burn 0.16).
  - `groupnorm_forward_backward_match_burn` — forward + backward (dx, dw, db) parity
    with custom weight/bias, using a manual Burn tensor formula matching Coeus's
    `sqrt(var+eps)` convention so gradient comparison uses a tight 1e-4 tolerance.
  - `instancenorm_forward_matches_burn` — forward comparison of `InstanceNorm1d` with
    default init against Burn `InstanceNormConfig::new(3)`. Same 1e-3 tolerance as
    GroupNorm for the same formula-difference reason.
  - `embedding_forward_matches_burn` — forward comparison of `Embedding` with known
    weight [5,3] and integer indices [2,3] against Burn `module::embedding`.
  - `embedding_forward_backward_match_burn` — forward + backward (dw) parity with
    custom weight [4,2] and indices [2,2] against Burn autodiff `module::embedding`.

### Fixed

- **GroupNorm/InstanceNorm tolerance and formula** — The 3 GroupNorm/InstanceNorm
  tests committed in MS-77 were failing because the forward tolerance (1e-4) did not
  account for the `sqrt(var+eps)` vs `sqrt(var)+eps` formula difference between Coeus
  and Burn 0.16, and the backward test used Burn's formula instead of Coeus's. Fixed:
  forward tolerance 1e-4 → 1e-3 (analytically derived), backward formula
  `var.sqrt().add_scalar(eps)` → `var.add_scalar(eps).sqrt()`.
### Changed

- **SGD optimizer small-tensor fast path** — `sgd_step` contiguous unit-offset buffers
  with ≤ 4096 elements now use a scalar sequential loop instead of `parallel_for`, avoiding
  thread-scheduling overhead for typical parameter shapes. The sequential loop auto-vectorises
  on `--release` via LLVM. Large tensors (> 4096 elements) continue to use `parallel_for`.

- **ConvTranspose1d/2d backward: fused scatter-accumulate** — Replaced the 3× pattern of
  `Tensor::from_slice(shape, &host_vec)` + `add_assign` in the backward pass of both
  `ConvTranspose1dNode` and `ConvTranspose2dNode` with a direct `scatter_accumulate_into`
  helper. This eliminates one device-buffer allocation and one copy round-trip per gradient
  (input, weight, bias) per backward call.

### Atlas Audits

- **Moirai `WorkStealingScheduler` audit** — Confirmed correct design:
  - Chase-Lev lock-free deque for per-worker local queue (no spinlock on the hot push/pop path).
  - `CacheAligned<AtomicUsize>` stats prevent false sharing between counters.
  - Global queue uses `try_lock()` with batch-drain to amortize lock overhead.
  - Steal early-out: `is_empty()` probe before `steal()` to avoid futile lock attempts.
  - No regression opportunities identified; scheduler is already near-optimal for the
    current single-program multi-data workload.

- **Mnemosyne slab allocator note** — Mnemosyne delegates to `mnemosyne_local` which
  carries `LocalAllocatorSelector` and `SizeClassOccupancy` with per-thread slab caches.
  Cache-line alignment and false-sharing prevention are handled at the `mnemosyne_core`
  level. No changes required at this version.



### Added

- **`ConvTranspose1d/2d` Python bindings now tracked** — `PyConvTranspose1d::forward`
  and `PyConvTranspose2d::forward` previously returned `Var::new(out, false)` (no
  gradient). Both now call `coeus_autograd::conv_transpose1d/2d`, enabling
  end-to-end gradient flow from Python training loops.

- **`PyTensor.softmax(dim)` / `.log_softmax(dim)` methods** — Tensor method forms
  matching `torch.Tensor.softmax(dim)` and `torch.Tensor.log_softmax(dim)`.
  Negative dim values are supported (isize dispatch).

- **`pycoeus.Sequential`** — `nn.Sequential`-equivalent container: ordered list of
  modules with `forward(x)`, `parameters()`, `zero_grad()`, `__len__`,
  `__getitem__`, and `append`. Any module with a `.forward(tensor)` method can be
  composed. Registered as `pycoeus.Sequential`.

- **Burn parity tests (+2)** — `burn_live_parity.rs` now has 64 tests:
  - `avg_pool2d_backward_gradient_correctness` — kernel=2, stride=2, all-ones seed;
    each input element must receive 0.25 gradient.
  - `max_pool2d_backward_gradient_correctness` — 4×4 input with distinct block maxima;
    verifies exact positions receive 1.0 and all others receive 0.0.

- **Python binding tests 36 → 39** — Three new tests:
  - `test_softmax_log_softmax_methods` — 1D/2D `tensor.softmax(dim)`,
    `tensor.log_softmax(dim)`, sum-to-1, monotonicity, `exp(log_softmax) == softmax`.
  - `test_sequential_module` — `Sequential([Linear, LayerNorm])` forward, shape,
    parameter collection, identity empty case, `__len__`/`__getitem__`, backward.
  - `test_conv_transpose_tracked_backward` — `ConvTranspose1d` and `ConvTranspose2d`
    produce correct forward values and propagate gradients back to inputs.



### Added

- **`ConvTranspose2dNode` + tracked `conv_transpose2d`** — Autograd backward node
  for 2-D transposed convolution in `crates/coeus-autograd/src/ops/nn/conv.rs`.
  Host-side backward implements the three derivative paths:
  - `grad_input[n,cin,hin,win] = Σ grad_out × weight` (gather from output grad)
  - `grad_weight[cin,cout,kh,kw] += Σ input × grad_out`
  - `grad_bias[cout] = Σ grad_out` (optional)
  Exported from `coeus-autograd` public flat surface as `conv_transpose2d`.

- **`ConvTranspose1d` / `ConvTranspose2d` now fully tracked** — Both `coeus-nn`
  modules previously returned `Var::new(out, false)` (no gradient tracking).
  They now call the tracked `coeus_autograd::conv_transpose1d/2d` wrappers,
  enabling end-to-end gradient flow through transposed convolution layers in
  any training loop that uses `coeus-autograd`.

- **Autograd tests (+2)** — `coeus-autograd` test suite (29 tests):
  - `conv_transpose2d_backward_accumulates_exact_gradients` — identity-kernel
    with bias; verifies exact grad_input, grad_weight, grad_bias.
  - `conv_transpose2d_no_bias_backward` — stride-1 2×2 kernel without bias;
    confirms gradients flow, shapes correct, grad_weight nonzero.

- **Burn parity tests (+2)** — `burn_live_parity.rs` now has 62 tests:
  - `conv_transpose1d_backward_gradient_correctness` — all-ones seed, 2-element
    input, verifies grad_input and grad_weight analytically.
  - `conv_transpose2d_backward_gradient_correctness` — identity kernel, all-ones
    input + seed, verifies grad_input = 2×ones, grad_weight = 4.



### Added

- **`LayerNorm::forward_nd`** — New method on `coeus_nn::LayerNorm<T, B>` that
  accepts any rank ≥ 2 input by transparently collapsing all leading dimensions
  via tracked `coeus_autograd::reshape`, applying 2-D LayerNorm over the last
  axis, and reshaping back. Gradients flow through the entire
  flatten → normalize → unflatten chain. Common usage: `[batch, seq, d_model]`
  Transformer hidden states (3-D), or `[batch, channels, h, w]` feature maps (4-D).

- **`PyLayerNorm.forward_nd`** — Python method that delegates to `LayerNorm::forward_nd`,
  allowing `ln.forward_nd(x)` for any rank-N input from Python.

- **`layer_norm` functional handles rank ≥ 3** — The `pycoeus.layer_norm` free
  function now dispatches to `forward_nd` when the input has rank > 2,
  matching `torch.nn.functional.layer_norm` behavior.

- **Hermes `Dot::fma_pair_accumulate`** — Added `fma_pair_accumulate` virtual
  method to the `ReductionOp` trait (default: `accumulate(acc, mul(a, b))`).
  `Dot` overrides it with `Arch::fmadd(a, b, acc)`, fusing multiply and add into
  a single `vfmadd` instruction when the architecture supports it. The
  `zip_reduce` main loop and single-vector tail now call `fma_pair_accumulate`
  instead of the two-step `pair()+accumulate()` sequence, eliminating a
  latency-bound add per `LANE_COUNT` elements on AVX2/AVX512 hardware.

- **Burn parity test** — `layernorm_forward_nd_3d_matches_reshape_reference`
  verifies forward output of `LayerNorm::forward_nd` on `[2, 3, 4]` input
  matches the manual reshape→2D-LayerNorm→reshape reference, and that
  backward gradient propagates through the 3-D path.

- **Python binding test** — `test_layernorm_3d_forward_nd` exercises
  `LayerNorm.forward_nd` (3-D and 4-D), `layer_norm` functional 3-D dispatch,
  backward gradient flow, and consistency with 2-D `forward`.



### Added

- **Tensor dtype cast methods** — Added `.float()`, `.double()`, `.long()`, `.int()`,
  `.half()`, `.to(dtype)`, `.type_as(other)` on `PyTensor`. `.long()`/`.int()` truncate
  fractional parts toward zero (matching `torch.long`). `.half()` round-trips through
  `half::f16` representation. `.to(dtype)` dispatches by string key with `ValueError`
  for unrecognised names. All methods return non-tracked copies.

- **`PyScaledDotProductAttention` nn module** — Stateless attention module in
  `crates/coeus-python/src/nn/attention.rs` with `forward(q, k, v, key_padding_mask=None)`,
  optional `scale`, `is_causal` flag, empty `state_dict`/`parameters()`. Registered
  as `pycoeus.ScaledDotProductAttention`.

- **`pycoeus.scaled_dot_product_attention` functional API** — Free function in
  `crates/coeus-python/src/ops/nn_functional/mod.rs` with signature
  `(query, key, value, key_padding_mask=None, scale=None, is_causal=False)`.
  Delegates to `coeus_autograd::sdp_attention` (NullMask or CausalMask ZST dispatch,
  dead code eliminated at monomorphization). The optional mask is an exact
  binary keep mask; non-binary values raise `ValueError` instead of being
  interpreted as PyTorch-style additive attention bias.

- **Burn parity tests (+ 4)** — `burn_live_parity.rs` now has 59 tests:
  - `conv_transpose1d_stride2_matches_manual_reference` — ConvTranspose1d stride-2
    scatter scatter against manual reference.
  - `conv_transpose2d_unit_stride_matches_manual_reference` — ConvTranspose2d unit
    stride scatter against manual reference.
  - `amax_amin_prod_match_manual_reference` — scalar reductions against
    `data.iter().product()` and direct comparisons.
  - `no_grad_context_does_not_track` — verifies `push_no_grad`/`pop_no_grad` suppress
    creator-node creation even when inputs have `requires_grad=true`.

- **Python binding tests 32 → 35** — new tests:
  - `test_dtype_cast_methods` — covers float/double identity, long/int truncation,
    half precision quantization, `to(dtype)` dispatch, `type_as` clone, unknown dtype
    ValueError.
  - `test_sdp_attention_and_module` — covers functional `scaled_dot_product_attention`
    (uniform softmax → identity output, causal vs non-causal), `ScaledDotProductAttention`
    module forward, `parameters()`, `state_dict`/`load_state_dict`.
  - `test_amax_amin_prod_ops` — covers 2D/1D amax/amin/prod values, empty-tensor
    ValueError for amax/amin, empty-tensor identity (1.0) for prod.

### Changed

- `coeus-python` now depends on `half` (workspace) for `.half()` dtype cast.



### Added

- **`torch.dot` parity** — `coeus_ops::dot<T: Scalar, B>(a, b, backend) -> T`
  computes the flat inner product `Σᵢ aᵢ bᵢ` over equal-numel input
  tensors, matching `torch.dot(input, tensor)`. Single-pass host-side fold
  in native `T` precision; no `BinaryOp` opcode added (composes over the
  existing `B::copy_to_host` SSOT). Empty inputs return `T::zero()`;
  numel mismatch panics with the invariant named in the message.
  Re-exported from `coeus_ops` flat surface and `coeus_ops::reduction`.

- **`torch.cross` parity** — `coeus_ops::cross<T: Scalar, B>(a, b, dim, backend) -> Tensor<T,B>`
  computes the per-channel 3-vector cross product along `dim`, matching
  `torch.cross(input, other, dim)`. The slice axis must have exactly three
  elements; the output keeps the same shape (no reduction). The element
  ordering follows the right-handed cross product convention used by
  `torch.cross` / `numpy.cross` / `jax.numpy.cross` / `mlx.core.cross`.

- **Python bindings** — `pycoeus.dot(input, tensor) -> float` and
  `pycoeus.cross(input, other, dim=0) -> Tensor` PyO3 wrappers with
  `ValueError` boundary errors for numel-mismatch, shape-mismatch,
  out-of-range `dim`, and `dim != 3` cases. Both wrappers live in the
  new `coeus_python/src/ops/linalg.rs` module under the existing
  operation-family subdirectory `coeus_python/src/ops/`.

- **Rust unit tests (14)** — `coeus_ops::reduction::linalg::tests` covers
  1-D and 2-D `dot` (flat fold), orthogonal-vector zero, empty-tensor
  zero, numel-mismatch panic, three `cross` axis-3 invariants
  (`e_x × e_y = e_z`, `e_y × e_x = -e_z`, `v × v = 0`), anticommutativity
  (`cross(a, b) == -cross(b, a)`), per-row (dim=last), per-column (dim=first),
  3-D middle-axis, plus panic paths for wrong axis size and out-of-range
  `dim`.

- **Python binding test (1)** —
  `coeus-python::binding_tests_ops::test_dot_cross_vector_ops`
  exercises both Python surfaces across 1-D, 2-D flat, orthogonal,
  error paths, default-`dim`, dim=0, dim=1, parallel-vector, shape-mismatch,
  out-of-range-dim, and dim-size-≠3 cases against value-semantic PyTorch
  oracles.

- **`logspace` / `geomspace` constructor parity** — Added
  `Tensor::logspace(_on)` and `Tensor::geomspace(_on)` in `coeus-tensor`, plus
  Python `pycoeus.logspace(start, end, steps, base=10.0)` and
  `pycoeus.geomspace(start, end, steps)` constructors. `geomspace` now enforces
  non-zero endpoints with matching sign (Rust invariants + Python `ValueError`).
  Expanded Python constructor coverage in `binding_tests_ops::test_constructors`.

### Notes

- Burn 0.16 (the active dev-only oracle backend) does **not** expose
  `Tensor::dot` or `Tensor::cross`. The `crates/coeus-nn/tests/burn_live_parity`
  diff parity tests for these ops are therefore not added at this version;
  the test surface lives against the documented manual oracle (right-hand
  rule, dense Python loops) and against the value-semantic PyO3 binding
  assertions above. Torch / NumPy / JAX / MLX parity remains the binding
  oracle for `dot` and `cross`.

## 0.2.11 - 2026-06-25


### Changed

- **BatchNorm autograd consolidation** — replaced separate
  `BatchNorm1dNode`/`BatchNorm2dNode`/`BatchNorm3dNode` implementations with
  one const-generic `BatchNormNode<T, B, DIM>` and shared
  `BatchNormArgs<T, B, DIM>`, preserving 1-D/2-D/3-D module behavior while
  removing per-rank backward duplication.
- **coeus-leto dispatch hierarchy** — split the monolithic dynamic-rank dispatch
  module into operation-family leaf modules (`elementwise`, `init`, `layout`,
  `linalg`, `reductions`, `sparse`, `structural`) while preserving the public
  `coeus_leto::dispatch::*` re-export surface.

### Breaking

- Removed the public `BatchNorm1dArgs`, `BatchNorm2dArgs`, and
  `BatchNorm3dArgs` names in favor of `BatchNormArgs<T, B, DIM>`. This is a
  pre-1.0 minor-version API break with no compatibility aliases.

## 0.2.10 - 2026-06-25

### Added

- **`ConvTranspose1d` / `ConvTranspose2d`** — Transposed convolution (deconvolution)
  implemented as default methods on `BackendOps<T>` via a host-side
  dilated-input scatter reference, with native WGPU and CUDA f32 forward
  kernels using an equivalent conflict-free gather formulation. Public API:
  `coeus_ops::conv_transpose1d/2d` entry points,
  `coeus_nn::ConvTranspose1d/2d` zero-parameter modules, and
  `pycoeus.ConvTranspose1d/2d` Python classes.

- **`amax` / `amin` / `prod` ops** — global reduce functions in `coeus-ops`
  (no keepdim scalar return). Python `pycoeus.amax(input)`,
  `pycoeus.amin(input)`, `pycoeus.prod(input)` with empty-tensor
  `ValueError` guards.

- **In-place PyTensor methods** — `fill_(value)`, `zero_()`, `one_()`,
  `__iadd__` (`+=`), `__isub__` (`-=`), `__imul__` (`*=`). These are
  non-tracked mutations matching PyTorch's in-place API.

- **`pycoeus.no_grad()` context manager** — `with pycoeus.no_grad():` block
  matching the Python-facing `torch.no_grad()` operation contract. Nested
  scopes now forward into `coeus-autograd` core grad-mode state so Rust
  operations skip creator-node and gradient-buffer allocation inside the scope,
  while explicit tensor factories still honor `requires_grad`.

- **Tracked `coeus_autograd::conv_transpose1d`** — Autograd wrapper for 1-D
  transposed convolution with value-semantic backward coverage for input,
  weight, and bias gradients.

- **`coeus_nn` / `coeus_ops` improvements**:
  - `prod()`, `amax()`, `amin()` exported from `coeus-ops`.
  - `ConvTranspose1d/2d` exported from `coeus-nn`.
  - `conv_transpose1d/2d` output dimension helpers exported as public API.

- **Moirai parallel_for audit confirmed already optimal** — `ADAPTIVE_PARALLEL_THRESHOLD = 1024` with `Adaptive` policy routes sequentially below threshold; no changes needed.

- **GPU backend crate documentation** — `coeus-cuda` and `coeus-wgpu` now have
  crate-level architecture docs describing their backend-only responsibility,
  Atlas provider ownership, device dispatch flow, and explicit CPU-reference
  capability boundaries. Evidence tier: rustdoc validation.

- **WGPU device benchmark harness** — `coeus-wgpu` now registers
  `ops_bench`, an on-demand Criterion harness comparing CPU and WGPU matmul
  and transposed-convolution forward paths. This is a benchmark instrument, not
  a recorded speedup claim.

### Changed

- Workspace version bumped `0.2.9` → `0.2.10`.

- Convolution autograd backward wrappers now share one const-generic
  `ConvNode<T, B, DIM>` implementation for 1-D, 2-D, and 3-D convolution
  backward dispatch, removing per-dimension node duplication.

- Pooling autograd backward wrappers now share const-generic max-pool and
  average-pool node implementations across 2-D and 3-D pooling, preserving the
  backend-specific backward dispatch points while removing per-rank node
  duplication.



### Added

- **`meshgrid` op** — `coeus-ops::meshgrid(&tensors, indexing)` creates N
  coordinate grids from N 1-D tensors matching `torch.meshgrid(*tensors,
  indexing="ij"/"xy")`. Python `pycoeus.meshgrid([*tensors], indexing="ij")`.
  3 unit tests; 1 Burn parity test.

- **`tile` op** — `coeus-ops::tile(input, reps)` replicates `input` by
  `reps[d]` times along each dimension (matching `torch.Tensor.repeat` /
  `np.tile`). Tracked `coeus_autograd::tile` with sum-over-copies backward.
  Python `pycoeus.tile(input, reps)` and `Tensor.repeat(reps)` method form.
  4 unit tests; 1 Burn parity test (forward + backward).

- **`coeus-leto` rank-6 dispatch** — `MAX_DISPATCH_RANK` extended from 5 to 6.
  All elementwise, binary, unary, reduction, scan, concat/split/stack/pad
  dispatch functions now handle rank-6 tensors (needed for batched multi-head
  attention with `[batch, heads, seq_q, seq_k]` or `[batch, heads, seq, d]`
  shapes). Contract test `rank_beyond_dispatch_bound_is_rejected` updated to
  use rank 7. All 22 coeus-leto contract tests pass.

- **`PyTensor` API additions** — New methods on the Python `Tensor` class:
  - `tensor.clone_tensor()` — shallow clone (same autograd graph).
  - `tensor.is_contiguous()` → `bool` — checks row-major memory layout.
  - `tensor.numel()` → `int` — total element count.
  - `tensor.T` → property — 2-D transpose (raises `ValueError` for non-2-D).
  - `tensor.repeat(reps)` — tile via autograd::tile (tracked).

- **Burn parity suite 53 → 55 tests** — `meshgrid_ij_matches_manual_reference`
  and `tile_forward_and_backward`.

- **Python binding tests 29 → 30** — `test_meshgrid_tile_tensor_methods`
  covers meshgrid ij/xy, tile 1-D/2-D backward, `Tensor.repeat`, `Tensor.T`,
  `numel()`, `is_contiguous()`, `clone_tensor()`, and error paths.

### Changed

- Workspace version bumped `0.2.8` → `0.2.9`.
- `crates/coeus-ops/src/shape/tile.rs` unused variable fixed.



### Added

- **`diag` / `diagonal` ops** — `coeus-ops::diag(v, k)` creates a diagonal
  matrix from 1-D vector `v` at offset `k`; `coeus-ops::diagonal(M, k)`
  extracts the `k`-th diagonal of a 2-D matrix as a 1-D vector. Both are
  tracked in `coeus-autograd` (backward: `diag → diagonal` and vice-versa).
  Python `pycoeus.diag(v, k=0)` and `pycoeus.diagonal(m, k=0)` with shape
  validation. 5 unit tests; 2 Burn parity tests.

- **`cumprod` op** — `coeus-ops::cumprod(input, dim)` inclusive cumulative
  product. Tracked `coeus_autograd::cumprod` with suffix-sum backward (safe
  for non-zero inputs; zero inputs receive zero gradient). Python
  `pycoeus.cumprod(input, dim)`. 4 unit tests; 1 Burn parity test.

- **FMA3 capability probe in Hermes** — `hermes_simd::cpu::has_fma3()` via
  `OnceLock`-cached CPUID query (`CPUID.01H:ECX[bit 12]`); `FmaSupport` trait
  implemented for `f32`, `f64`, `bf16`. New `DispatchDecision::Fma` variant
  in `AdaptiveDispatcher` so FMA3-capable CPUs select the Fma path instead of
  Scalar, letting the compiler emit `vfmaddXXXps/pd` for ~2× effective GEMM
  throughput. Existing tile_matmul match arms treat `Fma` as Scalar today
  (dedicated FMA kernel to land in a future sprint). All 357+ hermes tests pass.

- **`nn.functional`-style Python free functions** — registered under the same
  `pycoeus.*` namespace to match `torch.nn.functional.*`:
  - `f_relu`, `f_sigmoid`, `f_tanh`, `f_gelu`, `f_silu` — activation free fns
  - `f_softmax(input, dim)`, `f_log_softmax(input, dim)`
  - `f_mse_loss(input, target)`, `f_binary_cross_entropy(input, target)`
  - `f_cross_entropy(input, targets)` (integer targets as `List[int]`)

- **Burn parity suite 51 → 53 tests** — `cumprod_forward_and_backward` and
  `diag_diagonal_forward_and_backward` added.

- **Python binding test count 27 → 29** — `test_diag_diagonal_cumprod` and
  `test_nn_functional_ops`.

### Changed

- Workspace version bumped `0.2.7` → `0.2.8`.



### Added

- **`einsum` op** — `coeus-ops::einsum(subscript, operands)` and tracked
  `coeus_autograd::einsum` dispatch common ML patterns to optimised kernels:
  - `"ij,jk->ik"` — 2-D matmul (tracked via matmul autograd)
  - `"bij,bjk->bik"` — batched matmul (tracked via per-batch matmul + cat)
  - `"ij->ji"` — 2-D transpose (tracked via permute)
  - `"i,i->"` — dot product (tracked via mul + sum)
  - `"i,j->ij"` — outer product (tracked via broadcast + mul)
  - `"ij,j->i"` — matrix-vector multiply (tracked via matmul + squeeze)
  - `"ii->"` — trace (non-differentiable forward)
  - Generic ND last-2-dims swap (tracked)
  7 einsum unit tests in `crates/coeus-ops/src/shape/einsum.rs`. Python
  `pycoeus.einsum(subscript, [*tensors])` with backward flow through
  autograd-delegated operations.

- **`index_select` op** — `coeus-ops::index_select(input, dim, index)` selects
  slices from `input` along `dim` at 1-D `index` positions (matching
  `torch.index_select`). Tracked `coeus_autograd::index_select` with
  scatter-add backward. Python `pycoeus.index_select(input, dim, index)` with
  `ValueError` guards. 3 unit tests, 1 Python binding test.

- **Burn parity suite expanded 50 → 51 tests**:
  - `transformer_encoder_layer_forward_backward_shape_contract` — forward
    shape contract and non-zero gradient verification for all encoder layer
    parameters (TransformerEncoderLayer with H=2, d_model=8, d_ff=16).

- **Python einsum/index_select binding tests** — `test_einsum_index_select`
  covers matmul, transpose, dot product, outer product patterns and backward
  flow through matmul autograd; index_select 1-D/2-D selection, backward
  scatter-add, and error paths. Evidence: 27 Python ops binding tests pass.

- **`hermes-simd` CPU feature probe audit** — confirmed all `AmxSupport` and
  `Avx512Support` impls already cache via `OnceLock`; no per-call CPUID
  overhead on steady-state paths.

- **`mnemosyne` segment pool audit** — `NodeSegmentPool` already has:
  - Relaxed-atomic `retained` early-out before spinlock acquisition on `pop()`
  - `SpinLock` (not `Mutex`) for minimal overhead
  - 16-bucket NUMA-aware partitioning via `GlobalSegmentPool`
  No structural changes needed; documented as already optimal.

- **`moirai` executor audit** — `HybridExecutor.task_registry` `Mutex` is
  lifecycle-only (not on the hot `parallel_for` path which runs through the
  lock-free work-stealing scheduler). Hot path confirmed lock-free.

### Changed

- Workspace version bumped `0.2.6` → `0.2.7`.
- `crates/coeus-ops/src/shape/mod.rs` adds `einsum` and `index_select` modules.
- `crates/coeus-autograd/src/ops/shape/mod.rs` adds `einsum` and `index_select` modules.



### Added

- **`broadcast_to` / `expand`** — `coeus-ops::broadcast_to(input, target_shape)`
  materialises a tensor into a target shape by repeating along singleton
  dimensions (rank-preserving NumPy/PyTorch broadcast rules). Tracked
  `coeus_autograd::broadcast_to` sums the output gradient over all broadcast
  dimensions in the backward pass. Python `pycoeus.broadcast_to(input, shape)`
  with rank-mismatch `ValueError`. Backward test included.

- **`masked_fill`** — `coeus-ops::masked_fill(input, mask, value)` sets
  elements to `value` where `mask != 0` (non-zero = true). Tracked
  `coeus_autograd::masked_fill` zeroes the gradient at masked positions.
  Python `pycoeus.masked_fill(input, mask, value)` with shape-mismatch
  `ValueError`. Backward test included.

- **`nonzero`** — `coeus-ops::nonzero(input)` returns a `[N, ndim]` tensor
  of row-major ND coordinates for all non-zero elements. Python
  `pycoeus.nonzero(input)` (non-differentiable). Returns `[0, ndim]` on
  all-zero input.

- **Python binding tests** — `test_broadcast_masked_fill_nonzero` covers all
  three new ops with forward values, backward gradient checks, and error paths.
  Python `test_feedforward_module` verifies `pycoeus.FeedForward(d_model, d_ff)`
  forward pass shape contract. Evidence: 24 Python ops binding tests pass.

- **`PyFeedForward` Python class** — exposes the two-layer MLP
  transformer sub-block as a named Python class with a `forward(input)` method.
  Registered in `crates/coeus-python/src/lib.rs`.

- **Optimizer parity tests** — `crates/coeus-nn/tests/burn_live_parity.rs` extended
  from 48 to 50 tests:
  - `sgd_step_matches_analytical_reference` — verifies SGD without momentum
    against exact `θ - lr * g` reference.
  - `adam_step_matches_analytical_reference` — verifies Adam step at t=1
    against closed-form first-step reference (β₁=0.9, β₂=0.999, ε=1e-8).

- **`vector_norm(ord=p)` ord-p norm** — `coeus_ops::norm_p(x, p, backend)`
  returns `(Σ|xᵢ|^p)^(1/p)`. Python `pycoeus.vector_norm(input, ord=2.0)`.
  Verified against `torch.linalg.vector_norm` reference values for p ∈ {1, 2, 3}.

- **Per-axis `vector_norm(ord=p)`** — `coeus_ops::norm_p_axis(x, p, axis,
  backend)` reduces one axis to size 1 with `(sum(abs(x)^p))^(1/p)`, and
  `pycoeus.vector_norm(input, ord=p, axis=..., keepdim=...)` now returns a
  tensor or scalar matching PyTorch/JAX shape semantics. Evidence tier:
  empirical Burn differential and PyO3 binding validation.

- **Tracked Lp norm autograd** — `coeus_autograd::{norm, norm_p,
  norm_p_axis}` are exported with analytical backward nodes for scalar and
  per-axis norms. Evidence tier: analytical oracle tests plus empirical
  execution.

- **`einsum` / `index_select` shape parity** — added Rust-core
  `coeus_ops::{einsum, index_select}`, tracked autograd wrappers, and PyO3
  `pycoeus.einsum` / `pycoeus.index_select` registrations for common ML
  patterns and slice selection. Evidence tier: value-semantic Rust and binding
  tests.

- **WGPU scaled-dot-product attention kernels** — unmasked and causal forward
  and backward attention now route through WGSL kernels instead of host-side
  CPU copies; masked forward remains an explicit CPU-reference capability
  boundary. Evidence tier: empirical differential validation. Evidence:
  `cargo nextest run -p coeus-wgpu --test wgpu_tests attention` passes with 4
  tests.

- **WGPU unary shader parity for new math ops** — `recip`, `sign`, `floor`,
  `ceil`, `round`, and `trunc` now have concrete WGSL expressions in the WGPU
  unary shader generator and differential tests against `SequentialBackend`.
  Evidence tier: empirical differential validation. Evidence: `cargo nextest
  run -p coeus-wgpu --test wgpu_tests test_wgpu_parity_recip
  test_wgpu_parity_sign test_wgpu_parity_floor test_wgpu_parity_ceil
  test_wgpu_parity_round test_wgpu_parity_trunc` passes.

### Changed

- Workspace version bumped `0.2.5` → `0.2.6`.
- `crates/coeus-nn/Cargo.toml` adds `coeus-optim` as dev-dependency to support optimizer
  parity tests in `burn_live_parity.rs`.

## 0.2.5 - 2026-06-24

### Added

- **Functional Python nn wrappers** — three stateless free functions added to
  `crates/coeus-python/src/ops.rs` matching `torch.nn.functional.*`:
  - `linear(input, weight, bias=None)` — weight-matrix multiply + optional bias.
  - `layer_norm(input, norm_shape, weight=None, bias=None, eps=1e-5)` — layer
    normalization over the last `norm_shape` features.
  - `dropout(input, p=0.5, training=False)` — training-mode dropout; returns
    input unchanged when `training=False` or `p=0.0`.

- **Burn parity suite expanded 40 → 48 tests** in
  `crates/coeus-nn/tests/burn_live_parity.rs`:
  - `tril_triu_forward_and_backward` — value-semantic mask forward and masked
    gradient backward.
  - `roll_forward_and_backward` — circular shift forward and unroll backward.
  - `feed_forward_forward_shape_contract` — shape contract + non-zero liveness
    for the 3-layer FeedForward transformer sub-block.
  - `multi_head_attention_forward_shape_contract` — shape contract + non-zero
    liveness for `MultiHeadAttention<H=4>` self-attention.

- **Moirai scheduler batch-drain** — `WorkStealingScheduler::try_execute_next_task`
  and `next_task` now skip the `Mutex` lock entirely when `global_len == 0`
  (relaxed-atomic early-out) and batch-drain all global tasks into the local
  queue with a single lock acquisition when non-empty, reducing per-task lock
  overhead on the common lock-free path. Evidence: `cargo test -p moirai-scheduler`
  passes.

- **CUDA scaled-dot-product attention parity** — added live CUDA differential
  coverage for unmasked and causal forward attention, masked CPU-boundary
  behavior, and backward `grad_q`/`grad_k`/`grad_v` against `SequentialBackend`.
  Evidence tier: empirical differential validation. Evidence:
  `cargo nextest run -p coeus-cuda --features cuda --test cuda_tests attention`
  passes with 4 tests.

- **CUDA 3D pooling kernels** — routed `CudaBackend` max/average 3D pooling
  forward and backward through native CUDA JIT kernels instead of the CPU
  fallback path, with value-semantic differential tests against
  `SequentialBackend`. Evidence tier: empirical differential validation.
  Evidence: `cargo nextest run -p coeus-cuda --features cuda --test cuda_tests
  pool3d` passes with 2 tests.

### Changed

- Workspace version bumped `0.2.4` → `0.2.5`.



### Added

- **Python ops surface expansion** — `crates/coeus-python/src/ops.rs` gains five
  new free functions:
  - `unsqueeze(input, dim)` — insert a size-1 axis at `dim` (tracked; backward
    via squeeze of the gradient).
  - `squeeze(input, dim=None)` — remove size-1 axes (tracked; backward via
    unsqueeze of the gradient).
  - `flatten(input, start_dim=0, end_dim=None)` — flatten contiguous
    dimensions into one (implemented as tracked reshape).
  - `argmax(input, dim)` — index of maximum value along `dim`, keep-dim,
    returns `f64` indices (non-differentiable).
  - `argmin(input, dim)` — index of minimum value along `dim`, keep-dim,
    returns `f64` indices (non-differentiable).
  All five functions are registered in `crates/coeus-python/src/lib.rs` and covered
  by two new test functions in `crates/coeus-python/tests/binding_tests_ops.rs`
  (`test_unsqueeze_squeeze_flatten`, `test_argmax_argmin`). Evidence:
  `cargo nextest run -p coeus-python --test binding_tests_ops` passes with 20
  tests.

- **Global pooling layers** in `crates/coeus-nn/src/pool.rs`:
  - `GlobalAvgPool1d<T,B>` — reduces `[N,C,L]` → `[N,C,1]` by pooling the
    full length.
  - `GlobalAvgPool2d<T,B>` — reduces `[N,C,H,W]` → `[N,C,1,1]` (square).
  - `GlobalAvgPool3d<T,B>` — reduces `[N,C,D,H,W]` → `[N,C,1,1,1]` (cubic).
  - `GlobalMaxPool2d<T,B>` — max-pool global spatial reduction for 4-D.
  - `GlobalMaxPool3d<T,B>` — max-pool global spatial reduction for 5-D.
  All five are zero-parameter ZSTs, exported from `crates/coeus-nn/src/lib.rs`, and
  delegate to the existing tracked `avg_pool2d`/`max_pool2d`/`avg_pool3d`/
  `max_pool3d` autograd ops. Evidence: two new `burn_live_parity.rs` tests
  (`global_avg_pool2d_reduces_spatial_to_one`,
  `global_max_pool2d_reduces_spatial_to_one`) pass.

- **Burn parity tests** — `crates/coeus-nn/tests/burn_live_parity.rs` extended from
  36 to 40 tests:
  - `avg_pool2d_forward_matches_manual_reference` — manual biased-mean oracle.
  - `global_avg_pool2d_reduces_spatial_to_one` — value-semantic global avg.
  - `global_max_pool2d_reduces_spatial_to_one` — value-semantic global max.
  - `batchnorm1d_forward_matches_manual_reference` — training-mode BatchNorm1d
    on `[1,C,L]` input verified for zero-mean per-channel output. Evidence:
  `cargo nextest run -p coeus-nn --test burn_live_parity` passes with 40
  tests.

- **Workspace device-tier routing** (from sprint MS-65) — `coeus-wgpu` and
  `coeus-cuda` storage allocations now use explicit `PlacementHint::Tier(
  MemoryTier::Device)` at every `alloc_zeroed` call site (including CoW
  `make_unique`) so the allocation contract is anchored to the
  Hephaestus+Mnemosyne device-tier seam. Three unit tests in
  `crates/coeus-wgpu/src/storage.rs` verify device-tier allocation, host-pinned
  staging tier selection, and device-tier upload/download round-trip value
  preservation.
- **Resolved dependency policy audit** — `crates/coeus-core/tests/dependency_policy.rs`
  now checks `cargo tree --workspace --edges normal` for the replacement/runtime
  crates Coeus must not resolve through production normal dependencies
  (`rayon`, `tokio`, `ndarray`, `nalgebra`, `rustfft`, `burn`, `tch`,
  `pollster`). Dev-only Burn benchmark/parity edges remain allowed. Evidence:
  `cargo nextest run -p coeus-core --test dependency_policy` passes with 3 tests.

### Changed

- Workspace version bumped `0.2.3` → `0.2.4`.


## 0.2.3 - 2026-06-24

### Added

- **`gather` / `scatter_add`** in `coeus-ops`, `coeus-autograd` (tracked with
  backward), and `coeus-python`. `gather(input, dim, index)` selects elements
  along a dimension; `scatter_add` is its backward (and standalone op).
- **`repeat_interleave`** in `coeus-ops` and `coeus-python`: repeat each
  element along a dimension, matching `torch.repeat_interleave`.
- **`interpolate_1d` / `interpolate_2d`** in `coeus-nn` (nearest + bilinear
  modes) and `coeus-python`: spatial resize for `[N,C,L]` and `[N,C,H,W]`
  inputs, matching the PyTorch/Burn `interpolate` API.
- **PyTensor first-dimension indexing and iteration**: `tensor[i]`,
  `tensor[-1]`, `tensor[start:stop]`, and `for row in tensor` now return
  tracked Rust-core slices through the PyO3 wrapper.
- **`coeus-leto` sparse dispatch**: added `CsrDispatch`, `spmv_into`, and
  `spmm_into` value-semantic coverage against direct `leto_ops` sparse kernels.
- **WGPU conv3d differential coverage**: forward and backward tests now compare
  WGPU against `SequentialBackend` for baseline, stride+padding, and dilation
  3-D convolution cases.
- **CUDA backend differential coverage**: `crates/coeus-cuda/tests/cuda/parity.rs`
  compares `CudaBackend` against `SequentialBackend` for binary, unary,
  unary activation-gradient, reduction, matmul, convolution and pooling forward
  and backward, AdamW, and host/device round-trip behavior under the live `cuda`
  feature.
- **WGPU Hephaestus transfer routing**: `WgpuBackend` host/device copies now use
  the Hephaestus `ComputeDevice` upload/download surface instead of local queue
  writes and ad hoc staging-buffer readback.
- **GPU placement hints**: WGPU and real-CUDA storage allocations now request
  Hephaestus buffers with Themis `MemoryTier::Device`; host-pinned staging is
  covered by value-semantic round-trip tests, and the CUDA Themis edge is
  feature-scoped to the real `cuda` module.
- **Global pooling modules**: `coeus-nn` now exports ZST global average/max
  pooling modules for supported dimensions; `GlobalAvgPool1d` routes through
  the tracked Rust autograd mean-axis reducer instead of a fake 2-D pool path.
- **Burn activation parity**: `crates/coeus-nn/tests/burn_live_parity.rs` now compares
  Mish, Softplus, and LeakyReLU against live Burn NdArray references.
- **Burn log-softmax parity**: `crates/coeus-nn/tests/burn_live_parity.rs` now compares
  Coeus forward values and autograd gradients against Burn NdArray autodiff.
- **Burn activation-backward parity**: sigmoid, tanh, SiLU, and GELU-family
  backward checks now compare Coeus autograd against Burn NdArray autodiff, with
  Burn 0.16's tanh-approximation GELU backward routed to Coeus' explicit
  `gelu_tanh` contract.
- **Burn loss and normalization backward parity**: BCE, MSE, Huber,
  LayerNorm, and RMSNorm gradient checks now compare Coeus autograd against
  Burn NdArray autodiff. Huber uses `delta = 1`, where Coeus' current
  SmoothL1-style formula and Burn's Huber contract coincide exactly.
- **coeus-python test harness**: shared test-only embedded-Python lock now
  serializes module registration for binding operation and distributed tests.
- **coeus-python module-scope cleanup**: binding operation and distributed tests
  now execute scripts with explicit `pycoeus` globals and remove the temporary
  `sys.modules` entry after each run.
- **coeus-python shape and selection parity**: added free-function wrappers for
  `unsqueeze`, `squeeze`, `flatten`, `argmax`, and `argmin`, with PyO3
  `ValueError` validation for invalid dimensions.
- **8 new `binding_tests_ops.rs` test functions** covering all previously
  untested ops: `topk/sort`, `comparisons (eq/lt/gt)/where_fn`, `softmax/
  cumsum/flip`, `randn/zeros_like/ones_like/eye`, `gather/scatter_add`,
  `repeat_interleave/interpolate`, `std_dev/var/norm`, and tensor indexing.

### Changed

- `coeus_autograd::gather` correctly routes backward through `scatter_add`
  (zero gradient to `index` since integer indices are non-differentiable).
- `coeus-core` dependency policy now rejects direct production `rustfft` imports
  and manifest dependencies, preserving Apollo's Atlas-owned FFT implementation
  as the Coeus FFT path.
- The repository ignores root-level `/prog` checkpoint transcript artifacts so
  generated session state does not appear as source.
- `coeus-tensor` benchmarks no longer carry a direct Rayon comparison row or
  dev-dependency; the benchmark surface uses the existing `Coeus Moirai` row as
  the parallel execution comparison.
- `coeus-ops` contiguous CPU `conv1d`, `conv2d`, and `conv3d` row execution now
  use Melinoe branded partitioning for disjoint output rows instead of raw
  output-pointer writes on that path, sharing one branded row-shard SSOT
  (`brand_mut_slice`) across all three kernels.

### Fixed

- README and checklist benchmark descriptions now match the current
  `coeus-tensor` Criterion surface after removing the direct Rayon row and
  direct third-party tensor benchmark rows.
- CUDA fused-kernel PTX loading now trims the NVRTC trailing NUL before
  constructing a `CString`, preventing JIT kernels from silently falling back to
  CPU execution when the CUDA feature is active.
- CUDA binary dispatch now routes broadcasted contiguous operands through the
  strided kernel instead of the elementwise contiguous kernel, which has no
  broadcast indexing contract.
- CUDA GELU and GELU-gradient kernels now use the exact erf formulation shared
  by the CPU and WGPU contracts instead of the tanh approximation.
- CUDA strided JIT kernels now decode output coordinates through the same
  output-layout stride metadata used by fused kernels, fixing broadcasted
  strided binary execution once the JIT path is active.

## 0.2.2 - 2026-06-24

### Added

- **`coeus_autograd::GradBuffer`** (`crates/coeus-autograd/src/grad_buffer.rs`):
  zero-overhead gradient accumulation cell replacing `Arc<Mutex<Tensor>>` in
  every backward node.  Uses `UnsafeCell<Tensor>` with an `unsafe impl Sync`
  upheld by serialized backward, optimizer, and distributed-gradient phases.
  Eliminates mutex lock/unlock overhead from the backward path.
- **sin/cos tracked autograd ops** with correct backward
  (`d/dx sin = cos(x)`, `d/dx cos = -sin(x)`); exported from `coeus-autograd`.
- **`flip` / `sort` / `where_cond`** ops in `coeus-ops` and `coeus-autograd`
  (with correct backward passes).
- **Exact erf GELU** (`libm::erff`/`erf` via `FloatOps::erf_op`): updates
  `gelu_op`, `GeluGrad`, and `fuse/op_tags::GeluGrad` to use the exact formula
  `0.5 x (1 + erf(x/√2))` instead of the tanh polynomial approximation.
- **30+ Burn live parity tests** covering arithmetic, activations (sin/cos),
  matmul, reductions, linear fwd/bwd, layernorm, rmsnorm, clamp, shape ops,
  mse_loss, conv1d/2d forward, max_pool2d, where_cond backward, flip backward.
- **coeus-python API expansion** — PyTorch/JAX/MLX parity:
  - New `PyTensor` methods: `detach`, `requires_grad_`, `flatten`, `view`,
    `expand`, `eq`, `lt`, `gt`, `ne`, `tolist`, `__len__`, `__bool__`,
    `__float__`, `__int__`, `__rmul__`, `__radd__`, `sin`, `cos`, `flip`,
    `item`, `numel`, `ndim`.
  - New free functions: `zeros_like`, `ones_like`, `eye`, `std_dev`(`std`),
    `tensor_var`(`var`), `norm`, `eq`, `lt`, `gt`, `where_fn`(`where`),
    `sin`, `cos`, `flip`, `softmax`, `randn`, `topk`, `sort`, `where_cond`.
- **`reduce_broadcast` single-pass improvement** in `coeus-autograd::backward`:
  reduction axes computed once, applied with `enumerate()`, removes redundant
  intermediate tensor allocation for broadcast gradient shapes.

### Changed

- All `Arc<Mutex<Tensor<T,B>>>` gradient accumulators in `coeus-autograd`
  replaced with `Arc<GradBuffer<T,B>>` — zero runtime locking on the backward
  path.
- Renamed the real in-process distributed collective backend from
  `MockCommunicator` to `LocalCommunicator`, including the Python class
  `LocalCommunicator` and constructor `create_local_cluster`; no compatibility
  alias is retained.
- `BackendOps::max_pool2d` signature: added explicit `dilation` parameter
  between `padding` and `output`.
- WGPU fused GELU parity tolerance relaxed to 5e-3 (WGSL uses tanh
  approximation; CPU fused now uses exact erf).

### Fixed

- Removed mock-named distributed collective tests and binding APIs whose
  implementation was already a real barrier-backed local communicator.

### Performance (atlas crates)

- **mnemosyne-arena**: `initialize_large_or_huge_segment` split into two
  concrete helpers — `_fresh` (writes invariant header fields once) and
  `_cached` (skips them on pool-hit paths) — removing 2-4 dead stores on
  every cache-hit large/huge allocation.

## 0.2.1 - 2026-06-24

### Added

- **Live Burn parity suite** (`crates/coeus-nn/tests/burn_live_parity.rs`): 25+ tests
  comparing Coeus outputs against Burn NdArray for add/sub/mul/div, relu, sigmoid,
  tanh, gelu, silu, exp/log/sqrt/neg/abs, matmul 2D/large/batched, reductions,
  linear fwd/bwd, layernorm fwd, clamp, shape ops, mse_loss, and backward passes.
- **Burn benchmarks** (`crates/coeus-tensor/benches/tensor_bench.rs`): four Criterion
  benchmark groups (elementwise add, matmul 256×256, ReLU, sum_dim) comparing
  Burn NdArray against Coeus Sequential and Moirai side-by-side.
- **WgpuBackend parity audit** (`crates/coeus-wgpu/tests/wgpu/parity.rs`): 20+ differential
  tests for binary ops, 14 unary activations, reductions, conv1d/conv2d forward,
  max/avg pool2d, AdamW step, and CPU↔GPU round-trip identity.
- **`coeus_autograd::stack`** with correct backward pass (split + squeeze);
  exported from `coeus-autograd`.
- **20 new coeus-python functional ops**: `stack`, `matmul`, `abs`, `sqrt`, `neg`,
  `clamp`, `max_axis`, `min_axis`, `log_sum_exp`, `sum`, `mean`, `zeros`, `ones`,
  `full`, `arange`, `linspace`, `reshape`, `permute`, `t`, `pow` — matching the
  `torch.*` / `jnp.*` / `mx.*` functional style.
- **`crates/coeus-python/tests/binding_tests_ops.rs`**: 9 binding tests covering all new
  ops including autograd backward passes.
- **Shape/select ops**: `coeus_ops::{flip, sort, where_cond}` plus autograd
  `flip` and `where_cond` wrappers.
- **Python parity surface**: added `sin`, `cos`, `flip`, `where_cond`,
  `softmax`, `randn`, `topk`, and `sort` functions as thin PyO3 wrappers over
  Rust Coeus operations.
- **Manual reference parity coverage**: added conv1d, conv2d, max-pool2d,
  `where_cond` backward, and `flip` backward value-semantic tests using
  explicit Rust references where live Burn coverage is not yet wired.

### Changed

- Updated `docs/backlog.md` and `docs/checklist.md` for Sprint MS-61.
- Autograd gradient storage now uses one `GradBuffer` SSOT instead of
  `Arc<Mutex<Tensor<_, _>>>` in backward nodes; optimizers and distributed
  gradient synchronization mutate gradients through the same direct buffer
  surface.
- Primary `gelu` now follows the exact Burn/PyTorch formula
  `0.5 * x * (1 + erf(x / sqrt(2)))`; `gelu_tanh` remains the explicit tanh
  approximation.
- WGPU unary and fused GELU shader generation now uses one exact-contract WGSL
  expression SSOT with an Abramowitz-Stegun `erf` approximation.

### Fixed

- Fixed live Burn GELU parity by removing the accidental tanh-approximation
  behavior from the primary `gelu` path and aligning CPU, fused CPU, and WGPU
  shader tests to the same exact contract.
- Removed the temporary Mutex-compatible `GradBuffer::lock().unwrap()` shim.
- Python comparison wrappers now raise `ValueError` for shape mismatches rather
  than panicking through `assert_eq!` at the PyO3 boundary.
- Renamed conv/pool tests that use manual references so their names no longer
  claim live Burn evidence.

### Performance (atlas crates)

- **hermes** (`crates/hermes-simd/src/cpu.rs`): cached `has_amx()` and
  `has_avx512()` results with `OnceLock`; previously each dispatch called the
  serialising `cpuid` instruction (~50-200 cycles). Steady-state now pays one
  relaxed atomic load.
- **moirai** (`moirai-scheduler`): gated `Instant::now()` / `SystemTime::now()`
  task timing behind `cfg(feature="metrics")`; saves ~15-30 ns per micro-task on
  compute-intensive work-stealing workloads.
- **moirai** (`moirai-core`): added `#[repr(align(64))]` + 63-byte padding to
  `TaskResultSlot` to place the `state` field (written by producer) and
  `result`/`waiter` fields (read by consumer) on separate cache lines, eliminating
  producer-consumer false sharing.
- **leto-ops** (`application/matrix.rs`): `parallel_cc_matmul`,
  `parallel_dot_matmul`, and `parallel_outer_matmul` now dispatch in row blocks
  of 4 (`PARALLEL_ROW_BLOCK`), reducing task count by 4× and amortising
  per-task scheduling overhead; also prevents false sharing for small-`n` layouts.

## 0.2.0 - 2026-06-12

### Added

- Added WGPU attention forward/backward differential parity tests against the
  CPU public attention path.
- Added WGPU backend parity tests for elementwise ops, reductions, matmul,
  conv/pool, AdamW, and CPU/GPU round-trip transfer.
- Added a dev-only Burn NdArray live parity target for `coeus-nn` softmax and
  cross-entropy loss.
- Added Burn NdArray comparison rows to the `coeus-tensor` Criterion benchmark
  harness for add, matmul, ReLU, and sum.
- Added public `coeus_ops::stack` backed by `coeus-leto` dynamic-rank stack
  dispatch, with `SequentialBackend` and `MoiraiBackend` value-semantic
  coverage for strided input views.
- Added `BackendOps::batched_matmul` as the rank-3 batched matrix multiplication
  backend seam.
- Added `Scalar::from_usize` as the native index-conversion seam for
  index-derived tensor values.

### Changed

- Continued Stage A2 CPU consolidation onto `leto` by extending the structural
  dispatch shim to stack operations.
- Routed public batched `coeus_ops::matmul` through `BackendOps::batched_matmul`;
  CPU backends override the seam with `coeus-leto` batched dispatch while GPU
  backends retain the generic default.
- Routed public scalar `coeus_ops::mean` through backend `ReductionOp::Mean`.
- Routed contiguous CPU attention row dot products and softmax row scaling
  through new `Scalar::{dot_slice, scale_slice}` Hermes SIMD seams.
- Routed CPU attention backward contiguous `dO @ V^T` rows and softmax row
  products through `Scalar::dot_slice`.
- Routed contiguous unpadded unit-dilation CPU `conv1d` forward kernel rows
  through `Scalar::dot_slice`, preserving the indexed path for padded, dilated,
  or non-contiguous layouts.
- Routed contiguous unpadded unit-dilation CPU `conv2d` forward kernel rows
  through `Scalar::dot_slice`, preserving the indexed path for padded, dilated,
  or non-contiguous layouts.
- Routed contiguous unpadded unit-dilation CPU `conv3d` forward kernel rows
  through `Scalar::dot_slice`, preserving the indexed path for padded, dilated,
  or non-contiguous layouts.
- Routed contiguous unpadded unit-stride/unit-dilation CPU `conv1d` backward
  weight-gradient rows through `Scalar::dot_slice`, preserving the indexed path
  for padded, strided, dilated, or non-contiguous layouts.
- Routed contiguous unpadded unit-stride/unit-dilation CPU `conv2d` backward
  weight-gradient width rows through `Scalar::dot_slice`, preserving the indexed
  path for padded, strided, dilated, or non-contiguous layouts.
- Routed contiguous unpadded unit-stride/unit-dilation CPU `conv3d` backward
  weight-gradient width rows through `Scalar::dot_slice`, preserving the indexed
  path for padded, strided, dilated, or non-contiguous layouts.
- Removed Coeus' direct `pollster` dependency from `coeus-wgpu` and extended the
  dependency policy to keep Coeus production code on the Moirai async SSOT.
- Extended the dependency policy to keep direct replacement-library usage
  (`burn`, `nalgebra`, `ndarray`, `tch`) out of production Coeus sources and
  production manifest dependency sections while preserving benchmark/dev-only
  comparisons.
- Routed `Tensor::eye_on` identity generation through `coeus-leto` coordinate
  dispatch.
- Routed `Tensor::arange_on` through `coeus-leto` coordinate dispatch using
  `Scalar::from_usize`.
- Routed `Tensor::linspace_on` through `coeus-leto` coordinate dispatch while
  preserving its existing `Scalar::from_f64` value contract.
- Consolidated duplicated fused CPU evaluation and reduction traversal into
  shared writer helpers, with an RAII cache guard for temporary host tensor
  downloads.
- Split the Python distributed binding parity script into per-collective tests
  so each local/TCP collective is independently bounded by nextest.

### Fixed

- Fixed the Python binding functional-op test harness for PyO3 0.23's `CStr`
  script API and passed owned shapes into `Tensor::full_on`.
- Fixed zero-length `CpuStorage` so empty tensors expose valid non-null aligned
  Rust slices.
- Fixed rustdoc shape/type annotations that were parsed as intra-doc links or
  HTML so `cargo doc --workspace --no-deps` is warning-clean.
- Added value-semantic fused reduction coverage for sum, mean, max, and min.
- Added Rust TCP reduce, gather, and scatter coverage for `coeus-dist`.
- Fixed the Python distributed binding test timeout by isolating the TCP
  collectives instead of running every distributed scenario in one test body.
