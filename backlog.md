# Coeus Development Backlog

- [patch] Verify NN 0.46.4 cache admission on hosted runners and qualify the published consumer after #866 (#867).
- [patch] Verify hosted and registry qualification of NN 0.46.2 (#861).
- [patch] Verify NN 0.46.3 hosted checks and registry resolution following local input storage qualification (#863).
- [arch] Review ONNX execution and fixture module boundaries with Consus (#864).

- [patch] Verify Metal and CPU 0.45.2 and the shared Core requirement across the dependent NN branches (#868).
- [patch] Recheck release readiness for the next package revisions after recording the e2b21b28 receipts (#862).

[Atlas v1 dependency backlog and release checklist](docs/atlas-v1-handoffs.md)

Open-work queue only. Delivered items are compacted away at the commit/PR that
closed them (`git log --grep='^Item:'` or the cited PR); this file never
restates their play-by-play. Priority is one of {correctness, architecture,
verification, tightening, feature}.

- [patch] Verify Core 0.17.2 topology sharing in a clean registry consumer (#808).
- [patch] Verify one Moirai and Aequitas graph for a fresh Dist 0.45.2 consumer after publication (#856).
- [minor] Coordinate allocator versions (#858) with [Apollo #833](https://github.com/ryancinsight/apollo/issues/833) and [Leto #652](https://github.com/ryancinsight/leto/issues/652).

<a id="milestone-ladder"></a>
## Release sprint roadmap

CPU release **v0.16.0** [verified](docs/coeus-016-cpu-release.md#published-cohort). Active development sprint **v0.17.10**.
Stable target **v1.0.0**. The
[release sprint checklist](docs/checklist.md) enumerates every prospective
version from `.0` through `.9` per minor line. A line opens at `.0`,
advances through nine ordered compatible patch sprints, and takes
`.10+` until its exit is met. A subsequent minor resets the patch position
to `.0`. A verified test, documentation or compatible diagnostic change
can fill a patch sprint. Publishing any selected cohort follows the
existing separate authorization and package gates. See
[historical version evidence](gap_audit.md#version-history) for the
already traversed v0.1–v0.15 lines.

[ADR 0083](docs/adr/0083-release-scope.md) defines the local
`M-tensor-stack` milestone. Repeat its nine exits on the stable candidate.
[ADR 0088](docs/adr/0088-external-reference-qualification.md) governs the
proposed external-reference protocol. Any required new contract that
changes a provider boundary or breaks an API needs its own approval.
[ADR 0085](docs/adr/0085-release-scope.md) retains the separate 2.0 proposal.
Use [SemVer 2.0.0](https://semver.org/spec/v2.0.0.html) and the repository's
pre-1.0 breaking-change policy when classifying each candidate.

| Version line and entry class | Scope and promotion gate |
| --- | --- |
| **v0.16.0–v0.16.9+** [major] | Close the CPU cohort and harden published interfaces. Establish registry and locked-source distinctions, one type identity at exchanged boundaries, numerical and ownership equivalence, clean consumers and artifact provenance. |
| **v0.17.0–v0.17.9+** [minor] | Tensor semantics, host collectives and FFT. Close approved source-mapped layout and indexing slices before promoting dependent device and binding work. See [CPU shape allocation evidence](gap_audit.md#cpu-shape-coordinate-allocations). Own Dist host communication in Coeus and FFT numerics in Apollo. |
| **v0.18.0–v0.18.9+** [minor] | Accelerator bridge and WGPU/CUDA/ROCm/Metal. Qualify each permitted native route on an acquired device and reconcile per-package publication and SemVer baselines. |
| **v0.19.0–v0.19.9+** [minor] | Python distribution and NN. Verify the installed wheel matrix, binding parity, parameter write-back, model-family gradients and all outstanding NN reference rows. Keep PyPI versioning with the Python Cargo manifest. |
| **v0.20.0–v0.20.9+** [minor] | Autodiff modes and graph qualification. Stage an approved derivative slice, then close evidence for supported transform, tracing, compilation, export and profiling variants. Keep claims tied to real execution, graph state and provider ownership. |
| **v0.21.0–v0.21.9+** [minor] | Training, checkpoint and interoperability. Verify end-to-end state continuation, distributed behavior and provider/version compatibility. Reconcile the entire Atlas capability inventory and retain any required open work. |
| **v1.0.0-alpha.1 → beta.1 → rc.1 → v1.0.0** [major] | Assemble supported contracts, freeze after qualification, repeat on exact RC and stable revisions, and record authorized release/downstream evidence separately. Add a minor line first when required new API or architecture remains. |

A `.0` line takes approved additive changes. Open `.1+` implementation
only for compatible changes. A reviewed pre-1.0 break such as v0.16.0's
`Scalar` change takes an incompatible minor and a Breaking changelog entry.
The checklist rows are real engineering sprints. The manifests and registry
version advance according to the approved version and publication route.

### Workspace crate outcomes

The version ranges are qualification assignments. Cargo's Rust workspace
includes 15 publish-enabled members and the private wheel package. Registry
publication follows a dependency-closed cohort from actual manifests.

| Crate | Planned sprints | Contract and acceptance evidence |
| --- | --- | --- |
| `coeus-core` | v0.16–v0.17 | Sealed scalar/layout/storage, open unsafe `ComputeBackend`, initialized reads and equivalent sequential/Moirai values. |
| `coeus-cpu` | v0.16–v0.17 | Leto rank adaptation, dtype and strides, digamma and typed rejection. |
| `coeus-tensor` | v0.16–v0.17, v0.21 | Constructors, views, broadcast, copy-on-write, checkpoint archive reads and deterministic bytes. |
| `coeus-sparse` | v0.17 | COO/CSR representation, duplicate/invalid-index contract and dense product equivalence through `coeus-ops`. |
| `coeus-ops` | v0.17–v0.18, v0.20 | Promotion, broadcast, indexed/reduction kernels, dense products, provider dispatch and supported fused expression execution. |
| `coeus-autograd` | v0.16, v0.18–v0.20 | CPU physical/log-gamma gradients, native provider derivatives, reverse-mode/cache identities and reviewed new differentiation modes. |
| `coeus-nn` | v0.16, v0.19, v0.21 | Module weights, gradients, training/inference state, convolution, sequence, regularization and named optimizer inputs. |
| `coeus-optim` | v0.16, v0.21 | State and update recurrences, training continuation, scheduler and independent nonlinear/batched minima. |
| `coeus-dist` | v0.17, v0.21 | Local and TCP values, mismatch and failure behavior, gradient synchronization and separately resolved sharding obligations. |
| `coeus-fft` | v0.17 | Apollo 1-D forward/inverse and adjoint, normalization and observable host staging. |
| `coeus-accelerator` | v0.18 | Generic device storage, transfer, layout checks, first publication and renamed-crate migration. |
| `coeus-wgpu` | v0.18 | Acquired adapter type, layout, math, fusion and device residency. |
| `coeus-cuda` | v0.18 | Required NVIDIA execution with `cuda`, context lifecycle and historical API. |
| `coeus-rocm` | v0.18 | Linux SDK/API baseline plus required AMD execution with `rocm`. |
| `coeus-metal` | v0.18 | Apple Metal layout, stride, ownership and provider outputs. |
| `coeus-python` | v0.19, v0.21 | Native binding and installed wheel contracts, Python/Rust shapes and errors, stubs, optimizer and state continuation. |

### Atlas qualification ownership by sprint

The [current Atlas inventory](https://github.com/ryancinsight/atlas/blob/e9b0cca63b8d2a8de92bb7a4e413c389eb1192dc/docs/parity/repositories.json)
names the following 30 families. A family assignment is a review and
verification target. Per-reference evidence and outstanding ownership or
implementation decisions stay in the Atlas register.

| Sprint line | Capability families |
| --- | --- |
| v0.17 | `TEN-CORE`, `TEN-OPS`, `TEN-SPARSE` |
| v0.19 | `NN-BASIC`, `NN-LINEAR`, `NN-CONV`, `NN-NORM`, `NN-SEQUENCE`, `NN-MODULE`, `NN-INIT` |
| v0.20 | `AD-REVERSE`, `AD-FORWARD`, `AD-HIGHER`, `AD-TRANSFORM`, `AD-TRANSFORMS`, `GRAPH-TRACE`, `GRAPH-COMPILE`, `GRAPH-EXPORT`, `TOOL-PROFILE` |
| v0.21 | `TEN-RESOURCE`, `OPT-UPDATE`, `OPT-SCHED`, `PREC-MIXED`, `DIST-SHARD`, `DIST-TRAIN`, `IO-CHECKPOINT`, `INTEROP-TENSOR`, `DATA-PIPE`, `DEPLOY-SERVE`, `COMPAT-LEGACY` |

<a id="coeus-stable-qualification"></a>
## COEUS-STABLE-QUALIFICATION — Qualify the 1.0 tensor stack

- Status: todo; priority: verification; basis: 941f58a793ab; [major].
- Outcome. Close the roadmap and its [release sprint checklist](docs/checklist.md)
  on exact candidate revisions. Report local Coeus qualification and Atlas
  qualification as distinct evidence claims.
- [patch] Use [Trusted Publishing](docs/coeus-016-cpu-release.md) for
  the authorized CPU batch. Verify each indexed prerequisite before upload
  of any dependent. Rehearse the locked archives after every provider
  update, including Git dependencies Cargo converts to registry requirements.
- [ ] [patch] Repeat the [autograd input tracking checks](gap_audit.md#autograd-input-tracking)
  on the integrated revision and exercise the BCE and KL target gradients
  in a fresh consumer when the CPU cohort containing the fix is available.
- [ ] [arch] Review ADR 0088 and inventory every Coeus-owned Atlas capability
  and mapping. Assign each critical feature and each unresolved semantic
  variant to an owner and product path. Require source-backed classification
  for unknown, unsupported, externally owned, and inapplicable cases.
- [ ] [minor] Sequence approved tensor and AD mappings by dependency, starting
  with a reviewed construction/layout or matmul-to-gradient workflow.
  Expand through NN/optimizer/state, native backends, and the remaining
  approved graph/transform, distributed, interoperability, data, export,
  deployment and tooling obligations. New contracts require the applicable decision.
- [ ] [patch] Finish the v0.17.4 indexed-update reference matrix for the
  supported Rust and Python variants. The PyTorch CPU slice verifies
  values, gradients and upper-bound rejection. Track the remaining
  runtime references and classify scalar conversion, integer dtypes and
  empty-index precedence before promotion.
  [PyTorch indexed evidence](gap_audit.md#pytorch-indexed-views).
- [x] [patch] Optimize and locally qualify v0.17.7 host collectives on
  thread-local and loopback TCP paths. Verify ordered value results,
  staging allocations, divergent collective/root deadlines and TCP peer
  loss. [Host collective evidence](gap_audit.md#host-collective-staging).
- [x] [patch] Verify v0.17.7 on landed `1cc1d73d`. All six native test
  shards and the aggregate gate passed.
  [Host collective evidence](gap_audit.md#host-collective-staging).
- [x] [patch] Qualify v0.17.8 Apollo 1-D staging and adjoints locally.
  Borrow contiguous inputs, limit strided staging to one host buffer,
  and preserve all bins of a general inverse and forward pullback.
  [Apollo evidence](gap_audit.md#apollo-fft-host-staging).
- [x] [patch] Verify v0.17.8 on landed `a430e605`. All six native test
  shards and the aggregate gate passed.
  [Apollo evidence](gap_audit.md#apollo-fft-host-staging).
- [x] [patch] Consolidate tensor, collective and spectral host reads.
  Verify typed span rejection, scalar and empty reads, higher-rank
  striding, and the eliminated TCP and FFT allocation requests.
  [v0.17.9 evidence](gap_audit.md#tensor-dist-and-fft-line-exit).
- [x] [patch] Close the protected v0.17.9 merge at `b5131a13`.
- [x] [patch] Qualify the v0.17.10 Dist/FFT package archives with the CPU
  cohort. Check the normalized provider graph and run a standalone staged
  consumer. Verify the local scatter ownership handoff.
  [Package and scatter evidence](gap_audit.md#dist-and-fft-package-qualification).
- [ ] [patch] At v0.17.11, qualify the individual Dist/FFT release gate
  against the checksum-verified archived locks. Fresh resolution of
  their 0.10.0 baseline fails in Leto.
- [ ] [patch] After authorized publication of the intervening Coeus
  dependencies and Dist/FFT, repeat the consumer against crates.io and
  record receipts and source identities.
- [ ] [patch] Review the remaining TEN-CORE constructor, layout and dtype
  mappings after ADR 0088 review. Carry the remaining indexed reference
  variants as their own TEN-OPS increment before promotion.
- [ ] [arch] Review a versioned collective-identity contract before the
  distributed line exit. TCP gather and reduce share a frame shape and can
  both succeed when ranks run different operations with the same count.
  Specify how operation, root and scalar agreements are detected, and
  review failure propagation for thread-local participants. Obtain an
  accepted ADR and migration plan before changing the wire contract or
  the local communicator's error type.
  [Current transport limits](gap_audit.md#host-collective-staging).
- [ ] [major] Repeat the nine `M-tensor-stack` exits, qualify every owned Atlas
  mapping and approved critical product path, and verify per-package SemVer,
  artifacts and clean downstream resolution. See the
  [Atlas Coeus exit record](https://github.com/ryancinsight/atlas/blob/e9b0cca63b8d2a8de92bb7a4e413c389eb1192dc/docs/parity/repositories.json).

<a id="atlas-coeus-backend-045"></a>
## ATLAS-COEUS-BACKEND-045 — Unseal ComputeBackend and unify matmul (residual)

- Status: todo (matmul unification landed); priority: architecture; [minor] [arch].
- Outcome: matmul reaches every provider through one generic dispatch; no vendor crate carries a matmul kernel. Delivered: `ComputeBackend` unsealed, `coeus-accelerator::matmul` added over `DenseProductOps`, `CudaBackend`/`WgpuBackend` migrated, `MatmulProvider<f32>` declared for Metal/ROCm.
- Residual 1 (external blocker): `HephaestusBackend<P>` still lacks `PoolOps`/`UnfoldFoldOps`, so it does not satisfy `BackendOps<f32>` for Metal/ROCm; re-open trigger is a `PoolOps<D,T>`/`UnfoldFoldOps<D,T>` seam landing upstream in `hephaestus-core`. ~2.8k pool + ~0.9k-1.0k unfold/fold lines per vendor crate stay forked until then.
- Residual 2: device-side equivalence of the provider matmul kernel against the deleted consumer kernel needs a GPU-capable CI run (no adapter on the development host).
- Residual 3. A historical API comparison against the predecessor 0.10.0 surface reported five added associated types. Use the latest published `coeus-hephaestus` 0.11.0 archive for the migration comparison and qualify first publication separately for `coeus-accelerator`.
- Links: [ADR 0066](docs/adr/0066-provider-owned-dense-product-bridge.md).

<a id="coeus-hook-runtime-pin-test"></a>
## COEUS-HOOK-RUNTIME-PIN-TEST — Test that CI pins one Atlas checkout at the tested revision

- Status: todo; priority: verification; [patch]; basis: 779c14b7.
- Outcome: a parse-based test of `.github/workflows/ci.yml` fails when the `format` or `tests` job does not hold one Atlas checkout at the revision `scripts/tests/test_hooks.py` pins, with `ATLAS_HOOK_RUNTIME` pointing at it. Its docstring, test name and the `ci.yml` comment state exactly what it enforces and list what it does not read.
- Needs: none.
- Scope: `scripts/tests/test_hooks.py`, the `ci.yml` comment on `ATLAS_RUNTIME_REVISION`.
- Prior attempt: `refs/pull/652/head` (178 test lines, three reviewed FAILs, whose witness IDs below are defined in the round 2 and 3 verdict comments on PR #652). No YAML library is imported by any script here and the Format job installs none; its small block-mapping reader failed on the cases below.
- Acceptance, each a mutant of `ci.yml` alone that the test fails, or a case the docstring and `ci.yml` comment name as unread: step `env` setting the revision name on the checkout step (R5c, T4); a second checkout of `RyanCinsight/atlas`, `${{ github.repository_owner }}/atlas`, or `uses: Actions/checkout` (R4b, R4c, R4d, T6); job `env` by alias (R2b); revision edited, old line kept as a comment, both refs set to another SHA (M6-M8); runtime value, checkout path, runtime removed, second runtime step, tests-job runtime (C1-C4, T3).
- Block scalars, the round-3 survivors (each AtlasRuntimePinTests-passing at that head): a second atlas checkout with `uses: >-` (N36 format, N36t tests), with a repository expression (N36b, N36bt); `env: >-` and `with: >-` holding an expression that evaluates to a mapping, on the checkout step, the tests-job checkout step and the format job (N37, N37t, N37j, N38). Controls that fail: the one-line forms N37p, N38p.
- Filed with them, each named unread or enforced: step `env` set on the checkout step instead of the test step (F1), key case (F2), a later checkout into the same path (F3), `github-server-url` (F5).
- Rule: no sentence says the test enforces a case it does not read; each docstring, test name, `ci.yml` and PR sentence is checked against a mutant before it is written.

<a id="coeus-cpu-unary-instantiation-fanout"></a>
## COEUS-CPU-UNARY-INSTANTIATION-FANOUT — Bound per-operation, per-rank kernel instantiation

- Status: todo; priority: tightening; [patch]; basis: 9703c24a.
- Outcome: the `wgpu_ops` test crate emits fewer monomorphized unary-kernel copies, with the enumerated tests and the CPU unary kernel throughput unchanged.
- Evidence: `cargo llvm-lines -p coeus-wgpu --test wgpu_ops` at 9703c24a (load-invariant): 3,081,577 IR lines in 79,478 copies; the crate's own code is 61,753 (2%); `leto_ops` 980,802 (32%), `core` 901,130 (29%, `array::try_from_fn_erased`), `hephaestus_wgpu` 720,599 (23%). One uncontrolled `--timings` run of `cargo test --no-run -p coeus-wgpu --test wgpu_ops` at 553308f3 (in-stack opt-level 0, 24 CPUs shared with about 41 other rustc/cargo processes) took 4m44s: `apollo-fft` 109.5 s (reached through `coeus-autograd`), then the `wgpu_ops` rustc unit 92.9 s; these timings are context, not a gate. The 13m06s in the deleted item came from a multi-target RED compile with no recorded profile; this single-target build does not reproduce it.
- Partition: `wgpu_ops` is one harness binary of 152 tests (130 `#[test]` attributes, two inside macros that expand 24 times), and every test file that has a `#[test]` also uses a WGPU backend (file-level search; per-test use not checked), so no CPU-only file exists to move. It builds `f32`, `i32` and `u32` tensors (`fusion.rs`, `device_outputs.rs`). The unary-kernel copies below come from the kernels' instantiation, not from test placement, so splitting tests by backend would not remove them.
- Mechanism (hypothesis, not yet falsified): `coeus_cpu::dispatch::elementwise::unary_n::<T, N>` has 65 `UnaryOp` arms with one closure each and ranks `N` in 0..=6 (`MAX_DISPATCH_RANK`); `wgpu_ops` contains 538 copies each of `leto_ops` `strided_serial` and `strided_parallel` and 492 of `hephaestus_wgpu::prepare_unary_inner` (`f32` 428, `i32` 64). These counts do not reconcile to arms times ranks and no such derivation is claimed; the `hephaestus_wgpu` rank range is unverified. The per-arm closure is deliberate (comment in `unary_n`), so a change needs a throughput baseline.
- Scope: `crates/coeus-cpu/src/dispatch/elementwise.rs` and its binary/assign siblings. The `hephaestus_wgpu` share and the `apollo-fft` unit are provider-owned and have no item on the hephaestus or apollo boards yet; they are to be filed there, not edited here.
- Needs: none; the spike precedes the implementation.
- Acceptance: the spike first records the baseline count of `strided_serial` instances whose closure is a `unary_n` closure and writes a target derived from its design as arms retained times ranks retained, strictly below that baseline; the item closes when the same `llvm-lines` command counts at or below the target, with every `UnaryOp` arm and the supported rank range 0..=6 (`MAX_DISPATCH_RANK`) retained, so lowering the rank bound does not meet it; `cargo nextest list -p coeus-wgpu --test wgpu_ops` names equal before and after; and the Criterion group the spike names as reaching `coeus_cpu` `unary_n` (no committed bench names it; `coeus-tensor` `activation` runs `SequentialBackend`, whose route is unchecked) shows a median within its confidence interval on isolated cores of one host.
- Next step: spike. Run `llvm-lines` on `coeus-metal --test elementwise` and `coeus-rocm --test elementwise` (both depend on `coeus-cpu`, and their `elementwise` targets carry no crate-level `cfg`) and on `coeus-ops` tests to see whether the copies are emitted per leaf binary; name the throughput bench; then choose between flattening contiguous views to rank 1 and a rank-erased inner function, with an ADR if the dispatch contract changes. File the provider items on the hephaestus and apollo boards.
- Metal and ROCm layout: `coeus-metal` and `coeus-rocm` each have seven test targets (`attention`, `cross`, `cross_entropy`, `elementwise` with its `extended` module, `nn_sinusoidal`, `reduction`, `staggered`); only `attention` and `cross_entropy` carry a crate-level `cfg`, so the other five per crate compile and list tests on this host. None of them is measured yet.

<a id="coeus-autograd-l1-provider-001"></a>
## COEUS-AUTOGRAD-L1-PROVIDER-001 — Collect hosted evidence for the provider-owned L1 loss

- Status: todo (implementation + local verification complete); priority: verification; [patch] [arch].
- Outcome: L1 forward/backward compose provider `sub`/`abs`/`mean_axis`/`sign`/`mul`/`neg`; no host-resident `Vec<T>`. Already true in the merged implementation.
- Residual: hosted WGPU/CUDA/ROCm/Metal evidence remains pending before this child can close; the pre-1.0 `L1LossNode` representation change (`diffs: Vec<T>` → provider-resident `Tensor<T,B>`) needs the package's next SemVer review.
- Local evidence: focused Clippy, Nextest 3/3, doctests (autograd 16/16, nn 8/8 with 2 intentionally ignored), formatting, residue scan, diff hygiene pass.
- Next step: run the exact-head hosted backend matrix and record the SemVer classification.

<a id="coeus-autograd-lp-norm-provider-001"></a>
## COEUS-AUTOGRAD-LP-NORM-PROVIDER-001 — Collect doctest/SemVer evidence for provider-owned Lp norms

- Status: todo; priority: verification; [major] [arch].
- Outcome: `norm_p`/`norm_p_axis` perform provider-resident forward/backward (CPU via Leto `PowfOp`, WGPU/CUDA/ROCm/Metal via Hephaestus scalar-strided `PowOp`) — already merged (`4b915102`, `d775cd90`, provider blocker resolved in `cd36ee64`).
- Residual: collect workspace-doctest evidence against the delivered revision, and run SemVer against the intended baseline (existing published-0.9.0 comparison found three pre-existing cumulative-scan/fusion breaks unrelated to this item; classify Lp-norm-specific breaks separately).
- Evidence so far: `cd36ee64` records passing locked provider checks, provider Clippy, Hephaestus regressions, and backend-parity run `31052471989` for WGPU/CUDA/ROCm/Metal.
- Links: [ADR 0056](docs/adr/0056-provider-owned-lp-norms.md).
- Next step: run the workspace doctest suite and `cargo-semver-checks` against the recorded baseline; record both in this item.

<a id="coeus-nn-parameter-reload"></a>
## COEUS-NN-PARAMETER-RELOAD — Qualify remaining trainable-module parameter write-back

- Status: todo; priority: correctness; basis: 941f58a793ab; [patch].
- v0.16.0 scope complete locally. Six SGD regressions fail on the
  unchanged baseline and pass with the shared weight-then-bias loader
  in Conv and ConvTranspose. All 328 NN package tests pass.
  [Baseline evidence and regression](gap_audit.md#module-parameter-write-back).
  [PR #711](https://github.com/ryancinsight/Coeus/pull/711) merged at
  `cc9b1be73527c5c4982356feaf73c17258fa785a` after all five required
  checks passed. The read-only CPU cohort gate passed on that SHA for
  all eight v0.16.0 packages. The v0.19.7 work retains the wider matrix.
  [Qualification evidence](gap_audit.md#cohort-write-back-verification).
- Remaining scope for v0.19.7. Audit other trainable modules and binding
  entry points for write-back. Require an actual optimizer update,
  stored values and changed forward results on any affected path, plus
  malformed inventory rejection. Keep the Conv and ConvTranspose
  regressions in the release matrix. Reclassify a change to the public
  loading contract before implementation.

<a id="coeus-benchmark-manifest-g043"></a>
## COEUS-BENCHMARK-MANIFEST-G043 — Close remaining partial rows in the every-family evidence manifest

- Status: todo; priority: verification; [patch].
- Outcome: every implemented NN family has a non-partial Criterion and Python-differential disposition in `crates/coeus-nn/benches/nn_bench/evidence.tsv`.
- Evidence: Criterion lane complete (0 partial, via #593/#594/#596/#597: 52 new run benches; consistency check 2/2). Python lane still partial on 4 rows: conv, dropout, regularization, rnn.
- Acceptance: the manifest consistency check passes with zero partial rows, or each remaining partial row has a recorded reason (no comparable Burn/PyTorch API) rather than a silent gap.
- Non-goal: fabricating unsupported external-framework rows (several families have no Burn/PyTorch equivalent and are correctly Coeus-only).
- Next step: close the 4 partial Python rows (conv transpose/depthwise variants, dropout stochastic train-mode, regularization train-mode, rnn sequence variants) with pytest differential coverage or explicit inapplicability records.

<a id="coeus-staggered-vendor-wiring"></a>
## COEUS-STAGGERED-VENDOR-WIRING — Bind the remaining vendor backends for StaggeredPairOps

- Status: todo; priority: tightening; [minor].
- Outcome: bind `StaggeredPairOps<f32>` for CUDA and Metal through the existing provider-owned kernels and shared staggered dispatch.
- CUDA: `coeus-cuda` already uses the Hephaestus CUDA provider with no Cutile/`cuda-bindings` dependency; add the missing provider/backend binding without duplicating dispatch.
- Metal: `HephaestusBackend<MetalProvider>` already uses the generic bridge; add `StaggeredProvider` for `MetalProvider` to obtain its existing generic implementation.
- Blocked (external): ROCm requires upstream staggered kernels in Hephaestus (`CudaStaggered3DOps`/`MetalStaggered3DOps` exist upstream; ROCm does not).
- Acceptance: exercise the shared gradient/divergence, axis, adjoint, and invalid-grid oracles on real CUDA and Apple Metal devices; preserve typed acquisition failures.

<a id="coeus-release-1-0-0-001"></a>
## COEUS-RELEASE-1-0-0-001 — Release Coeus 1.0.0

- Status: blocked; priority: verification; [major]; owner: root.
- Blocker. Separate release authorization. Reopen after the stable candidate
  passes its checklist and publication is authorized.
- Outcome. The exact v1.0.0 source, versioned public contracts, migration notes
  and selected artifacts are traceable. Set Rust workspace and dependency
  versions together. If the approved Python release coincides, version the
  wheel from its separate manifest.
- Acceptance. Record passing package API gates, validated package and wheel
  contents, and the authorized release routes. Verify registry receipts,
  artifact digests and clean Rust/Python consumers in dependency order.
- Scope decision. [ADR 0083](docs/adr/0083-release-scope.md) governs the
  local milestone. [ADR 0085](docs/adr/0085-release-scope.md) governs the
  separately proposed next major when accepted.

<a id="ms-445-python-release-wheels"></a>
## MS-445 — Python release wheels

- Status: blocked; priority: verification; [patch]; owner: root.
- Blocker: release authority; publication is a non-goal of the 1.0 ladder ([ADR 0083](docs/adr/0083-release-scope.md)). Re-open trigger: the user grants release authority after the milestone closes.
- Outcome: a GitHub Release tagged `coeus-python-v<version>` builds locked Linux/Windows/macOS wheels for CPython 3.9-3.13, installs and imports each as `pycoeus`, attests and attaches artifacts, then publishes to the `coeus-python` PyPI project through OIDC.
- Delivered: the release workflow (`.github/workflows/python-release.yml`) and distribution contract are implemented; GitHub environment `pypi` accepts only `coeus-python-v*` tags; a locked CPython 3.13 wheel builds, installs, and imports as `pycoeus`.
- Residual. Verify the full hosted wheel matrix on the selected head and confirm the PyPI trusted-publisher settings for that release route. Historical PyPI wheels exist at 0.10.0.
- Non-goal: Python binding behavior changes.

<a id="coeus-registry-package-1"></a>
## COEUS-REGISTRY-PACKAGE-1 [patch] — Qualify automatic publication for coeus-cpu

- Status: blocked; priority: verification; [patch]; owner: unclaimed.
- Blocker: inspecting the `coeus-cpu` Trusted Publisher registration needs a signed-in crates.io owner of that crate, and the automatic route is qualified only by a release run. Re-open trigger: the owner inspects the registration, or release authority for the next cohort is granted.
- Evidence: the log of [job 137328612002](https://github.com/ryancinsight/Coeus/actions/runs/45060488822/job/137328612002) reads ``the remote server responded with an error (status 403 Forbidden): The provided access token is not valid for crate `coeus-cpu` ``. The 0.14.0 log is not read.
- The 0.15.0 release workflow's crates.io token received HTTP 403 when it
  reached `coeus-cpu`. Publishing that crate from the exact merge revision
  with the existing Cargo credential unblocked the remaining automatic
  uploads. The same failure occurred in 0.14.0.
  [Release run](https://github.com/ryancinsight/Coeus/actions/runs/45060488822)
- Inspect the `coeus-cpu` Trusted Publisher registration for the
  `ryancinsight/Coeus` repository, `rust-release.yml` workflow, and
  `crates-io` environment before the next cohort. Qualify the automatic
  route on the next authorized release.

<a id="coeus-oversized-files"></a>
## COEUS-OVERSIZED-FILES — Split files past the 500-line target

- Status: todo; priority: tightening; [patch]; owner: unclaimed.
- Outcome: the files over 500 lines are split into leaf modules by operation family; 1 remains, pending a public-contract migration.
- Delivered: `coeus-python/src/tensor/pyimpl/pytensor.rs` (985 lines) is now `pytensor/{mod,construct,protocol,arithmetic,unary,reduction,shape,indexing,compare,inplace,cast,grad}.rs`, largest 152, one `#[pymethods]` section per file (pyo3's `multiple-pymethods` feature); `coeus-ops/src/shape/einsum.rs` (688 lines) is now `einsum/{mod,dispatch,subscript,binary,ternary,single}.rs` plus its `tests`. Thirteen further files are split by operation family: `coeus-autograd/tests/cache_benchmarks.rs` (720 lines) is now `cache_benchmarks/benches/{mod,graphs,plans,lookup}.rs`; `coeus-autograd/tests/autograd/gradcheck/activation.rs` (658) is now `activation/{mod,smooth,elementwise,branch}.rs`; `coeus-wgpu/tests/wgpu_ops/backend/wgpu/parity/elementwise.rs` (616) is now `parity/elementwise/{mod,binary,activations,inplace,buffer,unary}.rs`; `coeus-autograd/src/ops/nn/pool.rs` (610) is now `pool/{mod,max,avg,adaptive}.rs`; `coeus-autograd/tests/autograd/gradcheck/losses.rs` (594) is now `losses/{mod,regression,classification,ranking,similarity}.rs`; `coeus-nn/benches/nn_bench/provider/normalization_forward.rs` (583) keeps six benchmarks and moves the rest to `normalization_forward/extended.rs`; `coeus-optim/src/least_squares/tests.rs` (562) keeps the test bodies and moves the problem fixtures to `tests/fixtures.rs`; `coeus-autograd/src/ops/interpolation.rs` (543) is now `interpolation/{mod,linear,grid_sample}.rs`; `coeus-nn/benches/nn_bench/provider/pooling_interpolation.rs` (529) is now `pooling_interpolation/{mod,pool,interpolation}.rs` plus the existing `extended.rs`; `coeus-autograd/src/ops/linalg.rs` (522) is now `linalg/{mod,dense,sparse}.rs`; `coeus-core/tests/core_ops/policy/dependency_policy.rs` (510) is now `policy/dependency_policy/{forbidden,lockfile,dependency_tree,workspace}.rs`; `coeus-ops/src/resize.rs` (502) is now `resize/{mod,taps,forward,backward}.rs`; `coeus-ops/tests/alloc_budget.rs` (501) keeps the allocator harness and moves the five kernel budgets to `alloc_budget/kernels.rs`. The scan now reports 1 oversized file.
- Residual: `coeus-ops/src/backend_ops/traits/conv.rs` (645 lines) holds the `ConvOps` trait, whose twelve rank-specific default methods carry long signatures, rustdoc and ratcheted `too_many_arguments` expectations; moving them out of the trait changes the public contract, so it waits for a request-struct migration.
- Scope: repo-wide scan for the rest.
- Acceptance: each split file's module retains domain cohesion; no file regresses over 500 lines.
- Next step: migrate the `ConvOps` trait to request structs, then split the trait file; the request-struct migration is a public-contract change and needs its own ADR.

<a id="coeus-accelerator-padops-adoption"></a>
## COEUS-ACCELERATOR-PADOPS-ADOPTION — Adopt hephaestus's PadOps<D, T> seam

- Status: blocked; priority: architecture; [patch]; owner: unclaimed.
- Outcome: `coeus-accelerator` consumes hephaestus-core's `PadOps<D, T>` seam once merged, instead of any local padding duplication.
- Blocker: hephaestus PadOps seam not yet merged upstream (re-open trigger: hephaestus-core PadOps<D,T> lands).
- Scope: `coeus-accelerator` padding call sites.
- Acceptance: coeus-accelerator padding routes through the upstream seam; no duplicated padding logic remains locally.

