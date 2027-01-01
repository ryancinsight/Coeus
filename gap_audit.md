# Coeus Gap Audit

**[patch] ONNX cache admission (#867).** At 69714af0, 24 growing shapes leave no space for a later 16,384-element activation. The next identical Shape call allocates 65,817 bytes. NN 0.46.4 retires buffers in order and evicts the oldest idle allocation when full. The bound counts allocations, not bytes.

## [patch] ONNX input storage (#863)

At ab73354a a rank-two Shape graph on 8,192 contiguous floats allocates 33,049 bytes warm. NN 0.46.3 uses 281 bytes warm. Cold transposed binding falls from 66,297 to 33,529 bytes including the 32,768-byte logical read. Review reproduced 65,817 warm bytes for 16,384 floats after 24 descending transposes at b69a57d7. A retiring materialized input now enters the pool only if no suitable spare exists. These are local sequential CPU measurements.

## [patch] ONNX reference coverage (#861)

On e2b21b28 and 60b56525 the opt-in parity test accepts a FaceMesh manifest without outputs and a same-length landmark file containing 1,404 NaNs. Ordered comparisons with NaN never update the error maximum. NN 0.46.2 validates the exact graph output set and every scalar before reporting timings. It retains the strict scaled error limit and compares fresh and reused inference bitwise on reversed input. The independent OpenCV vectors cover the original input. The alternate input tests state reuse only.

**[patch] Published Core requirements (#868).** At 1aa565cf the Atlas 750560c0 guard reports ten published packages with a raised Core requirement. The topology fix changes no public signature. Keep the existing compatible requirement for consumers, select Core 0.17.2 by path and lock, and version CPU independently for its changed manifest. After this correction the guard still detects the changed Metal dev dependency at 1b8e763d. Metal takes a separate patch. The prior queue rejects that split before CPU discovery, so check the exact device map and retain the provider and Ops equality gate.

**[patch] Published prerequisites (#862).** At 534114fe release discovery rejected CPU 0.45.1 as coming from another commit. Eleven non-yanked registry archives match their index checksums, clean e2b21b28 source, original manifests and archived source files. Preserve exact receipts only for those package/version pairs. New versions still require the qualified revision.

## [patch] Shared dispatch width (#808)

At e2b21b28, after Moirai configured its worker count, the first Coeus query allocated five blocks totaling 180 bytes on the macOS test host. A second topology probe can also disagree with the first after an affinity change. Core 0.17.2 reads the same Moirai Core snapshot as the runtime. The [isolated test](crates/coeus-core/tests/parallelism.rs) checks width equality, zero allocation and zero-sized dispatch. The process snapshot remains subject to [Moirai #995](https://github.com/ryancinsight/Moirai/issues/995).

## [patch] Distributed I/O providers (#856)

At 534114fe, the [graph regression](crates/coeus-dist/tests/distributed/providers.rs) finds two identities each for Aequitas, Moirai Async, Async Macros, Core, PAL and Utils. Advancing only the runtime would split it from Apollo FFT and Leto Ops. Dist 0.45.2 consumes the runtime’s TCP and timer exports. This selects Async 0.12.1 with its own delay driver in place of Async 0.14’s PAL timer. Loopback tests exercise blocked transfers, mid-frame timeout, link poisoning and worker shutdown. Default and all-feature normal graphs resolve one Aequitas 0.14.4 and one version per Moirai package. Mnemosyne Memory 0.11 and 0.16 remain (#858).

## Autograd input tracking

[patch] The follow-up to [#762](https://github.com/ryancinsight/Coeus/issues/762) found two further omissions on [main at da2534e](https://github.com/ryancinsight/Coeus/commit/da2534e1b4b8d2163a6c721f83bb6f693c67e0ac). Both losses accepted a target variable but retained only its tensor. A frozen first input suppressed graph construction. Tracking both inputs created a node but still left every target gradient at zero.

| Public call with only the target tracked | First target gradient on main | Analytic value |
|---|---:|---:|
| `binary_cross_entropy`, prediction 0 clamped to 1/8, four terms | 0 | log(7)/4 ≈ 0.4864775373 |
| `kl_divergence`, P = 1/8, Q = 1/2, four terms, seed −2 | 0 | (log(4) − 1)/2 ≈ 0.1931471806 |

For upstream seed `g` and `N` terms, the coefficient of the target in [BCE](crates/coeus-autograd/src/ops/nn/loss/bce.rs) is `g (log(1-q) - log(q)) / N` at clamped probability `q`. Sum these coefficients for each shared target. In [KL](crates/coeus-autograd/src/ops/nn/loss/kl_div.rs) the product rule gives `g (1 + log(P) - log(Q)) / N` for positive `P`. At zero mass and finite log Q the unscaled right derivative tends to negative infinity. The zero-seeded function is constant. The [public regressions](crates/coeus-autograd/tests/autograd/losses/targets.rs) exercise both cases and [central differences](crates/coeus-autograd/tests/autograd/gradcheck/losses/classification.rs) check both operands in binary32 and binary64 away from the boundaries.

The [tracking tests](crates/coeus-autograd/tests/autograd/input_tracking.rs) cover 38 two-input and 12 three-input cases across arithmetic, contractions, losses, indexing, interpolation, scans, checkpointing, attention, convolution and normalization. Each of the 248 subsets checks recording, frozen leaves, `no_grad` and equality of each requested gradient with the fully tracked run. These comparisons detect lost dependencies. The analytic checks above independently establish the corrected derivatives.

The source review followed direct gates, shared constructors and composed operations through their backward inputs. Discrete indices, class labels, mask decisions and teacher data supplied as tensors or slices have no requested adjoint. BatchNorm coverage uses training mode. The separate [eval-mode detachment](https://github.com/ryancinsight/Coeus/issues/729) occurs in the NN wrapper before it calls autograd.

### Local verification of coeus-autograd 0.42.1

With only the test changes applied to each of `da2534e` and [0.42.0 at 1ba1951](https://github.com/ryancinsight/Coeus/commit/1ba195129d93b1c3d2cb8d5cf01ce22af9d0337e), `cargo nextest run --locked -p coeus-autograd --test autograd_ops --no-fail-fast` passed 280 of 287 tests. The four analytic cases, two gradchecks and the tracking test for losses failed. The patch passes all 287 with identical inputs and assertions.

On macOS arm64 with Rust 1.97.0, `cargo nextest run --locked -p coeus-autograd
-p coeus-nn --run-ignored all` passed 851 tests and the same command with
`--features coeus-autograd/physical-units` passed 868. Both modes passed
workspace all-target Clippy and warning-denied docs. Doctests passed 26 and 31
respectively, with two ignored NN examples per mode. Formatting, lockfile
validation and the all-feature patch API comparison against `1ba1951` passed.

The locally built Python extension passed 80-digit decimal reference checks for both BCE entry points and KL, including chained targets and repeated backward calls. These local results cover CPU execution. [PR #826](https://github.com/ryancinsight/Coeus/pull/826) tracks hosted checks. A fresh registry consumer could not resolve the unreleased `coeus-autograd = "=0.42.1"`.

## Huber target gradient

[patch] [#762](https://github.com/ryancinsight/Coeus/issues/762) reproduces on [`c95ebbe`](https://github.com/ryancinsight/Coeus/commit/c95ebbeda94a07dcdeb8125607a6e69f7fcbcefd). With only the target tracked, `backward()` succeeded without a creator and left its gradient at `[0, 0, 0]`. [PR #771](https://github.com/ryancinsight/Coeus/pull/771) landed the two-input check in [dcc9840](https://github.com/ryancinsight/Coeus/commit/dcc984067a9daff54dadc2c8c181da8a2a0b213b).

The [public regression](crates/coeus-autograd/tests/autograd/losses.rs) uses residuals `[0.5, -3, 3]` and δ = 1.5. The mean is 55/24. Differentiating with respect to the target gives `-clamp(pred - target, -δ, δ) / 3`, or `[-1/6, 1/2, -1/2]`. The same test passes locally with exact binary64 comparisons. The prediction has no gradient buffer and `no_grad` suppresses recording without changing the loss.

## CPU 0.16.0 publication

[patch] The Themis floor correction and Trusted Publishing resolved the [locked packaging failure](https://github.com/ryancinsight/Coeus/actions/runs/49127849458) and the CPU upload rejection. The [published cohort](docs/coeus-016-cpu-release.md#published-cohort) matches `dbcaccc2` across all eight archives and tags. The registry consumer passed 29 tests. Compatibility across later patch releases remains separate from verification of this pinned set.

## Verified downstream provider migration

A new external Cargo project resolved the consuming package without a pre-existing lock or provider overrides. Its registry graph includes `hephaestus-core 0.32.0`, `hephaestus-cuda 0.32.0`, `hephaestus-metal 0.32.0`, `hephaestus-rocm 0.32.0`, `hephaestus-wgpu 0.32.0`. The committed lock passes 182 executed tests covering tensor, storage and accelerator execution contracts (0 tests excluded or skipped in that run). The workspace and all targets compile against one published Core. Native Metal device acquisition was required. On this macOS host the ROCm and CUDA device-dependent cases can return after the availability check. The Linux ROCm release checks cover SDK compilation and adapterless behavior. Native AMD and NVIDIA execution remains a separate V1 gate. [Metal release](https://github.com/ryancinsight/hephaestus/releases/tag/crate-hephaestus-metal-v0.32.0) and [ROCm release](https://github.com/ryancinsight/hephaestus/releases/tag/crate-hephaestus-rocm-v0.32.0).

## Incremental release baseline

Reviewed Coeus `main` at [`941f58a793ab`](https://github.com/ryancinsight/Coeus/commit/941f58a793ab49c2d8f905ae939aef3c9cfff482) on 2026-12-02. Fifteen Rust members inherit 0.16.0. The private `coeus-python` manifest is 0.12.0. [PR #707](https://github.com/ryancinsight/Coeus/pull/707) selects eight Rust CPU members for the v0.16.0 release.

| Package group | Highest non-yanked crates.io or public PyPI version observed |
| --- | --- |
| `coeus-core`, `coeus-cpu`, `coeus-tensor`, `coeus-sparse`, `coeus-ops`, `coeus-autograd`, `coeus-nn`, `coeus-optim` | 0.15.0 |
| `coeus-wgpu`, `coeus-cuda` | 0.11.0 |
| `coeus-rocm`, `coeus-metal`, `coeus-dist`, `coeus-fft` | 0.10.0 |
| `coeus-accelerator` | No same-name crates.io index entry |
| `coeus-python` | 0.10.0 on [PyPI](https://pypi.org/project/coeus-python/0.10.0/) |

The landed [read-only release validation](https://github.com/ryancinsight/Coeus/actions/runs/46893873744) passed the eight-crate plan/compile and API jobs. Its upload job was skipped. [CI](https://github.com/ryancinsight/Coeus/actions/runs/46893771921) passed both physical-units modes and [lockfile validation](https://github.com/ryancinsight/Coeus/actions/runs/46893771623) passed. The [backend parity run](https://github.com/ryancinsight/Coeus/actions/runs/46893770062) passed the standard provider jobs and skipped the CUDA and ROCm required-device jobs. The eight v0.16.0 entries were absent in the index at review time. All eight v0.15.0 archive hashes and VCS receipts match the registry and the recorded release. Historical consumer evidence lives in [ADR 0087](docs/adr/0087-physical-quantity-autodiff.md#release-record).

The individual Rust release workflow's SemVer list omits CUDA. ROCm's historical locked API comparison needs a Linux ROCm environment. Validate both cases before selecting the accelerator cohort. [Release sprint checklist](docs/checklist.md).

<a id="version-history"></a>
## Historical version lines

Mainline manifest changes, changelog headings, remote Git tags and registry records are distinct observations. The current first-parent Cargo history contains every opening from v0.1.0 through v0.16.0. The table preserves recorded patch evidence for earlier lines. The explicit ten-sprint cadence applies from the active line forward. [Changelog](CHANGELOG.md).

| Historical line | Mainline manifest evidence | Additional evidence |
| --- | --- | --- |
| v0.1 | v0.1.0 at `98f88f61` and `9e45bb85` | Initial and later root version markers. |
| v0.2 | v0.2.0, .1, .2 and .3 | Changelog records .0–.3, .5, .10, .11, .17, .18, .20–.22, .25 and .28–.34. |
| v0.3 | v0.3.0 at `46b2bd52` | Changelog v0.3.0. |
| v0.4 | v0.4.0 at `46c66c68` | Changelog v0.4.0. |
| v0.5 | v0.5.0, .1, .3–.6 and .8–.11 | Changelog also records .2. |
| v0.6 | v0.6.0 at `397b3e5c` | Root manifest marker. |
| v0.7 | v0.7.0 at `a801cbe5` | Root manifest marker. |
| v0.8 | v0.8.0 at `2e4ee3d3` | Root manifest marker. |
| v0.9 | v0.9.0 at `093f31f5` | 16 remote package tags. |
| v0.10 | v0.10.0 at `393a464d` | 16 remote package tags; current PyPI distribution baseline. |
| v0.11 | v0.11.0 at `ab2cd24c` | Eight remote package tags; current WGPU/CUDA registry baseline. |
| v0.12 | v0.12.0 at `a9d39aff` | Five remote package tags; Python source still uses 0.12.0. |
| v0.13 | v0.13.0 at `70910302` | Eight remote package tags including the first `coeus-cpu` cohort. |
| v0.14 | v0.14.0 at `4196389a` | Eight remote package tags; Leto 0.52 cohort migration. |
| v0.15 | v0.15.0 at `0f69d4a8` | Eight remote package tags and verified CPU archive receipts. |

The early workspace also set `[workspace.package].version = "1.0.0"` at `19f92ab2`. The current remote has no repo-level `v1.0.0` or `1.0.0` tag. Stable readiness follows the current workspace and accepted release scope. History extraction uses `git log --first-parent -p -- Cargo.toml`, the changelog headings, and `git ls-remote --tags --refs origin`.

<a id="provider-type-identity"></a>
## Provider type identity and release graphs

At `941f58a7`, the [lockfile](Cargo.lock) has one Eunomia 0.12.1 record
and one Hephaestus Core 0.32.0 record. It has separate registry and Git
records for Leto 0.52.0, Hermes SIMD 0.10.0, Mnemosyne Memory 0.10.2,
Moirai Runtime 0.12.0 and Themis Topology 0.11.5. Leto Ops is 0.52.0 from
the registry and 0.52.1 from Git. Direct CPU, Tensor and Hephaestus Core
edges resolve to registry Leto. Apollo FFT's locked Git record resolves to
Git Leto. Cargo source forms part of package identity, so equal version
strings do not establish a shared concrete type.

Verification needs two results. Inspect the locked runtime and development
graphs for the public type-bearing seams, then build fresh registry
consumers for the normalized archives. Preserve the same Eunomia scalar,
Leto array or Hephaestus device handle wherever users exchange those
types. Record expected private transitive splits with evidence. See
[v0.16.1 and v0.18.0](docs/checklist.md).

## Atlas stable qualification

At [Atlas `e9b0cca6`](https://github.com/ryancinsight/atlas/blob/e9b0cca63b8d2a8de92bb7a4e413c389eb1192dc/docs/parity/repositories.json),
Coeus is `not_qualified`, with 30 named capability families, no declared
critical-feature entries and no qualification evidence. The
[mapping snapshot](https://github.com/ryancinsight/atlas/blob/e9b0cca63b8d2a8de92bb7a4e413c389eb1192dc/docs/parity/mappings.json)
has 55 Coeus-owned rows in six families. All 55 are `partial`, and all
55 external results are `unrun`. `TEN-CORE` accounts for 39 rows, including
27 constructor rows. The rest are `TEN-OPS` (11), `AD-REVERSE` (2),
`TEN-RESOURCE` (1), `NN-INIT` (1) and `NN-MODULE` (1). The remaining
24 named families need an explicit mapping and applicability review.
The existing local milestone evidence retains its ADR 0083 scope.

<a id="module-parameter-write-back"></a>
## Module parameter write-back

On baseline `941f58a793ab`, Conv and ConvTranspose inherit the
parameterless no-op `load_parameters`. The named loader checks the
inventory, delegates to the no-op and returns success. Six new CPU cases
fail at the stored-weight assertion after successful reload. The
optimizer holds `3.0` and the module retains `4.0`. The preceding SGD,
initial forward and invalid-inventory checks pass.

Both generic implementations now call the same
[weight and bias loader](crates/coeus-nn/src/conv/parameters.rs). It
validates the positional parameter count and copies the updated
variables into their owned fields. The named loader continues to
validate count and paths before dispatch. The
[regression](crates/coeus-nn/tests/nn_ops/convolution/parameter_reload.rs)
covers 1D, 2D and 3D, optional bias and direct, static and dynamic module
paths.

The one-window oracle uses `y = wx + b` with `x = 2`, `w = 4`,
and a unit output cotangent. SGD at learning rate `1/2` gives
`dw = 2`, `w' = 3`, and, with bias, `db = 1`, `b' = 3/2`
from initial `b = 2`. Hence the next output is `15/2` with bias
or `6` without bias. All values are exactly representable in binary64.

Rust 1.97.0 on Apple Silicon macOS runs the targeted selector with
`timeout 60s cargo nextest run --offline --locked -p coeus-nn --test nn_ops
-E 'test(convolution::parameter_reload::)' --no-tests=fail --no-fail-fast`.
It reports six failures on the unchanged production baseline and six
passes after the fix. The bounded unfiltered `-p coeus-nn` run reports
328 passes and zero skips. The six cases verify the stored parameters,
both exact next-output values and rejection of invalid names/counts
with unchanged storage and forward output. All-target NN Clippy passes
with warnings denied. NN doctests report eight passes and two existing
ignored examples. Workspace formatting, the lockfile guard in both
feature modes, and Atlas board schema checks pass.

The remaining trainable-module and binding matrix stays in
[the backlog](backlog.md#coeus-nn-parameter-reload). Release acceptance
still needs evidence on the exact landed candidate.

<a id="cohort-write-back-verification"></a>
## CPU cohort qualification after the reload correction

[PR #711](https://github.com/ryancinsight/Coeus/pull/711) carries the
correction. The exact PR head is `4905288eaca9f722cfbdcd5682c92bb49d2dc740`.
All 328 local NN tests pass from that checkout. The
[PR-head cohort run](https://github.com/ryancinsight/Coeus/actions/runs/46934493619)
passes the eight-package plan and compile job and the release API check
against the existing v0.15.0 baselines. The publish job is skipped.

After GitHub Actions recovered, all five required checks passed on
the PR head. [PR CI](https://github.com/ryancinsight/Coeus/actions/runs/47021621290)
passed all six native shards across both physical-units modes. The
[PR lockfile check](https://github.com/ryancinsight/Coeus/actions/runs/47021621805)
also passed. The PR merged at
[`cc9b1be73527c5c4982356feaf73c17258fa785a`](https://github.com/ryancinsight/Coeus/commit/cc9b1be73527c5c4982356feaf73c17258fa785a).
The merge commit's tree (`git rev-parse cc9b1be^{tree}`) matches the
tested PR tree.

The [landed-commit CPU cohort run](https://github.com/ryancinsight/Coeus/actions/runs/47026743770)
passed on the exact merge SHA. Dispatch used `main`,
`package=coeus-cpu-cohort` and `version=0.16.0`.

| Gate | Result |
| --- | --- |
| [Package plan and compile](https://github.com/ryancinsight/Coeus/actions/runs/47026743770/job/143986713502) | Passed for all eight v0.16.0 packages: core, tensor, CPU, autograd, ops, sparse, NN and optim. |
| [Release API](https://github.com/ryancinsight/Coeus/actions/runs/47026743770/job/143987886307) | Passed across the same eight packages. The log records a checksum-verified registry archive for each v0.15.0 baseline. |
| [Publish](https://github.com/ryancinsight/Coeus/actions/runs/47026743770/job/143986715342) | Skipped by the read-only route. The crates.io index still has zero v0.16.0 entries for this cohort. |
| [Landed lockfile](https://github.com/ryancinsight/Coeus/actions/runs/47026729415) | Passed on the same merge SHA. |

At evidence capture, the ordinary landed
[CI](https://github.com/ryancinsight/Coeus/actions/runs/47026729452)
and [backend parity](https://github.com/ryancinsight/Coeus/actions/runs/47026729245)
runs were still queued. Qualification applies to `cc9b1be7`; the
subsequent Atlas handoff documentation merge preserves the Rust source
and lockfile. Registry receipts and fresh-consumer checks remain the
publication exit.

## Execution and format boundaries

- The [autodiff crate exports](crates/coeus-autograd/src/lib.rs) and
  [caching contract](docs/autodiff_caching.md) expose a reverse tape and
  exact-live-root topology reuse. A rebuilt graph can reuse metadata.
  The [fused expressions](crates/coeus-ops/src/fuse/mod.rs) supply an
  explicit expression DAG. Forward AD, higher-order transforms and
  general trace/compile/export each require their own source and
  acceptance evidence.
- [Dist](crates/coeus-dist/README.md) exports host-driven thread-local
  and TCP collectives. Its tests exercise loopback, mismatched collectives
  and peer loss. Sharding and device transports require separate scope
  and provider evidence.
- The [FFT wrapper](crates/coeus-fft/src/fft.rs) accepts one-dimensional
  f32/f64 signals, materializes contiguous input for a host transfer,
  calls Apollo, then constructs the returned tensor on the backend.
  Native device-resident FFT claims need a distinct implemented and tested
  route.
- The [checkpoint tests](crates/coeus-tensor/tests/tensor_ops/checkpoint/checkpoint_tests.rs)
  cover deterministic bytes, aligned borrowing, limits, truncation and
  scalar mismatches on the current serializer. Historical archive
  compatibility still needs versioned bytes and fresh-reader evidence.
- The [CI configuration](.github/workflows/ci.yml) uses Rust 1.97 and
  excludes WGPU and Python from native workspace test shards. Record the
  Rust 1.95 compatibility run, WGPU backend lane, native Python/linkage
  lane and installed wheel lane separately. The checkout contains 1,146
  Rust files under `crates/`; the 645-line
  [ConvOps trait](crates/coeus-ops/src/backend_ops/traits/conv.rs) is the
  sole file over 500 lines in that scan. Its public request-structure
  migration remains a separately reviewed change.

Historical and open risks below retain their own re-open conditions. The [backlog](backlog.md) owns planned work.

<a id="reshape-reference-slice"></a>
## Reshape reference slice

The Rust [tensor view](crates/coeus-tensor/src/views.rs) requires contiguous
input. The [tracked reshape](crates/coeus-autograd/src/ops/shape/transform/reshape.rs)
materializes noncontiguous input and is called by the
[Python binding](crates/coeus-python/src/ops/shape.rs), which accepts unsigned
shape dimensions. PyTorch supports a copy when it cannot form a view and
accepts one inferred dimension written as `-1`. These are source observations.
Runtime and error-domain comparison remains open.
[PyTorch reshape contract](https://docs.pytorch.org/docs/2.14/generated/torch.reshape.html).

## Physical derivative qualification

Raw Coeus computes numerical derivatives in the coordinates supplied to its
graph. Its default finite-difference step is also coordinate dependent.
A 2 L reciprocal pressure model returns the analytical derivative and
requires model-based normalization for the default numerical check. See
the [physical autodiff decision](docs/adr/0087-physical-quantity-autodiff.md)
for the reference and typed boundary. The opt-in adapter ships in
0.15.0 and passes fresh Rust 1.95 consumer checks in both feature modes.
Re-open trigger: a change to the default step policy or a requirement for
physical-coordinate step selection.

## CUDA context creation failure remains unclassified

Consumer run `87532469-ce04-4b9a-8225-f53e7ea000a2` fails in `cuCtxCreate_v2`
with status 999 after releasing a successful temporary device. The isolated
reproduction passes, so no fix is confirmed; driver health inspection found
no matching Windows driver event.
Re-open trigger: a captured driver fault or a reproducible failing lifecycle.

<a id="index-select-adjoint-allocation"></a>
## Indexed-selection adjoint allocation

In baseline `362f3bd2`, the CPU backward path allocates a coordinate
vector per output element, three shape/stride vectors and a full-size
host increment. It then copies the increment into a backend tensor.
The revised [adjoint kernel](crates/coeus-autograd/src/ops/shape/select/index_select/adjoint.rs)
writes into one zeroed backend tensor before acquiring the input gradient
write guard.

Flatten the logical input to `[P, D, S]`, where `P` and `S` are the
products of the extents before and after the selected axis and `D` is
its length. For prefix `p`, index `i` and suffix `s`, the source offset
is `(p*D+i)*S+s`. The derivative routes each output suffix to the source
suffix given by its selected index. For any destination, the loop adds
seed values in selection order into zero, then applies the completed
sum to the existing gradient. This preserves floating-point grouping
and the empty-selection increment. Coordinate traversal allocates no
scratch and performs one index conversion per nonempty suffix.

The [regression](crates/coeus-autograd/tests/index_select_adjoint.rs)
executes the real SequentialBackend adjoint 24 times per fixture after
warm-up. Both fixtures use an input of shape `[4, 3, 64]` in binary64.
The counter records Rust system allocator requests on the calling
thread. Backend-native allocator accounting and peak memory are outside
that count.

| Selection length | Baseline calls | Revised calls | Baseline requested bytes | Revised requested bytes |
| --- | ---: | ---: | ---: | ---: |
| 4 | 24,720 | 24 | 740,544 | 960 |
| 64 | 393,360 | 24 | 9,587,904 | 960 |

The extra baseline calls equal `24 * 4 * (64 - 4) * 64 = 368,640`.
Value checks cover the tracked forward and backward path, a strided
seed, empty selection and empty suffix, and a cancellation case with an
existing nonzero gradient.

On Apple Silicon macOS with Rust 1.97.0 and the workspace test profile,
11 alternating executable pairs timed the same 24 measured calls after
one adjoint warm-up per shape. The timings include allocator instrumentation
and characterize this local fixture. The median elapsed time for 64
selections changes from 13.052 ms to 0.622 ms. The observed ranges are
8.725–19.759 ms and 0.254–0.733 ms, respectively. For four selections
the medians are 1.660 ms and 0.079 ms.

The focused `index_select_adjoint` target reports one expected allocation
failure and three value passes on the unchanged baseline, then four
passes on the revised source. Bounded locked Nextest runs pass 383
tests by default and 391 with `physical-units`. Both leave the eight
existing ignored cache benchmarks unrun. All-target autograd Clippy
with `physical-units`, 23 doctests, workspace formatting and the lockfile
guard pass. Use separate Cargo target directories for the baseline and
candidate. A baseline archive build reused the candidate test executable
path in a shared target. Four focused tests pass in each feature mode
after rebuilding the committed source in its own clean target.

The follow-on [CPU shape qualification](#cpu-shape-coordinate-allocations) covers broadcast, flip, masked fill, nonzero, roll, sort and triangular masks.

<a id="cpu-shape-coordinate-allocations"></a>
## CPU shape coordinate allocation and triangular offset qualification

**v0.17.4 [patch].** Baseline `465973e9ba2611b484f7a5e98265230d4bf56285`.
The unchanged shape kernels fail eight allocation budgets and panic on a
large positive triangular offset. The revised kernels pass all eleven focused
tests. Lower and upper masks specialize one generic implementation and
compare columns to a checked mathematical `row + k`. If that sum lies
below zero or above `usize::MAX`, every valid column lies on the same side.

The checked kernels share one private row-major coordinate decoder. For each nonempty shape, Euclidean division by the final axis extent produces its coordinate and a flat index in the preceding axes. Repeating the step recovers the original logical index. The buffer fits inline through rank four and grows once with rank above four. Indexing still goes through the tensor layout, which applies physical strides and view offsets. Roll normalizes each shift before traversal. Sort decodes once per slice and reuses one values-and-indices vector while keeping the stable comparator. Broadcast uses a row-major carry over outer axes and copies each inner run directly from the source. An expanded singleton contributes zero to the physical offset. Other coordinates advance by the source stride. Copying contiguous runs and repeating zero-stride values avoids decoding each output position independently.

The [allocation regressions](crates/coeus-ops/tests/alloc_budget/shape.rs)
exercise the real SequentialBackend with strided binary64 tensors at 48
and 1,536 logical positions. Counts subtract same-shape result
construction after warm-up. They include Rust system allocator calls for
output staging and temporary storage. Nonzero keeps two result rows at
both sizes. Sort keeps its axis length at three.

| Kernel | Baseline calls at 48 / 1,536 | Revised calls at 48 / 1,536 |
| --- | ---: | ---: |
| Broadcast | 98 / 3,074 | 1 / 1 |
| Flip, roll, lower and upper triangular masks, masked fill (each) | 50 / 1,538 | 1 / 1 |
| Nonzero | 51 / 1,539 | 2 / 2 |
| Stable sort | 68 / 2,052 | 3 / 3 |

The exact-value checks include repeated roll axes at both signed limits,
masked replacement, a sliced broadcast with a nonzero view offset,
nonzero coordinates in row-major order, and preserved tie order in sort
values and indices. Boundary fixtures cover an empty extent, a scalar,
ranks five and six, and both signed limits for triangular masks. These budgets
cover Rust heap allocation requests on the measuring thread. Peak
memory, native allocator internals, and the standard-library stable
sort's workspace for longer axes are outside the measured fixture.

On Apple Silicon macOS with Rust 1.97.0 and locked release builds in separate
target directories, 11 alternating baseline and candidate process pairs
measure 120 calls per operation after eight warm-ups. Each call produces and
drops a result for a 12,288-position binary64 fixture with the same axis and
stride patterns as the allocation tests. The medians are local observations.
The first shared-decoder approach to broadcast took 156.98 µs against a
23.31 µs baseline. The final strided-copy implementation takes 16.66 µs.

| Kernel | Baseline µs per call | Revised µs per call |
| --- | ---: | ---: |
| Broadcast | 23.34 | 16.66 |
| Flip | 200.53 | 177.51 |
| Roll | 256.05 | 170.58 |
| Lower triangular mask | 232.22 | 129.94 |
| Upper triangular mask | 217.48 | 130.19 |
| Nonzero | 164.75 | 130.02 |
| Stable sort | 294.18 | 79.17 |
| Masked fill | 219.80 | 133.87 |

Locked, offline Nextest runs the eight Rust CPU crates on the revised
source and passes 1,211 tests in 2.030 s under a 60-second run limit.
Eight existing ignored tests remain skipped. The separate autograd
Nextest run with `physical-units` passes 391 tests and skips the same
eight. The compilation uses
`CARGO_PROFILE_TEST_OPT_LEVEL=0` and `CARGO_PROFILE_TEST_DEBUG=0`
after stopping the superseded optimized build while iterating on broadcast.
The unoptimized macOS `ops` test binary exceeds the linker's compact
unwind table range. The linker reports this warning and the binary runs
successfully. The standard test profile passes all 16 allocation tests.
Strict all-target `coeus-ops` Clippy, 24 doctests, workspace formatting,
board ID lint and locked dependency validation pass. There is no
GPU, wheel, fresh-consumer or publication qualification in this slice.

Next, complete the indexed-update reference cases in the v0.17.4
checklist, including duplicate and out-of-bounds behavior. v0.17.5 then
qualifies sparse layouts, products and gradients.


<a id="cpu-indexed-layout"></a>
## CPU indexed-update traversal and validation

**v0.17.4 [patch].** Baseline `f7378912639d7775a988b758ae93c5aa8a8a77ab`
fails four of the new regressions. Scatter accepts a too-large coordinate
when updates are all zero, can alias the next row when a non-selected
extent exceeds the destination, and drops an IEEE signed-zero update.
Index-select skips coordinate validation when a non-selected extent is
empty. All failures reproduce through the public CPU operations.

A const-generic row-major iterator carries the physical offsets of the
participating layouts in lockstep. A coordinate contributes its stride
times its value. Rollover subtracts the old contribution before carrying
to the preceding axis. Gather and scatter suppress the selected axis
contribution until the index supplies it. Index-select copies complete
contiguous suffixes when possible. Strided operands read directly from
their storage. Scatter-add allocates one output and applies updates in
logical source order. Its zero-update shortcut shares storage only if
every index is valid and every addition preserves the exact destination
bits.

The [public-kernel regressions](crates/coeus-ops/tests/indexed_layout.rs)
verify transposed and offset views, zero-stride indices, and duplicate
updates. They check both sides of the gather/scatter-add inner-product
identity against 61. A separate binary64 case distinguishes row-major
accumulation from reordering at the first midpoint above two to the
power 53. The [tracked gather test](crates/coeus-autograd/tests/gather_adjoint.rs)
checks the same values and gradient through the tape with a strided
backward seed.

On Apple Silicon macOS with Rust 1.97.0 and separate locked release
builds, nine alternating process pairs measure 64 calls per operation
after six warm-ups. The input shape is `[64, 64, 32]`; the indexed
update shape is `[64, 8, 32]`. All three kernels remove whole-input
materialization on strided views. Scatter also reads its index and update
views directly and writes to one initialized backend result. These
properties count eliminated copies. The benchmark measures elapsed time
and does not measure peak memory.

| Kernel and layout | Baseline µs per call | Revised µs per call |
| --- | ---: | ---: |
| Gather contiguous | 42.24 | 13.89 |
| Index-select contiguous | 33.37 | 4.92 |
| Scatter-add contiguous | 62.65 | 51.99 |
| Gather strided | 284.05 | 43.72 |
| Index-select strided | 252.89 | 42.57 |
| Scatter-add strided | 334.69 | 308.49 |

The first offset-only gather regressed on contiguous inputs. The final
kernel traverses those inputs in suffix-sized runs and keeps the shared
offset iterator for strided views.

Locked, offline Nextest passes 1,219 tests across the eight CPU crates
and skips eight existing ignored tests. The unoptimized test build
retains the macOS compact-unwind linker warning for the monolithic ops
test binary. Strict all-target ops Clippy and the tracked gather test
Clippy pass. The standard test profile covers the allocation budgets.

The documented external contract was compared against [PyTorch gather](https://docs.pytorch.org/docs/2.15/generated/torch.gather.html),
[scatter-add](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.scatter_add_.html),
and [index-select](https://docs.pytorch.org/docs/2.15/generated/torch.index_select.html).
Coeus requires equal non-axis extents for gather, equal index/source
shapes for scatter-add, and represents indices in the value scalar
type. Typed index tensors and external runtime differentials remain part
of reference qualification. The existing Coeus scalar-to-index cast is
retained in this patch.

[PR #713](https://github.com/ryancinsight/Coeus/pull/713) passes all five
required checks and lands on `3053552ca48eee820a9589a7d734645ad764107f`.
A clean detached checkout of that revision passes 1,219 locked CPU
Nextest tests in 2.068 s under the 60-second run limit, with eight
existing ignored tests skipped. The unoptimized Apple Silicon test
build retains the compact-unwind linker warning. This run qualifies
the landed source and leaves registry releases separate.

<a id="pytorch-indexed-views"></a>
## PyTorch CPU differential for indexed views

**v0.17.4 [patch].** A wheel built from
`75a2509a75ee3f312f315a46cd4eb18c093cd50b` with Maturin 1.12.6 runs on
CPython 3.13.13, macOS arm64, with the PyTorch 2.14.1 CPU reference.
Seven existing selected cases and six new
[indexed-view cases](crates/coeus-python/tests/pytorch_parity/test_indexed_views.py)
pass. The new cases compare exact binary64 values and leaf gradients on
transposed inputs with duplicate indices, plus upper-bound rejection
through the Python bindings. PyTorch receives signed integer indices.
Coeus receives binary64 indices through its current scalar-cast contract.
PyTorch returns an indexing exception on the upper bound, while Coeus
transports the range assertion as a PyO3 `PanicException`.

The existing Coeus scalar cast maps a negative index to zero. A `-1`
probe demonstrates the difference for gather, index-select and scatter-add.
PyTorch rejects all three. Qualification of the other external runtimes
and any approved change to the index contract remain open.

<a id="cpu-csr-conversion"></a>
## CPU dense-to-CSR allocation and duplicate densification

**v0.17.5 [patch].** On the indexed-update baseline, converting CSR
duplicates to dense kept only the last value at each column. The
[regression](crates/coeus-ops/tests/sparse_csr.rs) sorts an unsorted COO
fixture into CSR. Stable ordering keeps repeated coordinates in input
order. Both dense formats now reduce from zero in that order. The case
`[2^53, 1, -2^53]` at a single column distinguishes the required binary64
left fold from reordering or last-write-wins. Another row checks exact
agreement with the sparse matrix–vector product.

Dense-to-CSR validates the incoming layout, counts nonzeros per row, and
uses prefix sums to allocate the output columns and values exactly once.
A second pass emits rows in logical order, with increasing column
coordinates. A zero-size prefix interval needs no second scan. Strided
views read their original storage. Each output interval has the length
counted by the same predicate over the same immutable source row, so the
three output buffers suffice. The tests check sliced transposes, broadcast
and empty axes, typed out-of-range columns and allocation count. The allocation
regression reports 18 Rust allocator calls against a three-call result
control on the unchanged baseline. The revised source matches the
result-only control at both sizes.

Nine alternating baseline and candidate processes measure 48 conversions
per fixture after six warm-ups on Apple Silicon macOS, Rust 1.97.0, and
separate locked release builds. Each input has shape `[256, 512]`; every
fourth or sixty-fourth physical element contributes one value. The
allocator records requests through Rust's system allocator. This
measurement excludes backend-native bytes and peak memory.

| Layout and nonzero fraction | Baseline µs | Revised µs | Baseline Rust bytes | Revised Rust bytes |
| --- | ---: | ---: | ---: | ---: |
| Contiguous, 1/4 | 627.97 | 56.11 | 3,145,864 | 120 |
| Transposed, 1/4 | 716.29 | 111.74 | 5,243,056 | 120 |
| Contiguous, 1/64 | 435.24 | 46.70 | 196,744 | 120 |
| Transposed, 1/64 | 552.49 | 79.38 | 2,293,936 | 120 |

Locked Nextest passes 1,224 tests across the eight CPU crates and leaves
eight existing ignored tests unrun. The unoptimized macOS ops test
binary retains its compact-unwind linker warning. Strict all-target
operations Clippy and 24 doctests pass. The follow-on [sparse product and gradient qualification](#cpu-sparse-products)
closes the CPU product paths.

<a id="cpu-sparse-products"></a>
## Sparse matrix products and gradients on CPU

**v0.17.5 [patch].** The unchanged baseline `9be8795e` returns a
values gradient on an incompatible RHS row count. The
[negative fixture](crates/coeus-ops/tests/sparse_products.rs)
uses only column zero, so reproducing the missing validation never
reads outside the supplied buffer. The revised kernel returns a typed
shape error before any indexed read. The unchanged matrix product also
rejects offset-transposed dense operands. The revised forward and both
adjoints use the validated dense strides.

The product and dense adjoint reuse one CSR row walker and one
scalar-generic multiply-add routine. They start with initialized result
storage and update one disjoint output span at a time. For the product,
each element starts at zero and visits its CSR entries in stored order.
For the dense adjoint, each column tile visits CSR rows and stored
entries in the original order. Tile ownership prevents cross-task
writes and the addition order within a lane is independent of tile
width. The kernel preserves the existing zero-cotangent shortcut
and uses separate multiplication and addition in the declared scalar.

The new tests cover duplicate coordinates, an empty CSR row, a
zero-width matrix, and a short final output tile. A wide Moirai case
checks every output of 4,097 column tiles. The
[tracked COO and CSR case](crates/coeus-autograd/tests/sparse_product_adjoint.rs)
compares forward output, gradients in stored-value order, and the dense
adjoint for a transposed operand and seed.

The [allocation budget](crates/coeus-ops/tests/alloc_budget/sparse.rs)
uses a three-row CSR with 1,025 contracting columns and a 257-column RHS.
The baseline makes four Rust allocator requests for the product and
258 for the dense adjoint. Both revised paths make one request, matching
their separate result-only controls.

Nine alternating locked release executable pairs on Apple Silicon macOS
and Rust 1.97.0 measure 80 calls per path after eight warm-ups. The CSR
has 64 rows with 12 stored entries each. Contracting width is 127 for
32 output columns and 1,031 for the wider cases.

| CPU operation and output columns | Baseline µs | Revised µs |
| --- | ---: | ---: |
| Product, 32 | 58.87 | 4.00 |
| Product, 384 | 180.00 | 47.06 |
| Product, 1,024 | 480.56 | 125.87 |
| Dense adjoint, 32 | 27.40 | 9.77 |
| Dense adjoint, 384 | 948.34 | 126.13 |
| Dense adjoint, 1,024 | 4,340.90 | 361.70 |

Locked Nextest passes 1,230 tests in the eight CPU crates and leaves
eight existing ignored tests unrun. All 18 allocation tests, the four
focused sparse product tests, and strict operations and tracked-adjoint
Clippy pass. The unoptimized macOS test build still reports its
compact-unwind warning. [PR #714](https://github.com/ryancinsight/Coeus/pull/714)
lands at `f4e5cbca39143695ca81182b796e24fa1f87f9ef` after all five
required checks pass. The main-branch CI, lockfile and backend-parity
runs pass on that merge commit. External indexing coverage stays open.

<a id="dense-cpu-layout-kernels"></a>
## Dense CPU matrix layouts, reductions and scans

**v0.17.6 [patch].** Baseline `f4e5cbca39143695ca81182b796e24fa1f87f9ef`.
The baseline reads batched transposes using fabricated contiguous strides
and requests a nonexistent batch for an empty operand. Both reproduce
through public matmul. The fixture checks rectangular arithmetic through
both the returning and accumulating APIs. A permuted batch fixture
also distinguishes logical order from storage order.

Both paths share one layout plan. A flat batch step is valid when each
active batch-axis stride is the step multiplied by the product of the
inner batch extents. The affine path supplies one batched layout to the
backend. Other layouts share the indexed operations' offset iterator and
dispatch one rank-two view per logical batch. Each view keeps its original
matrix strides. Accumulation validates the entire writable layout before
dispatch, since per-matrix checks alone cannot detect aliasing across
batches. Matrix arithmetic remains in the existing provider kernels.

The full suite catches different rounding when tracked matmul switches
from materialized to direct strided arithmetic. The final path keeps the
established contiguous accumulation order and the unchanged bitwise
regression. The CPU adapter consumes Leto's owned output vector and
reuses its tiled transpose copy for packed batches of transposed
matrices. The shared RHS adjoint compacts a strided input when its batch
and row axes cannot be folded into one view. Shape and stride metadata
fit inline through rank four. Rank-three transpose drops from three
Rust allocations to zero, and materializing a sliced transposed batch
requires one logical vector.

The [CPU cases](crates/coeus-ops/tests/dense_cpu.rs) verify Sequential
and Moirai against exact expected values for rectangular and batched
matrix multiplication, keep-dim sum and mean, and forward and reverse
sum and product scans. They cover nonzero offsets, zero contraction,
zero-length reductions and scans, repeated writes, and rank six versus
rank seven. The [tracked case](crates/coeus-autograd/tests/dense_strided_matmul.rs)
checks value gradients for equal batches and a shared RHS on both
backends. The binary64 fixture `[2^53, 1, -2^53]` gives an exact
bitwise check for the ordered prefix scan. The first addition rounds to
the even endpoint and the final subtraction is exact, yielding zero.
For the contiguous reduction, Leto delegates to Hermes SIMD. Apple
Silicon returns zero while Linux CI on the original candidate returns
one by canceling the large pair first. Across the three possible first
pairs, the only results are zero and one. The reduction checks that
discrete set, which bounds absolute error against the mathematical sum
by one.

Eleven alternating locked release executable pairs on Apple Silicon
with Rust 1.97.0 measure 24 tracked products per fixture after six
warm-ups. The shapes are `[48, 16, 24] × [48, 24, 20]`, with the RHS
presented as a transpose or its contiguous equivalent. Layout timing
uses 1,000 view constructions per sample. Bytes are requested through
Rust's system allocator and exclude backend-native storage and peak
memory.

| CPU backend and case | Baseline µs | Revised µs | Baseline Rust bytes | Revised Rust bytes |
| --- | ---: | ---: | ---: | ---: |
| Sequential transpose | 0.047 | 0.032 | 80 | 0 |
| Moirai transpose | 0.045 | 0.032 | 80 | 0 |
| Sequential strided product | 98.547 | 82.523 | 368,936 | 184,576 |
| Moirai strided product | 97.448 | 82.050 | 368,936 | 184,576 |
| Sequential contiguous product | 67.913 | 67.575 | 256 | 216 |
| Moirai contiguous product | 68.483 | 68.446 | 256 | 216 |

The two allocation regressions fail on the baseline with three
metadata allocations and two materialization allocations. The revised
controls require zero and one respectively. Locked Nextest passes
1,237 tests across the eight CPU crates and 394 autograd tests with
`physical-units`, with eight existing ignored tests skipped in each
run. The 20 allocation tests and 44 doctests pass. Strict CPU, tensor and
operations Clippy and targeted autograd Clippy pass. The unoptimized
Apple Silicon test executable retains its compact-unwind linker warning.
The next development sprint is v0.17.7 host collectives.

### Host collective staging

**v0.17.7 [patch].** Compared with `d2340962224822cea60d185ba2aab04482fcadbe`.
Local and TCP reductions share one generic elementwise fold over the
original scalar and operation tag. A rank's contribution advances each
accumulator by one step in that transport's existing order. Local
reductions keep ascending rank order even when a different rank receives
the output. TCP keeps the root as its seed.

The local coordinator folds into the uniquely owned rank-zero staging
vector. In all-reduce it publishes shared references to that vector.
Each rank takes its reference before the final barrier, so a subsequent
scatter can safely replace all slots. Backend copies occur after the
staging lock is released. For rooted reduction a second barrier
suffices because only the root owns the completed buffer. TCP all-gather
uses the same host slice for the local output row and the bytes sent to
peers.

Two allocation regressions fail on the baseline and pass on the revised
code. With three ranks and a width of 4,093, local all-reduce and rooted
reduce each allocate exactly one payload-sized vector per rank. The
baseline also stages a three-rank snapshot, creates an accumulator and,
for all-reduce, clones the result once per rank. Loopback TCP all-gather
with a sliced `[509, 4]` input drops from two logical materializations
to one per rank. The same change avoids one full-storage transfer buffer.
The counters track matching Rust allocation sizes on the calling thread.

On Apple Silicon with locked release builds and Rust 1.97.0, 15
alternating process pairs use eight warm-ups per fixture. Reported time
is the slowest rank's elapsed time per call, then the median across
pairs. The first nine-pair run varied substantially under host load.
The repeated samples show similar latency with less staging.

| Workload | Calls per process | Baseline µs | Revised µs | Median paired ratio |
| --- | ---: | ---: | ---: | ---: |
| Three-rank local all-reduce, 16 elements | 256 | 18.131 | 17.880 | 0.982 |
| Three-rank local all-reduce, 131,072 elements | 96 | 113.057 | 112.827 | 1.001 |
| Two-rank TCP all-gather, 65,536 strided elements per rank | 64 | 952.352 | 953.552 | 1.001 |

The [host integration cases](crates/coeus-dist/tests/distributed/host_staging.rs)
check unequal binary64 input against the rank-ordered sum, a following
scatter with a different scalar and root, an empty round, and unchanged
nonroot inputs. Divergent roots and broadcast versus barrier return a
typed receive timeout or peer close and poison the mesh. The
[peer-loss tests](crates/coeus-dist/tests/distributed/tcp/errors/peer_loss.rs)
check both surviving ranks. With a 60-second execution limit,
`cargo nextest run --locked -p coeus-dist` passes 94 tests, including 79
`dist_ops` cases. The same 94 tests pass with
`coeus-autograd/physical-units` enabled. The nine-crate CPU run passes
1,331 tests with eight existing ignored tests skipped. Eleven doctests
and strict all-target Clippy pass. A patch-mode SemVer comparison with
the baseline runs 223 applicable checks without regressions. The new
host cases use the existing Nextest TCP serialization group.

The TCP handshake identifies element counts. A real two-rank baseline
probe with root gather and peer reduce on equal counts returns success
on both ranks because their message sequences coincide. The backlog
tracks versioned collective identity and local participant failure
semantics for design review. Thread-local collectives require all
participants to agree on the call and remain active.

A clean crates.io consumer requiring `coeus-dist = "=0.16.0"` cannot
resolve that version. Cargo lists 0.10.0 and 0.9.0. This is a development
qualification on the workspace graph. Protected integration passes on
landed `1cc1d73df531241d786e6b40836140134b29726d`. All six native test
shards, including both physical-units modes, and the aggregate check pass.
[Landed host collective CI](https://github.com/ryancinsight/Coeus/actions/runs/47291361153).

### Apollo FFT host staging

**v0.17.8 [patch].** Baseline `4603ac3100ab36aabd6acb26dc3cb646930c51bf`
includes the v0.17.7 candidate and the provider lock refresh. Both
1-D directions now share a monomorphized wrapper that uses the tensor's
host view. Dense and offset-contiguous CPU inputs borrow their logical
span. A strided CPU input compacts directly to one host vector. The
output still uses the original backend and shape. Device-backed inputs
read through the backend. No native GPU transfer was exercised here.

The baseline Apollo real split reconstructs the spectrum from its lower
bins at even lengths. For a general complex spectrum that changes the
real inverse, which also consumes the upper bins. The baseline returns
four zeros for a length-four spectrum with the single upper bin
`X[3] = 2 + 3i`. The correct real inverse is
`[1/2, 3/4, -1/2, -3/4]`. The real adjoint of the unnormalized DFT
is the real part of the inverse sum with no division by the length.
Thus its pullback for the same cotangent is `[2, 3, -2, -3]`.

The scalar-generic inverse retains Apollo's split when each conjugate
pair agrees. DC and Nyquist imaginary components contribute only to the
imaginary time-domain result. A disagreeing pair takes Apollo's cached
full inverse plan. The two Coeus scalar implementations call the same
generic routine with native precision. The [integration tests](crates/coeus-fft/tests/apollo_contract.rs)
verify the exact inverse and pullback in both precisions on Sequential
and Moirai. Lengths 5, 6 and 8 check direct DFT values, normalization,
and Parseval energy and gradients. Strided and offset inputs use distinct
physical padding. Rank-two calls reject at the wrapper.

With a warmed provider, `N = 254` binary64 forward allocation requests
of exactly one input payload fall from `[1, 2, 2]` to `[0, 0, 1]` for
dense, offset and strided Sequential inputs. This counts requests on the
calling thread and compares with the provider plus output construction.
It excludes native allocation pools and peak memory. The upper-bin and
allocation regressions both fail on the baseline and pass on the
candidate.

Thirteen alternating release-process pairs on Apple Silicon measure
1,024 calls after 32 warm-ups per fixture. The length is 4,096 and the
inverse consumes the forward transform's conjugate-symmetric spectrum.
The ratios are medians of paired times.

| CPU case | Baseline µs | Revised µs | Median paired ratio |
| --- | ---: | ---: | ---: |
| Sequential dense forward | 13.020 | 13.098 | 1.006 |
| Sequential strided forward | 17.075 | 17.322 | 1.009 |
| Sequential inverse | 13.041 | 12.559 | 0.952 |
| Moirai dense forward | 13.034 | 13.064 | 0.997 |
| Moirai strided forward | 17.108 | 17.261 | 1.009 |
| Moirai inverse | 13.212 | 12.552 | 0.982 |

Locked Nextest passes 11 FFT tests and strict all-target Clippy passes.
Rustdoc runs successfully with zero examples. A clean crates.io
consumer requiring `coeus-fft = "=0.16.0"` cannot resolve that version.
Cargo lists 0.10.0 and 0.9.0. Protected integration passes on landed
`a430e60543796d2ebeab8cb3d487f43dbaa850d3`. All six native test shards
and the aggregate check pass.
[Landed Apollo CI](https://github.com/ryancinsight/Coeus/actions/runs/47293062032).

### Tensor, Dist and FFT line exit

**v0.17.9 [patch].** Baseline `5f193f95d562953733fc2bce080b306d6fc06b08`
includes the qualified v0.17.7 and v0.17.8 commits, the expanded spectral
API, and the provider lock refresh. Tensor now owns one generic host-read
path for collectives, spectral operations and tensor consumers. FFT reads
borrow when possible and retain ownership for mutable transform scratch.
The CPU path keeps Leto's const-rank materializer for ranks one through
six and uses checked stride traversal for other ranks. A full contiguous
device readback reuses its transfer buffer. Native device transfers are
outside this CPU measurement.

For a nonempty view with nonnegative strides the last logical coordinate
maximizes the physical address. The dynamic traversal checks this span
before reading and maintains
`offset = base + sum(coordinate[axis] * stride[axis])` with each carry.
An empty view touches no addresses even if its metadata offset exceeds
the allocation. Nonempty contiguous reads check the end of the span and
borrow the corresponding slice.

The four new or extended regressions fail on the baseline and pass with
the shared implementation. The tensor cases cover scalar reads, a
strided rank-seven view, an empty slice with an offset past the backing
allocation, and typed rejection of an invalid nonempty view. The
distributed suite carries forward thread-local and Moirai loopback TCP
transport contracts. In the two-rank TCP all-gather allocation witness with
`[509, 4]` backing, the owned logical payload stays at one request per
rank and the 8,144-byte physical copy falls from one to zero. In the
`[2, 127]` binary64 forward FFT, one 2,032-byte input-stage request is
eliminated. Both allocation checks also assert computed values. These
counts report Rust requests of the selected size on the calling thread.

Thirteen alternating Apple Silicon release-process pairs measure 512
`[2, 127]` forward transforms and 256 `[64, 128]` transforms per process
after 32 warm-ups. The Sequential median times change from 2.650 to
2.547 µs and from 76.913 to 73.332 µs, respectively. Median paired
candidate-to-baseline ratios are 0.958 and 0.951. The timed programs
check the DC bin and the output shape.

The local combined Tensor, Dist and FFT suite passes 234 tests. Strict
all-target Clippy passes for CPU, Tensor, Dist and FFT.

#### Source mapping and release disposition

[Atlas main at `f6b7d700`](https://github.com/ryancinsight/atlas/blob/f6b7d7009dd505b8f77ec0c3927276a3482a62af/docs/parity/mappings.json)
still records 55 Coeus-owned mappings and an external status of unrun
for all 55. TEN-CORE contains 39 rows, including 27 constructor rows
across JAX, PyTorch and TensorFlow. TEN-OPS has 11 rows. TEN-SPARSE is a
named capability and has no mapping rows in that revision. ADR 0088
remains proposed. These native witnesses retain their local scope.

| Family | Local evidence and named follow-up |
| --- | --- |
| Construction | Tensor constructor differentials cover identity, arange, from-function order and linspace against Leto. The native contract suite checks endpoints, scalar shapes and empty values. Complete the remaining source-mapped constructor variants under the TEN-CORE review. |
| Layout | Tensor view, broadcast, aliasing and host-read tests cover contiguous, offset and strided inputs. The prior reshape slice records the signed Python inference gap. Retain the framework-specific reshape and view rules in the TEN-CORE review. |
| Dtype | The core scalar and ops elementwise suites cover native dtypes and admitted conversions. Framework-specific promotion, cast and rejection combinations remain part of TEN-CORE. |
| Indexing and sparse | The indexed layout, scatter adjoint and sparse conversion/product witnesses retain offsets, duplicates and typed rejections. The existing PyTorch slice covers selected CPU variants. Complete the outstanding indexed references in TEN-OPS and assign TEN-SPARSE source mappings. |

The `coeus-dist@0.10.0` and `coeus-fft@0.10.0` crates.io archives match
the checksums in the index. Dist's historical collectives return unit.
Current callers handle `Result`, and TCP mesh setup takes
`MeshDeadlines`. The accepted [ADR 0075](docs/adr/0075-fallible-communicator-collectives.md)
records the collective migration. The archived FFT already uses Apollo.
Its wrappers return tensors or variables directly, while current callers
handle `Result`. A custom `FftScalar` implementation also satisfies
`FloatElement`. These are historical API differences to carry into
release review. The internal host-read change introduces no public
signature change.

The locked graph has one registry Eunomia 0.12.1 and Hephaestus Core
0.32.0. Atlas Apollo 0.31.0 at `aae8a6bd` uses Git Leto and Leto Ops
0.52.1 at `562b7a39`. The direct CPU/Tensor and Hephaestus edges
continue to use registry Leto 0.52.0 where declared. The split array
types stay on their respective provider boundaries. The shared tensor
host API presents the logical slice to callers.

A clean copy of [Asclepius main `cac42d48`](https://github.com/ryancinsight/asclepius/tree/cac42d485adaa9ebe0ff3f6fa3302325b1b035b2)
passes locked Cargo metadata. Its six Coeus packages all resolve to Git
revision `941f58a7`. Atlas at `f6b7d700` records Coeus gitlink
`4fb6400f` and Asclepius gitlink `135f625a`. Neither consumer
observation establishes a published v0.16 graph. Separate fresh Cargo
consumers requiring `coeus-dist = "=0.16.0"` and
`coeus-fft = "=0.16.0"` each fail index resolution. The registry lists
0.10.0 and 0.9.0 for both. Publication and release verification remain
v0.17.10 work. The versioned collective-identity decision and external
mapping variants remain open before promotion to v0.18.

### Dist and FFT package qualification

The [qualification record](docs/qualification/dist-and-fft-package.md)
contains the exact checks, package receipts, and migration evidence.

## Slop pattern: stale local `*.pyd` shadows the installed extension

pytest prepends the test directory to `sys.path`, so a leftover
`crates/coeus-python/tests/pycoeus*.pyd` build artifact silently overrides the
freshly `maturin develop`-installed module, pinning an out-of-date binary and
producing spurious `AttributeError`s for newly-added bindings.
Mitigation: keep built extensions out of `tests/`; the canonical module is the
site-packages install.
Re-open trigger: the artifact reappears (add a pre-test cleanup or a `.gitignore`/CI check if it recurs).

## Python surface: transcendental + spectral bindings (capability, not gap closure)

The Python surface now reaches the new transcendental and spectral stack:
`sinc` (unnormalized `sin(x)/x` — the binding docstring first shipped the
torch normalized claim and was corrected against `unary/sinc.rs`),
forward-only `digamma` (output carries no gradient),
`bessel_j0`/`bessel_j1`, `hypot`/`atan2`/`pow_tensor`, the full
`fft2`/`ifft2`/`fft3`/`ifft3` family and the half-spectrum
`rfft`/`irfft`/`rfft2`/`irfft2`/`rfft3`/`irfft3` (inverses take explicit
output shapes — the half spectrum is parity-ambiguous — mirroring
`torch.fft.irfft(n=..)`; the inherited `irfft` binding was missing the `n`
arg and now takes it). Parity evidence lives in
`test_pytorch_parity.py` (`test_transcendental_unary_matches_torch`,
`test_transcendental_binary_matches_torch`,
`test_fft2_rfft2_match_pytorch`, `test_fft3_rfft3_match_pytorch`, plus the
inherited gammaln forward-only test upgraded to fwd+bwd against
`torch.special`). Two test-authoring notes: the sinc case compares against
`torch.sinc(pi*x)` per the unnormalized convention, and pow lanes avoid
negative bases with fractional exponents (NaN on both sides, and `NaN !=
NaN` fails the comparator). The maturin pipeline builds and installs in
this environment (`maturin build --offline`, local wheel reinstall) — the
earlier "untestable here" disposition for new bindings is stale. K-001
(`bessel_k1` publish-gated on Eunomia) is unaffected.

The DCT/DST family follows the same route: 16 tracked bindings in a new
`ops/dct.rs` leaf (one `dct_binding!` macro over the existing
`coeus_fft::*_var` entry points — 1-D `dct/dct3/idct/idct3`,
`dst/dst3/idst/idst3` plus separable 2-D `dct2/dct3_2d/idct2/idct3_2d`,
`dst2/dst3_2d/idst2/idst3_2d`), registered in `api.rs`, stubbed in
`pycoeus.pyi`. Parity evidence is `test_dct_dst_roundtrip_and_closed_form`:
forward-inverse roundtrips for all four 1-D pairs and the 2-D DCT-II/DST-II
(convention-free), in-test O(N²) closed forms pinning the undoubled-DCT-II
and halved-zero-DCT-III conventions exactly, and one external pin —
SciPy's unnormalized `dct(type=2)` is exactly 2× ours. Wheel rebuilt and
reinstalled locally; the `scratch-dct/` output directory was removed after
install.

The 3-D DCT/DST family completes the spectral surface: 8 more tracked
bindings in the same `ops/dct.rs` leaf (`dct2_3d/dct3_3d/idct2_3d/idct3_3d`,
`dst2_3d/dst3_3d/idst2_3d/idst3_3d`), registered and stubbed. Parity
evidence extends the same test: all four 3-D forward-inverse roundtrips
plus a separability pin — the 3-D DCT-II equals the per-axis composition
of SciPy unnormalized `dct(type=2)` calls divided by 2³. Wheel rebuilt,
reinstalled, and verified locally; the `scratch-dct3/` directory was
removed after install. No new source leaves; `ops/dct.rs` stays a flat
macro table.

## Log-gamma backward qualification

[PR #705](https://github.com/ryancinsight/Coeus/pull/705) closes the historical
CPU digamma dependency gap. Rust autograd and the Python `gammaln`/`lgamma`
bindings propagate `upstream * digamma(input)` in the v0.16.0 source. The
[CPU release sprint](docs/checklist.md#cpu-release)
tracks archive and consumer evidence. Review backend coverage for any
additional device claim.

## Scalar-`pow` negative-exponent backward sign (found via physical `recip`)

`PowNode`'s integer branch computed the negative-exponent local gradient
with `neg_coef = -exp_t`, i.e. `+k` instead of `-k`: `d/dx x^-1` came out
`+1/x²`. The existing gradcheck covered only two-tensor `pow_tensor`
(positive bases and exponents), so no finite-difference test exercised a
negative scalar exponent. The new physical `recip` op (implemented as
`pow(x, -1.0)` over the tracked inner op) caught it through its closed-form
test (`d(1/t)/dt = -1/16` at `t = 4`, got `+1/16`). Fixed at the root
(`neg_coef = exp_t`, already `-k`); the parity-denominator logic for `x < 0`
is unchanged and now verified sign-correct. Regression coverage is
`pow_scalar_backward_matches_finite_differences` (`new_ops.rs`: k = 3, -2,
and fractional 0.5, f64+f32), which fails on the old code by sign flip on
the k = -2 lane. Physical `square`/`cube` compose from `mul` (no new dep,
no typenum bound — a generic `powi` would need `typenum::Integer` in
`coeus-autograd`'s manifest plus a lockfile entry, both off-limits); the
physical suite pins values and gradients (`physical_units.rs`, 13/13).

## Seq2Seq all-ones gradient has no convergent finite-difference oracle

`test_transformer_seq2seq` perturbs one `src` element of its all-ones fixture
and recomputes `sum(output)`. Central differences do not converge as the step
shrinks: numeric -1.64e4 at h=1e-3, -2.29e5 at h=1e-4, -3.08e7 at h=1e-6 and
-3.50e9 at h=1e-8, while `src.grad()[0]` is -1.166e11. The gradient cannot be
pinned to an independent oracle at this fixture, so the test asserts only its
shape and finiteness; pinning the observed value would certify an unverified
number.
Re-open trigger: a well-conditioned fixture with a convergent finite-difference
oracle, or a diagnosed cause for the singularity in the seq2seq forward/backward.
