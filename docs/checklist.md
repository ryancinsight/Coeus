# Coeus release sprint checklist

**NN 0.46.4 · ONNX cache admission**

- [x] [patch] Reproduce growth, oversize rejection and failed-input recovery through the public workspace. Preserve the best-fit cutoff and 24 spare limit (#867).
- [ ] [patch] Verify hosted tests, integration and published consumer resolution (#867).

**NN 0.46.3 · ONNX input storage**

- [x] [patch] Measure cold and warm input allocation. Check offset, transposed, alternating and descending sizes against logical values and retained capacity (#863).
- [ ] [patch] Verify hosted checks and fresh registry consumers after the release (#863).

**Metal 0.45.2 and NN 0.46.2 · ONNX reference and workspace checks**

- [ ] [patch] Verify hosted Metal version guard and package qualification alongside CPU 0.45.2 (#868).
- [x] [patch] Reproduce both false passes. Reject nonfinite references and incomplete manifests. Check every timed result outside the measurement and verify workspace reuse with changed input (#861).
- [ ] [patch] Verify hosted checks and published package availability.

**Dist 0.45.2 · Closure · Shared runtime**

- [x] [patch] Reproduce duplicate normal dependencies and verify one Aequitas and Moirai graph, TCP deadlines, poisoned links and shutdown (#856).
- [ ] [patch] Verify hosted builds and fresh registry resolution after Core and Dist publication.
- [ ] [minor] Qualify allocator alignment with upstream providers (#858).

**CPU 0.45.2 and Core 0.17.2 · Closure · Shared Moirai topology**

- [ ] [patch] Verify the CPU manifest patch and unchanged Core minimum across hosted consumers (#868).
- [x] [patch] Verify the prior CPU and accelerator receipts against e2b21b28 and repeat release discovery without credentials (#862).

- [x] [patch] Verify #808 through the first public backend query after runtime configuration, concurrent readers and the sequential control.
- [ ] [patch] Verify hosted checks and repeat the allocation test against the published Core package.
- [ ] [patch] Confirm Core and Dist share the same runtime after publication (#856).

**Autograd patch target 0.42.1 · Closure · Input tracking [patch]**

- [x] [patch] Audit the differentiable operands of multi-input operations
  after [#762](https://github.com/ryancinsight/Coeus/issues/762). Reproduce
  the BCE and KL omissions on `da2534e` and `1ba1951`. Check target derivatives
  against [analytic values and central differences](../gap_audit.md#autograd-input-tracking).

**Active development sprint v0.17.10 · Closure · Dist and FFT packages [patch]**

**v0.16.0 · Published and verified · eight Rust CPU packages**

The [backlog](../backlog.md#milestone-ladder) sets scope and dependencies.
Each row here is one ordered sprint with an acceptance outcome. Start a
minor line at `.0`, take `.1` through `.9` in order, and continue with
`.10+` while any line exit needs compatible work. Close the line before
promoting the next minor. Carry each outcome forward on the promoted graph.

For every candidate, retain its source SHA and tree, locked dependency
sources, target, feature set, command, result and evidence link in the
existing release record. Resolve against the actual last released package
or wheel. Compare unreleased candidates against their accepted source
baseline. An internal sprint ends with verified work. Registry publication
requires a selected, dependency-closed cohort and separate release authority.

### Acceptance rules for every sprint

- [ ] [patch] For compatible corrections, capture a value, ownership,
  or typed-error witness that fails on the unchanged baseline. For
  verification-only work, retain the independent oracle and the first
  successful result on the exact candidate.
- [ ] [patch] Run bounded verification on the native/dependency matrix that
  the slice changes. Compile Nextest selections before the 60-second run
  and fail on empty selections. Record missing hardware and skipped tests
  separately. Compare numbers using representable inputs and an exact or
  analytically derived error bound. Under exact discrete semantics check
  values, shapes, dtype, order, aliasing, and error class as applicable.
- [ ] [patch] Before any patch release, require per-package SemVer and
  behavioral compatibility against the last released artifact. Stage new
  public capability in a later `.0` slice. Put approved pre-1.0 breaks in
  an incompatible minor with an ADR, migrated callers and a Breaking
  changelog entry. Retain the version, lockfile and changelog together.
- [ ] [patch] Before an authorized upload, verify the exact landed package
  plan, source provenance, dependency order and release route. Then
  verify index/wheel receipts, bytes and independent consumer resolution.
  For a partly indexed batch, reconcile receipts before resuming and use a
  fresh version for changed indexed bytes.

<a id="cpu-release"></a>
## v0.16.0–v0.16.9+ · CPU release and compatibility

Entry is [Coeus `941f58a7`](../gap_audit.md#incremental-release-baseline).
The read-only release and native both-mode jobs passed. The release gate
compared the cohort with eight v0.15.0 baselines. The approved v0.16.0 cohort is core,
CPU, tensor, sparse, ops, autograd, NN and optim. See the
[release procedure](coeus-016-cpu-release.md).

| Sprint | Scope and exit evidence |
| --- | --- |
| `v0.16.0` [major] | Published at `dbcaccc2`. [Scalar migration, exact checks, numerical tests and receipts](coeus-016-cpu-release.md#published-cohort). |
| `v0.16.1` [patch] | **Provider identity.** Use independent Rust 1.95 Cargo projects in both autograd feature modes. Prove Eunomia and Leto type identity at actual Core/CPU/tensor boundaries. Reconcile the [split lock sources](../gap_audit.md#provider-type-identity) through Apollo and verify the normalized archive graph separately. |
| `v0.16.2` [patch] | **Public API migration.** Keep source witnesses for old generic code that relies on `Scalar` implying `bytemuck::Pod`, expected rejection on 0.16, and successful explicit-bound and Eunomia migrations. Compare the patched package API with the 0.16 baseline. |
| `v0.16.3` [patch] | **Scalar edge values.** Check the predecessor, first normal and successor at binary16 encodings `0x03ff`, `0x0400`, `0x0401`, bfloat16's distinct boundary, and exact round trips for signed zero. |
| `v0.16.4` [patch] | **CPU log-gamma.** Check a nonunit upstream cotangent, positive and negative noninteger values, negative integer poles and both zeros against the Rust gamma fixtures and a pinned independent digamma oracle. |
| `v0.16.5` [patch] | **Physical autodiff.** Match the reciprocal-pressure quotient and affine-point derivatives in the feature-on path. Run a plain-gradient equality witness in a fresh feature-off caller. Preserve dimensional error checks. |
| `v0.16.6` [patch] | **Storage.** In the existing Core storage and tensor view tests, mutate a shared slice and verify detached values, unchanged parents, aligned typed reads and initialized output. Include a failed mutation and verify retained bytes. |
| `v0.16.7` [patch] | **Training correctness.** Carry the v0.16.0 Conv/ConvTranspose [write-back regression](../gap_audit.md#module-parameter-write-back) into the qualified CPU cohort. Preserve independent review of PRs #708 and #709. |
| `v0.16.8` [patch] | **Consumers.** Rehearse one coherent graph through Asclepius and Atlas at their actual source revisions. After an authorized release, repeat with registry versions and record feature and type identities. |
| `v0.16.9` [patch] | **Line exit.** Close Core-through-optimizer API and CPU acceptance on the promoted graph. Exercise absent/partial/existing index states through the read-only route. For published packages, match all eight receipts with index checksums, archive VCS metadata and external builds. |
| `v0.16.10+` [patch] | Allocate the next integer patch to each remaining compatible CPU or release-integrity defect. Repeat the affected dependency closure before reopening promotion. |

- [x] [patch] Reproduce [#762](https://github.com/ryancinsight/Coeus/issues/762)
  and verify the [0.16.1 Huber target gradient](../gap_audit.md#huber-target-gradient)
  with a frozen prediction and `no_grad` coverage.
  [Verified on main](https://github.com/ryancinsight/Coeus/issues/762#issuecomment-7887168553).
- [x] [patch] Reproduce and fix Conv/ConvTranspose reload on the v0.16.0
  source candidate. Verify stored SGD-updated weights and bias, subsequent
  forward values and malformed inventory rejection across six CPU cases.
  [Baseline and candidate results](../gap_audit.md#module-parameter-write-back).
- [x] [patch] Qualify the exact reload PR head with the read-only cohort
  route. [Eight package plans and API checks](../gap_audit.md#cohort-write-back-verification).
- [x] [patch] Merge [PR #711](https://github.com/ryancinsight/Coeus/pull/711)
  after all five checks pass on head `4905288e`. The landed commit is
  `cc9b1be73527c5c4982356feaf73c17258fa785a`.
- [x] [patch] Close the read-only CPU cohort gate on landed `cc9b1be7`.
  All eight v0.16.0 packages planned and compiled. The release API gate
  passed against eight checksum-verified v0.15.0 archives. The publish
  job was skipped.
  [Exact-commit run](https://github.com/ryancinsight/Coeus/actions/runs/47026743770).
- [x] [patch] Reject stale or non-main publication requests and keep
  validation read-only by default. [Release procedure](coeus-016-cpu-release.md)
- [x] [patch] Align registry Themis with the 0.11.6 minimum in the published
  Hermes 0.11 manifest. Keep the separate Git source explicit in the lock.
- [x] [patch] Verify all eight non-yanked archives and tags. The [external consumer](coeus-016-cpu-release.md#external-consumer) passed 29 tests.

## v0.17.0–v0.17.9+ · Tensor semantics, host collectives and FFT

Requires the v0.16 line exit. Review
[ADR 0088](adr/0088-external-reference-qualification.md) before claiming
new external-oracle qualification. Start with the
[reshape reference slice](../gap_audit.md#reshape-reference-slice).
Keep Rust views and tracked Python reshape behavior explicit.

| Sprint | Scope and exit evidence |
| --- | --- |
| `v0.17.0` [minor] | Deliver the reviewed additive tensor/layout slice with a real caller and rejection tests. Qualify Dist and FFT for cohort selection. Compare Dist and FFT to their v0.10.0 archives and record any approved migration before choosing the release versions. |
| `v0.17.1` [patch] | **Creation.** Split the 27 construction rows in the Atlas `TEN-CORE` inventory by reference. Cover scalar/empty shapes, endpoint contracts and arange overflow using the existing Leto constructor differentials. Resolve reference-only cases in the mapping. |
| `v0.17.2` [patch] | **Views.** Verify logical order, parent aliasing and tracked gradients across contiguous and transposed reshape, zero-stride broadcast, and invalid element counts. Evaluate `-1` inference separately on the signed Python shapes of each reference. |
| `v0.17.3` [patch] | **Dtypes and comparisons.** Match admitted promotions and casts against pinned JAX, PyTorch and TensorFlow variants, with separate refusal cases, NaN and signed-zero behavior. Cover scalar/tensor comparisons and result dtype. |
| `v0.17.4` [patch] | **Indexed updates.** Compare gather, index-select and scatter on a noncontiguous source. Verify duplicate-index and out-of-bounds rules per reference and the gather/scatter-add adjoint on the supported differentiable path. |
| `v0.17.5` [patch] | **Sparse.** Round-trip nontrivial COO/CSR layouts and verify row pointers, duplicate policy and typed invalid-index handling. Compare sparse products and gradients with independently computed dense values. |
| `v0.17.6` [patch] | **Dense operations.** Check rectangular matmul, axis reductions, scans and empty/rank-boundary cases on sequential and Moirai paths. Derive reduction error from accumulation order and verify the existing allocation budgets. |
| `v0.17.7` [patch] | **Host collectives.** Compare thread-local and loopback TCP results with a serial sum on unequal inputs. Exercise collective/root mismatches and peer loss under bounded deadlines using `dist_ops`. |
| `v0.17.8` [patch] | **Apollo seam.** Compare 1-D prime and composite lengths against direct DFT values, inverse scaling and Parseval gradients. Exercise contiguous and materialized strided inputs, the rank rejection, and observable host staging. |
| `v0.17.9` [patch] | **Line exit.** Record the reviewed constructor, layout, dtype and index mapping evidence, Dist/FFT migration disposition, and dependent Cargo resolution. Ensure retained legal variants are either verified or tracked as named work before promotion. |
| `v0.17.10` [patch] | **Dist/FFT packages.** Verify the normalized archives and run an independent staged Cargo consumer. Compare the historical API using the archived lock and qualify the local scatter handoff. |
| `v0.17.11` [patch] | **Release baseline.** Verify the individual Dist/FFT release gate can reproduce the checksum-verified archived baseline. Record fresh registry consumer evidence after authorized publication. |
| `v0.17.12+` [patch] | Close remaining compatible tensor/Dist/FFT gaps one family per patch. Route new API requirements into an approved minor slice. |

- [x] [patch] Qualify the CPU indexed-selection adjoint for v0.17.4.
  Verify duplicate-index rounding order, strided cotangents and empty
  shapes. Check that Rust heap allocation count and requested bytes
  remain constant when selection length increases with input shape fixed.
  [Regression evidence](../gap_audit.md#index-select-adjoint-allocation).

- [x] [patch] Qualify reusable coordinate scratch for the v0.17.4 CPU shape
  kernels. Check strided and offset views, stable sort indices, repeated
  rolls, empty and scalar shapes, heap-backed ranks, and extreme triangular
  offsets. Separate result storage from scratch allocation.
  [CPU shape allocation evidence](../gap_audit.md#cpu-shape-coordinate-allocations).

- [x] [patch] Verify the CPU indexed-update kernels on strided and offset
  inputs, duplicate updates and out-of-range coordinates. Validate the
  gather/scatter-add adjoint on the common shape contract.
  [CPU indexed-update evidence](../gap_audit.md#cpu-indexed-layout).
- [x] [patch] Run the PyTorch CPU reference slice for transposed operands,
  repeated coordinates, gradients and upper bounds.
  [PyTorch indexed evidence](../gap_audit.md#pytorch-indexed-views).
- [ ] [patch] Finish the remaining external-reference matrix and record
  dtype, extent and rejection differences.
- [x] [patch] Qualify direct dense-to-CSR construction and duplicate-aware
  CSR densification. Check exact metadata, strided and empty layouts,
  typed rejection, allocation count and sparse product equivalence.
  [CPU sparse conversion evidence](../gap_audit.md#cpu-csr-conversion).

- [x] [patch] Verify CPU sparse products and both gradients against exact
  dense formulas. Check transposed operands, duplicate COO/CSR gradients,
  zero-width products, typed shape rejection and wide-output allocation.
  [CPU sparse product evidence](../gap_audit.md#cpu-sparse-products).

- [x] [patch] Qualify v0.17.6 on Sequential and Moirai. Check rectangular
  and batched matmul on strided views, tracked and accumulating paths,
  empty products, axis reductions and scans, rank boundaries and
  allocation budgets.
  [Dense CPU evidence](../gap_audit.md#dense-cpu-layout-kernels).

- [x] [patch] Qualify v0.17.7 thread-local and loopback TCP host
  collectives. Compare unequal inputs with the serial rank order,
  verify the per-rank staging budgets, and check TCP deadlines and
  poisoned links for divergent operations, roots and peer loss.
  [Host collective evidence](../gap_audit.md#host-collective-staging).
- [x] [patch] Verify protected integration and native distributed tests
  on landed `1cc1d73d` in both feature modes.
- [ ] [arch] Resolve the collective-identity and local participant
  failure contracts under an accepted ADR before the distributed line
  exit. The current wire handshake checks element counts and can accept
  different operations with equivalent message sequences.

- [x] [patch] Qualify v0.17.8 Apollo 1-D transforms on Sequential and
  Moirai. Check prime and composite DFTs, normalized inverse,
  arbitrary complex cotangents, Parseval gradients, rank rejection and
  staging allocations. [Apollo evidence](../gap_audit.md#apollo-fft-host-staging).
- [x] [patch] Verify protected integration and native Apollo tests on
  landed `a430e605` in both feature modes.

- [x] [patch] Reconcile v0.17.9 local Tensor, Dist and FFT evidence,
  source mappings, historical archives and downstream Cargo resolution.
  Verify shared host reads and allocation budgets.
  [Line-exit evidence](../gap_audit.md#tensor-dist-and-fft-line-exit).
- [x] [patch] Close the protected v0.17.9 merge at `b5131a13`. The
  landed source tree matches the tested PR head.
- [x] [patch] Verify ten v0.16.0 archives in the staged package batch.
  Run the FFT and collective consumer against the normalized registry
  graph. Compare APIs against the checksum-verified 0.10.0 archives
  and verify the local scatter allocation and value contracts.
  [v0.17.10 evidence](../gap_audit.md#dist-and-fft-package-qualification).
- [ ] [patch] Close protected v0.17.10 integration. Qualify the individual
  release workflow using the historical archived lock, and repeat fresh
  consumer resolution after authorized publication.
- [ ] [patch] Complete the remaining source-mapped external tensor and
  indexed variants before promoting v0.18.

## v0.18.0–v0.18.9+ · Accelerator bridge and native execution

Requires the tensor/device contracts from v0.17. The common bridge owns
storage, transfer and generic dispatch. Hephaestus owns provider kernels.

| Sprint | Scope and exit evidence |
| --- | --- |
| `v0.18.0` [minor] | Qualify the bridge and four vendor adapters on one Hephaestus Core graph. Review first publication of `coeus-accelerator` and former `coeus-hephaestus` migration. Admit separately approved additive provider capabilities at this boundary. |
| `v0.18.1` [patch] | **Bridge layout and ownership.** For each declared device class, acquire a real device, write and read nonzero values, then check rejection of overlapping writable views and invalid offsets with untouched parent storage. |
| `v0.18.2` [patch] | **WGPU.** Record adapter, backend and device tier. Check strided vendor-provider matmul plus reductions and fused chains, including equal values and device-resident outputs. Qualify each claimed hardware tier explicitly. |
| `v0.18.3` [patch] | **Metal.** Require an Apple Metal device. Verify rank/dtype admission, partial updates, transpose/strides and provider matmul against the CPU/reference contract. Record claimed cross-product and staggered capabilities. |
| `v0.18.4` [patch] | **CUDA lifetime.** On registered NVIDIA hardware reproduce, or bound with a recorded real workload, context creation/release/reacquisition. Retain driver status and failure propagation, including the existing intermittent context report. |
| `v0.18.5` [patch] | **CUDA kernels.** Enable `cuda` and require an NVIDIA device. Check matmul, convolution/pool, reductions and update/fusion outputs. Exercise the feature-off and unavailable-device error contracts separately. |
| `v0.18.6` [patch] | **ROCm.** Run Linux SDK compilation and historical API comparison, then AMD hardware with `rocm` and device acquisition required. Cover real strided ops, reductions and declared fallback or rejection behavior. |
| `v0.18.7` [patch] | **Provider autodiff.** Close hosted L1/Lp evidence on all claimed devices with analytical gradients, explicit non-smooth cases and provider residency. Qualify staggered adjoints only for landed capabilities on the declared device. |
| `v0.18.8` [patch] | **Performance.** Compare synchronized dispatch, allocation, transfers and resident runs with matched inputs and independent value checks. Record driver, warmup, raw repeats and uncertainty; reconcile device-test compile costs with PR #709. |
| `v0.18.9` [patch] | **Line exit.** Cover all four vendor SemVer baselines, including CUDA omitted by the current workflow list. Attach native results, bridge first-publish disposition, graph lock and consumer rehearsal. |
| `v0.18.10+` [patch] | Keep compatible runtime/SDK/device repairs on this line. Re-run the affected device classes and preserve unsupported-route evidence. |

Pool/unfold/fold and pad provider convergence follows the separate proposed
[ADR 0085](adr/0085-release-scope.md). Upstream availability and a signed
scope decision govern new provider-boundary work.

## v0.19.0–v0.19.9+ · Python distribution and neural-network contracts

Requires the relevant v0.17 tensor contracts and the v0.18 device matrix for
any accelerator claim. The Python release version comes from its own
Cargo manifest and need not equal the roadmap sprint identifier.

| Sprint | Scope and exit evidence |
| --- | --- |
| `v0.19.0` [minor] | Deliver the approved additive Python/NN slice through the installed wheel. Use PyPI v0.10.0 and source v0.12.0 comparators. Check public symbols, stubs, dtype, errors and dependencies. |
| `v0.19.1` [patch] | **Build and import.** Run native bindings linked against libpython. Build release-shaped Maturin wheels and check clean `pycoeus` import origin, metadata, stubs and wheel tags on CPython 3.9–3.13 for Linux, Windows and macOS. |
| `v0.19.2` [patch] | **Tensor behavior.** Verify comparison dunders, tensor creation, shape/dtype, indexing and exceptions on the installed wheel. Keep import-path shadowing out of the witness and reuse the v0.17 sentinel cases across bindings. |
| `v0.19.3` [patch] | **Reverse mode.** Check Python linear and log-gamma gradients with nonunit seeds, grad/no-grad settings and invalid objectives. Demonstrate an actual parameter update followed by a second forward evaluation. |
| `v0.19.4` [patch] | **Convolution.** Close transpose/depthwise parity rows with independent forward/gradient values, shape equations and invalid padding/shape cases. Exercise both biased and bias-free routes. |
| `v0.19.5` [patch] | **Sequence.** Close RNN/GRU/LSTM sequence evidence, including nontrivial initial and final states. Replace or explain the ill-conditioned Seq2Seq fixture with a convergent independent gradient witness for the claimed path. |
| `v0.19.6` [patch] | **Regularization.** Close dropout and regularization rows with exact eval-mode behavior, seed-repeat rules within Coeus, and independently justified train-mode statistics or exact reference values where appropriate. |
| `v0.19.7` [patch] | **Module reload.** Repeat the Conv/ConvTranspose regressions and audit the remaining trainable modules and binding entry points. Verify actual optimizer updates in stored weights and subsequent forward values. Reject wrong name/count without mutation. Classify and route any public contract change before implementation. |
| `v0.19.8` [patch] | **Normalization and initialization.** Verify train/eval state transitions, hierarchical names, deterministic seed behavior, and supported distributions. Resolve TensorFlow/Keras symbolic module and initializer rows with an explicit owner and source-backed scope. |
| `v0.19.9` [patch] | **Line exit.** Record full wheel matrix, reference dispositions for the four partial NN families, and wheel/Rust package compatibility. Install the same wheel bytes selected for release rehearsal and run product-path smoke checks. |
| `v0.19.10+` [patch] | Repair compatible wheel, binding, or module defects and repeat the affected installed-artifact and numerical checks. |

## v0.20.0–v0.20.9+ · Autodiff transforms and graph qualification

Requires approved scope and provider ownership. The current reverse tape,
live-root topology cache and fused-expression DAG give separate source
baselines. Each proposed new public path enters through an approved minor
or architecture increment and has one production owner.

| Sprint | Scope and exit evidence |
| --- | --- |
| `v0.20.0` [minor] | Qualify the approved additive forward-mode pilot on its enumerated production operation set. Compare JVP values with an analytical derivative and the adjoint identity with the existing VJP. If the design needs a public break, obtain the ADR and co-located design sign-off before opening implementation. |
| `v0.20.1` [patch] | **Reverse variants.** Close supported PyTorch `autograd.grad` and TensorFlow GradientTape rows with seed, broadcast, disconnected inputs and graph-retention cases. Capture accumulation and typed errors on the actual native path. |
| `v0.20.2` [patch] | **Forward mode.** Check every approved pilot combination against a directional analytic derivative across scalar and tensor outputs and the supported layouts. Keep missing classes in the mapping as open work. |
| `v0.20.3` [patch] | **Higher order and transforms.** Audit `AD-HIGHER`, `AD-TRANSFORM` and `AD-TRANSFORMS` separately. For implemented routes validate a Hessian-vector or equivalent independent derivative and an explicit batched baseline. Send required new capabilities to another minor slice. |
| `v0.20.4` [patch] | **Tape and cache.** Test rebuilt roots with matching fingerprints and different values, retained-root reuse, invalidation, eviction and thread isolation. Require equal gradients on cache miss/hit and prevent stale live-node aliasing. |
| `v0.20.5` [patch] | **Graph tracing.** Inventory explicit expression construction and any approved tracing route. Preserve data/effect order in deterministic graph snapshots and compare execution with the eager result. Record absent source-mapped tracing variants. |
| `v0.20.6` [patch] | **Graph compilation and fusion.** Compare the implemented fused route with its unfused computation, including noncontiguous layouts, changed shape/dtype and typed unsupported graphs. Separate lowering/compile time from steady-state runs. |
| `v0.20.7` [patch] | **Graph export.** Establish source owner and supported format from the Atlas register. For any implemented format, check deterministic structure, re-import/execute equivalence and explicit unsupported operations. Preserve required unimplemented variants as open obligations. |
| `v0.20.8` [patch] | **Profiling.** Record eager, rebuilt/cached tape and fused native workloads with graph size, node/edge counts, allocation, build time, synchronized execution and uncertainty. Tie each measurement to a successful value test on the same graph. |
| `v0.20.9` [patch] | **Line exit.** Reconcile trace, compile, export, profiling and differentiation claims by exact reference variant. Open additional `.0` slices for required new capabilities before stable source qualification. |
| `v0.20.10+` [patch] | Close compatible graph, cache or differentiation evidence/fix gaps with fresh value and structural comparisons. |

## v0.21.0–v0.21.9+ · Training, checkpoint and interoperability

Requires the upstream tensor, device, graph and differentiation contracts
this product path uses. Start with the actual CPU training and host
collective implementations and trace every additional reference obligation
to its owning provider.

| Sprint | Scope and exit evidence |
| --- | --- |
| `v0.21.0` [minor] | Deliver the reviewed additive training/state interoperability slice. Verify one product path from input through optimizer update, snapshot, fresh restore and subsequent update. Preserve provider ownership and existing file/parameter contracts. |
| `v0.21.1` [patch] | **Optimizers.** Compare SGD, Adam/AdamW and selected scheduler state with hand-derived multi-step recurrences. Verify clipping, order, nonconvergence reporting and independent batched optima. |
| `v0.21.2` [patch] | **Resource state.** Record which resource assignment and named-state variants Coeus owns. Verify parameter paths, update visibility, alias rules and malformed input behavior. Cover the TensorFlow variable row using a pinned oracle if the mapping is approved. |
| `v0.21.3` [patch] | **Mixed precision.** Derive accumulation and rounding behavior for the admitted scalar/backend pairs. Verify ties, overflow and promised state/gradient precision. Keep loss-scaling and accumulator variants explicit in the mapping. |
| `v0.21.4` [patch] | **Distributed training.** Compare a real multi-worker update with the serial result using the documented averaging rule and explicitly weighted inputs where supported. Check interruption and repair/retry semantics and classify sharding separately. |
| `v0.21.5` [patch] | **Checkpoint.** Read real archive bytes from the admitted releases. Check deterministic order, exact names/shapes/bytes, limit/truncation errors, and subsequent training equivalence when required state is serialized. |
| `v0.21.6` [patch] | **Tensor interoperability.** Verify ownership, lifetime, layout, dtype and synchronization through each declared external handoff. Track protocol variants separately from internal Leto/Hephaestus conversions. |
| `v0.21.7` [patch] | **Data and deployment.** Audit the Atlas ownership of data ingestion and serving variants. For approved Coeus product paths verify real batch ordering, input validation and trained-model output after load in a fresh process. |
| `v0.21.8` [patch] | **Legacy and throughput.** Run published consumer and archive migration witnesses and matched end-to-end throughput/memory measurements. Use full legal input domains and identified hardware/feature sets. |
| `v0.21.9` [patch] | **Line exit.** Reconcile all 30 Atlas capability families and per-variant states, select critical product features, and attach independent review. Close each required training-line gate. Give remaining Atlas implementation gaps an owner and explicit next minor before stable qualification. |
| `v0.21.10+` [patch] | Continue compatible training/integration fixes while required evidence remains open. Insert another minor line for an approved missing capability before freezing the stable API. |

## Historical tensor milestone · nine candidate exits

Run these exact locked selectors and examples. The accelerator unit test
checks routing through a test provider. Required-device evidence comes from
the v0.18.0 checks. Run the two Python exits on an interpreter-capable host.

| # | Evidence | Command |
| --- | --- | --- |
| 1 | Python comparison masks | `cargo nextest run --locked -p coeus-python --no-tests=fail -E 'binary_id(=coeus-python::binding_ops) & test(=operations::elementwise::test_comparison_operators_return_masks)'` |
| 2 | Python comparison example | `cargo run --locked -p coeus-python --example python_comparison_operators` |
| 3 | Matrix product | `cargo run --locked -p coeus-ops --example book_matmul` |
| 4 | Classifier training | `cargo run --locked -p coeus-optim --example mlp_classifier` |
| 5 | Nonlinear parameter recovery | `cargo nextest run --locked -p coeus-optim --no-tests=fail -E 'test(=least_squares::tests::double_precision::decay_model_recovers_known_parameters)'` |
| 6 | Independent batched minima | `cargo nextest run --locked -p coeus-optim --no-tests=fail -E 'test(=least_squares::tests::double_precision::batched_linear_problems_recover_independent_minima)'` |
| 7 | Provider storage routing | `cargo nextest run --locked -p coeus-accelerator --no-tests=fail -E 'test(=storage::tests::backend_routes_allocation_by_initialization_contract)'` |
| 8 | Two-worker gradient averaging | `cargo nextest run --locked -p coeus-dist --no-tests=fail -E 'binary_id(=coeus-dist::dist_ops) & test(=local::collectives::test_gradient_synchronization)'` |
| 9 | FFT Parseval gradient | `cargo nextest run --locked -p coeus-fft --no-tests=fail -E 'binary_id(=coeus-fft::fft) & test(=fft_energy_gradient_matches_parseval_oracle)'` |

## v1.0.0 prereleases and promotion

- [ ] [major] **v1.0.0-alpha.1.** Resolve all decisions needed for the proposed public
  contract and record the scope for each of the 16 members, including the
  separately versioned private Rust/PyPI Python member. Classify breaks
  against the actual last non-yanked same-name archive, retain prior-name
  migration notes, and document approved API, feature, format and device
  guarantees.
- [ ] [major] **v1.0.0-beta.1.** Freeze contracts after the nine local exits, owned
  Atlas mapping gates and critical-feature product paths pass. Finish the
  migration guide and verify README, examples, book, API and wheel docs.
- [ ] [major] **v1.0.0-rc.1.** Repeat applicable format, locked typecheck/Clippy,
  doctest, unit, property, fuzz/Miri, integration, native-device,
  differential and performance gates on the exact RC. Compile before the
  bounded Nextest run and preserve the case matrix. Require independent
  review, actual required CI results, SemVer results for each member, and
  per-package dry runs or equivalent read-only validation. Record skipped,
  unavailable and domain-inapplicable cases distinctly.
- [ ] [major] **v1.0.0 source.** Update intended manifest versions, dependency
  requirements, lockfile and changelog atomically. Review the patch from RC
  and repeat the applicable exact-revision gates. Close local source
  qualification when required evidence passes. Record Atlas release
  qualification after its registry and downstream gates pass.
- [ ] [major] **Authorized release.** Review tag and deployment routes and
  verify repository policy at the final SHA. Serialize providers, CPU
  members, Dist/FFT and bridge, vendor adapters, then independent wheels as
  allowed by the actual normal-dependency graph. Treat publishing and GitHub
  Release events as external actions. Audit Rust archive sources, hashes
  and dependency requirements, wheel attestations and the registry receipts.
  Verify a clean Cargo consumer without path/patch overrides and a separate
  interpreter installed from the recorded wheel, then downstream consumers
  against released dependencies.

See [ADR 0083](adr/0083-release-scope.md) for the local milestone and the
[Atlas capability protocol](https://github.com/ryancinsight/atlas/blob/74f75b73e4acca2d771bf80aef0a934dbb57ce21/docs/parity/contracts.md)
for cross-repository acceptance.
