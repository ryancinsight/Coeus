# coeus Atlas v1 release handoffs

Atlas audited [`4fb6400f`](https://github.com/ryancinsight/coeus/commit/4fb6400f584610180c4b914feed3f7aaf1239f8a) on 2026-12-02. Default [`941f58a7`](https://github.com/ryancinsight/coeus/commit/941f58a793ab49c2d8f905ae939aef3c9cfff482) is a separate candidate (Merge pull request #707 from ryancinsight/release/cpu-cohort-0.16.0). Compare its manifest changes before moving Atlas. Start with **Pinned 0.15.x, default CPU 0.16.x, backend lines separately** and choose exact package candidate numbers through the local release plan.

[Atlas provider and consumer contracts](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/README.md#provider-changes-and-consumer-acceptance) · [Atlas patch sprint checklist](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md) · [Full crate dependency inventory](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/dependencies.tsv)

## Dependency backlog

- Incoming gates **F01, F02, F03, F04, F06, F08, F09**. Inspect the actual dependency version, source and activated feature before changing a product path.
- Outgoing gates **F10**. Record exact package and source identity for each 0.16 CPU archive; qualify the ordinary Asclepius and migrated RITK, Helios and Kwavers callers separately before advancing their locks.

## Release checklist

### Core 0.17.2

- [x] [patch] Verify copy-on-write detachment and both ownership records in the staged graph.
- [ ] [patch] Consolidate transitive providers and repeat the public registry consumer before publication.

- [ ] Select the next local patch or an existing artifact for evidence-only work. Record the source, resolved crate graph and acceptance target for cPU core/tensor/ops/autograd, physical AD, DSP and backend parity.
- [ ] Close the required incoming gates for the selected crate and run the normal product path. Record native target/device, independent oracle and clean consumer evidence where required.
- [ ] Close the named outgoing handoffs. Record the reviewed artifact or Git revision, consumer lock, enabled feature and acceptance output. Repeat when a dependency or support claim changes.
- [ ] Close the next local minor gate with the compatible provider adoption and publish rehearsal where applicable. Record an individual row for each additional patch sprint and use the local release ledger for the package version.
- [ ] At beta freeze the supported crate, file, binding or application contracts. At RC rerun required consumer and platform paths against the exact release artifacts. Promote the stable line when its local and Atlas handoff exits pass.

## Atlas sprint checkpoints

Use these integration sprint numbers when recording cross-repo evidence. Add the actual local package version, exact revision and target in the same record. The member’s release ladder determines which local patch or minor carries each change.

| Atlas sprint | Deliverable or consumer proof |
| --- | --- |
| [v0.1.2](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v01x--establish-the-scope-exact-baseline-and-owners) | Check Atlas pin vs local release branch and record any source or manifest drift. |
| [v0.2.1](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v02x--freeze-the-first-provider-contracts) | Qualify Eunomia subnormal integer powers and scalar layout at the Rust floor (F01). |
| [v0.2.2](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v02x--freeze-the-first-provider-contracts) | Qualify Aequitas native dimension algebra and affine boundary conversions (F02). |
| [v0.2.3](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v02x--freeze-the-first-provider-contracts) | Prove Themis topology fallback, affinity and deterministic failure behavior (F03). |
| [v0.2.4](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v02x--freeze-the-first-provider-contracts) | Prove Melinoe branded disjoint partitions and the declared atomic target floor (F03). |
| [v0.2.5](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v02x--freeze-the-first-provider-contracts) | Prove Mnemosyne alignment, ownership, reclamation and failure rollback under its real callers (F03). |
| [v0.2.6](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v02x--freeze-the-first-provider-contracts) | Qualify Hermes scaled CSR ISA dispatch with independent CPU reference and fallback (F03). |
| [v0.3.1](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v03x--qualify-numerical-and-scientific-provider-increments) | Prove Leto sparse storage and pivot/permutation correctness with bounded memory (F06). |
| [v0.3.3](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v03x--qualify-numerical-and-scientific-provider-increments) | Prove Hephaestus core/host queue, ownership and adapter contracts (F08). |
| [v0.3.4](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v03x--qualify-numerical-and-scientific-provider-increments) | Prove Apollo FFT, DCT/DST, NUFFT and SHT on enabled product features against references (F09). |
| [v0.4.0](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v04x--qualify-runtime-data-and-tensor-adoption) | Select the Moirai runtime/parallel/sync and host/transport cohorts (F04/F05). |
| [v0.4.3](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v04x--qualify-runtime-data-and-tensor-adoption) | Qualify the Coeus CPU package spine, autograd and physical typed migration (F10). |
| [v0.7.1](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v07x--qualify-cross-product-interoperability-and-distribution) | Dry-run the exact publishable package closure or rebuild the declared Git source from an external checkout. |
| [v0.9.3](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v09x--prepare-stable-candidates-and-the-graph-freeze) | Compare the supported public API and file compatibility against the local release baseline. |
| [v0.9.4](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v09x--prepare-stable-candidates-and-the-graph-freeze) | Install the declared artifacts independently and retain consumer feature, version and source evidence. |

## Crates at the audited pin

| Package | Version | Publication setting | Local required dependencies |
| --- | --- | --- | --- |
| [`coeus-accelerator`](https://github.com/ryancinsight/coeus/blob/4fb6400f584610180c4b914feed3f7aaf1239f8a/crates/coeus-accelerator/Cargo.toml) | 0.15.0 | publish permitted by manifest | `coeus-core`, `coeus-ops`, `coeus-tensor` |
| [`coeus-autograd`](https://github.com/ryancinsight/coeus/blob/4fb6400f584610180c4b914feed3f7aaf1239f8a/crates/coeus-autograd/Cargo.toml) | 0.15.0 | publish permitted by manifest | `coeus-core`, `coeus-ops`, `coeus-sparse`, `coeus-tensor` |
| [`coeus-core`](https://github.com/ryancinsight/coeus/blob/4fb6400f584610180c4b914feed3f7aaf1239f8a/crates/coeus-core/Cargo.toml) | 0.15.0 | publish permitted by manifest | — |
| [`coeus-cpu`](https://github.com/ryancinsight/coeus/blob/4fb6400f584610180c4b914feed3f7aaf1239f8a/crates/coeus-cpu/Cargo.toml) | 0.15.0 | publish permitted by manifest | `coeus-core` |
| [`coeus-cuda`](https://github.com/ryancinsight/coeus/blob/4fb6400f584610180c4b914feed3f7aaf1239f8a/crates/coeus-cuda/Cargo.toml) | 0.15.0 | publish permitted by manifest | `coeus-accelerator`, `coeus-core`, `coeus-ops`, `coeus-tensor` |
| [`coeus-dist`](https://github.com/ryancinsight/coeus/blob/4fb6400f584610180c4b914feed3f7aaf1239f8a/crates/coeus-dist/Cargo.toml) | 0.15.0 | publish permitted by manifest | `coeus-autograd`, `coeus-core`, `coeus-ops`, `coeus-tensor` |
| [`coeus-fft`](https://github.com/ryancinsight/coeus/blob/4fb6400f584610180c4b914feed3f7aaf1239f8a/crates/coeus-fft/Cargo.toml) | 0.15.0 | publish permitted by manifest | `coeus-autograd`, `coeus-core`, `coeus-tensor` |
| [`coeus-metal`](https://github.com/ryancinsight/coeus/blob/4fb6400f584610180c4b914feed3f7aaf1239f8a/crates/coeus-metal/Cargo.toml) | 0.15.0 | publish permitted by manifest | `coeus-accelerator`, `coeus-core`, `coeus-ops` |
| [`coeus-nn`](https://github.com/ryancinsight/coeus/blob/4fb6400f584610180c4b914feed3f7aaf1239f8a/crates/coeus-nn/Cargo.toml) | 0.15.0 | publish permitted by manifest | `coeus-autograd`, `coeus-core`, `coeus-cpu`, `coeus-ops`, `coeus-tensor` |
| [`coeus-ops`](https://github.com/ryancinsight/coeus/blob/4fb6400f584610180c4b914feed3f7aaf1239f8a/crates/coeus-ops/Cargo.toml) | 0.15.0 | publish permitted by manifest | `coeus-core`, `coeus-cpu`, `coeus-sparse`, `coeus-tensor` |
| [`coeus-optim`](https://github.com/ryancinsight/coeus/blob/4fb6400f584610180c4b914feed3f7aaf1239f8a/crates/coeus-optim/Cargo.toml) | 0.15.0 | publish permitted by manifest | `coeus-autograd`, `coeus-core`, `coeus-ops`, `coeus-tensor` |
| [`coeus-python`](https://github.com/ryancinsight/coeus/blob/4fb6400f584610180c4b914feed3f7aaf1239f8a/crates/coeus-python/Cargo.toml) | 0.12.0 | publish=false | `coeus-autograd`, `coeus-core`, `coeus-dist`, `coeus-fft`, `coeus-nn`, `coeus-ops`, `coeus-optim`, `coeus-tensor` |
| [`coeus-rocm`](https://github.com/ryancinsight/coeus/blob/4fb6400f584610180c4b914feed3f7aaf1239f8a/crates/coeus-rocm/Cargo.toml) | 0.15.0 | publish permitted by manifest | `coeus-accelerator`, `coeus-core`, `coeus-ops` |
| [`coeus-sparse`](https://github.com/ryancinsight/coeus/blob/4fb6400f584610180c4b914feed3f7aaf1239f8a/crates/coeus-sparse/Cargo.toml) | 0.15.0 | publish permitted by manifest | `coeus-core`, `coeus-tensor` |
| [`coeus-tensor`](https://github.com/ryancinsight/coeus/blob/4fb6400f584610180c4b914feed3f7aaf1239f8a/crates/coeus-tensor/Cargo.toml) | 0.15.0 | publish permitted by manifest | `coeus-core`, `coeus-cpu` |
| [`coeus-wgpu`](https://github.com/ryancinsight/coeus/blob/4fb6400f584610180c4b914feed3f7aaf1239f8a/crates/coeus-wgpu/Cargo.toml) | 0.15.0 | publish permitted by manifest | `coeus-accelerator`, `coeus-core`, `coeus-ops`, `coeus-tensor` |
