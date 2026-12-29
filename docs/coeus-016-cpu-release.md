# Coeus 0.16.0 CPU release procedure

Crates.io enforces Trusted Publishing for this cohort. Use the existing
`rust-release.yml` workflow and `crates-io` environment. Pushes, schedules
and matching release tags cannot publish the CPU batch. Other versions
retain the individual release path.

Run **Crates.io Release** with package `coeus-cpu-cohort`, version
`0.16.0` and no publication SHA for read-only verification on the
candidate and landed revision. Verify complete package planning,
compilation and the SemVer release gate for all eight crates. Confirm
required CI on the landed SHA. With release authority, dispatch again on
main with that full commit in `publish_sha`. This repeats validation and
checks the current tip and landed jobs before requesting trusted publication.

The ordered manifest map selects core, CPU, tensor, sparse, ops, autograd,
NN and optim. Publish with the committed lock and verify each non-yanked
index entry, downloaded SHA-256 and clean archive revision before moving
to the next package. A failed upload stops the job. Reconcile receipts
and rerun only failed jobs from that dispatch after a partial publication.
A new full-batch validation must reject an incomplete pending set. Never
replace or yank an existing release as part of this procedure.

Record package tags and fresh registry consumer results after all receipts
agree. The CPU batch excludes GPU crates, Python wheels and deployments.

## Published cohort

The [release revision](https://github.com/ryancinsight/Coeus/commit/dbcaccc2d9602f7323606e2d456f64744beb2c56)
has tree `8562bd9b47771634259645a14e309dece191ac29`.
[CI](https://github.com/ryancinsight/Coeus/actions/runs/49463856095),
[backend parity](https://github.com/ryancinsight/Coeus/actions/runs/49463855704)
and [lock verification](https://github.com/ryancinsight/Coeus/actions/runs/49463856110)
passed. The [read-only batch](https://github.com/ryancinsight/Coeus/actions/runs/49466440890)
qualified all eight packages against 0.15.0. The first upload stopped
after core when crates.io rejected CPU. [Attempt 2](https://github.com/ryancinsight/Coeus/actions/runs/49467055961/attempts/2)
verified core and completed publication. Each `<package>-v0.16.0` tag
points to the same release revision.

The downloaded archives match their non-yanked index entries. For each,
the clean VCS revision, original manifest, packaged source and test files
match the release tree.

| Package | Archive SHA-256 |
| --- | --- |
| [coeus-core](https://static.crates.io/crates/coeus-core/coeus-core-0.16.0.crate) | `bfe2a51d147c8c6ca7a07ba7dba1667f58eea408d2b78fb4820324228b5f54a0` |
| [coeus-cpu](https://static.crates.io/crates/coeus-cpu/coeus-cpu-0.16.0.crate) | `74879ccc26e8c9b0e20b62158116715230451826f4d6f03df67fee84e0187af6` |
| [coeus-tensor](https://static.crates.io/crates/coeus-tensor/coeus-tensor-0.16.0.crate) | `94c404ef466ba8348224f76655f156e1c61dd5372336de41299f6f0b65776658` |
| [coeus-sparse](https://static.crates.io/crates/coeus-sparse/coeus-sparse-0.16.0.crate) | `d7ababac674f5d6033b42272de6da65ed20b8633340ec0cf0a3e70eff54b6552` |
| [coeus-ops](https://static.crates.io/crates/coeus-ops/coeus-ops-0.16.0.crate) | `62eb25a3715d37ef2467576653f41fd009cc27ad82c4835d1d6e8925b02b45c9` |
| [coeus-autograd](https://static.crates.io/crates/coeus-autograd/coeus-autograd-0.16.0.crate) | `57ebb6057f38e9da3b077369269c000bbb40d373a4c5dd80ef9fc7007fdec717` |
| [coeus-nn](https://static.crates.io/crates/coeus-nn/coeus-nn-0.16.0.crate) | `8fb55e2b10b36868b495b578ef0b00b092e9de5300cd00bb7300bf23949e8a4d` |
| [coeus-optim](https://static.crates.io/crates/coeus-optim/coeus-optim-0.16.0.crate) | `bc2d50b7ebfff48d1c7a7195447eff53e87ac53cf2d8ffd25c7308368732f956` |

### External consumer

On aarch64-apple-darwin, create an empty Rust 1.95 project with all eight
versions pinned to `=0.16.0`, no initial lock, no patches and no path
dependencies. Enable `coeus-autograd/physical-units` via the corresponding
consumer feature. Use Aequitas 0.11, Eunomia 0.13, leto-ops 0.53, tracing
0.1 and tracing-subscriber 0.3. Run the archive integration tests as
standalone targets with `cargo +1.95.0 test --locked` after compilation.
Copy the following from each archive, retaining the log-gamma subdirectory.

- `coeus-core/tests/core_ops/scalars/float_constants.rs`
- `coeus-autograd/tests/autograd/gammaln.rs` and `gammaln/bounds.rs`
- `coeus-nn/tests/nn_ops/convolution/parameter_reload.rs`
- `coeus-autograd/tests/physical_units.rs`

All 29 tests passed. The two minimum-normal checks verify the binary16
and bfloat16 encodings. Four log-gamma tests include the derivative and
its error bounds. Six convolution tests verify parameter write-back, and
17 tests check physical quantities and gradients. Keep the [Scalar
migration](../CHANGELOG.md#0160---cpu-correctness-and-public-scalar-contract)
in mind when using byte views.

Locked metadata and checksums agree with all eight receipts. The direct
caller and autograd resolve Aequitas 0.11.0. Mnemosyne Memory Core 0.6.1
separately resolves 0.14.2. This evidence covers the pinned CPU graph.
The next compatibility gate covers provider identity across feature modes.
