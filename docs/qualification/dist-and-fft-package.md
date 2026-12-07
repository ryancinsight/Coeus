# Dist and FFT package qualification

**v0.17.10 [patch].** The v0.17.9 protected merge passes all five required
checks on PR head `84f23d953d60bdb2248795723584262d8b82307e`. Its tree
matches landed `b5131a13b85cf274f8b1c09cfc570c5d5ac17543`
(`90d37715fd1eeb5d8b827162b63181e333c86937`).
[Protected merge](https://github.com/ryancinsight/Coeus/pull/721).

Local scatter now publishes one owned vector per destination. The root
stages each logical row before publishing the complete board. Each rank
takes its own slot after publication. The second barrier proves every
slot has been taken before the next round may overwrite the board.
Scatter and all-reduce share this statically dispatched handoff.
The backend receives the same logical row in rank order.

In the three-rank fixture with 4,093 elements and one strided root input,
payload-sized allocations on the root fall from five to three. The root's
aggregate allocation falls from one to zero and each nonroot's payload
clone falls from one to zero. Equal-sized allocation requests for the
fixture's payloads and aggregate buffer total 163,720 bytes on the
baseline and 49,116 bytes on the candidate. These counters exclude small
staging metadata and existing tensor storage. The test verifies each
output and immediately runs all-reduce over the same staging slots.
It fails on the baseline and passes 30 successive stress iterations on
the candidate. The Dist and FFT suites pass 165 tests in each
physical-units mode. Strict all-target Clippy passes.

Thirteen alternating Apple Silicon release-process pairs use
`SequentialBackend`, three ranks and 16 warm-up calls per fixture.
The timing is the slowest rank's average per call. Separate Cargo targets
and distinct executable digests verify the final pair. An earlier run
with a shared target reused the same executable and was discarded.

| Elements per rank | Calls per process | Baseline µs | Revised µs | Median paired ratio |
| --- | ---: | ---: | ---: | ---: |
| 64 | 512 | 14.283 | 8.980 | 0.623 |
| 65,536 | 128 | 55.332 | 26.073 | 0.458 |

## Archive and migration checks

`cargo package --locked` verifies ten archives on implementation revision
`05419a193d390325c220a5f6cd6f8364c5894714`. The group includes the
eight CPU cohort packages plus Dist and FFT. All packaged VCS records
name that clean revision. Dist and FFT name their crate-local README
explicitly, clearing their packaging warnings.

| Staged archive | SHA-256 |
| --- | --- |
| `coeus-dist-0.16.0.crate` | `0b01f7f2d9ada78095257c0e5673f27554a381e130beeaa466e5f4328cdb5fb8` |
| `coeus-fft-0.16.0.crate` | `2049862467f3dbf317a97d46d937d2d3b031171fa3f8adda622405dc2db9247f` |

An external Cargo consumer resolves the staged archives through a temporary
sparse registry mirror. Published providers come from crates.io. The
normalized graph has one Apollo FFT 0.31.0, Leto 0.52.0, Leto Ops
0.52.0 and Eunomia 0.12.1. The executable verifies a 2-D FFT spectrum
and normalized inverse, then a two-rank scatter and sum reduction. An
ordinary crates.io consumer still fails on the first unpublished
0.16.0 Coeus dependency. The staged mirror supplies package rehearsal
evidence. Publication requires separate registry receipts.

The checksummed Dist and FFT 0.10.0 archives both generate Rustdoc JSON
using their own `Cargo.lock` under Rust 1.97.0. Fresh resolution of the
same baselines fails during Leto 0.42.0 stencil compilation with the
`UnitScalar` bound error. The locked JSON includes private fields for
accurate constructibility checks. Forced patch-mode comparisons expose
three historical Dist API break classes and one FFT break class. The
tool infers a breaking release across 0.10.0 to 0.16.0 and skips
compatibility lints for that release classification. Against the
development baseline `b5131a13`, all 223 applicable patch checks pass
per crate.

Dist migrations use constructors, pass `MeshDeadlines` to TCP mesh
setup, and handle the collective `Result`. Custom communicators
provide the associated `Error` and return the new results.
[ADR 0075](../adr/0075-fallible-communicator-collectives.md#migration).
FFT callers handle the tensor and variable wrapper `Result` and satisfy
`FloatElement` for custom `FftScalar` implementations.

v0.17.11 carries the archived-lock verification into individual release
qualification. Publish the authorized Coeus dependency cohort before
Dist/FFT, then repeat the consumer against crates.io and reconcile
receipts. Keep the external mapping and collective-identity gates
open before promoting v0.18.
