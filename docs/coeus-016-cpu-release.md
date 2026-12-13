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
