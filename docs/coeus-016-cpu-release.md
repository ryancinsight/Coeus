# Coeus 0.16.0 CPU release procedure

The Rust CPU batch uses Cargo on the release workstation. The GitHub
workflow does not upload this batch on pushes, schedules, or matching
`crate-<package>-v0.16.0` release events. The separate GitHub Release
route for other crate versions and the individual dry-run route are
unchanged.

Before uploading any crate, run the **Crates.io Release** workflow
against the candidate, and again against the exact landed commit:
`package=coeus-cpu-cohort`, `version=0.16.0`. Confirm the source commit
and successful read-only plan and API checks for all eight packages.
This dispatch is a pre-upload check only. Once any package is visible
in the registry, a fresh full-batch validation must reject that partial
or already published batch; use the original successful run and the
registry receipts to reconcile it instead.

Publish only from the verified clean landed commit, using the committed
lockfile. Publish prerequisites before dependents: core, CPU, tensor,
sparse, ops, autograd, then NN and optim. After each upload, verify the
crates.io index version and checksum against the downloaded archive, and
the archive's VCS metadata against that landed commit. On interruption,
verify already indexed versions before attempting further uploads. Do not
replace or yank an existing package as part of this procedure.

The batch does not publish GPU crates, Python wheels, or deployments.
