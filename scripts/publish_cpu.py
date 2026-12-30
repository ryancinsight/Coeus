"""Upload the authorized, already validated CPU cohort in prerequisite order."""

import hashlib
import io
import json
import os
import subprocess
import tarfile
import time
import sys
import release_queue


def fetch(url: str) -> bytes:
    return subprocess.check_output(
        ["curl", "--fail", "--silent", "--show-error", "--max-time", "30",
         "--retry", "3", url], timeout=150,
    )


def indexed(name: str, version: str) -> dict | None:
    entries = [json.loads(line) for line in fetch(
        f"https://index.crates.io/co/eu/{name}"
    ).splitlines()]
    if not entries or any(row["name"] != name for row in entries):
        raise ValueError(f"unexpected crates.io index for {name}")
    return next((row for row in entries if row["vers"] == version), None)


def verify(name: str, version: str, sha: str, entry: dict) -> None:
    root = f"{name}-{version}"
    data = fetch(f"https://static.crates.io/crates/{name}/{root}.crate")
    digest = hashlib.sha256(data).hexdigest()
    if entry["yanked"] or digest != entry["cksum"]:
        raise ValueError(f"{root}: yanked or checksum mismatch")
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        source = json.load(archive.extractfile(f"{root}/.cargo_vcs_info.json"))["git"]
    if source.get("dirty") or source["sha1"] != sha:
        raise ValueError(f"{root}: unexpected source {source}")
    print(f"Verified {root} at {sha} with SHA-256 {digest}", flush=True)


def publish() -> None:
    sha = os.environ["GITHUB_SHA"]
    cohort = json.loads(os.environ["COHORT"])
    if not cohort or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() != sha:
        raise ValueError("expected a validated cohort and the dispatched revision")
    first = sys.argv[1:] == ["--first-accelerator"]
    if first and (list(cohort) != [release_queue.PROVIDER] or
                  release_queue.state(release_queue.PROVIDER, cohort[release_queue.PROVIDER]) != "new"):
        raise ValueError("first upload is restricted to an unregistered coeus-accelerator")
    # A failed job may resume only through the original full-batch gate.
    # Verify every indexed prerequisite again before advancing past it.
    for name, version in cohort.items():
        entry = None if first else indexed(name, version)
        if entry is None:
            if subprocess.check_output(["git", "status", "--porcelain"]):
                raise ValueError("dirty release checkout")
            subprocess.run(["cargo", "publish", "--registry", "crates-io", "--locked",
                            "-p", f"{name}@{version}"], check=True, timeout=900)
            for _ in range(30):
                if first and release_queue.state(name, version) == "new":
                    time.sleep(4)
                    continue
                entry = indexed(name, version)
                if entry is not None:
                    break
                time.sleep(4)
            if entry is None:
                raise TimeoutError(f"no registry receipt for {name} {version}")
        verify(name, version, sha, entry)


if __name__ == "__main__":
    publish()
