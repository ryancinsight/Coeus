"""Upload the authorized, already validated CPU cohort in prerequisite order."""

import hashlib
import io
import json
import os
import subprocess
import tarfile
import time
import sys
import tomllib
from pathlib import Path, PurePosixPath

try:
    import release_queue
except ModuleNotFoundError:
    from scripts import release_queue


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


def inspect_archive(data: bytes, name: str, version: str, sha: str) -> tuple[str, int]:
    root = f"{name}-{version}"
    digest = hashlib.sha256(data).hexdigest()
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        members = archive.getmembers()
        paths = [PurePosixPath(member.name) for member in members]
        if (not members or len(paths) != len(set(paths)) or
                any(path.is_absolute() or ".." in path.parts or
                    not path.parts or path.parts[0] != root for path in paths)):
            raise ValueError(f"{root}: invalid package file inventory")
        required = {
            PurePosixPath(root, ".cargo_vcs_info.json"),
            PurePosixPath(root, "Cargo.toml"),
            PurePosixPath(root, "Cargo.toml.orig"),
        }
        if not required.issubset(paths):
            raise ValueError(f"{root}: incomplete package file inventory")
        manifest_file = archive.extractfile(f"{root}/Cargo.toml")
        receipt_file = archive.extractfile(f"{root}/.cargo_vcs_info.json")
        if manifest_file is None or receipt_file is None:
            raise ValueError(f"{root}: missing package identity")
        package = tomllib.loads(manifest_file.read().decode())["package"]
        source = json.load(receipt_file)["git"]
    if package.get("name") != name or package.get("version") != version:
        raise ValueError(f"{root}: unexpected package identity {package}")
    if source.get("dirty") or source.get("sha1") != sha:
        raise ValueError(f"{root}: unexpected source {source}")
    return digest, len(members)


def verify(name: str, version: str, sha: str, entry: dict) -> None:
    root = f"{name}-{version}"
    data = fetch(f"https://static.crates.io/crates/{name}/{root}.crate")
    digest, count = inspect_archive(data, name, version, sha)
    if entry["yanked"] or digest != entry["cksum"]:
        raise ValueError(f"{root}: yanked or checksum mismatch")
    print(
        f"Verified {root} at {sha} with SHA-256 {digest} ({count} files)",
        flush=True,
    )


def verify_local_package(name: str, version: str, sha: str) -> None:
    metadata = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"],
        text=True,
    ))
    archive = Path(metadata["target_directory"]) / "package" / f"{name}-{version}.crate"
    if not archive.is_file():
        raise ValueError(f"missing exact package archive {archive}")
    digest, count = inspect_archive(archive.read_bytes(), name, version, sha)
    print(
        f"Verified local {name}-{version} at {sha} with SHA-256 {digest} "
        f"({count} files): {archive}",
        flush=True,
    )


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
    if sys.argv[1:2] == ["--check-package"]:
        if len(sys.argv) != 4:
            raise SystemExit("usage: publish_cpu.py --check-package NAME VERSION")
        verify_local_package(sys.argv[2], sys.argv[3], os.environ["GITHUB_SHA"])
    else:
        publish()
