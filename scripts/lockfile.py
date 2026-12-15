#!/usr/bin/env python3
"""Check or regenerate Cargo.lock outside the Atlas dependency overlay.

The stack overlay redirects first-party dependencies to local checkouts. A lock
written there records them as source-less local packages, which CI cannot
resolve. In a standalone workspace only the declared workspace members may
appear without a registry or git source; that invariant holds whether the
first-party providers come from git or, as on the Eunomia 0.13 cohort, all
from crates.io. Cargo runs from a neutral directory here; Windows also maps
the repository to a temporary drive root, which is removed before each
invocation returns.

Checks first fetch locked dependencies, then resolve default and all-feature
activation offline under --locked. Fetching permits a cold Cargo cache without
changing the committed dependency selection.
Regeneration resolves both activation sets until a bounded full pass leaves the
lock unchanged, then checks both under --locked. Missing cached dependencies,
network failures, and incompatible source requirements retain Cargo's original
diagnostic; they are not classified as lock staleness without evidence.

Usage:
    scripts/lockfile.py --check
    scripts/lockfile.py --check-staged
    scripts/lockfile.py --regenerate
"""

from __future__ import annotations

import argparse
import ctypes
import os
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Callable
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parent.parent
LOCKFILE = REPOSITORY / "Cargo.lock"
MANIFEST = REPOSITORY / "Cargo.toml"

# Metadata performs resolution rather than compilation. The deadline bounds a
# blocked registry/file-cache acquisition as well as network access.
RESOLUTION_TIMEOUT_SECONDS = 60
LOCAL_COMMAND_TIMEOUT_SECONDS = 10
ACTIVATIONS = ((), ("--all-features",))
# Allow one pass per activation and a final stability check. Non-convergence
# remains an error rather than silently accepting the final written lock.
RESOLUTION_PASSES = len(ACTIVATIONS) + 1


def run_command(
    arguments: list[str], *, cwd: str | None = None, timeout: int
) -> subprocess.CompletedProcess[str]:
    """Capture a bounded command, preserving failures for the caller."""
    try:
        return subprocess.run(
            arguments,
            cwd=cwd,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as error:
        diagnostic = error.stderr or ""
        if isinstance(diagnostic, bytes):
            diagnostic = diagnostic.decode("utf-8", errors="replace")
        return subprocess.CompletedProcess(
            arguments, 124, "", f"command exceeded {timeout}s: {arguments!r}\n{diagnostic}"
        )
    except OSError as error:
        return subprocess.CompletedProcess(arguments, 1, "", str(error))


def run_outside_the_overlay(
    arguments: list[str], manifest: Path | None = None
) -> subprocess.CompletedProcess[str]:
    """Run cargo with a working directory outside the stack root.

    Cargo resolves `.cargo/config.toml` by walking up from the workspace root
    as well as the working directory. On Windows, an absolute manifest path
    therefore still finds the Atlas overlay even when Cargo is launched from a
    neutral temporary directory. A temporary drive mapping makes the
    repository itself the filesystem root for this invocation, so only the
    repository's own configuration remains visible.
    """
    manifest = MANIFEST if manifest is None else manifest.resolve()
    with tempfile.TemporaryDirectory() as neutral_directory:
        drive = unused_windows_drive()
        if drive is not None:
            mapped = run_command(
                ["subst", drive, str(manifest.parent)],
                timeout=LOCAL_COMMAND_TIMEOUT_SECONDS,
            )
            if mapped.returncode != 0:
                return subprocess.CompletedProcess(
                    ["cargo", *arguments],
                    mapped.returncode,
                    mapped.stdout,
                    f"failed to map repository drive {drive}: {mapped.stderr}",
                )
            manifest = Path(f"{drive}\\{manifest.name}")
        completed = None
        try:
            completed = run_command(
                ["cargo", *arguments, "--manifest-path", str(manifest)],
                cwd=neutral_directory,
                timeout=RESOLUTION_TIMEOUT_SECONDS,
            )
        finally:
            if drive is not None:
                remove_drive(drive, completed)
        return completed


def remove_drive(
    drive: str, completed: subprocess.CompletedProcess[str] | None
) -> None:
    """Remove a mapping without losing a preceding command failure."""
    cleanup = run_command(["subst", drive, "/d"], timeout=LOCAL_COMMAND_TIMEOUT_SECONDS)
    if cleanup.returncode != 0:
        diagnostic = f"failed to remove repository drive {drive}: {cleanup.stderr}"
        if completed is not None and completed.returncode != 0:
            diagnostic = (
                f"cargo failed with status {completed.returncode}:\n"
                f"{completed.stderr}\n{diagnostic}"
            )
        raise RuntimeError(diagnostic)


def unused_windows_drive() -> str | None:
    """Return an unused Windows drive root, or ``None`` on other hosts."""
    if os.name != "nt":
        return None

    drive_mask = ctypes.windll.kernel32.GetLogicalDrives()
    for index in range(25, 2, -1):
        if drive_mask & (1 << index) == 0:
            return f"{chr(ord('A') + index)}:"
    raise RuntimeError("no unused Windows drive is available for overlay isolation")


def check_resolution(manifest: Path | None = None) -> int:
    """Hydrate the committed dependency graph before checking both activations."""
    completed = run_outside_the_overlay(["fetch", "--locked"], manifest)
    if completed.returncode != 0:
        print(
            "error: locked dependency hydration failed.\n"
            f"cargo said:\n{completed.stderr.strip()}",
            file=sys.stderr,
        )
        return 1
    return check_cached_resolution(manifest)


def check_cached_resolution(manifest: Path | None = None) -> int:
    """Require both gate activation sets to accept the existing lock offline."""
    for activation in ACTIVATIONS:
        completed = run_outside_the_overlay(
            ["metadata", "--locked", "--offline", "--format-version", "1", *activation],
            manifest,
        )
        if completed.returncode != 0:
            mode = "all features" if activation else "default features"
            print(
                f"error: locked offline resolution failed for {mode}.\n"
                f"cargo said:\n{completed.stderr.strip()}",
                file=sys.stderr,
            )
            return 1
    return 0


def stabilize_resolution(manifest: Path) -> int:
    """Resolve every gate activation until a complete pass leaves the lock unchanged."""
    lockfile = manifest.with_name("Cargo.lock")
    for _ in range(RESOLUTION_PASSES):
        before = lockfile.read_bytes()
        for activation in ACTIVATIONS:
            completed = run_outside_the_overlay(
                ["metadata", "--format-version", "1", *activation], manifest
            )
            if completed.returncode != 0:
                mode = "all features" if activation else "default features"
                print(
                    f"error: resolution failed for {mode}:\n{completed.stderr.strip()}",
                    file=sys.stderr,
                )
                return 1
        if lockfile.read_bytes() == before:
            return check_cached_resolution(manifest)
    print(
        f"error: Cargo.lock changed after each of {RESOLUTION_PASSES} activation passes",
        file=sys.stderr,
    )
    return 1


def external_local_packages(
    lock_text: str, read_manifest: Callable[[str], str]
) -> list[str]:
    """Return source-less lock packages that are not workspace members.

    `read_manifest` maps a repository-relative manifest path to its text, so
    the same rule judges the working tree and the index.
    """
    workspace = tomllib.loads(read_manifest("Cargo.toml"))["workspace"]
    members = set()
    for member in workspace["members"]:
        package = tomllib.loads(read_manifest(f"{member}/Cargo.toml"))["package"]
        version = package["version"]
        if version == {"workspace": True}:
            version = workspace["package"]["version"]
        members.add((package["name"], version))

    return sorted(
        f"{package['name']} v{package['version']}"
        for package in tomllib.loads(lock_text).get("package", [])
        if "source" not in package
        and (package["name"], package["version"]) not in members
    )


def check_package_sources(lock_text: str, read_manifest: Callable[[str], str]) -> int:
    """Reject a lock that resolves anything outside the workspace to a local path."""
    try:
        external = external_local_packages(lock_text, read_manifest)
    except (KeyError, tomllib.TOMLDecodeError) as error:
        print(f"error: Cargo.lock or a manifest could not be read: {error!r}", file=sys.stderr)
        return 1
    if not external:
        return 0
    print(
        "error: Cargo.lock resolves packages outside this workspace to local\n"
        "paths: " + ", ".join(external) + ".\n"
        "\n"
        "A cargo command run against a tree under the Atlas stack root rewrote\n"
        "it with the overlay active. CI has no overlay and will fail every\n"
        "--locked job.\n"
        "\n"
        "Fix: scripts/lockfile.py --regenerate, then stage the result.",
        file=sys.stderr,
    )
    return 1


def check() -> int:
    if not LOCKFILE.is_file():
        print(f"error: {LOCKFILE} does not exist", file=sys.stderr)
        return 1

    if check_package_sources(
        LOCKFILE.read_text(encoding="utf-8"),
        lambda path: (REPOSITORY / path).read_text(encoding="utf-8"),
    ):
        return 1

    if check_resolution() != 0:
        return 1

    print("Cargo.lock resolves under --locked; only workspace members are local.")
    return 0


def check_staged() -> int:
    """Structural check of the *staged* `Cargo.lock`, for use from `pre-commit`.

    Deliberately does not run cargo. A pre-commit hook has to be fast enough that
    nobody reaches for `--no-verify`, and the flattened lock has an unmistakable
    signature -- a source-less package that is not a workspace member -- that
    reading the staged lock and manifests settles instantly. Staleness, the
    other failure `--check` detects, needs real resolution and stays a pre-push
    concern.

    Checking the *staged blobs* rather than the working files is the point: the
    working copy may already have been repaired while the poisoned version sits
    in the index, and it is the index that becomes the commit.
    """
    staged = run_command(
        ["git", "diff", "--cached", "--name-only", "--", "Cargo.lock"],
        timeout=LOCAL_COMMAND_TIMEOUT_SECONDS,
    )
    if staged.returncode != 0:
        print(f"error: staged paths could not be read:\n{staged.stderr}", file=sys.stderr)
        return 1
    if not staged.stdout.strip():
        return 0

    def index_file(path: str) -> str:
        blob = run_command(["git", "show", f":{path}"], timeout=LOCAL_COMMAND_TIMEOUT_SECONDS)
        if blob.returncode != 0:
            raise RuntimeError(f"staged {path} could not be read:\n{blob.stderr}")
        return blob.stdout

    return check_package_sources(index_file("Cargo.lock"), index_file)


def regenerate() -> int:
    completed = run_outside_the_overlay(["generate-lockfile"])
    if completed.returncode != 0:
        print(f"error: regeneration failed:\n{completed.stderr.strip()}", file=sys.stderr)
        return 1
    if stabilize_resolution(MANIFEST) != 0:
        return 1
    print("Cargo.lock regenerated outside the overlay for default and all features.")
    return check()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="verify the committed lock")
    mode.add_argument("--regenerate", action="store_true", help="rewrite the lock correctly")
    mode.add_argument(
        "--check-staged",
        action="store_true",
        help="fast structural check of the staged lock, for pre-commit",
    )
    arguments = parser.parse_args()
    if arguments.regenerate:
        return regenerate()
    if arguments.check_staged:
        return check_staged()
    return check()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1) from error
