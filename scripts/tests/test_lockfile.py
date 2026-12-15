"""Exercise lock resolution against real temporary Cargo workspaces."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import tarfile
import unittest
from pathlib import Path
from unittest import mock

SPEC = importlib.util.spec_from_file_location(
    "lockfile", Path(__file__).resolve().parents[1] / "lockfile.py"
)
assert SPEC is not None and SPEC.loader is not None
lockfile = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(lockfile)
CHECKOUT = Path(__file__).resolve().parents[2]
UNTRACKED_NAMES = frozenset({".git", "__pycache__"})


def entries_under(root: Path) -> set[Path]:
    """List every file and directory below `root`, relative to it.

    Git metadata and bytecode caches are skipped: git rewrites its own files
    and the interpreter its caches while tests run.
    """
    found: set[Path] = set()
    for directory, directories, files in os.walk(root):
        directories[:] = [name for name in directories if name not in UNTRACKED_NAMES]
        parent = Path(directory).relative_to(root)
        found.update(parent / name for name in (*directories, *files) if name not in UNTRACKED_NAMES)
    return found


class CargoResolutionTests(unittest.TestCase):
    checkout = CHECKOUT

    def setUp(self) -> None:
        self.entries_before = entries_under(self.checkout)
        self.observe_fixture_locations()
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.manifest = self.root / "Cargo.toml"
        self.manifest.write_text(
            '[package]\nname = "resolution-fixture"\nversion = "0.1.0"\n'
            'edition = "2024"\n[workspace]\nexclude = ["optional"]\n'
            '[dependencies]\noptional = { path = "optional", optional = true }\n',
            encoding="utf-8",
        )
        for directory in (self.root, self.root / "optional"):
            (directory / "src").mkdir(parents=True)
            (directory / "src" / "lib.rs").write_text(
                "//! Cargo resolution fixture.\n", encoding="utf-8"
            )
        (self.root / "optional" / "Cargo.toml").write_text(
            '[package]\nname = "optional"\nversion = "0.1.0"\nedition = "2024"\n',
            encoding="utf-8",
        )
        result = lockfile.run_outside_the_overlay(
            ["generate-lockfile", "--offline"], self.manifest
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_both_activation_graphs_accept_one_unchanged_lock(self) -> None:
        before = self.manifest.with_name("Cargo.lock").read_bytes()
        self.assertEqual(lockfile.check_resolution(self.manifest), 0)
        for activation, expected in (
            ([], {"resolution-fixture"}),
            (["--all-features"], {"resolution-fixture", "optional"}),
        ):
            result = lockfile.run_outside_the_overlay(
                ["metadata", "--offline", "--locked", "--format-version", "1", *activation],
                self.manifest,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            metadata = json.loads(result.stdout)
            names = {package["id"]: package["name"] for package in metadata["packages"]}
            active = {names[node["id"]] for node in metadata["resolve"]["nodes"]}
            self.assertEqual(active, expected)
        self.assertEqual(self.manifest.with_name("Cargo.lock").read_bytes(), before)

    def test_cold_git_cache_hydrates_without_changing_the_lock(self) -> None:
        # A local Git dependency exercises the same checkout/cache boundary as
        # hosted first-party dependencies without requiring a network service.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            dependency = root / "dependency"
            (dependency / "src").mkdir(parents=True)
            for name in ("Cargo.toml", "src/lib.rs"):
                (dependency / name).write_bytes((self.root / "optional" / name).read_bytes())
            for arguments in (
                ["git", "init", "-q", str(dependency)],
                ["git", "-C", str(dependency), "add", "Cargo.toml", "src/lib.rs"],
                ["git", "-C", str(dependency), "-c", "user.name=Coeus tests",
                 "-c", "user.email=tests@localhost", "commit", "-qm", "Add fixture dependency"],
            ):
                result = lockfile.run_command(arguments, timeout=10)
                self.assertEqual(result.returncode, 0, result.stderr)
            self.manifest.write_text(
                self.manifest.read_text(encoding="utf-8").replace(
                    'path = "optional"', f'git = "{dependency.as_uri()}"'
                ), encoding="utf-8",
            )
            previous = os.environ.get("CARGO_HOME")
            try:
                os.environ["CARGO_HOME"] = str(root / "producer-cache")
                result = lockfile.run_outside_the_overlay(["generate-lockfile"], self.manifest)
                self.assertEqual(result.returncode, 0, result.stderr)
                before = self.manifest.with_name("Cargo.lock").read_bytes()
                os.environ["CARGO_HOME"] = str(root / "consumer-cache")
                self.assertFalse(Path(os.environ["CARGO_HOME"]).exists())
                diagnostic = io.StringIO()
                with contextlib.redirect_stderr(diagnostic):
                    self.assertEqual(lockfile.check_cached_resolution(self.manifest), 1)
                self.assertIn("offline", diagnostic.getvalue())
                self.assertEqual(lockfile.check_resolution(self.manifest), 0)
                self.assertEqual(lockfile.check_cached_resolution(self.manifest), 0)
                self.assertEqual(self.manifest.with_name("Cargo.lock").read_bytes(), before)

                # A missing source must retain its acquisition error rather than
                # silently falling back to the old offline-only check.
                dependency.rename(root / "unavailable-dependency")
                os.environ["CARGO_HOME"] = str(root / "unavailable-cache")
                diagnostic = io.StringIO()
                with contextlib.redirect_stderr(diagnostic):
                    self.assertEqual(lockfile.check_resolution(self.manifest), 1)
                self.assertIn("locked dependency hydration failed", diagnostic.getvalue())
                self.assertIn(dependency.as_uri(), diagnostic.getvalue())
                self.assertEqual(self.manifest.with_name("Cargo.lock").read_bytes(), before)
            finally:
                if previous is None:
                    os.environ.pop("CARGO_HOME", None)
                else:
                    os.environ["CARGO_HOME"] = previous

    def test_stale_lock_is_rejected_then_stabilized_idempotently(self) -> None:
        path = self.manifest.with_name("Cargo.lock")
        before = path.read_bytes()
        self.manifest.write_text(
            self.manifest.read_text(encoding="utf-8").replace('version = "0.1.0"', 'version = "0.2.0"'),
            encoding="utf-8",
        )
        diagnostic = io.StringIO()
        with contextlib.redirect_stderr(diagnostic):
            self.assertEqual(lockfile.check_resolution(self.manifest), 1)
        self.assertIn("locked dependency hydration failed", diagnostic.getvalue())
        self.assertIn("lock file", diagnostic.getvalue())
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(lockfile.stabilize_resolution(self.manifest), 0)
        after = path.read_bytes()
        self.assertIn(b'version = "0.2.0"', after)
        self.assertEqual(lockfile.stabilize_resolution(self.manifest), 0)
        self.assertEqual(path.read_bytes(), after)

    def test_invalid_manifest_releases_its_drive_mapping(self) -> None:
        self.manifest.write_text("[package\n", encoding="utf-8")
        result = lockfile.run_outside_the_overlay(
            ["metadata", "--offline", "--format-version", "1"], self.manifest
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("unclosed table", result.stderr)
        if os.name == "nt":
            mappings = lockfile.run_command(["subst"], timeout=10)
            self.assertEqual(mappings.returncode, 0, mappings.stderr)
            self.assertNotIn(
                str(self.manifest.resolve().parent).casefold(), mappings.stdout.casefold()
            )

    @unittest.skipUnless(os.name == "nt", "subst mappings are Windows-specific")
    def test_cleanup_failure_preserves_the_cargo_failure(self) -> None:
        self.manifest.write_text("[package\n", encoding="utf-8")
        result = lockfile.run_outside_the_overlay(
            ["metadata", "--offline", "--format-version", "1"], self.manifest
        )
        self.assertNotEqual(result.returncode, 0)
        # Invalid drive syntax forces a real cleanup error without risking a
        # mapping that another task acquired after our command finished.
        drive = "invalid-drive"
        with self.assertRaises(RuntimeError) as failure:
            lockfile.remove_drive(drive, result)
        self.assertIn(f"cargo failed with status {result.returncode}", str(failure.exception))
        self.assertIn(result.stderr, str(failure.exception))
        self.assertIn(f"failed to remove repository drive {drive}", str(failure.exception))

    def test_uncached_optional_package_fails_only_all_features(self) -> None:
        # On Windows the temp directory can be an 8.3 short path; resolve()
        # expands it before the root is embedded in the file URLs below.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            index = root / "index"
            (index / "op" / "ti").mkdir(parents=True)
            archive = root / "downloads" / "optional" / "0.1.0" / "download"
            archive.parent.mkdir(parents=True)
            with tarfile.open(archive, "w:gz") as package:
                for name in ("Cargo.toml", "src/lib.rs"):
                    package.add(
                        self.root / "optional" / name,
                        arcname=f"optional-0.1.0/{name}",
                    )
            (index / "config.json").write_text(
                json.dumps({"dl": (root / "downloads").as_uri() + "/{crate}/{version}/download"}),
                encoding="utf-8",
            )
            (index / "op" / "ti" / "optional").write_text(
                json.dumps({
                    "name": "optional", "vers": "0.1.0", "deps": [],
                    "cksum": hashlib.sha256(archive.read_bytes()).hexdigest(),
                    "features": {}, "yanked": False,
                }) + "\n",
                encoding="utf-8",
            )
            for arguments in (
                ["git", "init", "-q", str(index)],
                ["git", "-C", str(index), "add", "config.json", "op/ti/optional"],
                ["git", "-C", str(index), "-c", "user.name=Coeus tests",
                 "-c", "user.email=tests@localhost", "commit", "-qm", "Add fixture index"],
            ):
                result = lockfile.run_command(arguments, timeout=10)
                self.assertEqual(result.returncode, 0, result.stderr)
            variables = {
                "CARGO_HOME": str(root / "cargo-home"),
                "CARGO_REGISTRIES_FIXTURE_INDEX": index.as_uri(),
            }
            previous = {name: os.environ.get(name) for name in variables}
            os.environ.update(variables)
            try:
                self.manifest.write_text(
                    self.manifest.read_text(encoding="utf-8").replace(
                        'path = "optional", optional = true',
                        'version = "0.1.0", registry = "fixture", optional = true',
                    ), encoding="utf-8",
                )
                result = lockfile.run_outside_the_overlay(["generate-lockfile"], self.manifest)
                self.assertEqual(result.returncode, 0, result.stderr)
                before = self.manifest.with_name("Cargo.lock").read_bytes()
                result = lockfile.run_outside_the_overlay(
                    ["metadata", "--offline", "--locked", "--format-version", "1"],
                    self.manifest,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                diagnostic = io.StringIO()
                with contextlib.redirect_stderr(diagnostic):
                    self.assertEqual(lockfile.check_cached_resolution(self.manifest), 1)
                self.assertIn("all features", diagnostic.getvalue())
                self.assertIn("failed to download `optional v0.1.0", diagnostic.getvalue())
                self.assertEqual(self.manifest.with_name("Cargo.lock").read_bytes(), before)
            finally:
                for name, value in previous.items():
                    if value is None:
                        os.environ.pop(name, None)
                    else:
                        os.environ[name] = value

    def observe_fixture_locations(self) -> None:
        """Record where each test creates temporary directories and runs cargo.

        Wrapping `tempfile.mkdtemp` sees every `TemporaryDirectory` made by
        name lookup in `tempfile`, whichever helper or alias asks for it, and
        records the path actually created. Wrapping `run_command` reads
        `CARGO_HOME` at each cargo spawn, so reassignments are all seen. Not
        seen: a name bound before the patch (`from tempfile import mkdtemp`),
        `mkstemp`, `NamedTemporaryFile`, and tests outside this class; the
        snapshot of the checkout taken in `setUp` sees what such a fixture
        leaves behind. The working directory is the checkout, as in the
        `ci.yml` step, so a relative `dir` resolves there.
        """
        self.fixture_roots: list[Path] = []
        self.cargo_homes: list[Path | None] = []
        real_mkdtemp, real_run_command = tempfile.mkdtemp, lockfile.run_command

        def mkdtemp(*arguments, **options):
            created = real_mkdtemp(*arguments, **options)
            self.fixture_roots.append(Path(os.fsdecode(created)).resolve())
            return created

        def run_command(arguments, **options):
            if arguments[0] == "cargo":
                home = os.environ.get("CARGO_HOME")
                base = Path(options.get("cwd") or os.getcwd())
                self.cargo_homes.append(None if home is None else (base / home).resolve())
            return real_run_command(arguments, **options)

        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.checkout)
        for module, name, wrapper in (
            (tempfile, "mkdtemp", mkdtemp),
            (lockfile, "run_command", run_command),
        ):
            patch = mock.patch.object(module, name, wrapper)
            patch.start()
            self.addCleanup(patch.stop)

    def assert_outside_the_checkout(self) -> None:
        for path in (*self.fixture_roots, *(h for h in self.cargo_homes if h is not None)):
            self.assertFalse(
                path.is_relative_to(self.checkout), f"{path} lies inside {self.checkout}"
            )

    def tearDown(self) -> None:
        # The patches are live only if setUp's own directory and cargo call were seen.
        self.assertIn(Path(self.directory.name).resolve(), self.fixture_roots)
        self.assertGreaterEqual(len(self.cargo_homes), 1)
        self.assert_outside_the_checkout()
        appeared = sorted(map(str, entries_under(self.checkout) - self.entries_before))
        self.assertEqual(appeared, [], f"entries appeared under {self.checkout}")

    def test_guard_rejects_paths_inside_the_checkout(self) -> None:
        for inside in (self.checkout / "scripts" / "tests", self.checkout):
            for observed in (self.fixture_roots, self.cargo_homes):
                observed.append(inside)
                with self.assertRaises(AssertionError):
                    self.assert_outside_the_checkout()
                observed.pop()

    def test_teardown_checks_what_the_guard_promises(self) -> None:
        # Each probe is a test of this class run against a throwaway checkout
        # holding a `tests` directory, so a tearDown that stops calling a check
        # lets the probe that trips it pass.
        def write_into_the_checkout(probe) -> None:
            (probe.checkout / "tests" / "left-behind").write_text("x", encoding="utf-8")

        def write_only_untracked_names(probe) -> None:
            (probe.checkout / "tests" / "__pycache__").mkdir()
            (probe.checkout / ".git").write_text("gitdir: elsewhere", encoding="utf-8")

        def record_a_root_inside_the_checkout(probe) -> None:
            probe.fixture_roots.append(probe.checkout / "fixture")

        for body, expected in (
            (lambda probe: None, None),
            (write_only_untracked_names, None),
            (write_into_the_checkout, "entries appeared under"),
            (record_a_root_inside_the_checkout, "lies inside"),
        ):
            with tempfile.TemporaryDirectory() as directory:
                (Path(directory) / "tests").mkdir()

                class Probe(CargoResolutionTests):
                    checkout = Path(directory).resolve()
                    test_probe = body

                result = unittest.TestResult()
                unittest.TestSuite([Probe("test_probe")]).run(result)
            self.assertEqual(result.errors, [])
            if expected is None:
                self.assertEqual(result.failures, [])
            else:
                self.assertEqual(len(result.failures), 1, expected)
                self.assertIn(expected, result.failures[0][1])


class PackageSourceTests(unittest.TestCase):
    """The flattened-lock signature: a source-less package outside the workspace."""

    MANIFESTS = {
        "Cargo.toml": (
            '[workspace]\nmembers = ["crates/a", "crates/b"]\n'
            '[workspace.package]\nversion = "0.16.0"\n'
        ),
        "crates/a/Cargo.toml": '[package]\nname = "a"\nversion.workspace = true\n',
        "crates/b/Cargo.toml": '[package]\nname = "b"\nversion = "0.12.0"\n',
    }
    MEMBERS = (
        '[[package]]\nname = "a"\nversion = "0.16.0"\n'
        '[[package]]\nname = "b"\nversion = "0.12.0"\n'
    )
    REGISTRY = 'source = "registry+https://github.com/rust-lang/crates.io-index"\n'

    def judge(self, lock: str) -> tuple[list[str], int, str]:
        external = lockfile.external_local_packages(lock, self.MANIFESTS.__getitem__)
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            status = lockfile.check_package_sources(lock, self.MANIFESTS.__getitem__)
        return external, status, stderr.getvalue()

    def test_registry_only_lock_is_accepted(self) -> None:
        lock = self.MEMBERS + '[[package]]\nname = "provider"\nversion = "0.13.3"\n' + self.REGISTRY
        self.assertEqual(self.judge(lock), ([], 0, ""))

    def test_git_sourced_provider_is_accepted(self) -> None:
        lock = self.MEMBERS + (
            '[[package]]\nname = "provider"\nversion = "0.1.0"\n'
            'source = "git+https://github.com/ryancinsight/provider.git#abc123"\n'
        )
        self.assertEqual(self.judge(lock), ([], 0, ""))

    def test_source_less_provider_is_rejected(self) -> None:
        lock = self.MEMBERS + '[[package]]\nname = "provider"\nversion = "0.13.3"\n'
        external, status, stderr = self.judge(lock)
        self.assertEqual(external, ["provider v0.13.3"])
        self.assertEqual(status, 1)
        self.assertIn("provider v0.13.3", stderr)

    def test_member_name_at_another_version_is_rejected(self) -> None:
        lock = self.MEMBERS + '[[package]]\nname = "a"\nversion = "0.15.0"\n'
        self.assertEqual(self.judge(lock)[:2], (["a v0.15.0"], 1))

    def test_unreadable_lock_is_an_error(self) -> None:
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            status = lockfile.check_package_sources("[[package]\n", self.MANIFESTS.__getitem__)
        self.assertEqual(status, 1)
        self.assertIn("could not be read", stderr.getvalue())

    def test_checkout_lock_has_only_member_local_packages(self) -> None:
        lock = (CHECKOUT / "Cargo.lock").read_text(encoding="utf-8")
        external = lockfile.external_local_packages(
            lock, lambda path: (CHECKOUT / path).read_text(encoding="utf-8")
        )
        self.assertEqual(external, [])


class CommandDeadlineTests(unittest.TestCase):
    def test_blocked_child_is_terminated_at_its_deadline(self) -> None:
        result = lockfile.run_command(
            [sys.executable, "-c", "import threading; threading.Event().wait()"],
            timeout=1,
        )
        self.assertEqual(result.returncode, 124)
        self.assertIn("command exceeded 1s", result.stderr)


if __name__ == "__main__":
    unittest.main()
