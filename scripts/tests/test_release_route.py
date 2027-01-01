"""Execute the workflow's release dispatcher under actual Bash and jq."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import textwrap
import unittest


ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = (ROOT / ".github" / "workflows" / "rust-release.yml").read_text()
CPU_COHORT = {
    "coeus-core": "0.17.2", "coeus-cpu": "0.45.1", "coeus-tensor": "0.45.1",
    "coeus-sparse": "0.45.1", "coeus-ops": "0.45.1", "coeus-autograd": "0.45.2",
    "coeus-nn": "0.46.4", "coeus-optim": "0.45.1",
}
CPU_PACKAGES = set(CPU_COHORT)
# The dispatch names the batch by its release line, the highest member version.
CPU_LINE = "0.46.4"


@unittest.skipUnless(shutil.which("bash") and shutil.which("jq"), "needs Bash and jq")
class ReleaseRouteTests(unittest.TestCase):
    def run_route(
        self, event: str, tag: str = "", package: str = "", version: str = "",
        publish_sha: str = "", ref: str = "refs/heads/main",
    ) -> tuple[subprocess.CompletedProcess[str], dict[str, str]]:
        raw_cohort, script = re.search(
            r"^          MANUAL_COHORT: &cpu '([^']+)'\n"
            r"        run: \|\n((?:          [^\n]*\n)+)",
            WORKFLOW,
            re.MULTILINE,
        ).groups()
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "output"
            output.touch()
            result = subprocess.run(
                ["bash", "-c", textwrap.dedent(script)],
                env=dict(os.environ, EVENT=event, TAG=tag, PACKAGE=package,
                         VERSION=version, PUBLISH_SHA=publish_sha, GITHUB_REF=ref,
                         GITHUB_SHA="a" * 40, MANUAL_COHORT=raw_cohort, GITHUB_OUTPUT=str(output)),
                capture_output=True,
                text=True,
            )
            return result, dict(row.split("=", 1) for row in output.read_text().splitlines())

    def test_planned_versions_match_workspace_and_prerequisite_order(self) -> None:
        metadata = json.loads(subprocess.check_output(
            ["cargo", "metadata", "--no-deps", "--locked", "--format-version=1"],
            cwd=ROOT,
        ))
        packages = {entry["name"]: entry for entry in metadata["packages"]}
        seen = set()
        for name, version in CPU_COHORT.items():
            package = packages[name]
            self.assertEqual(package["version"], version, name)
            for dependency in package["dependencies"]:
                if dependency["kind"] == "dev" or dependency["name"] not in CPU_COHORT:
                    continue
                self.assertIn(dependency["name"], seen, name)
            seen.add(name)

    def test_exact_manual_cohort_is_read_only_and_complete(self) -> None:
        result, route = self.run_route("workflow_dispatch", package="coeus-cpu-cohort", version=CPU_LINE)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(route["mode"], "manual-cohort")
        self.assertEqual(json.loads(route["cohort"]), CPU_COHORT)
        validator = WORKFLOW.split("  validate-manual-cohort:\n")[1].split("\n\n", 1)[0]
        self.assertIn("contents: read", validator)
        self.assertNotIn("id-token:", validator)
        self.assertNotIn("crates-publish", validator)

    def test_publication_needs_matching_main_revision_and_complete_gate(self) -> None:
        sha = "a" * 40
        args = ("workflow_dispatch", "", "coeus-cpu-cohort", CPU_LINE)
        for ref, request in [("refs/heads/topic", sha), ("refs/tags/main", sha),
                             ("refs/heads/main", "b" * 40), ("refs/heads/main", sha[:7])]:
            result, route = self.run_route(*args, publish_sha=request, ref=ref)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(route, {})
        result, route = self.run_route(*args, publish_sha=sha)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(route["mode"], "manual-cohort")
        self.assertEqual(route["authorized"], "true")
        self.assertEqual(list(json.loads(route["cohort"])), [
            "coeus-core", "coeus-cpu", "coeus-tensor", "coeus-sparse",
            "coeus-ops", "coeus-autograd", "coeus-nn", "coeus-optim",
        ])
        job = WORKFLOW.split("  publish-cpu-cohort:\n")[1].split("\n\n", 1)[0]
        self.assertIn("needs: [route, validate-manual-cohort]", job)
        self.assertIn("needs.route.outputs.authorized == 'true'", job)
        self.assertIn("environment: crates-io", job)
        result, route = self.run_route(*args)
        self.assertNotIn("authorized", route)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_wrong_manual_version_fails_closed(self) -> None:
        # 0.16.2 is a member's version but not the batch's line.
        for version in ("", "0.16.0", "0.45.0-alpha.1", "0.16.1", "0.16.2", "0.17.0", "0.18.0", "0.19.0", "0.20.0", "0.21.0", "0.22.0", "0.23.0", "0.24.0", "0.25.0", "0.26.0", "0.27.0", "0.28.0", "0.29.0", "0.30.0", "0.30.1", "0.31.0", "0.32.0", "0.32.1", "0.33.0", "0.33.1", "0.34.0", "0.34.1", "0.35.0", "0.36.0", "0.36.1", "0.37.0", "0.38.0", "0.39.0", "0.40.0", "0.41.0", "0.42.0", "0.42.2", "0.43.0", "0.44.0", "0.45.0", "0.45.1", "0.45.2", "0.46.0", "0.46.1", "0.46.2", "0.46.3", "0.46.5"):
            with self.subTest(version=version):
                result, route = self.run_route("workflow_dispatch", package="coeus-cpu-cohort", version=version)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(route, {})

    def test_neither_release_tags_nor_background_events_publish_manual_cohort(self) -> None:
        tags = [f"crate-{package}-v{version}" for package, version in sorted(CPU_COHORT.items())]
        results = [("release", tag) for tag in tags] + [("push", ""), ("schedule", ""), ("pull_request", "")]
        for event, tag in results:
            with self.subTest(event=event, tag=tag):
                result, route = self.run_route(event, tag)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(route, {"mode": "none"})
        triggers = WORKFLOW.split("\non:\n")[1].split("\n\n", 1)[0]
        self.assertIn("  push:\n    branches: [main]", triggers)
        self.assertIn("  schedule:", triggers)
        self.assertNotIn("  pull_request:", triggers)
        self.assertIn("needs.check-registered.result == 'success'", WORKFLOW)
        self.assertIn("needs.check-first.result == 'success'", WORKFLOW)
        self.assertFalse((ROOT / ".github" / "workflows" / "validate-cpu-cohort.yml").exists())

    def test_existing_individual_paths_keep_their_scope(self) -> None:
        routes = [
            ("release", "crate-coeus-fft-v0.16.0", "", "", "individual"),
            ("release", "crate-coeus-core-v0.16.3", "", "", "individual"),
            ("release", "crate-coeus-ops-v0.16.0", "", "", "individual"),
            ("release", "coeus-fft-v0.16.0", "", "", "none"),
            ("workflow_dispatch", "", "coeus-core", "0.16.0", "individual"),
        ]
        for event, tag, package, version, expected in routes:
            with self.subTest(event=event, tag=tag, package=package):
                result, route = self.run_route(event, tag, package, version)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(route, {"mode": expected})
        publish = WORKFLOW.split("\n  publish:\n")[1]
        self.assertIn("needs: [route, semver]", publish)
        self.assertIn("if: needs.route.outputs.mode == 'individual'", publish)
