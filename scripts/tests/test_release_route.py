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
CPU_PACKAGES = {
    "coeus-core", "coeus-cpu", "coeus-tensor", "coeus-sparse",
    "coeus-ops", "coeus-autograd", "coeus-nn", "coeus-optim",
}


@unittest.skipUnless(shutil.which("bash") and shutil.which("jq"), "needs Bash and jq")
class ReleaseRouteTests(unittest.TestCase):
    def run_route(
        self, event: str, tag: str = "", package: str = "", version: str = "",
    ) -> tuple[subprocess.CompletedProcess[str], dict[str, str]]:
        raw_cohort, script = re.search(
            r"^          MANUAL_COHORT: '([^']+)'\n"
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
                         VERSION=version, MANUAL_COHORT=raw_cohort, GITHUB_OUTPUT=str(output)),
                capture_output=True,
                text=True,
            )
            return result, dict(row.split("=", 1) for row in output.read_text().splitlines())

    def test_exact_manual_cohort_is_read_only_and_complete(self) -> None:
        result, route = self.run_route("workflow_dispatch", package="coeus-cpu-cohort", version="0.16.0")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(route["mode"], "manual-cohort")
        self.assertEqual(json.loads(route["cohort"]), dict.fromkeys(CPU_PACKAGES, "0.16.0"))
        validator = WORKFLOW.split("  validate-manual-cohort:\n")[1].split("\n\n", 1)[0]
        self.assertIn("contents: read", validator)
        self.assertNotIn("id-token:", validator)
        self.assertNotIn("crates-publish", validator)

    def test_wrong_manual_version_fails_closed(self) -> None:
        for version in ("", "0.15.0", "0.16.0-alpha.1", "0.16.1"):
            with self.subTest(version=version):
                result, route = self.run_route("workflow_dispatch", package="coeus-cpu-cohort", version=version)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(route, {})

    def test_neither_release_tags_nor_background_events_publish_manual_cohort(self) -> None:
        tags = [f"crate-{package}-v0.16.0" for package in sorted(CPU_PACKAGES)]
        results = [("release", tag) for tag in tags] + [("push", ""), ("schedule", ""), ("pull_request", "")]
        for event, tag in results:
            with self.subTest(event=event, tag=tag):
                result, route = self.run_route(event, tag)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(route, {"mode": "none"})
        triggers = WORKFLOW.split("\non:\n")[1].split("\n\n", 1)[0]
        self.assertNotRegex(triggers, r"(?m)^  (push|schedule|pull_request):")
        self.assertFalse((ROOT / ".github" / "workflows" / "validate-cpu-cohort.yml").exists())

    def test_existing_individual_paths_keep_their_scope(self) -> None:
        routes = [
            ("release", "crate-coeus-fft-v0.16.0", "", "", "individual"),
            ("release", "crate-coeus-core-v0.16.1", "", "", "individual"),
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
