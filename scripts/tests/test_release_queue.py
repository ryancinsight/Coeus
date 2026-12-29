"""Exercise automatic publication decisions without credentials or uploads."""
import json
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from scripts import release_queue as q
from scripts.tests.test_release_route import CPU_COHORT, WORKFLOW


class ReleaseQueue(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.packages = {p["name"]: p for p in json.loads(subprocess.check_output(
            ["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"],
            cwd=Path(__file__).resolve().parents[2]))["packages"]}

    def setUp(self):
        self.checks = [{"name": name, "app": {"id": 15368}, "conclusion": "success"}
                       for name in (*q.CHECKS, *q.PARITY)]
        self.states = {n: "pending" for n in (*CPU_COHORT, *q.DEVICES)}
        self.states.update({"coeus-core": "current", q.PROVIDER: "new"})

    def choose(self, cpu=CPU_COHORT):
        return q.choose(self.packages, cpu, self.checks, lambda n, v: self.states.get(n, "current"))

    def test_full_dependency_order_and_first_upload(self):
        stage, batch = self.choose()
        self.assertEqual(stage, "cpu")
        self.assertEqual(list(batch), list(CPU_COHORT)[1:])
        self.states.update(dict.fromkeys(batch, "current"))
        self.assertEqual(self.choose(), ("bootstrap", {q.PROVIDER: self.packages[q.PROVIDER]["version"]}))
        self.states[q.PROVIDER] = "pending"
        self.assertEqual(self.choose()[0], "provider")
        self.states[q.PROVIDER] = "current"
        self.assertEqual(list(self.choose()[1]), ["coeus-wgpu", "coeus-metal"])
        for name in q.HARDWARE.values():
            self.checks.append({"name": name, "app": {"id": 15368}, "conclusion": "skipped"})
        self.assertEqual(len(self.choose()[1]), 2)
        for name in q.HARDWARE.values():
            self.checks.append({"name": name, "app": {"id": 15368}, "conclusion": "success"})
        self.assertEqual(tuple(self.choose()[1]), q.DEVICES)
        self.states.update(dict.fromkeys(q.DEVICES, "current"))
        self.assertEqual(self.choose(), ("idle", {}))

    def test_omitted_unregistered_and_failed_checks(self):
        self.checks[0]["conclusion"] = "failure"
        self.assertEqual(self.choose(), ("wait", {}))
        with self.assertRaisesRegex(ValueError, "omitted"):
            self.choose({k: v for k, v in CPU_COHORT.items() if k != "coeus-tensor"})
        self.states["coeus-spatial"] = "new"
        with self.assertRaisesRegex(ValueError, "coeus-spatial"):
            self.choose()

    def test_outage_is_not_first_publication(self):
        with patch("urllib.request.urlopen", side_effect=HTTPError("url", 503, "", {}, None)):
            with self.assertRaises(HTTPError):
                q.state(q.PROVIDER, "0.44.0")

    def test_credential_scope(self):
        before, upload = WORKFLOW.split("  release-qualified:")
        self.assertNotIn("COEUS_ACCELERATOR_BOOTSTRAP_TOKEN", before)
        self.assertEqual(upload.count("COEUS_ACCELERATOR_BOOTSTRAP_TOKEN"), 1)
        self.assertIn("needs.automatic.outputs.stage != 'bootstrap'", upload)
        self.assertIn("needs.automatic.outputs.stage == 'bootstrap'", upload)
        self.assertIn('test "$BATCH" = "$COHORT"', upload)
