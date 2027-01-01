"""Exercise automatic publication decisions without credentials or uploads."""
import hashlib
import io
import json
import subprocess
import tarfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from scripts import publish_cpu as publisher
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
        return q.choose(
            self.packages,
            cpu,
            self.checks,
            lambda n, v, source=None, checksum=None: self.states.get(n, "current"),
            qualified_sha="f" * 40,
        )

    def test_reject_unreviewed_accelerator_versions_before_lookup(self):
        for name in (q.PROVIDER, *q.DEVICES):
            for version in ("0.45.0", "0.45.1" if name == "coeus-metal" else "0.45.2",
                            "0.45.3", "0.46.0"):
                with self.subTest(name=name, version=version):
                    packages = dict(self.packages)
                    packages[name] = dict(packages[name], version=version)
                    with self.assertRaisesRegex(ValueError, "inconsistent accelerator"):
                        q.choose(packages, CPU_COHORT, self.checks, self.fail)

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

    def test_every_current_prerequisite_requires_its_expected_receipt(self):
        self.states.update(dict.fromkeys(CPU_COHORT, "current"))
        calls = []

        def lookup(name, version, source=None, checksum=None):
            calls.append((name, version, source, checksum))
            return self.states.get(name, "current")

        self.assertEqual(
            q.choose(
                self.packages,
                CPU_COHORT,
                self.checks,
                lookup,
                qualified_sha="f" * 40,
            )[0],
            "bootstrap",
        )
        expected = {(name, version): (checksum, source)
                    for (name, version), (checksum, source) in q.RECEIPTS.items()}
        for name, version in CPU_COHORT.items():
            checksum, source = expected.get((name, version), (None, "f" * 40))
            self.assertIn(
                (name, version, source, checksum),
                calls,
            )

        for name in ("coeus-cpu", "coeus-metal"):
            self.assertIn((name, "0.45.2", "f" * 40, None), calls)

        def bad_receipt(name, version, source=None, checksum=None):
            if name == "coeus-tensor" and source is not None:
                raise ValueError("incorrect prerequisite receipt")
            return self.states.get(name, "current")

        with self.assertRaisesRegex(ValueError, "incorrect prerequisite receipt"):
            q.choose(
                self.packages,
                CPU_COHORT,
                self.checks,
                bad_receipt,
                qualified_sha="f" * 40,
            )

    def test_published_line_keeps_its_landed_source(self):
        # Published packages stay bound to the commit that built them.
        # Neither an unrelated PR revision nor a newer patch can supply it.
        source = "e2b21b28551e1f8cc1f3b0c4145904fe970812bc"
        published = {
            ("coeus-accelerator", "0.45.1"),
            ("coeus-autograd", "0.45.2"),
            ("coeus-core", "0.17.1"),
            ("coeus-cpu", "0.45.1"),
            ("coeus-metal", "0.45.1"),
            ("coeus-nn", "0.46.1"),
            ("coeus-ops", "0.45.1"),
            ("coeus-optim", "0.45.1"),
            ("coeus-sparse", "0.45.1"),
            ("coeus-tensor", "0.45.1"),
            ("coeus-wgpu", "0.45.1"),
        }
        self.assertEqual({key for key, (_, sha) in q.RECEIPTS.items() if sha == source}, published)
        for key in published:
            self.assertRegex(q.RECEIPTS[key][0], r"^[0-9a-f]{64}$")

    def test_retained_archive_checks_inventory_identity_and_source(self):
        name, version, sha = "coeus-accelerator", "0.45.0", "a" * 40
        root = f"{name}-{version}"
        files = {
            f"{root}/.cargo_vcs_info.json":
                json.dumps({"git": {"sha1": sha, "dirty": False}}).encode(),
            f"{root}/Cargo.toml":
                f'[package]\nname = "{name}"\nversion = "{version}"\n'.encode(),
            f"{root}/Cargo.toml.orig":
                f'[package]\nname = "{name}"\nversion = "{version}"\n'.encode(),
            f"{root}/src/lib.rs": b"",
        }
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
            for path, data in files.items():
                member = tarfile.TarInfo(path)
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))
        data = buffer.getvalue()
        digest, count = publisher.inspect_archive(data, name, version, sha)
        self.assertEqual(digest, hashlib.sha256(data).hexdigest())
        self.assertEqual(count, len(files))
        with self.assertRaisesRegex(ValueError, "unexpected source"):
            publisher.inspect_archive(data, name, version, "b" * 40)
        with self.assertRaisesRegex(ValueError, "invalid package file inventory"):
            publisher.inspect_archive(data, "coeus-wgpu", version, sha)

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
