"""Choose one dependency layer for the reviewed Coeus release line."""
import hashlib
import io
import json
import os
import subprocess
import tarfile
import urllib.error
import urllib.request
from pathlib import Path

PROVIDER = "coeus-accelerator"
# Metal changes its NN test manifest independently of the provider (#868).
# Bind each device to the reviewed patch before looking up release receipts.
DEVICE_VERSIONS = {
    "coeus-wgpu": "0.45.1",
    "coeus-metal": "0.45.2",
    "coeus-cuda": "0.45.1",
    "coeus-rocm": "0.45.1",
}
DEVICES = tuple(DEVICE_VERSIONS)
HARDWARE = {"coeus-cuda": "CUDA Coeus required-device contracts",
            "coeus-rocm": "ROCm Coeus required-device contracts"}
CHECKS = ("Format", "Tests", "Lint and documentation",
          "ADR index is current / ADR index is current", "Lockfile integrity / Lockfile integrity")
PARITY = ("WGPU Coeus provider contracts (leto, ops)", "WGPU Coeus provider contracts (nn, autograd)",
          "WGPU Coeus provider contracts (wgpu, cuda)", "Metal Coeus provider contracts",
          "CUDA Coeus provider contracts", "ROCm Coeus provider contracts")

# Only independently verified package/version pairs retain an earlier
# source. Every other package must match the revision under qualification.
_LANDED_CPU_AND_ACCELERATOR = "e2b21b28551e1f8cc1f3b0c4145904fe970812bc"
RECEIPTS = {
    ("coeus-accelerator", "0.45.1"): (
        "16a8a7ff19269336a65efeb0a86cb9626cfb95df61d51de2a10c8c79e3e059e4",
        _LANDED_CPU_AND_ACCELERATOR,
    ),
    ("coeus-autograd", "0.45.2"): (
        "c3df2bd1498eb1990bd9f21d5d2d86f4f409f49bd993df1b50b9f3c534793d29",
        _LANDED_CPU_AND_ACCELERATOR,
    ),
    ("coeus-core", "0.17.1"): (
        "bb04e530b56069ac8bf80614a2da529319c8cb27f8de2a8ce323119dfb6ceff0",
        _LANDED_CPU_AND_ACCELERATOR,
    ),
    ("coeus-cpu", "0.45.1"): (
        "4e65b01288f801b9e39c3497be27e4112dd486553f5c3a012f2136ad3d77b455",
        _LANDED_CPU_AND_ACCELERATOR,
    ),
    ("coeus-metal", "0.45.1"): (
        "d949e65a06929eae20992f70d48c692ced9bd509a98e7c1840c3147e988b4453",
        _LANDED_CPU_AND_ACCELERATOR,
    ),
    ("coeus-nn", "0.46.1"): (
        "d4915dee29d06cb874359e9816f6936d3928d9fb2835040a3f300368bb1e2bc3",
        _LANDED_CPU_AND_ACCELERATOR,
    ),
    ("coeus-ops", "0.45.1"): (
        "1e26e0323ea6aa6ef4c99d3d818d815486cc16a279bd990312f8d3e917aa1c75",
        _LANDED_CPU_AND_ACCELERATOR,
    ),
    ("coeus-optim", "0.45.1"): (
        "db6bcdc7596b2f2fd39963c363aa96a1b70a99045bab43e1034640b67c5dba06",
        _LANDED_CPU_AND_ACCELERATOR,
    ),
    ("coeus-sparse", "0.45.1"): (
        "665c7702faaf74cbd898568a4d460dddd51fd65ace93726aaeca8f51a4e8baf3",
        _LANDED_CPU_AND_ACCELERATOR,
    ),
    ("coeus-tensor", "0.45.1"): (
        "f4fd27a1a7a3eb4e86cde3f3cd734226ae4794babe782d4b74fefb2b7603fcd3",
        _LANDED_CPU_AND_ACCELERATOR,
    ),
    ("coeus-wgpu", "0.45.1"): (
        "0953ccc07cc4b6d5388a7f1af65f80aee1f55f3a687f5feda8744598b183cf1e",
        _LANDED_CPU_AND_ACCELERATOR,
    ),
    ("coeus-core", "0.17.0"): (
        "fa6dbb8f51318fc9b1eb870cf07f242f75cb6ea549fd9d03d12c2a31cae76e93",
        "01c24461e3c4b9609b61dc1b777f44124e57c6e9",
    ),
    ("coeus-cpu", "0.45.0"): (
        "74d3b0af60854ec153debcc330d3296d8a864b0cc182bdcec73faba2602e27bf",
        "a8cc1bfdb7abb06763786e6542329cbe75fcef57",
    ),
    ("coeus-tensor", "0.45.0"): (
        "5745d071d231abb910ebd4a56864104b30c0adacfc6c03eb0b9e39edd9dcd95c",
        "a8cc1bfdb7abb06763786e6542329cbe75fcef57",
    ),
    ("coeus-sparse", "0.45.0"): (
        "2be970d513b4197317c1b5933f66b9d92bedf3f5bb6c760114bbffe8f665f019",
        "a8cc1bfdb7abb06763786e6542329cbe75fcef57",
    ),
    ("coeus-ops", "0.45.0"): (
        "6d61cbc86389ea7782e5550f06e900737b49223795bf8d46e411cd8d45c70bc4",
        "a8cc1bfdb7abb06763786e6542329cbe75fcef57",
    ),
    ("coeus-autograd", "0.45.0"): (
        "afb7f8b0f6452198ef2365700faf71f9bd53191b0c78dec938d29f44dfd326b1",
        "a8cc1bfdb7abb06763786e6542329cbe75fcef57",
    ),
    ("coeus-nn", "0.45.0"): (
        "afce0bc28acd1cd0d846dbfed73762c2202f35ba2433663c6e7afda13a7e46fa",
        "a8cc1bfdb7abb06763786e6542329cbe75fcef57",
    ),
    ("coeus-optim", "0.45.0"): (
        "3341935f3e382d0123a3daa20a9e330c2fd83d8d72b9824c1b0e60b7e8eca3f2",
        "a8cc1bfdb7abb06763786e6542329cbe75fcef57",
    ),
}


def state(name, version, expected_sha=None, expected_checksum=None):
    try:
        with urllib.request.urlopen(f"https://index.crates.io/co/eu/{name}", timeout=30) as response:
            rows = [json.loads(line) for line in response]
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return "new"
        raise
    if not rows or any(row["name"] != name for row in rows):
        raise ValueError(f"invalid index for {name}")
    for row in rows:
        if row["vers"] != version:
            continue
        if row["yanked"]:
            raise ValueError(f"{name} {version} yanked")
        if expected_checksum is not None and row["cksum"] != expected_checksum:
            raise ValueError(f"{name} {version}: unexpected index checksum")
        if expected_sha is not None:
            root = f"{name}-{version}"
            with urllib.request.urlopen(
                f"https://static.crates.io/crates/{name}/{root}.crate", timeout=30
            ) as response:
                data = response.read()
            digest = hashlib.sha256(data).hexdigest()
            if digest != row["cksum"]:
                raise ValueError(f"{root}: archive/index checksum mismatch")
            with tarfile.open(fileobj=io.BytesIO(data)) as archive:
                receipt = archive.extractfile(f"{root}/.cargo_vcs_info.json")
                if receipt is None:
                    raise ValueError(f"{root}: missing source receipt")
                source = json.load(receipt)["git"]
            if source.get("dirty") or source.get("sha1") != expected_sha:
                raise ValueError(f"{root}: unexpected source {source}")
        return "current"
    return "pending"


def green(checks, name):
    matches = [c for c in checks if c["name"] == name and c["app"]["id"] == 15368
               and not (name in HARDWARE.values() and c["conclusion"] == "skipped")]
    return bool(matches) and all(c["conclusion"] == "success" for c in matches)


def choose(packages, cpu, checks, lookup=state, qualified_sha=None):
    # Spatial has its own release owner (#833). FFT, Dist, Python and LLM
    # are deliberately outside #836, even if they have new versions.
    versions = {n: p["version"] for n, p in packages.items()}
    order = [*cpu, PROVIDER, *DEVICES]
    if any(versions[n] != v for n, v in cpu.items()):
        raise ValueError("stale CPU release map")
    if versions[PROVIDER] != versions["coeus-ops"] or any(
        versions[name] != expected for name, expected in DEVICE_VERSIONS.items()
    ):
        raise ValueError("inconsistent accelerator release line")
    seen = set()
    for name in order:
        if packages[name]["publish"] is not None and "crates-io" not in packages[name]["publish"]:
            raise ValueError(f"private package {name}")
        for dep in packages[name]["dependencies"]:
            key = dep["name"]
            if dep["kind"] == "dev" or key not in versions or key in seen:
                continue
            if key in order or lookup(key, versions[key]) != "current":
                raise ValueError(f"{name} needs omitted or out-of-order prerequisite {key}")
        seen.add(name)
    states = {}
    for name in order:
        checksum, source = RECEIPTS.get(
            (name, versions[name]), (None, qualified_sha)
        )
        states[name] = lookup(name, versions[name], source, checksum)
    for n, status in states.items():
        if status == "new":
            print(f"::warning::{n} {versions[n]} needs first publication before dependent uploads")
            if n != PROVIDER:
                raise ValueError(f"unregistered {n}")
    if not all(green(checks, n) for n in CHECKS):
        print("Waiting for landed main checks")
        return "wait", {}
    batch = {n: versions[n] for n in cpu if states[n] == "pending"}
    if batch:
        return "cpu", batch
    if not all(green(checks, n) for n in PARITY):
        print("Waiting for provider parity")
        return "wait", {}
    if states[PROVIDER] != "current":
        return ("bootstrap" if states[PROVIDER] == "new" else "provider"), {PROVIDER: versions[PROVIDER]}
    batch = {}
    for name in DEVICES:
        if states[name] == "pending":
            if name in HARDWARE and not green(checks, HARDWARE[name]):
                print(f"::warning::{name} waiting for physical device evidence at this revision")
                continue
            batch[name] = versions[name]
    return ("devices" if batch else "idle"), batch


if __name__ == "__main__":
    workspace = json.loads(subprocess.check_output(["cargo", "metadata", "--locked", "--no-deps",
                                                    "--format-version", "1"]))
    pages = json.loads(Path(os.environ["CHECK_FILE"]).read_text())
    stage, cohort = choose({p["name"]: p for p in workspace["packages"]},
                           json.loads(os.environ["CPU"]),
                           [c for page in pages for c in page["check_runs"]],
                           qualified_sha=os.environ["GITHUB_SHA"])
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        print(f"stage={stage}", file=output)
        print("batch=" + json.dumps(cohort, separators=(",", ":")), file=output)
    print(stage, cohort)
