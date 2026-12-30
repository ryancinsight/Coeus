"""Choose one dependency layer for the reviewed Coeus release line."""
import json
import os
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

PROVIDER = "coeus-accelerator"
DEVICES = ("coeus-wgpu", "coeus-metal", "coeus-cuda", "coeus-rocm")
HARDWARE = {"coeus-cuda": "CUDA Coeus required-device contracts",
            "coeus-rocm": "ROCm Coeus required-device contracts"}
CHECKS = ("Format", "Tests", "Lint and documentation",
          "ADR index is current / ADR index is current", "Lockfile integrity / Lockfile integrity")
PARITY = ("WGPU Coeus provider contracts (leto, ops)", "WGPU Coeus provider contracts (nn, autograd)",
          "WGPU Coeus provider contracts (wgpu, cuda)", "Metal Coeus provider contracts",
          "CUDA Coeus provider contracts", "ROCm Coeus provider contracts")


def state(name, version):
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
        if row["vers"] == version:
            if row["yanked"]:
                raise ValueError(f"{name} {version} yanked")
            return "current"
    return "pending"


def green(checks, name):
    matches = [c for c in checks if c["name"] == name and c["app"]["id"] == 15368
               and not (name in HARDWARE.values() and c["conclusion"] == "skipped")]
    return bool(matches) and all(c["conclusion"] == "success" for c in matches)


def choose(packages, cpu, checks, lookup=state):
    # Spatial has its own release owner (#833). FFT, Dist, Python and LLM
    # are deliberately outside #836, even if they have new versions.
    versions = {n: p["version"] for n, p in packages.items()}
    order = [*cpu, PROVIDER, *DEVICES]
    if any(versions[n] != v for n, v in cpu.items()):
        raise ValueError("stale CPU release map")
    if any(versions[n] != versions["coeus-ops"] for n in (PROVIDER, *DEVICES)):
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
    states = {n: lookup(n, versions[n]) for n in order}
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
                           json.loads(os.environ["CPU"]), [c for page in pages for c in page["check_runs"]])
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        print(f"stage={stage}", file=output)
        print("batch=" + json.dumps(cohort, separators=(",", ":")), file=output)
    print(stage, cohort)
