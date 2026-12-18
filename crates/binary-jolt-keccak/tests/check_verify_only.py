#!/usr/bin/env python3
"""Reject prover dependencies in the bridge's normal verifier-only graph.

Run from the workspace root. An optional command prefix after -- wraps every
Cargo invocation, for example a build-slot runner.
"""

from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[3]
prefix = sys.argv[1:]
if prefix[:1] == ["--"]:
    prefix = prefix[1:]


def cargo(*args: str) -> str:
    return subprocess.check_output([*prefix, "cargo", *args], cwd=ROOT, text=True)


tree = cargo("tree", "-p", "binary-jolt-keccak", "--no-default-features", "-e", "normal",
             "--prefix", "none", "--format", "{p}")
packages = {line.split()[0] for line in tree.splitlines() if line.strip()}
assert "binary-jolt-keccak-gkr" in packages, tree
assert not packages.intersection({"rayon", "tracing", "binary-jolt-keccak-f", "jolt-keccak"}), tree

verifier = cargo("tree", "-p", "binary-jolt-verifier", "--no-default-features", "-e", "normal",
                 "--prefix", "none", "--format", "{p}|{f}")
bridge_seen = False
for line in verifier.splitlines():
    package, features = line.split("|", 1)
    name = package.split()[0]
    if name in {"binary-jolt-keccak", "binary-jolt-keccak-gkr"}:
        bridge_seen = True
        assert not {"prover", "test-utils"}.intersection(features.split(",")), line
assert bridge_seen, "Keccak claim routing must use the verifier-only bridge"
print("OK: verifier-only bridge includes binary-jolt-keccak-gkr and no Rayon, tracing or host permutation crates")
