"""Select Binary Jolt CI packages from the locked Cargo resolve graph."""

import json
from pathlib import Path
import subprocess

WORKSPACE = Path(__file__).resolve().parents[2]
JOLT_SOURCE = "git+https://github.com/a16z/jolt?branch=extension-points#"


def metadata():
    result = subprocess.run(
        ["cargo", "metadata", "--locked", "--all-features", "--format-version", "1"],
        cwd=WORKSPACE,
        check=True,
        stdout=subprocess.PIPE,
    )
    return json.loads(result.stdout)


def workspace_packages(meta):
    members = set(meta["workspace_members"])
    return {p["name"]: p for p in meta["packages"] if p["id"] in members}


def closure(meta, roots):
    """Package IDs Cargo can build, including dev dependencies of the test roots."""
    dependencies = {node["id"]: node["deps"] for node in meta["resolve"]["nodes"]}
    seen = set(roots)
    pending = [(root, True) for root in roots]
    while pending:
        package, root = pending.pop()
        for dep in dependencies[package]:
            if not root and all(kind["kind"] == "dev" for kind in dep["dep_kinds"]):
                continue
            if dep["pkg"] not in seen:
                seen.add(dep["pkg"])
                pending.append((dep["pkg"], False))
    return seen


def binary_packages(meta):
    workspace = workspace_packages(meta)
    binary = {name: p for name, p in workspace.items() if name.startswith("binary-jolt-")}
    if not binary:
        raise ValueError("no local Binary Jolt consumer packages in Cargo metadata")
    return binary


def upstream_packages(meta):
    ids = closure(meta, [p["id"] for p in binary_packages(meta).values()])
    packages = [
        p for p in meta["packages"]
        if p["id"] in ids and (p["source"] or "").startswith(JOLT_SOURCE)
    ]
    if len({p["source"] for p in packages}) != 1:
        raise ValueError("expected one locked extension-points source in the Binary Jolt graph")
    return packages
