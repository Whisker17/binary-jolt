#!/usr/bin/env python3
"""Decide which CI jobs a pull request can skip because it cannot change their result.

Both scopes use the resolved and locked Cargo graph. Cargo builds dev
dependencies when it tests a package directly.

modular
    The jobs "Test modular crates (shard N)" and "FS obligations".
    Roots are the local consumer packages compiled by the shard jobs.

census
    The `matches_reference_on_census_dense_and_price_variations` test of
    binary-jolt-arith. Its root is binary-jolt-arith. The source tracer retains
    its path trigger, and other workspace packages outside the root's closure
    are skippable.

`--check` fails when `skippable-dirs.json` no longer matches `cargo metadata`;
`--write` regenerates it. `--changed FILE` reads NUL-separated changed paths and
prints `modular=` and `census=` as `true` or `false`. A path the list does not
place counts as a change to both scopes.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
from pathlib import Path, PurePosixPath
import sys

if __package__:
    from .resolved_workspace import binary_packages, closure, metadata, workspace_packages
else:
    from resolved_workspace import binary_packages, closure, metadata, workspace_packages

LIST = Path(__file__).resolve().with_name("skippable-dirs.json")
ARCH_PACKAGES = {
    "binary-jolt-pcs", "binary-jolt-keccak-f", "binary-jolt-transcript", "binary-jolt-keccak-gkr",
}
# Files outside every package that a scope's jobs do not read. test_skip_scope.py
# checks that no modular-job package names them in a string literal.
SKIPPABLE_FILES = {
    "modular": (),
    "census": ("scripts/binary_jolt_keccak*",),
}


def directories(meta: dict) -> dict[str, str]:
    root = Path(meta["workspace_root"])
    return {
        name: PurePosixPath(os.path.relpath(Path(package["manifest_path"]).parent, root)).as_posix()
        for name, package in workspace_packages(meta).items()
    }


def local_closure(meta: dict, roots: set[str]) -> set[str]:
    workspace = workspace_packages(meta)
    resolved = closure(meta, [workspace[name]["id"] for name in roots])
    return {name for name, package in workspace.items() if package["id"] in resolved}


def modular_packages(meta: dict) -> set[str]:
    return local_closure(meta, set(binary_packages(meta)))


def lists(meta: dict) -> dict[str, dict[str, list[str]]]:
    """Per scope, `skip`: directories its jobs do not build or read; `keep`:
    packages its jobs build that sit inside a skipped directory."""
    where = directories(meta)
    built = {
        "modular": modular_packages(meta),
        "census": local_closure(meta, {"binary-jolt-arith"}),
    }
    candidates = {
        "modular": set(where),
        # Keep the pre-split tracer/ census trigger for the moved source tracer.
        "census": {name for name in where if name != "binary-jolt-tracer"},
    }
    result = {}
    for scope, packages in built.items():
        skip = {where[name] for name in candidates[scope] - packages}
        keep = {
            where[name]
            for name in packages
            if any(where[name].startswith(directory + "/") for directory in skip)
        }
        result[scope] = {"skip": sorted(skip), "keep": sorted(keep)}
    result["arch"] = {"skip": [], "keep": sorted(where[name] for name in ARCH_PACKAGES)}
    return result


def render(meta: dict) -> str:
    return json.dumps(lists(meta), indent=2) + "\n"


def load(text: str, scope: str) -> tuple[set[str], set[str]]:
    data = json.loads(text)[scope]
    return set(data["skip"]), set(data["keep"])


def owner(path: str, skip: set[str], keep: set[str]) -> str | None:
    """The innermost skip or keep directory containing the path, if any."""
    best = None
    for directory in skip | keep:
        if path.startswith(directory + "/") and (best is None or len(directory) > len(best)):
            best = directory
    return best


def needs_scope(paths: list[str], scope: str, skip: set[str], keep: set[str]) -> bool:
    for path in paths:
        directory = owner(path, skip, keep)
        if directory in skip:
            continue
        if directory is None and any(
            fnmatch.fnmatchcase(path, pattern) for pattern in SKIPPABLE_FILES[scope]
        ):
            continue
        return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="regenerate the list")
    mode.add_argument("--check", action="store_true", help="fail if the list is stale")
    mode.add_argument("--changed", metavar="FILE", help="NUL-separated changed paths")
    arguments = parser.parse_args()
    if arguments.changed:
        raw = Path(arguments.changed).read_bytes()
        paths = [p.decode() for p in raw.split(b"\0") if p]
        for scope in ("modular", "census"):
            skip, keep = load(LIST.read_text(), scope)
            print(f"{scope}={'true' if needs_scope(paths, scope, skip, keep) else 'false'}")
        return 0
    text = render(metadata())
    if arguments.write:
        LIST.write_text(text)
        return 0
    if LIST.read_text() != text:
        print(f"{LIST.name} is stale; run scripts/ci/skip_scope.py --write", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
