#!/usr/bin/env python3
"""Assign modular CI work and check shard and aggregate coverage."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

if __package__:
    from .arch_test_inventory import field, job_block, matrix_block, require
    from .resolved_workspace import binary_packages, metadata, upstream_packages
else:
    from arch_test_inventory import field, job_block, matrix_block, require
    from resolved_workspace import binary_packages, metadata, upstream_packages

PINNED = {"jolt-kernels": 0, "jolt-dory": 1, "jolt-verifier": 2}
SHARDS = (0, 1, 2, 3, 4, 6, 7)


def select(packages: list[str], shard: int) -> list[str]:
    if shard not in SHARDS:
        raise ValueError("unknown modular shard")
    if not packages:
        raise ValueError("empty package inventory")
    if len(packages) != len(set(packages)) or any(not re.fullmatch(r"[a-z0-9_-]+", p) for p in packages):
        raise ValueError("invalid or duplicated package inventory")
    selected = []
    ordinal = 0
    for package in packages:
        if package in PINNED:
            assigned = PINNED[package]
        else:
            assigned = ordinal % 3
            ordinal += 1
        if assigned == shard:
            selected.append(package)
    return selected


def field_filter(shard: int) -> str:
    if shard == 4:
        return "package(=jolt-kernels)"
    if shard == 6:
        return "not package(=jolt-kernels)"
    raise ValueError("field-inline execution requires shard 4 or 6")


def check(workflow: str) -> None:
    job = job_block(workflow, "test-crates-shard")
    matrix = matrix_block(job)
    shards = field(matrix, "shard", 8).strip("[]").split(",")
    require(sorted(map(int, shards)) == sorted(SHARDS) and "exclude" not in matrix,
            "modular matrix must retain every shard exactly once")
    require("continue-on-error" not in job, "modular coverage cannot ignore failures")
    gate = job_block(workflow, "test-crates")
    dependencies = {job.strip() for job in field(gate, "needs", 4).strip("[]").split(",")}
    for dependency in re.findall(r"\bneeds\.([\w-]+)\.result\b", gate):
        require(dependency in dependencies, f"required aggregate omits {dependency}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    discovery = subparsers.add_parser("packages")
    discovery.add_argument("source", choices=("local", "upstream"))
    selection = subparsers.add_parser("select")
    selection.add_argument("--shard", type=int, required=True)
    selection.add_argument("packages", nargs="*")
    filters = subparsers.add_parser("field-filter")
    filters.add_argument("--shard", type=int, required=True)
    checker = subparsers.add_parser("check")
    checker.add_argument("workflow", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "packages":
            meta = metadata()
            if args.source == "local":
                print(*sorted(binary_packages(meta)), sep="\n")
            else:
                names = {p["name"] for p in upstream_packages(meta)
                         if Path(p["manifest_path"]).parent.parent.name == "crates"}
                if not names:
                    raise ValueError("empty upstream crate inventory")
                print(*sorted(names), sep="\n")
        elif args.command == "select":
            print(" ".join(select(args.packages, args.shard)))
        elif args.command == "field-filter":
            print(field_filter(args.shard))
        else:
            check(args.workflow.read_text())
            print(f"Modular coverage: {len(SHARDS)} shards, aggregate declares every result it reads")
    except (ValueError, IndexError) as error:
        parser.exit(1, f"modular inventory: {error}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
