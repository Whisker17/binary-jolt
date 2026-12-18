#!/usr/bin/env python3
"""Locate the Cargo checkout of the Jolt revision recorded in a lockfile."""

import argparse
import os
from pathlib import Path
import re
import subprocess
import tomllib


SOURCE = "git+https://github.com/a16z/jolt?branch=extension-points#"


def locked_revision(manifest: Path) -> str:
    lock = manifest.with_name("Cargo.lock")
    with lock.open("rb") as stream:
        packages = tomllib.load(stream)["package"]
    revisions = {
        package["source"].removeprefix(SOURCE)
        for package in packages
        if package.get("source", "").startswith(SOURCE)
    }
    if len(revisions) != 1:
        raise ValueError(f"{lock} must pin one extension-points revision")
    revision = revisions.pop()
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError(f"invalid Jolt revision in {lock}: {revision}")
    return revision


def checkout(manifest: Path) -> Path:
    revision = locked_revision(manifest)
    cargo_home = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo"))
    checkouts = cargo_home / "git" / "checkouts"
    for candidate in sorted(checkouts.glob(f"jolt-*/{revision[:7]}*")):
        result = subprocess.run(
            ["git", "-C", candidate, "rev-parse", "HEAD"],
            text=True, capture_output=True, check=False,
        )
        if result.returncode == 0 and result.stdout.strip() == revision:
            subprocess.run(
                ["git", "-C", candidate, "diff", "--quiet", "HEAD", "--"],
                check=True,
            )
            return candidate.resolve()
    raise ValueError(f"Jolt {revision} is absent from the Cargo cache; run cargo fetch --locked")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-path", type=Path, default=Path("Cargo.toml"))
    args = parser.parse_args()
    try:
        print(checkout(args.manifest_path))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
