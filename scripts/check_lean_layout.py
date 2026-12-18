#!/usr/bin/env python3
"""Check the layout of the committed Lean files under BinaryJoltQed/, generated files included.

* Size. Files under `Tests/` have at most 2,000 nonblank lines. The limit elsewhere is 1,000.
  Only `BinaryJoltQed/BinaryJoltQed.lean` is exempt because it is a generated list of imports,
  one per module. Split longer files along a real axis, such as configuration or variant family.
* Prefix groups. A folder holds at most two files whose names start with the same CamelCase word
  (`ProtocolExpr.lean`, `ProtocolFlow.lean`). Move such a group into a folder named by the word;
  `Word.lean` may sit beside `Word/` as the module that imports it.
"""

from __future__ import annotations

from collections import defaultdict
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

ROOT = "BinaryJoltQed/"
ROOT_MODULE = f"{ROOT}BinaryJoltQed.lean"
TEST_LIMIT = 2_000
PRODUCTION_LIMIT = 1_000
GROUP_LIMIT = 2
LEADING_WORD = re.compile(r"[A-Z][a-z0-9]*")


def limit(path: str) -> int:
    return TEST_LIMIT if "Tests" in PurePosixPath(path).parts[:-1] else PRODUCTION_LIMIT


def size(text: str) -> int:
    return sum(1 for line in text.splitlines() if line.strip())


def violations(files: dict[str, str]) -> list[str]:
    """Every rule `files` (path to contents) breaks, one message each."""
    found = []
    groups = defaultdict(list)
    for path, text in sorted(files.items()):
        lines, cap = size(text), limit(path)
        if path != ROOT_MODULE and lines > cap:
            found.append(f"{path}: {lines:,} nonblank lines, over the {cap:,}-line cap")
        name = PurePosixPath(path)
        word = LEADING_WORD.match(name.stem)
        if word and word[0] != name.stem:
            groups[(str(name.parent), word[0])].append(name.name)
    for (folder, word), names in sorted(groups.items()):
        if len(names) > GROUP_LIMIT:
            found.append(f"{folder}: {len(names)} files start with {word} ({', '.join(names)}); "
                         f"move them into {folder}/{word}/")
    return found


def main() -> int:
    root = Path(os.fsdecode(subprocess.run(
        ["git", "rev-parse", "--show-toplevel"], capture_output=True, check=True
    ).stdout.rstrip(b"\n")))
    paths = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z", f"{ROOT}*.lean"], capture_output=True, check=True
    ).stdout.split(b"\0")
    files = {os.fsdecode(path): (root / os.fsdecode(path)).read_text(encoding="utf-8")
             for path in paths if path}
    found = violations(files)
    for message in found:
        print(message)
    if not found:
        print(f"Lean layout check passed ({len(files)} files).")
    return int(bool(found))


if __name__ == "__main__":
    sys.exit(main())
