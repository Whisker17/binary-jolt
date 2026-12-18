#!/usr/bin/env python3
"""Locate owed proofs in Lean sources or compare the manifest with a Git revision."""

import argparse
import re
import subprocess
from pathlib import Path

from gen_index import lean_code

PACKAGE = Path(__file__).resolve().parents[1]
MANIFEST = PACKAGE / "owed-proofs.txt"
IDENT = r"(?:«[^»]+»|[\w'!?])+"
NAME = rf"{IDENT}(?:\.{IDENT})*"
SCOPE = re.compile(rf"^\s*(?:noncomputable\s+)?(namespace|section|end)\b(?:\s+({NAME}))?")
DECL = re.compile(
    r"^\s*(?:@\[[^]]*\]\s*|(?:private|protected|public|noncomputable|unsafe|partial)\s+)*"
    rf"(?:(?:theorem|lemma|def|abbrev|opaque|axiom|instance)\s+({NAME})|example\b)"
)
SORRY = re.compile(r"(?<![\w'.])sorry(?![\w'!?])")


def names(text):
    return {name for line in text.splitlines() if (name := line.partition("#")[0].strip())}


def locations(text):
    """Track namespace and section commands around ordinary named declarations."""
    scope = []
    current = None
    for line_no, line in enumerate(lean_code(text).splitlines(), 1):
        if match := SCOPE.match(line):
            command, label = match.groups()
            current = None
            if command == "namespace" and label:
                scope.extend(label.split("."))
            elif command == "section":
                scope.append("")
            elif command == "end" and scope:
                count = len(label.split(".")) if label and scope[-1] else 1
                del scope[-count:]
        if match := DECL.match(line):
            current = match[1]
            if current and current.startswith("_root_."):
                current = current.removeprefix("_root_.")
            elif current:
                current = ".".join([part for part in scope if part] + [current])
        if current:
            for _ in SORRY.finditer(line):
                yield current, line_no


def list_proofs(owed):
    found = {name: [] for name in owed}
    roots = [PACKAGE / "Proofs", *(PACKAGE / "BinaryJoltQed").rglob("Proofs")]
    for root in roots:
        for path in sorted(root.rglob("*.lean")):
            for name, line in locations(path.read_text(encoding="utf-8")):
                if name in found:
                    found[name].append(f"{path.relative_to(PACKAGE)}:{line}")
    for name in sorted(found):
        for location in found[name] or ["(sorry not found in Proofs/)"]:
            print(name, location)


def at_revision(base):
    def git(*args):
        return subprocess.check_output(["git", "-C", PACKAGE, *args], encoding="utf-8")

    tree = git("rev-parse", "--verify", "--end-of-options", f"{base}^{{tree}}").strip()
    path = git("ls-tree", "--full-name", "--name-only", tree, "--", MANIFEST.name).strip()
    return names(git("show", f"{tree}:{path}")) if path else set()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="show each owed name and its sorry locations")
    commands.add_parser("diff", help="show additions and removals").add_argument("base")
    args = parser.parse_args()
    try:
        owed = names(MANIFEST.read_text(encoding="utf-8"))
    except FileNotFoundError:
        owed = set()
    if args.command == "list":
        list_proofs(owed)
    else:
        try:
            previous = at_revision(args.base)
        except subprocess.CalledProcessError:
            parser.error(f"could not read revision {args.base!r}")
        for name in sorted(owed - previous):
            print("+", name)
        for name in sorted(previous - owed):
            print("-", name)


if __name__ == "__main__":
    main()
