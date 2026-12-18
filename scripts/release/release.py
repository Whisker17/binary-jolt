#!/usr/bin/env python3
"""Prepare the public single-commit release.

    python3 scripts/release/release.py files             # list the files that ship
    python3 scripts/release/release.py residue [--strict] [--rule NAME] [--all]
    python3 scripts/release/release.py export DEST       # copy the shipped files into DEST
    python3 scripts/release/release.py check [--keep]     # run [check] commands in a fresh export

`scripts/release/manifest.toml` defines what is excluded, what ships anyway, the text rewrites
that make the shipped files name the public default branch, and the residue rules. The export and
the residue scan both see the rewritten text. The residue scan reports, for each rule, the shipped lines that would only make sense with the internal
history: PR numbers, commit hashes, branch names, decision IDs, host names, home paths, private
repositories and agent workflows. It exits non-zero only with --strict.

`check` exports the shipped files into a temporary directory, makes them a one-commit git
repository with no history, and runs the manifest's `[check] commands` there. A command that
passes in the internal repository but fails here depends on history or on an excluded file.
"""

from __future__ import annotations

import argparse
import bisect
import fnmatch
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = Path(__file__).resolve().with_name("manifest.toml")
MAX_SCAN_BYTES = 2 * 1024 * 1024


def matches(path: str, pattern: str) -> bool:
    if pattern.endswith("/**"):
        return path.startswith(pattern[:-2])
    return fnmatch.fnmatchcase(path, pattern)


def load_manifest() -> dict:
    with MANIFEST.open("rb") as handle:
        return tomllib.load(handle)


def shipped_files(manifest: dict) -> list[str]:
    tracked = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True
    ).stdout.decode().split("\0")
    excludes = [p for group in manifest["exclude"].values() for p in group]
    keeps = [p for group in manifest.get("keep", {}).values() for p in group]
    return [f for f in tracked if f and (not any(matches(f, p) for p in excludes)
                                         or any(matches(f, p) for p in keeps))]


def read_text(path: Path) -> str | None:
    """Return the file as text, or None for binary, missing or oversized files."""
    try:
        if path.is_symlink() or path.stat().st_size > MAX_SCAN_BYTES:
            return None
        data = path.read_bytes()
    except OSError:
        return None
    if b"\0" in data[:8192]:
        return None
    return data.decode("utf-8", errors="replace")


def rewrite_rules(manifest: dict) -> list[tuple[str, str]]:
    return [(rule["old"], rule["new"]) for rule in manifest.get("rewrite", [])]


def rewrite(text: str, rules: list[tuple[str, str]], used: set[int] | None = None) -> str:
    """Apply the manifest's replacements in order, recording which ones matched."""
    for index, (old, new) in enumerate(rules):
        if old in text:
            text = text.replace(old, new)
            if used is not None:
                used.add(index)
    return text


def resolve_commits(candidates: set[str]) -> set[str]:
    """Keep the candidates that name a commit in this repository."""
    if not candidates:
        return set()
    ordered = sorted(candidates)
    out = subprocess.run(
        ["git", "cat-file", "--batch-check"],
        cwd=ROOT,
        input="\n".join(ordered) + "\n",
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    return {name for name, line in zip(ordered, out) if line.split()[1:2] == ["commit"]}


def is_hash_like(word: str) -> bool:
    # A real abbreviated hash almost always mixes letters and digits; requiring both keeps
    # decimal numbers and hex words out of the object lookup.
    return any(c.isdigit() for c in word) and any(c in "abcdef" for c in word)


def scan(manifest: dict, files: list[str]) -> tuple[dict[str, list[tuple[str, int, str]]], int]:
    rules = manifest["residue"]
    compiled = {name: re.compile(rule["pattern"]) for name, rule in rules.items()}
    replacements = rewrite_rules(manifest)
    hits: dict[str, list[tuple[str, int, str]]] = defaultdict(list)
    commit_candidates: list[tuple[str, int, str, str]] = []
    skipped = 0
    for rel in files:
        text = read_text(ROOT / rel)
        if text is None:
            skipped += 1
            continue
        text = rewrite(text, replacements)
        lines: list[str] | None = None
        starts: list[int] = []
        for name, regex in compiled.items():
            if any(matches(rel, p) for p in rules[name].get("allow", [])):
                continue
            # Match the whole file once; only files with a match pay for line numbers.
            found = [m for m in regex.finditer(text) if name != "commit" or is_hash_like(m.group())]
            if not found:
                continue
            if lines is None:
                lines = text.split("\n")
                starts = [0]
                for line in lines[:-1]:
                    starts.append(starts[-1] + len(line) + 1)
            seen: set[int] = set()
            for match in found:
                lineno = bisect.bisect_right(starts, match.start())
                if name == "commit":
                    commit_candidates.append((rel, lineno, match.group(), lines[lineno - 1]))
                elif lineno not in seen:
                    seen.add(lineno)
                    hits[name].append((rel, lineno, lines[lineno - 1].strip()))
    commits = resolve_commits({word for _, _, word, _ in commit_candidates})
    for rel, lineno, word, line in commit_candidates:
        if word in commits:
            hits["commit"].append((rel, lineno, line.strip()))
    return hits, skipped


def cmd_residue(args: argparse.Namespace) -> int:
    manifest = load_manifest()
    files = shipped_files(manifest)
    hits, skipped = scan(manifest, files)
    rules = manifest["residue"]
    names = [args.rule] if args.rule else list(rules)
    total = 0
    for name in names:
        rows = hits.get(name, [])
        total += len(rows)
        per_file: dict[str, int] = defaultdict(int)
        for rel, _, _ in rows:
            per_file[rel] += 1
        print(f"{name}: {len(rows)} lines in {len(per_file)} files ({rules[name]['about']})")
        if args.rule or args.all:
            for rel, lineno, line in rows:
                print(f"  {rel}:{lineno}: {line[:160]}")
        else:
            for rel, count in sorted(per_file.items(), key=lambda kv: -kv[1])[:5]:
                print(f"  {count:5d}  {rel}")
    print(f"scanned {len(files) - skipped} shipped text files; skipped {skipped} binary or large files")
    return 1 if args.strict and total else 0


def cmd_files(_: argparse.Namespace) -> int:
    for rel in shipped_files(load_manifest()):
        print(rel)
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    dest = Path(args.dest).resolve()
    if dest.exists() and any(dest.iterdir()):
        print(f"export: {dest} is not empty", file=sys.stderr)
        return 1
    manifest = load_manifest()
    files = shipped_files(manifest)
    rules = rewrite_rules(manifest)
    used: set[int] = set()
    rewritten = 0
    for rel in files:
        src = ROOT / rel
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if src.is_symlink():
            target.symlink_to(src.readlink())
        elif src.exists():
            shutil.copy2(src, target)
            if read_text(src) is None:
                continue
            try:
                text = src.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            new = rewrite(text, rules, used)
            if new != text:
                target.write_text(new, encoding="utf-8")
                rewritten += 1
    stale = [old for index, (old, _) in enumerate(rules) if index not in used]
    if stale:
        for old in stale:
            print(f"export: rewrite matches no shipped file: {old.strip()[:100]!r}", file=sys.stderr)
        return 1
    print(f"exported {len(files)} files to {dest}, {rewritten} of them rewritten")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    commands = load_manifest().get("check", {}).get("commands", [])
    tmp = Path(tempfile.mkdtemp(prefix="release-check-"))
    dest = tmp / "repo"
    if cmd_export(argparse.Namespace(dest=str(dest))):
        return 1
    git = ["git", "-c", "user.name=release-check", "-c", "user.email=release-check@example.test"]
    subprocess.run(["git", "init", "-q"], cwd=dest, check=True)
    # The export holds only shipped files, some of which .gitignore patterns match.
    subprocess.run(["git", "add", "-A", "-f"], cwd=dest, check=True)
    subprocess.run(git + ["commit", "-q", "-m", "release check"], cwd=dest, check=True)
    failed = []
    for command in commands:
        result = subprocess.run(command, cwd=dest, shell=True, capture_output=True, text=True)
        status = "ok" if result.returncode == 0 else f"FAIL ({result.returncode})"
        print(f"{status:10} {command}")
        if result.returncode:
            failed.append(command)
            tail = (result.stdout + result.stderr).strip().splitlines()[-5:]
            for line in tail:
                print(f"           {line[:200]}")
    if args.keep:
        print(f"kept the export at {dest}")
    else:
        shutil.rmtree(tmp)
    print(f"{len(commands) - len(failed)} of {len(commands)} checks passed in the exported tree")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("files", help="list the files that ship").set_defaults(func=cmd_files)
    residue = sub.add_parser("residue", help="scan shipped files for internal residue")
    residue.add_argument("--strict", action="store_true", help="exit 1 if any rule has hits")
    residue.add_argument("--rule", help="report every hit of one rule")
    residue.add_argument("--all", action="store_true", help="report every hit of every rule")
    residue.set_defaults(func=cmd_residue)
    export = sub.add_parser("export", help="copy the shipped files into an empty directory")
    export.add_argument("dest")
    export.set_defaults(func=cmd_export)
    check = sub.add_parser("check", help="run the [check] commands in a fresh one-commit export")
    check.add_argument("--keep", action="store_true", help="keep the exported tree")
    check.set_defaults(func=cmd_check)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
