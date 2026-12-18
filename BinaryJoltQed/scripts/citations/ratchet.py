#!/usr/bin/env python3
"""Fail-closed base-vs-head ratchet for BinaryJoltQed Rust citations.

Runs `check_citations.py --require-lines` on HEAD (and, when HEAD has failures, on a detached
worktree of `--base`), validates the exit status, summary counts, `FAIL` diagnostics, and
structured JSON report on both sides, and fails on any failure that does not match a pre-existing
structured failure at the diff-mapped line in `--base`.

usage: python3 BinaryJoltQed/scripts/citations/ratchet.py --base <commit> [--pr-head <commit>] [--repo <dir>]
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable

EXIT_OK = 0
EXIT_FINDINGS = 1
EXIT_ERROR = 2

SUMMARY_RE = re.compile(
    r"^citations: (\d+) resolved \((\d+) by item, (\d+) line-only, (\d+) whole-file\), "
    r"(\d+) external, (\d+) failing$"
)
HUNK_RE = re.compile(rb"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
LINE_BREAKS_RE = re.compile(r"[\r\n\x0b\x0c\x1c-\x1e\x85\u2028\u2029]")
REQUIRED_RECORD_STRINGS = ("file", "kind", "shown", "target", "detail", "message")


class RatchetError(RuntimeError):
    """Operational or contract error in the citation ratchet (fail closed)."""


def failure_key(record: dict, line_no: int) -> tuple:
    """Stable identity of one citation failure occurrence at `line_no`, excluding incidental
    target metadata such as Rust file line counts or ambiguous-item line spans."""
    return (
        record["file"],
        line_no,
        record["occ"],
        record["kind"],
        record["shown"],
        record["target"],
        record["detail"],
    )


def parse_diff_hunks(diff_bytes: bytes) -> list[tuple[int, int, int, int]]:
    """Parse `git diff -U0` byte output into `(old_start, old_count, new_start, new_count)`."""
    if not diff_bytes:
        return []
    if b"\x00" in diff_bytes:
        raise RatchetError("git diff contained raw NUL bytes")
    hunks: list[tuple[int, int, int, int]] = []
    non_empty_lines: list[bytes] = []
    for line in diff_bytes.split(b"\n"):
        if line:
            non_empty_lines.append(line)
        if line.startswith((b"Binary files ", b"GIT binary patch")):
            raise RatchetError("git diff omitted text hunks (binary diff)")
        if not line.startswith(b"@@ "):
            continue
        match = HUNK_RE.match(line)
        if not match:
            raise RatchetError(f"unparsable git diff hunk header: {line!r}")
        old_start = int(match.group(1))
        old_count = 1 if match.group(2) is None else int(match.group(2))
        new_start = int(match.group(3))
        new_count = 1 if match.group(4) is None else int(match.group(4))
        hunks.append((old_start, old_count, new_start, new_count))
    if not hunks and non_empty_lines:
        mode_only_prefixes = (b"diff --git ", b"old mode ", b"new mode ")
        if not all(line.startswith(mode_only_prefixes) for line in non_empty_lines):
            raise RatchetError("git diff produced changes without usable text hunks")
    return hunks


def map_head_line_to_base(
    hunks: list[tuple[int, int, int, int]],
    head_line: int,
) -> int | None:
    """Map a 1-based line number on HEAD to its 1-based line number on base, or None if the
    line was inserted or modified inside a diff hunk."""
    delta = 0
    for _old_start, old_count, new_start, new_count in hunks:
        if new_count == 0:
            if head_line <= new_start:
                return head_line - delta
            delta += new_count - old_count
        else:
            if head_line < new_start:
                return head_line - delta
            if head_line < new_start + new_count:
                return None
            delta += new_count - old_count
    return head_line - delta


def validate_checker_result(
    label: str,
    returncode: int,
    stdout: str,
    report_data: object,
) -> list[dict]:
    """Validate exit status, summary line, `FAIL` diagnostics, and structured JSON report."""
    if returncode not in (EXIT_OK, EXIT_FINDINGS):
        raise RatchetError(
            f"{label}: citation checker exited abnormally with status {returncode}"
        )
    if not stdout.strip():
        raise RatchetError(f"{label}: citation checker produced empty stdout")

    lines = stdout.splitlines()
    non_empty = [line for line in lines if line.strip()]
    summary_matches = [(idx, SUMMARY_RE.match(line)) for idx, line in enumerate(non_empty)]
    summary_hits = [(idx, m) for idx, m in summary_matches if m is not None]
    if len(summary_hits) != 1:
        raise RatchetError(
            f"{label}: expected exactly 1 summary line, found {len(summary_hits)}"
        )
    summary_idx, match = summary_hits[0]
    if summary_idx != len(non_empty) - 1:
        raise RatchetError(f"{label}: trailing output after citation summary line")

    resolved = int(match.group(1))
    by_item = int(match.group(2))
    line_only = int(match.group(3))
    whole_file = int(match.group(4))
    external = int(match.group(5))
    failing = int(match.group(6))
    if resolved != by_item + line_only + whole_file:
        raise RatchetError(
            f"{label}: summary resolved count {resolved} does not equal "
            f"{by_item} + {line_only} + {whole_file}"
        )

    expected_rc = EXIT_OK if failing == 0 else EXIT_FINDINGS
    if returncode != expected_rc:
        raise RatchetError(
            f"{label}: exit status {returncode} disagrees with summary failing count {failing}"
        )

    fail_lines = [line[5:] for line in lines if line.startswith("FAIL ")]
    if len(fail_lines) != failing:
        raise RatchetError(
            f"{label}: summary reported {failing} failing citations, "
            f"but stdout contained {len(fail_lines)} FAIL diagnostics"
        )

    if not isinstance(report_data, dict):
        raise RatchetError(f"{label}: structured report is missing or not a JSON object")
    schema_version = report_data.get("schema_version")
    if type(schema_version) is not int or schema_version != 1:
        raise RatchetError(
            f"{label}: unsupported structured report schema_version {schema_version!r}"
        )
    for key, expected in (("resolved", resolved), ("external", external), ("failing", failing)):
        value = report_data.get(key)
        if type(value) is not int or value != expected:
            raise RatchetError(
                f"{label}: structured report {key} ({value!r}) disagrees with summary ({expected})"
            )
    counts = report_data.get("counts")
    expected_counts = {"item": by_item, "lines": line_only, "file": whole_file}
    if (
        not isinstance(counts, dict)
        or set(counts.keys()) != set(expected_counts.keys())
        or any(
            type(counts[key]) is not int or counts[key] != expected
            for key, expected in expected_counts.items()
        )
    ):
        raise RatchetError(
            f"{label}: structured report counts ({counts!r}) disagree with summary "
            f"({expected_counts!r})"
        )
    records = report_data.get("failures")
    if not isinstance(records, list) or len(records) != failing:
        raise RatchetError(
            f"{label}: structured report failure count does not match summary ({failing})"
        )

    seen_keys: set[tuple] = set()
    for index, (fail_msg, rec) in enumerate(zip(fail_lines, records)):
        if not isinstance(rec, dict):
            raise RatchetError(f"{label}: failure record #{index} is not an object")
        for field in REQUIRED_RECORD_STRINGS:
            if not isinstance(rec.get(field), str):
                raise RatchetError(
                    f"{label}: failure record #{index} has invalid string field {field!r}"
                )
        line_no = rec.get("line")
        occ = rec.get("occ")
        if type(line_no) is not int or line_no < 1:
            raise RatchetError(f"{label}: failure record #{index} has invalid line {line_no!r}")
        if type(occ) is not int or occ < 0:
            raise RatchetError(f"{label}: failure record #{index} has invalid occ {occ!r}")
        if LINE_BREAKS_RE.search(rec["message"]):
            raise RatchetError(
                f"{label}: structured failure #{index} message contains an unescaped line break"
            )
        if rec["message"] != fail_msg:
            raise RatchetError(
                f"{label}: structured failure #{index} disagrees with FAIL diagnostic"
            )
        key = failure_key(rec, line_no)
        if key in seen_keys:
            raise RatchetError(f"{label}: duplicate structured failure identity {key!r}")
        seen_keys.add(key)

    return records


def find_new_failures(
    head_records: list[dict],
    base_records: list[dict],
    line_mapper: Callable[[str, int], int | None],
) -> list[dict]:
    """Return every failure record in `head_records` that does not match a pre-existing
    occurrence at its diff-mapped line in `base_records`."""
    base_keys = {failure_key(rec, rec["line"]) for rec in base_records}
    new_failures = []
    for rec in head_records:
        base_line = line_mapper(rec["file"], rec["line"])
        if base_line is None or failure_key(rec, base_line) not in base_keys:
            new_failures.append(rec)
    return new_failures


def git_line_mapper(repo_dir: Path, base_sha: str) -> Callable[[str, int], int | None]:
    """Build a cached `git diff -U0` line mapper from HEAD/working tree to `base_sha`."""
    cache: dict[str, list[tuple[int, int, int, int]] | None] = {}

    def map_line(file_path: str, head_line: int) -> int | None:
        if file_path not in cache:
            exists = subprocess.run(
                [
                    "git",
                    "--literal-pathspecs",
                    "-C",
                    str(repo_dir),
                    "ls-tree",
                    "--name-only",
                    base_sha,
                    "--",
                    file_path,
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if exists.returncode != 0:
                raise RatchetError(
                    f"git ls-tree failed for {base_sha}:{file_path}: {exists.stderr.strip()}"
                )
            if not exists.stdout.strip():
                cache[file_path] = None
            else:
                diff = subprocess.run(
                    [
                        "git",
                        "--literal-pathspecs",
                        "-C",
                        str(repo_dir),
                        "diff",
                        "-U0",
                        "--inter-hunk-context=0",
                        "--no-renames",
                        "--no-ext-diff",
                        "--no-textconv",
                        base_sha,
                        "--",
                        file_path,
                    ],
                    capture_output=True,
                    text=False,
                    check=False,
                )
                if diff.returncode != 0:
                    err = diff.stderr.decode("utf-8", errors="replace").strip()
                    raise RatchetError(f"git diff failed for {base_sha} -- {file_path}: {err}")
                try:
                    cache[file_path] = parse_diff_hunks(diff.stdout)
                except RatchetError as exc:
                    raise RatchetError(f"{file_path}: {exc}") from exc
        hunks = cache[file_path]
        if hunks is None:
            return None
        return map_head_line_to_base(hunks, head_line)

    return map_line


def ensure_provider_checkout(worktree_dir: Path, env: dict[str, str], label: str) -> None:
    """Populate the Cargo git checkout locked by `worktree_dir` on a cache miss."""
    resolver = worktree_dir / "scripts" / "locked_jolt.py"
    if not resolver.is_file():
        return
    probe = subprocess.run(
        [sys.executable, "-B", str(resolver)],
        cwd=str(worktree_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode == 0:
        return
    try:
        fetch = subprocess.run(
            ["cargo", "fetch", "--locked"],
            cwd=str(worktree_dir),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        probe_err = probe.stderr.strip() or probe.stdout.strip()
        raise RatchetError(
            f"{label}: failed to invoke cargo fetch --locked ({exc}; resolver: {probe_err})"
        ) from exc
    if fetch.returncode != 0:
        probe_err = probe.stderr.strip() or probe.stdout.strip()
        fetch_err = fetch.stderr.strip() or fetch.stdout.strip()
        raise RatchetError(
            f"{label}: failed to fetch locked Jolt provider checkout "
            f"(resolver: {probe_err}; cargo fetch --locked: {fetch_err})"
        )
    verify = subprocess.run(
        [sys.executable, "-B", str(resolver)],
        cwd=str(worktree_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if verify.returncode != 0:
        verify_err = verify.stderr.strip() or verify.stdout.strip()
        raise RatchetError(
            f"{label}: locked Jolt provider checkout still unavailable after cargo fetch --locked: "
            f"{verify_err}"
        )


def invoke_checker(
    checker_script: Path,
    cwd: Path,
    env: dict[str, str],
    report_path: Path,
) -> tuple[int, str, str, object]:
    proc = subprocess.run(
        [
            sys.executable,
            str(checker_script),
            "--require-lines",
            "--report-json",
            str(report_path),
        ],
        cwd=str(cwd),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    report_data: object = None
    if report_path.is_file():
        try:
            report_data = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            report_data = None
    return proc.returncode, proc.stdout, proc.stderr, report_data


def _verify_commit(repo_dir: Path, rev: str, label: str) -> str:
    if not rev or not rev.strip():
        raise RatchetError(f"{label} is required for ratcheted citation checks")
    if rev.startswith("-"):
        raise RatchetError(f"invalid {label} {rev!r}")
    verify = subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "--verify", f"{rev}^{{commit}}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if verify.returncode != 0:
        raise RatchetError(f"invalid {label} {rev!r}: {verify.stderr.strip()}")
    resolved = verify.stdout.strip()
    if not resolved:
        raise RatchetError(f"invalid {label} {rev!r}: empty resolved SHA")
    return resolved


def resolve_base_commit(
    repo_dir: Path,
    base_sha: str,
    pr_head_sha: str | None = None,
) -> str:
    """Resolve and verify the baseline commit for the ratchet.

    When `pr_head_sha` is supplied (GitHub Actions `pull_request` checkouts), use `HEAD^1` if
    `HEAD` is a 2-parent merge commit whose second parent is `pr_head_sha`, fall back to
    `base_sha` when `HEAD` itself is `pr_head_sha`, and fail closed otherwise.
    """
    if not base_sha or not base_sha.strip():
        raise RatchetError("base commit SHA is required for ratcheted citation checks")
    if base_sha.startswith("-"):
        raise RatchetError(f"invalid base commit {base_sha!r}")

    if pr_head_sha is None:
        return _verify_commit(repo_dir, base_sha, "base commit")

    resolved_pr_head = _verify_commit(repo_dir, pr_head_sha, "PR head commit")
    rev_list = subprocess.run(
        ["git", "-C", str(repo_dir), "rev-list", "--parents", "-n", "1", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if rev_list.returncode != 0:
        raise RatchetError(
            f"failed to inspect HEAD parents: {rev_list.stderr.strip()}"
        )
    parts = rev_list.stdout.strip().split()
    if not parts:
        raise RatchetError("failed to inspect HEAD parents: empty git rev-list output")

    head_sha, *parents = parts
    if head_sha == resolved_pr_head:
        return _verify_commit(repo_dir, base_sha, "base commit")

    if len(parents) == 2:
        first_parent, second_parent = parents
        if second_parent != resolved_pr_head:
            raise RatchetError(
                f"checked-out merge commit {head_sha} has second parent {second_parent}, "
                f"expected PR head {resolved_pr_head}"
            )
        return _verify_commit(repo_dir, first_parent, "merge base parent commit")

    raise RatchetError(
        f"checked-out HEAD {head_sha} is neither PR head {resolved_pr_head} nor a "
        f"2-parent merge commit (found {len(parents)} parent(s))"
    )


def run_ratchet(
    repo_dir: Path,
    base_sha: str,
    checker_script: Path | None = None,
    runner: Callable[[Path, Path, dict[str, str], Path], tuple[int, str, str, object]] | None = None,
    pr_head_sha: str | None = None,
) -> int:
    """Run the fail-closed base-vs-head citation ratchet in `repo_dir`."""
    repo_dir = repo_dir.resolve()
    resolved_base = resolve_base_commit(repo_dir, base_sha, pr_head_sha=pr_head_sha)

    checker = (
        checker_script.resolve()
        if checker_script is not None
        else Path(__file__).resolve().with_name("check_citations.py")
    )
    run_fn = invoke_checker if runner is None else runner

    env = dict(os.environ)
    env.setdefault(
        "CARGO_TARGET_DIR",
        str(repo_dir / "BinaryJoltQed" / "scripts" / "citations" / "items" / "target"),
    )
    raw_fixtures = env.get("BJQ_FIXTURES") or os.path.join("..", "bjq-fixtures")
    env["BJQ_FIXTURES"] = str((repo_dir / raw_fixtures).resolve())

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        head_report = tmp_path / "head.json"
        head_rc, head_out, head_err, head_data = run_fn(checker, repo_dir, env, head_report)
        sys.stdout.write(head_out)
        sys.stderr.write(head_err)
        head_records = validate_checker_result("head", head_rc, head_out, head_data)
        if not head_records:
            return EXIT_OK

        base_dir = tmp_path / "base"
        add = subprocess.run(
            [
                "git",
                "-C",
                str(repo_dir),
                "worktree",
                "add",
                "--quiet",
                "--detach",
                str(base_dir),
                resolved_base,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if add.returncode != 0:
            raise RatchetError(
                f"git worktree add failed for {resolved_base}: {add.stderr.strip()}"
            )

        base_report = tmp_path / "base.json"
        cleanup_error: str | None = None
        body_failed = True
        try:
            ensure_provider_checkout(base_dir, env, f"base {resolved_base}")
            base_rc, base_out, base_err, base_data = run_fn(checker, base_dir, env, base_report)
            body_failed = False
        finally:
            remove = subprocess.run(
                ["git", "-C", str(repo_dir), "worktree", "remove", "--force", str(base_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            if remove.returncode != 0:
                cleanup_error = (
                    f"git worktree remove failed (exit {remove.returncode}): "
                    f"{remove.stderr.strip() or remove.stdout.strip()}"
                )
                if body_failed:
                    print(f"ERROR: {cleanup_error}", file=sys.stderr)

        if base_err:
            sys.stderr.write(base_err)
        if cleanup_error is not None:
            raise RatchetError(cleanup_error)

        try:
            base_records = validate_checker_result(
                f"base {resolved_base}", base_rc, base_out, base_data
            )
        except RatchetError:
            if base_out:
                sys.stderr.write(base_out)
            raise

    mapper = git_line_mapper(repo_dir, resolved_base)
    new_failures = find_new_failures(head_records, base_records, mapper)
    if new_failures:
        print(
            f"\nERROR: {len(new_failures)} newly broken Rust citation(s) "
            f"relative to {resolved_base}:",
            file=sys.stderr,
        )
        for rec in new_failures:
            print(f"FAIL {rec['message']}", file=sys.stderr)
        return EXIT_FINDINGS

    print(
        f"citation ratchet passed: 0 new failures relative to {resolved_base} "
        f"({len(head_records)} pre-existing on head, {len(base_records)} on base)"
    )
    return EXIT_OK


def parse_args(argv: list[str]) -> tuple[Path, str, str | None]:
    repo_dir = Path(".")
    base_sha = ""
    pr_head_sha: str | None = None
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--base":
            if i + 1 >= len(argv) or not argv[i + 1].strip() or argv[i + 1].startswith("-"):
                raise RatchetError("--base requires a commit SHA")
            base_sha = argv[i + 1]
            i += 2
        elif arg == "--pr-head":
            if i + 1 >= len(argv) or not argv[i + 1].strip() or argv[i + 1].startswith("-"):
                raise RatchetError("--pr-head requires a commit SHA")
            pr_head_sha = argv[i + 1]
            i += 2
        elif arg == "--repo":
            if i + 1 >= len(argv) or not argv[i + 1] or argv[i + 1].startswith("-"):
                raise RatchetError("--repo requires a directory path")
            repo_dir = Path(argv[i + 1])
            i += 2
        else:
            raise RatchetError(f"unknown argument: {arg}")
    if not base_sha.strip():
        raise RatchetError("--base <commit> is required")
    return repo_dir, base_sha, pr_head_sha


def main(argv: list[str] | None = None) -> int:
    repo_dir, base_sha, pr_head_sha = parse_args(sys.argv[1:] if argv is None else argv)
    return run_ratchet(repo_dir, base_sha, pr_head_sha=pr_head_sha)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except RatchetError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(EXIT_ERROR)
