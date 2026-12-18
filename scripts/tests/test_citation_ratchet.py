import contextlib
import io
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
CITATIONS_DIR = ROOT / "BinaryJoltQed" / "scripts" / "citations"
LOCKED_JOLT_SCRIPT = ROOT / "scripts" / "locked_jolt.py"
JOLT_SOURCE = "git+https://github.com/a16z/jolt?branch=extension-points#"
if str(CITATIONS_DIR) not in sys.path:
    sys.path.insert(0, str(CITATIONS_DIR))

import check_citations  # noqa: E402
import convert  # noqa: E402
import ratchet  # noqa: E402


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _init_repo(root: Path, files: dict[str, str]) -> str:
    _git(root, "init", "-q")
    _git(root, "config", "user.name", "Test")
    _git(root, "config", "user.email", "test@example.com")
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "base")
    return _git(root, "rev-parse", "HEAD")


def _sample_record(line: int = 1, count: int = 10) -> tuple[str, dict]:
    msg = (
        f"BinaryJoltQed/doc.md:{line}  crates/a/foo.rs:99: "
        f"lines 99-99 outside crates/a/foo.rs ({count} lines)"
    )
    rec = {
        "file": "BinaryJoltQed/doc.md",
        "line": line,
        "occ": 0,
        "kind": "lines_outside",
        "shown": "crates/a/foo.rs:99",
        "target": "crates/a/foo.rs",
        "detail": "lines 99-99",
        "message": msg,
    }
    return msg, rec


def _sample_report(records: list[dict], resolved: int = 1) -> tuple[str, dict]:
    lines = [f"FAIL {rec['message']}" for rec in records]
    lines.append(
        f"citations: {resolved} resolved (0 by item, {resolved} line-only, 0 whole-file), "
        f"0 external, {len(records)} failing"
    )
    report = {
        "schema_version": 1,
        "resolved": resolved,
        "counts": {"item": 0, "lines": resolved, "file": 0},
        "external": 0,
        "failing": len(records),
        "failures": records,
    }
    return "\n".join(lines) + "\n", report


class CitationRatchetTests(unittest.TestCase):
    # keep: (e) ratchet rejects empty output, abnormal exits, and summary/diagnostic mismatches
    def test_validate_checker_result_fails_closed(self):
        msg, rec = _sample_record()
        out, report = _sample_report([rec])

        with self.assertRaises(ratchet.RatchetError):
            ratchet.validate_checker_result("head", 0, "", report)
        with self.assertRaises(ratchet.RatchetError):
            ratchet.validate_checker_result("head", 0, out, report)
        with self.assertRaises(ratchet.RatchetError):
            ratchet.validate_checker_result("head", 2, out, report)
        with self.assertRaises(ratchet.RatchetError):
            ratchet.validate_checker_result(
                "head",
                1,
                "citations: 1 resolved (0 by item, 1 line-only, 0 whole-file), 0 external, 1 failing\n",
                report,
            )
        with self.assertRaises(ratchet.RatchetError):
            ratchet.validate_checker_result("head", 1, out, None)
        with self.assertRaises(ratchet.RatchetError):
            ratchet.validate_checker_result("head", 1, out + "trailing\n", report)
        for bad_report in (
            {**report, "schema_version": True},
            {**report, "resolved": 1.0},
            {**report, "external": 1},
            {**report, "failing": True},
            {**report, "counts": {"item": 0, "lines": 1.0, "file": 0}},
            {**report, "counts": {"item": 1, "lines": 0, "file": 0}},
            {**report, "failures": [{**rec, "message": msg + "\nextra"}]},
        ):
            with self.assertRaises(ratchet.RatchetError):
                ratchet.validate_checker_result("head", 1, out, bad_report)

        validated = ratchet.validate_checker_result("head", 1, out, report)
        self.assertEqual(len(validated), 1)
        self.assertEqual(validated[0]["message"], msg)

    # keep: (e) base operational errors fail closed without swallowing base stderr, and cleanup failures abort
    def test_run_ratchet_surfaces_base_stderr_and_worktree_remove_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            base_sha = _init_repo(
                repo,
                {
                    "BinaryJoltQed/scripts/citations/whole_files.list": "",
                    "crates/a/foo.rs": "fn f() {}\n" * 10,
                    "BinaryJoltQed/doc.md": "See `crates/a/foo.rs:99`.\n",
                },
            )
            _, rec = _sample_record()
            head_out, head_report = _sample_report([rec])

            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(ratchet.RatchetError):
                    ratchet.run_ratchet(
                        repo,
                        base_sha,
                        runner=lambda _c, _d, _e, _p: (0, "", "", None),
                    )

            calls = 0

            def base_crash_runner(_checker, _cwd, _env, _report_path):
                nonlocal calls
                calls += 1
                if calls == 1:
                    return 1, head_out, "", head_report
                return 2, head_out, "base operational boom\n", head_report

            stderr_buf = io.StringIO()
            stdout_buf = io.StringIO()
            with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
                with self.assertRaises(ratchet.RatchetError):
                    ratchet.run_ratchet(repo, base_sha, runner=base_crash_runner)
            self.assertIn("base operational boom", stderr_buf.getvalue())

            real_run = subprocess.run

            def fail_worktree_remove(cmd, *args, **kwargs):
                if isinstance(cmd, list) and "worktree" in cmd and "remove" in cmd:
                    real_run(cmd, *args, **kwargs)
                    return subprocess.CompletedProcess(cmd, 1, "", "simulated remove error\n")
                return real_run(cmd, *args, **kwargs)

            with mock.patch("ratchet.subprocess.run", side_effect=fail_worktree_remove):
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaisesRegex(ratchet.RatchetError, "git worktree remove failed"):
                        ratchet.run_ratchet(
                            repo,
                            base_sha,
                            checker_script=CITATIONS_DIR / "check_citations.py",
                        )

    # keep: (b) swapping a broken and valid citation between lines in the same file must fail
    def test_repair_one_and_break_another_in_same_file_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            base_sha = _init_repo(
                repo,
                {
                    "BinaryJoltQed/scripts/citations/whole_files.list": "",
                    "crates/a/foo.rs": "fn f() {}\n" * 10,
                    "BinaryJoltQed/doc.md": (
                        "First paragraph cites `crates/a/foo.rs:99`.\n\n"
                        "Second paragraph cites `crates/a/foo.rs:1`.\n"
                    ),
                },
            )
            (repo / "BinaryJoltQed/doc.md").write_text(
                "First paragraph cites `crates/a/foo.rs:1`.\n\n"
                "Second paragraph cites `crates/a/foo.rs:99`.\n",
                encoding="utf-8",
            )
            _git(repo, "commit", "-am", "swap citations")

            stderr_buf = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr_buf):
                rc = ratchet.run_ratchet(
                    repo,
                    base_sha,
                    checker_script=CITATIONS_DIR / "check_citations.py",
                )
            self.assertEqual(rc, ratchet.EXIT_FINDINGS)
            self.assertIn("BinaryJoltQed/doc.md:3", stderr_buf.getvalue())

    # keep: (b) growing the cited Rust file or shifting lines above an old failure stays green
    def test_rust_file_growth_and_shifted_doc_lines_pass_without_false_positive(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            base_sha = _init_repo(
                repo,
                {
                    "BinaryJoltQed/scripts/citations/whole_files.list": "",
                    "crates/a/foo.rs": "fn f() {}\n" * 10,
                    "BinaryJoltQed/doc.md": (
                        "Header line.\n\n"
                        "Broken ref `crates/a/foo.rs:99`.\n"
                    ),
                },
            )
            (repo / "crates/a/foo.rs").write_text("fn f() {}\n" * 11, encoding="utf-8")
            (repo / "BinaryJoltQed/doc.md").write_text(
                "Inserted line 1.\n"
                "Editorial aside\u2028@@ appendix reference\n"
                "Header line.\n\n"
                "Broken ref `crates/a/foo.rs:99`.\n",
                encoding="utf-8",
            )
            _git(repo, "commit", "-am", "grow rust file and shift doc")

            stderr_buf = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr_buf):
                rc = ratchet.run_ratchet(
                    repo,
                    base_sha,
                    checker_script=CITATIONS_DIR / "check_citations.py",
                )
            self.assertEqual(rc, ratchet.EXIT_OK, stderr_buf.getvalue())

            # Deleting lines above the old broken citation shifts its line number down.
            (repo / "BinaryJoltQed/doc.md").write_text(
                "Broken ref `crates/a/foo.rs:99`.\n",
                encoding="utf-8",
            )
            _git(repo, "commit", "-am", "delete header above broken ref")
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rc = ratchet.run_ratchet(
                    repo,
                    base_sha,
                    checker_script=CITATIONS_DIR / "check_citations.py",
                )
            self.assertEqual(rc, ratchet.EXIT_OK)

    # keep: (e) binary/NUL diffs without text hunks fail closed instead of mapping lines unchanged
    def test_binary_diff_without_text_hunks_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            base_sha = _init_repo(
                repo,
                {
                    "BinaryJoltQed/scripts/citations/whole_files.list": "",
                    "crates/a/foo.rs": "fn f() {}\n" * 10,
                    "BinaryJoltQed/doc.md": "Broken ref `crates/a/foo.rs:99`.\n",
                },
            )
            (repo / "BinaryJoltQed/doc.md").write_bytes(
                b"Prefix\x00note\nBroken ref `crates/a/foo.rs:99`.\n"
            )
            _git(repo, "commit", "-am", "introduce NUL byte in citing doc")
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaisesRegex(ratchet.RatchetError, "binary diff|text hunks"):
                    ratchet.run_ratchet(
                        repo,
                        base_sha,
                        checker_script=CITATIONS_DIR / "check_citations.py",
                    )

        with self.assertRaises(ratchet.RatchetError):
            ratchet.parse_diff_hunks(
                b"diff --git a/doc.md b/doc.md\nindex 1111111..2222222 100644\n"
            )
        self.assertEqual(
            ratchet.parse_diff_hunks(
                b"diff --git a/doc.md b/doc.md\nold mode 100644\nnew mode 100755\n"
            ),
            [],
        )

    # keep: (b) synthetic PR merge uses live HEAD^1 baseline, direct head falls back, mismatches fail closed
    def test_pr_merge_uses_first_parent_baseline_and_validates_parents(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            stale_base = _init_repo(
                repo,
                {
                    "BinaryJoltQed/scripts/citations/whole_files.list": "",
                    "crates/a/foo.rs": "fn f() {}\n" * 10,
                    "BinaryJoltQed/doc.md": "See `crates/a/foo.rs:10`.\n",
                    "BinaryJoltQed/other.md": "See `crates/a/foo.rs:1`.\n",
                },
            )
            # Advance the target branch so doc.md:10 is already broken on live_base.
            (repo / "crates/a/foo.rs").write_text("fn f() {}\n" * 5, encoding="utf-8")
            _git(repo, "commit", "-am", "live base shrinks foo.rs")
            live_base = _git(repo, "rev-parse", "HEAD")

            # Fork a PR branch from stale_base that only touches an unrelated doc.
            _git(repo, "checkout", "-q", "-b", "pr-branch", stale_base)
            (repo / "BinaryJoltQed/other.md").write_text(
                "Updated unrelated note citing `crates/a/foo.rs:1`.\n",
                encoding="utf-8",
            )
            _git(repo, "commit", "-am", "pr edit")
            pr_head = _git(repo, "rev-parse", "HEAD")

            # Direct non-merge checkout of pr_head falls back to --base.
            self.assertEqual(
                ratchet.resolve_base_commit(repo, stale_base, pr_head_sha=pr_head),
                stale_base,
            )

            # Build a synthetic merge commit with parents (live_base, pr_head).
            _git(repo, "checkout", "-q", "--detach", live_base)
            _git(repo, "merge", "-q", "--no-ff", pr_head, "-m", "synthetic PR merge")
            self.assertEqual(
                ratchet.resolve_base_commit(repo, stale_base, pr_head_sha=pr_head),
                live_base,
            )
            stderr_buf = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr_buf):
                rc = ratchet.run_ratchet(
                    repo,
                    stale_base,
                    checker_script=CITATIONS_DIR / "check_citations.py",
                    pr_head_sha=pr_head,
                )
            self.assertEqual(rc, ratchet.EXIT_OK, stderr_buf.getvalue())

            # A newly broken citation on the PR branch must still fail in the synthetic merge.
            _git(repo, "checkout", "-q", "pr-branch")
            (repo / "BinaryJoltQed/other.md").write_text(
                "Newly broken ref `crates/a/foo.rs:88`.\n",
                encoding="utf-8",
            )
            _git(repo, "commit", "-am", "pr breaks citation")
            bad_pr_head = _git(repo, "rev-parse", "HEAD")
            _git(repo, "checkout", "-q", "--detach", live_base)
            _git(repo, "merge", "-q", "--no-ff", bad_pr_head, "-m", "synthetic PR merge with bug")
            stderr_buf = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr_buf):
                rc = ratchet.run_ratchet(
                    repo,
                    stale_base,
                    checker_script=CITATIONS_DIR / "check_citations.py",
                    pr_head_sha=bad_pr_head,
                )
            self.assertEqual(rc, ratchet.EXIT_FINDINGS)
            self.assertIn("BinaryJoltQed/other.md:1", stderr_buf.getvalue())

            # Mismatched second parent or non-matching non-merge HEAD must fail closed.
            with self.assertRaisesRegex(ratchet.RatchetError, "second parent"):
                ratchet.resolve_base_commit(repo, stale_base, pr_head_sha=stale_base)
            _git(repo, "checkout", "-q", "--detach", live_base)
            with self.assertRaisesRegex(ratchet.RatchetError, "neither PR head"):
                ratchet.resolve_base_commit(repo, stale_base, pr_head_sha=bad_pr_head)

            # If pr_head itself is a merge commit and checked out directly, still fall back to --base.
            _git(repo, "checkout", "-q", "pr-branch")
            _git(repo, "merge", "-q", "--no-ff", live_base, "-m", "author merges base into PR")
            merge_pr_head = _git(repo, "rev-parse", "HEAD")
            self.assertEqual(
                ratchet.resolve_base_commit(repo, stale_base, pr_head_sha=merge_pr_head),
                stale_base,
            )

            with self.assertRaises(ratchet.RatchetError):
                ratchet.parse_args(["--base", stale_base, "--pr-head", "--repo"])

    # keep: (b) unchanged multiline citations stay grandfathered while newly added ones fail
    def test_multiline_citation_grandfathered_and_new_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            base_sha = _init_repo(
                repo,
                {
                    "BinaryJoltQed/scripts/citations/whole_files.list": "",
                    "crates/a/foo.rs": "fn f() {}\n" * 10,
                    "BinaryJoltQed/doc.md": "See `crates/a/foo.rs:1,\n99`.\n",
                },
            )
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rc = ratchet.run_ratchet(
                    repo,
                    base_sha,
                    checker_script=CITATIONS_DIR / "check_citations.py",
                )
            self.assertEqual(rc, ratchet.EXIT_OK)

            (repo / "BinaryJoltQed/doc.md").write_text(
                "See `crates/a/foo.rs:1,\n99`.\n\nAlso `crates/a/foo.rs:2,\n88`.\n",
                encoding="utf-8",
            )
            _git(repo, "commit", "-am", "add multiline broken citation")

            stderr_buf = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr_buf):
                rc = ratchet.run_ratchet(
                    repo,
                    base_sha,
                    checker_script=CITATIONS_DIR / "check_citations.py",
                )
            self.assertEqual(rc, ratchet.EXIT_FINDINGS)
            self.assertIn("crates/a/foo.rs:2,\\n88", stderr_buf.getvalue())

    # keep: (b) relative and default BJQ_FIXTURES resolve from head so base never sees them as external
    def test_relative_and_default_fixtures_resolve_across_base_worktree(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            fixtures = parent / "bjq-fixtures"
            fixtures.mkdir()
            _init_repo(fixtures, {"src/gen.rs": "fn g() {}\n" * 10})

            repo = parent / "repo"
            repo.mkdir()
            base_sha = _init_repo(
                repo,
                {
                    "BinaryJoltQed/scripts/citations/whole_files.list": "",
                    "BinaryJoltQed/doc.md": "See `bjq-fixtures/src/gen.rs:99`.\n",
                },
            )

            with mock.patch.dict(os.environ, {"BJQ_FIXTURES": "../bjq-fixtures"}):
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    rc = ratchet.run_ratchet(
                        repo,
                        base_sha,
                        checker_script=CITATIONS_DIR / "check_citations.py",
                    )
            self.assertEqual(rc, ratchet.EXIT_OK)

            env_without_fixtures = {k: v for k, v in os.environ.items() if k != "BJQ_FIXTURES"}
            with mock.patch.dict(os.environ, env_without_fixtures, clear=True):
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    rc = ratchet.run_ratchet(
                        repo,
                        base_sha,
                        checker_script=CITATIONS_DIR / "check_citations.py",
                    )
            self.assertEqual(rc, ratchet.EXIT_OK)

            (repo / "BinaryJoltQed/doc.md").write_text(
                "See `bjq-fixtures/src/gen.rs:99` and `bjq-fixtures/src/gen.rs:88`.\n",
                encoding="utf-8",
            )
            _git(repo, "commit", "-am", "add broken fixture citation")
            with mock.patch.dict(os.environ, {"BJQ_FIXTURES": "../bjq-fixtures"}):
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    rc = ratchet.run_ratchet(
                        repo,
                        base_sha,
                        checker_script=CITATIONS_DIR / "check_citations.py",
                    )
            self.assertEqual(rc, ratchet.EXIT_FINDINGS)

    # keep: (e) unresolvable --base fails with exit 2 even when head has zero citation failures
    def test_unresolvable_base_fails_even_when_head_is_clean(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _init_repo(
                repo,
                {
                    "BinaryJoltQed/scripts/citations/whole_files.list": "",
                    "crates/a/foo.rs": "fn f() {}\n" * 10,
                    "BinaryJoltQed/doc.md": "See `crates/a/foo.rs:1`.\n",
                },
            )
            proc = subprocess.run(
                [
                    sys.executable,
                    str(CITATIONS_DIR / "ratchet.py"),
                    "--repo",
                    str(repo),
                    "--base",
                    "nonexistent-base-commit",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, ratchet.EXIT_ERROR)

    # keep: (e) item helper I/O errors fail operationally while Rust syntax errors remain findings
    def test_rust_items_distinguishes_parse_error_from_io_error(self):
        parsed_err = subprocess.CompletedProcess(
            ["cargo"], 0, "PARSE_ERROR\tcrates/a/foo.rs\texpected fn\n", ""
        )
        with mock.patch.object(check_citations.subprocess, "run", return_value=parsed_err):
            result = check_citations.rust_items(["crates/a/foo.rs"])
        self.assertEqual(result, {"crates/a/foo.rs": "expected fn"})
        checker = check_citations.Checker({"crates/a/foo.rs": 10}, require_lines=True)
        checker.scan("BinaryJoltQed/doc.md", "See `crates/a/foo.rs::foo`.\n")
        checker.resolve_items(result)
        self.assertEqual(len(checker.failure_records), 1)
        self.assertEqual(checker.failure_records[0]["kind"], "parse_error")

        io_err = subprocess.CompletedProcess(
            ["cargo"], 1, "", "IO_ERROR\tcrates/a/foo.rs\tmissing\n"
        )
        with mock.patch.object(check_citations.subprocess, "run", return_value=io_err):
            with self.assertRaises(check_citations.CheckerError):
                check_citations.rust_items(["crates/a/foo.rs"])

    # keep: (a) check_citations distinguishes operational usage errors (exit 2) from findings (exit 1)
    def test_checker_exits_2_on_operational_usage_error(self):
        for args in (["--bogus-flag"], ["--report-json", "--require-lines"]):
            proc = subprocess.run(
                [sys.executable, str(CITATIONS_DIR / "check_citations.py"), *args],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, check_citations.EXIT_ERROR)

    # keep: (b) ratchet fetches a cold base provider checkout on cache miss and stays offline when cached
    def test_base_provider_checkout_fetched_on_cache_miss_and_cached_offline(self):
        def lock_for(rev: str) -> str:
            return (
                "version = 4\n\n"
                "[[package]]\n"
                'name = "jolt-verifier"\n'
                'version = "0.1.0"\n'
                f'source = "{JOLT_SOURCE}{rev}"\n'
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            upstream_origin = root / "upstream-origin"
            upstream_origin.mkdir()
            rev_base = _init_repo(
                upstream_origin,
                {"crates/jolt-verifier/src/foo.rs": "fn f() {}\n" * 5},
            )
            (upstream_origin / "crates/jolt-verifier/src/foo.rs").write_text(
                "fn f() {}\n" * 2,
                encoding="utf-8",
            )
            _git(upstream_origin, "commit", "-am", "shrink upstream foo.rs")
            rev_head = _git(upstream_origin, "rev-parse", "HEAD")

            cargo_home = root / "cargo-home"
            checkouts = cargo_home / "git" / "checkouts" / "jolt-test"
            checkouts.mkdir(parents=True)
            head_checkout = checkouts / rev_head[:7]
            subprocess.run(
                ["git", "clone", "-q", str(upstream_origin), str(head_checkout)],
                check=True,
            )
            _git(head_checkout, "checkout", "-q", "--detach", rev_head)

            repo = root / "repo"
            repo.mkdir()
            base_sha = _init_repo(
                repo,
                {
                    "BinaryJoltQed/scripts/citations/whole_files.list": "",
                    "scripts/locked_jolt.py": LOCKED_JOLT_SCRIPT.read_text(encoding="utf-8"),
                    "Cargo.toml": "[workspace]\n",
                    "Cargo.lock": lock_for(rev_base),
                    "BinaryJoltQed/doc.md": (
                        "See `upstream/crates/jolt-verifier/src/foo.rs:99`.\n"
                    ),
                },
            )
            (repo / "Cargo.lock").write_text(lock_for(rev_head), encoding="utf-8")
            _git(repo, "commit", "-am", "bump provider pin")

            fake_bin = root / "bin"
            fake_bin.mkdir()
            fetch_log = root / "fetch.log"
            fake_cargo = fake_bin / "cargo"
            fake_cargo.write_text(
                f"#!{sys.executable}\n"
                "import importlib.util, os, subprocess, sys\n"
                "from pathlib import Path\n"
                f"with open({str(fetch_log)!r}, 'a', encoding='utf-8') as log:\n"
                "    log.write(' '.join(sys.argv[1:]) + '\\n')\n"
                "if os.environ.get('FAKE_CARGO_FAIL') == '1':\n"
                "    sys.stderr.write('simulated fetch failure\\n')\n"
                "    sys.exit(1)\n"
                "if sys.argv[1:] != ['fetch', '--locked']:\n"
                "    sys.stderr.write(f'unexpected cargo args: {sys.argv[1:]!r}\\n')\n"
                "    sys.exit(2)\n"
                "spec = importlib.util.spec_from_file_location('locked_jolt', Path('scripts/locked_jolt.py'))\n"
                "mod = importlib.util.module_from_spec(spec)\n"
                "spec.loader.exec_module(mod)\n"
                "rev = mod.locked_revision(Path('Cargo.toml'))\n"
                f"dest = Path({str(checkouts)!r}) / rev[:7]\n"
                f"subprocess.run(['git', 'clone', '-q', {str(upstream_origin)!r}, str(dest)], check=True)\n"
                "subprocess.run(['git', '-C', str(dest), 'checkout', '-q', '--detach', rev], check=True)\n",
                encoding="utf-8",
            )
            fake_cargo.chmod(fake_cargo.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

            env_patch = {
                "CARGO_HOME": str(cargo_home),
                "PATH": f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}",
            }

            # Cold base cache miss: ratchet fetches rev_base and passes on the pre-existing failure.
            with mock.patch.dict(os.environ, env_patch):
                stderr_buf = io.StringIO()
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr_buf):
                    rc = ratchet.run_ratchet(
                        repo,
                        base_sha,
                        checker_script=CITATIONS_DIR / "check_citations.py",
                    )
            self.assertEqual(rc, ratchet.EXIT_OK, stderr_buf.getvalue())
            self.assertEqual(fetch_log.read_text(encoding="utf-8").splitlines(), ["fetch --locked"])

            # Warm cache: ratchet does not invoke cargo at all.
            fetch_log.unlink()
            with mock.patch.dict(os.environ, env_patch):
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    rc = ratchet.run_ratchet(
                        repo,
                        base_sha,
                        checker_script=CITATIONS_DIR / "check_citations.py",
                    )
            self.assertEqual(rc, ratchet.EXIT_OK)
            self.assertFalse(fetch_log.exists())

            # An unchanged citation valid at rev_base (5 lines) but outside rev_head (2 lines)
            # fails as new when only the provider pin bumps.
            (repo / "Cargo.lock").write_text(lock_for(rev_base), encoding="utf-8")
            (repo / "BinaryJoltQed/doc.md").write_text(
                "See `upstream/crates/jolt-verifier/src/foo.rs:99`.\n"
                "And `upstream/crates/jolt-verifier/src/foo.rs:5`.\n",
                encoding="utf-8",
            )
            _git(repo, "commit", "-am", "base with unchanged citation valid at rev_base")
            pin_base_sha = _git(repo, "rev-parse", "HEAD")

            (repo / "Cargo.lock").write_text(lock_for(rev_head), encoding="utf-8")
            _git(repo, "commit", "-am", "bump provider pin leaving doc unchanged")
            with mock.patch.dict(os.environ, env_patch):
                stderr_buf = io.StringIO()
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr_buf):
                    rc = ratchet.run_ratchet(
                        repo,
                        pin_base_sha,
                        checker_script=CITATIONS_DIR / "check_citations.py",
                    )
            self.assertEqual(rc, ratchet.EXIT_FINDINGS)
            self.assertIn("BinaryJoltQed/doc.md:2", stderr_buf.getvalue())
            self.assertNotIn("BinaryJoltQed/doc.md:1", stderr_buf.getvalue())

            # Cold base cache miss with failing cargo fetch fails closed and removes the worktree.
            shutil.rmtree(checkouts / rev_base[:7])
            with mock.patch.dict(os.environ, {**env_patch, "FAKE_CARGO_FAIL": "1"}):
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaisesRegex(ratchet.RatchetError, "simulated fetch failure"):
                        ratchet.run_ratchet(
                            repo,
                            base_sha,
                            checker_script=CITATIONS_DIR / "check_citations.py",
                        )
            self.assertEqual(len(_git(repo, "worktree", "list", "--porcelain").split("\n\n")), 1)

    # keep: (b) standalone CR preserves LF coordinate parity across checker/converter/ratchet and raw NUL hunks fail closed
    def test_standalone_cr_lf_coordinates_and_raw_nul_text_hunk(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            base_sha = _init_repo(
                repo,
                {
                    "BinaryJoltQed/scripts/citations/whole_files.list": "",
                    "crates/a/foo.rs": "fn f() {}\n" * 10,
                    "BinaryJoltQed/doc.md": "Broken ref `crates/a/foo.rs:99`.\n",
                },
            )
            doc = repo / "BinaryJoltQed/doc.md"
            doc.write_bytes(b"Prefix\rnote\nBroken ref `crates/a/foo.rs:99`.\n")
            _git(repo, "commit", "-am", "insert line with embedded CR")

            stderr_buf = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr_buf):
                rc = ratchet.run_ratchet(
                    repo,
                    base_sha,
                    checker_script=CITATIONS_DIR / "check_citations.py",
                )
            self.assertEqual(rc, ratchet.EXIT_OK, stderr_buf.getvalue())

            # Invoke convert.py with a stubbed item table on a file containing embedded CR and
            # assert the exact rewritten bytes on disk.
            conv_doc = repo / "BinaryJoltQed/conv.md"
            conv_doc.write_bytes(b"Prefix\rnote\nSee `crates/a/foo.rs:1` and `:2`.\n")
            _git(repo, "add", "BinaryJoltQed/conv.md")
            _git(repo, "commit", "-q", "-m", "add embedded-CR doc for converter")
            stub_items = {
                "crates/a/foo.rs": [("alpha", "fn", 1, 1), ("beta", "fn", 2, 2)]
            }
            old_cwd = os.getcwd()
            try:
                os.chdir(repo)
                with (
                    mock.patch.object(sys, "argv", ["convert.py", "--write", "BinaryJoltQed/conv.md"]),
                    mock.patch.object(check_citations.Checker, "load_items", return_value=stub_items),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    rc = convert.main()
            finally:
                os.chdir(old_cwd)
            self.assertEqual(rc, 0)
            self.assertEqual(
                conv_doc.read_bytes(),
                b"Prefix\rnote\nSee `crates/a/foo.rs::alpha` and `crates/a/foo.rs::beta`.\n",
            )

            # A newly broken citation after the embedded-CR line still fails at LF line 3.
            doc.write_bytes(
                b"Prefix\rnote\nBroken ref `crates/a/foo.rs:99`.\nNew `crates/a/foo.rs:88`.\n"
            )
            _git(repo, "commit", "-am", "add broken citation after embedded CR")
            stderr_buf = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr_buf):
                rc = ratchet.run_ratchet(
                    repo,
                    base_sha,
                    checker_script=CITATIONS_DIR / "check_citations.py",
                )
            self.assertEqual(rc, ratchet.EXIT_FINDINGS)
            self.assertIn("BinaryJoltQed/doc.md:3", stderr_buf.getvalue())

        # Direct raw NUL inside an LF-delimited text hunk fails closed.
        with self.assertRaisesRegex(ratchet.RatchetError, "NUL"):
            ratchet.parse_diff_hunks(
                b"diff --git a/doc.md b/doc.md\n@@ -1,0 +1,1 @@\n+prefix\x00note\n"
            )

        # End-to-end Git diff where NUL falls beyond Git's 8000-byte binary detection sample.
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            padding = "padding line\n" * 800
            base_sha = _init_repo(
                repo,
                {
                    "BinaryJoltQed/scripts/citations/whole_files.list": "",
                    "crates/a/foo.rs": "fn f() {}\n" * 10,
                    "BinaryJoltQed/doc.md": f"{padding}Broken ref `crates/a/foo.rs:99`.\n",
                },
            )
            (repo / "BinaryJoltQed/doc.md").write_bytes(
                padding.encode("utf-8") + b"late\x00note\nBroken ref `crates/a/foo.rs:99`.\n"
            )
            _git(repo, "commit", "-am", "insert late NUL past git binary sniff window")
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaisesRegex(ratchet.RatchetError, "NUL"):
                    ratchet.run_ratchet(
                        repo,
                        base_sha,
                        checker_script=CITATIONS_DIR / "check_citations.py",
                    )

    # keep: (b) standalone CR blank lines and table rows reset Markdown anchors without shifting LF coordinates
    def test_commonmark_cr_paragraph_and_table_boundaries(self):
        checker = check_citations.Checker({"crates/a/foo.rs": 10}, require_lines=True)
        checker.scan(
            "BinaryJoltQed/doc.md",
            "See `crates/a/foo.rs:1`.\r\rBare `:1`.\n",
        )
        self.assertEqual(len(checker.failure_records), 1)
        self.assertEqual(checker.failure_records[0]["kind"], "no_file_before")
        self.assertEqual(checker.failure_records[0]["line"], 1)
        self.assertIn("no file cited before it", checker.failure_records[0]["message"])

        table_checker = check_citations.Checker({"crates/a/foo.rs": 10}, require_lines=True)
        table_checker.scan(
            "BinaryJoltQed/doc.md",
            "See `crates/a/foo.rs:1`.\r| col | `:1` |\n",
        )
        self.assertEqual(len(table_checker.failure_records), 1)
        self.assertEqual(table_checker.failure_records[0]["kind"], "no_file_before")

        crlf_checker = check_citations.Checker({"crates/a/foo.rs": 10}, require_lines=True)
        crlf_checker.scan(
            "BinaryJoltQed/doc.md",
            "See `crates/a/foo.rs:1`.\r\nAnd `:2`.\n",
        )
        self.assertEqual(crlf_checker.failure_records, [])

    # keep: (b) literal pathspecs and inter-hunk-context=0 prevent unrelated edits from failing unchanged citations
    def test_literal_pathspecs_and_inter_hunk_context_preserve_unchanged_citations(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            base_sha = _init_repo(
                repo,
                {
                    "BinaryJoltQed/scripts/citations/whole_files.list": "",
                    "crates/a/foo.rs": "fn f() {}\n" * 10,
                    "BinaryJoltQed/a.md": "Valid `crates/a/foo.rs:1`.\n",
                    "BinaryJoltQed/[ab].md": "Pre-existing `crates/a/foo.rs:99`.\n",
                    "BinaryJoltQed/surrounded.md": (
                        "Above line.\n"
                        "Pre-existing `crates/a/foo.rs:99`.\n"
                        "Below line.\n"
                    ),
                },
            )
            # Editing a.md must not produce a hunk for the literal path [ab].md.
            (repo / "BinaryJoltQed/a.md").write_text(
                "Edited `crates/a/foo.rs:1`.\n",
                encoding="utf-8",
            )
            # With diff.interHunkContext=1, editing lines directly above and below an unchanged
            # citation must still leave the middle line mapped to base.
            _git(repo, "config", "diff.interHunkContext", "1")
            (repo / "BinaryJoltQed/surrounded.md").write_text(
                "Above line edited.\n"
                "Pre-existing `crates/a/foo.rs:99`.\n"
                "Below line edited.\n",
                encoding="utf-8",
            )
            _git(repo, "commit", "-am", "edit a.md and lines around unchanged citation")

            stderr_buf = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr_buf):
                rc = ratchet.run_ratchet(
                    repo,
                    base_sha,
                    checker_script=CITATIONS_DIR / "check_citations.py",
                )
            self.assertEqual(rc, ratchet.EXIT_OK, stderr_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
