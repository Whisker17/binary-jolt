import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.check_file_sizes import Source, functions, layout_groups, limit, violations


CHECK = Path(__file__).resolve().parents[1] / "check_file_sizes.py"
UPSTREAM = "scripts/line_cap_upstream.txt"
CHECKPOINT = "ci/line-cap-checkpoint.sha"
CHECKPOINT_REF = "refs/remotes/origin/ci/line-cap-checkpoint"


def code(lines, prefix="statement"):
    return "".join(f"{prefix}_{index}();\n" for index in range(lines))


class SizeRules(unittest.TestCase):
    def test_rule_boundaries(self):
        for L in (1000, 2000):
            cases = (
                (None, L, []),
                (None, L + 1, ["S1", "S2"]),
                (0, L + 1, ["S2"]),
                (L - 60, L, []),
                (L - 39, L + 1, []),
                (L - 40, L + 1, ["S2"]),
                (L + 1, L + 41, []),
                (L + 1, L + 42, ["S2"]),
                (2 * L, 2 * L + 1, []),
                (2 * L + 1, 2 * L + 2, ["S3"]),
                (2 * L + 1, 2 * L + 1, []),
                (2 * L + 1, 2 * L, []),
            )
            for base, head, expected in cases:
                with self.subTest(limit=L, base=base, head=head):
                    self.assertEqual([rule.split()[0] for rule in violations(base, head, L)], expected)

    def test_path_classes(self):
        for path in ("crate/tests/cases.rs", "crate/benches/run.rs", "a/tests.rs",
                     "a/core_tests.rs", "a/test_guard.py"):
            with self.subTest(path=path):
                self.assertEqual(limit(path), 2000)
        for path in ("crate/src/bench.rs", "crate/test/case.rs", "crate/tests", "a/test_guard.rs",
                     "a/core_tests.py", "a/testing/core.rs"):
            with self.subTest(path=path):
                self.assertEqual(limit(path), 1000)

    def test_blank_and_comment_only_lines(self):
        cases = (
            ("a.rs", "\n \t// comment\n#[test]\r\nstatement(); // code"),
            ("a.cu", "\n \t// comment\n#include <header.h>\nstatement(); // code"),
            ("a.py", "\n\t# comment\nstatement() # code\nfinal()"),
            ("a.sh", "\n\t# comment\nstatement # code\nfinal"),
            ("script", "#!/usr/bin/env bash\n\t# comment\nstatement # code\nfinal"),
        )
        for path, text in cases:
            with self.subTest(path=path):
                self.assertEqual(Source(path, text).size, 2)

    def test_report_recognizes_function_bodies(self):
        for path, text in (
            ("build.py", "# comment\nasync def build():\n    return 1\n"),
            ("kernel.cu", "__global__ void build()\n{\n    launch();\n}\n"),
            ("script.sh", "# with an unmatched brace {\nbuild() {\n    launch\n}\n"),
        ):
            with self.subTest(path=path):
                self.assertEqual([function.name for function in functions(Source(path, text))], ["build"])

    # keep: (a) the layout rule's group membership and exemptions
    def test_layout_groups_count_prefixed_source_files(self):
        root = "crates/binary-jolt-demo/src"
        groups = layout_groups([
            f"{root}/open.rs", f"{root}/open_site.rs", f"{root}/open_join.rs",
            f"{root}/open_join/entrance.rs", f"{root}/open_tests.rs", f"{root}/open_notes.md",
            f"{root}/route_plan/mod.rs", f"{root}/route_tests/mod.rs", f"{root}/route_cache/mod.rs",
            f"{root}/mod_tests.rs", f"{root}/__init__.py", f"{root}/lib.rs",
            "crates/other/src/open_a.rs", "crates/other/src/open_b.rs", "crates/other/src/open_c.rs",
        ])
        self.assertEqual(groups[root, "open"], {"open_site.rs", "open_tests.rs"})
        self.assertEqual(groups[root, "mod"], {"mod_tests.rs"})
        self.assertNotIn((root, "route"), groups)
        self.assertNotIn((root, ""), groups)
        self.assertFalse(any(folder.startswith("crates/other") for folder, _ in groups))

    # keep: (a) files that share a stem across extensions are separate members
    def test_layout_groups_count_each_extension(self):
        root = "crates/binary-jolt-demo/cuda"
        groups = layout_groups([f"{root}/binary_records.cu", f"{root}/binary_records.cuh",
                                f"{root}/binary_records_host.cpp"])
        self.assertEqual(len(groups[root, "binary"]), 3)


class GitChecks(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.git("init", "-q", "-b", "topic")
        self.git("config", "user.email", "test@example.test")
        self.git("config", "user.name", "File Size Test")
        self.git("config", "commit.gpgsign", "false")
        self.git("config", "core.hooksPath", str(self.root / "no-hooks"))
        upstream_date = {**os.environ, "GIT_AUTHOR_DATE": "1999-01-01T12:00:00+00:00",
                         "GIT_COMMITTER_DATE": "1999-01-01T12:00:00+00:00"}
        self.write("upstream.rs", "fn upstream() {}\n")
        self.upstream = self.commit("Upstream", env=upstream_date)
        self.write(UPSTREAM, f"# jolt-main: {self.upstream}\nupstream.rs\n")

    def git(self, *args, env=None, data=None):
        return subprocess.run(
            ["git", *args], cwd=self.root, check=True, capture_output=True, text=True, env=env, input=data
        ).stdout.strip()

    def write(self, path, contents):
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(contents, encoding="utf-8")

    def commit(self, message, env=None):
        self.git("add", "-A")
        self.git("commit", "-qm", message, "--allow-empty", env=env)
        return self.git("rev-parse", "HEAD")

    def baseline(self):
        self.commit("Baseline")
        self.git("branch", "base")

    def record_checkpoint(self, commit):
        self.write(CHECKPOINT, f"{commit}\n")
        snapshot = self.commit("Record the reviewed checkpoint")
        self.git("update-ref", CHECKPOINT_REF, snapshot)

    def check(self, *args, expected=0, error=None):
        options = args if "--base-tree" in args else ("--base", "base", *args)
        run = subprocess.run(
            [sys.executable, "-B", str(CHECK), *options],
            cwd=self.root, capture_output=True, text=True,
        )
        self.assertEqual(run.returncode, expected, run.stdout + run.stderr)
        if error:
            self.assertIn(error, run.stderr)
        else:
            self.assertEqual(run.stderr, "")
        return run.stdout

    def push_lint(self, *args, expected=0, env=None):
        run = subprocess.run(
            [sys.executable, "-B", "-m", "scripts.ci.push_lints", *args],
            cwd=self.root, capture_output=True, text=True,
            env={**os.environ, "PYTHONPATH": str(CHECK.parents[1]), "PUSH_LINTS_TOKEN": "",
                 "QUICK_LINTS_BASE": "", **(env or {})},
        )
        self.assertEqual(run.returncode, expected, run.stdout + run.stderr)
        return run

    def commit_oversized_source(self):
        self.write("restored.rs", "fn restore() { let kind = crate::instruction::Kind::ADD; }\n"
                   + code(1_000))
        return self.commit("Add the original source")

    def assert_push_lints_detect_violations(self, base, old_size):
        style = self.push_lint("style", base, expected=1)
        self.assertIn("restored.rs:1: [nominal-imports]", style.stdout)
        report = self.push_lint("sizes", base, "--report")
        self.assertIn(f"Crossed limit: restored.rs ({old_size} -> 1,001", report.stdout)
        caps = self.push_lint("sizes", base, expected=1)
        self.assertIn("restored.rs: S2", caps.stdout)
        return caps.stdout

    # keep: (b) rewinding a branch must check the lines restored by the push
    def test_push_rewind_diffs_the_old_tip(self):
        after = self.commit_oversized_source()
        self.write("restored.rs", "fn restore() {}\n")
        before = self.commit("Shorten the source")
        self.git("checkout", "--quiet", "--detach", after)

        base = self.push_lint("resolve", before).stdout.strip()
        self.assertEqual(base, before)
        self.assert_push_lints_detect_violations(base, old_size=1)

    # keep: (b) a rewind can restore an inventory that was valid in the common history
    def test_push_rewind_restores_a_previously_valid_inventory(self):
        after = self.commit("Install the original upstream inventory")
        pin = self.merge_upstream()
        self.write(UPSTREAM, f"# jolt-main: {pin}\nnew_upstream.rs\n")
        before = self.commit(f"Refresh the inventory\n\nUpstream-Sync: {pin}")
        self.push_lint("sizes", after)

        self.git("checkout", "--quiet", "--detach", after)
        self.push_lint("sizes", before)

    # keep: (b) a fresh checkout checks restored lines after fetching a divergent old tip
    def test_push_divergence_fetches_the_exact_old_tip(self):
        common = self.commit_oversized_source()
        self.write("restored.rs", "fn restore() {}\n")
        before = self.commit("Shorten the source on the old branch")
        self.git("checkout", "--quiet", "-b", "current", common)
        self.write("current.py", "print('new tip')\n")
        self.commit("Make a new tip on another branch")
        checkout = self.root / "fresh"
        self.git("clone", "--quiet", "--no-local", "--single-branch", "-b", "current",
                 str(self.root), str(checkout))
        self.root = checkout
        with self.assertRaises(subprocess.CalledProcessError):
            self.git("cat-file", "-e", before)

        base = self.push_lint("resolve", before).stdout.strip()
        self.assertEqual(base, before)
        self.assertEqual(self.git("rev-parse", "--is-shallow-repository"), "false")
        self.assert_push_lints_detect_violations(base, old_size=1)

    # keep: (b) unrelated inventory history still permits the source-size comparison
    def test_push_unrelated_old_tip_reports_inventory_and_size_errors(self):
        before = self.git("commit-tree", f"{self.upstream}^{{tree}}", "-m", "Unrelated tip")
        self.write("upstream.rs", code(1_001))
        self.commit("Grow a file listed in the candidate inventory")

        diagnostic = self.check("--base-tree", before, expected=1, error="inventory provenance failure")
        self.assertIn("upstream.rs: S2", diagnostic)
        self.assertIn("(1 -> 1,001)", diagnostic)
        report = self.check("--base-tree", before, "--report", error="inventory provenance failure")
        self.assertIn("Crossed limit: upstream.rs", report)

    # keep: (b) unavailable pre-push history still checks every current source file
    def test_push_missing_old_tip_checks_all_files(self):
        self.commit_oversized_source()
        self.write("upstream.rs", code(1_001))
        self.commit("Past review\n\nSize-Waiver: restored.rs: accepted an earlier size increase")
        self.git("remote", "add", "origin", str(self.root))

        resolved = self.push_lint("resolve", "f" * 40)
        self.assertIn("Checking all files.", resolved.stderr)
        self.assertEqual(resolved.stdout.strip(), "all")
        caps = self.assert_push_lints_detect_violations("all", old_size=0)
        self.assertIn("upstream.rs: S1", caps)

    # keep: (b) a malformed inventory must not stop the all-files size scan
    def test_push_missing_old_tip_reports_malformed_inventory_and_oversized_file(self):
        self.baseline()
        self.git("update-ref", "refs/remotes/origin/feat/binary-jolt", "HEAD")
        self.git("remote", "add", "origin", str(self.root))
        self.write(UPSTREAM, "# invalid header\nupstream.rs\n")
        self.write("upstream.rs", code(1_001))
        self.commit("Grow a file and corrupt the inventory header")

        base = self.push_lint("resolve", "f" * 40).stdout.strip()
        self.assertEqual(base, "all")
        caps = self.push_lint("sizes", base, expected=1)
        self.assertIn(UPSTREAM, caps.stderr)
        self.assertIn("# jolt-main:", caps.stderr)
        self.assertIn("upstream.rs: S1", caps.stdout)
        report = self.push_lint("sizes", base, "--report")
        self.assertIn("Crossed limit: upstream.rs", report.stdout)

    # keep: (b) a missing old tip cannot turn a candidate's new inventory into an exemption
    def test_push_missing_old_tip_rejects_unapproved_inventory(self):
        self.baseline()
        self.record_checkpoint(self.git("rev-parse", "HEAD"))
        self.git("remote", "add", "origin", str(self.root))
        feat = "refs/remotes/origin/feat/binary-jolt"
        self.git("update-ref", feat, "HEAD")
        self.write("upstream.rs", code(1_001))
        self.commit("Grow a previously exempt file")
        self.push_lint("sizes", "all")

        self.write("owned.rs", code(1_001))
        pin = self.commit("Add an owned file over the limit")
        paths = self.git("ls-tree", "-r", "--name-only", pin)
        self.write(UPSTREAM, f"# jolt-main: {pin}\n{paths}\n")
        self.commit("Invent a pin for the new file")

        base = self.push_lint("resolve", "f" * 40).stdout.strip()
        self.assertEqual(base, "all")
        caps = self.push_lint("sizes", base, expected=1)
        self.assertIn(f"requires an Upstream-Sync: {pin} trailer", caps.stderr)
        self.assertIn("owned.rs: S1", caps.stdout)

        self.git("update-ref", feat, "HEAD")
        before = "f" * 40
        caps = self.push_lint(
            "sizes", base, expected=1, env={"QUICK_LINTS_BASE": before},
        )
        self.assertIn(f"inventory provenance failure: the previous tip {before} is unavailable", caps.stderr)
        self.assertIn("merge base with origin/feat/binary-jolt is HEAD", caps.stderr)
        self.assertIn("owned.rs: S1", caps.stdout)
        self.assertIn("upstream.rs: S1", caps.stdout)

    # keep: (b) missing history requires independent inventory bytes even below the line caps
    def test_push_missing_old_tip_requires_an_independently_known_inventory(self):
        trusted = self.commit("Install the original upstream inventory")
        self.record_checkpoint(trusted)
        self.write("current.py", "print('new tip')\n")
        pin = self.commit("Add a separate file")
        feat = "refs/remotes/origin/feat/binary-jolt"
        self.git("update-ref", feat, "HEAD")

        base = self.push_lint("resolve", "f" * 40).stdout.strip()
        self.assertEqual(base, "all")
        caps = self.push_lint("sizes", base)
        self.assertIn("File size check passed.", caps.stdout)

        paths = self.git("ls-tree", "-r", "--name-only", pin)
        self.write(UPSTREAM, f"# jolt-main: {pin}\n{paths}\n")
        candidate = self.commit("Invent a pin without any oversized files")
        self.write(CHECKPOINT, f"{candidate}\n")
        self.commit("Claim the candidate inventory is the checkpoint")
        later_push = self.git("commit-tree", "HEAD^{tree}", "-p", "HEAD", "-m", "Advance feat again")
        for tip in ("HEAD", later_push):
            with self.subTest(feat_tip=tip):
                self.git("update-ref", feat, tip)
                caps = self.push_lint("sizes", base, expected=1)
                self.assertIn("inventory provenance failure", caps.stderr)

        self.git("checkout", "--quiet", "--detach", trusted)
        self.git("update-ref", feat, trusted)
        caps = self.push_lint("sizes", base)
        self.assertIn("File size check passed.", caps.stdout)

    # keep: (a) missing, invalid, and unavailable checkpoints fail closed
    def test_push_missing_old_tip_requires_a_readable_checkpoint_commit(self):
        self.baseline()
        feat = "refs/remotes/origin/feat/binary-jolt"
        for checkpoint in (None, "not-a-sha", "f" * 40):
            with self.subTest(checkpoint=checkpoint):
                if checkpoint is not None:
                    self.record_checkpoint(checkpoint)
                self.git("update-ref", feat, "HEAD")
                caps = self.push_lint("sizes", "all", expected=1)
                self.assertIn("inventory provenance failure", caps.stderr)
                self.assertIn(CHECKPOINT, caps.stderr)

    # keep: (b) preexisting violations are allowed when the exact old tree has them too
    def test_push_uses_only_changes_from_the_old_tip(self):
        before = self.commit_oversized_source()
        self.write("current.py", "print('new tip')\n")
        self.commit("Add a separate file")

        self.push_lint("style", before)
        self.push_lint("sizes", before)

    # keep: (a) the CLI compares size growth against the specified tree object
    def test_base_tree_compares_against_a_raw_tree(self):
        self.write("growth.rs", code(1_003))
        self.commit("Earlier source")
        baseline = self.git("rev-parse", "HEAD^{tree}")
        self.write("growth.rs", code(1_044))
        self.commit("Grow an existing file")

        diagnostic = self.check("--base-tree", baseline, expected=1)
        self.assertIn("growth.rs: S2", diagnostic)
        self.assertIn("(1,003 -> 1,044)", diagnostic)
        self.assertNotIn("S1", diagnostic)

    def test_diff_uses_merge_base_and_follows_rename(self):
        self.write("original.rs", code(1_003))
        self.baseline()

        self.git("mv", "original.rs", "moved.rs")
        self.write("moved.rs", code(1_020))
        self.commit("Rename and add 17 lines")
        alternate = self.git("commit-tree", "HEAD^{tree}", "-p", "base", "-m", "Base advanced")
        self.git("update-ref", "refs/heads/base", alternate)

        self.assertIn("File size check passed.", self.check())
        self.assertNotIn("New file: moved.rs", self.check("--report"))
        self.write("moved.rs", code(1_044))
        self.commit("Add one line beyond the growth allowance")
        diagnostic = self.check(expected=1)
        self.assertIn("moved.rs: S2", diagnostic)
        self.assertIn("(1,003 -> 1,044)", diagnostic)
        self.assertNotIn("S1", diagnostic)

    def test_lexical_code_line_thresholds(self):
        self.baseline()
        nested = "/* outer\n/* nested */\n" + "still in the outer comment\n" * 44 + "*/\n"
        doc = "/** Block documentation\n" + "more documentation\n" * 45 + "*/\n"
        python_doc = '"""Module documentation\n' + "more documentation\n" * 45 + '"""\n'
        cases = {
            "block.rs": lambda n: nested + code(n),
            "block_doc.rs": lambda n: doc + code(n),
            "line_doc.rs": lambda n: "/// documentation\n" * 47 + code(n),
            "raw.rs": lambda n: 'const TEXT: &str = r#"\n' + "// literal\n" * (n - 2) + '\n"#;\n',
            "normal.rs": lambda n: 'const TEXT: &str = "\n' + "// literal\n" * (n - 2) + '\n";\n',
            "triple.py": lambda n: 'TEXT = """\n' + "# literal\n" * (n - 2) + '\n"""\n',
            "comment.py": lambda n: "# comment\n" * 47 + code(n),
            "docstring.py": lambda n: python_doc + code(n - 47),
        }
        for filename, make in cases.items():
            for size in (999, 1_000, 1_001):
                self.write(f"n{size}/{filename}", make(size))
        self.commit("Add source files around the code-line limit")
        diagnostic = self.check(expected=1)
        for filename in cases:
            with self.subTest(filename=filename):
                self.assertNotIn(f"n999/{filename}", diagnostic)
                self.assertNotIn(f"n1000/{filename}", diagnostic)
                self.assertIn(f"n1001/{filename}: S1 new file exceeds 1,000 code lines (0 -> 1,001)", diagnostic)

    def test_python_docstring_used_as_data_counts_toward_limit(self):
        self.baseline()
        self.write("doc.py", '"""\n' + "# literal data\n" * 999 + '"""\nDATA = __doc__\n')
        self.commit("Use the module docstring as data")
        self.assertIn("doc.py: S1 new file exceeds 1,000 code lines (0 -> 1,002)", self.check(expected=1))

    def test_cr_only_python_uses_the_same_lines_for_tokens_and_functions(self):
        self.baseline()
        source = "# comment\r\"\"\"Documentation\rcontinued\r\"\"\"\rdef run():\r" + "    execute()\r" * 150
        self.write("source.py", source)
        self.commit("Add Python with CR-only line endings")
        self.check()
        self.assertIn("source.py:5 run (0 -> 151 code lines)", self.check("--report"))

    def test_scope_and_generated_markers(self):
        self.baseline()
        self.write("upstream.rs", code(1_001))
        self.write("data.json", code(1_001))
        self.write("proof.jvcf", "\0" + code(1_001))
        self.write("annotations.md", code(1_001))
        self.write("generated.rs", "// Generated by `tool`\n" + code(1_001))
        self.write("generated.lean", "/- Generated by `tool`. -/\n" + code(1_001))
        self.write("generated.py", "# Generated by `tool`\n" + code(1_001))
        self.write("a/tests/input.rs", code(2_000))
        self.write("third-party/model/Generated.lean", code(1_001))
        self.write("counted.rs", "// A normal header\n// Generated by `tool`\n" + code(1_001))
        self.commit("Add files with and without size exemptions")
        diagnostic = self.check(expected=1)
        self.assertIn("counted.rs: S1", diagnostic)
        self.assertIn("counted.rs: S2", diagnostic)
        self.assertEqual(len(diagnostic.splitlines()), 2)

    def test_incomplete_generated_markers_do_not_exempt_files(self):
        self.baseline()
        for path, marker in (
            ("unfinished.rs", "// Generated by `"),
            ("unclosed.rs", "// Generated by `tool"),
            ("empty.rs", "// Generated by ``"),
            ("blank.rs", "// Generated by `  `"),
        ):
            self.write(path, marker + "\n" + code(1_001))
        self.commit("Add oversized files with incomplete generated markers")
        diagnostic = self.check(expected=1)
        for path in ("unfinished.rs", "unclosed.rs", "empty.rs", "blank.rs"):
            self.assertIn(f"{path}: S1", diagnostic)

    def test_report_lists_new_generated_exemptions(self):
        self.write("previous.rs", "// Generated by `old-tool`\n" + code(5))
        self.write("claimed.rs", code(1_001))
        self.baseline()
        self.write("previous.rs", "// Generated by `old-tool`\n" + code(6))
        self.write("claimed.rs", "// Generated by `regen existing`\n" + code(1_001))
        self.write("new.rs", "// Generated by `regen new`\n" + code(1_001))
        self.commit("Claim two generated-file exemptions")
        self.check()
        diagnostic = self.check("--report")
        self.assertIn("New generated exemption: claimed.rs (regen existing)", diagnostic)
        self.assertIn("New generated exemption: new.rs (regen new)", diagnostic)
        self.assertNotIn("previous.rs", diagnostic)

    def test_upstream_inventory_cannot_list_an_owned_file(self):
        self.baseline()
        self.write("owned.rs", code(1_001))
        self.commit("Add an owned file over the limit")
        self.assertIn("owned.rs: S1", self.check(expected=1))
        self.write(UPSTREAM, f"# jolt-main: {self.upstream}\nupstream.rs\nowned.rs\n")
        self.commit("Claim the owned file is upstream")
        error = "paths absent from the pinned tree: owned.rs"
        self.check(expected=1, error=error)
        self.assertIn("Upstream inventory changed", self.check("--report", error=error))

    # keep: (b) the flattened import lacks Jolt history but cannot exempt additional paths
    def test_imported_inventory_without_jolt_history(self):
        inventory = (CHECK.parent.parent / UPSTREAM).read_text()
        self.write(UPSTREAM, inventory)
        self.baseline()
        self.check("--report")
        self.write(UPSTREAM, inventory + "owned.rs\n")
        self.commit("Claim another upstream path")
        self.check(expected=1, error=inventory.splitlines()[0].split()[-1])

    def test_upstream_pin_must_be_in_head_history(self):
        self.baseline()
        orphan = self.git("commit-tree", f"{self.upstream}^{{tree}}", "-m", "Not merged")
        self.write(UPSTREAM, f"# jolt-main: {orphan}\nupstream.rs\n")
        self.commit("Pin an unmerged commit with the correct paths")
        self.check(expected=1, error=f"{orphan} is not an ancestor of HEAD")

    def test_candidate_pin_requires_matching_sync_trailer(self):
        self.baseline()
        self.write("owned.rs", code(1_001))
        pin = self.commit("Add an owned file over the limit")
        self.assertIn("owned.rs: S1", self.check(expected=1))
        paths = self.git("ls-tree", "-r", "--name-only", pin)
        self.write(UPSTREAM, f"# jolt-main: {pin}\n{paths}\n")
        self.commit("Invent a pin for the new file")
        error = f"requires an Upstream-Sync: {pin} trailer"
        self.check(expected=1, error=error)
        self.commit(f"Supply an unrelated trailer\n\nUpstream-Sync: {self.upstream}")
        self.check(expected=1, error=error)

    def test_empty_upstream_list_fails_against_the_pinned_tree(self):
        self.baseline()
        self.write(UPSTREAM, f"# jolt-main: {self.upstream}\n")
        self.commit("Drop every upstream path while keeping the pin")
        self.check(expected=1, error="paths missing from the inventory: upstream.rs")

    def merge_upstream(self):
        blob = self.git("hash-object", "-w", "--stdin", data=code(1_001))
        upstream_tree = self.git("mktree", data=f"100644 blob {blob}\tnew_upstream.rs\n")
        pin = self.git("commit-tree", upstream_tree, "-p", self.upstream, "-m", "Change upstream tree")
        self.git("merge", "-q", "--no-ff", "--no-edit", pin)
        return pin

    def test_changed_inventory_cannot_pin_a_commit_already_in_the_base(self):
        self.commit("Install the original upstream inventory")
        pin = self.merge_upstream()
        self.baseline()
        self.write(UPSTREAM, f"# jolt-main: {pin}\nnew_upstream.rs\n")
        self.commit(f"Change the inventory to a commit already in base\n\nUpstream-Sync: {pin}")
        self.check(expected=1, error=f"{pin} is already in the merge base's history")

    def test_report_surfaces_a_valid_upstream_inventory_change(self):
        self.baseline()
        self.assertNotIn("Upstream inventory changed", self.check("--report"))
        pin = self.merge_upstream()
        self.write(UPSTREAM, f"# jolt-main: {pin}\nnew_upstream.rs\n")
        self.commit(f"Refresh the inventory at the synced commit\n\nUpstream-Sync: {pin}")
        self.check()
        diagnostic = self.check("--report")
        self.assertIn(f"Upstream inventory changed: {UPSTREAM}", diagnostic)
        self.assertIn(f"Pin: {self.upstream} -> {pin}", diagnostic)
        self.assertIn("  + new_upstream.rs", diagnostic)
        self.assertIn("  - upstream.rs", diagnostic)
        self.assertIn(f"Upstream-Sync: {pin}", diagnostic)

    def test_waiver_requires_a_commit_trailer_with_matching_path_and_reason(self):
        self.commit("Baseline\n\nSize-Waiver: large.rs: This predates the change.")
        self.git("branch", "base")
        self.write("large.rs", code(1_001))
        self.commit("Add a long file\n\nSize-Waiver: other.rs: Wrong path.")
        self.assertIn("large.rs: S1", self.check(expected=1))
        self.commit("Missing reason\n\nSize-Waiver: large.rs:")
        self.assertIn("large.rs: S1", self.check(expected=1))
        self.commit("Body mention\n\nSize-Waiver: large.rs: In the body.\nThis is a paragraph.")
        self.assertIn("large.rs: S1", self.check(expected=1))
        self.commit("Explain both reasons\n\nSize-Waiver: large.rs: Keep the table in one file."
                    "\nSize-Waiver: large.rs: The rows share a single schema."
                    "\nSize-Waiver: other.rs: This waiver is unused.")
        for options in ((), ("--report",)):
            diagnostic = self.check(*options)
            self.assertEqual(diagnostic.count("Size-Waiver: large.rs:"), 2)
            self.assertIn("Keep the table in one file.", diagnostic)
            self.assertIn("The rows share a single schema.", diagnostic)
            self.assertNotIn("other.rs", diagnostic)

    def test_report_shows_changes_and_extractions_without_blocking(self):
        self.write("crossed.rs", code(1_000))
        self.write("functions.rs", "fn grown() {\n" + code(148) + "}\n"
                   "fn stable() {\n" + code(150) + "}\n")
        self.write("source.rs", code(4, "extracted") + code(10, "kept"))
        self.baseline()
        self.write("crossed.rs", code(1_041))
        self.write("functions.rs", "fn grown() {\n" + code(149) + "}\n"
                   "fn stable() {\n" + code(150) + "}\n"
                   "fn new_long() {\n" + code(150) + "}\n"
                   "fn at_limit() {\n" + code(148) + "}\n"
                   "#[cfg(test)]\nmod tests {\n"
                   "    fn inline_test() {\n" + code(150) + "    }\n}\n")
        self.write("source.rs", code(10, "kept"))
        self.write("extracted.rs", code(4, "extracted"))
        self.write("new.rs", code(601))
        self.write("small.rs", code(600))
        self.write("tests/helper.rs", "fn in_test_path() {\n" + code(150) + "}\n")
        self.commit("Grow a file, add functions, and extract another file")
        self.assertIn("crossed.rs: S2", self.check(expected=1))
        diagnostic = self.check("--report")
        self.assertIn("approximate", diagnostic)
        self.assertIn("Crossed limit: crossed.rs (1,000 -> 1,041", diagnostic)
        self.assertIn("New file: new.rs (601", diagnostic)
        self.assertIn("Possible extraction: extracted.rs from source.rs", diagnostic)
        self.assertIn("grown (150 -> 151 code lines)", diagnostic)
        self.assertIn("new_long (0 -> 152 code lines)", diagnostic)
        for name in ("small.rs", "at_limit", "inline_test", "in_test_path", "stable"):
            self.assertNotIn(name, diagnostic)

    def test_report_matches_long_methods_by_enclosing_item(self):
        def rust_impl(owner, size):
            return f"impl {owner} {{\nfn run() {{\n" + code(size - 2) + "}\n}\n"

        self.write("methods.rs", rust_impl("A", 182) + rust_impl("B", 32))
        self.write("methods.py", "class A:\n    def run(self):\n" + "        step()\n" * 181
                   + "class B:\n    def run(self):\n" + "        step()\n" * 31)
        self.baseline()
        self.write("methods.rs", rust_impl("B", 162))
        self.write("methods.py", "class B:\n    def run(self):\n" + "        step()\n" * 161)
        self.commit("Remove A's run method and grow B's run method")
        diagnostic = self.check("--report")
        for path in ("methods.rs", "methods.py"):
            self.assertIn(f"Long function: {path}:2 B::run (32 -> 162 code lines)", diagnostic)
        self.assertNotIn("A::run", diagnostic)

    def test_report_discloses_ambiguous_long_method_matches(self):
        def alternatives(unix_size):
            return ('#[cfg(unix)]\nimpl A {\nfn run() {\n' + code(unix_size - 2) + "}\n}\n"
                    '#[cfg(windows)]\nimpl A {\nfn run() {\n' + code(30) + "}\n}\n")

        self.write("methods.rs", alternatives(150))
        self.baseline()
        self.write("methods.rs", alternatives(151))
        self.commit("Grow one of two conditional methods with the same qualified name")
        diagnostic = self.check("--report")
        self.assertIn("Ambiguous long function: methods.rs:3 A::run (2 base matches, 2 head matches)", diagnostic)
        self.assertNotIn("Long function: methods.rs", diagnostic)

    def test_report_finds_rust_function_inside_call_argument(self):
        def outer(size):
            return "fn outer() {\n    invoke(|| {\n        fn helper() {\n" + code(size - 2) + "        }\n    });\n}\n"

        self.write("nested.rs", outer(150))
        self.baseline()
        self.write("nested.rs", outer(151))
        self.commit("Grow a function inside a call argument")
        self.assertIn("nested.rs:3 outer::helper (150 -> 151 code lines)", self.check("--report"))

    def test_report_all_shows_inventory_history_and_inline_test_share(self):
        old_date = {**os.environ, "GIT_AUTHOR_DATE": "2000-01-01T12:00:00+00:00",
                    "GIT_COMMITTER_DATE": "2000-01-01T12:00:00+00:00"}
        self.write("old.rs", code(1_000) + "#[cfg(test)]\nmod tests {\n    fn check() {}\n}\n")
        old_commit = self.commit("Add a case table (#1)\n\nSize-Waiver: old.rs: Large fixture.", env=old_date)
        self.git("branch", "base")
        self.write("old.rs", code(1_001) + "#[cfg(test)]\nmod tests {\n    fn check() {}\n}\n")
        squash = self.commit("Add a case (#2)")
        self.write("old.rs", code(1_002) + "#[cfg(test)]\nmod tests {\n    fn check() {}\n}\n")
        self.git("add", "old.rs")
        merge_tree = self.git("write-tree")
        side = self.git("commit-tree", "base^{tree}", "-p", old_commit, "-m", "Side branch")
        merge = self.git("commit-tree", merge_tree, "-p", squash, "-p", side, "-m", "Merge side")
        self.git("update-ref", "HEAD", merge)
        self.write("benches/large.rs", code(2_001))
        self.write("within_limit.rs", code(1_000))
        self.commit("Add a benchmark exceeding the test limit")
        self.assertIn("benches/large.rs: S1", self.check(expected=1))
        diagnostic = self.check("--report", "--all")
        self.assertIn("old.rs | production | 1,006 code lines | inline tests 4 (0.4%)"
                      " | merges in last 14 days 2", diagnostic)
        self.assertIn("Size-Waiver: old.rs: Large fixture.", diagnostic)
        self.assertIn("benches/large.rs | test | 2,001 code lines", diagnostic)
        self.assertNotIn("within_limit.rs", diagnostic)
        self.assertIn("Over limit: 1 production, 1 test.", diagnostic)


    # keep: (a) a base diff fails on a layout group it creates or grows, and only then
    def test_layout_growth_fails_against_the_base(self):
        root = "crates/binary-jolt-demo/src"
        for name in ("open_a", "open_b", "open_c"):
            self.write(f"{root}/{name}.rs", "fn f() {}\n")
        self.baseline()
        self.write(f"{root}/open_d.rs", "fn f() {}\n")
        self.commit("Grow the group")
        diagnostic = self.check(expected=1)
        self.assertIn(f"L3 group grew from 3 to 4 members above 2: {root}/open_*", diagnostic)
        self.assertIn("L3 group grew", self.check("--report"))
        (self.root / root / "open").mkdir()
        self.git("mv", f"{root}/open_d.rs", f"{root}/open/d.rs")
        self.commit("Move one member")
        self.assertIn("File size check passed.", self.check())

    def merge_grown_feature(self, extra_member):
        root = "crates/binary-jolt-demo/src"
        for name in ("open_a", "open_b", "open_c"):
            self.write(f"{root}/{name}.rs", "fn f() {}\n")
        self.baseline()
        self.git("checkout", "-q", "-b", "feature")
        self.write(f"{root}/open_d.rs", "fn f() {}\n")
        self.commit("Grow the group on the feature branch")
        self.git("checkout", "-q", "-b", "sync", "base")
        self.write("epoch.rs", "fn epoch() {}\n")
        self.commit("Epoch work")
        self.git("merge", "-q", "--no-edit", "feature")
        if extra_member:
            self.write(f"{root}/open_e.rs", "fn f() {}\n")
            self.commit("Grow the group again")
        return root

    # keep: (a) a sync inherits a group size the feature branch already carries
    def test_layout_growth_inherited_from_feature_ref_passes(self):
        self.merge_grown_feature(extra_member=False)
        self.assertIn("File size check passed.", self.check("--feature-ref", "feature"))

    # keep: (a) growth beyond the feature branch's group size still fails
    def test_layout_growth_beyond_feature_ref_fails(self):
        root = self.merge_grown_feature(extra_member=True)
        diagnostic = self.check("--feature-ref", "feature", expected=1)
        self.assertIn(f"L3 group grew from 4 to 5 members above 2: {root}/open_*", diagnostic)

    # keep: (a) without a resolvable feature ref, growth is measured from the base alone
    def test_layout_growth_without_feature_ref_fails(self):
        root = self.merge_grown_feature(extra_member=False)
        for options in ((), ("--feature-ref", "missing/feature")):
            diagnostic = self.check(*options, expected=1)
            self.assertIn(f"L3 group grew from 3 to 4 members above 2: {root}/open_*", diagnostic)

    # keep: (a) a PR with no new feat history cannot regrow a group the epoch branch shrank
    def test_layout_regrowth_after_epoch_shrink_fails(self):
        root = self.merge_grown_feature(extra_member=False)
        self.git("rm", "-q", f"{root}/open_d.rs")
        self.commit("Shrink the group on the epoch branch")
        self.git("branch", "-f", "base", "HEAD")
        self.write(f"{root}/open_d.rs", "fn f() {}\n")
        self.commit("Grow the group back")
        diagnostic = self.check("--feature-ref", "feature", expected=1)
        self.assertIn(f"L3 group grew from 3 to 4 members above 2: {root}/open_*", diagnostic)

    # keep: (a) a sync pushed onto the epoch tip inherits feat's group size
    def test_pushed_sync_inherits_feature_group_size(self):
        root = self.merge_grown_feature(extra_member=False)
        epoch_tip = self.git("rev-parse", "HEAD^1")
        self.assertIn("File size check passed.",
                      self.check("--base-tree", epoch_tip, "--feature-ref", "feature"))
        diagnostic = self.check("--base-tree", epoch_tip, "--feature-ref", "missing/feature",
                                expected=1)
        self.assertIn(f"L3 group grew from 3 to 4 members above 2: {root}/open_*", diagnostic)

    # keep: (a) a raw-tree baseline (the push fallback) skips layout growth
    def test_raw_tree_baseline_skips_layout_growth(self):
        root = "crates/binary-jolt-demo/src"
        for name in ("open_a", "open_b", "open_c"):
            self.write(f"{root}/{name}.rs", "fn f() {}\n")
        self.commit("Three members")
        empty = self.git("mktree", data="")
        diagnostic = self.check("--base-tree", empty)
        self.assertNotIn("L3 group grew", diagnostic)
        self.assertIn("File size check passed.", diagnostic)

    # keep: (a) --layout --all fails on a group outside the allowlist and on a stale entry
    def test_layout_all_checks_the_whole_tree(self):
        from unittest.mock import patch

        root = "crates/binary-jolt-demo/src"
        allowlist = {f"{root}:stale"}
        checker = ".git/check_layout.py"
        self.write(
            checker,
            "import sys\n"
            f"sys.path.insert(0, {str(CHECK.parents[1])!r})\n"
            "from scripts import check_file_sizes\n"
            f"check_file_sizes.LAYOUT_ALLOWLIST = {allowlist!r}\n"
            "raise SystemExit(check_file_sizes.main())\n",
        )
        for name in ("open_a", "open_b"):
            self.write(f"{root}/{name}.rs", "fn f() {}\n")
        self.commit("Two members")
        with patch(f"{__name__}.CHECK", self.root / checker):
            stale = self.check("--layout", "--all", expected=1)
            self.assertNotIn("L1", stale)
            self.assertIn("L2 allowlist entry names no group above 2 members", stale)
            self.write(f"{root}/open_c.rs", "fn f() {}\n")
            self.commit("A third member")
            diagnostic = self.check("--layout", "--all", expected=1)
        self.assertIn(f"L1 group exceeds 2 members; move it into {root}/open/: "
                      f"{root}/open_*: 3 members (open_a.rs, open_b.rs, open_c.rs)", diagnostic)

if __name__ == "__main__":
    unittest.main()
