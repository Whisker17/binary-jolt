"""Regression checks for the fast workflows and their shared path classifier."""

from pathlib import Path
import subprocess
import unittest

from scripts.ci import binary_jolt_changes as changes
from scripts.ci.arch_test_inventory import field, job_block, run_script, step_block

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github/workflows"


class BinaryJoltChangesTests(unittest.TestCase):
    # keep: (b) a push to an epoch PR head used to launch both fast suites twice and extended CI.
    def test_push_branches(self):
        for name in ("rust-binary-jolt-pr", "binary-jolt-cuda-pr", "binary-jolt-qed", "binary-jolt-qed-sail", "rust"):
            with self.subTest(workflow=name):
                events = (WORKFLOWS / f"{name}.yml").read_text().split("\nconcurrency:", 1)[0]
                expected = "[main]" if name == "rust" else "[feat/binary-jolt]"
                self.assertEqual(field(job_block(events, "push"), "branches", 4), expected)
                if name.endswith("-pr"):
                    self.assertEqual(field(job_block(events, "pull_request"), "branches", 4),
                                     "[feat/binary-jolt, 'epoch/**']")

    # keep: (b) promotion PRs must check indexes and build changed proofs without a head push.
    def test_qed_promotion(self):
        workflow = (WORKFLOWS / "binary-jolt-qed.yml").read_text()
        self.assertEqual(field(job_block(workflow, "lean"), "if", 4), "needs.scope.outputs.lean == 'true'")
        self.assertNotIn("if:", step_block(job_block(workflow, "generated"), "Check the generated Lean indexes"))
        scope = run_script(job_block(workflow, "scope"))
        git = 'git() { [[ "$4" == base...head ]] || exit 3; return "$DIFF"; }\n'
        env = {"EVENT": "pull_request", "BASE_REF": "feat/binary-jolt", "PR_BASE_SHA": "base",
               "PR_HEAD_SHA": "head", "GITHUB_OUTPUT": "/dev/stdout"}
        for status, expected in ((0, "lean=false"), (1, "lean=true"), (2, None)):
            result = subprocess.run(["bash", "-e", "-c", git + scope], env={**env, "DIFF": str(status)},
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, int(expected is None))
            if expected:
                self.assertEqual(result.stdout.strip(), expected)

    # keep: (a) a checks-only edit cannot mask a source change or a change to proof selection.
    def test_mixed_changes(self):
        paths = b"scripts/ci/check_docs_book.py\0.github/workflows/binary-jolt-qed.yml\0"
        self.assertEqual(list(changes.code_paths(paths)), [])
        self.assertFalse(changes.is_cuda("scripts/cuda_inventory/README.md"))
        self.assertTrue(changes.is_cuda("scripts/cuda_inventory/trace-expansion.json"))
        for path in ("crates/x/lib.rs", "BinaryJoltQed/scripts/citations/items/src/main.rs",
                     "scripts/ci/new.py", "ci/epoch-stale.json", ".config/nextest.toml"):
            self.assertEqual(list(changes.code_paths(paths + path.encode())), [path.encode()])
        for path in ("ci/epoch-stale.json", ".config/nextest.toml", "scripts/ci/proof_test_results.py"):
            self.assertTrue(changes.is_cuda(path), path)
