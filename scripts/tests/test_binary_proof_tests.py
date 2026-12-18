"""Exercise the fast proof suite runner against discovery and nextest failures."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from scripts.tests.test_epoch_stale import ELIGIBLE_ROW, INVENTORY, ROOT, ROW, SCHEMA, SCRIPT, suite

RUNNER = Path("scripts/ci/run_binary_proof_tests.py")
REPORTER = Path("scripts/ci/proof_test_results.py")
CARGO = """#!/usr/bin/env python3
from pathlib import Path
import os
import sys
import json
import xml.etree.ElementTree as ET

args = sys.argv[1:]
action = args[1]
selection = args[args.index("-E") + 1]
with open(os.environ["CALLS"], "a") as calls:
    print(action, selection, file=calls)
if action == "list":
    if selection == "test(=discovery_failure)":
        sys.exit(22)
    print('{"rust-suites": {}}' if selection == "test(=filter_failure)" else os.environ["DISCOVERY"])
elif action == "run":
    assert ("--no-tests=pass" if selection == "none()" else "--no-tests=fail") in args
    report = Path("target/nextest/proof-ci/junit.xml")
    report.parent.mkdir(parents=True, exist_ok=True)
    failure = selection == "test(=nextest_failure)"
    root = ET.Element("testsuites")
    for binary_id, listed in json.loads(os.environ["DISCOVERY"])["rust-suites"].items():
        group = ET.SubElement(root, "testsuite", name=binary_id)
        for name in listed["testcases"]:
            if selection != "none()":
                case = ET.SubElement(group, "testcase", classname=binary_id, name=name)
                if failure:
                    ET.SubElement(case, "failure")
    ET.ElementTree(root).write(report)
    if failure:
        sys.exit(23)
else:
    sys.exit(24)
"""


class BinaryProofTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        for name in (SCRIPT, SCHEMA, RUNNER, REPORTER):
            destination = self.directory / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, destination)
        (self.directory / INVENTORY).write_text(json.dumps([ELIGIBLE_ROW]))
        cargo = self.directory / "cargo"
        cargo.write_text(CARGO)
        cargo.chmod(0o755)
        self.calls = self.directory / "calls"
        self.summary = self.directory / "summary.md"

    def run_suite(self, selections, rows=(), *, suite_name="tamper", base="feat/binary-jolt",
                  features="test-utils"):
        (self.directory / "ci/epoch-stale.json").write_text(json.dumps(rows))
        path = self.directory / "ci/proof-selections.json"
        manifest = json.loads(path.read_text()) if path.exists() else []
        manifest.extend({"suite": suite_name, "package": ROW["package"], "features": features,
                         "targets": ["--test", ROW["binary"]], "filter": expr} for expr in selections)
        path.write_text(json.dumps(manifest))
        listed = suite(ROW["package"], ROW["binary"], matches=(ROW["test"],))
        return subprocess.run(
            [sys.executable, "-B", str(RUNNER), suite_name], cwd=self.directory,
            env={**os.environ, "PATH": f"{self.directory}{os.pathsep}{os.environ['PATH']}",
                 "CALLS": str(self.calls), "GITHUB_STEP_SUMMARY": str(self.summary),
                 "DISCOVERY": json.dumps({"rust-suites": {listed["binary-id"]: listed}}),
                 "RUNNER_TEMP": str(self.directory), "BASE_REF": base, "GITHUB_HEAD_REF": "epoch/1"},
            capture_output=True, text=True, check=False,
        )

    # keep: (a) the gate requires every stale row to match at its exact features across suite receipts.
    def test_reconcile_requires_discovery_across_shards(self):
        cpu = dict(ROW, allow_empty_selection=True)
        gpu = dict(cpu, features="cuda,test-utils")
        inventory = self.directory / INVENTORY
        entries = json.loads(inventory.read_text())
        eligible = next(row for row in entries if row["test"] == ROW["test"])
        inventory.write_text(json.dumps([*entries, dict(eligible, features=gpu["features"])]))
        for args in (["init", "-q"], ["add", str(INVENTORY)],
                     ["-c", "user.name=Test", "-c", "user.email=epoch@example.test", "-c", "core.hooksPath=/dev/null",
                      "commit", "--no-gpg-sign", "-qm", "Record eligibility"],
                     ["update-ref", "refs/remotes/origin/feat/binary-jolt", "HEAD"]):
            subprocess.run(["git", *args], cwd=self.directory, check=True)

        result = self.run_suite(["all()"], [cpu, gpu], base="epoch/1")
        self.assertEqual(result.returncode, 0, result.stderr)
        cpu_receipt = self.directory / "proof-results/tamper/receipts.jsonl"
        check = [sys.executable, "-B", str(SCRIPT), "check", "--base-ref", "epoch/1", "--match-file",
                 str(cpu_receipt)]
        incomplete = subprocess.run(check, cwd=self.directory, capture_output=True, text=True)
        self.assertNotEqual(incomplete.returncode, 0)
        self.assertIn("unknown stale tests with no discovered match", incomplete.stderr)
        result = self.run_suite(["all()"], [cpu, gpu], base="epoch/1", suite_name="mock-cuda",
                                features="test-utils,cuda")
        self.assertEqual(result.returncode, 0, result.stderr)
        gpu_receipt = self.directory / "proof-results/mock-cuda/receipts.jsonl"
        complete = subprocess.run([*check, str(gpu_receipt)], cwd=self.directory, capture_output=True, text=True)
        self.assertEqual(complete.returncode, 0, complete.stderr)

    # keep: (b) discovery, filtering and execution failures leave later selections runnable and visible.
    def test_selection_failures_run_the_rest_and_report_nextest_outcomes(self):
        selections = ("test(=discovery_failure)", "test(=filter_failure)", "test(=nextest_failure)", "all()")
        result = self.run_suite(selections)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertCountEqual(self.calls.read_text().splitlines(),
                              [f"{action} {selection}" for selection in selections for action in ("list", "run")])
        summary = self.summary.read_text()
        self.assertIn("Discovery failed for `test(=discovery_failure)`", summary)
        self.assertIn("Filtering failed for `test(=filter_failure)`", summary)
        self.assertIn("Nextest `test(=nextest_failure)` failed (exit 23).", summary)
        self.assertIn("Nextest `all()` passed.", summary)
        directory = self.directory / "proof-results/tamper"
        receipts = [json.loads(line) for line in (directory / "receipts.jsonl").read_text().splitlines()]
        self.assertEqual([r["selection"]["filter"] for r in receipts], list(selections))
        self.assertEqual([r["nextest_exit"] for r in receipts], [0, 0, 23, 0])
        self.assertEqual(len({r["junit"] for r in receipts}), len(selections))
        self.assertTrue(all((directory / r["junit"]).is_file() for r in receipts))
        self.assertIn("Failed <code>binary-jolt-prover::recursion_root / " + ROW["test"], summary)

    # keep: (b) a forbidden promotion exception fails the suite and leaves the full selection runnable.
    def test_feat_policy_failure_runs_original_selections(self):
        selections = ("binary(=recursion_root)", "all()")
        result = self.run_suite(selections, rows=[ROW])
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("requires an empty stale list", result.stderr)
        self.assertCountEqual(self.calls.read_text().splitlines(),
                              [f"{action} {selection}" for selection in selections for action in ("list", "run")])
        summary = self.summary.read_text()
        self.assertIn("Stale-list validation failed", summary)
        for selection in selections:
            self.assertIn(f"Nextest `{selection}` passed.", summary)


if __name__ == "__main__":
    unittest.main()
