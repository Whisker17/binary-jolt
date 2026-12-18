"""Exercise the format epoch stale-list command against nextest discovery JSON."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = Path("scripts/ci/epoch_stale.py")
SCHEMA = Path("ci/epoch-stale.schema.json")
INVENTORY = Path("ci/epoch-stale-eligible.json")
MANIFEST = Path("ci/proof-selections.json")
FEAT = "feat/binary-jolt"
FEAT_REF = f"refs/remotes/origin/{FEAT}"
EPOCH = "epoch/1"
TEST = "accepts_the_reference_block_root"
FIXTURES = "crates/binary-jolt-prover/tests/fixtures/recursion-root"
ROW = {
    "epoch": 1,
    "package": "binary-jolt-prover",
    "binary": "recursion_root",
    "test": TEST,
    "features": "test-utils",
    "artifact": f"{FIXTURES}/reference-root-frame.bin",
    "invalidated_by": 123,
    "reason": "The frame uses the previous format.",
    "owner": "GPU session",
}
ELIGIBLE_ROW = {
    **{key: ROW[key] for key in ("package", "binary", "test", "features", "owner")},
    "artifacts": {ROW["artifact"]: "tests/recursion_root.rs:1"},
}


def suite(package, binary, *, matches, mismatches=()):
    binary_id = f"{package}::{binary}"
    return {
        "package-name": package,
        "binary-name": binary,
        "binary-id": binary_id,
        "package-id": f"path+file:///checkout/{package}#0.1.0",
        "kind": "test",
        "cwd": f"/checkout/{package}",
        "status": "listed",
        "testcases": {
            **{name: {"ignored": False, "filter-match": {"status": "matches"}} for name in matches},
            **{name: {"ignored": False, "filter-match": {"status": "mismatch", "reason": "expression"}}
               for name in mismatches},
        },
    }


def matching(listing):
    return {(binary_id, test) for binary_id, suite in json.loads(listing)["rust-suites"].items()
            for test, case in suite["testcases"].items() if case["filter-match"]["status"] == "matches"}


class EpochStaleTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.checkout = self.directory / "checkout"
        for path in (SCRIPT, SCHEMA, MANIFEST):
            local = self.checkout / path
            local.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / path, local)
        self.inventory = self.checkout / INVENTORY
        self.inventory.write_text(json.dumps([ELIGIBLE_ROW]))
        self.stale_list = self.directory / "stale.json"
        self.summary = self.directory / "summary.md"
        self.git("init", "--quiet")
        self.feat_base = self.record_inventory()
        self.git("update-ref", "HEAD", self.feat_base)
        self.git("update-ref", FEAT_REF, self.feat_base)

    def git(self, *args):
        return subprocess.run(
            ["git", "-c", "user.name=Epoch Test", "-c", "user.email=epoch@example.test", *args],
            cwd=self.checkout, capture_output=True, text=True, check=True,
        ).stdout.strip()

    def record_inventory(self, parent=None, *, message="Record eligibility"):
        self.git("add", "--", str(INVENTORY))
        parents = ["-p", parent] if parent else []
        return self.git("commit-tree", self.git("write-tree"), *parents, "--no-gpg-sign", "-m", message)

    def invoke(self, rows, *args):
        self.stale_list.write_text(json.dumps(rows))
        return subprocess.run(
            [sys.executable, "-B", str(self.checkout / SCRIPT), *args, "--stale-list", str(self.stale_list)],
            cwd=self.checkout,
            env={**os.environ, "GITHUB_STEP_SUMMARY": str(self.summary)},
            capture_output=True, text=True, check=False,
        )

    def listing(self, *suites):
        path = self.directory / "nextest.json"
        path.write_text(json.dumps({
            "test-count": sum(len(suite["testcases"]) for suite in suites),
            "rust-suites": {suite["binary-id"]: suite for suite in suites},
        }))
        return str(path)

    def filter(self, rows, listing, *args, selection="all()", features="test-utils"):
        return self.invoke(rows, "filter", "--list-json", listing, "--selection", selection,
                           "--features", features, *args)

    def nextest_list(self, members, selection):
        """List a scratch workspace of empty tests with real nextest and return its JSON."""
        manifest = self.checkout / "Cargo.toml"
        names = dict.fromkeys(member for member, _target, _tests in members)
        manifest.write_text(
            '[workspace]\nresolver = "2"\nmembers = [' + ", ".join(f'"{m}"' for m in names) + "]\n"
        )
        for member, target, tests in members:
            crate = self.checkout / member
            (crate / "tests").mkdir(parents=True, exist_ok=True)
            (crate / "Cargo.toml").write_text(
                f'[package]\nname = "{member}"\nversion = "0.1.0"\nedition = "2021"\n'
            )
            (crate / "tests" / f"{target}.rs").write_text(
                "".join(f"#[test]\nfn {test}() {{}}\n" for test in tests)
            )
        listed = subprocess.run(
            ["cargo", "nextest", "list", "--manifest-path", str(manifest), "--workspace",
             "--offline", "--message-format", "json", "--target-dir", str(self.directory / "target"),
             "-E", selection],
            cwd=ROOT, capture_output=True, text=True,
        )
        self.assertEqual(listed.returncode, 0, listed.stderr)
        return listed.stdout

    # keep: (a) the CLI accepts an empty stale list on both branch types.
    def test_empty_list_is_valid_on_feat_and_an_epoch(self):
        for ref in (FEAT, f"refs/heads/{EPOCH}"):
            with self.subTest(ref=ref):
                result = self.invoke([], "check", "--base-ref", ref)
                self.assertEqual(result.returncode, 0, result.stderr)

    # keep: (a) the CLI rejects stale rows on feat and on the epoch close PR.
    def test_rows_are_forbidden_on_feat_and_epoch_to_feat_prs(self):
        for args in ((), ("--head-ref", EPOCH)):
            with self.subTest(args=args):
                result = self.invoke([ROW], "check", "--base-ref", FEAT, *args)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(FEAT, result.stderr)

    # keep: (a) the CLI rejects rows outside the epoch and ambiguous identities.
    def test_invalid_rows_are_rejected(self):
        for defect, rows in (
            ("wrong epoch", [dict(ROW, epoch=2)]),
            ("duplicate", [ROW, dict(ROW, reason="A different reason.")]),
            ("unknown key", [dict(ROW, extra=True)]),
            ("wildcard", [dict(ROW, test="archive::*")]),
            ("filter expression", [dict(ROW, test="test(/archive::matches_frame/)")]),
        ):
            with self.subTest(defect=defect):
                result = self.invoke(rows, "check", "--base-ref", EPOCH)
                self.assertNotEqual(result.returncode, 0)

    # keep: (b) an epoch can defer an approved GPU comparison but cannot defer another test.
    def test_epoch_matches_only_approved_test_artifact_features_and_owner(self):
        valid = self.invoke([ROW], "check", "--base-ref", EPOCH)
        self.assertEqual(valid.returncode, 0, valid.stderr)
        for row in (
            dict(ROW, test="recursion_union::tests::nonzero_frame_padding_is_rejected"),
            dict(ROW, binary="rest", test="bitz::staged::determinism::late_integer_sha3_proof_bytes_are_frozen",
                 artifact="crates/binary-jolt-prover/tests/vectors/late-integer-budgeted-prime-sha3.json"),
            dict(ROW, artifact=f"{FIXTURES}/joint-root-frame.bin"),
            dict(ROW, features="cuda,test-utils"),
            dict(ROW, owner="CPU session"),
        ):
            with self.subTest(row=row):
                result = self.invoke([row], "check", "--base-ref", EPOCH)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("is not eligible", result.stderr)

    # keep: (b) an epoch can use only eligibility inherited from feat.
    def test_epoch_refuses_inventory_edits_even_when_the_feat_tip_has_the_same_edit(self):
        entries = json.loads(self.inventory.read_text())
        entries[0]["owner"] = "New GPU owner"
        self.inventory.write_text(json.dumps(entries))
        self.git("update-ref", FEAT_REF, self.record_inventory(self.feat_base))
        epoch_commit = self.record_inventory(self.feat_base, message="Epoch work")
        self.git("update-ref", "HEAD", epoch_commit)
        valid_on_feat = self.invoke([], "check", "--base-ref", FEAT)
        self.assertEqual(valid_on_feat.returncode, 0, valid_on_feat.stderr)
        invalid_on_epoch = self.invoke([], "check", "--base-ref", EPOCH)
        self.assertNotEqual(invalid_on_epoch.returncode, 0)
        self.assertIn(f"differs from the merge base with {FEAT}", invalid_on_epoch.stderr)

    # keep: (a) an empty list preserves the caller's exact filter expression.
    def test_empty_list_preserves_selection_text(self):
        listing = self.listing(suite(ROW["package"], ROW["binary"], matches=(TEST,)))
        selection = "(test(/^archive::/) | test(=other::test))"
        result = self.filter([], listing, selection=selection)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, selection + "\n")

    # keep: (a) the CLI excludes just the named test and reports its artifact and owner.
    def test_filter_excludes_one_exact_test_and_reports_it(self):
        package, binary = ROW["package"], ROW["binary"]
        members = (
            (package, binary, (TEST, TEST + "_extra")),
            (package, "other_binary", (TEST,)),
            ("other-package", binary, (TEST,)),
        )
        listing = self.directory / "nextest.json"
        listing.write_text(self.nextest_list(members, "all()"))
        result = self.filter([ROW], str(listing))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            matching(self.nextest_list(members, result.stdout.strip())),
            {(f"{package}::{binary}", TEST + "_extra"), (f"{package}::other_binary", TEST),
             (f"other-package::{binary}", TEST)},
        )
        for report in (result.stderr, self.summary.read_text()):
            for detail in (TEST, ROW["artifact"], ROW["owner"]):
                self.assertIn(detail, report)
        self.assertIn("::notice", result.stderr)

    # keep: (a) the CLI rejects unknown tests and leaves known unselected tests alone.
    def test_filter_distinguishes_unknown_and_unselected_tests(self):
        selection = f"test(={TEST}_extra)"
        missing_list = self.listing(suite(ROW["package"], ROW["binary"], matches=(TEST + "_extra",)))
        unknown = self.filter([ROW], missing_list, selection=selection)
        self.assertNotEqual(unknown.returncode, 0)
        self.assertIn("unknown stale tests with no discovered match", unknown.stderr)
        listing = self.listing(suite(ROW["package"], ROW["binary"],
                                     matches=(TEST + "_extra",), mismatches=(TEST,)))
        unselected = self.filter([ROW], listing, selection=selection)
        self.assertEqual(unselected.returncode, 0, unselected.stderr)
        self.assertEqual(unselected.stdout, selection + "\n")

    # keep: (a) fully deferred selections require an explicit marker.
    def test_filter_requires_marker_to_empty_selection(self):
        members = ((ROW["package"], ROW["binary"], (TEST,)),)
        listing = self.directory / "nextest.json"
        listing.write_text(self.nextest_list(members, "all()"))
        self.assertEqual(matching(listing.read_text()), {(f"{ROW['package']}::{ROW['binary']}", TEST)})
        refused = self.filter([ROW], str(listing))
        self.assertNotEqual(refused.returncode, 0)
        admitted = self.filter([dict(ROW, allow_empty_selection=True)], str(listing))
        self.assertEqual(admitted.returncode, 0, admitted.stderr)
        self.assertEqual(matching(self.nextest_list(members, admitted.stdout.strip())), set())

    # keep: (b) an empty stale list still requires a successful receipt for each original selection exactly once.
    def test_reconcile_requires_exact_manifest_coverage_and_execution(self):
        selections = json.loads((self.checkout / MANIFEST).read_text())
        receipts = [{"selection": row, "executed_filter": row["filter"], "nextest_exit": 0, "excluded": []}
                    for row in selections]
        root = next(r for r in receipts if r["selection"]["filter"] == "binary(=recursion_root)")
        path = self.directory / "receipts.jsonl"
        for label, cases, error in (
            ("all present", receipts, None),
            ("missing", [r for r in receipts if r != root], "missing proof selections"),
            ("duplicate", [*receipts, root], "duplicate proof selection"),
            ("unknown", [*receipts, dict(root, selection=dict(root["selection"], targets=["--lib"]))],
             "unknown proof selection"),
            ("wrong execution", [dict(r, executed_filter="binary(=tamper)") if r == root else r for r in receipts],
             "executed filter differs"),
            ("failed", [dict(r, nextest_exit=23) if r == root else r for r in receipts], "nextest did not pass"),
        ):
            with self.subTest(label=label):
                path.write_text("".join(json.dumps(r) + "\n" for r in cases))
                result = self.invoke([], "check", "--base-ref", FEAT, "--match-file", str(path))
                if error is None:
                    self.assertEqual(result.returncode, 0, result.stderr)
                else:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(error, result.stderr)

    # keep: (b) a PR that skips mock-cuda still needs every other receipt and stale-row match.
    def test_reconcile_excuses_only_the_skipped_suite(self):
        gpu = dict(ROW, package="binary-jolt-cuda", binary="capability", test="gpu_case")
        self.inventory.write_text(json.dumps([ELIGIBLE_ROW, {**ELIGIBLE_ROW, **{
            key: gpu[key] for key in ("package", "binary", "test")}}]))
        feat = self.record_inventory(self.feat_base)
        for ref in ("HEAD", FEAT_REF):
            self.git("update-ref", ref, feat)
        receipts = [{"selection": row, "executed_filter": row["filter"], "nextest_exit": 0, "excluded": []}
                    for row in json.loads((self.checkout / MANIFEST).read_text())]
        cpu = [r for r in receipts if r["selection"]["suite"] != "mock-cuda"]
        path = self.directory / "receipts.jsonl"
        skip = ("--skipped-suite", "mock-cuda")
        for label, rows, cases, args, error in (
            ("skipped", [], cpu, skip, None),
            ("not declared", [], cpu, (), "missing proof selections"),
            ("ran anyway", [], receipts, skip, "unknown proof selection"),
            ("CPU receipt missing", [], cpu[1:], skip, "missing proof selections"),
            ("unknown suite", [], cpu, ("--skipped-suite", "mock"), "unknown skipped suites"),
            ("stale CUDA row", [gpu], cpu, skip, None),
            ("stale CPU row", [ROW], cpu, skip, "unknown stale tests"),
        ):
            with self.subTest(label=label):
                path.write_text("".join(json.dumps(r) + "\n" for r in cases))
                result = self.invoke(rows, "check", "--base-ref", EPOCH, *args, "--match-file", str(path))
                self.assertEqual(result.returncode == 0, error is None, result.stderr)
                self.assertIn(error or "", result.stderr)


if __name__ == "__main__":
    unittest.main()
