"""Contracts of the CUDA opening archive discovery gate."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


MODULE_PATH = Path(__file__).resolve().parents[1] / "binary-jolt-opening-inventory.py"
SPEC = importlib.util.spec_from_file_location("opening_inventory", MODULE_PATH)
INVENTORY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(INVENTORY)
# Since Part 2b only the CUDA crate has opening tests; each case keeps its package label.
PACKAGES = (INVENTORY.PACKAGE,)


def listing_for(package):
    binary, expected = INVENTORY.expected_inventory()
    binary_id = f"{package}::test/{binary}"
    cases = {
        name: {"ignored": ignored, "filter-match": {"status": "matches"}}
        for name, ignored in expected.items()
    }
    suite = {
        "package-name": package,
        "binary-name": binary,
        "binary-id": binary_id,
        "package-id": f"path+file:///qualification/{package}#0.1.0",
        "kind": "test",
        "cwd": f"/qualification/{package}",
        "status": "listed",
        "testcases": cases,
    }
    return {"test-count": len(cases), "rust-suites": {binary_id: suite}}


class OpeningInventoryContract(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "nextest-list.json"

    def discover(self, listing):
        self.path.write_text(json.dumps(listing))
        return INVENTORY.discover(self.path)

    def test_complete_nextest_discovery_preserves_exact_identities(self):
        for package in PACKAGES:
            with self.subTest(package=package):
                binary, expected = INVENTORY.expected_inventory()
                result = self.discover(listing_for(package))
                self.assertEqual(result["listing"], self.path.name)
                self.assertEqual(
                    {case["test"]: case["ignored"] for case in result["tests"]},
                    expected,
                )
                for case in result["tests"]:
                    self.assertEqual((case["package"], case["binary"]), (package, binary))

    def test_missing_extra_and_duplicate_identities_are_refused(self):
        for package in PACKAGES:
            valid = listing_for(package)
            suite_id, original = next(iter(valid["rust-suites"].items()))
            name, case = next(iter(original["testcases"].items()))
            missing = deepcopy(valid)
            del missing["rust-suites"][suite_id]["testcases"][name]
            extra = deepcopy(valid)
            extra["rust-suites"][suite_id]["testcases"]["opening::unregistered"] = case
            duplicate = deepcopy(valid)
            other = deepcopy(original)
            other["binary-id"] = suite_id + "-duplicate"
            other["testcases"] = {name: case}
            duplicate["rust-suites"][other["binary-id"]] = other
            for label, listing in (("missing", missing), ("extra", extra), ("duplicate", duplicate)):
                with self.subTest(package=package, defect=label):
                    with self.assertRaises(ValueError):
                        self.discover(listing)

    def test_wrong_suite_ignored_and_filter_metadata_are_refused(self):
        for package in PACKAGES:
            valid = listing_for(package)
            suite_id = next(iter(valid["rust-suites"]))
            for field, value in (
                ("binary-name", "other-binary"),
                ("package-name", "other-package"),
                ("package-name", "binary-jolt-prover"),
                ("binary-id", "other-id"),
                ("status", "skipped"),
                ("status", None),
            ):
                listing = deepcopy(valid)
                listing["rust-suites"][suite_id][field] = value
                with self.subTest(package=package, field=field, value=value):
                    with self.assertRaises(ValueError):
                        self.discover(listing)
            for name, original in valid["rust-suites"][suite_id]["testcases"].items():
                for field, value in (
                    ("ignored", not original["ignored"]),
                    ("ignored", "false"),
                    ("ignored", None),
                    ("filter-match", {"status": "mismatch", "reason": "ignored"}),
                    ("filter-match", {}),
                    ("filter-match", None),
                ):
                    listing = deepcopy(valid)
                    listing["rust-suites"][suite_id]["testcases"][name][field] = value
                    with self.subTest(package=package, test=name, field=field, value=value):
                        with self.assertRaises(ValueError):
                            self.discover(listing)

    def test_duplicate_json_keys_are_refused_before_inventory_validation(self):
        package = "binary-jolt-cuda"
        listing = listing_for(package)
        suite = next(iter(listing["rust-suites"].values()))
        name = next(iter(suite["testcases"]))
        encoded = json.dumps(listing)
        key = json.dumps(name) + ": "
        self.path.write_text(encoded.replace(key, key + "{}, " + key, 1))
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            INVENTORY.discover(self.path)


if __name__ == "__main__":
    unittest.main()
