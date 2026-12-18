"""Check proof suite summaries against nextest's JUnit format."""

import io
from pathlib import Path
import tempfile
import unittest

from scripts.ci.proof_test_results import report_results


class ProofTestResultsTests(unittest.TestCase):
    def report(self, xml, expected):
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "junit.xml"
            if xml is not None:
                report.write_text(xml, encoding="utf-8")
            summary = io.StringIO()
            return report_results(report, expected, summary), summary.getvalue()

    # keep: (b) a partial nextest run reports failed and unstarted tests individually.
    def test_partial_report_distinguishes_failure_from_not_run(self):
        passed, summary = self.report("""
            <testsuites><testsuite name="prover::tests">
            <testcase classname="prover::tests" name="proof::a"/>
            <testcase classname="prover::tests" name="proof::b"><failure/></testcase>
            </testsuite></testsuites>
        """, {("prover::tests", name) for name in ("proof::a", "proof::b", "proof::c")})
        self.assertFalse(passed)
        self.assertIn("2 completed tests", summary)
        self.assertIn("Failed <code>prover::tests / proof::b</code>", summary)
        self.assertIn("Not run <code>prover::tests / proof::c</code>", summary)

    # keep: (b) an absent result file leaves test completion unknown.
    def test_missing_report_identifies_tests_without_recorded_results(self):
        passed, summary = self.report(None, {("prover::tests", "proof::a")})
        self.assertFalse(passed)
        self.assertIn("No recorded result for <code>prover::tests / proof::a</code>", summary)

    # keep: (d) valid JUnit can record a selection that ran zero tests.
    def test_empty_report_only_covers_an_empty_selection(self):
        xml = "<testsuites tests=\"0\" failures=\"0\" errors=\"0\"/>"
        self.assertTrue(self.report(xml, set())[0])
        self.assertFalse(self.report(xml, {("prover", "test")})[0])
