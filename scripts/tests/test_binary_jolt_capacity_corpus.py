"""Checks for converting the two-suite fixed-cut census."""

import json
import subprocess
import sys
import tempfile
import unittest

from scripts.binary_jolt_capacity_corpus import REFERENCE, convert, read_runs


def runs():
    reference, captures = [], []
    for bits in (25, 26):
        row = dict(block=123, trace_bits=bits, input_sha256="b" * 64)
        old = dict(rows=31, ram=26, m=[1] * 13, bigint=[0] * 10, families=[10, 0, 0, 0])
        reference.append(dict(row, cuts=[old]))
        for suite in (1, 2):
            cut = dict(old, index=0, role="Single", entry_pc=8, exit_pc=12, image_extent=32,
                       incoming_snapshot_bits=None, outgoing_snapshot_bits=None,
                       highest_scalar_access=None, highest_port_access=14, flags=[0, 3, 1, 0, 2, 1])
            captures.append(dict(row, hash_suite=suite, horizon=2, advice_bytes=0, public_words=1,
                                 initial_image_extent=32, cut_source="control", cuts=[cut]))
    return reference, captures


class CapacityCorpus(unittest.TestCase):
    # keep: (b) the default reference includes two suites and extra M1 sizes
    def test_cli_with_tracked_reference(self):
        production = [r for r in read_runs(REFERENCE) if r["trace_bits"] in (25, 26)]
        with tempfile.NamedTemporaryFile(mode="w", dir=".") as captures:
            for run in production:
                print(json.dumps(run), file=captures)
            captures.flush()
            output = subprocess.check_output(
                [sys.executable, "-B", "-m", "scripts.binary_jolt_capacity_corpus", captures.name],
                text=True)
        self.assertEqual([json.loads(line) for line in output.splitlines()], production)

    # keep: (e) a second reference suite must agree even when its totals match
    def test_reference_suite_agreement(self):
        legacy, captures = runs()
        reference = convert(legacy, captures)
        self.assertEqual(convert(reversed(reference), captures), reference)
        reference[0]["cuts"][0]["exit_pc"] += 4
        with self.assertRaisesRegex(ValueError, "reference hash suite cuts differ"):
            convert(reference, captures)

    # keep: (d) equal old Keccak exponents do not determine individual partition counts
    def test_exact_counts_in_global_id_order(self):
        reference, captures = runs()
        result = convert(reference, reversed(captures))
        self.assertEqual([(r["trace_bits"], r["hash_suite"]) for r in result],
                         [(25, 1), (25, 2), (26, 1), (26, 2)])
        for run in result:
            cut, = run["cuts"]
            self.assertNotIn("families", cut)
            self.assertEqual(cut["counts"], [0, 3, 1, 0, 2, 1] + [1] * 13 + [0] * 10)

    # keep: (e) incomplete captures and inconsistent fixed cuts cannot seed defaults
    def test_reject_missing_inputs_and_changed_boundaries(self):
        for change in (lambda c: c.pop(), lambda c: c.append(c[0]),
                       lambda c: c[0].update(input_sha256="c" * 64),
                       lambda c: c[0]["cuts"][0].pop("flags"),
                       lambda c: c[0]["cuts"][0].pop("highest_port_access"),
                       lambda c: c[0]["cuts"][0].update(rows=30),
                       lambda c: c[0]["cuts"][0].update(ram=25),
                       lambda c: c[0]["cuts"][0].update(flags=[0, 2, 2, 0, 2, 1])):
            reference, captures = runs()
            change(captures)
            with self.assertRaises(ValueError):
                convert(reference, captures)

    # keep: (d) the new ELF changes cut lengths and integer counts at every trace size
    def test_fixed_window_uses_input_identity(self):
        reference, captures = runs()
        for run in captures:
            run["cuts"][0].update(rows=40, m=[2] * 13)
        captures += [dict(run, trace_bits=run["trace_bits"] - 2) for run in captures]
        result = convert(reference, reversed(captures), [123], fixed_window=True)
        self.assertEqual([(r["trace_bits"], r["hash_suite"]) for r in result],
                         [(bits, suite) for bits in range(23, 27) for suite in (1, 2)])
        for run in captures[-2:]:
            run["cuts"] = [dict(run["cuts"][0], rows=41)]
        with self.assertRaisesRegex(ValueError, "totals differ"):
            convert(reference, captures, [123], fixed_window=True)

    # keep: (e) equal block totals do not guarantee equal boundaries across suites
    def test_fixed_window_rejects_boundary_drift(self):
        reference, captures = runs()
        captures[0]["cuts"][0]["exit_pc"] += 4
        with self.assertRaisesRegex(ValueError, "suite cuts differ"):
            convert(reference, captures, fixed_window=True)
