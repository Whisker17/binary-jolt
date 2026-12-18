"""Check the paired parent with the real input-loop benchmark."""

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class PairedOrder(unittest.TestCase):
    def run_pairs(self, count):
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "pairs.json"
            result = subprocess.run(
                [BENCH, "--commit", "0" * 40, "--against", BENCH,
                 "--samples", str(count), "--json", path],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            return json.loads(path.read_text())["samples"], result.stdout

    # keep: (a) the one-pair smoke still starts with base and warns about odd counts
    def test_one_pair(self):
        samples, stdout = self.run_pairs(1)
        self.assertEqual([sample["arm"] for sample in samples], ["base", "head"])
        self.assertIn("warning: use an even pair count for gain decisions", stdout)

    # keep: (a) paired records retain launch order and the summary uses arm-keyed ratios
    def test_alternating_pairs(self):
        samples, stdout = self.run_pairs(4)
        self.assertEqual(
            [(s["sample_index"], s["pair_position"], s["order"], s["arm"]) for s in samples],
            [(1, 1, 1, "base"), (1, 2, 2, "head"), (2, 1, 3, "head"), (2, 2, 4, "base"),
             (3, 1, 5, "base"), (3, 2, 6, "head"), (4, 1, 7, "head"), (4, 2, 8, "base")],
        )
        self.assertTrue(all(s["metrics"]["verified"] for s in samples))
        self.assertNotIn("warning:", stdout)
        pairs = {}
        for s in samples:
            pairs.setdefault(s["sample_index"], {})[s["arm"]] = s["metrics"]["prove_ns"]
        ratios = [pair["head"] / pair["base"] for pair in pairs.values()]
        self.assertIn(
            f"paired head/base prove time {math.prod(ratios) ** 0.25:.4f}x geometric mean "
            f"({min(ratios):.4f}–{max(ratios):.4f}x)",
            stdout,
        )


if __name__ == "__main__":
    BENCH = Path(sys.argv.pop(1)).resolve(strict=True)
    unittest.main()
