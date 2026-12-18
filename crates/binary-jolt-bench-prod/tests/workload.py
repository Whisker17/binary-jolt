"""Exercise the smallest workload T and the mixed fixture's descriptor cap."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class WorkloadBoundaries(unittest.TestCase):
    def run_bench(self, profile, log_t, directory):
        path = directory / f"{log_t}.json"
        result = subprocess.run(
            [BENCH, "--commit", "0" * 40, "--profile", profile, "--log-t", str(log_t),
             "--threads", "8", "--json", path],
            capture_output=True,
            text=True,
            timeout=300,
        )
        return result, path

    def check_edge(self, profile, accepted, rejected):
        with tempfile.TemporaryDirectory() as scratch:
            directory = Path(scratch)
            result, path = self.run_bench(profile, accepted, directory)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            sample, = json.loads(path.read_text())["samples"]
            self.assertEqual(sample["metrics"]["padded_cycles"], 1 << accepted)
            self.assertTrue(sample["metrics"]["verified"])
            result, _ = self.run_bench(profile, rejected, directory)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(f"log T {rejected}", result.stdout + result.stderr)

    # keep: (a) the smallest request adapts to the requested trace and the preceding T fails
    def test_lower_edge(self):
        self.check_edge("input-loop", 5, 4)

    # keep: (a) the mixed fixture adapts at the descriptor cap and rejects the next T
    def test_fixture_upper_edge(self):
        self.check_edge("all-features-fixture", 22, 23)


if __name__ == "__main__":
    BENCH = Path(sys.argv.pop(1)).resolve(strict=True)
    unittest.main()
