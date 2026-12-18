"""Run against the real_programs executable built with trace-timing."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class OutputCollisions(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def reject(self, *args):
        result = subprocess.run(
            [BENCH, "--commit", "0" * 40, *args],
            cwd=self.directory,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("output collision", result.stderr)

    # keep: (b) distinct spellings can resolve to one file on macOS
    @unittest.skipUnless(sys.platform == "darwin", "requires case-insensitive macOS")
    def test_case_alias(self):
        self.reject("--phases", "Timing.json", "--json", "timing.json")
        path = self.directory / "Timing.json"
        self.assertTrue(path.samefile(self.directory / "timing.json"))
        self.assertEqual(path.read_bytes(), b"")

    # keep: (b) distinct directory entries can point to one inode
    def test_hard_link(self):
        path = self.directory / "results.json"
        path.write_text("original")
        os.link(path, self.directory / "timing.json")
        self.reject("--json", "results.json", "--phases", "timing.json")
        self.assertEqual(path.read_text(), "original")

    # keep: (b) a later trace collision must leave the first trace intact
    def test_second_trace_alias(self):
        first = self.directory / "trace.1.json"
        first.write_text("first")
        results = self.directory / "trace.2.json"
        results.write_text("results")
        self.reject("--samples", "2", "--phases", "trace", "--json", "trace.2.json")
        self.assertEqual(first.read_text(), "first")
        self.assertEqual(results.read_text(), "results")


if __name__ == "__main__":
    BENCH = Path(sys.argv.pop(1)).resolve(strict=True)
    unittest.main()
