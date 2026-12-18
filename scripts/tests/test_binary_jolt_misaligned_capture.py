"""Protocol graph and algebra checks for the shared capture ROM."""
from pathlib import Path
import subprocess
import sys
import unittest


class MisalignedCaptureTests(unittest.TestCase):
    def test_capture_check(self):
        root = Path(__file__).resolve().parents[2]
        run = subprocess.run(
            [sys.executable, "-B", str(root / "scripts/binary_jolt_misaligned_capture.py"), "--check"],
            cwd=root, text=True, capture_output=True,
        )
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_costed_options(self):
        root = Path(__file__).resolve().parents[2]
        run = subprocess.run([sys.executable,"-B","scripts/binary_jolt_misaligned_options.py","--check"],cwd=root,text=True,capture_output=True)
        self.assertEqual(run.returncode,0,run.stdout+run.stderr)


if __name__ == "__main__":
    unittest.main()
