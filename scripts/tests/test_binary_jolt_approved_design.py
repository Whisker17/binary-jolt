"""The retained one-claim continuation algebra."""
from pathlib import Path
import subprocess
import sys
import unittest

SCRIPTS=Path(__file__).resolve().parents[1]

class ApprovedDesignTests(unittest.TestCase):
    def test_new_ledgers_check(self):
        for module in ('binary_jolt_one_claim',):
            with self.subTest(module=module):
                run=subprocess.run([sys.executable,'-B',str(SCRIPTS/(module+'.py')),'--check'],
                                   cwd=SCRIPTS.parent,text=True,capture_output=True)
                self.assertEqual(run.returncode,0,run.stdout+run.stderr)

if __name__=='__main__': unittest.main()
