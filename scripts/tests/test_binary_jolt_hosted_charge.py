"""Tail-window degrees of the family host schedule."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import binary_jolt_one_claim as schedule


class MergedDegrees(unittest.TestCase):
    def test_slot_and_call_windows_preserve_the_native_tail(self):
        # One GF slot precedes its six call variables; a longer M window
        # contributes degree nine only in its own four tail coordinates.
        self.assertEqual(schedule.merged_degrees((2, 4), ((4, 9), (6, 7), (7, 3))),
                         [3, 7, 7, 9, 9, 9, 9])


if __name__ == '__main__':
    unittest.main()
