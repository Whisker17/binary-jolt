"""Grinding boundary and independent-inventory certificate checks."""
import importlib.util
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('bitz_budget', ROOT / 'scripts/binary_jolt_bitz_budget.py')
B = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(B)


class BitzBudgetTests(unittest.TestCase):
    def test_frozen_inventory_matches_independent_exact_ledger(self):
        self.assertEqual(json.loads(B.FIXTURE.read_text()), B.certificate())

    def test_pre_q_reserve_bounds_every_p4_threshold_in_the_source_interval(self):
        vectors = json.loads(B.VECTORS.read_text())['proofs']
        for index in B.PROOF_ROWS:
            row = vectors[index]
            prime, r = row['plan']['prime'], row['plan']['r_max']
            if 'fixed' in prime:
                continue
            low, high = prime['eighths'] * (1 << (125-r)), 1 << (128-r)
            for loss in (row['m'] + bool(row['guards']), 1, 2):
                reserved = B.fq_bits(loss, low)
                points = {low, high-1}
                for g in range(reserved+1):
                    threshold = -(-(loss << 128) // (1 << g))
                    points.update(q for q in (threshold-1, threshold) if low <= q < high)
                self.assertTrue(all(B.fq_bits(loss, q) <= reserved for q in points))

    def test_zero_bits_are_free_and_the_hard_maximum_rejects_larger_sites(self):
        self.assertEqual(B.expected_hashes(0, 100), 0)
        for bits in (-1, B.MAX_GRINDING_BITS + 1):
            with self.assertRaises(ValueError):
                B.expected_hashes(bits, 1)
        self.assertEqual(B.expected_hashes(25, 1 << 64), 1 << 89)


if __name__ == '__main__':
    unittest.main()
