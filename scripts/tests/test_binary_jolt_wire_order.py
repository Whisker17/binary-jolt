"""Ordered register-pair wire vector and its permutation controls."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import binary_jolt_wire_order as order


class WireOrder(unittest.TestCase):


    def test_pair_identity_reads_follow_the_pointer(self):
        v = list(order.FROZEN_PAIR)
        rc = 'memory.bytecode.RecordCheck.out.gf.'
        self.assertEqual(v[-3:], [rc + 'a', rc + 'b', rc + 'p'])
        self.assertLess(v.index(rc + 'G'), v.index(rc + 'a'))
        self.assertNotEqual(order.encode(order.pair_superseded()), order.encode(v))

    def test_pair_vector_matches_frozen(self):
        self.assertEqual(order.pair_vector(), list(order.FROZEN_PAIR))


    def test_permutation_changes_encoding(self):
        v = list(order.FROZEN_PAIR)
        w = v[:]
        w[100], w[101] = w[101], w[100]
        self.assertNotEqual(order.encode(v), order.encode(w))


if __name__ == '__main__':
    unittest.main()
