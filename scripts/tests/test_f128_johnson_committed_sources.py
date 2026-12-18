"""Committed trace sources (johnson-opening section 11) against independent byte anchors and root compatibility."""
import unittest
from fractions import Fraction

from scripts import f128_johnson_committed as committed
from scripts import binary_jolt_grinding_ledger as grinding


def setUpModule():
    committed.manifest()


class CommittedSources(unittest.TestCase):
    def test_t20_compatible_source_reduces_expected_proof_bytes(self):
        # At set 5, t = 20, b_s = 21, the compatible set-1 schedule uses 327,214.328
        # bytes. Keeping the configured source at the same entrances uses 339,600.934.
        chosen = committed.select_committed((20, 5, 21))
        self.assertEqual(chosen['source'], 1)
        self.assertEqual((chosen['it'], chosen['js'], chosen['tail_set'], chosen['M']), (2, 1, 4, 17))
        self.assertAlmostEqual(float(chosen['bytes']), 327_214.3277324429, places=6)
        incumbent = committed.join(committed.trace_row(20, 5), committed.static_row(21), 2, 1,
                                   committed.trace_row(17, 4))
        self.assertAlmostEqual(float(incumbent['bytes']), 339_600.93366953114, places=6)
        self.assertLess(committed.select_key(chosen), committed.select_key(incumbent))

    def test_sources_at_t20_are_the_two_compatible_rate_one_schedules(self):
        # Each compatible set contributes its single selected schedule, with the
        # configured source first and other source sets in ascending order.
        sources = committed.trace_sources(20, 1)
        self.assertEqual([source for source, _ in sources], [1, 5])
        for set_id, row in sources:
            self.assertEqual(row, committed.trace_row(20, set_id))

    def test_compatibility_needs_the_root_layout_and_the_commit_samples(self):
        configured = committed.trace_row(20, 1)
        self.assertTrue(committed.compatible(committed.trace_row(20, 5), configured))
        for name, change in (('d', lambda v: dict(v, d=v['d'] + 1)),
                             ('kind', lambda v: dict(v, kind='exact'))):
            with self.subTest(level_zero=name):
                row = dict(configured, levels=[change(configured['levels'][0])] + configured['levels'][1:])
                self.assertFalse(committed.compatible(row, configured))
        samples = dict(configured, commit_sample_bytes=configured['commit_sample_bytes'] + 16)
        self.assertFalse(committed.compatible(samples, configured))
        self.assertFalse(committed.compatible(committed.trace_row(20, 2), configured))

    def test_smallest_join_bytes_and_queries_by_hand(self):
        # r1-s1 at t = 1 entering level 0 of the trace (mu 2: exact, k 0, c 2, d 3, all 8
        # positions) and of the b_s = 2 static row (static0, k 1, c 2, d 5, all 32), with the
        # r1-s1 t = 2 tail (mu 3: exact, k 1, c 2, d 3, all positions). Commitment section 6:
        # B_fixed = 32 mu + 32 (R - 1) + 16 * 2^res + 8 R and 16 * 2^k bytes per opened leaf.
        trace, static, tail = (committed.trace_row(1, 1), committed.static_row(2),
                               committed.trace_row(2, 1))
        x = committed.join(trace, static, 1, 1, tail)
        self.assertEqual((x['M'], x['Q'], x['gq']), (2, 0, 0))
        trace_prefix = 32 * 0 + 8          # no round at k = 0, one level's count words
        static_prefix = 32 * 1 + 8         # one scalar round
        join_root = 32
        entrances = 8 * 16 + 32 * (2 * 16)  # every position of both entrance levels
        tail_opening = (32 * 3 + 32 * 0 + 16 * 4 + 8) + 8 * (2 * 16)
        structure = trace_prefix + static_prefix + join_root + entrances + tail_opening
        self.assertEqual(structure, 1656)
        bits = [g for _, g, _ in x['ph']]
        self.assertEqual(bits, [7, 1, 6, 1, 1, 4])
        nonces = sum((grinding.expected_nonce_bytes(g) for g in bits), Fraction(0))
        self.assertEqual(x['bytes'], structure + nonces)


if __name__ == '__main__':
    unittest.main()
