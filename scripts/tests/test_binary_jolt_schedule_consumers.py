"""Johnson opening reporting at the rv64i_zicclsm and projected segment consumer boundaries."""
from fractions import Fraction
from pathlib import Path
import unittest

from scripts import binary_jolt_composition_bound as composition
from scripts import binary_jolt_configuration_counts as configurations
from scripts import binary_jolt_grinding_ledger as ledger
from scripts import binary_jolt_segments_ledger as segments


class ScheduleConsumers(unittest.TestCase):
    def test_dense_composition_matches_its_concatenated_phases(self):
        comp = configurations.load_composition(Path(__file__).resolve().parents[2], ledger)
        profile = configurations.configuration('rv64i_zicclsm')
        t, w, eta, completion, arg, _, _, _, _ = next(
            configurations.configuration_rows(comp, ledger, profile))
        self.assertEqual((t, w, eta), (1, 8, composition.H))
        # Recompose the maximiser from its phases: the Johnson commit samples, the profile's
        # front end, the image rounds and the selected committed opening at its b_s.
        b, a, m, b_s = arg
        rows = ledger.johnson_rows()
        before, after = profile.front_end(comp, t, b, a)
        phases = (list(rows.commit_phases(rows.trace_row(t))) + list(before)
                  + list(comp.image_phases(m)) + list(after)
                  + list(rows.committed_opening(t, b_s)['ph']))
        # Level 0 of the log T = 1 trace row opens every position, so it draws no commit samples.
        self.assertTrue(rows.trace_row(t)['levels'][0]['all'])
        self.assertEqual(list(rows.commit_phases(rows.trace_row(t))), [])
        self.assertEqual(composition.terms(phases), (eta, completion))

    def test_projected_two_claim_opening_is_grounded_in_f128(self):
        rows = segments.phase2_rows(22, [segments.clmul_family(22, 17)], 26)
        bridge = next(row for row in rows if row[0].startswith('k-claim bridges'))
        batch = next(row for row in rows if row[0].startswith('k-claim batching'))
        self.assertEqual(bridge[1:], (1, 127 * composition.H, 7))
        # One region claim beside the trace claim: k = 2, so the batching is 1/|H| with no site.
        self.assertEqual(batch[1:], (1, composition.H, 0))
        # The joint bridge replaces the baseline bridge, so the opening adds no site.
        self.assertEqual(segments.sixth_category(ledger, [bridge, batch]), (0, 0, 0))
        with self.assertRaises(AssertionError):
            segments.phase2_rows(22, [segments.clmul_family(22, 17)])
        comp = configurations.load_composition(Path(__file__).resolve().parents[2], ledger)
        bound = segments.composite(comp, ledger, 22, 20, 20, 2,
                                   [segments.clmul_family(22, 17)], segments.clmul_segments(22, 17),
                                   configurations.configuration('rv64i_zicclsm_zbc'))
        self.assertEqual(bound['version 2 + Phase 2'][0], Fraction(1, 2**128))


if __name__ == '__main__':
    unittest.main()
