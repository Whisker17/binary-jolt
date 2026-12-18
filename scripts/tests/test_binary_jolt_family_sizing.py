"""Independent padding boundaries and frozen family-storage vectors."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import binary_jolt_family_sizing as sizing


class FamilySizing(unittest.TestCase):
    def test_padding_boundary_minimum(self):
        for n in range(1, 15):
            minimum = sizing.least_calls(n)
            self.assertEqual((minimum - 1).bit_length(), n)
            self.assertLess((minimum - 2).bit_length(), n)
        self.assertEqual(sizing.least_calls(None), 0)
        self.assertEqual(sizing.least_calls(0), 1)

    def test_frontier_covers_feasible_call_counts(self):
        # Two cycles fit two calls of either kind, or one of each.
        expected = {
            (None, None), (0, None),
            (1, None), (None, 0), (None, 1), (0, 0),
        }
        self.assertEqual(set(sizing.padded_vectors(1, (0, 1))), expected)
        self.assertEqual(set(sizing.padded_vectors(1, (0, 1), maximal=True)),
                         {(1, None), (None, 1), (0, 0)})

    def test_separate_family_storage_vectors(self):
        self.assertEqual(sizing.per_call_bits(22, 5), (384, 576))
        self.assertEqual(sizing.per_call_bits(22, 8), (320, 512))
        self.assertEqual(sizing.per_call_bits(31, 7), (512, 704))
        self.assertEqual(sizing.per_call_bits(31, 9), (384, 576))

    def test_trace_cap_admits_two_sheets_and_rejects_exponent_32(self):
        self.assertEqual(sizing.layout(31, (None, 30), 20, 20).p_c, 2)
        self.assertEqual(sizing.layout(31, (None, 31), 20, 20).p_c, 4)
        for vector in ((None, None), (None, 30)):
            with self.subTest(vector=vector):
                with self.assertRaisesRegex(ValueError, 'trace exponent outside domain'):
                    sizing.layout(32, vector, 20, 20)

    def test_frontier_and_neighbors_cover_all_binary_layouts_through_exponent_14(self):
        vectors, edges = sizing.monotonicity_check(max_t=14)
        self.assertGreater(vectors, 0)
        self.assertGreater(edges, vectors)

    def test_interior_cl_sheet_regression_fails_monotonicity(self):
        original = sizing.layout
        self.assertEqual(original(5, (1, None), 20, 20).p_c, 1)
        self.assertEqual(original(5, (2, None), 20, 20).p_c, 1)

        def changed(t, vector, b=28, a=32, fixed=False):
            result = original(t, vector, b, a, fixed)
            if (t, vector, b, a) == (5, (1, None), 20, 20):
                return result._replace(p_c=2)
            return result

        with patch.object(sizing, 'layout', side_effect=changed):
            with self.assertRaisesRegex(AssertionError, 'capacity monotonicity'):
                sizing.monotonicity_check(5)

    def test_tables_include_selected_layouts_capacities_sheets_and_guarantees(self):
        table = sizing.tables()
        for row in (
            '| 21 | 7 | 320 | 2 | 5 | 576 | 4 |',
            '| (20, 20) | 20–27 | omitted | -2 | -3 | -3 |',
            '| (28, 32) | 28–31 | omitted | -3 | -4 | -5 |',
            '| 1–14 | 1 | 2 | 4 | 4 |',
            '| CL | 30 | (31, None) at 31 |',
            '| GF | 30 | (None, 31) at 31 |',
            '| CL+GF | 30 | (31, 30) at 31 |',
            '| `rv64i_zbc` | CL | 30 |',
            '| `rv64i_xgf128` | GF | 30 |',
            '| `rv64i_zbc_xgf128` | CL+GF | 30 |',
            '| `rv64i_zbc_xgf128_xkeccak` | CL+GF | none (Keccak unsized) |',
        ):
            with self.subTest(row=row):
                self.assertIn(row, table)

    def test_configuration_family_sets(self):
        self.assertEqual(len(sizing.CONFIG.CONFIGURATIONS), 32)
        for configuration in sizing.CONFIG.CONFIGURATIONS:
            name = sizing.configuration_set(configuration)
            self.assertEqual('CL' in name, configuration.has('zbc'))
            self.assertEqual('GF' in name, configuration.has('xgf128'))


if __name__ == '__main__':
    unittest.main()
