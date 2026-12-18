"""Johnson committed-program composition targets and transcript/certificate conformance."""
import ast
import json
from fractions import Fraction
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import re
import subprocess
import sys
import unittest
from unittest.mock import patch

from scripts import binary_jolt_composition_bound as composition
from scripts import binary_jolt_configuration_counts as configurations
from scripts import binary_jolt_grinding_ledger as ledger
from scripts import f128_johnson_committed as rows


# t, -log2 F_V, 2^128 F_V, k_avg, maximising (b,a,m,b_s), K, |G|, K and |G| maximisers.
LEVELS = (
    (1, '130.000', '0.249873', '127.133', (13, 5, 2, 14), 290, 157, (28, 32, 26, 29), (28, 32, 26, 29)),
    (2, '130.000', '0.249880', '127.133', (1, 11, 7, 6), 301, 163, (28, 32, 26, 29), (28, 32, 26, 29)),
    (3, '130.000', '0.249940', '127.133', (1, 11, 7, 6), 312, 169, (28, 32, 26, 29), (28, 32, 26, 29)),
    (4, '130.000', '0.249970', '127.133', (1, 11, 7, 6), 323, 175, (28, 32, 26, 29), (28, 32, 26, 29)),
    (5, '130.000', '0.249985', '127.133', (1, 11, 7, 6), 333, 180, (28, 32, 26, 29), (28, 32, 26, 29)),
    (6, '130.000', '0.249992', '127.133', (1, 11, 7, 6), 344, 186, (28, 32, 26, 29), (28, 32, 26, 29)),
    (7, '130.000', '0.249996', '127.133', (1, 11, 7, 6), 355, 192, (28, 32, 26, 29), (28, 32, 26, 29)),
    (8, '130.000', '0.249998', '127.133', (1, 11, 7, 6), 365, 197, (28, 32, 26, 29), (28, 32, 26, 29)),
    (9, '130.000', '0.249999', '127.133', (1, 11, 7, 6), 375, 202, (28, 32, 26, 29), (28, 32, 26, 29)),
    (10, '130.000', '0.249999', '127.133', (1, 11, 7, 6), 385, 207, (28, 32, 26, 29), (28, 32, 26, 29)),
    (11, '130.000', '0.249999', '127.133', (1, 11, 7, 6), 395, 212, (28, 32, 26, 29), (28, 32, 26, 29)),
    (12, '130.000', '0.249995', '127.133', (1, 11, 7, 6), 414, 225, (28, 32, 26, 29), (28, 32, 26, 29)),
    (13, '130.000', '0.249997', '127.133', (1, 11, 7, 6), 425, 231, (28, 32, 26, 29), (28, 32, 26, 29)),
    (14, '130.000', '0.249998', '127.133', (1, 11, 7, 6), 436, 237, (28, 32, 26, 29), (28, 32, 26, 29)),
    (15, '130.000', '0.249994', '127.133', (1, 11, 7, 6), 450, 245, (28, 32, 26, 29), (28, 32, 26, 29)),
    (16, '130.000', '0.249995', '127.133', (1, 11, 7, 6), 461, 251, (28, 32, 26, 29), (28, 32, 26, 29)),
    (17, '130.000', '0.249997', '127.133', (1, 11, 7, 6), 472, 257, (28, 32, 26, 29), (28, 32, 26, 29)),
    (18, '130.000', '0.249997', '127.133', (1, 11, 7, 6), 474, 254, (28, 32, 26, 29), (28, 32, 26, 29)),
    (19, '130.000', '0.249995', '127.133', (1, 11, 7, 6), 489, 263, (28, 32, 26, 29), (28, 32, 26, 29)),
    (20, '130.000', '0.249995', '127.133', (1, 11, 7, 6), 500, 269, (28, 32, 26, 29), (28, 32, 26, 29)),
    (21, '130.000', '0.249994', '127.133', (1, 11, 7, 6), 504, 269, (28, 32, 26, 29), (28, 32, 26, 29)),
    (22, '130.000', '0.249997', '127.133', (1, 11, 7, 6), 514, 274, (28, 32, 26, 29), (28, 32, 26, 29)),
    (23, '130.000', '0.249997', '127.133', (1, 11, 7, 6), 524, 279, (28, 32, 26, 29), (28, 32, 26, 29)),
    (24, '130.000', '0.249988', '127.133', (1, 11, 7, 6), 534, 284, (28, 32, 26, 29), (28, 32, 26, 29)),
    (25, '130.000', '0.249995', '127.133', (1, 11, 7, 6), 544, 289, (28, 32, 26, 29), (28, 32, 26, 29)),
    (26, '130.000', '0.249995', '127.133', (1, 11, 7, 6), 554, 294, (28, 32, 26, 29), (28, 32, 26, 29)),
    (27, '130.000', '0.249995', '127.133', (1, 11, 7, 6), 564, 299, (28, 32, 26, 29), (28, 32, 26, 29)),
    (28, '130.000', '0.249997', '127.133', (1, 11, 7, 6), 574, 304, (28, 32, 26, 29), (28, 32, 26, 29)),
    (29, '130.000', '0.249995', '127.133', (1, 11, 7, 6), 584, 309, (28, 32, 26, 29), (28, 32, 26, 29)),
    (30, '130.000', '0.249989', '127.133', (1, 11, 7, 6), 594, 314, (28, 32, 26, 29), (28, 32, 26, 29)),
    (31, '130.000', '0.249994', '127.133', (1, 11, 7, 6), 604, 319, (28, 32, 26, 29), (28, 32, 26, 29)),
)


class CommittedProgramLevels(unittest.TestCase):
    def test_two_recursions_open_with_one_joint_bridge(self):
        trace, static = rows.trace_row(20), rows.static_row(2)
        phases = rows.two_recursions(trace, static)['ph']
        names = [name for name, _, _ in phases]
        # The joint phase draws the trace and static bridges and lambda_S once, before both bodies.
        self.assertEqual(names[0], 'joint bridges, lambda_S')
        self.assertEqual(sum('bridge' in name for name in names), 1)
        self.assertFalse(any(name.startswith('bridge alpha') for name in names))
        trace_body = rows.opening_phases(trace, joint=True)[1:]
        self.assertEqual(list(phases[1:]), trace_body + rows.opening_phases(static)[1:])
        self.assertEqual((phases[len(trace_body)][1], phases[-1][1]), (1, 4))

    def test_squeeze_block_reporting(self):
        level = rows.trace_row(12)['levels'][0]
        # Four 4-byte positions per 16-byte squeeze window, the last window partly discarded.
        self.assertEqual(composition.positions_squeeze_bytes(level), 16 * -(-level['Q'] // 4))
        self.assertEqual(composition.positions_squeeze_bytes({'all': True, 'Q': 8}), 0)
        self.assertEqual(composition.positions_squeeze_bytes({'all': False, 'Q': 400}), 1600)

    def test_reporting_uses_johnson_costs(self):
        data = rows.manifest()
        for row in data['traces'] + data['statics']:
            with self.subTest(t=row.get('t'), set_id=row.get('set_id'), b_s=row.get('b_s')):
                bits = [bits for _, bits, _ in rows.opening_phases(row)]
                seconds, nonce = ledger.site_charge(rows.site_bits(row))
                self.assertEqual(seconds, sum(ledger.grinding_time(g) for g in bits))
                self.assertEqual(seconds, row['seconds'])
                self.assertEqual(nonce, sum(ledger.expected_nonce_bytes(g) for g in bits))
    def test_dense_static_reporting_uses_johnson_geometry_and_bytes(self):
        root = Path(__file__).resolve().parents[2]
        output = StringIO()
        with redirect_stdout(output):
            configurations.section6(root, ledger)
        text = output.getvalue()
        for b_s in (21, 22):
            row = rows.static_row(b_s)
            first = row['levels'][0]
            self.assertIn(f"b_s = {b_s}: k_0 = {first['k']} (Johnson static row), d_0 = {first['d']}", text)
            self.assertIn(f"b_s = {b_s} {float(row['bytes']):,.0f}", text)

    def test_check_retains_front_end_and_sha3_validation(self):
        with patch.object(ledger, 'sha3_256', return_value=bytes(32)):
            with self.assertRaises(AssertionError):
                ledger.check()
        with patch.object(ledger, 'layout_geometry', return_value=ledger.Layout(8, 0, None)):
            with self.assertRaises(AssertionError):
                ledger.check()
        with patch.object(ledger, 'nonce_bytes', return_value=5):
            with self.assertRaises(AssertionError):
                ledger.check()

    def test_sheet_phase_suffix_filter(self):
        # The affine sheet error is filtered by every later site, including closing.
        H = Fraction(1, 2**128)
        phases = [('S_0', 0, H), ('R', 0, H),
                  ('trace positions', 3, Fraction(0)),
                  ('static positions', 5, Fraction(0)),
                  ('terminal closing', 4, 2 * H)]
        eta, error = composition.terms(phases)
        self.assertEqual(eta, H)
        self.assertEqual(error, 2 * H / 2**12 + H / 8)

    def test_johnson_opening_phases(self):
        data = rows.manifest()
        for row in data['traces'] + data['statics']:
            static = 'b_s' in row
            with self.subTest(t=row.get('t'), set_id=row.get('set_id'), b_s=row.get('b_s')):
                phases = rows.opening_phases(row)
                eta, completion = composition.terms(phases)
                self.assertEqual(eta, composition.H)
                self.assertGreater(completion, 0)
                self.assertFalse(any(name.startswith('seed ') for name, _, _ in phases))
                closing = [phase for phase in phases if phase[0].startswith('closing r')]
                self.assertEqual(len(closing), row['levels'][-1]['c'])
                self.assertEqual(closing[-1][1], ledger.TERMINAL_CLOSING_BITS)
                first = 'bridges alpha_B, alpha_I, lambda_S' if static else 'bridge alpha'
                self.assertTrue(phases[0][0].startswith(first), phases[0])
        # The smallest trace row is one all-position level: a bridge and two closing rounds.
        self.assertEqual([(name, bits) for name, bits, _ in rows.opening_phases(rows.trace_row(1))],
                         [('bridge alpha', 7), ('closing r0', 1), ('closing r1', 4)])
        self.assertTrue(rows.trace_row(1)['levels'][0]['all'])

    def test_soundness_table(self):
        root = Path(__file__).resolve().parents[2]
        result = subprocess.run(
            [sys.executable, '-B', 'scripts/binary_jolt_composition_bound.py', '--committed-program'],
            cwd=root, check=True, capture_output=True, text=True)
        lines = result.stdout.splitlines()
        pattern = re.compile(
            r't=\s*(\d+) w=([89]) eta=2\^-128 -log2F_V=(\d+\.\d{3}) argmax=(\([^)]*\)) '
            r'2\^128F_V=(\d+\.\d{6}) k_avg=(\d+\.\d{3}) \([^)]*\) '
            r'k_q=128\.000 k_wc=63\.999 K<=(\d+) \|G\|<=(\d+) '
            r'K_argmax=(\([^)]*\)) G_argmax=(\([^)]*\))')
        actual = {}
        for line in lines:
            match = pattern.fullmatch(line)
            self.assertIsNotNone(match, line)
            t, w, log_F, layout, scaled_F, average, K, G, K_arg, G_arg = match.groups()
            key = (int(t), int(w))
            self.assertNotIn(key, actual)
            actual[key] = (int(t), log_F, scaled_F, average, ast.literal_eval(layout), int(K), int(G),
                           ast.literal_eval(K_arg), ast.literal_eval(G_arg))
        self.assertEqual(set(actual), {(t, 8) for t in range(1, 32)})
        self.assertEqual(tuple(row[0] for row in LEVELS), tuple(range(1, 32)))
        for expected in LEVELS:
            with self.subTest(t=expected[0]):
                self.assertEqual(actual[(expected[0], 8)], expected)


if __name__ == '__main__':
    unittest.main()
