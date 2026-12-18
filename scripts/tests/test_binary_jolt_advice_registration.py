"""Part A's unground registration charge in the published soundness envelope."""
import json
from pathlib import Path
import subprocess
import sys
import unittest

from scripts import binary_jolt_composition_bound as C


class AdviceRegistrationTests(unittest.TestCase):
    def test_charge_covers_joint_phase_and_any_suffix(self):
        H = C.H
        for registrations in (0, 1, 13):
            for suffix_bits in (0, 4, 20):
                base = [('registration tau', 0, 3 * H),
                        ('closing', suffix_bits, H)]
                corrected = [('registration tau and code', 0,
                              (3 + 6 * registrations) * H), base[1]]
                eta, completion = C.advice_registration_envelope(
                    *C.terms(base), registrations)
                actual_eta, actual_completion = C.terms(corrected)
                self.assertGreaterEqual(eta, actual_eta)
                self.assertGreaterEqual(completion, actual_completion)
                if suffix_bits == 0:
                    self.assertEqual((eta, completion),
                                     (actual_eta, actual_completion))
        with self.assertRaises(ValueError):
            C.advice_registration_envelope(H, H, -1)

    def test_published_levels_and_both_commands(self):
        root = Path(__file__).resolve().parents[2]
        # The published registration levels (avg, q, wc) of both domains.
        published = ('124.272', '125.192', '62.596')
        budgets = {'version 1 / public': 21, 'committed': 30}
        for script in ('binary_jolt_composition_bound.py',
                       'binary_jolt_transcript_policy.py'):
            result = subprocess.run(
                [sys.executable, '-B', str(root / 'scripts' / script),
                 '--registration-levels'], check=True, capture_output=True, text=True)
            rows = json.loads(result.stdout)
            self.assertEqual([r['eta_times_H_inverse'] for r in rows], ['7', '7'])
            self.assertEqual([r['FV_times_H_inverse'] for r in rows], ['25/4', '25/4'])
            self.assertCountEqual([row['domain'] for row in rows], budgets)
            for row in rows:
                self.assertEqual((row['avg'], row['q'], row['wc']), published)
                # Independently check the q=1 inequality at the advertised floor.
                q = C.Decimal(2) ** C.Decimal(row['avg'])
                coefficient = (C.Decimal(7) +
                               C.Decimal(C.Fr(row['FV_times_H_inverse']).numerator) /
                               C.Decimal(C.Fr(row['FV_times_H_inverse']).denominator))
                self.assertLess(q * coefficient, C.Decimal(2)**128)


if __name__ == '__main__':
    unittest.main()
