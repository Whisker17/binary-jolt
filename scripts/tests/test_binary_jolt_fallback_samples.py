"""Selected committed sources provide their own exact commit-sample error."""
import unittest

from scripts import binary_jolt_keccak_check as keccak


class SourceSamples(unittest.TestCase):
    def test_selected_source_supplies_its_commit_sample_bound(self):
        for trace, static, parameter in ((22, 21, 1), (28, 25, 5), (32, 21, 5)):
            with self.subTest(trace=trace, static=static, parameter=parameter):
                selected = keccak.committed_opening(trace, static, parameter)
                row = keccak.JC.source_row(trace, selected['source'])
                self.assertEqual(selected['commit'], tuple(keccak.JC.commit_phases(row)))
                for name, bits, error in selected['ph']:
                    self.assertLessEqual(bits, keccak.L.DEFAULT_MAX_BITS, name)
                    self.assertLessEqual(error / (1 << bits), keccak.C.H, name)

    def test_keccak_composition_uses_the_selected_source_samples(self):
        phases, (source, _, _) = keccak.reference(1, 24, 'committed', report=False)
        selected = keccak.committed_opening(30, 22)
        self.assertEqual(source, selected['source'])
        self.assertEqual(phases[0][2], selected['commit'][0][2])


if __name__ == '__main__':
    unittest.main()
