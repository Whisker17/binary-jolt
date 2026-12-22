"""Specification vectors for the read-address rule and its Rust fixture switch."""
import unittest

from scripts import binary_jolt_grinding_ledger as grinding
from scripts import binary_jolt_ra_layout as layout


class ReadAddressLayout(unittest.TestCase):
    def test_implementation_uses_the_spec_layout(self):
        self.assertEqual(layout.RUST_RULE, 'balanced')
        self.assertEqual(layout.rust_chunk_widths(24, 24),
                         ([4, 4, 4, 3, 3, 3, 3], [4, 4, 4, 4, 4, 4]))
        for b in (1, 13, 24, 28):
            for a in (5, 19, 32):
                with self.subTest(b=b, a=a):
                    self.assertEqual(layout.rust_chunk_widths(b, a), layout.chunk_widths(b, a))

    def test_capped_domain_and_one_sheet_vectors(self):
        vectors = {
            (28, 32): ([4] + [3] * 8, [4] * 5 + [3] * 4, 255),
            (24, 32): ([3] * 8, [4] * 5 + [3] * 4, 240),
            (28, 28): ([4] + [3] * 8, [4] * 4 + [3] * 4, 240),
        }
        for dimensions, (bytecode, ram, used) in vectors.items():
            with self.subTest(dimensions=dimensions):
                chosen = layout.choose_layout(*dimensions)
                self.assertEqual(chosen.bytecode_widths, tuple(bytecode))
                self.assertEqual(chosen.ram_widths, tuple(ram))
                self.assertEqual((chosen.p_t, chosen.p_c, chosen.used, chosen.gaps),
                                 (1, 1, used, ()))
                self.assertEqual(len(chosen.key), 5)
        for dimensions in ((29, 20), (20, 33), (0, 20), (20, 4)):
            with self.subTest(dimensions=dimensions), self.assertRaises(ValueError):
                layout.choose_layout(*dimensions)
        for log_T in (0, 32, 33):
            for segments in ((), (41,)):
                with self.subTest(log_T=log_T, segments=segments), self.assertRaises(ValueError):
                    layout.choose_layout(20, 20, log_T=log_T, segments=segments)

    # keep: (b) the grinding ledger keeps the trace exponent when a layout has no segments
    def test_unsegmented_ledger_layouts_reject_an_oversized_execution(self):
        for call in (lambda t: grinding.layout_geometry(20, 20, log_T=t),
                     lambda t: grinding.admissible_layouts(t, 8),
                     lambda t: grinding.front_end_entries(t, 20, 20)):
            call(layout.LOG_T_MAX)
            with self.subTest(call=call), self.assertRaises(ValueError):
                call(layout.LOG_T_MAX + 1)

    def test_joint_pointer_improves_read_key_before_minimizing_chunks(self):
        # CL words occupy 64 columns and its eight-chunk aux occupies 16,
        # at n=t-2. Both fit above column 176 in the selected trace layout.
        chosen = layout.choose_layout(20, 20, log_T=22, families=(('clmul', 20),))
        self.assertEqual((chosen.p_c, chosen.d_ptr, chosen.used), (1, 8, 171))
        self.assertEqual(chosen.key, (1, 14, 7, 90, 7, 8))
        fixed = layout.choose_layout(20, 20, log_T=22,
                                     families=(('clmul', 20),), d_ptr=5)
        self.assertEqual(fixed.key, (1, 17, 9, 75, 8, 5))
        self.assertLess(chosen.key[:-1], fixed.key[:-1])
        # When the original least read-address pair fits, the last component
        # retains the five-chunk pointer.
        usual = layout.choose_layout(20, 20, log_T=22, families=(('clmul', 17),))
        self.assertEqual(usual.key, (1, 10, 5, 150, 5, 5))

    def test_binary_family_can_share_integrated_owner_segments(self):
        chosen = layout.choose_layout(20, 20, log_T=22,
                                     segments=(28, 27, 26), families=(('gf', 17),))
        self.assertEqual(chosen.p_c, 2)
        self.assertGreaterEqual(chosen.d_ptr, 5)
        raw = layout.choose_layout(20, 20, log_T=22, segments=(28, 27, 26))
        self.assertIsNone(raw.d_ptr)
        self.assertEqual(len(raw.key), 5)

    def test_pointer_admissibility(self):
        for d_ptr in (4, 13):
            with self.subTest(d_ptr=d_ptr), self.assertRaises(ValueError):
                layout.choose_layout(20, 20, log_T=22,
                                     families=(('gf', 17),), d_ptr=d_ptr)
        with self.assertRaises(ValueError):
            layout.choose_layout(20, 20, d_ptr=5)

    def test_implemented_domain_caps_bytecode_and_static_rows(self):
        bytecode, ram = layout.rust_chunk_widths(24, 32)
        self.assertEqual(bytecode, [3] * 8)
        self.assertEqual(ram, [4] * 5 + [3] * 4)
        self.assertEqual(layout.trace_geometry(bytecode, ram), (1, 240, ()))
        for dimensions in ((29, 20), (24, 47), (20, 4)):
            with self.subTest(dimensions=dimensions), self.assertRaises(ValueError):
                layout.rust_chunk_widths(*dimensions)
        self.assertEqual(layout.RUST_DOMAIN.bytecode_exponents[-1], 28)
        self.assertEqual(layout.RUST_DOMAIN.static_row_exponents[-1], 29)
        self.assertEqual(layout.SPEC_DOMAIN.static_row_exponents[-1], 29)

    def test_rust_fixture_matches_the_rule(self):
        self.assertEqual(layout.RUST_FIXTURE.read_text(), layout.rust_fixture_text())

if __name__ == '__main__':
    unittest.main()
