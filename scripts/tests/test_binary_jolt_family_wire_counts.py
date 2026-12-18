"""Wire counts, pointer degrees, and geometry of the binary families."""
import unittest
import sys
from pathlib import Path

from scripts import binary_jolt_family_wire_counts as wire

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class FullArrays(unittest.TestCase):


    def test_record_check_values(self):
        for t, d, gf, cl in ((22, 5, 29, 23), (31, 7, 35, 27), (22, 8, 38, 29)):
            self.assertEqual(sum(wire.gf_values(t, d_ptr=d).values()), gf)
            self.assertEqual(sum(wire.cl_values(t, d_ptr=d).values()), cl)

    def test_binary_families(self):
        for gf, cl, router, outputs, elements in (
                (None, 17, 7, 23, 149), (17, None, 10, 29, 164), (17, 17, 15, 52, 192)):
            rows, _ = wire.protocol_binary_rows(22, gf, cl)
            self.assertEqual(rows['router.cycles'], (0, router))
            self.assertEqual(rows['RecordCheck'], (17 * 7, outputs))
            self.assertEqual(wire.total(rows), elements)
        self.assertEqual(wire.total(wire.binary_rows(22, None, 17)[0]), 329)
        self.assertEqual(wire.total(wire.binary_rows(22, 17, None)[0]), 346)
        self.assertEqual(wire.total(wire.binary_rows(22, 17, 17)[0]), 374)
        self.assertEqual(wire.total(wire.binary_rows_cycle_select(22, None, 17)), 674)
        self.assertEqual(wire.total(wire.binary_rows_cycle_select(22, 17, None)), 823)
        self.assertEqual(wire.total(wire.binary_rows_cycle_select(22, 17, 17)), 1110)

    # keep: (c) virtual suffixes add no cells or per-span RecordCheck values
    def test_exact_capacity_spans_and_logical_height(self):
        self.assertEqual(list(wire.span_logs(13)), [3, 2, 0])
        self.assertEqual(wire.capacity_binary_rows(22, 0, 0), ({}, 0))
        self.assertEqual(wire.capacity_binary_rows(22, 13, 0), wire.protocol_binary_rows(22, 4, None))
        families, segments, degrees, _, _ = wire._binary_records(22, 13, 0, 20, 20)
        self.assertEqual((len(families), len(degrees)), (1, 4))
        self.assertEqual(sum(1 << n for _, n in segments), 13 * 576)
        with self.assertRaisesRegex(ValueError, "exceed trace"):
            wire.capacity_binary_rows(4, 13, 4)

    def test_joint_pointer_drives_record_and_mirror_degrees(self):
        self.assertEqual(wire.binary_layout(22, 19, None).p_c, 1)
        self.assertEqual(wire.binary_layout(22, 20, None).p_c, 2)
        chosen = wire.binary_layout(22, 18, 18)
        family = wire.SL.gf_family(22, 18, d_ptr=chosen.d_ptr)
        self.assertEqual((chosen.p_c, chosen.d_ptr), (1, 8))
        self.assertEqual(family['segments'], [26, 25, 24, 24])
        self.assertEqual(wire.SL.record_check_degrees(22, [family]), [10] * 18)
        self.assertEqual(wire.SL.mirror_degree(22, d_ptr=8), 6)
        self.assertEqual(wire.SL.aux_layout(3, 22, d_ptr=8)[1], 6)
        self.assertEqual(wire.SL.record_degree(wire.SL.gf_family(32, 1, d_ptr=12), 32), 14)


if __name__ == '__main__':
    unittest.main()
