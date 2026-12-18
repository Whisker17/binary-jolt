"""The BitwiseCheck member: chain templates, bit weights and the degree-3 sum-check."""
import contextlib
import io
import random
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import binary_jolt_bitwise_check as bw


class BitwiseCheck(unittest.TestCase):
    # keep: (c) chains, B_M and the member against integer ground truth and brute-force MLEs
    def test_check(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertGreater(bw.check(), 0)

    # keep: (b) adding u(1 + u) to a chain form kept Boolean values and passed every vector
    def test_non_multilinear_form_fails(self):
        point = {"u": 2, "v": 0, "ch": 0, "chp": 0}
        original = bw.chain_value

        def mutated(kind, view):
            return original(kind, view) ^ bw.mul(view["u"], 1 ^ view["u"])

        self.assertEqual(bw.spec_chain_form("AND", point), 0)
        self.assertEqual(mutated("AND", point), 6)
        with mock.patch.object(bw, "chain_value", mutated), \
                contextlib.redirect_stdout(io.StringIO()), self.assertRaises(AssertionError):
            bw.check()

    # keep: (b) adding ch + old*src to the v_rs form changed a round message on both sides
    def test_scalar_form_is_independent(self):
        reserved = bw.BitwiseClass("csrrs mtvec reserved", "AND", 64, 0, 64, scalar=(1, "v_rs", 1))
        instance = bw.Instance([reserved], [bw.Record(0, old=1, src=2, chain=0)], 6)
        original = bw.scalar_value

        def mutated(form, view):
            extra = view["ch"] ^ bw.mul(view["old"], view["src"]) if form == "v_rs" else 0
            return original(form, view) ^ extra

        tables = instance.tables([1, 0, 0, 0, 0, 0], 3)
        self.assertEqual(bw.round_message(instance, tables, 2, reference=True), 12)
        with mock.patch.object(bw, "scalar_value", mutated):
            self.assertEqual(bw.round_message(instance, tables, 2), 24)
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(AssertionError):
                bw.check()

    # keep: (b) records of one class were reversed inside their tiles
    def test_records_keep_tile_order(self):
        records = [bw.Record(0, chain=1), bw.Record(0), bw.Record(0)]
        instance = bw.Instance(bw.small_classes(4)[:1], records, 2)
        self.assertIs(instance.slots[0], records[0])
        self.assertEqual(bw.sumcheck(instance, [0] * instance.n, 3, random.Random(1)), 1)

    # keep: (b) widths [4, 3, 3] put bit 10 of 8A = 1024 at bit 11
    def test_address_view_native_widths(self):
        bit = lambda z: [z >> i & 1 for i in range(6)]  # noqa: E731
        self.assertEqual(bw.address_view_at([[0, 0, 1]], (4, 3, 3), bit(10), []), 1)
        self.assertEqual(bw.address_view_at([[0, 0, 1]], (4, 3, 3), bit(11), []), 0)

    # keep: (e) an invalid record leaves a nonzero residual even where its MLE vanishes at tau
    def test_invalid_records_leave_residuals(self):
        and_class = bw.small_classes(4)[0]
        record = bw.Record(0, old=0, src=0, chain=2)
        residuals = bw.Instance([and_class], [record], 2).residual_table(3)
        self.assertEqual(residuals, [0, 1, 0, 0])
        self.assertEqual(bw.TW.mle(residuals, [0, 0]), 0)
        self.assertFalse(bw.relation_holds(and_class, record, 4))


if __name__ == "__main__":
    unittest.main()
