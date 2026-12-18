"""The Rmw and Trap classes against a RISC-V reference over the system page."""
import contextlib
import io
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import binary_jolt_bitwise_check as bw
import binary_jolt_rmw_trap as rt


class RmwTrap(unittest.TestCase):
    # keep: (c) every class against the reference machine, catalogue ranges against AT §3.5
    def test_check(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertGreater(rt.check(), 0)

    # keep: (d) class IDs are wire values of the class header
    def test_catalogue_boundaries(self):
        cat = rt.CATALOGUE
        self.assertEqual((cat[78].group, cat[78].width, cat[78].shape), ("LR", 32, "W0"))
        self.assertEqual((cat[84].group, cat[84].shape, cat[84].outcome), ("SC", "W0", 0))
        self.assertEqual((cat[96].op, cat[96].csr, cat[96].imm, cat[96].discard),
                         ("RW", "mstatus", False, False))
        self.assertEqual((cat[179].op, cat[179].csr, cat[179].imm, cat[179].discard),
                         ("RC", "mtval", True, True))
        self.assertEqual([c.code for c in cat[:6]], [16, 16, 17, 17, 18, 19])

    # keep: (e) LR and SC below k_start and misaligned addresses have no class
    def test_lower_bound_and_alignment(self):
        layout = rt.LAYOUT
        spec = rt.SpecMachine(layout)
        spec.regs[1] = layout.base + 8 * (layout.k_start - 1)
        with self.assertRaises(rt.NoWitness):
            spec.step(("LR", 64, 5, 1))
        spec.regs[1] = rt.guest_address(layout, 2, 4)
        with self.assertRaises(rt.NoWitness):
            spec.step(("SC", 64, 5, 1, 2))

    # keep: (b) a Chain bit above a .W lane changed the other half of the word
    def test_unused_chain_bits_stay_in_lane(self):
        for class_id in (24, 25, 18, 19):  # AMOAND.W and AMOOR.W at offsets 0 and 4
            cls = rt.CATALOGUE[class_id]
            record = bw.Record(class_id, old=0, src=0, chain=1 << 40)
            self.assertTrue(rt.equations_hold(cls, record))
            self.assertEqual(rt.rmw_effect(cls, 0, 0, 0, 0, 1 << 40, True)[0], 0)

    # keep: (b) out-of-domain and changing page writes were accepted; gap words diverged
    def test_domain_and_page(self):
        layout = rt.LAYOUT
        for address, reason in [(layout.base + 8 * (1 << layout.log_k), "outside-ram-domain"),
                                (rt.RAM_START - 64, "protected-page")]:
            spec = rt.SpecMachine(layout)
            spec.regs[1], spec.regs[2] = address, 1
            with self.assertRaises(rt.NoWitness) as caught:
                spec.step(("AMO", "SWAP", 64, 7, 1, 2))
            self.assertEqual(caught.exception.reason, reason)
        gap = rt.layout_from_io(16, 12)
        spec = rt.run(gap, [("AMO", "SWAP", 64, 7, 1, 2)], {1: gap.base + 16, 2: 1})
        self.assertEqual(spec.ram, {2: 1})

    # keep: (b) layouts that the canonical 64-byte rebuild rejects were admitted
    def test_layout_admission(self):
        for layout in (rt.Layout(rt.RAM_START - 128, rt.RAM_START - 8, 12),
                       rt.Layout(0, rt.RAM_START - 64, 28),
                       rt.Layout(rt.RAM_START - 256, rt.RAM_START - 248, 12)):
            with self.subTest(layout=layout), self.assertRaises(rt.LayoutError) as caught:
                rt.admit_layout(layout, page_rules=True)
            self.assertEqual(caught.exception.reason, "not-canonical")
        rt.admit_layout(rt.Layout(rt.RAM_START - 128, rt.RAM_START - 120, 12), page_rules=True)
        with self.assertRaises(rt.LayoutError):
            rt.layout_from_io((1 << 31) - 64, 28)

    # keep: (b) a reachable CSRRC mtvec reserved class was exempted from every comparison
    def test_snapshot_csrrc_mtvec(self):
        for source, rd, class_id in [(("reg", 2), 9, 157), (("imm", 1), 0, 163)]:
            spec = rt.SpecMachine(rt.LAYOUT)
            spec.ram[rt.LAYOUT.page(rt.PAGE["mtvec"])] = 0x1003
            spec.regs[2] = 1
            self.assertEqual(spec.step_rmw(("CSR", "RC", "mtvec", rd, source)).id, class_id)
            self.assertEqual(spec.page(rt.PAGE["mtvec"]), 0x1001)
            self.assertEqual(spec.regs[9], 0x1003 if rd else 0)

    # keep: (b) an absent LR chain of length zero raised in the BitwiseCheck model
    def test_member_over_full_catalogue(self):
        classes = [c.bitwise() for c in rt.CATALOGUE]
        lr, add = rt.BY_KEY[("LR", None, 64, "D", False, None, None, False)], rt.CATALOGUE[4]
        records = [bw.honest_chain(classes[add.id], bw.Record(add.id, old=5, src=7)),
                   bw.Record(lr.id, old=9, resv=0, base=rt.LAYOUT.k_start)]
        bw.member_vector(bw.Instance(classes, records, 6), True, random.Random(3))

    # keep: (e) arbitrary layout fields give admission or a LayoutError, never another exception
    def test_arbitrary_layout_sizes(self):
        rng = random.Random(704)
        for _ in range(3000):
            wide = rng.randrange(-(1 << 70), 1 << 70)
            base = rng.choice((rt.RAM_START - 8 * rng.randrange(-4, 1 << 12), wide))
            io_end = base + rng.choice((8 * rng.randrange(-4, 1 << 11), wide))
            layout = rt.Layout(base, io_end, rng.randrange(-4, 80), rng.random() < 0.5)
            try:
                rt.admit_layout(layout, page_rules=rng.random() < 0.5)
            except rt.LayoutError:
                continue
            self.assertGreater(layout.base, 0)
            self.assertLessEqual(layout.io_end, rt.RAM_START - rt.SYSTEM_PAGE_BYTES)

if __name__ == "__main__":
    unittest.main()
