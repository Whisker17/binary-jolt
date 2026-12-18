"""Tiled classes, joint record weights and the class-header codec of the port-core spec."""
import contextlib
import io
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import binary_jolt_tiled_weights as tw


class TiledWeights(unittest.TestCase):
    # keep: (c) J_S, tile weights and the lower-bound carry against brute-force MLEs
    def test_check(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertGreater(tw.check(), 0)

    # keep: (b) M blocks were missing: an M-only key writes 00, and M with Zicsr writes 00 00 00
    def test_m_block_present(self):
        m_only = tw.Key.of((), (3,))
        self.assertEqual(tw.encode_header(m_only, {}), b"\x00")
        self.assertEqual(tw.decode_header(b"\x00", m_only, 1 << 20, {3: 0}, tw.WIDE), ({"M": {}}, 1))
        m_zicsr = tw.Key.of({"zicsr"}, (3,))
        self.assertEqual(tw.encode_header(m_zicsr, {}), bytes(3))
        decoded, offset = tw.decode_header(bytes(3), m_zicsr, 1 << 20, {3: 0, 7: 0, 8: 0}, tw.WIDE)
        self.assertEqual((decoded, offset), ({"M": {}, "Rmw": {}, "Trap": {}}, 3))

    # keep: (e) a nonzero BitZ M size byte was accepted as one record of class 0
    def test_m_size_byte_zero(self):
        key, data = tw.Key.of((), (3, 5)), bytes.fromhex("010001000000")
        with self.assertRaises(tw.HeaderError) as caught:
            tw.decode_header(data, key, 8, {3: 1, 5: 0}, {3: 3, 5: 3})
        self.assertEqual(caught.exception.reason, "size-byte")
        self.assertEqual(tw.decode_header(data, key, 8, {3: 0, 5: 0}, {3: 3, 5: 3}),
                         ({"M": {0: 1}}, 6))

    # keep: (b) unequal native digit widths: K = 128 split 4 + 3, A = k_start = 16 carries
    def test_unequal_digit_widths(self):
        self.assertEqual(tw.lower_bound_ovf(16, 16, (4, 3)), 1)
        self.assertEqual(tw.lower_bound_ovf(15, 16, (4, 3)), 0)

    # keep: (e) arbitrary header bytes decode or raise HeaderError, never another exception
    def test_arbitrary_bytes(self):
        rng = random.Random(704)
        for _ in range(3000):
            data = bytes(rng.randrange(256) for _ in range(rng.randrange(24)))
            addons = {a for a in ("a", "zicsr") if rng.random() < 0.5}
            m_kinds = [k for k in (3, 5) if rng.random() < 0.4]
            key = tw.Key.of(addons, m_kinds, rng.random() < 0.4)
            exponents = {k: rng.randrange(4) for k in key.kinds}
            try:
                tw.decode_header(data, key, rng.randrange(1, 1 << 40), exponents, tw.WIDE)
            except tw.HeaderError:
                pass


if __name__ == "__main__":
    unittest.main()
