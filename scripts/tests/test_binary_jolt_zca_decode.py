"""Strict decoding on both grids, holes, step lanes, E_src and the protection hull."""
import contextlib
import io
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import binary_jolt_zca_decode as zd

NOP4 = (0x00000013).to_bytes(4, "little")


class ZcaDecode(unittest.TestCase):
    # keep: (c) every halfword against the upstream expander's frozen digest, and Z §8's example
    def test_check(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertGreater(zd.check(), 0)

    # keep: (b) WFI and FENCE.I decoded as rows; ECALL on the word grid had no rule
    def test_word_admission(self):
        for word in (bytes.fromhex("73005010"), zd.FENCE_I.to_bytes(4, "little")):
            for profile in (zd.ZCA_ZICSR, zd.RV64I):
                with self.subTest(word.hex(), profile=profile), self.assertRaises(zd.DecodeError):
                    zd.decode_image([(zd.RAM_START, word)], profile)
        image = zd.decode_image([(zd.RAM_START, bytes.fromhex("73000000"))], zd.RV64I)
        self.assertEqual(([r.kind for r in image.rows], image.e_src), (["hole"], zd.RAM_START + 4))

    # keep: (b) C.NOP then CLMUL on a Zca and Zbc key was rejected
    def test_zbc_after_compressed(self):
        data = bytes.fromhex("01003395c50a")
        image = zd.decode_image([(zd.RAM_START, data)], zd.Profile(zca=True, zbc=True))
        self.assertEqual([(r.index, r.word) for r in image.rows if r.kind == "i32"],
                         [(0, zd.NOP), (1, 0x0AC59533)])
        with self.assertRaises(zd.DecodeError):
            zd.decode_image([(zd.RAM_START, data)], zd.ZCA_ZICSR)

    # keep: (b) leading padding moved pc_base, and E_src passed 2^64
    def test_source_bounds(self):
        image = zd.decode_image([(zd.RAM_START, bytes(8) + b"\x01\x00")], zd.ZCA)
        self.assertEqual((image.pc_base, image.n_t), (zd.RAM_START + 8, 1))
        with self.assertRaises(zd.DecodeError):
            zd.decode_image([((1 << 64) - 2, NOP4)], zd.ZCA)
        self.assertEqual(zd.decode_image([((1 << 64) - 4, NOP4)], zd.ZCA).e_src, 1 << 64)

    # keep: (b) decoded rows reported one step lane, not Step2_1 then Step2_0
    def test_step_lanes(self):
        image = zd.decode_image([(zd.RAM_START, b"\x01\x00\x01\x00")], zd.ZCA)
        self.assertEqual([r.lane for r in image.rows], [1, 0])
        high = zd.RAM_START + (1 << 29) - 4
        image = zd.decode_image([(high, b"\x01\x00")], zd.ZCA)
        self.assertEqual(image.rows[0].lane, zd.HI)
        self.assertEqual(zd.fall_through(high, zd.HI, zd.high_mask(high, 1)), high + 2)

    # keep: (e) arbitrary images decode or raise DecodeError, never another exception
    def test_arbitrary_images(self):
        rng = random.Random(704)
        profiles = [zd.ZCA, zd.ZCA_ZICSR, zd.RV64I, zd.Profile(zicsr=True, a=True), zd.ADDONS]
        for _ in range(3000):
            data = bytes(rng.randrange(256) for _ in range(rng.randrange(0, 24)))
            start = rng.choice((zd.RAM_START + 2 * rng.randrange(8), (1 << 64) - 2 * rng.randrange(12)))
            try:
                image = zd.decode_image([(start, data)], rng.choice(profiles))
            except zd.DecodeError:
                continue
            self.assertEqual(len(image.rows), image.n_t)
            self.assertLessEqual(image.e_src, min(start + len(data), 1 << 64))
            self.assertGreaterEqual(image.pc_base, start)


if __name__ == "__main__":
    unittest.main()
