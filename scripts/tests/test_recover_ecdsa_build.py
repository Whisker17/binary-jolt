import importlib.util
from pathlib import Path
import struct
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "perf/recover_ecdsa/build.py"
SPEC = importlib.util.spec_from_file_location("recover_ecdsa_build", SCRIPT)
build = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(build)

ADDI = 0x0000_0513  # addi a0, zero, 0
NOP = 0x0000_0013


def elf(code, address=0x8000_0000):
    """An ELF64 with one executable section holding `code`."""
    body = code + bytes(-len(code) % 8)
    header = bytearray(64)
    header[:6] = b"\x7fELF\x02\x01"
    struct.pack_into("<H", header, 18, 243)
    struct.pack_into("<Q", header, 40, 64 + len(body))
    struct.pack_into("<HH", header, 58, 64, 2)
    section = bytearray(128)
    struct.pack_into("<II", section, 64, 0, 1)
    struct.pack_into("<QQQQ", section, 72, 6, address, 64, len(code))
    return bytes(header + body + section)


def words(*values):
    return b"".join(struct.pack("<I", value) for value in values)


class CheckRv64imTests(unittest.TestCase):
    # keep: (e) Jolt decodes inline instructions in custom-0 and custom-1, which a 0x5B-only filter passed
    def test_rejects_each_custom_opcode_but_jolt_success(self):
        build.check_rv64im(elf(words(ADDI, build.JOLT_SUCCESS)))
        for opcode in (0x0B, 0x2B, 0x5B, 0x7B):
            with self.subTest(opcode=hex(opcode)), self.assertRaises(ValueError):
                build.check_rv64im(elf(words(ADDI, 0x1000 | opcode)))

    # keep: (b) a trailing c.nop after a 32-bit word was dropped by rounding the section down
    def test_rejects_sections_of_partial_words(self):
        with self.assertRaises(ValueError):
            build.check_rv64im(elf(words(ADDI) + struct.pack("<H", 0x0001)))
        with self.assertRaises(ValueError):
            build.check_rv64im(elf(words(ADDI), address=0x8000_0002))


class CheckTests(unittest.TestCase):
    # keep: (e) an as-shipped build that loaded other bytes than Nullstar's fixture was accepted
    def test_divergent_shipped_build_needs_the_flag(self):
        shipped = {name: b"" for name in build.FILES}
        shipped["program.elf"] = elf(words(ADDI))
        with tempfile.TemporaryDirectory() as scratch:
            entry = Path(scratch)
            for name in build.FILES[1:]:
                (entry / name).parent.mkdir(parents=True, exist_ok=True)
                (entry / name).write_bytes(b"")
            (entry / "program.elf").write_bytes(elf(words(ADDI)))
            build.check(entry, "nullstar", shipped, False)
            (entry / "program.elf").write_bytes(elf(words(NOP)))
            with self.assertRaises(ValueError):
                build.check(entry, "nullstar", shipped, False)
            build.check(entry, "nullstar", shipped, True)


class FreshTests(unittest.TestCase):
    # keep: (b) the builder deleted existing checkouts and output folders it had not created
    def test_replaces_only_folders_it_created(self):
        with tempfile.TemporaryDirectory() as scratch:
            foreign = Path(scratch, "foreign")
            (foreign / ".git").mkdir(parents=True)
            with self.assertRaises(SystemExit):
                build.fresh(foreign)
            self.assertTrue((foreign / ".git").is_dir())
            owned = build.fresh(Path(scratch, "owned"))
            (owned / "old").write_text("")
            self.assertEqual([p.name for p in build.fresh(owned).iterdir()], [build.OWNER])


if __name__ == "__main__":
    unittest.main()
