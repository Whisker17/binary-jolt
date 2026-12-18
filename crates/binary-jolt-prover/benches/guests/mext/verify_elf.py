#!/usr/bin/env python3
"""Reject compressed/atomic instructions and M instructions in the software arm."""

import pathlib
import struct
import sys


def verify(path, software):
    data = path.read_bytes()
    if data[:6] != b"\x7fELF\x02\x01" or struct.unpack_from("<H", data, 18)[0] != 243:
        raise ValueError(f"{path}: expected a little-endian RV64 ELF")
    section_offset = struct.unpack_from("<Q", data, 40)[0]
    section_size, section_count = struct.unpack_from("<HH", data, 58)
    m_count = 0
    for index in range(section_count):
        section = struct.unpack_from("<IIQQQQIIQQ", data, section_offset + index * section_size)
        if not section[2] & 4:
            continue
        start, length = section[4:6]
        if length % 4:
            raise ValueError(f"{path}: executable section has partial instructions")
        for offset in range(start, start + length, 4):
            instruction = struct.unpack_from("<I", data, offset)[0]
            if instruction == 0:  # Linker alignment padding.
                continue
            if instruction & 3 != 3:
                raise ValueError(f"{path}: compressed instruction at file offset {offset:#x}")
            opcode = instruction & 0x7F
            if opcode == 0x2F:
                raise ValueError(f"{path}: atomic instruction at file offset {offset:#x}")
            if opcode in (0x33, 0x3B) and instruction >> 25 == 1:
                m_count += 1
    if software and m_count:
        raise ValueError(f"{path}: software arm contains {m_count} M instructions")
    print(f"{path.parent.name}/{path.name}: {len(data)} bytes; {m_count} static M instructions")


def main():
    root = pathlib.Path(sys.argv[1])
    for name in ("modmul256", "matrix-mul", "hash-probe", "base-convert", "sha256-chain"):
        for arm in ("m", "i"):
            verify(root / name / f"guest-{arm}.elf", arm == "i")


if __name__ == "__main__":
    main()
