#!/usr/bin/env python3
"""Reference model of strict source decoding on the halfword and word grids.

Implements the compressed-instruction design (cited as Z) and the system-word rules of the
atomics and system-instruction design (cited as AT) that `docs/book/src/future/isa.md`
summarizes. Citations give sections and line numbers of the unpublished design notes:

- Z §2-§3 (Z:224-286): text rows by halfword, holes, length dispatch, rejection of
  truncated instructions, of reserved parcels and of 48-bit and longer prefixes. On
  keys without Zca the same walker steps by four bytes;
- one word classification for both grids: RV64I words, and the words of each
  enabled add-on (M, A, Zicsr, Zbc's `CLMUL`/`CLMULH`/`CLMULR`, Xgf128, and the
  exact port-call words of Xkeccak and Xbigint, which Z §15 (Z:620-630) admits
  beside Zca); `ECALL` as `TRAP_ENTRY` on Zicsr keys and as a hole (`Valid = 0`)
  that still occupies its four source bytes on every other key (AT:865-871,
  Z:558-560), `MRET` only with Zicsr, and `FENCE.I`, `WFI` and every other
  privileged word rejected on every profile (AT:994-1010). Compressed parcels go
  through the same rule after expansion;
- Z §5 (Z:295-348): the active step lane of each decoded row, `Step2_j` with
  `j = t(k) < 28` or `Step2_hi`, the public mask `M_hi`, and the fall-through
  `FT = PC4 XOR Step2 M_{t(k)}`, against integer `PC + 2` and `PC + 4`;
- Z §8 (Z:425-480): `pc_base` as the lowest decoded start (Z:457), the checked source
  end `E_src <= 2^64` computed before the row grid exists, the rounded protection
  hull, `code_ram_end`, containment and the system-page overlap check, with the
  two-section example of Z:466-481 as a vector;
- Z §9 and §11 (Z:483-506): the expansion of every Zca parcel and `ECALL` lowering.

The expansion table is transcribed from the RVC instruction listings of the RISC-V
unprivileged specification (chapter "C" Standard Extension, tables "RVC opcode map"
and the per-format immediate layouts). Reserved parcels follow line 533 of
`specs/m-mode-trap-csr-semantics.md` in a16z/jolt.

Cross-check against upstream: `UPSTREAM_DIGEST` is the SHA-256 of the 65,536 lines
`%08x\\n` that `jolt_riscv::uncompress_rv64_instruction` (crates/jolt-riscv/src/uncompress.rs
in a16z/jolt at a724aef3b4) returns for halfwords 0 to 0xffff. `upstream_projection` maps
this model onto that function's conventions: rejected parcels and 32-bit prefixes give 0xffffffff,
the four Zcd forms (outside Zca) give their D-extension words, and the HINTs that
upstream folds to `addi x0, x0, 0` do so. Regenerate with a scratch binary and
the identical source in the locked upstream checkout:

    upstream="$(python3 -B scripts/locked_jolt.py)"
    cat > /tmp/rvc.rs <<EOF
    #[path = "$upstream/crates/jolt-riscv/src/uncompress.rs"] mod u;
    fn main() { for h in 0u32..=0xffff { println!("{:08x}", u::uncompress_rv64_instruction(h as u16)); } }
    EOF
    rustc --edition 2021 -O -o /tmp/rvc /tmp/rvc.rs && /tmp/rvc | shasum -a 256

Spec questions
--------------
Q-Z1. Z:490-491 says HINTs "execute as their 32-bit expansions" but does not fix which
      word a HINT expands to. Upstream folds `C.NOP` with a nonzero immediate,
      `C.ADDI` with a zero immediate, and `C.LI`, `C.LUI`, `C.MV` and `C.ADD` with
      `rd = x0` to `addi x0, x0, 0`, but keeps `C.SLLI` with `rd = x0` or a zero shift
      and `C.SRLI`/`C.SRAI` with a zero shift as their own expansions. The bytecode row
      (and so the key) depends on the choice. The model follows upstream.
Q-Z3. AT §6 (AT:994-1010) lists `ECALL` on every key but not `MRET` without Zicsr.
      The model rejects that `MRET`, as for every other privileged word in the table.
Q-Z5. The ISA listings expand `C.BEQZ rs1', off` to `beq rs1', x0, off` (and `C.BNEZ`
      likewise); upstream emits `beq x0, rs1', off`. Both compare the same values, but
      the 32-bit word, and so the bytecode row, differs. Z §9 does not say which
      expansion is normative; the model follows upstream, which the ISA crate calls.

Run `python3 scripts/binary_jolt_zca_decode.py --check`.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import hashlib
import random
import sys

UPSTREAM_DIGEST = "b53ab2e37a71e54bb1e3ddb004558f2b05f0b5bfd49eb5dcc76c760ebbc47b8a"
INVALID = 0xFFFFFFFF
NOP = 0x00000013
ECALL, EBREAK, MRET = 0x00000073, 0x00100073, 0x30200073
WFI, FENCE_I, JOLT_SUCCESS = 0x10500073, 0x0000100F, 0x0000305B
RAM_START = 1 << 31
MAX_TEXT_ROWS = 1 << 28  # K_bytecode <= 2^28 (Z:331-332)
HI = 28  # index of the lane Step2_hi, after Step2_0..Step2_27 (Z:336-341)
CSRS = (0x300, 0x305, 0x340, 0x341, 0x342, 0x343)  # AT §4
AMO_FUNCT5 = (0x00, 0x01, 0x04, 0x08, 0x0C, 0x10, 0x14, 0x18, 0x1C)
LR_FUNCT5, SC_FUNCT5 = 0x02, 0x03


class DecodeError(ValueError):
    def __init__(self, reason: str, address: int | None = None):
        super().__init__(f"{reason} at {address:#x}" if address is not None else reason)
        self.reason, self.address = reason, address


def field(h: int, hi: int, lo: int) -> int:
    return (h >> lo) & ((1 << (hi - lo + 1)) - 1)


def scatter(h: int, top: int, layout: str) -> int:
    """Read an immediate whose bits sit at inst[top:...] in the ISA's `a:b|c|...` notation."""
    value, position = 0, top
    for part in layout.split("|"):
        hi, lo = (int(x) for x in part.split(":")) if ":" in part else (int(part), int(part))
        for bit in range(hi, lo - 1, -1):
            value |= ((h >> position) & 1) << bit
            position -= 1
    return value


def signed(value: int, bits: int) -> int:
    return value - (1 << bits) if value >> (bits - 1) & 1 else value


def i_type(imm: int, rs1: int, funct3: int, rd: int, opcode: int) -> int:
    return ((imm & 0xFFF) << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode


def s_type(imm: int, rs2: int, rs1: int, funct3: int, opcode: int) -> int:
    imm &= 0xFFF
    return (imm >> 5 << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | ((imm & 31) << 7) | opcode


def r_type(funct7: int, rs2: int, rs1: int, funct3: int, rd: int, opcode: int) -> int:
    return (funct7 << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode


def b_type(offset: int, rs2: int, rs1: int, funct3: int) -> int:
    o = offset & 0x1FFF
    return ((o >> 12 & 1) << 31) | ((o >> 5 & 0x3F) << 25) | (rs2 << 20) | (rs1 << 15) \
        | (funct3 << 12) | ((o >> 1 & 0xF) << 8) | ((o >> 11 & 1) << 7) | 0x63


def j_type(offset: int, rd: int) -> int:
    o = offset & 0x1FFFFF
    return ((o >> 20 & 1) << 31) | ((o >> 1 & 0x3FF) << 21) | ((o >> 11 & 1) << 20) \
        | ((o >> 12 & 0xFF) << 12) | (rd << 7) | 0x6F


@dataclass(frozen=True)
class Parcel:
    """One decoded 16-bit parcel: its mnemonic, 32-bit word and HINT or Zcd status."""
    name: str
    word: int
    hint: bool = False
    zcd: bool = False


class Reserved(Exception):
    pass


def expand(h: int) -> Parcel:
    """Expand a 16-bit parcel (h & 3 != 3), or raise Reserved."""
    if not 0 <= h <= 0xFFFF or h & 3 == 3:
        raise ValueError("not a 16-bit parcel")
    if h == 0:
        raise Reserved("all-zero parcel")
    quadrant, funct3 = h & 3, field(h, 15, 13)
    rd, rs2 = field(h, 11, 7), field(h, 6, 2)
    rdp, rs1p, rs2p = field(h, 4, 2) + 8, field(h, 9, 7) + 8, field(h, 4, 2) + 8
    imm6 = signed((field(h, 12, 12) << 5) | rs2, 6)
    if quadrant == 0:
        uimm_w = scatter(h, 12, "5:3") | scatter(h, 6, "2|6")
        uimm_d = scatter(h, 12, "5:3") | scatter(h, 6, "7:6")
        if funct3 == 0:
            nzuimm = scatter(h, 12, "5:4|9:6|2|3")
            if nzuimm == 0:
                raise Reserved("C.ADDI4SPN nzuimm = 0")
            return Parcel("c.addi4spn", i_type(nzuimm, 2, 0, rdp, 0x13))
        if funct3 == 1:
            return Parcel("c.fld", i_type(uimm_d, rs1p, 3, rdp, 0x07), zcd=True)
        if funct3 == 2:
            return Parcel("c.lw", i_type(uimm_w, rs1p, 2, rdp, 0x03))
        if funct3 == 3:
            return Parcel("c.ld", i_type(uimm_d, rs1p, 3, rdp, 0x03))
        if funct3 == 5:
            return Parcel("c.fsd", s_type(uimm_d, rs2p, rs1p, 3, 0x27), zcd=True)
        if funct3 == 6:
            return Parcel("c.sw", s_type(uimm_w, rs2p, rs1p, 2, 0x23))
        if funct3 == 7:
            return Parcel("c.sd", s_type(uimm_d, rs2p, rs1p, 3, 0x23))
        raise Reserved("quadrant 0 funct3 = 100")
    if quadrant == 1:
        if funct3 == 0:
            hint = (rd == 0) != (imm6 == 0)  # C.NOP with an immediate, or C.ADDI by zero
            return Parcel("c.addi", i_type(imm6, rd, 0, rd, 0x13), hint=hint)
        if funct3 == 1:
            if rd == 0:
                raise Reserved("C.ADDIW rd = x0")
            return Parcel("c.addiw", i_type(imm6, rd, 0, rd, 0x1B))
        if funct3 == 2:
            return Parcel("c.li", i_type(imm6, 0, 0, rd, 0x13), hint=rd == 0)
        if funct3 == 3:
            if rd == 2:
                nzimm = signed(scatter(h, 12, "9") | scatter(h, 6, "4|6|8:7|5"), 10)
                if nzimm == 0:
                    raise Reserved("C.ADDI16SP nzimm = 0")
                return Parcel("c.addi16sp", i_type(nzimm, 2, 0, 2, 0x13))
            nzimm = signed(scatter(h, 12, "17") | scatter(h, 6, "16:12"), 18)
            if nzimm == 0:
                raise Reserved("C.LUI nzimm = 0")
            return Parcel("c.lui", ((nzimm & 0xFFFFF000) & 0xFFFFFFFF) | (rd << 7) | 0x37,
                          hint=rd == 0)
        if funct3 == 4:
            funct2 = field(h, 11, 10)
            shamt = (field(h, 12, 12) << 5) | rs2
            if funct2 == 0:
                return Parcel("c.srli", i_type(shamt, rs1p, 5, rs1p, 0x13), hint=shamt == 0)
            if funct2 == 1:
                return Parcel("c.srai", i_type(0x400 | shamt, rs1p, 5, rs1p, 0x13),
                              hint=shamt == 0)
            if funct2 == 2:
                return Parcel("c.andi", i_type(imm6, rs1p, 7, rs1p, 0x13))
            arith = {(0, 0): ("c.sub", 0x20, 0, 0x33), (0, 1): ("c.xor", 0, 4, 0x33),
                     (0, 2): ("c.or", 0, 6, 0x33), (0, 3): ("c.and", 0, 7, 0x33),
                     (1, 0): ("c.subw", 0x20, 0, 0x3B), (1, 1): ("c.addw", 0, 0, 0x3B)}
            key = (field(h, 12, 12), field(h, 6, 5))
            if key not in arith:
                raise Reserved("quadrant 1 funct6 = 100111 with funct2 = 10 or 11")
            name, funct7, f3, opcode = arith[key]
            return Parcel(name, r_type(funct7, rs2p, rs1p, f3, rs1p, opcode))
        if funct3 == 5:
            offset = signed(scatter(h, 12, "11|4|9:8|10|6|7|3:1|5"), 12)
            return Parcel("c.j", j_type(offset, 0))
        offset = signed(scatter(h, 12, "8|4:3") | scatter(h, 6, "7:6|2:1|5"), 9)
        # Q-Z5: upstream puts rs1' in the rs2 field.
        return Parcel("c.beqz" if funct3 == 6 else "c.bnez",
                      b_type(offset, rs1p, 0, funct3 - 6))
    shamt = (field(h, 12, 12) << 5) | rs2
    if funct3 == 0:
        return Parcel("c.slli", i_type(shamt, rd, 1, rd, 0x13), hint=rd == 0 or shamt == 0)
    if funct3 in (1, 3):
        uimm = scatter(h, 12, "5") | scatter(h, 6, "4:3|8:6")
        if rd == 0:
            raise Reserved("C.LDSP rd = x0" if funct3 == 3 else "C.FLDSP rd = f0")
        if funct3 == 1:
            return Parcel("c.fldsp", i_type(uimm, 2, 3, rd, 0x07), zcd=True)
        return Parcel("c.ldsp", i_type(uimm, 2, 3, rd, 0x03))
    if funct3 == 2:
        if rd == 0:
            raise Reserved("C.LWSP rd = x0")
        return Parcel("c.lwsp", i_type(scatter(h, 12, "5") | scatter(h, 6, "4:2|7:6"), 2, 2, rd, 0x03))
    if funct3 == 4:
        if field(h, 12, 12) == 0:
            if rs2 == 0:
                if rd == 0:
                    raise Reserved("C.JR rs1 = x0")
                return Parcel("c.jr", i_type(0, rd, 0, 0, 0x67))
            return Parcel("c.mv", r_type(0, rs2, 0, 0, rd, 0x33), hint=rd == 0)
        if rs2 == 0:
            if rd == 0:
                return Parcel("c.ebreak", EBREAK)
            return Parcel("c.jalr", i_type(0, rd, 0, 1, 0x67))
        return Parcel("c.add", r_type(0, rs2, rd, 0, rd, 0x33), hint=rd == 0)
    uimm_d = scatter(h, 12, "5:3|8:6")
    if funct3 == 5:
        return Parcel("c.fsdsp", s_type(uimm_d, rs2, 2, 3, 0x27), zcd=True)
    if funct3 == 6:
        return Parcel("c.swsp", s_type(scatter(h, 12, "5:2|7:6"), rs2, 2, 2, 0x23))
    return Parcel("c.sdsp", s_type(uimm_d, rs2, 2, 3, 0x23))


NOP_FOLDED = {"c.addi", "c.li", "c.lui", "c.mv", "c.add"}  # Q-Z1


def zca_word(h: int) -> int:
    """The 32-bit word a Zca key decodes `h` to; raises Reserved for every rejected parcel."""
    parcel = expand(h)
    if parcel.zcd:
        raise Reserved(f"{parcel.name} is Zcd, not Zca")
    return NOP if parcel.hint and parcel.name in NOP_FOLDED else parcel.word


def upstream_projection(h: int) -> int:
    """This model in uncompress_rv64_instruction's conventions (see the module docstring)."""
    if h & 3 == 3:
        return INVALID
    try:
        parcel = expand(h)
    except Reserved:
        return INVALID
    return parcel.word if parcel.zcd else zca_word(h)


def upstream_digest() -> str:
    lines = "".join(f"{upstream_projection(h):08x}\n" for h in range(1 << 16))
    return hashlib.sha256(lines.encode()).hexdigest()


@dataclass(frozen=True)
class Profile:
    """The key add-ons that decoding depends on; RV64I is always present."""
    zca: bool = False
    zicsr: bool = False
    a: bool = False
    m: bool = False
    zbc: bool = False
    xgf128: bool = False
    xkeccak: bool = False
    xbigint: bool = False


# Exact source words of the custom-0 port calls and inlines: Xkeccak's four words
# (`crates/binary-jolt-isa/src/keccak.rs:38-46`), and Xbigint's flavour index
# `8 (funct7 - 0x62) + funct3 < 10` with zero register fields
# (`crates/binary-jolt-xbigint/src/lib.rs:65-114`).
KECCAK_WORDS = frozenset(0xC200000B | i << 12 for i in range(4))
BIGINT_FLAVOURS = 10


def custom0_admitted(word: int, profile: Profile) -> bool:
    """custom-0 words by add-on (`crates/binary-jolt-isa/src/decode.rs:28-56`)."""
    funct3, funct7 = (word >> 12) & 7, word >> 25
    if funct7 == 0x60:
        return profile.xgf128 and funct3 <= 2
    if funct7 == 0x61:
        return profile.xkeccak and word in KECCAK_WORDS
    if 0x62 <= funct7 <= 0x65:
        index = 8 * (funct7 - 0x62) + funct3
        return profile.xbigint and word & 0x01FF8F80 == 0 and index < BIGINT_FLAVOURS
    return False


def system_kind(word: int, profile: Profile) -> str:
    """SYSTEM words (AT:865-871, AT:994-1010): exact encodings only, by profile."""
    funct3 = (word >> 12) & 7
    if word == ECALL:
        return "TRAP_ENTRY" if profile.zicsr else "hole"
    if word == EBREAK:
        return "EBREAK"
    if word == MRET and profile.zicsr:
        return "TRAP_RETURN"
    if funct3 not in (0, 4) and profile.zicsr and word >> 20 in CSRS:
        return "i32"
    raise DecodeError(f"rejected system word {word:#010x}")


def classify_word(word: int, profile: Profile) -> str:
    """The row kind of a 32-bit word on either grid, or DecodeError."""
    opcode, funct3, funct7 = word & 0x7F, (word >> 12) & 7, word >> 25
    if opcode == 0x73:
        return system_kind(word, profile)
    if word == JOLT_SUCCESS:
        return "SUCCESS"
    funct5, rs2 = funct7 >> 2, (word >> 20) & 31
    admitted = {
        0x37: True, 0x17: True, 0x6F: True,
        0x67: funct3 == 0,
        0x63: funct3 not in (2, 3),
        0x03: funct3 != 7,
        0x23: funct3 <= 3,
        0x13: funct3 not in (1, 5) or funct7 >> 1 in ((0,) if funct3 == 1 else (0, 0x10)),
        0x1B: funct3 == 0 or (funct3, funct7) in ((1, 0), (5, 0), (5, 0x20)),
        0x33: funct7 == 0 or (funct7 == 0x20 and funct3 in (0, 5)) or (funct7 == 1 and profile.m)
        or (funct7 == 5 and funct3 in (1, 2, 3) and profile.zbc),
        0x3B: (funct7 == 0 and funct3 in (0, 1, 5)) or (funct7 == 0x20 and funct3 in (0, 5))
        or (funct7 == 1 and profile.m and funct3 in (0, 4, 5, 6, 7)),
        0x0F: funct3 == 0,  # FENCE; FENCE.I has funct3 = 1
        0x2F: profile.a and funct3 in (2, 3) and (
            funct5 in AMO_FUNCT5 or funct5 == SC_FUNCT5 or (funct5 == LR_FUNCT5 and rs2 == 0)),
        0x0B: custom0_admitted(word, profile),
    }.get(opcode, False)
    if not admitted:
        raise DecodeError(f"rejected word {word:#010x}")
    return "i32"


def step_lane(pc_base: int, k: int) -> int:
    """j = t(k) = min(tz((B + k + 2) mod 2^63), 62) for j < 28, else HI (Z:322, Z:339-340)."""
    x = (pc_base // 2 + k + 2) % (1 << 63)
    t = 62 if x == 0 else min((x & -x).bit_length() - 1, 62)
    return t if t < HI else HI


def lane_mask(t: int) -> int:
    """M_t: bits 1..t+1 set (Z:323)."""
    return (1 << (t + 2)) - 2


def high_mask(pc_base: int, k_bytecode: int) -> int:
    """M_hi = M_{t(k*)} for the one row k* < K_bytecode with t(k*) >= 28, else 0 (Z:341-345)."""
    k_star = -(pc_base // 2 + 2) % (1 << 28)
    if k_star >= k_bytecode:
        return 0
    x = (pc_base // 2 + k_star + 2) % (1 << 63)
    return lane_mask(62 if x == 0 else min((x & -x).bit_length() - 1, 62))


def fall_through(pc: int, lane: int | None, m_hi: int) -> int:
    """FT = PC4 XOR Step2 M_{t(k)}, with the active lane's mask (Z:324)."""
    pc4 = (pc + 4) % (1 << 64)
    if lane is None:
        return pc4
    return pc4 ^ (m_hi if lane == HI else lane_mask(lane))


@dataclass(frozen=True)
class Row:
    """A text row: `kind` is "i32", "hole", "EBREAK", "SUCCESS", "TRAP_ENTRY" or
    "TRAP_RETURN"; `compressed` marks a row decoded from a 16-bit parcel; `lane` is
    the active step lane (0-27 or HI) or None when Step2 = 0."""
    index: int
    kind: str
    word: int = 0
    compressed: bool = False
    lane: int | None = None


@dataclass(frozen=True)
class Image:
    pc_base: int
    rows: tuple
    n_t: int
    e_src: int


def source_end(pc_base: int, rows: int, zca: bool) -> int:
    """E_src of Z:427-430: pc_base + 2 n_T with Zca, pc_base + 4 extent without; at most 2^64."""
    e_src = pc_base + (2 if zca else 4) * rows
    if e_src > 1 << 64:
        raise DecodeError("E_src above 2^64")
    return e_src


def _walk(start: int, data: bytes, profile: Profile):
    """Yield (address, length, kind, word, compressed) for every decoded instruction."""
    unit, p, end = (2 if profile.zca else 4), start, start + len(data)
    while p < end:
        h = int.from_bytes(data[p - start:p - start + unit], "little")
        if h == 0:
            p += unit
            continue
        if profile.zca and h & 3 != 3:
            try:
                word = zca_word(h)
            except Reserved as error:
                raise DecodeError(f"reserved parcel {h:#06x}: {error}", p) from None
            yield p, 2, classify_word(word, profile), word, True
            p += 2
            continue
        if h & 3 != 3:
            raise DecodeError("compressed parcel without Zca", p)
        if h & 0x1F == 0x1F:
            raise DecodeError("parcel of 48 bits or more", p)
        if p + 4 > end:
            raise DecodeError("truncated 32-bit instruction", p)
        word = int.from_bytes(data[p - start:p - start + 4], "little")
        yield p, 4, classify_word(word, profile), word, False
        p += 4


def decode_image(ranges, profile: Profile) -> Image:
    """Strict decode of merged text ranges [(start, bytes)] (Z §2-§3, Z §8, Z §9)."""
    unit = 2 if profile.zca else 4
    decoded, previous_end = [], None
    for start, data in sorted(ranges):
        if start < 0 or start % unit:
            raise DecodeError("misaligned range", start)
        if len(data) % unit:
            raise DecodeError("truncated halfword" if profile.zca else "truncated word",
                              start + len(data) - len(data) % unit)
        if previous_end is not None and start < previous_end:
            raise DecodeError("overlapping ranges", start)
        previous_end = start + len(data)
        decoded.extend(_walk(start, data, profile))
    if not decoded:
        raise DecodeError("no instruction")
    pc_base = decoded[0][0]
    n_t = (decoded[-1][0] + decoded[-1][1] - pc_base) // unit
    e_src = source_end(pc_base, n_t, profile.zca)
    if n_t > MAX_TEXT_ROWS:
        raise DecodeError("extent above K_bytecode")
    rows = {}
    for address, _, kind, word, compressed in decoded:
        k = (address - pc_base) // unit
        lane = step_lane(pc_base, k) if compressed and kind != "hole" else None
        rows[k] = Row(k, kind, word if kind != "hole" else 0, compressed, lane)
    table = tuple(rows.get(k, Row(k, "hole")) for k in range(n_t))
    return Image(pc_base, table, n_t, e_src)


@dataclass(frozen=True)
class Hull:
    first_word: int  # RAM word index of the first protected doubleword
    end_word: int  # exclusive; this is code_ram_end


def protection_hull(pc_base: int, e_src: int, lowest: int, k_ram: int | None = None,
                    k_start: int | None = None) -> Hull:
    """Z:432-444: rounded hull, RAM floor, containment and the system-page overlap."""
    if lowest % 8 or pc_base < lowest or e_src < pc_base:
        raise DecodeError("CodeOutsideRam")
    first, end = (pc_base - lowest) // 8, -(-(e_src - lowest) // 8)
    if k_ram is not None and end > k_ram:
        raise DecodeError("CodeOutsideRam")
    if k_start is not None and first < k_start and end > k_start - 8:
        raise DecodeError("text hull meets the system page")
    return Hull(first, end)


def expansion_pc(image: Image, m: int) -> int:
    """Z:290: expansion row m has PC = E + 2m + 1."""
    return image.e_src + 2 * m + 1


# binutils objdump pairs, cited in crates/jolt-riscv/src/uncompress.rs:623-628.
OBJDUMP = ((0x1141, 0xFF010113), (0x4501, 0x00000513), (0x8082, 0x00008067),
           (0x9002, 0x00100073), (0x852E, 0x00B00533), (0xE022, 0x00813023))
# Reserved parcels of upstream m-mode-trap-csr-semantics.md:533, plus the Zcd forms and Q1 funct2.
RESERVED = (0x6001, 0x0014, 0x6101, 0x2001, 0x4002, 0x6002, 0x8002, 0x8000,
            0x9C41, 0x9C61, 0x2000, 0xA000, 0x2002, 0xA002, 0x6081)


def example_image():
    """The two-section image of Z:466-481 at pc_base = RAM_START."""
    text_a = (0x00150513).to_bytes(4, "little") + (0x4501).to_bytes(2, "little") \
        + (0x00B50533).to_bytes(4, "little")
    text_b = (0x852E).to_bytes(2, "little") + (0x8082).to_bytes(2, "little")
    return [(RAM_START, text_a), (RAM_START + 0x20, text_b)]


def check_expansion() -> int:
    vectors = 0
    for h, word in OBJDUMP:
        assert zca_word(h) == word, hex(h)
        vectors += 1
    for h in RESERVED:
        try:
            zca_word(h)
        except Reserved:
            vectors += 1
        else:
            raise AssertionError(f"accepted reserved parcel {h:#06x}")
    assert zca_word(0x0001) == NOP and zca_word(0x0005) == NOP and zca_word(0x4081) == 0x00000093
    assert zca_word(0x6005) == NOP and zca_word(0x0006) == 0x00101013  # c.lui x0, c.slli x0 HINTs
    assert upstream_digest() == UPSTREAM_DIGEST
    return vectors + (1 << 16)


ZCA = Profile(zca=True, m=True)
ZCA_ZICSR = Profile(zca=True, zicsr=True, a=True, m=True)
RV64I = Profile()
ADDONS = Profile(zca=True, m=True, zbc=True, xgf128=True, xkeccak=True, xbigint=True)
CLMUL = 0x0AC59533  # clmul x10, x11, x12
# One word per add-on with the profile that admits it: CLMULR, FMUL128, KECCAK-F,
# Xbigint flavour 9 (funct7 0x63, funct3 1).
ADDON_WORDS = ((0x0AC5A533, Profile(zbc=True)), (0xC000000B, Profile(xgf128=True)),
               (0xC200000B, Profile(xkeccak=True)), (0xC600100B, Profile(xbigint=True)))


def _rejects(ranges, profile: Profile, reason: str) -> None:
    try:
        decode_image(ranges, profile)
    except DecodeError as error:
        assert error.reason.startswith(reason), (reason, error.reason)
    else:
        raise AssertionError(f"decoded an image that needs {reason}")


def check_image() -> int:
    vectors = 0
    image = decode_image(example_image(), ZCA)
    starts = {r.index: (r.kind, r.compressed, r.lane) for r in image.rows if r.kind != "hole"}
    assert starts == {0: ("i32", False, None), 2: ("i32", True, 2), 3: ("i32", False, None),
                      16: ("i32", True, 1), 17: ("i32", True, 0)}
    assert image.n_t == 18 and image.e_src == RAM_START + 0x24
    lowest = RAM_START - 0x400
    k0 = (RAM_START - lowest) // 8
    hull = protection_hull(image.pc_base, image.e_src, lowest, k_ram=k0 + 5, k_start=k0)
    assert (hull.first_word, hull.end_word) == (k0, k0 + 5)
    word_grid = protection_hull(image.pc_base, source_end(image.pc_base, image.n_t, False), lowest)
    assert word_grid.end_word == k0 + 9
    padded = decode_image([(RAM_START, bytes(8) + (0x0001).to_bytes(2, "little"))], ZCA)
    assert (padded.pc_base, padded.n_t, padded.e_src) == (RAM_START + 8, 1, RAM_START + 10)
    hull = protection_hull(padded.pc_base, padded.e_src, lowest)
    assert (hull.first_word, hull.end_word) == (k0 + 1, k0 + 2)
    vectors += 2
    nop4 = (0x00000013).to_bytes(4, "little")
    for name, ranges, profile, reason in [
        ("truncated 32-bit", [(RAM_START, b"\x13\x05\x15\x00\x13\x05")], ZCA,
         "truncated 32-bit instruction"),
        ("48-bit prefix", [(RAM_START, b"\x1f\x00\x00\x00\x00\x00")], ZCA, "parcel of 48 bits or more"),
        ("80-bit prefix", [(RAM_START, b"\x7f\x00" + bytes(8))], ZCA, "parcel of 48 bits or more"),
        ("reserved C.LUI", [(RAM_START, b"\x01\x60")], ZCA, "reserved parcel"),
        ("odd range", [(RAM_START, b"\x01\x00\x01")], ZCA, "truncated halfword"),
        ("MRET without Zicsr", [(RAM_START, MRET.to_bytes(4, "little"))], ZCA, "rejected system word"),
        ("only padding", [(RAM_START, bytes(8))], ZCA, "no instruction"),
        ("WFI", [(RAM_START, WFI.to_bytes(4, "little"))], ZCA_ZICSR, "rejected system word"),
        ("FENCE.I", [(RAM_START, FENCE_I.to_bytes(4, "little"))], ZCA_ZICSR, "rejected word"),
        ("WFI on RV64I", [(RAM_START, WFI.to_bytes(4, "little"))], RV64I, "rejected system word"),
        ("CSR read without Zicsr", [(RAM_START, (0x30002573).to_bytes(4, "little"))], ZCA,
         "rejected system word"),
        ("cycle counter", [(RAM_START, (0xC0002573).to_bytes(4, "little"))], ZCA_ZICSR,
         "rejected system word"),
        ("LR with rs2", [(RAM_START, (0x1025B52F).to_bytes(4, "little"))], ZCA_ZICSR, "rejected word"),
        ("AMO without A", [(RAM_START, (0x00B5B52F).to_bytes(4, "little"))], ZCA, "rejected word"),
        ("MUL without M", [(RAM_START, (0x02B50533).to_bytes(4, "little"))], RV64I, "rejected word"),
        ("CLMUL without Zbc", [(RAM_START, CLMUL.to_bytes(4, "little"))], ZCA_ZICSR, "rejected word"),
        ("Xbigint flavour 10", [(RAM_START, (0xC600200B).to_bytes(4, "little"))], ADDONS,
         "rejected word"),
        ("Xbigint with rd", [(RAM_START, (0xC400008B).to_bytes(4, "little"))], ADDONS, "rejected word"),
        ("Xgf128 funct3 3", [(RAM_START, (0xC000300B).to_bytes(4, "little"))], ADDONS, "rejected word"),
        ("Keccak word 4", [(RAM_START, (0xC200400B).to_bytes(4, "little"))], ADDONS, "rejected word"),
        ("custom-0 funct7 0x66", [(RAM_START, (0xCC00000B).to_bytes(4, "little"))], ADDONS,
         "rejected word"),
        ("C.NOP on RV64I", [(RAM_START, (0x0001).to_bytes(4, "little"))], RV64I,
         "compressed parcel without Zca"),
        ("halfword start on RV64I", [(RAM_START + 2, nop4)], RV64I, "misaligned range"),
        ("NOP ending past 2^64", [((1 << 64) - 2, nop4)], ZCA, "E_src above 2^64"),
        ("word NOP ending past 2^64", [((1 << 64) - 4, nop4 + nop4[:2] + bytes(2))], RV64I,
         "E_src above 2^64"),
    ]:
        _rejects(ranges, profile, reason)
        vectors += 1
    program = ECALL.to_bytes(4, "little") + MRET.to_bytes(4, "little") + (0x9002).to_bytes(2, "little")
    with_csr = decode_image([(RAM_START, program + bytes(4))], ZCA_ZICSR)
    assert [r.kind for r in with_csr.rows] == ["TRAP_ENTRY", "hole", "TRAP_RETURN", "hole", "EBREAK"]
    assert with_csr.rows[4].compressed and with_csr.rows[4].lane == 1
    without = decode_image([(RAM_START, ECALL.to_bytes(4, "little") + (0x4501).to_bytes(2, "little"))], ZCA)
    assert [r.kind for r in without.rows] == ["hole", "hole", "i32"] and without.n_t == 3
    word_grid = decode_image([(RAM_START, ECALL.to_bytes(4, "little") + nop4
                               + JOLT_SUCCESS.to_bytes(4, "little"))], RV64I)
    assert [r.kind for r in word_grid.rows] == ["hole", "i32", "SUCCESS"]
    assert word_grid.e_src == RAM_START + 12 and all(r.lane is None for r in word_grid.rows)
    alone = decode_image([(RAM_START, ECALL.to_bytes(4, "little"))], RV64I)
    assert [r.kind for r in alone.rows] == ["hole"] and alone.e_src == RAM_START + 4
    mixed = decode_image([(RAM_START, (0x45014501).to_bytes(4, "little") + b"\x13\x05\x15\x00")], ZCA)
    assert [(r.kind, r.lane) for r in mixed.rows] == [("i32", 1), ("i32", 0), ("i32", None),
                                                      ("hole", None)]
    vectors += 5
    for pc_base, lanes in [(RAM_START, [1, 0]), (RAM_START + (1 << 29) - 4, [HI, 0]),
                           ((1 << 64) - 4, [HI, 0])]:
        nops = decode_image([(pc_base, (0x00010001).to_bytes(4, "little"))], ZCA)
        assert [r.lane for r in nops.rows] == lanes and nops.e_src == pc_base + 4
        vectors += 1
    for word, profile in ADDON_WORDS:
        assert [r.kind for r in decode_image([(RAM_START, word.to_bytes(4, "little"))], profile).rows] == ["i32"]
        _rejects([(RAM_START, word.to_bytes(4, "little"))], replace(profile, zbc=False, xgf128=False,
                 xkeccak=False, xbigint=False), "rejected word")
        vectors += 2
    clmul = decode_image([(RAM_START, b"\x01\x00" + CLMUL.to_bytes(4, "little"))], replace(ZCA, zbc=True))
    assert [(r.kind, r.word, r.compressed) for r in clmul.rows] == [("i32", NOP, True), ("i32", CLMUL, False),
                                                                     ("hole", 0, False)]
    vectors += 1
    boundary = decode_image([((1 << 64) - 4, nop4)], ZCA)
    assert boundary.e_src == 1 << 64 and boundary.rows[0].lane is None
    vectors += 1
    rng = random.Random(704)
    for _ in range(400):
        pc_base = rng.choice((rng.randrange(0, 1 << 64, 2), RAM_START + 2 * rng.randrange(1 << 20),
                              (1 << 64) - 2 * rng.randrange(1, 64),
                              (1 << 29) * rng.randrange(1, 1 << 30) - 2 * rng.randrange(1, 8)))
        k_bytecode = rng.choice((1, 64, 1 << rng.randrange(28) + 1))
        m_hi = high_mask(pc_base, k_bytecode)
        if pc_base + 2 * k_bytecode > 1 << 64:
            continue
        for k in {min(j, k_bytecode - 1) for j in (0, 1, 2, rng.randrange(k_bytecode), k_bytecode - 1)}:
            pc = (pc_base + 2 * k) % (1 << 64)
            lane = step_lane(pc_base, k)
            assert fall_through(pc, lane, m_hi) == (pc + 2) % (1 << 64)
            assert fall_through(pc, None, m_hi) == (pc + 4) % (1 << 64)
            vectors += 1
    try:
        protection_hull(RAM_START - 0x40, RAM_START + 8, RAM_START - 0x400, k_start=0x80)
    except DecodeError:
        vectors += 1
    else:
        raise AssertionError("hull overlapping the page admitted")
    assert expansion_pc(image, 0) % 2 == 1 and expansion_pc(image, 3) == image.e_src + 7
    return vectors


def check() -> int:
    total = check_expansion() + check_image()
    print(f"binary_jolt_zca_decode: {total} vectors agree")
    return total


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="run every vector")
    args = parser.parse_args(argv)
    if args.check:
        check()
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
