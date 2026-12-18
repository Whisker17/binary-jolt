#!/usr/bin/env python3
"""Semantic model of the `Rmw` and `Trap` classes over the system page.

Implements the atomics and system-instruction design that `docs/book/src/future/isa.md`
summarizes (cited as AT, by section and line number of the unpublished design note):

- AT §1 (AT:431-449): the codes of the AMO, `LR`, `SC` and CSR groups;
- AT §2 (AT:450-561): the system page, its initial values, the 64-byte reservation
  and layout admission of every binary-jolt key (AT:480-509): a decoded layout must
  equal the canonical rebuild from its I/O size, and keys with A or Zicsr also need
  `k_start <= K`; guest access to the page (AT:539) and the reservation word
  (AT:547-560);
- AT §3 (AT:562-715): the `Rmw` record (`Old`, `Resv`, `Src`, `Chain`), the AMO,
  `LR` and `SC` semantics with the lane embedding, and the 180-class catalogue in the
  order of C §1 "Class IDs" (code, then shape `D`, `W0`, `W4`, then outcome). `8A`
  is the zero-addend relative read of the certified base digits
  (`binary_jolt_bitwise_check.relative_read`), shared by the `LR` reservation and
  the `SC` difference;
- AT §4 (AT:716-764): Zicsr on the six CSRs;
- AT §5 (AT:765-993): `ECALL` and `MRET` as the two `Trap` classes, and the layout
  premise of AT:814-833;
- AT §8 (AT:1028-1045): the RAM domain `[L, L + 8K)` and the rejections that have
  no witness: misaligned and out-of-domain addresses, `LR`/`SC` below `RAM_START`
  and a changing guest write to the page.

Two machines run each instruction. The reference machine is RISC-V with upstream's
abstractions (two reservation registers, the architectural `mstatus`, WARL CSR writes
from `specs/m-mode-trap-csr-semantics.md` in a16z/jolt). The spec machine stores
everything in RAM words and page words and applies only the spec's record forms: the deltas computed
from `Chain`, the `pi_sys` outputs and the class results. After every step the page
must equal the abstraction of the reference state, ordinary memory on both sides of
the page must agree, and every record must satisfy its class's `BitwiseCheck`
equations (from `binary_jolt_bitwise_check`) with exactly one outcome class. Guest
accesses to the page run on the spec machine alone, because AT limits upstream
equivalence to executions that avoid it. So do chunks proved alone from an incoming
page that no legal run reaches (AT:114-128): there the four reserved `CSRRC mtvec`
classes are selected, and fixed vectors give their increments and results.

Spec questions
--------------
Q-A1. AT:559-560 lists the writers that leave the reservation word unchanged
      (ordinary stores, `ECALL`, `MRET`) but not AMOs. AMO classes have no `pi_sys`
      port (AT:564-621), so the model leaves the reservation unchanged on an AMO;
      the spec should state the upstream rule.

Run `python3 scripts/binary_jolt_rmw_trap.py --check`.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import itertools
from pathlib import Path
import random
import sys

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import binary_jolt_bitwise_check as BW  # noqa: E402
import binary_jolt_tiled_weights as TW  # noqa: E402

WORD = (1 << 64) - 1
RAM_START = 1 << 31
AMO_FUNCT5 = {"ADD": 0x00, "SWAP": 0x01, "XOR": 0x04, "OR": 0x08, "AND": 0x0C,
              "MIN": 0x10, "MAX": 0x14, "MINU": 0x18, "MAXU": 0x1C}
CSR_NUMBERS = {"mstatus": 0x300, "mtvec": 0x305, "mscratch": 0x340,
               "mepc": 0x341, "mcause": 0x342, "mtval": 0x343}
CSR_FUNCT3 = {"RW": 1, "RS": 2, "RC": 3}
AMO_OPS = sorted(AMO_FUNCT5, key=AMO_FUNCT5.get)
CSRS = sorted(CSR_NUMBERS, key=CSR_NUMBERS.get)
CSR_OPS = sorted(CSR_FUNCT3, key=CSR_FUNCT3.get)
OUTCOME_OPS = ("MIN", "MAX", "MINU", "MAXU")
# AT:455-466
PAGE = {"mtvec": 0, "mepc": 1, "mstatus": 2, "mcause": 3, "mtval": 4, "mscratch": 5,
        "resv": 6, "reserved": 7}
SHAPES = {32: ("W0", "W4"), 64: ("D",)}
SHAPE_RANK = {"D": 0, "W0": 1, "W4": 2, None: 0}
MSTATUS_FIXED = 0x1800  # MPP = M (AT:460, AT:759)
BLOCK0_USED = range(0, 16)  # M 0-12, Zbc 13-15 (crates/binary-jolt-arith/src/bytecode/mode.rs:41-50)
SYSTEM_PAGE_BYTES = 64


def sext(value: int, width: int) -> int:
    value &= (1 << width) - 1
    return (value - (1 << width) if value >> (width - 1) else value) & WORD


def code(group: str, op=None, width=None, discard=False, csr=None, imm=False) -> int:
    """AT:442-447."""
    w, d = int(width == 64), int(discard)
    if group == "AMO":
        return 16 + 4 * AMO_OPS.index(op) + 2 * w + d
    if group == "LR":
        return 52 + 2 * w + d
    if group == "SC":
        return 56 + 2 * w + d
    if group == "CSR":
        return 60 + 24 * CSR_OPS.index(op) + 4 * CSRS.index(csr) + 2 * int(imm) + d
    raise ValueError(group)


@dataclass(frozen=True)
class RmwClass:
    id: int
    group: str
    op: str | None
    width: int | None
    shape: str | None
    discard: bool
    outcome: int | None
    csr: str | None = None
    imm: bool = False

    @property
    def code(self) -> int:
        return code(self.group, self.op, self.width, self.discard, self.csr, self.imm)

    @property
    def offset(self) -> int:
        return 4 if self.shape == "W4" else 0

    @property
    def addon(self) -> str:
        return "zicsr" if self.group == "CSR" else "a"

    @property
    def rw_port(self) -> bool:
        return self.group in ("LR", "SC")

    @property
    def sys_word(self) -> int | None:
        """Page word of pi_sys (AT:655, AT:663, AT:718-720)."""
        if self.group in ("LR", "SC"):
            return PAGE["resv"]
        return PAGE[self.csr] if self.group == "CSR" else None

    @property
    def chain_kind(self) -> str | None:
        if self.group == "AMO":
            return {"AND": "AND", "OR": "AND", "ADD": "CARRY"}.get(
                self.op, "BORROW" if self.op in OUTCOME_OPS else None)
        if self.group == "SC":
            return "PREFIX_OR"
        if self.group == "CSR" and self.op in ("RS", "RC"):
            return "AND"
        return None

    @property
    def scalar(self):
        """(z_c, form, t_c) of AT §3.2, §3.4 and §4."""
        if self.group == "AMO" and self.op in OUTCOME_OPS:
            take_t = {"MIN": 0, "MAX": 1, "MINU": 0, "MAXU": 1}[self.op]
            form = "lt_u" if self.op.endswith("U") else "lt_s"
            return (self.width - 1, form, take_t ^ self.outcome)
        if self.group == "SC":
            return (63, "ch", self.outcome)
        if self.group == "CSR" and self.csr == "mtvec":
            return (1, {"RW": "v_rw", "RS": "v_rs", "RC": "v_rc"}[self.op], self.outcome)
        return None

    def bitwise(self) -> BW.BitwiseClass:
        """The `BitwiseCheck` fields; an absent chain has kind None and length 0 (C:786)."""
        width = self.width or 64
        chain_len = 0 if self.chain_kind is None else width if self.group == "AMO" else 64
        sc_shape = ("D" if width == 64 else "W") if self.group == "SC" else None
        return BW.BitwiseClass(f"rmw{self.id}", self.chain_kind, width, self.offset,
                               chain_len, sc_shape, self.scalar)


def catalogue() -> list[RmwClass]:
    """The `Rmw` catalogue: code, then shape, then outcome (C:290-301)."""
    raw = []
    for group in ("AMO", "LR", "SC"):
        for op in (AMO_OPS if group == "AMO" else [None]):
            for width, discard in itertools.product((32, 64), (False, True)):
                outcomes = (0, 1) if op in OUTCOME_OPS or group == "SC" else (None,)
                for shape, outcome in itertools.product(SHAPES[width], outcomes):
                    raw.append(RmwClass(0, group, op, width, shape, discard, outcome))
    for op, csr, imm, discard in itertools.product(CSR_OPS, CSRS, (False, True), (False, True)):
        for outcome in ((0, 1) if csr == "mtvec" else (None,)):
            raw.append(RmwClass(0, "CSR", op, None, None, discard, outcome, csr, imm))
    raw.sort(key=lambda c: (c.code, SHAPE_RANK[c.shape], c.outcome or 0))
    return [replace(c, id=i) for i, c in enumerate(raw)]


CATALOGUE = catalogue()
BY_KEY = {(c.group, c.op, c.width, c.shape, c.discard, c.outcome, c.csr, c.imm): c
          for c in CATALOGUE}
TRAP_CATALOGUE = ("ECALL", "MRET")  # IDs 0 and 1 (AT:706)


class LayoutError(ValueError):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class NoWitness(ValueError):
    """An Rmw instruction that no class record can prove (AT:1028-1045)."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class Layout:
    """L, io_end, K and k_start (AT:473-509); RAM word k sits at byte L + 8k."""
    base: int
    io_end: int
    log_k: int
    zca: bool = True

    @property
    def k_start(self) -> int:
        return (RAM_START - self.base) // 8

    def page(self, word: int) -> int:
        return self.k_start - 8 + word

    def on_page(self, k: int) -> bool:
        return self.k_start - 8 <= k < self.k_start


def layout_from_io(io_bytes: int, log_k: int, zca: bool = True) -> Layout:
    """The canonical constructor on the summed I/O sizes with the 64-byte reservation (AT:480-494).

    Like `try_new` (common/src/jolt_device.rs:516-542) it pads the I/O region plus the
    reservation to 8 times a power of two below `RAM_START` and rejects `L = 0`.
    """
    if io_bytes < 0 or io_bytes % 8 or not 0 <= log_k <= 64:
        raise LayoutError("sizes")
    words = (io_bytes + SYSTEM_PAGE_BYTES) // 8
    padded = 8 * (1 if words <= 1 else 1 << (words - 1).bit_length())
    if padded >= RAM_START:
        raise LayoutError("io-region-too-large")
    base = RAM_START - padded
    return Layout(base, base + io_bytes, log_k, zca)


def admit_layout(layout: Layout, page_rules: bool) -> None:
    """A decoded layout must equal the canonical rebuild from its I/O size, and on keys with
    A or Zicsr its page must lie in the RAM domain, `k_start <= K` (AT:487-509)."""
    try:
        canonical = layout_from_io(layout.io_end - layout.base, layout.log_k, layout.zca)
    except LayoutError:
        raise LayoutError("not-canonical") from None
    if canonical != layout:
        raise LayoutError("not-canonical")
    if page_rules and layout.k_start > 1 << layout.log_k:
        raise LayoutError("k-start-above-K")


class Reference:
    """RISC-V machine with upstream's reservation registers v32, v33 and true mstatus."""

    def __init__(self, layout: Layout):
        self.layout, self.regs, self.mem, self.pc = layout, [0] * 32, {}, RAM_START
        self.v32 = self.v33 = None
        self.csr = {name: 0 for name in CSRS}
        self.csr["mstatus"] = MSTATUS_FIXED

    def load(self, address: int, width: int) -> int:
        word = self.mem.get((address - self.layout.base) // 8, 0)
        return (word >> (8 * ((address - self.layout.base) % 8))) & ((1 << width) - 1)

    def store(self, address: int, width: int, value: int) -> None:
        k, shift = (address - self.layout.base) // 8, 8 * ((address - self.layout.base) % 8)
        lane = ((1 << width) - 1) << shift
        self.mem[k] = (self.mem.get(k, 0) & ~lane) | ((value << shift) & lane)

    def write_rd(self, rd: int, value: int) -> None:
        if rd:
            self.regs[rd] = value & WORD

    def legalize(self, csr: str, old: int, x: int) -> int:
        """WARL writes (upstream m-mode-trap-csr-semantics.md:57-58; AT:736 for mepc)."""
        if csr == "mstatus":
            return (x & 0x88) | MSTATUS_FIXED
        if csr == "mepc":
            return x & ~(1 if self.layout.zca else 3) & WORD
        if csr == "mtvec" and x & 3 >= 2:
            return (x & ~3) | (old & 3)
        return x

    def step(self, ins) -> None:
        kind = ins[0]
        if kind == "AMO":
            _, op, width, rd, rs1, rs2 = ins
            a, src = self.regs[rs1], self.regs[rs2] & ((1 << width) - 1)
            old = self.load(a, width)
            signed = lambda x: x - (1 << width) if x >> (width - 1) else x  # noqa: E731
            new = {"ADD": old + src, "SWAP": src, "XOR": old ^ src, "OR": old | src,
                   "AND": old & src, "MIN": min(old, src, key=signed),
                   "MAX": max(old, src, key=signed), "MINU": min(old, src),
                   "MAXU": max(old, src)}[op]
            self.store(a, width, new)
            self.write_rd(rd, sext(old, width))
        elif kind == "LR":
            _, width, rd, rs1 = ins
            a = self.regs[rs1]
            self.write_rd(rd, sext(self.load(a, width), width))
            self.v32, self.v33 = a, (a if width == 64 else None)
        elif kind == "SC":
            _, width, rd, rs1, rs2 = ins
            a = self.regs[rs1]
            ok = (self.v32 if width == 32 else self.v33) == a
            if ok:
                self.store(a, width, self.regs[rs2])
            self.write_rd(rd, 0 if ok else 1)
            self.v32 = self.v33 = None
        elif kind == "CSR":
            _, op, csr, rd, (src_kind, src_value) = ins
            old = self.csr[csr]
            src = self.regs[src_value] if src_kind == "reg" else src_value
            writes = op == "RW" or src_value != 0
            self.write_rd(rd, old)
            if writes:
                x = {"RW": src, "RS": old | src, "RC": old & ~src & WORD}[op]
                self.csr[csr] = self.legalize(csr, old, x)
        elif kind == "ECALL":
            status = self.csr["mstatus"]
            self.csr.update(mepc=self.pc, mcause=11, mtval=0,
                            mstatus=MSTATUS_FIXED | ((status & 0x8) << 4))
            self.pc = self.csr["mtvec"] & ~3 & WORD
            return
        elif kind == "MRET":
            status = self.csr["mstatus"]
            self.csr["mstatus"] = MSTATUS_FIXED | 0x80 | ((status >> 4) & 0x8)
            self.pc = self.csr["mepc"]
            return
        self.pc = (self.pc + 4) & WORD

    def abstraction(self) -> dict[int, int]:
        """The page words that AT:450-561 assign to this state."""
        page = {PAGE[name]: value for name, value in self.csr.items()}
        page[PAGE["mstatus"]] ^= MSTATUS_FIXED
        if self.v33 is not None:
            assert self.v33 == self.v32
            page[PAGE["resv"]] = (self.v33 - self.layout.base) | 1
        elif self.v32 is not None:
            page[PAGE["resv"]] = self.v32 - self.layout.base
        else:
            page[PAGE["resv"]] = 0
        page[PAGE["reserved"]] = 0
        return page


def rmw_effect(cls: RmwClass, old: int, resv: int, src: int, base: int, chain: int, zca: bool):
    """(guest increment, pi_sys increment, result) from the record (AT §3, AT §4)."""
    if cls.group == "CSR":
        v = {"RW": src, "RS": old ^ src ^ chain, "RC": old ^ chain}[cls.op]
        if cls.csr == "mepc":
            new = v & ~(1 if zca else 3) & WORD
        elif cls.csr == "mstatus":
            new = v & 0x88
        elif cls.csr == "mtvec" and cls.outcome == 1:
            new = (v & ~3 & WORD) | (old & 1)
        else:
            new = v
        result = old ^ (MSTATUS_FIXED if cls.csr == "mstatus" else 0)
        return 0, old ^ new, 0 if cls.discard else result
    w, o = cls.width, cls.offset
    lane_mask = (1 << w) - 1
    lane, s = (old >> (8 * o)) & lane_mask, src & lane_mask
    value = 0 if cls.discard else sext(lane, w)

    def embed(delta: int) -> int:
        """Delta_{8o+z} = (Delta_lane)_z for z < w, zero elsewhere (AT:612-617)."""
        return (delta & lane_mask) << (8 * o)

    if cls.group == "LR":
        out = BW.relative_read(base) ^ o ^ int(w == 64)
        return 0, resv ^ out, value
    if cls.group == "SC":
        delta = (lane ^ s) if cls.outcome == 0 else 0
        result = 0 if cls.discard else cls.outcome
        return embed(delta), resv, result
    delta = {"SWAP": lane ^ s, "XOR": s, "AND": lane ^ chain, "OR": s ^ chain,
             "ADD": s ^ (chain << 1)}.get(cls.op)
    if delta is None:  # MIN, MAX, MINU, MAXU
        delta = (lane ^ s) if cls.outcome == 0 else 0
    return embed(delta), 0, value


def equations_hold(cls: RmwClass, record: BW.Record) -> bool:
    """The class's chain and scalar equations on its record (C:712-729)."""
    bitwise = cls.bitwise()
    view = BW.views(bitwise, record, 64)
    if bitwise.kind and BW.template_residuals(bitwise.kind, view["u"], view["v"], view["ch"],
                                              bitwise.chain_len):
        return False
    if bitwise.scalar:
        z_c, form, t = bitwise.scalar
        bits = {name: view[name] >> z_c & 1 for name in ("old", "src", "ch")}
        return BW.scalar_value(form, bits) == t
    return True


class SpecMachine:
    """RAM words, page words and registers, updated only through class records."""

    def __init__(self, layout: Layout):
        self.layout, self.regs, self.ram, self.pc = layout, [0] * 32, {}, RAM_START
        self.used = set()

    def page(self, word: int) -> int:
        return self.ram.get(self.layout.page(word), 0)

    def write_rd(self, rd: int, value: int) -> None:
        if rd:
            self.regs[rd] = value & WORD

    def lower(self, ins):
        """The class key, native word index and record words of an Rmw instruction."""
        kind, layout = ins[0], self.layout
        if kind == "CSR":
            _, op, csr, rd, (src_kind, src_value) = ins
            src = self.regs[src_value] if src_kind == "reg" else src_value
            native = layout.page(PAGE[csr])
            key = ("CSR", op, None, None, rd == 0, csr, src_kind == "imm")
            return key, native, src, 0, 0
        width = ins[1] if kind != "AMO" else ins[2]
        rs1 = ins[4] if kind == "AMO" else ins[3]
        relative = self.regs[rs1] - layout.base
        base, offset = relative // 8, relative % 8
        if relative < 0 or base >= 1 << layout.log_k:
            raise NoWitness("outside-ram-domain")
        shape = {(64, 0): "D", (32, 0): "W0", (32, 4): "W4"}.get((width, offset))
        if shape is None:
            raise NoWitness("misaligned")
        if kind in ("LR", "SC") and base < layout.k_start:
            raise NoWitness("lr-sc-lower-bound")
        op = ins[1] if kind == "AMO" else None
        rd = ins[3] if kind == "AMO" else ins[2]
        src = self.regs[ins[5] if kind == "AMO" else ins[4]] if kind != "LR" else 0
        key = (kind, op, width, shape, rd == 0, None, False)
        return key, base, src, self.page(PAGE["resv"]) if kind != "AMO" else 0, base

    def step_rmw(self, ins) -> RmwClass:
        (group, op, width, shape, discard, csr, imm), native, src, resv, base = self.lower(ins)
        old = self.ram.get(native, 0)
        candidates = []
        for outcome in (None, 0, 1):
            cls = BY_KEY.get((group, op, width, shape, discard, outcome, csr, imm))
            if cls is None:
                continue
            record = BW.honest_chain(cls.bitwise(), BW.Record(cls.id, old, src, 0, resv, base))
            if equations_hold(cls, record):
                candidates.append((cls, record))
        if len(candidates) != 1:
            raise AssertionError(f"{ins}: {len(candidates)} classes satisfy the equations")
        cls, record = candidates[0]
        guest, system, result = rmw_effect(cls, old, resv, src, base, record.chain,
                                           self.layout.zca)
        if guest and self.layout.on_page(native):
            raise NoWitness("protected-page")
        if guest:
            self.ram[native] = old ^ guest
        if cls.sys_word is not None:
            k = self.layout.page(cls.sys_word)
            self.ram[k] = self.ram.get(k, 0) ^ system
        self.write_rd(ins[3] if ins[0] in ("AMO", "CSR") else ins[2], result)
        self.pc = (self.pc + 4) & WORD
        self.used.add(("Rmw", cls.id))
        return cls

    def step_trap(self, kind: str) -> None:
        """AT:895-912: four lanes at page words 1-4, then the masked native read."""
        lanes = [self.page(1 + i) for i in range(4)]
        if kind == "ECALL":
            out = [self.pc, ((lanes[1] >> 3) & 1) << 7, 11, 0]
            next_pc = self.page(PAGE["mtvec"]) & ~3 & WORD
        else:
            out = [lanes[0], 0x80 | (((lanes[1] >> 7) & 1) << 3), lanes[2], lanes[3]]
            next_pc = self.page(PAGE["mepc"]) & ~(1 if self.layout.zca else 3) & WORD
        for i in range(4):
            k = self.layout.page(1 + i)
            self.ram[k] = self.ram.get(k, 0) ^ lanes[i] ^ out[i]
        self.pc = next_pc
        self.used.add(("Trap", TRAP_CATALOGUE.index(kind)))

    def step(self, ins) -> None:
        if ins[0] in ("ECALL", "MRET"):
            self.step_trap(ins[0])
        else:
            self.step_rmw(ins)


def agree(ref: Reference, spec: SpecMachine) -> bool:
    page = {w: spec.page(w) for w in range(8)}

    def ordinary(memory):
        return {k: v for k, v in memory.items() if v and not spec.layout.on_page(k)}

    return (page == ref.abstraction() and ref.regs == spec.regs and ref.pc == spec.pc
            and ordinary(ref.mem) == ordinary(spec.ram))


def run(layout: Layout, program, setup=None) -> SpecMachine:
    ref, spec = Reference(layout), SpecMachine(layout)
    for machine in (ref, spec):
        for reg, value in (setup or {}).items():
            machine.regs[reg] = value & WORD
    for ins in program:
        ref.step(ins)
        spec.step(ins)
        if not agree(ref, spec):
            raise AssertionError(f"machines diverge after {ins}")
    return spec


CORNERS = (0, 1, 2, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 1 << 63, WORD,
           0x0123456789ABCDEF, 0xFEDCBA9876543210, 0x80000000FFFFFFFF)
LAYOUT = layout_from_io(64, 12)


def guest_address(layout: Layout, word: int, offset: int = 0) -> int:
    return layout.base + 8 * (layout.k_start + word) + offset


def check_catalogue() -> int:
    """IDs, ranges and properties against AT §3.5 (AT:693-715) and codes against AT:442-447."""
    groups = {}
    for cls in CATALOGUE:
        groups.setdefault(cls.group, []).append(cls.id)
    assert {g: (min(i), max(i), len(i)) for g, i in groups.items()} == {
        "AMO": (0, 77, 78), "LR": (78, 83, 6), "SC": (84, 95, 12), "CSR": (96, 179, 84)}
    assert len(CATALOGUE) == TW.RMW.size == 180 and len(TRAP_CATALOGUE) == TW.TRAP.size
    assert AMO_OPS == ["ADD", "SWAP", "XOR", "OR", "AND", "MIN", "MAX", "MINU", "MAXU"]
    assert CSRS == ["mstatus", "mtvec", "mscratch", "mepc", "mcause", "mtval"]
    codes = {g: sorted({c.code for c in CATALOGUE if c.group == g}) for g in groups}
    assert {g: (v[0], v[-1], len(v)) for g, v in codes.items()} == {
        "AMO": (16, 51, 36), "LR": (52, 55, 4), "SC": (56, 59, 4), "CSR": (60, 131, 72)}
    all_codes = sorted({c.code for c in CATALOGUE})
    assert all_codes == list(range(16, 132))
    assert not set(all_codes) & set(BLOCK0_USED) and max(all_codes) < 256
    by_code = {}
    for cls in CATALOGUE:
        identity = (cls.group, cls.op, cls.width, cls.discard, cls.csr, cls.imm)
        assert by_code.setdefault(cls.code, identity) == identity, cls
        assert TW.RMW.addon(cls.id) == cls.addon
    assert {c.id for c in CATALOGUE if c.rw_port} == set(range(78, 96))
    equation = {c.id for c in CATALOGUE if c.bitwise().kind or c.bitwise().scalar}
    assert equation == {c.id for c in CATALOGUE if
                        (c.group == "AMO" and c.op not in ("SWAP", "XOR")) or c.group == "SC"
                        or (c.group == "CSR" and (c.op != "RW" or c.csr == "mtvec"))}
    first = {(c.group, c.op, c.width, c.shape, c.outcome, c.discard): c.id for c in CATALOGUE[:8]}
    assert first == {("AMO", "ADD", 32, "W0", None, False): 0,
                     ("AMO", "ADD", 32, "W4", None, False): 1,
                     ("AMO", "ADD", 32, "W0", None, True): 2,
                     ("AMO", "ADD", 32, "W4", None, True): 3,
                     ("AMO", "ADD", 64, "D", None, False): 4,
                     ("AMO", "ADD", 64, "D", None, True): 5,
                     ("AMO", "SWAP", 32, "W0", None, False): 6,
                     ("AMO", "SWAP", 32, "W4", None, False): 7}
    minu = [c for c in CATALOGUE if c.op == "MIN" and c.width == 32 and not c.discard]
    assert [(c.shape, c.outcome) for c in minu] == [("W0", 0), ("W0", 1), ("W4", 0), ("W4", 1)]
    return len(CATALOGUE) + len(TRAP_CATALOGUE)


def check_layout_premise() -> int:
    """AT:814-833 on every canonical layout; the canonical-rebuild and page-domain rules of AT:480-509."""
    vectors = 0
    for p in range(3, 28):
        s_io = 8 << p
        layout = layout_from_io(s_io - SYSTEM_PAGE_BYTES, log_k=max(p + 1, 4))
        admit_layout(layout, page_rules=True)
        base = layout.base
        assert base == RAM_START - s_io and 1 << 30 <= base <= RAM_START - 64
        for limit in (2048, 4096):
            u0 = ((-limit - base) % (1 << 64)) >> 32
            assert u0 == 0xFFFFFFFF and (u0 + 1) % (1 << 32) == 0
        for w in (0, 1):
            imm = 8 * (layout.k_start - 8 + w)
            assert imm == s_io - 64 + 8 * w and 0 <= imm < 1 << 30 and imm >> 32 == 0
        vectors += 1
    assert layout_from_io(120, 12).base == RAM_START - 256  # 15 + 8 words pad to 32
    small_domain = layout_from_io(64, 3)
    admit_layout(small_domain, page_rules=False)
    eight_byte_gap = Layout(RAM_START - 128, RAM_START - 8, 12)  # try_new's 8-byte reserve
    rejected = [
        (lambda: admit_layout(eight_byte_gap, True), "not-canonical"),
        (lambda: admit_layout(eight_byte_gap, False), "not-canonical"),
        (lambda: admit_layout(Layout(0, RAM_START - 64, 28), True), "not-canonical"),
        (lambda: admit_layout(Layout(RAM_START - 256, RAM_START - 248, 12), True), "not-canonical"),
        (lambda: layout_from_io((1 << 31) - 64, 31), "io-region-too-large"),
        (lambda: admit_layout(small_domain, True), "k-start-above-K"),
        (lambda: layout_from_io(12, 12), "sizes"),
    ]
    for attempt, reason in rejected:
        try:
            attempt()
        except LayoutError as error:
            assert error.reason == reason, (reason, error.reason)
            vectors += 1
        else:
            raise AssertionError(f"admitted a layout that needs {reason}")
    return vectors


def check_amo() -> int:
    """Every AMO class on every corner pair of old word and source, both destinations."""
    vectors = 0
    for op, width, rd in itertools.product(AMO_OPS, (32, 64), (0, 7, 1, 2)):
        for offset in ((0, 4) if width == 32 else (0,)):
            for old, src in itertools.product(CORNERS, repeat=2):
                ref, spec = Reference(LAYOUT), SpecMachine(LAYOUT)
                for machine in (ref, spec):
                    machine.regs[1], machine.regs[2] = guest_address(LAYOUT, 3, offset), src
                ref.mem[LAYOUT.k_start + 3] = spec.ram[LAYOUT.k_start + 3] = old
                ins = ("AMO", op, width, rd, 1, 2)
                ref.step(ins)
                spec.step(ins)
                assert agree(ref, spec), (op, width, offset, rd, old, src)
                vectors += 1
                USED.update(spec.used)
    return vectors


def check_reservations() -> int:
    """Every LR/SC/AMO sequence of length 3 over two words and both offsets."""
    a, b = guest_address(LAYOUT, 5), guest_address(LAYOUT, 6)
    steps = [("LR", 32, 7, 1), ("LR", 32, 7, 2), ("LR", 64, 7, 1), ("SC", 32, 8, 1, 4),
             ("SC", 32, 8, 2, 4), ("SC", 64, 8, 1, 4), ("LR", 64, 0, 3), ("SC", 64, 0, 3, 4),
             ("SC", 32, 0, 2, 4), ("AMO", "ADD", 32, 9, 1, 4), ("LR", 32, 0, 1),
             ("LR", 32, 0, 2), ("SC", 32, 0, 1, 4)]
    setup = {1: a, 2: a + 4, 3: b, 4: 0x1122334455667788}
    vectors = 0
    for length in (1, 2, 3):
        for program in itertools.product(steps, repeat=length):
            USED.update(run(LAYOUT, program, setup).used)
            vectors += 1
    for bad in (("LR", 64, 7, 2), ("LR", 32, 7, 5)):
        try:
            run(LAYOUT, [bad], {**setup, 5: LAYOUT.base + 8 * (LAYOUT.k_start - 1)})
        except NoWitness:
            vectors += 1
        else:
            raise AssertionError(f"lowered {bad}")
    return vectors


def check_csrs() -> int:
    """Every CSR class from several legal states, register and immediate sources."""
    vectors = 0
    preludes = [[], [("CSR", "RW", name, 0, ("reg", 3)) for name in CSRS]]
    for layout in (LAYOUT, replace(LAYOUT, zca=False)):
        for prelude, op, csr, rd in itertools.product(preludes, CSR_OPS, CSRS, (0, 9)):
            for value in CORNERS + (0x1003, 0x1006, 0x88, 0x1888):
                program = prelude + [("CSR", op, csr, rd, ("reg", 2)),
                                     ("CSR", op, csr, rd, ("reg", 0)),
                                     ("CSR", op, csr, rd, ("imm", value & 31))]
                USED.update(run(layout, program, {2: value, 3: 0xFFFFFFFFFFFFFFFB}).used)
                vectors += 1
    # Upstream m-mode-trap-csr-semantics.md:139: old mtvec 5; operands 3, 10 give 1, 9 (CSRRW), 5, 13 (CSRRS).
    for op, operand, expected in [("RW", 3, 1), ("RW", 10, 9), ("RS", 3, 5), ("RS", 10, 13)]:
        spec = run(LAYOUT, [("CSR", "RW", "mtvec", 0, ("reg", 1)),
                            ("CSR", op, "mtvec", 5, ("reg", 2))], {1: 5, 2: operand})
        assert spec.page(PAGE["mtvec"]) == expected and spec.regs[5] == 5
        vectors += 1
    return vectors


def check_traps(seed: int = 704) -> int:
    """ECALL and MRET from every MIE/MPIE state, then a random mixed program."""
    vectors = 0
    for status, mtvec in itertools.product((0x1800, 0x1808, 0x1880, 0x1888), (0x80001000, 0x80001001)):
        program = [("CSR", "RW", "mstatus", 0, ("reg", 1)), ("CSR", "RW", "mtvec", 0, ("reg", 2)),
                   ("ECALL",), ("CSR", "RS", "mepc", 0, ("imm", 4)), ("MRET",), ("ECALL",)]
        USED.update(run(LAYOUT, program, {1: status, 2: mtvec}).used)
        vectors += 1
    rng = random.Random(seed)
    for _ in range(40):
        layout = replace(LAYOUT, zca=rng.random() < 0.5)
        words = [guest_address(layout, w, o) for w in (2, 3) for o in (0, 4)]
        setup = {r: rng.choice(CORNERS + tuple(words)) for r in range(1, 12)}
        setup.update({1: words[0], 2: words[1], 3: words[2]})
        program = []
        for _ in range(60):
            choice = rng.randrange(6)
            regs = lambda n: [rng.randrange(0, 12) for _ in range(n)]  # noqa: E731
            if choice == 0:
                op, width = rng.choice(AMO_OPS), rng.choice((32, 64))
                program.append(("AMO", op, width, rng.randrange(4, 12), rng.choice((1, 2) if width == 32 else (1, 3)), *regs(1)))
            elif choice == 1:
                width = rng.choice((32, 64))
                program.append(("LR", width, rng.randrange(4, 12), rng.choice((1, 2) if width == 32 else (1, 3))))
            elif choice == 2:
                width = rng.choice((32, 64))
                program.append(("SC", width, rng.randrange(4, 12), rng.choice((1, 2) if width == 32 else (1, 3)), *regs(1)))
            elif choice == 3:
                src = ("reg", rng.randrange(0, 12)) if rng.random() < 0.6 else ("imm", rng.randrange(32))
                program.append(("CSR", rng.choice(CSR_OPS), rng.choice(CSRS), rng.randrange(4, 12), src))
            else:
                program.append((rng.choice(("ECALL", "MRET")),))
        USED.update(run(layout, program, setup).used)
        vectors += 1
    return vectors


def check_domain() -> int:
    """AT:539-546 and AT:1028-1045: domain bounds, protected page and ordinary gap words."""
    vectors = 0
    k = 1 << LAYOUT.log_k
    for address, reason in [(LAYOUT.base + 8 * k, "outside-ram-domain"),
                            (LAYOUT.base - 8, "outside-ram-domain"),
                            (RAM_START - 64, "protected-page"),
                            (RAM_START - 8, "protected-page"),
                            (guest_address(LAYOUT, 0, 2), "misaligned")]:
        spec = SpecMachine(LAYOUT)
        spec.regs[1], spec.regs[2] = address, 1
        try:
            spec.step(("AMO", "SWAP", 64, 7, 1, 2))
        except NoWitness as error:
            assert error.reason == reason, (hex(address), error.reason)
            vectors += 1
        else:
            raise AssertionError(f"AMOSWAP.D at {address:#x} has a witness")
    run(LAYOUT, [("AMO", "SWAP", 64, 7, 1, 2)], {1: LAYOUT.base + 8 * (k - 1), 2: 1})
    gap = layout_from_io(16, 12)
    admit_layout(gap, page_rules=True)
    assert gap.k_start == 16 and gap.io_end == RAM_START - 112
    for word in range(2, 8):
        spec = run(gap, [("AMO", "SWAP", 64, 7, 1, 2)], {1: gap.base + 8 * word, 2: 1})
        assert spec.ram == {word: 1}
        vectors += 1
    spec = SpecMachine(LAYOUT)
    spec.regs[3] = 0x80001000
    spec.step(("CSR", "RW", "mtvec", 0, ("reg", 3)))
    page_before = dict(spec.ram)
    for ins, rs1, expected in [(("AMO", "OR", 64, 5, 1, 0), PAGE["mtvec"], 0x80001000),
                               (("AMO", "ADD", 32, 6, 1, 0), PAGE["mstatus"], 0),
                               (("AMO", "AND", 64, 7, 1, 3), PAGE["mtvec"], 0x80001000)]:
        spec.regs[1] = LAYOUT.base + 8 * LAYOUT.page(rs1)
        spec.step(ins)
        assert spec.regs[ins[3]] == expected and spec.ram == page_before
        vectors += 1
    return vectors


# CSRRC mtvec from a stored 0x1003 with source 1: v = 0x1002 has v_1 = 1, so the reserved
# class stores (v & ~3) | (Old & 1) = 0x1001, increment 0x0002 (AT:730-739). Value forms
# return the stored word 0x1003; discard forms write no register. IDs from AT §3.5.
SNAPSHOT_CSRRC = ((("reg", 2), 9, 157), (("reg", 2), 0, 159), (("imm", 1), 9, 161),
                  (("imm", 1), 0, 163))


def check_snapshots() -> int:
    """A chunk proved alone from an incoming page no legal run reaches (AT:114-128)."""
    vectors = 0
    for source, rd, class_id in SNAPSHOT_CSRRC:
        spec = SpecMachine(LAYOUT)
        spec.ram[LAYOUT.page(PAGE["mtvec"])] = 0x1003
        spec.regs[2], spec.regs[9] = 1, 0xDEAD
        cls = spec.step_rmw(("CSR", "RC", "mtvec", rd, source))
        increment = 0x1003 ^ spec.page(PAGE["mtvec"])
        assert (cls.id, spec.page(PAGE["mtvec"]), increment) == (class_id, 0x1001, 0x0002)
        assert spec.regs[9] == (0x1003 if rd else 0xDEAD)
        USED.update(spec.used)
        vectors += 1
    return vectors


USED: set = set()


def check_coverage() -> int:
    """Every class is selected somewhere."""
    every = {("Rmw", c.id) for c in CATALOGUE} | {("Trap", 0), ("Trap", 1)}
    assert USED == every, sorted(every - USED)
    return len(USED)


def check() -> int:
    USED.clear()
    total = (check_catalogue() + check_layout_premise() + check_amo() + check_reservations()
             + check_csrs() + check_traps() + check_domain() + check_snapshots()
             + check_coverage())
    print(f"binary_jolt_rmw_trap: {total} vectors agree")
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
