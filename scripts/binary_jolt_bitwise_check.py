#!/usr/bin/env python3
"""Reference model of the `BitwiseCheck` member of the tiled families.

Implements C §9 (C:740-848), where C is the unpublished port-core extensions design note
that `docs/book/src/future/isa.md` summarizes:

- the chain template `E^chain = ch_z + F(u_z, v_z) + ch_{z-1} G(u_z, v_z)` of C:750-760
  for the AND, CARRY, BORROW and PREFIX_OR kinds, against integer ground truth
  (`old & src`, the carries of `old + src`, the borrows of `old - src`, the
  prefix OR of `delta`);
- the scalar equations `y_c + t_c` at one bit `z_c` (C:762-767), with the forms and
  outcome laws of atomics §3.2, §3.4 and §4 (AT:636, AT:683, AT:730-739);
- the joint bit weight `B_M(z; v)` of C:777-786 against its definition; a class
  without a chain or scalar equation omits that term (C:786), so its chain length may
  be zero;
- the member identity of C:773 as a sum-check of degree 3 over the six bit rounds,
  then the record rounds, with records placed by the tiling of C:253-264 and the
  address view `8A` of C:819-832 over ordered native digit widths.

Brute force runs on a field model GF(2^16) (from `binary_jolt_tiled_weights`). The
member's residual table must vanish on the cube exactly when the integer relations
hold. Each round message of the sum-check, at the non-Boolean bindings `t = 2, 3`
and at bindings after earlier non-Boolean challenges, must equal an independent
evaluation of the specified forms: the multilinear extension, over the views an
equation reads, of a Boolean residual table written from the spec. Chain tables come
from integer bit arithmetic (`bit_truth`); scalar tables from the views each
specified linear form sums (`SPEC_SCALAR_TERMS`). C:751 and C:763 make every form
multilinear in its views, so that extension is the specified polynomial; a form that
agrees on Booleans but is not the specified one fails here.

Spec questions
--------------
Q-B1. C:783-785 gives `B_M` closed forms for chain lengths 64 and 32 only. Every
      catalogue chain length (AT §3.2, §3.4, §4) is 32 or 64, so no other mask
      occurs; the model checks the general power-of-two form and nothing else.

Run `python3 scripts/binary_jolt_bitwise_check.py --check`.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import itertools
from pathlib import Path
import random
import sys

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import binary_jolt_tiled_weights as TW  # noqa: E402

mul, eq_value, eq_points = TW.mul, TW.eq_value, TW.eq_points
KINDS = ("AND", "CARRY", "BORROW", "PREFIX_OR")
SCALAR_FORMS = ("lt_s", "lt_u", "ch", "v_rw", "v_rs", "v_rc")


def mask(width: int) -> int:
    return (1 << width) - 1


def chain_word(kind: str, u: int, v: int, width: int) -> int:
    """Integer ground truth for the `ch` column of C:754-759."""
    u, v = u & mask(width), v & mask(width)
    if kind == "AND":
        return u & v
    if kind == "CARRY":
        return (((u + v) ^ u ^ v) >> 1) & mask(width)
    if kind == "BORROW":
        return ((((u - v) & mask(width + 1)) ^ u ^ v) >> 1) & mask(width)
    if kind == "PREFIX_OR":
        return 0 if u == 0 else mask(width) & ~((u & -u) - 1)
    raise ValueError(f"unknown chain kind {kind}")


def bit_truth(kind: str, u: int, v: int, carry_in: int) -> int:
    """Integer ground truth for chain bit z from bits u_z, v_z and ch_{z-1}."""
    if kind == "AND":
        return u & v
    if kind == "CARRY":
        return (u + v + carry_in) >> 1
    if kind == "BORROW":
        return int(u < v + carry_in)
    if kind == "PREFIX_OR":
        return u | carry_in
    raise ValueError(f"unknown chain kind {kind}")


def template_residuals(kind: str, u: int, v: int, ch: int, width: int) -> int:
    """Bitmask of the bits z < width where E^chain(z) != 0, from `chain_value` on bits."""
    out = 0
    for z in range(width):
        view = {"u": u >> z & 1, "v": v >> z & 1, "ch": ch >> z & 1,
                "chp": (ch << 1) >> z & 1}
        if chain_value(kind, view):
            out |= 1 << z
    return out


CHAIN_VIEWS = ("u", "v", "ch", "chp")
SCALAR_VIEWS = ("old", "src", "ch")


def multilinear(table, names, view) -> int:
    """Sum over Boolean b of table(b) * prod_name eq(view[name], b[name])."""
    out = 0
    for bits in itertools.product((0, 1), repeat=len(names)):
        value = table(dict(zip(names, bits)))
        if value:
            out ^= mul(value, TW.prod(TW.eq1(view[n], b) for n, b in zip(names, bits)))
    return out


def spec_chain_form(kind: str, view) -> int:
    """E^chain at field values: the multilinear extension of ch + bit_truth."""
    return multilinear(lambda b: b["ch"] ^ bit_truth(kind, b["u"], b["v"], b["chp"]),
                       CHAIN_VIEWS, view)


# The views each specified linear form y_c sums, transcribed from AT: `lt_s = ch_h +
# old_h + src_h` and `lt_u = ch_h` (AT:636), `ch_63` (AT:683), and bit 1 of
# `v = Src`, `Old + Src + Chain`, `Old + Chain` (AT:730, AT:738-739).
SPEC_SCALAR_TERMS = {"lt_s": ("ch", "old", "src"), "lt_u": ("ch",), "ch": ("ch",),
                     "v_rw": ("src",), "v_rs": ("old", "src", "ch"), "v_rc": ("old", "ch")}


def spec_scalar_form(form: str, t: int, view) -> int:
    """E^scal at field values: the multilinear extension of the specified residual table."""
    terms = SPEC_SCALAR_TERMS[form]
    return multilinear(lambda b: t ^ (sum(b[name] for name in terms) & 1), SCALAR_VIEWS, view)


def bit_mask_weight(width: int, zs, vs) -> int:
    """B_M(z; v) for M = [i < width], width a power of two (C:783-785)."""
    if width <= 0 or width & (width - 1) or width > 1 << len(zs):
        raise ValueError("closed form needs a power-of-two width inside the cube")
    j = width.bit_length() - 1
    out = eq_points(zs[:j], vs[:j])
    for z, v in zip(zs[j:], vs[j:]):
        out = mul(out, mul(1 ^ z, 1 ^ v))
    return out


def bit_mask_weight_brute(width: int, zs, vs) -> int:
    """B_M(z; v) = sum_{i < 2^nz} M(i) eq(z, i) eq(v, i) (C:780)."""
    out = 0
    for i in range(min(width, 1 << len(zs))):
        out ^= mul(eq_value(zs, i), eq_value(vs, i))
    return out


@dataclass(frozen=True)
class BitwiseClass:
    """The `BitwiseCheck` fields of one catalogue class (C:853-856)."""
    name: str
    kind: str | None
    width: int  # lane width w_c in bits
    offset: int  # o_c in bytes
    chain_len: int  # w^ch_c
    sc_shape: str | None = None  # "D" or "W": the delta form of AT:674-676
    scalar: tuple | None = None  # (z_c, form, t_c)


@dataclass
class Record:
    cls: int
    old: int = 0
    src: int = 0
    chain: int = 0
    resv: int = 0
    base: int = 0  # A


def sc_delta(cls: BitwiseClass, record: Record, bits: int) -> int:
    """delta of AT:674-676, in a word of `bits` bits."""
    address = relative_read(record.base) & mask(bits)
    if cls.sc_shape == "D":
        return (record.resv ^ address ^ 1) & mask(bits)
    if cls.sc_shape == "W":
        return ((record.resv & ~1) ^ address ^ cls.offset) & mask(bits)
    raise ValueError(f"{cls.name} has no delta")


def relative_read(base: int) -> int:
    """The zero-addend relative read `8A` of the certified base digits (C:826-832)."""
    return 8 * base


def views(cls: BitwiseClass, record: Record, bits: int) -> dict[str, int]:
    """Boolean word views of C:808-822 as integers over z < bits."""
    lane = mask(cls.width)
    old = (record.old >> (8 * cls.offset)) & lane
    src = record.src & lane
    ch = record.chain & mask(cls.chain_len)
    u = sc_delta(cls, record, bits) if cls.kind == "PREFIX_OR" else old
    return {"u": u, "v": src, "old": old, "src": src, "ch": ch,
            "chp": (ch << 1) & mask(cls.chain_len)}


def scalar_value(form: str, view: dict[str, int]) -> int:
    """y_c of a scalar equation as a GF(2) combination of views (any field)."""
    old, src, ch = view["old"], view["src"], view["ch"]
    return {"lt_s": ch ^ old ^ src, "lt_u": ch, "ch": ch,
            "v_rw": src, "v_rs": old ^ src ^ ch, "v_rc": old ^ ch}[form]


def chain_value(kind: str, view: dict[str, int]) -> int:
    """E^chain at one point from field values of the views; char 2 arithmetic."""
    u, v, ch, chp = view["u"], view["v"], view["ch"], view["chp"]
    if kind == "AND":
        return ch ^ mul(u, v)
    if kind == "CARRY":
        return ch ^ mul(u, v) ^ mul(chp, u ^ v)
    if kind == "BORROW":
        return ch ^ mul(1 ^ u, v) ^ mul(chp, 1 ^ u ^ v)
    if kind == "PREFIX_OR":
        return ch ^ u ^ mul(chp, 1 ^ u)
    raise ValueError(f"unknown chain kind {kind}")


class Instance:
    """A family slice: classes, records in tile order, and the bit cube size."""

    VIEW_NAMES = ("u", "v", "old", "src", "ch", "chp")

    def __init__(self, classes, records, nz: int):
        self.classes, self.records, self.nz = classes, records, nz
        counts = {}
        for record in records:
            counts[record.cls] = counts.get(record.cls, 0) + 1
        self.tiles = TW.tiles(counts)
        by_class = {}
        for record in records:
            by_class.setdefault(record.cls, []).append(record)
        self.slots = [None] * (1 << TW.record_exponent(len(records)))
        for tile in self.tiles:  # local_start + j sits at start + j (C:253-264)
            local = by_class[tile.class_id][tile.local_start:tile.local_start + tile.size]
            self.slots[tile.start:tile.start + tile.size] = local
        self.m = TW.record_exponent(len(records))
        self.n = nz + self.m

    def present(self):
        return sorted({r.cls for r in self.records})

    def tables(self, tau, rho):
        """Every factor of the C:773 summand as a table over x = z + 2^nz g."""
        bits, size = 1 << self.nz, 1 << self.n
        tau_z, tau_g = tau[:self.nz], tau[self.nz:]
        out = {}
        for c in self.present():
            cls = self.classes[c]
            j_table = [TW.joint_weight(self.tiles, {c}, _cube(g, self.m), tau_g)
                       for g in range(1 << self.m)]
            out[(c, "J")] = [j_table[x >> self.nz] for x in range(size)]
            if cls.kind:
                b_table = [mul(eq_value(tau_z, z), int(z < cls.chain_len)) for z in range(bits)]
                out[(c, "B")] = [b_table[x % bits] for x in range(size)]
            if cls.scalar:
                z_c = cls.scalar[0]
                weight = mul(rho, eq_value(tau_z, z_c))
                out[(c, "S")] = [weight if x % bits == z_c else 0 for x in range(size)]
            for name in self.VIEW_NAMES:
                out[(c, name)] = [0] * size
            for g, record in enumerate(self.slots):
                if record is None:
                    continue
                words = views(cls, record, bits)
                for name in self.VIEW_NAMES:
                    for z in range(bits):
                        out[(c, name)][z + (g << self.nz)] = words[name] >> z & 1
        return out

    def summand(self, values, reference: bool = False) -> int:
        """sum_c J_c (B_c E^chain_c + rho eq(tau_z, z_c) eq(z, z_c) E^scal_c).

        With `reference`, the equations are the independent forms `spec_chain_form`
        and `spec_scalar_form` instead of `chain_value` and `scalar_value`.
        """
        total = 0
        for c in self.present():
            if not values[(c, "J")]:
                continue
            cls = self.classes[c]
            view = {name: values[(c, name)] for name in self.VIEW_NAMES}
            inner = 0
            if cls.kind:
                chain = spec_chain_form(cls.kind, view) if reference else chain_value(cls.kind, view)
                inner = mul(values[(c, "B")], chain)
            if cls.scalar:
                _, form, t = cls.scalar
                scalar = (spec_scalar_form(form, t, view) if reference
                          else scalar_value(form, view) ^ t)
                inner ^= mul(values[(c, "S")], scalar)
            total ^= mul(values[(c, "J")], inner)
        return total

    def public_factors(self, tau, rho, endpoint):
        """The verifier's closed forms of J_c, B_c and the scalar gate at (z*, g*)."""
        z_star, g_star = endpoint[:self.nz], endpoint[self.nz:]
        tau_z, tau_g = tau[:self.nz], tau[self.nz:]
        out = {}
        for c in self.present():
            cls = self.classes[c]
            out[(c, "J")] = TW.joint_weight(self.tiles, {c}, g_star, tau_g)
            if cls.kind:
                out[(c, "B")] = bit_mask_weight(min(cls.chain_len, 1 << self.nz), z_star, tau_z)
            if cls.scalar:
                z_c = cls.scalar[0]
                out[(c, "S")] = mul(rho, mul(eq_value(tau_z, z_c), eq_value(z_star, z_c)))
        return out

    def residual_table(self, rho):
        """R(z, g) of C:786-791 on the cube: the Boolean residuals the member forces to zero."""
        bits, table = 1 << self.nz, []
        for g, record in enumerate(self.slots):
            for z in range(bits):
                if record is None:
                    table.append(0)
                    continue
                cls = self.classes[record.cls]
                word = views(cls, record, bits)
                view = {name: word[name] >> z & 1 for name in self.VIEW_NAMES}
                value = chain_value(cls.kind, view) if cls.kind and z < cls.chain_len else 0
                if cls.scalar and z == cls.scalar[0]:
                    value ^= mul(rho, scalar_value(cls.scalar[1], view) ^ cls.scalar[2])
                table.append(value)
        return table


def _cube(g: int, m: int):
    return [g >> i & 1 for i in range(m)]


POINTS = (0, 1, 2, 3)


def interpolate(evals, r: int) -> int:
    out = 0
    for j, xj in enumerate(POINTS):
        num, den = 1, 1
        for k, xk in enumerate(POINTS):
            if k != j:
                num, den = mul(num, r ^ xk), mul(den, xj ^ xk)
        out ^= mul(evals[j], mul(num, TW.inv(den)))
    return out


def round_message(instance: Instance, tables, t: int, reference: bool = False) -> int:
    """The current round's message at `t`: the first table coordinate bound to `t`, summed."""
    out = 0
    for i in range(len(next(iter(tables.values()))) // 2):
        values = {}
        for key, table in tables.items():
            lo, hi = table[2 * i], table[2 * i + 1]
            values[key] = lo ^ mul(t, lo ^ hi)
        out ^= instance.summand(values, reference)
    return out


def sumcheck(instance: Instance, tau, rho, rng: random.Random) -> int:
    """Honest prover and verifier over n = nz + m rounds of degree 3, bit rounds first.

    Every round message must equal the reference evaluation at each point of POINTS,
    and the terminal check must hold with the verifier's closed forms of the public
    factors. Returns the proved sum, which the member requires to be zero.
    """
    tables = instance.tables(tau, rho)
    claim = 0
    for x in range(1 << instance.n):
        claim ^= instance.summand({key: table[x] for key, table in tables.items()})
    proved, endpoint = claim, []
    for round_index in range(instance.n):
        half = len(next(iter(tables.values()))) // 2
        evals = []
        for t in POINTS:
            acc = round_message(instance, tables, t)
            if acc != round_message(instance, tables, t, reference=True):
                raise AssertionError(f"round {round_index} message at {t} differs from the forms")
            evals.append(acc)
        if evals[0] ^ evals[1] != claim:
            raise AssertionError(f"round {round_index} message does not sum to the claim")
        r = rng.randrange(1 << 16)
        claim = interpolate(evals, r)
        endpoint.append(r)
        for key, table in tables.items():
            tables[key] = [table[2 * i] ^ mul(r, table[2 * i] ^ table[2 * i + 1])
                           for i in range(half)]
    sent = {key: table[0] for key, table in tables.items()}
    public = instance.public_factors(tau, rho, endpoint)
    for key, value in public.items():
        if sent[key] != value:
            raise AssertionError(f"closed form of {key} disagrees with the bound table")
    if instance.summand({**sent, **public}) != claim:
        raise AssertionError("terminal check fails on an honest transcript")
    return proved


def address_view_at(base_digits, widths, z_star, g_star) -> int:
    """(8A)(z*, g*) from certified digits of ordered native widths, low digit first (C:819-832):
    sum_g eq(g*, g) sum_i sum_{h in bits(e_i)} eq(z*, 3 + o_i + h), o_i = widths[0] + ... + widths[i-1].
    """
    out = 0
    for g, digits in enumerate(base_digits):
        inner, offset = 0, 3
        for width, value in zip(widths, digits, strict=True):
            for h in range(width):
                if value >> h & 1 and offset + h < 1 << len(z_star):
                    inner ^= eq_value(z_star, offset + h)
            offset += width
        out ^= mul(eq_value(g_star, g), inner)
    return out


def check_chains() -> int:
    """Exhaustive over 4-bit words; random 32- and 64-bit words with every single-bit tamper."""
    vectors = 0
    for kind in KINDS:
        for u, v, ch in itertools.product(range(16), repeat=3):
            honest = ch == chain_word(kind, u, v, 4)
            assert (template_residuals(kind, u, v, ch, 4) == 0) == honest, (kind, u, v, ch)
            vectors += 1
    rng = random.Random(704)
    for kind, width in itertools.product(KINDS, (32, 64)):
        for _ in range(8):
            u, v = rng.getrandbits(width), rng.getrandbits(width)
            ch = chain_word(kind, u, v, width)
            assert template_residuals(kind, u, v, ch, width) == 0
            for z in range(width):
                assert template_residuals(kind, u, v, ch ^ 1 << z, width) != 0
            vectors += 1
    for width in (4, 8, 32, 64):
        for u, v in [(0, 0), (1, 2), (mask(width), 1), (1 << (width - 1), 1 << (width - 1))]:
            borrow = chain_word("BORROW", u, v, width)
            h = width - 1
            assert borrow >> h & 1 == int(u < v)
            signed = lambda x: x - (1 << width) if x >> h & 1 else x  # noqa: E731
            assert (borrow >> h ^ u >> h ^ v >> h) & 1 == int(signed(u) < signed(v))
            vectors += 1
    return vectors


def check_bit_weights(seed: int = 704) -> int:
    rng, vectors = random.Random(seed), 0
    for nz in (2, 3, 6):
        for width in [1 << j for j in range(nz + 1)]:
            for _ in range(4):
                zs, vs = TW.random_point(rng, nz), TW.random_point(rng, nz)
                assert bit_mask_weight(width, zs, vs) == bit_mask_weight_brute(width, zs, vs)
                vectors += 1
    zs, vs = TW.random_point(rng, 6), TW.random_point(rng, 6)
    assert bit_mask_weight(64, zs, vs) == eq_points(zs, vs)
    return vectors


def small_classes(bits: int):
    """One class per equation shape on a cube of `bits`-bit words."""
    top = bits - 1
    return [
        BitwiseClass("and", "AND", bits, 0, bits),
        BitwiseClass("add", "CARRY", bits, 0, bits),
        BitwiseClass("minu-take", "BORROW", bits, 0, bits, scalar=(top, "lt_u", 0)),
        BitwiseClass("minu-keep", "BORROW", bits, 0, bits, scalar=(top, "lt_u", 1)),
        BitwiseClass("min-take", "BORROW", bits, 0, bits, scalar=(top, "lt_s", 0)),
        BitwiseClass("max-take", "BORROW", bits, 0, bits, scalar=(top, "lt_s", 1)),
        BitwiseClass("sc-d-ok", "PREFIX_OR", bits, 0, bits, "D", (top, "ch", 0)),
        BitwiseClass("sc-d-fail", "PREFIX_OR", bits, 0, bits, "D", (top, "ch", 1)),
        BitwiseClass("mtvec-rs-legal", "AND", bits, 0, bits, scalar=(1, "v_rs", 0)),
        BitwiseClass("mtvec-rw-reserved", None, bits, 0, bits, scalar=(1, "v_rw", 1)),
    ]


def expected_scalar(cls: BitwiseClass, record: Record, bits: int) -> bool:
    """Integer ground truth for each scalar law (AT:636-646, AT:683-684, AT:738-739)."""
    word, top = views(cls, record, bits), cls.width - 1
    signed = lambda x: x - (1 << cls.width) if x >> top & 1 else x  # noqa: E731
    old, src = word["old"], word["src"]
    t = cls.scalar[2]
    form = cls.scalar[1]
    if form == "lt_u":
        return int(old < src) == t
    if form == "lt_s":
        return int(signed(old) < signed(src)) == t
    if form == "ch":
        return int(sc_delta(cls, record, bits) != 0) == t
    candidate = {"v_rw": src, "v_rs": old | src, "v_rc": old & ~src}[form]
    return (candidate >> 1 & 1) == t


def relation_holds(cls: BitwiseClass, record: Record, bits: int) -> bool:
    """The class's integer relations: honest chain and, if any, the scalar law."""
    word = views(cls, record, bits)
    relation = cls.kind is None or word["ch"] == chain_word(cls.kind, word["u"], word["v"],
                                                            cls.chain_len)
    return relation and (cls.scalar is None or expected_scalar(cls, record, bits))


def check_small_member(seed: int = 704) -> int:
    """Every 4-bit record of every shape: the residual table is zero iff the relations hold."""
    rng, bits, vectors = random.Random(seed), 4, 0
    classes = small_classes(bits)
    for c, cls in enumerate(classes):
        for old, src, chain in itertools.product(range(16), repeat=3):
            record = Record(c, old, src, chain, resv=src, base=old)
            instance = Instance(classes, [record], 2)
            relation = relation_holds(cls, record, bits)
            rho = rng.randrange(2, 1 << 16)  # rho = 1 could cancel two GF(2) residuals
            assert any(instance.residual_table(rho)) != relation, (cls.name, old, src, chain)
            vectors += 1
    return vectors


def member_vector(instance: Instance, valid: bool, rng: random.Random) -> None:
    """Exact checks of one instance: residual iff, the cube identity, and the round messages."""
    tau, rho = TW.random_point(rng, instance.n), rng.randrange(2, 1 << 16)
    residuals = instance.residual_table(rho)
    assert any(residuals) != valid
    proved = sumcheck(instance, tau, rho, rng)
    assert proved == TW.mle(residuals, tau)
    if valid:
        assert proved == 0


def check_round_messages(seed: int = 707) -> int:
    """Sum-checks on the six-coordinate bit cube with 4-bit classes, valid and invalid records."""
    rng, vectors = random.Random(seed), 0
    classes = small_classes(4)
    for c, cls in enumerate(classes):
        records = []
        for i in range(8):
            record = Record(c, old=rng.randrange(16), src=rng.randrange(16), resv=0, base=0)
            record.resv, record.base = record.src, record.old
            if cls.kind:
                word = views(cls, record, 4)
                record.chain = chain_word(cls.kind, word["u"], word["v"], 4)
            records.append(record)
        valid = all(relation_holds(cls, r, 4) for r in records)
        member_vector(Instance(classes, records, 6), valid, rng)
        records[3].chain ^= 1 << (c % 4)
        member_vector(Instance(classes, records, 6), False, rng)
        vectors += 2
    return vectors


def production_classes():
    """Catalogue-shaped classes on the 64-bit cube (AT §3.2, §3.4, §4)."""
    return [
        BitwiseClass("amoadd.w@4", "CARRY", 32, 4, 32),
        BitwiseClass("amomin.d take", "BORROW", 64, 0, 64, scalar=(63, "lt_s", 0)),
        BitwiseClass("amominu.w@0 keep", "BORROW", 32, 0, 32, scalar=(31, "lt_u", 1)),
        BitwiseClass("sc.w@4 fail", "PREFIX_OR", 32, 4, 64, "W", (63, "ch", 1)),
        BitwiseClass("sc.d ok", "PREFIX_OR", 64, 0, 64, "D", (63, "ch", 0)),
        BitwiseClass("csrrs", "AND", 64, 0, 64),
        BitwiseClass("csrrw mtvec reserved", None, 64, 0, 64, scalar=(1, "v_rw", 1)),
        BitwiseClass("sc.w@0 ok", "PREFIX_OR", 32, 0, 64, "W", (63, "ch", 0)),
    ]


def honest_chain(cls: BitwiseClass, record: Record) -> Record:
    """Sets `Chain` to the integer ground truth of the class's chain kind."""
    if cls.kind:
        word = views(cls, record, 64)
        record.chain = chain_word(cls.kind, word["u"], word["v"], cls.chain_len)
    return record


def production_records(rng: random.Random, classes):
    """Honest records: each satisfies its class's chain and scalar equations."""
    base = (1 << 20) + 17
    records = [
        Record(0, old=rng.getrandbits(64), src=rng.getrandbits(64)),
        Record(0, old=0xFFFFFFFF << 32, src=1),
        Record(1, old=5, src=(1 << 64) - 3),  # 5 >= -3 signed: take Src
        Record(2, old=7 | (0xAB << 40), src=9),  # 7 < 9 unsigned: keep Old
        Record(3, resv=8 * (base + 1), base=base),  # reservation on another word: failure
        Record(4, resv=8 * base | 1, base=base),  # LR.D reservation on this word: success
        Record(5, old=rng.getrandbits(64), src=rng.getrandbits(64)),
        Record(6, src=0x1003),  # MODE 3 written: reserved
        Record(7, resv=8 * base | 1, base=base),  # SC.W after LR.D on this word: success
    ]
    return [honest_chain(classes[r.cls], r) for r in records]


def _set(field, value):
    def apply(record):
        setattr(record, field, value)
    return apply


def _flip(field, bit):
    def apply(record):
        setattr(record, field, getattr(record, field) ^ bit)
    return apply


# (name, record index, mutation, recompute the chain honestly, still valid)
PRODUCTION_TAMPERS = (
    ("carry bit 31", 0, _flip("chain", 1 << 31), False, False),
    ("carry above the lane", 0, _flip("chain", 1 << 40), False, True),
    ("old below the W@4 lane", 0, _flip("old", 1 << 3), False, True),
    ("borrow bit 0", 2, _flip("chain", 1), False, False),
    ("signed outcome flips", 2, _set("src", (1 << 63) - 3), True, False),
    ("unsigned outcome flips", 3, _set("src", 3), True, False),
    ("SC.W reservation now matches", 4, _set("resv", 8 * ((1 << 20) + 17) + 4), True, False),
    ("SC.D reservation cleared", 5, _set("resv", 0), True, False),
    ("SC.D delta bit 40 changes", 5, _flip("resv", 1 << 40), False, False),
    ("csr AND bit 63", 6, _flip("chain", 1 << 63), False, False),
    ("mtvec MODE now legal", 7, _set("src", 0x1001), True, False),
)


def check_production_member(seed: int = 705) -> int:
    """The production cube: an honest mixed record set and each tamper, checked exactly."""
    rng, classes, vectors = random.Random(seed), production_classes(), 0
    records = production_records(rng, classes)
    member_vector(Instance(classes, records, 6), True, rng)
    vectors += 1
    for name, index, mutate, rechain, still_valid in PRODUCTION_TAMPERS:
        tampered = [Record(**vars(r)) for r in records]
        mutate(tampered[index])
        if rechain:
            honest_chain(classes[tampered[index].cls], tampered[index])
        assert all(relation_holds(classes[r.cls], r, 64) for r in tampered) == still_valid, name
        member_vector(Instance(classes, tampered, 6), still_valid, rng)
        vectors += 1
    return vectors


def check_address_view(seed: int = 706) -> int:
    """The digit-assembled (8A) view equals the MLE of the bits of the integer 8A."""
    rng, vectors = random.Random(seed), 0
    for widths in [(4,) * 6, (4, 3, 3), (3, 4), (1, 2, 3, 4), (7, 7, 7), (28, 30)]:
        for _ in range(3):
            bases = [rng.getrandbits(sum(widths)) for _ in range(4)]
            decomposed = []
            for a in bases:
                digits, shift = [], 0
                for width in widths:
                    digits.append(a >> shift & mask(width))
                    shift += width
                decomposed.append(digits)
            table = [(8 * bases[x >> 6]) >> (x & 63) & 1 for x in range(4 << 6)]
            point = TW.random_point(rng, 8)
            assert address_view_at(decomposed, widths, point[:6], point[6:]) == TW.mle(table, point)
            vectors += 1
    return vectors


def check() -> int:
    total = (check_chains() + check_bit_weights() + check_small_member()
             + check_round_messages() + check_production_member() + check_address_view())
    print(f"binary_jolt_bitwise_check: {total} vectors agree")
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
