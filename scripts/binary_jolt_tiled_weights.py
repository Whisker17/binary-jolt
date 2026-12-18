#!/usr/bin/env python3
"""Historical epoch-3 reference for tiled classes, joint weights and class headers.

Implements the port-core extensions design (cited as C, by section and line number of the
unpublished design note), with later design decisions where they differ:

- C §1 (C:253-264): dyadic tiling of public class counts, `m_P` and `tile_c`;
- C §1 (C:293-424) and §13 (C:1465-1509): the class-header grammar of every class
  family in ascending descriptor kind, M at kind 3 (one block for kinds 3 and 5),
  Xbigint at kind 6, `Rmw` at 7 and `Trap` at 8; the record-bucket extension of
  M and Xbigint (C:375-386); and check 1b with each family's size rule (C:401-424).
  M's block is the epoch-3 encoding: in epoch 2 M keeps its dense counts and
  envelope (r3 decision 1), and only Xbigint uses the sparse block. Xbigint
  entries carry `flavour.index()` (0 to 9); the record domain of a flavour stays
  `13 + flavour.index()` (r3 decision 6). The header adds no transcript words: the
  counts are bound through the placement digest (r3 decision 2). Count-bearing M
  and Xbigint keep their zero size bytes in place of step 4 (C:422-424): the
  registered route rejects any nonzero kind-3, kind-5 or kind-6 declaration and
  derives record placement from the counts;
- the caps of step 4 (C:417-419) as one cap per tiled family. No `Rmw` or `Trap`
  role in this revision has a role cap below both the key's `n_max_P` and the
  trace-row bound `L_P <= T`, so the model needs no separate role cap;
- C §4 (C:528-563): the lower-bound carry `Ovf_{pi_guest, K - k_start}` over the
  layout's ordered native digit widths, and the `PortBounds` residual
  `[g in S](1 + Ovf(g))` with `S = LR u SC`, zero on the cube exactly when every
  bounded base clears `k_start`; the claim at `tau_g` is its multilinear extension;
- C §6 (C:654-662): the joint public record weight `J_S(x; u)`, checked against a
  brute-force multilinear extension over small cubes.

The field model is GF(2^16) with the primitive polynomial x^16 + x^12 + x^3 + x + 1.
Like the proof field F128 it has characteristic 2, so addition is XOR and
`eq(a, b) = 1 + a + b` per coordinate. Point coordinates are little-endian: index
`g` has bit `i` at coordinate `x[i]`, so `x[j..m]` are the high coordinates and
`g >> j` their Boolean value.

Spec questions
--------------
Q-C3. Check 1b (C:401-419) does not mention a truncated block or bytes after the last
      block. The decoder rejects truncation; trailing bytes belong to the rest of the
      envelope (C:318-327), so it returns the offset and leaves them to the caller.
Q-C4. C:533 states `Ovf_{pi, s} = [A + s >= K]` as a carry. That reading needs `K`
      to be a power of two whose bits the certified digits cover exactly; the model
      assumes it (vector memory §3 is outside this revision's diff).

Run `python3 scripts/binary_jolt_tiled_weights.py --check`.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import itertools
import random
import sys


POLY = 0x1100B
ORDER = (1 << 16) - 1


def _tables():
    exp, log = [0] * (2 * ORDER), [0] * (ORDER + 1)
    value = 1
    for i in range(ORDER):
        if i and value == 1:
            raise AssertionError("POLY is not primitive")
        exp[i] = exp[i + ORDER] = value
        log[value] = i
        value <<= 1
        if value >> 16:
            value ^= POLY
    if value != 1:
        raise AssertionError("POLY is not primitive")
    return exp, log


EXP, LOG = _tables()


def mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return EXP[LOG[a] + LOG[b]]


def inv(a: int) -> int:
    if a == 0:
        raise ZeroDivisionError("inverse of zero")
    return EXP[ORDER - LOG[a]]


def prod(values) -> int:
    out = 1
    for value in values:
        out = mul(out, value)
    return out


def eq1(x: int, bit: int) -> int:
    """eq(x, bit) for one coordinate and a Boolean `bit`."""
    return x if bit else x ^ 1


def eq_value(xs, value: int) -> int:
    """eq(xs, value) where `value` is read little-endian over len(xs) bits."""
    return prod(eq1(x, (value >> i) & 1) for i, x in enumerate(xs))


def eq_points(xs, ys) -> int:
    if len(xs) != len(ys):
        raise ValueError("eq_points needs points of one length")
    return prod(1 ^ x ^ y for x, y in zip(xs, ys))


def mle(table, xs) -> int:
    """Brute-force multilinear extension of a table over the cube of len(xs) bits."""
    if len(table) != 1 << len(xs):
        raise ValueError("table size does not match the point")
    out = 0
    for g, value in enumerate(table):
        if value:
            out ^= mul(eq_value(xs, g), value)
    return out


def random_point(rng: random.Random, n: int):
    return [rng.randrange(1 << 16) for _ in range(n)]



@dataclass(frozen=True)
class Tile:
    class_id: int
    log_size: int
    local_start: int
    start: int

    @property
    def size(self) -> int:
        return 1 << self.log_size

    def contains(self, g: int) -> bool:
        return self.start <= g < self.start + self.size


def record_exponent(total: int) -> int:
    """m_P = ceil(log2 max(1, L_P)) (C:263-264)."""
    if total < 0:
        raise ValueError("negative record total")
    return (max(1, total) - 1).bit_length()


def tiles(counts) -> list[Tile]:
    """The DyadicTiledTable of C:253-264 for {class_id: k_c}."""
    raw = []
    for class_id, count in counts.items():
        if count < 0:
            raise ValueError("negative class count")
        local = 0
        for j in reversed(range(count.bit_length())):
            if count >> j & 1:
                raw.append((j, class_id, local))
                local += 1 << j
    raw.sort(key=lambda t: (-t[0], t[1], t[2]))
    out, start = [], 0
    for j, class_id, local in raw:
        out.append(Tile(class_id, j, local, start))
        start += 1 << j
    return out


def tile_weight(family_tiles, class_ids, xs) -> int:
    """Sum over the tiles of `class_ids` of eq(x[j_T..m], g_T >> j_T) (C:268)."""
    out = 0
    for tile in family_tiles:
        if tile.class_id in class_ids:
            out ^= eq_value(xs[tile.log_size:], tile.start >> tile.log_size)
    return out


def joint_weight(family_tiles, class_ids, xs, us) -> int:
    """J_S(x; u) of C:658 for S = the tiles of `class_ids`."""
    if len(xs) != len(us):
        raise ValueError("J_S needs x and u of one length")
    out = 0
    for tile in family_tiles:
        if tile.class_id not in class_ids:
            continue
        j, high = tile.log_size, tile.start >> tile.log_size
        out ^= mul(mul(eq_points(xs[:j], us[:j]), eq_value(xs[j:], high)),
                   eq_value(us[j:], high))
    return out


def joint_weight_brute(family_tiles, class_ids, xs, us) -> int:
    """MLE at x of g -> eq(u, g)[g in S], summed over the cube."""
    m = len(xs)
    table = [0] * (1 << m)
    for tile in family_tiles:
        if tile.class_id in class_ids:
            for g in range(tile.start, tile.start + tile.size):
                table[g] = eq_value(us, g)
    return mle(table, xs)



def digit_carry(a: int, s: int, widths) -> int:
    """Carry out of A + s from per-digit generate and propagate bits, low digit first."""
    carry, shift = 0, 0
    for width in widths:
        mask = (1 << width) - 1
        total = ((a >> shift) & mask) + ((s >> shift) & mask)
        carry = int(total > mask) | (int(total == mask) & carry)
        shift += width
    return carry


def lower_bound_ovf(a: int, k_start: int, widths) -> int:
    """Ovf_{pi_guest, K - k_start} on certified digits of the given widths (C:533-535)."""
    widths = tuple(widths)
    if not widths or min(widths) < 1:
        raise ValueError("digit widths must be positive")
    k = 1 << sum(widths)
    if not 1 <= k_start <= k:
        raise ValueError("admission requires 1 <= k_start <= K (C:559)")
    if not 0 <= a < k:
        raise ValueError("a certified base lies in [0, K)")
    return digit_carry(a, k - k_start, widths)


def port_bounds_table(family_tiles, bound_classes, bases, k_start, widths):
    """The PortBounds residual on the cube: R(g) = [g in S](1 + Ovf(g)) for g < len(bases)."""
    inside = {g for tile in family_tiles if tile.class_id in bound_classes
              for g in range(tile.start, tile.start + tile.size)}
    return [int(g in inside) & (1 ^ lower_bound_ovf(a, k_start, widths))
            for g, a in enumerate(bases)]


def port_bounds_residual(family_tiles, bound_classes, bases, tau, k_start, widths):
    """The PortBounds claim sum_g J_S(g; tau)(1 + Ovf(g)) over the cube (C:536-540)."""
    out = 0
    for g, a in enumerate(bases):
        weight = joint_weight(family_tiles, bound_classes, [g >> i & 1 for i in range(len(tau))], tau)
        if weight:
            out ^= mul(weight, 1 ^ lower_bound_ovf(a, k_start, widths))
    return out


class HeaderError(ValueError):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class ClassFamily:
    """A class family as the header codec reads it (C §1, C §13)."""
    name: str
    kinds: frozenset  # descriptor kinds whose presence enables the block; it sits at the least
    size: int  # catalogue size
    addon_ranges: tuple = ()  # ((first_id, last_id, add-on), ...); empty: no add-on gate
    tiled: bool = False  # check 1b step 4 (C:417-419)
    domain_base: int | None = None  # record-domain ID of class 0 (catalog.rs:1-4)

    @property
    def kind(self) -> int:
        return min(self.kinds)

    def addon(self, class_id: int) -> str | None:
        for first, last, addon in self.addon_ranges:
            if first <= class_id <= last:
                return addon
        return None


M = ClassFamily("M", frozenset({3, 5}), 13, domain_base=0)
XBIGINT = ClassFamily("Xbigint", frozenset({6}), 10, domain_base=13)
# AT §3.5 (AT:700-706) gives the ID ranges; C:300-304 the add-ons and enablement.
RMW = ClassFamily("Rmw", frozenset({7}), 180, ((0, 95, "a"), (96, 179, "zicsr")), tiled=True)
TRAP = ClassFamily("Trap", frozenset({8}), 2, ((0, 1, "zicsr"),), tiled=True)
FAMILIES = tuple(sorted((M, XBIGINT, RMW, TRAP), key=lambda f: f.kind))
COUNT_LIMIT = 1 << 32


@dataclass(frozen=True)
class Key:
    """The family kinds and add-ons of a key that the header depends on."""
    kinds: frozenset
    addons: frozenset

    @classmethod
    def of(cls, addons=(), m_kinds=(), xbigint=False):
        addons = frozenset(addons)
        kinds = set(m_kinds) | ({6} if xbigint else set())
        kinds |= {7} if addons & {"a", "zicsr"} else set()
        kinds |= {8} if "zicsr" in addons else set()
        return cls(frozenset(kinds), addons)

    def families(self):
        return [family for family in FAMILIES if family.kinds & self.kinds]


def encode_header(key: Key, counts_by_family) -> bytes:
    """One block per enabled class family in ascending kind."""
    unknown = set(counts_by_family) - {f.name for f in key.families()}
    if unknown:
        raise HeaderError("family-disabled")
    out = bytearray()
    for family in key.families():
        entries = sorted(counts_by_family.get(family.name, {}).items())
        out.append(len(entries))
        for class_id, count in entries:
            if not 0 <= class_id < family.size:
                raise HeaderError("id-past-catalogue")
            if family.addon(class_id) not in (None, *key.addons):
                raise HeaderError("addon-disabled")
            if not 0 < count < COUNT_LIMIT:
                raise HeaderError("zero-count" if count == 0 else "count-overflow")
            out.append(class_id)
            out += count.to_bytes(4, "little")
    return bytes(out)


def family_exponent(total: int) -> int:
    """e_P of a tiled family: 0 when empty, 1 + m_P otherwise (C:404-406)."""
    return 0 if total == 0 else 1 + record_exponent(total)


def _check_size(family: ClassFamily, total: int, key: Key, exponents, n_max) -> None:
    """Check 1b step 4 for tiled families; a zero size byte for count-bearing M and Xbigint."""
    if family.tiled:
        if exponents.get(family.kind) != family_exponent(total):
            raise HeaderError("exponent-mismatch")
        if total and record_exponent(total) > n_max[family.kind]:
            raise HeaderError("exponent-above-cap")
        return
    if any(exponents.get(kind) != 0 for kind in family.kinds & key.kinds):
        raise HeaderError("size-byte")


def decode_header(data: bytes, key: Key, trace_rows: int, exponents, n_max):
    """Parse and apply check 1b. Returns ({family: {id: count}}, offset)."""
    out, offset = {}, 0
    for family in key.families():
        if offset >= len(data):
            raise HeaderError("truncated")
        n = data[offset]
        offset += 1
        if n > family.size:
            raise HeaderError("entry-count")
        if offset + 5 * n > len(data):
            raise HeaderError("truncated")
        counts, previous = {}, -1
        for _ in range(n):
            class_id = data[offset]
            count = int.from_bytes(data[offset + 1:offset + 5], "little")
            offset += 5
            if class_id == previous:
                raise HeaderError("duplicate-id")
            if class_id < previous:
                raise HeaderError("unsorted-id")
            if class_id >= family.size:
                raise HeaderError("id-past-catalogue")
            if family.addon(class_id) not in (None, *key.addons):
                raise HeaderError("addon-disabled")
            if count == 0:
                raise HeaderError("zero-count")
            counts[class_id] = count
            previous = class_id
        total = sum(counts.values())
        if total > trace_rows:
            raise HeaderError("total-above-T")
        _check_size(family, total, key, exponents, n_max)
        out[family.name] = counts
    return out, offset


def record_domains(decoded) -> dict[int, int]:
    """Counts by integer record domain: M opcode i at i, Xbigint flavour i at 13 + i."""
    return {family.domain_base + class_id: count
            for family in FAMILIES if family.domain_base is not None
            for class_id, count in decoded.get(family.name, {}).items()}


AZ = Key.of({"a", "zicsr"})
WIDE = {3: 31, 5: 31, 6: 31, 7: 31, 8: 31}
# Hand-assembled from the byte layout of C:306-311: Rmw block with IDs 5 and 84,
# then the Trap block with ID 1.
HEADER_VECTOR = (
    AZ, {"Rmw": {5: 1, 84: 0x01020304}, "Trap": {1: 2}},
    bytes.fromhex("02" "05" "01000000" "54" "04030201" "01" "01" "02000000"),
)


def _exponents(key: Key, counts_by_family):
    out = {kind: 0 for kind in key.kinds}
    for family in key.families():
        if family.tiled:
            out[family.kind] = family_exponent(sum(counts_by_family.get(family.name, {}).values()))
    return out


def header_rejections():
    """(name, bytes, key, family exponents, expected reason): decoder rejections."""
    one = (1).to_bytes(4, "little")
    full, empty = {7: 2, 8: 0}, {7: 0, 8: 1}
    a_only, zicsr_only, mx = Key.of({"a"}), Key.of({"zicsr"}), Key.of((), (3,), True)
    mx_e = {3: 0, 6: 0}
    return [
        ("unsorted IDs", bytes([2, 7]) + one + bytes([3]) + one + b"\x00", AZ, full,
         "unsorted-id"),
        ("duplicate IDs", bytes([2, 7]) + one + bytes([7]) + one + b"\x00", AZ, full,
         "duplicate-id"),
        ("ID past the catalogue", bytes([1, 180]) + one + b"\x00", AZ, full,
         "id-past-catalogue"),
        ("Trap ID past the catalogue", b"\x00" + bytes([1, 2]) + one, AZ, empty,
         "id-past-catalogue"),
        ("CSR class without zicsr", bytes([1, 96]) + one, a_only, {7: 2}, "addon-disabled"),
        ("AMO class without a", bytes([1, 0]) + one + b"\x00", zicsr_only, full,
         "addon-disabled"),
        ("zero count", bytes([1, 3]) + bytes(4) + b"\x00", AZ, full, "zero-count"),
        ("entry count above catalogue", b"\x00" + bytes([3]), AZ, empty, "entry-count"),
        ("truncated entry", bytes([1, 3, 1, 0]), AZ, full, "truncated"),
        ("missing Trap block", b"\x00", AZ, empty, "truncated"),
        ("missing M block", b"", Key.of((), (3,)), {3: 0}, "truncated"),
        ("Xbigint flavour index 10", b"\x00" + bytes([1, 10]) + one, mx, mx_e,
         "id-past-catalogue"),
        ("M opcode 13", bytes([1, 13]) + one + b"\x00", mx, mx_e, "id-past-catalogue"),
        ("Xbigint size byte nonzero", b"\x00\x00", mx, {3: 0, 6: 1}, "size-byte"),
        ("M size byte nonzero", b"\x00\x00", mx, {3: 1, 6: 0}, "size-byte"),
        ("old M bucket copy", bytes([1, 0]) + one + bytes([1]) + bytes(12) + bytes([1, 0])
         + bytes(10), mx, mx_e, "zero-count"),
    ]


def check_codec() -> int:
    vectors = 0
    key, counts, expected = HEADER_VECTOR
    encoded = encode_header(key, counts)
    assert encoded == expected, encoded.hex()
    decoded, offset = decode_header(encoded + b"tail", key, 1 << 30, _exponents(key, counts), WIDE)
    assert decoded == counts and offset == len(encoded)
    vectors += 1
    xbigint = {"M": {0: 5, 12: 1}, "Xbigint": {9: 3}}
    m_x = Key.of((), (3, 5), True)
    assert encode_header(m_x, xbigint).hex() == "0200050000000c01000000010903000000"
    round_trips = [
        (AZ, {}),
        (Key.of({"a"}), {"Rmw": {0: 3, 78: 1, 95: 6}}),
        (Key.of({"zicsr"}), {"Rmw": {96: 5, 179: 1}, "Trap": {0: 1, 1: 4}}),
        (AZ, {"Rmw": {i: i + 1 for i in range(180)}, "Trap": {0: 0xFFFFFFFF}}),
        (Key.of((), (3,)), {}),
        (Key.of({"zicsr"}, (5,)), {"M": {7: 2}}),
        (m_x, xbigint),
        (Key.of({"a", "zicsr"}, (3, 5), True),
         {"M": {i: 1 << i for i in range(13)}, "Xbigint": {i: i + 1 for i in range(10)},
          "Rmw": {0: 1}, "Trap": {1: 1}}),
    ]
    for key, counts in round_trips:
        encoded = encode_header(key, counts)
        decoded, offset = decode_header(encoded, key, 1 << 40, _exponents(key, counts),
                                        {k: 40 for k in WIDE})
        assert offset == len(encoded)
        assert decoded == {f.name: counts.get(f.name, {}) for f in key.families()}
        vectors += 1
    assert record_domains(decode_header(encode_header(m_x, xbigint), m_x, 1 << 30,
                                        {3: 0, 5: 0, 6: 0}, WIDE)[0]) == {0: 5, 12: 1, 22: 3}
    assert encode_header(AZ, {}) == b"\x00\x00" and encode_header(Key.of(), {}) == b""
    assert encode_header(Key.of({"zicsr"}, (3,)), {}) == b"\x00\x00\x00"
    for name, data, key, exponents, reason in header_rejections():
        try:
            decode_header(data, key, 1 << 30, exponents, WIDE)
        except HeaderError as error:
            assert error.reason == reason, (name, error.reason)
        else:
            raise AssertionError(f"decoder accepted {name}")
        vectors += 1
    encoder_rejections = [
        (AZ, {"Rmw": {4: 1 << 32}}, "count-overflow"),
        (AZ, {"Rmw": {180: 1}}, "id-past-catalogue"),
        (AZ, {"Rmw": {4: 0}}, "zero-count"),
        (Key.of({"a"}), {"Trap": {0: 1}}, "family-disabled"),
        (AZ, {"M": {0: 1}}, "family-disabled"),
    ]
    for key, counts, reason in encoder_rejections:
        try:
            encode_header(key, counts)
        except HeaderError as error:
            assert error.reason == reason, error.reason
        else:
            raise AssertionError(f"encoder accepted {counts}")
        vectors += 1
    statement = [
        ({"Rmw": {0: 4}}, 1 << 30, {7: 3, 8: 0}, WIDE, None),
        ({"Rmw": {0: 4}}, 3, {7: 3, 8: 0}, WIDE, "total-above-T"),
        ({"Rmw": {0: 4}}, 1 << 30, {7: 2, 8: 0}, WIDE, "exponent-mismatch"),
        ({"Rmw": {0: 1}}, 1 << 30, {7: 1, 8: 0}, WIDE, None),
        ({}, 1 << 30, {7: 1, 8: 0}, WIDE, "exponent-mismatch"),
        ({"Rmw": {0: 5}}, 1 << 30, {7: 4, 8: 0}, {7: 2, 8: 2}, "exponent-above-cap"),
    ]
    for counts, rows, exponents, caps, reason in statement:
        try:
            decode_header(encode_header(AZ, counts), AZ, rows, exponents, caps)
        except HeaderError as error:
            assert error.reason == reason, (counts, error.reason)
        else:
            assert reason is None, (counts, reason)
        vectors += 1
    return vectors


def check_tiling() -> int:
    """Brute force over every count vector of three classes with counts below 10."""
    vectors = 0
    for counts in itertools.product(range(10), repeat=3):
        by_class = {c: k for c, k in enumerate(counts) if k}
        family = tiles(by_class)
        total = sum(counts)
        covered = []
        for tile in family:
            assert tile.start % tile.size == 0
            covered.extend(range(tile.start, tile.start + tile.size))
        assert covered == list(range(total))
        for c, k in enumerate(counts):
            assert sum(t.size for t in family if t.class_id == c) == k
        m = record_exponent(total)
        assert total <= 1 << m and (m == 0 or total > 1 << (m - 1))
        for g in range(1 << m):
            point = [g >> i & 1 for i in range(m)]
            for c in range(3):
                inside = any(t.contains(g) and t.class_id == c for t in family)
                assert tile_weight(family, {c}, point) == int(inside)
        vectors += 1
    assert family_exponent(0) == 0 and family_exponent(1) == 1 and family_exponent(2) == 2
    assert family_exponent(3) == 3 and family_exponent(4) == 3 and family_exponent(5) == 4
    return vectors


def check_joint_weights(seed: int = 704) -> int:
    """J_S closed form against the brute-force MLE, every class subset, small cubes."""
    rng, vectors = random.Random(seed), 0
    for counts in [(1, 0, 0), (3, 2, 1), (5, 6, 0), (4, 4, 7), (8, 1, 2), (7, 7, 2)]:
        family = tiles({c: k for c, k in enumerate(counts) if k})
        m = record_exponent(sum(counts))
        for subset_bits in range(1 << 3):
            subset = {c for c in range(3) if subset_bits >> c & 1}
            for _ in range(3):
                xs, us = random_point(rng, m), random_point(rng, m)
                closed = joint_weight(family, subset, xs, us)
                assert closed == joint_weight_brute(family, subset, xs, us), (counts, subset)
                vectors += 1
        xs = random_point(rng, m)
        live = [int(g < sum(counts)) for g in range(1 << m)]
        assert tile_weight(family, {0, 1, 2}, xs) == mle(live, xs)
    return vectors


def check_lower_bound(seed: int = 704) -> int:
    """Ovf = [A >= k_start] on native digit widths; the PortBounds residual is zero on the
    cube iff every bounded base clears k_start, and the claim is its MLE at tau."""
    rng, vectors = random.Random(seed), 0
    for widths in [(2, 2), (3, 3), (2, 2, 2), (4, 4), (4, 3), (3, 4), (1, 2, 3), (3, 1), (7,)]:
        k = 1 << sum(widths)
        for k_start in range(1, k + 1):
            for a in range(k):
                assert lower_bound_ovf(a, k_start, widths) == int(a >= k_start)
            vectors += 1
    family = tiles({0: 2, 1: 3, 2: 1})  # class 0 unbounded, classes 1 and 2 bounded
    bounded = {1, 2}
    m = record_exponent(6)
    for bases in itertools.product((3, 4, 9), repeat=6):
        padded = list(bases) + [0, 0]
        holds = all(bases[g] >= 4 for t in family if t.class_id in bounded
                    for g in range(t.start, t.start + t.size))
        residuals = port_bounds_table(family, bounded, padded, 4, (2, 2))
        assert any(residuals) != holds, bases
        tau = random_point(rng, m)
        value = port_bounds_residual(family, bounded, padded, tau, 4, (2, 2))
        assert value == mle(residuals, tau)
        assert not holds or value == 0
        vectors += 1
    return vectors


def check() -> int:
    total = check_codec() + check_tiling() + check_joint_weights() + check_lower_bound()
    print(f"binary_jolt_tiled_weights: {total} vectors agree")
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
