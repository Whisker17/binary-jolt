#!/usr/bin/env python3
"""Calibrated grinding costs, class policy and front-end plans.

The opening rows are the Johnson manifest's (scripts/binary_jolt_johnson_schedules.json,
read through scripts/f128_johnson_committed.py). Run --check to verify the front end,
the layout domain and every forced front-end site; --plan-json prints one front-end plan.
"""
from __future__ import annotations

import sys
import argparse
from collections import Counter, namedtuple
from decimal import Decimal, ROUND_DOWN, localcontext
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
import re
from pathlib import Path

try:
    from scripts import binary_jolt_ra_layout as ra_layout
except ImportError:
    import binary_jolt_ra_layout as ra_layout

TARGET = Fraction(1, 1 << 128)
def policy_constant(module, name):
    source = (Path(__file__).resolve().parents[1] / module).read_text()
    match = re.search(rf'pub const {name}: u32 = (\d+);', source)
    if match is None:
        raise ValueError(f'missing grinding policy constant {name}')
    return int(match[1])


MAX_GRINDING_BITS = policy_constant('crates/binary-jolt-keccak/src/nonce.rs', 'MAX_GRINDING_BITS')
DEFAULT_MAX_BITS = policy_constant('crates/binary-jolt-verifier/src/grinding/policy.rs', 'DEFAULT_MAX_BITS')
BITZ_PRIME_MAX_BITS = policy_constant('crates/binary-jolt-verifier/src/grinding/policy.rs', 'BITZ_PRIME_MAX_BITS')
# Slowest of four N=2,097,152 samples, measured on an earlier revision.
# The raw report was not committed; to be re-measured with a committed bench.
RATE_SCALAR = Fraction(2097152 * 10**9, 278360167)
RATE_VECTOR = Fraction(2097152 * 10**9, 125054333)
RATE_SMALL2 = Fraction(2097152 * 10**9, 125384833)
RATE_POOL = Fraction(2097152 * 10**9, 16859500)
POOL_OVERHEAD = Fraction(126498458, 3000 * 10**9)
CALL_OVERHEAD = Fraction(25, 10**9)
ParameterSet = namedtuple('ParameterSet', 'id name r0 shrink')
DEFAULT_SET_ID = 1
PARAMETER_SETS = (
    ParameterSet(1, 'r1-s1', 1, 1),
    ParameterSet(2, 'r2-s1', 2, 1),
    ParameterSet(3, 'r3-s1', 3, 1),
    ParameterSet(4, 'r4-s1', 4, 1),
    ParameterSet(5, 'r1-s2', 1, 2),
    ParameterSet(6, 'r2-s2', 2, 2),
)
# The sets of the BitZ auxiliary root, `SetRole::Auxiliary` in whir/params.rs. A trace commitment never names one.
AUXILIARY_PARAMETER_SETS = (
    ParameterSet(7, 'r5-s1', 5, 1),
    ParameterSet(8, 'r6-s1', 6, 1),
    ParameterSet(9, 'r7-s1', 7, 1),
    ParameterSet(10, 'r8-s1', 8, 1),
)
AUXILIARY_SET_IDS = frozenset(p.id for p in AUXILIARY_PARAMETER_SETS)
# `MAX_DOMAIN_VARIABLES` of whir/params.rs: a level-0 domain has at most 2^32 positions, which
# the Johnson-regime opening bound needs. An auxiliary set has a row only there.
MAX_DOMAIN_VARIABLES = 32
TERMINAL_CLOSING_BITS = 4
STATIC_ROW_EXPONENTS = ra_layout.SPEC_DOMAIN.static_row_exponents
IMAGE_EXPONENTS = range(2, 27)
BINDING_LAYOUT = ra_layout.SPEC_DOMAIN.binding_layout


# Keccak-f[1600], with lanes indexed x + 5*y; FIPS 202 SHA3-256 suffix 0x06.
_KECCAK_RC = (0x0000000000000001, 0x0000000000008082, 0x800000000000808a,
              0x8000000080008000, 0x000000000000808b, 0x0000000080000001,
              0x8000000080008081, 0x8000000000008009, 0x000000000000008a,
              0x0000000000000088, 0x0000000080008009, 0x000000008000000a,
              0x000000008000808b, 0x800000000000008b, 0x8000000000008089,
              0x8000000000008003, 0x8000000000008002, 0x8000000000000080,
              0x000000000000800a, 0x800000008000000a, 0x8000000080008081,
              0x8000000000008080, 0x0000000080000001, 0x8000000080008008)
_KECCAK_ROT = (0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43,
               25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14)


def sha3_256(message):
    mask = (1 << 64) - 1
    def rol(word, shift):
        return ((word << shift) | (word >> ((64 - shift) % 64))) & mask
    padded = bytearray(message) + b'\x06'
    padded.extend(bytes((-len(padded)) % 136))
    padded[-1] |= 0x80
    state = [0] * 25
    for offset in range(0, len(padded), 136):
        for i in range(17):
            state[i] ^= int.from_bytes(padded[offset+8*i:offset+8*i+8], 'little')
        for rc in _KECCAK_RC:
            columns = [state[x] ^ state[x+5] ^ state[x+10] ^ state[x+15] ^
                       state[x+20] for x in range(5)]
            lanes = [state[i] ^ columns[(i-1) % 5] ^
                     rol(columns[(i+1) % 5], 1) for i in range(25)]
            moved = [0] * 25
            for i in range(25):
                x, y = i % 5, i // 5
                moved[y + 5*((2*x + 3*y) % 5)] = rol(lanes[i], _KECCAK_ROT[i])
            state = [moved[i] ^ ((~moved[5*(i//5)+(i+1) % 5]) &
                     moved[5*(i//5)+(i+2) % 5]) for i in range(25)]
            state[0] ^= rc
    return b''.join(word.to_bytes(8, 'little') for word in state[:4])


def exact(value):
    value = Fraction(value)
    return {'numerator': str(value.numerator), 'denominator': str(value.denominator)}


def decimal(value, places=3):
    value = Fraction(value)
    with localcontext() as ctx:
        ctx.prec = 80
        return f'{Decimal(value.numerator) / Decimal(value.denominator):.{places}f}'


def security_bits(error, places=3):
    if not error:
        return 'infinity'
    with localcontext() as ctx:
        ctx.prec = 80
        result = ((Decimal(error.denominator).ln() - Decimal(error.numerator).ln()) /
                  Decimal(2).ln())
        return str(result.quantize(Decimal(1).scaleb(-places), rounding=ROUND_DOWN))


def ceil_log2(value):
    assert value >= 1
    return (value - 1).bit_length()


COST_MODEL_VERSION = 2

@lru_cache(None)
def expected_nonce_bytes(bits):
    """Conditional geometric-search LEB128 mean, rounded to 128 binary places.

    N is the least successful nonce, 0 <= N < 2**(g+7). The omitted
    exhaustion event is below exp(-128). The displayed rational differs
    from the conditional mean by at most 2**-128 byte.
    """
    if not bits:
        return Fraction(0)
    if not 1 <= bits <= MAX_GRINDING_BITS:
        raise ValueError("invalid grinding bits")
    with localcontext() as ctx:
        ctx.prec = 160
        q = 1 - Decimal(1) / Decimal(1 << bits)
        bound = 1 << (bits + 7)
        tail = q ** bound
        mean = Decimal(1)
        for threshold in (1 << (7*j) for j in range(1, 5)):
            if threshold < bound:
                mean += (q ** threshold - tail) / (1 - tail)
        scale = 1 << 128
        return Fraction(int(mean * scale), scale)


def nonce_bytes(bits):
    """Historical fixed-width fixture metric; v2 uses expected_nonce_bytes."""
    return (bits + 14) // 8 if bits else 0


@lru_cache(None)
def grinding_time(bits, threads=12):
    if bits == 0:
        return Fraction(0)
    scalar = CALL_OVERHEAD + (1 << bits) / RATE_SCALAR
    vector = (CALL_OVERHEAD + Fraction(16) /
              (1 - (1 - Fraction(1, 1 << bits))**16) / RATE_VECTOR)
    small = (CALL_OVERHEAD + Fraction(2) /
             (1 - (1 - Fraction(1, 1 << bits))**2) / RATE_SMALL2)
    if threads == 1:
        # The calibrated host search uses a physical two-lane serial batch.
        return small
    serial = min(scalar, vector, small)
    assert threads == 12
    pool = POOL_OVERHEAD + ((1 << bits) + 192) / RATE_POOL
    return min(serial, pool)


def grinding_time_exact(bits, threads=12):
    """Exact rational CPU model; totals are diagnostics and never admission rules."""
    return grinding_time(bits, threads)


def expected_hashes(bits):
    return sum(1 << g for g in bits if g)


def parameter_set(identifier):
    for parameters in PARAMETER_SETS:
        if parameters.id == identifier:
            return parameters
    raise ValueError('unsupported trace parameter set')


def registered_parameter_set(identifier):
    """A trace or auxiliary set (`ParameterSet::new` in whir/params.rs)."""
    for parameters in PARAMETER_SETS + AUXILIARY_PARAMETER_SETS:
        if parameters.id == identifier:
            return parameters
    raise ValueError('unregistered parameter set')


def static_rows_exponent(b, m):
    """b_s of rv64i, which has no ROM tail, so b_c = b (committed program 8.12)."""
    return 1 + max(b, m - 2)


def image_exponents(a):
    return range(IMAGE_EXPONENTS.start, min(IMAGE_EXPONENTS.stop, a))


Layout = namedtuple('Layout', 'w used_columns gap')


def layout_geometry(b, a, *, log_T=22, segments=()):
    """Shared balanced RAM/bytecode placement; no chunk straddles a sheet."""
    layout = ra_layout.choose_layout(b, a, log_T=log_T, segments=segments)
    assert len(layout.gaps) <= 1
    return Layout(8 + layout.p_t.bit_length() - 1, layout.used,
                  layout.gaps[0] if layout.gaps else None)


@lru_cache(None)
def admissible_layouts(t, w):
    ra_layout.check_trace_exponent(t)
    if w not in (8, 9) or not 1 <= t <= 40 - w:
        raise ValueError('unsupported trace dimensions')
    return tuple((b, a) for b in ra_layout.SPEC_DOMAIN.bytecode_exponents
                 for a in ra_layout.SPEC_DOMAIN.ram_exponents
                 if layout_geometry(b, a).w == w)


def front_end_entries(t, b, a, *, segments=(), chunk_rule=ra_layout.chunk_widths):
    ra_layout.check_trace_exponent(t)
    if chunk_rule is ra_layout.chunk_widths and segments:
        bytecode, ram = chunk_rule(b, a, log_T=t, segments=segments)
    else:
        if segments:
            raise ValueError('Rust fixture layouts have no families')
        # The native widths are independent of the trace exponent.
        bytecode, ram = chunk_rule(b, a)
    p_t, _, _ = ra_layout.trace_geometry(bytecode, ram)
    w = 8 + p_t.bit_length() - 1
    if chunk_rule is ra_layout.chunk_widths:
        admissible_layouts(t, w)
    elif not 1 <= t <= 40 - w:
        raise ValueError('unsupported implemented trace dimensions')
    d_b, d_a = len(bytecode), len(ram)
    m_F = ceil_log2(8 + d_b + d_a)
    batches = ((8 + t, 3), (ceil_log2(768 + (1 << w)), 2), (17, 2), (t, 5),
               (a + t, 3), (t, 4), (b, 2), (t, max(d_b + 1, d_a + 1, 2)))
    prefix = ([('vector', 8 + t, 8 + t), ('vector', m_F + t, m_F + t)] +
            [('rounds', count, degree) for count, degree in batches[:4]] +
            [('vector', a, a)] +
            [('rounds', *batches[4])])
    return prefix + [('rounds', count, degree) for count, degree in batches[5:]]


def front_end_plan_entries(t, b, a, m, *, segments=(), chunk_rule=ra_layout.chunk_widths, mirror=False):
    entries = front_end_entries(t, b, a, segments=segments, chunk_rule=chunk_rule)
    if m not in IMAGE_EXPONENTS:
        raise ValueError('m must be in 2..=26')
    if mirror:
        try:
            from scripts.binary_jolt_composition_bound import mirror_entries
        except ImportError:
            from binary_jolt_composition_bound import mirror_entries
        current = mirror_entries(entries)
        return (current[:6] + [('rounds', m, 2), ('vector', 8, 1)]
                + current[6:8] + [('vector', 8, 1), current[8]])
    return (entries[:8] + [('rounds', m, 2), ('vector', 8, 1)] +
            entries[8:10] + [('vector', 8, 1), entries[10]])


def front_end_plan(t, b, a, m, *, segments=(), chunk_rule=ra_layout.chunk_widths, mirror=False):
    schedule = front_end_plan_entries(t, b, a, m, segments=segments, chunk_rule=chunk_rule, mirror=mirror)
    entries = []
    for kind, size, L in schedule:
        bits = ceil_log2(L)
        entries.append({'kind': kind, 'len' if kind == 'vector' else 'count': size,
                        'bits': bits or None, 'L': L,
                        'interactive_error': exact(Fraction(L, 1 << 128)),
                        'per_query_error': exact(Fraction(L, 1 << (128 + bits)))})
    sites = []
    next_site = 0
    for entry_index, entry in enumerate(entries):
        for round_index in range(entry.get('count', 1)):
            sites.append(dict(entry, entry=entry_index,
                              round=round_index if entry['kind'] == 'rounds' else None,
                              site=next_site if entry['bits'] else None))
            if entry['bits']:
                next_site += 1
    return {'t': t, 'b': b, 'a': a, 'm': m, 'entries': entries, 'sites': sites,
            'nonce_count': sum(site['bits'] is not None for site in sites),
            'nonce_bytes': sum(nonce_bytes(site['bits'] or 0) for site in sites)}




class FrontEndCharge(namedtuple('FrontEndCharge', 'plan_seconds plan_nonce_bytes bits')):
    __slots__ = ()

    @property
    def seconds(self):
        return self.plan_seconds

    @property
    def nonce_bytes(self):
        return self.plan_nonce_bytes


@lru_cache(None)
def front_end_charge(t, b=BINDING_LAYOUT[0], a=BINDING_LAYOUT[1], m=IMAGE_EXPONENTS[-1], *, segments=(),
                     chunk_rule=ra_layout.chunk_widths):
    if m not in IMAGE_EXPONENTS:
        raise ValueError('m must be in 2..=26')
    bits = tuple(g for kind, size, L in front_end_entries(t, b, a, segments=segments, chunk_rule=chunk_rule)
                 for g in [ceil_log2(L)] * (size if kind == 'rounds' else 1))
    counts = Counter(bits)
    return FrontEndCharge(
        sum((count * grinding_time(g) for g, count in counts.items()), Fraction(0)),
        sum(count * nonce_bytes(g) for g, count in counts.items()),
        bits)


@lru_cache(None)
def expected_query_bytes(d, k, q):
    n = 1 << d
    leaves = n * (1 - Fraction(n - 1, n)**q)
    digests = sum(((1 << (d - h)) *
                   (Fraction(n - (1 << h), n)**q -
                    Fraction(n - (1 << (h + 1)), n)**q) for h in range(d)), Fraction(0))
    return {'leaves': leaves, 'digests': digests,
            'bytes': leaves * (1 << k) * 16 + 32 * digests}


@lru_cache(None)
def query_bytes(d, k, q, all_positions):
    """Expected opened bytes of one level's positions; an all-position level opens every leaf."""
    if all_positions:
        return Fraction((1 << d) * (1 << k) * 16)
    return expected_query_bytes(d, k, q)['bytes']


def predicate_vectors():
    seed = bytes(range(32))
    vectors = []
    for bits, accepts in ((1, True), (1, False), (8, True)):
        nonce = 0
        while True:
            digest = sha3_256(b'binary-jolt-pow-v1' + seed + bytes([bits]) +
                                    nonce.to_bytes(4, 'little'))
            actual = int.from_bytes(digest[:4], 'little') & ((1 << bits) - 1) == 0
            if actual == accepts:
                break
            nonce += 1
        vectors.append({'seed': seed.hex(), 'bits': bits, 'nonce': nonce,
                        'digest': digest.hex(), 'accepts': accepts})
    return vectors


def json_value(value):
    if isinstance(value, Fraction):
        return exact(value)
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    return value


def maximum_digests(d, q):
    height = ceil_log2(q)
    return q * (d - height) + (1 << height) - q


def front_end_summary(t, b, a, m=IMAGE_EXPONENTS[0]):
    entries = front_end_entries(t, b, a)
    charge = front_end_charge(t, b, a, m)
    counts = Counter(charge.bits)
    rounds = sum(size for kind, size, _ in entries if kind == 'rounds')
    degree_sum = sum(size * L for kind, size, L in entries if kind == 'rounds')
    return {'layout': {'t': t, 'b': b, 'a': a, 'm': m}, 'round_sites': rounds,
            'vector_sites': 3, 'sites': sum(counts.values()),
            'bits_distribution': dict(sorted(counts.items())),
            'nonce_width_distribution': dict(sorted(
                (width, sum(count for g, count in counts.items() if nonce_bytes(g) == width))
                for width in {nonce_bytes(g) for g in counts})),
            'nonce_bytes': charge.plan_nonce_bytes, 'charged_nonce_bytes': charge.nonce_bytes,
            'expected_ms': 1000 * charge.plan_seconds,
            'charged_expected_ms': 1000 * charge.seconds,
            'round_degree_sum': degree_sum,
            'wire_bytes': 16 * (degree_sum + 299 + (1 << layout_geometry(b, a).w) - 256)}


@lru_cache(None)
def binding_layout_summary():
    layouts = admissible_layouts(1, 8) + admissible_layouts(1, 9)
    rows = []
    for t in range(1, ra_layout.LOG_T_MAX + 1):
        worst = front_end_charge(t)
        for b, a in admissible_layouts(t, 8):
            charge = front_end_charge(t, b, a, image_exponents(a)[-1])
            assert charge.seconds <= worst.seconds, (t, b, a, 'binding time')
            assert charge.nonce_bytes <= worst.nonce_bytes, (t, b, a, 'binding bytes')
        reference_bytes = front_end_charge(t, 20, 20, IMAGE_EXPONENTS[0]).nonce_bytes
        assert max(layouts, key=lambda dimensions: front_end_charge(t, *dimensions).seconds) == BINDING_LAYOUT
        assert worst.nonce_bytes == 141 + 10 * t
        assert reference_bytes == 109 + 10 * t
        rows.append({'t': t, 'charged_binding_nonce_bytes': worst.nonce_bytes,
                     'charged_reference_nonce_bytes': reference_bytes,
                     'charged_binding_ms': 1000 * worst.seconds})
    trace_max = ra_layout.LOG_T_MAX
    return {'admitted_layouts': len(layouts), 'width_8_layouts': len(admissible_layouts(1, 8)),
            'width_9_layouts': len(admissible_layouts(1, 9)),
            'maximum_a': max(a for _, a in layouts),
            'maximum_round_degree': max(L for b, a in layouts
                                        for kind, _, L in front_end_entries(22, b, a)
                                        if kind == 'rounds'),
            'maximum_vector_length': max(max(a, 8 + trace_max,
                                            ceil_log2(8 + sum(map(len, ra_layout.chunk_widths(b, a)))) + trace_max)
                                         for b, a in layouts),
            'binding_layout': {'b': BINDING_LAYOUT[0], 'a': BINDING_LAYOUT[1], 'm': IMAGE_EXPONENTS[-1]}, 'per_t': rows}


def site_charge(bits):
    return (sum((grinding_time(g) for g in bits), Fraction(0)),
            sum((expected_nonce_bytes(g) for g in bits), Fraction(0)))


def johnson_rows():
    """The Johnson manifest rows (scripts/f128_johnson_committed.py, which imports this module)."""
    try:
        from scripts import f128_johnson_committed as rows
    except ImportError:
        import f128_johnson_committed as rows
    return rows


def trace_site_bits(log_rows):
    rows = johnson_rows()
    return rows.site_bits(rows.trace_row(log_rows))


def static_site_bits(b_s):
    rows = johnson_rows()
    return rows.site_bits(rows.static_row(b_s))


@lru_cache(None)
def mirror_front_end_bits(t, b, a):
    """Grinding bits of the native front end after the mirror change, site by site."""
    try:
        from scripts.binary_jolt_composition_bound import mirror_entries
    except ImportError:
        from binary_jolt_composition_bound import mirror_entries
    return tuple(g for kind, size, L in mirror_entries(front_end_entries(t, b, a))
                 for g in [ceil_log2(L)] * (size if kind == 'rounds' else 1))


@lru_cache(None)
def check():
    check_front_end()


def check_front_end():
    layouts = {(b, a): ra_layout.choose_layout(b, a)
               for b in ra_layout.SPEC_DOMAIN.bytecode_exponents
               for a in ra_layout.SPEC_DOMAIN.ram_exponents}
    assert len(layouts) == 784
    assert Counter(layout.p_t for layout in layouts.values()) == {1: 784}
    assert max(q.used for q in layouts.values()) == 256
    assert sum(q.used == 256 for q in layouts.values()) == 15
    for layout in layouts.values():
        d_b, d_a = len(layout.bytecode_widths), len(layout.ram_widths)
        assert d_b <= 9 and d_a <= 9 and d_b + d_a <= 18
        assert ceil_log2(8 + d_b + d_a) <= 5
        assert max(d_b, d_a) + 1 <= 10
        assert layout.p_c == layout.p_t == 1
        assert not layout.gaps and layout.used <= 256
    expected_widths = {
        (20, 20): ([4] * 5, [4] * 5),
        (20, 23): ([4] * 5, [4] * 5 + [3]),
        (18, 17): ([5, 5, 4, 4], [5, 4, 4, 4]),
        (24, 24): ([4, 4, 4, 3, 3, 3, 3], [4] * 6),
        (28, 32): ([4] + [3] * 8, [4] * 5 + [3] * 4),
        (24, 32): ([3] * 8, [4] * 5 + [3] * 4),
        (28, 28): ([4] + [3] * 8, [4] * 4 + [3] * 4),
    }
    for dimensions, expected in expected_widths.items():
        assert ra_layout.chunk_widths(*dimensions) == expected
    assert layouts[20, 20].used == 231
    assert max(sum((1 << bits) - 1 for bits in q.ram_widths) for q in layouts.values()) == 170
    assert max(8 + len(q.bytecode_widths) + len(q.ram_widths) for q in layouts.values()) == 26
    assert max(len(q.bytecode_widths) for q in layouts.values()) == 9
    assert max(len(q.ram_widths) for q in layouts.values()) == 9
    families = {n: ra_layout.choose_layout(20, 20, log_T=22, segments=(n + 8, n + 7))
                for n in range(23)}
    assert max(n for n, q in families.items() if q.p_c == 1) == 20
    assert (len(families[19].bytecode_widths), len(families[19].ram_widths)) == (6, 6)
    assert (len(families[20].bytecode_widths), len(families[20].ram_widths)) == (9, 8)
    assert (len(families[21].bytecode_widths), len(families[21].ram_widths), families[21].p_c) == (5, 5, 2)
    registered = PARAMETER_SETS + AUXILIARY_PARAMETER_SETS
    assert len({parameters.id for parameters in registered}) == len(registered)
    assert len({parameters.name for parameters in registered}) == len(registered)
    assert all(1 <= parameters.id <= 255 for parameters in registered)
    assert parameter_set(DEFAULT_SET_ID) == ParameterSet(1, 'r1-s1', 1, 1)
    parameter_set(DEFAULT_SET_ID)
    assert layout_geometry(24, 24) == Layout(8, 244, None)
    assert layout_geometry(28, 32) == Layout(8, 255, None)
    assert layout_geometry(22, 27) == Layout(8, 252, None)
    assert layout_geometry(24, 32) == Layout(8, 240, None)
    assert sha3_256(b'').hex() == \
        'a7ffc6f8bf1ed76651c14756a061d662f580ff4de43b49fa82d80a4b80f8434a'
    assert sha3_256(b'abc').hex() == \
        '3a985da74fe225b2045c172d6bd390bd855f086e3e9d525b46bfe24511431532'
    for message in (b'', b'abc', *(bytes(i % 256 for i in range(n))
                                    for n in (135, 136, 137, 271, 272, 273))):
        assert sha3_256(message) == hashlib.sha3_256(message).digest()
    for t in range(1, ra_layout.LOG_T_MAX + 1):
        assert all(0 <= g <= MAX_GRINDING_BITS and nonce_bytes(g) <= 4
                   for g in front_end_charge(t).bits)
    layouts = binding_layout_summary()
    assert layouts['admitted_layouts'] == 784
    assert layouts['width_8_layouts'] == 784
    assert layouts['width_9_layouts'] == 0
    assert layouts['maximum_a'] == 32
    assert layouts['maximum_round_degree'] == 10
    assert layouts['maximum_vector_length'] == 39
    reference = front_end_summary(22, 20, 20)
    assert reference['nonce_width_distribution'] == {1: 47, 2: 141}
    for vector in predicate_vectors():
        digest = sha3_256(b'binary-jolt-pow-v1' + bytes.fromhex(vector['seed']) +
                          bytes([vector['bits']]) + vector['nonce'].to_bytes(4, 'little'))
        assert digest.hex() == vector['digest']
        assert (int.from_bytes(digest[:4], 'little') & ((1 << vector['bits']) - 1) == 0) == vector['accepts']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--check', action='store_true')
    modes.add_argument('--plan-json', nargs=4, type=int, metavar=('t', 'b', 'a', 'm'))
    args = parser.parse_args()
    if args.check:
        check()
    else:
        print(json.dumps(json_value(front_end_plan(*args.plan_json)), indent=2))


if __name__ == '__main__':
    main()
