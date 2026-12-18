#!/usr/bin/env python3
"""Storage and all-trace bounds for the one-cycle carry-less and register-pair families."""
from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path
import sys

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import binary_jolt_configuration_counts as CONFIG
import binary_jolt_ra_layout as RA
import binary_jolt_segments_ledger as SEG
FAMILIES = ('clmul', 'gf')


def span_logs(capacity):
    """Log heights of the physical spans in rank order. Zero omits the type."""
    if type(capacity) is not int or not 0 <= capacity < 1 << 32:
        raise ValueError('capacity must fit u32')
    while capacity:
        log = capacity.bit_length() - 1
        yield log
        capacity ^= 1 << log


def capacity_layout(t, cl, gf, b=28, a=32):
    """Charge both capacities and choose one pointer width over their physical spans."""
    RA.check_trace_exponent(t)
    families = tuple((name, log) for name, cap in zip(FAMILIES, (cl, gf)) for log in span_logs(cap))
    if cl + gf > 1 << t:
        raise ValueError('binary capacities exceed trace length')
    return RA.choose_layout(b, a, log_T=t, families=families)


def least_calls(n):
    """Least declared capacity reaching the logical height 2^n."""
    return 0 if n is None else (1 if n == 0 else (1 << (n - 1)) + 1)

REFERENCE_LAYOUTS = ((20, 20), (28, 32))
FAMILY_SETS = (('none', ()), ('CL', (0,)), ('GF', (1,)), ('CL+GF', (0, 1)))
BUILDERS = (SEG.clmul_segments, SEG.gf_segments)


@lru_cache(None)
def layout(t, vector, b=28, a=32, fixed=False):
    families = tuple((name, n) for name, n in zip(FAMILIES, vector) if n is not None)
    return RA.choose_layout(b, a, log_T=t, families=families,
                            d_ptr=(t + 4) // 5 if fixed and families else None)

def next_capacity(n):
    return 0 if n is None else n + 1


def call_cycles(vector):
    return sum(map(least_calls, vector))


def padded_vectors(t, members=(0, 1), *, maximal=False, fixed=()):
    """Reachable log heights, or their coordinatewise maximal frontier.

    Only height-dependent costs can use the least charge per height.
    Use capacity_layout for the physical placement of a particular declaration.
    """
    members = tuple(members)
    budget = 1 << t
    vector = [None] * 2
    for j, n in fixed:
        vector[j] = n
        budget -= least_calls(n)
    if budget < 0:
        return

    def visit(i, remaining):
        if i == len(members):
            result = tuple(vector)
            if not maximal or all(
                    least_calls(next_capacity(vector[j])) - least_calls(vector[j]) > remaining
                    for j in members):
                yield result
            return
        j = members[i]
        options = [None] + [n for n in range(t + 1) if least_calls(n) <= remaining]
        if maximal and i == len(members) - 1:
            options = options[-1:]
        for n in options:
            vector[j] = n
            yield from visit(i + 1, remaining - least_calls(n))
        vector[j] = None

    yield from visit(0, budget)


def usual_capacity(t, members, b, a, fixed=False):
    """Largest common padding exponent fitting all present families in sheet 0."""
    if not members:
        return None
    for n in range(t, -1, -1):
        vector = tuple(n if i in members else None for i in range(2))
        if layout(t, vector, b, a, fixed).p_c == 1:
            return n
    return None


def configuration_set(configuration):
    indices = tuple(i for i, addon in ((0, 'zbc'), (1, 'xgf128'))
                    if configuration.has(addon))
    return next(name for name, members in FAMILY_SETS if members == indices)


@lru_cache(None)
def guarantees():
    """Largest all-trace exponent certified for the binary-family geometry."""
    out = {}
    for name, members in FAMILY_SETS:
        guarantee = 0
        for t in range(1, RA.LOG_T_MAX + 1):
            pc, _, _ = worst_case(t, members)
            if t + pc.bit_length() - 1 > RA.MAX_LOG_ROWS:
                break
            guarantee = t
        out[name] = guarantee
    return out


def per_call_bits(t, d_ptr):
    """Committed bits per padded binary record."""
    return tuple(sum(1 << exponent for _, exponent in builder(t, 0, d_ptr=d_ptr))
                 for builder in BUILDERS)


def never_worse(t, vector, b, a):
    selected, fixed = layout(t, vector, b, a), layout(t, vector, b, a, True)
    # Lexicographic comparison is the policy: fewer sheets can justify a larger
    # read-address suffix. At equal sheet counts the suffix cannot worsen.
    assert selected.key <= fixed.key, (t, vector, b, a, selected, fixed)
    assert selected.p_c <= fixed.p_c
    return selected.p_c


def compress_rows(rows):
    """Coalesce consecutive exponents with identical table values."""
    out = []
    start = end = None
    previous = None
    for t, values in rows:
        if previous == values and end is not None and t == end + 1:
            end = t
            continue
        if start is not None:
            out.append((str(start) if start == end else f'{start}–{end}', previous))
        start = end = t
        previous = values
    if start is not None:
        out.append((str(start) if start == end else f'{start}–{end}', previous))
    return out


@lru_cache(None)
def maximal_model_vectors(t, members):
    return tuple(padded_vectors(t, members, maximal=True))


@lru_cache(None)
def worst_case(t, members, b=28, a=32, fixed=False):
    best = None
    for vector in maximal_model_vectors(t, members):
        chosen = layout(t, vector, b, a, fixed)
        if not fixed:
            never_worse(t, vector, b, a)
        rank = (chosen.p_c, sum((1 << n) if n is not None else 0 for n in vector),
                tuple(-1 if n is None else n for n in vector))
        if best is None or rank > best[0]:
            best = (rank, vector, chosen)
    assert best is not None
    return best[2].p_c, best[1], best[2].d_ptr


def monotonicity_check(max_t=14):
    """Check every feasible capacity edge and frontier maximum at both layouts."""
    vectors = edges = 0
    for t in range(1, max_t + 1):
        budget = 1 << t
        for b, a in REFERENCE_LAYOUTS:
            maximum = {members: 0 for _, members in FAMILY_SETS}
            for vector in padded_vectors(t):
                actual = never_worse(t, vector, b, a)
                vectors += 1
                used = call_cycles(vector)
                for i in range(len(FAMILIES)):
                    next_n = next_capacity(vector[i])
                    extra = least_calls(next_n) - least_calls(vector[i])
                    if used + extra <= budget:
                        grown = vector[:i] + (next_n,) + vector[i + 1:]
                        assert actual <= layout(t, grown, b, a).p_c, (
                            'capacity monotonicity', t, vector, grown, b, a)
                        edges += 1
                for members in maximum:
                    if all(n is None or i in members for i, n in enumerate(vector)):
                        maximum[members] = max(maximum[members], actual)
            for members, exact in maximum.items():
                assert worst_case(t, members, b, a)[0] == exact, (
                    'exhaustive frontier maximum', t, members, b, a, exact)
    return vectors, edges


def all_layouts_check():
    """The corner prefix bounds every admitted layout and every binary frontier."""
    corner_used = min(candidate.used for candidate in RA._candidates(28, 32))
    assert corner_used == 201
    admitted = tuple((b, a) for b in RA.SPEC_DOMAIN.bytecode_exponents
                     for a in RA.SPEC_DOMAIN.ram_exponents)
    for b, a in admitted:
        candidates = RA._candidates(b, a)
        assert all(candidate.p_t == 1 and not candidate.gaps for candidate in candidates)
        assert min(candidate.used for candidate in candidates) <= corner_used
    count = 0
    for t in range(1, RA.LOG_T_MAX + 1):
        witnesses = {}
        for _, members in FAMILY_SETS:
            pc, vector, _ = worst_case(t, members)
            witnesses[vector] = max(pc, witnesses.get(vector, 0))
        for vector, bound in witnesses.items():
            for b, a in admitted:
                chosen = never_worse(t, vector, b, a)
                assert chosen <= bound, (t, vector, b, a, chosen, bound)
                count += 1
    return count


def table_vectors_check():
    cl_d = (7, 7, 8, 8, 9, 10, 11, 12, 6, 6, 6, 7)
    for index, t in enumerate(range(20, RA.LOG_T_MAX + 1)):
        fixed = (384, 576) if t in (21, 22) else (512, 704)
        assert per_call_bits(t, (t + 4) // 5) == fixed
        cl = layout(t, (t, None), 20, 20)
        gf = layout(t, (None, t), 20, 20)
        assert (cl.d_ptr, cl.p_c, per_call_bits(t, cl.d_ptr)[0]) == (
            cl_d[index], 2 if t <= 27 else 4, 320 if t <= 27 else 512)
        assert (gf.d_ptr, gf.p_c, per_call_bits(t, gf.d_ptr)[1]) == ((t + 4) // 5, 4, fixed[1])
        for b, a in REFERENCE_LAYOUTS:
            expected = (-2, -3, -3 if t <= 27 else -4) if b == 20 else (-3, -4, -4 if t <= 27 else -5)
            actual = tuple(usual_capacity(t, members, b, a) - t for _, members in FAMILY_SETS[1:])
            assert actual == expected, (t, b, a, actual, expected)
    for t in range(1, RA.LOG_T_MAX + 1):
        expected = (1, 2 if t <= 14 else 4, 4, 4)
        actual = tuple(worst_case(t, members)[0] for _, members in FAMILY_SETS)
        assert actual == expected, (t, actual, expected)
    assert tuple(guarantees().values()) == (31, 30, 30, 30)
    for configuration in CONFIG.CONFIGURATIONS:
        if configuration.has('xkeccak'):
            continue
        name = configuration_set(configuration)
        bound = guarantees()[name]
        if bound == RA.LOG_T_MAX:
            continue
        members = next(members for set_name, members in FAMILY_SETS if set_name == name)
        _, vector, _ = worst_case(bound + 1, members)
        chosen = layout(bound + 1, vector, configuration.b_max, 32)
        assert bound + 1 + chosen.p_c.bit_length() - 1 > RA.MAX_LOG_ROWS, (
            'sizing-model limit', configuration.name, bound, vector, chosen)


def tables():
    lines = ['Fixed candidate bits per padded record, d₀ = ⌈log T/5⌉.',
             '| log T | d₀ | CL bits | GF bits |', '|---|---:|---:|---:|']
    rows = [(t, ((t + 4) // 5, *per_call_bits(t, (t + 4) // 5)))
            for t in range(20, RA.LOG_T_MAX + 1)]
    for t, values in compress_rows(rows):
        lines.append('| ' + ' | '.join(map(str, (t, *values))) + ' |')
    lines += ['', 'Selected standalone full-trace families at (20,20).',
              '| log T | CL d (n=log T) | CL bits | CL P_C | GF d (n=log T) | GF bits | GF P_C |',
              '|---|---:|---:|---:|---:|---:|---:|']
    rows = []
    for t in range(20, RA.LOG_T_MAX + 1):
        cl = layout(t, (t, None), 20, 20)
        gf = layout(t, (None, t), 20, 20)
        rows.append((t, (cl.d_ptr, per_call_bits(t, cl.d_ptr)[0], cl.p_c,
                         gf.d_ptr, per_call_bits(t, gf.d_ptr)[1], gf.p_c)))
    for t, values in compress_rows(rows):
        lines.append('| ' + ' | '.join(map(str, (t, *values))) + ' |')
    lines += ['', 'One-sheet capacity n − log T, all set members at n. An omitted value means no family or no fit.',
              '| layout | log T | ' + ' | '.join(name for name, _ in FAMILY_SETS) + ' |',
              '|---|---|' + '---:|' * len(FAMILY_SETS)]
    for b, a in REFERENCE_LAYOUTS:
        rows = []
        for t in range(20, RA.LOG_T_MAX + 1):
            values = tuple('omitted' if not members or (n := usual_capacity(t, members, b, a)) is None
                           else n - t for _, members in FAMILY_SETS)
            rows.append((t, values))
        for t, values in compress_rows(rows):
            lines.append('| ' + ' | '.join(map(str, (f'({b}, {a})', t, *values))) + ' |')
    lines += ['', 'Worst-case sheet counts at the corner layout (28,32).',
              '| log T | ' + ' | '.join(name for name, _ in FAMILY_SETS) + ' |',
              '|---|' + '---:|' * len(FAMILY_SETS)]
    rows = [(t, tuple(worst_case(t, members)[0] for _, members in FAMILY_SETS))
            for t in range(1, RA.LOG_T_MAX + 1)]
    for t, values in compress_rows(rows):
        lines.append('| ' + ' | '.join(map(str, (t, *values))) + ' |')
    guaranteed = guarantees()
    lines += ['', '| family set | guaranteed log T | limiting witness (CL, GF) |',
              '|---|---:|---|']
    for name, members in FAMILY_SETS:
        if guaranteed[name] == RA.LOG_T_MAX:
            witness = 'trace cap'
        else:
            t = guaranteed[name] + 1
            _, vector, _ = worst_case(t, members)
            witness = f'{vector} at {t}'
        lines.append(f'| {name} | {guaranteed[name]} | {witness} |')
    lines += ['', '| configuration | family set | guaranteed log T |', '|---|---|---:|']
    for configuration in CONFIG.CONFIGURATIONS:
        if configuration.has('m'):
            continue
        name = configuration_set(configuration)
        bound = 'none (Keccak unsized)' if configuration.has('xkeccak') else guaranteed[name]
        lines.append(f'| `{configuration.name}` | {name} | {bound} |')
    return '\n'.join(lines)


def check():
    assert per_call_bits(22, 5) == (384, 576)
    assert per_call_bits(22, 8) == (320, 512)
    for t, d, offsets, indicator in (
            (22, 5, (32, 64, 16, 96, 112), 112),
            (22, 8, (8, 16, 24, 32, 40, 48, 4, 56), 56),
            (31, 7, (32, 64, 96, 16, 128, 144, 160), 160),
            (31, 9, (16, 32, 48, 64, 8, 80, 88, 96, 104), 104)):
        columns, _ = SEG.aux_layout(3, t, d_ptr=d)
        assert tuple(columns[f'e_{i}'][0] for i in range(d)) == offsets
        assert SEG.indicator_bits(t, d_ptr=d) == indicator
    attained = layout(27, (24, None), 20, 20)
    assert (attained.d_ptr, attained.p_c) == (12, 1)
    table_vectors_check()
    print('PASS: exhaustive capacities, feasible neighbors and frontier maxima', monotonicity_check())
    print('PASS: binary family sizing, padding, sheets-first comparison', guarantees())
    print('PASS: all-layout prefix dominance', all_layouts_check())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--table', action='store_true')
    args = parser.parse_args()
    if args.check or not args.table:
        check()
    if args.table:
        print(tables())


if __name__ == '__main__':
    main()
