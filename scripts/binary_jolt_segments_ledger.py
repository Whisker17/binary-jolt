#!/usr/bin/env python3
"""Binary-family geometry, allocation, and exact Phase 2 composition checks."""
from __future__ import annotations

import argparse
import importlib.util
import sys
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

try:
    from scripts.binary_jolt_ra_layout import LOG_T_MAX, SPEC_DOMAIN, balanced_widths
except ImportError:
    from binary_jolt_ra_layout import LOG_T_MAX, SPEC_DOMAIN, balanced_widths

SCRIPTS = Path(__file__).resolve().parent

H = 1 << 128
E = H
TARGET = Fraction(1, 1 << 128)


def load_analysis(path):
    spec = importlib.util.spec_from_file_location('rv64i_grinding_ledger', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def us(seconds):
    return f'{float(seconds * 10**6):.6f}'


def ceil_log2(value):
    assert value >= 1
    return (value - 1).bit_length()


# ---------------------------------------------------------------- reproduction

def static_exponent(L, D, b, m):
    """b_s of the configuration D (a Configuration of scripts/binary_jolt_configuration_counts.py)
    or, with D = None, of rv64i."""
    return L.static_rows_exponent(b, m) if D is None else D.static_rows_exponent(b, m)


def in_domain(D, b, a):
    return a >= 5 if D is None else (b <= D.B_MAX and a >= D.A_MIN)


def front_end_monotone(L):
    """plan_seconds of front_end_charge(t, b, a) is nondecreasing in t for every layout.

    Checked over a >= 5, a superset of the admitted a >= 6 domain."""
    for b in SPEC_DOMAIN.bytecode_exponents:
        for a in SPEC_DOMAIN.ram_exponents:
            w = L.layout_geometry(b, a).w
            previous = None
            for t in range(1, min(LOG_T_MAX, 40 - w) + 1):
                now = L.front_end_charge(t, b, a).plan_seconds
                now_bytes = L.front_end_charge(t, b, a).plan_nonce_bytes
                if previous is not None:
                    assert now >= previous[0] and now_bytes >= previous[1], (t, b, a)
                previous = (now, now_bytes)
    return True


# ---------------------------------------------------------------- allocator

def spare_columns(L, b, a, *, log_T=22, segments=(), layout=None):
    """Columns outside O in sheet 0: [used, 256)."""
    exponents = tuple(s for _, s in segments)
    if layout is None:
        w, used, gap = L.layout_geometry(b, a, log_T=log_T, segments=exponents)
        gaps = (gap,) if gap else ()
    else:
        w, used, gaps = 8 + layout.p_t.bit_length() - 1, layout.used, layout.gaps
    spare = set(range(used, 1 << w))
    for gap in gaps:
        spare |= set(range(*gap))
    return w, sorted(spare)


def aligned_runs(columns):
    """Greedy maximal aligned power-of-two intervals of a sorted column set, inside sheets."""
    out, present, i = [], set(columns), 0
    while i < len(columns):
        c = columns[i]
        k = 0
        while (c % (1 << (k + 1)) == 0 and (c >> 8) == ((c + (1 << (k + 1)) - 1) >> 8)
               and all(c + j in present for j in range(1 << (k + 1)))):
            k += 1
        out.append((c, k))
        i += 1 << k
    return out


def place(L, t, b, a, segments, *, layout=None):
    """segments: list of (name, s) in key order. Returns (w_C, placements, initial free list).

    A rectangle is (column offset, row offset, k, r): 2^k columns by 2^r rows.
    """
    w_t, spare = spare_columns(L, b, a, log_T=t, segments=segments, layout=layout)
    T = 1 << t
    sheets = 1 << (w_t - 8)
    free = [((c & 255), (c >> 8) * T, k, t) for c, k in aligned_runs(spare)]
    initial = list(free)
    placed = []
    order = sorted(enumerate(segments), key=lambda item: (-item[1][1], item[0]))
    for _, (name, s) in order:
        while not [rect for rect in free if rect[2] + rect[3] >= s]:
            if t + (8 + sheets.bit_length() - 1) + 1 > 40:
                raise ValueError('RowExponentTooLarge')
            free.append((0, sheets * T, 8, t + sheets.bit_length() - 1))
            sheets *= 2
        fits = [rect for rect in free if rect[2] + rect[3] >= s]
        c0, r0, k, r = min(fits, key=lambda q: (-q[2], q[2] + q[3], q[1], q[0]))
        free.remove((c0, r0, k, r))
        kw = min(s, k)
        hs = s - kw
        while r > hs:
            r -= 1
            free.append((c0, r0 + (1 << r), k, r))
        while k > kw:
            k -= 1
            free.append((c0 + (1 << k), r0, k, r))
        placed.append((name, s, c0, r0, kw, hs))
    return 8 + sheets.bit_length() - 1, placed, initial


# Largest n with w_C = 8 at (t, b, a) = (22, 20, 20), computed by place() and asserted.
CL_FIT, GF_FIT, BOTH_FIT = 20, 19, 19


def allocator_examples(L):
    out = {}
    t = 22
    T = 1 << t
    w, _, initial = place(L, t, 20, 20, [])
    assert sorted((c, k) for c, _, k, _ in initial) == [(231, 0), (232, 3), (240, 4)]
    out['reference spare rectangles (offset, log width)'] = sorted((c, k) for c, _, k, _ in initial)
    # Coupled layout reserves a 64-wide rectangle for a 512-bit record table at N = T/8.
    assert place(L, t, 20, 20, [('m', (t - 3) + 9)])[0] == 8
    assert place(L, t, 20, 20, [('m', (t - 2) + 9)])[0] == 9
    # Aux groups with the one-hot pointer: c_aux = 7 at t = 22 (3 flags and 112 indicator bits).
    assert chunk_widths(22) == [5, 5, 4, 4, 4] and indicator_bits(22) == 112
    assert chunk_widths(31) == [5, 5, 5, 4, 4, 4, 4] and indicator_bits(31) == 160
    assert aux_layout(3, 22)[1] == 7 and aux_layout(3, 31)[1] == 8
    def selected_segments(families):
        layout = L.ra_layout.choose_layout(20, 20, log_T=t, families=families)
        builders = {'clmul': clmul_segments, 'gf': gf_segments}
        segments = [segment for name, n in families
                    for segment in builders[name](t, n, d_ptr=layout.d_ptr)]
        return layout, segments

    cl_fit = max(n for n in range(0, t + 1)
                 if selected_segments((('clmul', n),))[0].p_c == 1)
    assert cl_fit == CL_FIT
    for n, counts, pointer, sheets in ((19, (6, 5), 8, 1), (20, (7, 7), 8, 1),
                                       (21, (5, 5), 5, 2)):
        layout, _ = selected_segments((('clmul', n),))
        assert (len(layout.bytecode_widths), len(layout.ram_widths)) == counts
        assert (layout.d_ptr, layout.p_c) == (pointer, sheets)
    out['CLMUL at (22,20,20): largest n with w_C = 8'] = cl_fit
    for n in (cl_fit, cl_fit + 1):
        _, segments = selected_segments((('clmul', n),))
        out[f'CLMUL n = {n} placement'] = place(L, t, 20, 20, segments)[:2]
    gf_fit = max(n for n in range(0, t + 1)
                 if selected_segments((('gf', n),))[0].p_c == 1)
    assert gf_fit == GF_FIT
    out['GF pair at (22,20,20): largest n with w_C = 8'] = gf_fit
    for n in (gf_fit, gf_fit + 1):
        _, segments = selected_segments((('gf', n),))
        out[f'GF pair n = {n} placement'] = place(L, t, 20, 20, segments)[:2]
    # GfMultiply = 1 precedes CarrylessMultiply = 4 when segment sizes tie.
    both_fit = max(n for n in range(0, t + 1)
                   if selected_segments((('gf', n), ('clmul', n)))[0].p_c == 1)
    assert both_fit == BOTH_FIT
    _, segments = selected_segments((('gf', both_fit), ('clmul', both_fit)))
    w_both, placed_both, _ = place(L, t, 20, 20, segments)
    out[f'both families at n = {both_fit} each'] = (w_both, placed_both)
    # Narrow bytecode chunks leave one spare trace column for a 128-bit segment.
    assert L.layout_geometry(28, 32, log_T=t, segments=(7,)).used_columns == 255
    w8, placed, _ = place(L, t, 28, 32, [('x', 7)])
    assert w8 == 8 and placed == [('x', 7, 255, 0, 0, 7)]
    out['(28,32), one 128-bit segment'] = (w8, placed)
    # Generic 512-bit record table, one segment of s = t + 9 at the reference: w_C = 10,
    # sheets 2-3. It is not an RV64M family; the tool has no RV64M descriptor.
    w10, placed, _ = place(L, t, 20, 20, [('records512', t + 9)])
    assert w10 == 10 and placed == [('records512', t + 9, 0, 2 * T, 8, t + 1)]
    out['generic 512-bit record table at reference'] = (w10, placed)
    # Disjointness of every placement with O and with each other, over a sweep.
    for b, a in ((20, 20), (24, 24), (28, 32), (24, 32), (1, 6)):
        for segs in ([('a', 20), ('b', 17), ('c', 8)], [('a', 30), ('b', 30)], [('a', 3)] * 5):
            w_c, placed, _ = place(L, t, b, a, segs)
            occupied = set()
            w_t, used, gap = L.layout_geometry(b, a, log_T=t,
                                                  segments=tuple(s for _, s in segs))
            sheets_t = 1 << (w_t - 8)
            for y in range(used):
                if gap and gap[0] <= y < gap[1]:
                    continue
                occupied.add(((y & 255), y >> 8, None))
            cells = []
            for _, s, c0, r0, kw, hs in placed:
                cells.append((c0, r0, kw, hs))
                assert c0 % (1 << kw) == 0 and r0 % (1 << hs) == 0
            for i, (c0, r0, kw, hs) in enumerate(cells):
                # against O: a rectangle in a trace sheet must avoid occupied columns
                sheet = r0 >> t
                if sheet < sheets_t:
                    for col in range(c0, c0 + (1 << kw)):
                        assert (col, sheet, None) not in occupied, (b, a, segs)
                for c1, r1, k1, h1 in cells[i + 1:]:
                    cols = c0 < c1 + (1 << k1) and c1 < c0 + (1 << kw)
                    rows = r0 < r1 + (1 << h1) and r1 < r0 + (1 << hs)
                    assert not (cols and rows), (b, a, segs)
    out['disjointness sweep'] = 'passed'
    return out


# ---------------------------------------------------------------- Phase 2 rows

CHUNK_WIDTH = 5        # pointer chunk width c of precompiles §4: d = ceil(t / c) chunks


def chunk_widths(t, c=CHUNK_WIDTH, *, d_ptr=None):
    """Widths of the d = ceil(t / c) pointer chunks, floor(t / d) or ceil(t / d), summing to t.
    Chunk 0 holds the lowest bits of sigma; the wider chunks are the low ones."""
    d = -(-t // c) if d_ptr is None else d_ptr
    if not -(-t // CHUNK_WIDTH) <= d <= min(12, t):
        raise ValueError('unsupported pointer chunk count')
    return balanced_widths(t, d)


def indicator_bits(t, *, d_ptr=None):
    """Committed indicator bits per record: full arrays, 2^w per chunk, no implicit digit."""
    return sum(1 << w for w in chunk_widths(t, d_ptr=d_ptr))


def mirror_degree(t, *, d_ptr=None):
    """Degree 2 w_max of the pointer's mirror test A_u (bar A)_u + c_u in the widest chunk's
    coordinates of r_3 (precompiles §6, Lemma M). It has no draw of its own: each coordinate
    has degree 2 in the router.cycles round that draws it."""
    return 2 * max(chunk_widths(t, d_ptr=d_ptr))


@lru_cache(None)
def aux_layout(scalars, t, *, d_ptr=None):
    """Pack the flags and pointer indicators into aligned column spans."""
    used = set(range(scalars))
    cols = {'scalars': (0, scalars)}
    widths = chunk_widths(t, d_ptr=d_ptr)
    for i in sorted(range(len(widths)), key=lambda i: (-widths[i], i)):
        size = 1 << widths[i]
        c0 = 0
        while any(x in used for x in range(c0, c0 + size)):
            c0 += size
        used |= set(range(c0, c0 + size))
        cols[f'e_{i}'] = (c0, size)
    return cols, ceil_log2(max(used) + 1)


def clmul_family(t, n, *, d_ptr=None):
    """CarrylessMultiply = 4: CLMUL, CLMULH, CLMULR; one slot. Aux holds 3 flags and the
    pointer's indicator chunks."""
    c_aux = aux_layout(3, t, d_ptr=d_ptr)[1]
    return {'name': 'clmul', 'd_ptr': d_ptr, 'n': n, 's_slot': 0, 'pulls_inc': True, 'segments': [n + 8, n + c_aux]}


def clmul_segments(t, n, *, d_ptr=None):
    """Allocator input of a present carry-less family: words s = n + 8, aux s = n + c_aux."""
    if n is None:
        return []
    words, aux = clmul_family(t, n, d_ptr=d_ptr)['segments']
    return [('clmul.words', words), ('clmul.aux', aux)]


def gf_family(t, n, *, d_ptr=None):
    """GfMultiply = 1: FMUL128, FMACC128, FHORNER128 on register pairs, one pointer per call.
    The record has no slot coordinate and stores its seven source words in groups ab
    s = n + 8 (words 0-3), p s = n + 7 (words 4-5) and w6 s = n + 6 (word 6, 64 columns), plus
    aux per call (3 flags and the indicator chunks) s = n + c_aux."""
    c_aux = aux_layout(3, t, d_ptr=d_ptr)[1]
    words = [n + 8, n + 7, n + 6]
    return {'name': 'gf', 'd_ptr': d_ptr, 'n': n, 's_slot': 0, 'pulls_inc': True,
            'segments': words + [n + c_aux]}


def gf_segments(t, n, *, d_ptr=None):
    """Allocator input of a present register-pair family."""
    if n is None:
        return []
    names = ('gf.ab', 'gf.p', 'gf.w6', 'gf.aux')
    return list(zip(names, gf_family(t, n, d_ptr=d_ptr)['segments']))


def record_degree(family, t):
    """Degree of the binary-family pointer, equality factor, and flag."""
    return len(chunk_widths(t, d_ptr=family.get('d_ptr'))) + 2


def record_check_degrees(t, present, *, degree_of=record_degree, slot_degree=3):
    """Per-round degree of RecordCheck: members on tail windows with the stated slot degree."""
    m_max = max(f['n'] + f['s_slot'] for f in present)
    degrees = []
    for r in range(m_max):
        degree = 0
        for f in present:
            local = r - (m_max - f['n'] - f['s_slot'])
            if local < 0:
                continue
            degree = max(degree, slot_degree if local < f['s_slot'] else degree_of(f, t))
        degrees.append(degree)
    return degrees


def link_degree(t, present):
    """L_link = max_P (m_P + 1) of the link phase over the present families (precompiles §8).
    Coverage draws no point: it is checked at router.cycles' endpoint r_3 (precompiles §4), so
    log T is no term. The mirror test draws nothing at the link: its degree in the pointer part
    of r_link_P is at most n_P, below m_P + 1. 0 when no family is present: there is no link
    phase."""
    terms = [0]
    for f in present:
        if f['n'] is None:
            continue
        terms.append(f['n'] + f['s_slot'] + 1)
    return max(terms)


def cover(placed, log_rows):
    """Number of variables of the smallest subcube of the table holding every placed rectangle:
    the SegmentReduce member's rounds s_R (segments §5). The table has 8 column bits, then
    log_rows row bits; a rectangle fixes column bits k_w .. 8 and row bits h .. log_rows."""
    if not placed:
        return None
    fixed = None
    for _, _, c0, r0, kw, hs in placed:
        f = {i: (c0 >> i) & 1 for i in range(kw, 8)}
        f.update({8 + i: (r0 >> i) & 1 for i in range(hs, log_rows)})
        fixed = f if fixed is None else {k: v for k, v in fixed.items() if f.get(k) == v}
    return 8 + log_rows - len(fixed)


def phase2_rows(t, families, s_reduce=None, *, degree_of=record_degree):
    """Rows of the Phase 2 schedule for the key families, in transcript order.

    Each row: (name, count, error, bits). error is the interactive error of one phase;
    bits its grinding site (0: no site). s_reduce is SegmentReduce's round count s_R, the
    cover of the placed segments (cover()); it is required when a family is present.
    """
    rows = []
    present = [f for f in families if f['n'] is not None]
    if present:
        L_link = link_degree(t, present)
        rows.append(('link phase: alpha_P, r_link_P', 1, Fraction(L_link, H), ceil_log2(L_link)))
    if any(f.get('pulls_inc') for f in present):
        rows.append(('BitsReduction: IncLink joins the rho_B phase', 1, Fraction(1, H), 0))
    if present:
        rows.append(('RecordCheck stage draws', 1, Fraction(1, H), 0))
        rows.append(('RecordCheck batching coefficients', 1, Fraction(1, H), 0))
        degrees = record_check_degrees(t, present, degree_of=degree_of)
        i = 0
        while i < len(degrees):
            j = i
            while j < len(degrees) and degrees[j] == degrees[i]:
                j += 1
            rows.append(('RecordCheck round, degree %d' % degrees[i], j - i, Fraction(degrees[i], H), ceil_log2(degrees[i])))
            i = j
        assert s_reduce is not None, 'SegmentReduce rounds s_R are required with a present family'
        rows.append(('SegmentReduce member coefficients gamma', 1, Fraction(1, H), 0))
        rows.append(('SegmentReduce batching coefficients', 1, Fraction(1, H), 0))
        rows.append(('SegmentReduce round, degree 2', s_reduce, Fraction(2, H), 1))
        rows.append(('k-claim bridges alpha_1..alpha_k, one phase', 1, Fraction(127, E), 7))
        rows.append(('k-claim batching lambda, k = 2', 1, Fraction(1, E), 0))
    for name, count, error, bits in rows:
        assert error / (1 << bits) <= TARGET, (name, error, bits)
    return rows


def sixth_category(L, rows):
    seconds = Fraction(0)
    nonce = 0
    sites = 0
    for name, count, _, bits in rows:
        # The UD baseline already pays the joint degree-127 bridge site.
        if bits and not name.startswith('k-claim bridges'):
            seconds += count * L.grinding_time(bits)
            nonce += count * L.nonce_bytes(bits)
            sites += count
    return sites, seconds, nonce


def phase2_front_phases(t, families, s_reduce=None):
    """(name, g, error) phases of Phase 2, split at the two insertion points."""
    rows = phase2_rows(t, families, s_reduce)
    link, tail = [], []
    for name, count, error, bits in rows:
        if name.startswith('link phase'):
            link += [('seed link', 0, Fraction(0)), (name, bits, error)]
        elif name.startswith('BitsReduction') or name.startswith('k-claim'):
            continue
        else:
            for _ in range(count):
                if bits:
                    tail.append((name + ' seed', 0, Fraction(0)))
                tail.append((name, bits, error))
    return link, tail


def committed_log_rows(L, t, b, a, segments):
    """log_rows = t + w_C - 8 with w_C from the allocator; rejects inputs outside the schedules."""
    w_c = place(L, t, b, a, segments)[0]
    log_rows = t + w_c - 8
    if log_rows > 32:
        raise ValueError(f'RowExponentTooLarge: log_rows {log_rows} at {(t, b, a)}')
    return w_c, log_rows


def committed_placement(L, t, b, a, segments):
    """(w_C, log_rows, s_R): the committed geometry and SegmentReduce's rounds, the cover of the
    placed segments (None without segments)."""
    w_c, placed, _ = place(L, t, b, a, segments)
    log_rows = t + w_c - 8
    if log_rows > 32:
        raise ValueError(f'RowExponentTooLarge: log_rows {log_rows} at {(t, b, a)}')
    return w_c, log_rows, cover(placed, log_rows)


def load_configurations(path):
    spec = importlib.util.spec_from_file_location('binary_jolt_configuration_counts', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def composite(C, L, t, b, a, m, families, segments, D=None):
    """F_V and kappa_avg of the version 2 schedule with Phase 2 inserted, and without.

    D is a Configuration of scripts/binary_jolt_configuration_counts.py. Every configuration
    uses one static sheet, no pi_S phase and b_s = 1 + max(b, m - 2), as with D = None.
    The configuration selects the front end, including capture rounds under zicclsm.
    The baseline opens at
    t + w_T - 8. With Phase 2 the commit, trace opening and static opening use
    log_rows = t + w_C - 8 from the allocator.
    """
    w_t = L.layout_geometry(b, a).w
    if D is None:
        before, after = C.front_end_segments(t, b, a, True)
        b_s = L.static_rows_exponent(b, m)
    else:
        assert b <= D.B_MAX and a >= D.A_MIN
        before, after = D.front_end(C, t, b, a)
        b_s = D.static_rows_exponent(b, m)
    w_c, log_rows_c, s_reduce = committed_placement(L, t, b, a, segments)

    def openings(log_rows):
        rows = L.johnson_rows()
        trace = rows.trace_row(log_rows)
        # The projection keeps separate bridges, but the static body runs last.
        bridge = rows.memo(rows.opening_phases, trace)[0]
        body = rows.memo(rows.opening_phases, trace, True)[1:]
        static = rows.memo(rows.opening_phases, rows.static_row(b_s))
        return tuple(rows.commit_phases(trace)), [bridge, *body], tuple(static)

    commit, opening, static = openings(t + w_t - 8)
    base = commit + before + C.image_phases(m) + after + tuple(opening) + static
    commit, opening, static = openings(log_rows_c)
    exponents = tuple(s for _, s in segments)
    before, after = (C.front_end_segments(t, b, a, True, segments=exponents) if D is None
                     else D.front_end(C, t, b, a, segments=exponents))
    link, tail = phase2_front_phases(t, families, s_reduce)
    split = next(i for i, ph in enumerate(before) if ph[0] == 'batching b3')
    new_before = before[:split] + tuple(link) + before[split:]
    cut = next(i for i, ph in enumerate(after) if ph[0] in ('S_0', 'rho'))
    new_after = after[:cut] + tuple(tail) + after[cut:]
    k = 2 if any(f['n'] is not None for f in families) else 1
    bridge = next(i for i, phase in enumerate(opening) if phase[0].startswith('bridge alpha'))
    batching = []
    if k > 1:
        bits = ceil_log2(k - 1)
        if bits:
            batching.append(('seed k-claim batching lambda', 0, Fraction(0)))
        batching.append(('k-claim batching lambda', bits, Fraction(k - 1, E)))
    new_opening = opening[:bridge + 1] + batching + opening[bridge + 1:]
    phase2 = commit + new_before + C.image_phases(m) + new_after + tuple(new_opening) + static
    out = {'w_C': w_c, 's_R': s_reduce}
    for name, phases in (('version 2', base), ('version 2 + Phase 2', phase2)):
        eta, FV = C.terms(phases)
        out[name] = (eta, FV, C.kappa_avg(eta, FV, 2**30), len(phases),
                     sum(bool(g) for _, g, _ in phases))
    return out


def main():
    ledger = load_analysis(SCRIPTS / 'binary_jolt_grinding_ledger.py')
    for name, value in allocator_examples(ledger).items():
        print(name, value)
    print('front-end monotonicity', front_end_monotone(ledger))


if __name__ == '__main__':
    main()
