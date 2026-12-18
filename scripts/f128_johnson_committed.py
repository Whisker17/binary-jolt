#!/usr/bin/env python3
"""Manifest reader, exact phase reconstruction and committed-mode selection for Python ledgers.

Schedule generation, manifest certification, committed-mode reports, composition and family
re-certification live in Rust `binary-jolt-planner` (`gen_whir_schedules`). This module
serves the remaining Python ledger scripts that read `scripts/binary_jolt_johnson_schedules.json`
(the committed-mode schedules of the book's commitment chapter, `docs/book/src/02-commitment.md`).
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
from functools import lru_cache
from math import ceil, comb, log2
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import binary_jolt_composition_bound as CB  # noqa: E402
import binary_jolt_grinding_ledger as L  # noqa: E402

CB.ledger = L
FIELD = 1 << 128
E = F(1, FIELD)
MANIFEST = HERE / 'binary_jolt_johnson_schedules.json'
SCHEMA = 'f128-johnson-v1'
OOD_SAMPLES = 2
COMMIT_SAMPLES = 2
BRIDGE = 127
MAX_BITS = L.DEFAULT_MAX_BITS
grinding_time = lru_cache(None)(L.grinding_time)
nonce_bytes = lru_cache(None)(L.expected_nonce_bytes)

ROLES = {
    'trace': dict(kinds0=('johnson', 'exact')),
    'static': dict(kinds0=('static0',)),
    'snapshot': dict(kinds0=('johnson', 'exact')),
}
SECTIONS = ('traces', 'statics', 'snapshots', 'auxiliary', 'auxiliary_pricing')


def ceil_frac(x):
    return ceil(F(x))


def bits_for(error):
    """Least g >= 0 with error * 2^-g <= 2^-128."""
    scaled = ceil_frac(F(error) * FIELD)
    return max(0, (scaled - 1).bit_length())


def encode(value):
    if isinstance(value, F):
        return [str(value.numerator), str(value.denominator)]
    raise TypeError(value)


def decode_row(row):
    for key in ('bytes', 'seconds'):
        row[key] = F(int(row[key][0]), int(row[key][1]))
    return row


def load_manifest():
    data = json.loads(MANIFEST.read_text())
    for section in SECTIONS:
        for row in data[section]:
            decode_row(row)
    return data


@lru_cache(None)
def johnson(n, D, A):
    """Lemma 3.2 [C]: tuples of degree <= D with shared agreement >= A, any width."""
    den = A * A - n * D
    if not 0 < A <= n or den <= 0:
        return None
    return n * (A - D) // den


def interpolation_degree(n, d, A, m, D):
    """M of (4.1) when M >= 1 and the interpolation inequality (4.5) holds, else None."""
    M = min(D, (m * A - D - 1) // d)
    if M < 1:
        return None
    a, b = m * A - D, D + 1
    unknowns = (M + 1) * a * b - (a + b * d) * (M * (M + 1) // 2) + d * (M * (M + 1) * (2 * M + 1) // 6)
    S = min(m - 1, M)
    equations = n * ((S + 1) * m * b - (m + b) * (S * (S + 1) // 2) + S * (S + 1) * (2 * S + 1) // 6)
    return M if unknowns > equations else None


def admissible_b(n, d, A, B):
    return d + 1 < B < A and B * B > n * (d + 1)


def mca_second(n, d, A, B, D, M):
    return D * D + F(4 * d * d * M * M * D ** 3 * n * n, (A - B) ** 2)


def mca_bound(n, d, A, m, D, M, B):
    ell_B = n * (B - d - 1) // (B * B - n * (d + 1))
    second = mca_second(n, d, A, B, D, M)
    return dict(B=B, ell_B=ell_B, m=m, D=D, M=M, second=second,
                error=F(ell_B * FIELD + ceil_frac(second), FIELD * FIELD))


@lru_cache(None)
def affine_mca_at(n, d, A, m, D, B):
    assert n * (n - 1) // 2 <= FIELD
    if not (d >= 1 and A < n and A * A > d * n) or not admissible_b(n, d, A, B):
        return None
    M = interpolation_degree(n, d, A, m, D)
    if M is None:
        return None
    return mca_bound(n, d, A, m, D, M, B)


def level0_lanes(mu, r0):
    k = max(0, min(5, mu - 2))
    while k > 0 and (1 << (mu - k)) + k >= 1 << (mu - k + r0):
        k -= 1
    return k


def level0_layout(mu, r0):
    k0 = level0_lanes(mu, r0)
    return (k0, mu - k0, mu - k0 + r0)


def final_degree(k, c):
    return (1 << c) + k - 1


@lru_cache(None)
def fold_rows(k, c, d, A0, kind, witnesses):
    n = 1 << d
    rows = []
    for j in range(k):
        if kind == 'johnson':
            deg, A = final_degree(k, c), A0 + j + 1
            mca = affine_mca_at(n, deg, A, *witnesses[j])
            parent = johnson(n, deg, A - 1)
            if mca is None or parent is None:
                return None
            error = mca['error'] + F(1 + 2 * parent, FIELD)
            witness = (mca['m'], mca['D'], mca['B'])
        elif kind in ('exact', 'static0'):
            error, witness = F(2, FIELD), None
        else:
            raise ValueError(kind)
        bits = bits_for(error)
        if bits > MAX_BITS:
            return None
        rows.append((error, bits, witness))
    return tuple(rows)


def far_agreement(k, c, d, A0, kind):
    if kind == 'johnson':
        return A0 + k - 1
    if kind == 'static0':
        return (1 << c) - 1
    return None


@lru_cache(None)
def query_count(d, agree, gq):
    n = 1 << d
    target = 1 << (128 - gq)
    if agree <= 0:
        return 1
    Q = max(1, int((128 - gq) / (d - log2(agree))) - 2)
    while Q > 1 and agree ** (Q - 1) * target <= n ** (Q - 1):
        Q -= 1
    while agree ** Q * target > n ** Q:
        Q += 1
    return Q


def entry_list(k, c, d, A0, kind):
    if kind == 'johnson':
        return johnson(1 << d, final_degree(k, c), A0)
    return 1


@lru_cache(None)
def level_body(k, c, d, A0, kind, gq, witnesses):
    n, K = 1 << d, 1 << c
    if kind == 'johnson' and (K + k >= n or k > K):
        return None
    rows = fold_rows(k, c, d, A0, kind, witnesses)
    if rows is None:
        return None
    if kind == 'exact':
        Q, allp, gq = n, True, 0
        if n >= 1 << 32:
            return None
    else:
        Q, allp = query_count(d, far_agreement(k, c, d, A0, kind), gq), False
        if Q >= n and kind == 'static0':
            Q, allp, gq = n, True, 0
        elif Q >= n:
            return None
    qbytes = ceil_frac(L.query_bytes(d, k, Q, allp))
    seconds = sum((grinding_time(g) for _, g, _ in rows), F(0)) + grinding_time(gq)
    nb = sum((nonce_bytes(g) for _, g, _ in rows), F(0)) + nonce_bytes(gq)
    extra = 48 * k if kind == 'johnson' else 0
    body = dict(kind=kind, k=k, c=c, d=d, A0=A0, gq=gq, Q=Q, all=allp,
                gf=[g for _, g, _ in rows], seconds=seconds, qbytes=qbytes,
                bytes=qbytes + nb + extra)
    if kind == 'johnson':
        body['mca'] = [list(w) for _, _, w in rows]
    return body


def separation_error(ell, m, samples):
    return F(comb(ell, 2) * ((1 << m) - 1) ** samples, FIELD ** samples)


def sample_batching_units(nu, samples, ell):
    return max(nu + samples * (ell - 1), samples * ell)


def entry_phases(level, index, previous, role, mu):
    kind, k, c, d = level['kind'], level['k'], level['c'], level['d']
    ell = entry_list(k, c, d, level['A0'], kind)
    out = []
    if index == 0:
        if role == 'static':
            assert kind == 'static0'
            out.append(('bridges alpha_B, alpha_I, lambda_S', bits_for((BRIDGE + 1) * E), (BRIDGE + 1) * E))
            return out, 0
        samples = COMMIT_SAMPLES if kind == 'johnson' else 0
        if samples:
            out.append(('commit samples', 0, separation_error(ell, mu, samples)))
        if role == 'trace':
            error = sample_batching_units(BRIDGE, samples, ell) if kind == 'johnson' else BRIDGE
            name = 'bridge alpha, gamma_0' if kind == 'johnson' else 'bridge alpha'
        elif kind == 'johnson':
            error = sample_batching_units(BRIDGE + 1, samples, ell)
            name = 'bridges alpha_out, alpha_in, lambda, gamma_0'
        else:
            out.append(('bridges alpha_out, alpha_in', bits_for(BRIDGE * E), BRIDGE * E))
            out.append(('request batching lambda', 0, E))
            return out, samples
        out.append((name, bits_for(F(error, FIELD)), F(error, FIELD)))
        return out, samples
    samples = OOD_SAMPLES if kind == 'johnson' else 0
    if samples:
        out.append((f'ood L{index}', 0, separation_error(ell, k + c, samples)))
    nu = previous['Q']
    if kind == 'johnson':
        error = F(sample_batching_units(nu, samples, ell), FIELD)
    else:
        error = F(max(nu, 1), FIELD)
    name = f'lambda_{index}, gamma_{index}' if kind == 'johnson' else f'lambda_{index}'
    out.append((name, bits_for(error), error))
    return out, samples


def entry_cost(phases, samples, index):
    if any(g > MAX_BITS or (g == 0 and e > E) for _, g, e in phases):
        return None
    seconds = sum((grinding_time(g) for _, g, _ in phases), F(0))
    answers = 16 * samples if index else 0
    return seconds, sum((nonce_bytes(g) for _, g, _ in phases), F(0)) + answers


def closing_bits(res):
    return [1] * (res - 1) + [4]


def fixed_part(mu, geometry):
    res = geometry[-1][1]
    R = len(geometry)
    closing = closing_bits(res)
    seconds = sum((grinding_time(g) for g in closing), F(0))
    size = 32 * mu + 32 * (R - 1) + 16 * (1 << res) + 8 * R + sum((nonce_bytes(g) for g in closing), F(0))
    return closing, seconds, size


def evaluate(mu, levels, role):
    geometry = tuple((v['k'], v['c'], v['d']) for v in levels)
    closing, seconds, size = fixed_part(mu, geometry)
    size = F(size)
    samples0 = 0
    for i, v in enumerate(levels):
        entry, samples = entry_phases(v, i, levels[i - 1] if i else None, role, mu)
        cost = entry_cost(entry, samples, i)
        if cost is None:
            return None
        es, eb = cost
        seconds += es + v['seconds']
        size += eb + v['bytes']
        if i == 0:
            samples0 = samples
    return dict(seconds=seconds, bytes=size, closing=closing, commit_sample_bytes=16 * samples0)


def witnesses_of(level):
    return tuple(tuple(w) for w in level['mca']) if level['kind'] == 'johnson' else None


def fold_phase_errors(level):
    rows = fold_rows(level['k'], level['c'], level['d'], level['A0'], level['kind'], witnesses_of(level))
    assert rows is not None and [g for _, g, _ in rows] == list(level['gf']), level
    return [(error, g) for error, g, _ in rows]


def positions_error(level, Q=None):
    if level['all']:
        return F(0)
    n = 1 << level['d']
    Q = level['Q'] if Q is None else Q
    agree = far_agreement(level['k'], level['c'], level['d'], level['A0'], level['kind'])
    return F(agree, n) ** Q


@lru_cache(None)
def _rebuild(levels):
    path = []
    for v in levels:
        v = dict(v)
        body = level_body(v['k'], v['c'], v['d'], v['A0'], v['kind'], v['gq'], witnesses_of(v))
        assert body is not None, v
        assert body['Q'] == v['Q'] and body['all'] == v['all'] and body['gf'] == list(v['gf']), v
        path.append(body)
    return tuple(path)


def freeze(v):
    def deep(x):
        return tuple(deep(y) for y in x) if isinstance(x, (list, tuple)) else x
    return tuple(sorted((key, deep(x)) for key, x in v.items()))


def rebuild(row):
    return _rebuild(tuple(freeze(v) for v in row['levels']))


def level_phases(row, path, start, stop, sampled_last):
    ph = []
    levels = row['levels']
    for i in range(start, stop):
        v = levels[i]
        if i:
            entry, _ = entry_phases(path[i], i, path[i - 1], row['role'], row['mu'])
            ph.extend(p for p in entry if not p[0].startswith('ood'))
        ph.extend((f'fold L{i} r{j}', bits, error) for j, (error, bits) in enumerate(fold_phase_errors(v)))
        if i + 1 < stop or sampled_last:
            if i + 1 < len(levels):
                nxt, _ = entry_phases(path[i + 1], i + 1, path[i], row['role'], row['mu'])
                ph.extend(p for p in nxt if p[0].startswith('ood'))
            if not v['all']:
                ph.append((f'positions L{i}', v['gq'], positions_error(v)))
    return ph


def opening_phases(row, joint=False):
    path = rebuild(row)
    ph = []
    entry, _ = entry_phases(path[0], 0, None, row['role'], row['mu'])
    for name, bits, error in entry:
        if name == 'commit samples':
            continue
        if joint:
            assert row['role'] == 'trace' and error >= BRIDGE * E
            error = max(error, (BRIDGE + 1) * E)
            ph.append(('joint bridges, lambda_S', bits_for(error), error))
        else:
            ph.append((name, bits, error))
    ph += level_phases(row, path, 0, len(row['levels']), True)
    ph.extend((f'closing r{j}', 1 if joint else bits, 2 * E) for j, bits in enumerate(row['closing_g']))
    return ph


def commit_phases(row):
    path = rebuild(row)
    entry, _ = entry_phases(path[0], 0, None, row['role'], row['mu'])
    return [p for p in entry if p[0] == 'commit samples']


def static_body_phases(row):
    ph = opening_phases(row)
    assert ph[0] == ('bridges alpha_B, alpha_I, lambda_S', 7, (BRIDGE + 1) * E), ph[0]
    return ph[1:]


def structure_bytes(row):
    return row['bytes'] - sum((nonce_bytes(g) for _, g, _ in opening_phases(row)), F(0))


def verify_row(row):
    mu, levels, role = row['mu'], row['levels'], row['role']
    res = levels[-1]['c']
    r0 = levels[0]['d'] - levels[0]['c']
    assert sum(v['k'] for v in levels) + res == mu
    assert (levels[0]['k'], levels[0]['c'], levels[0]['d']) == level0_layout(mu, r0)
    assert row['closing_g'] == closing_bits(res)
    assert levels[0]['kind'] in ROLES[role]['kinds0']
    for i, v in enumerate(levels):
        k, c, d = v['k'], v['c'], v['d']
        n, K = 1 << d, 1 << c
        assert 0 <= k <= 8 and 0 < c < d <= 32
        assert K + k < n, ('folded degree must stay below n - 1', v)
        if i:
            p = levels[i - 1]
            assert c + k == p['c'] and d < p['d'] and d + k < p['d'] + p['k']
            assert v['kind'] in ('johnson', 'exact')
        if v['kind'] == 'johnson':
            A0, deg = v['A0'], final_degree(k, c)
            assert isinstance(A0, int) and A0 * A0 > n * deg and A0 + k < n
            assert k <= K, ('overflow shortcut needs k <= K', v)
            assert len(v['mca']) == k
            for j, (m, D, B) in enumerate(v['mca']):
                A = A0 + j + 1
                mca = affine_mca_at(n, deg, A, m, D, B)
                assert mca is not None, ('Theorem 4.10 hypotheses at the recorded witness', v, j)
                assert B * B > n * (deg + 1) and deg + 1 < B < A and mca['M'] >= 1
                assert johnson(n, deg, A - 1) is not None
            assert johnson(n, deg, A0) is not None
        for error, bits in fold_phase_errors(v):
            assert error / (1 << bits) <= E, (v, error, bits)
        if v['all']:
            assert v['Q'] == n and v['gq'] == 0 and n < 1 << 32
        else:
            assert 0 < v['Q'] < n
            err = positions_error(v)
            assert err / (1 << v['gq']) <= E
            if v['Q'] > 1:
                assert positions_error(v, v['Q'] - 1) / (1 << v['gq']) > E, 'Q not minimal'
    path = rebuild(row)
    for i, v in enumerate(path):
        entry, _ = entry_phases(v, i, path[i - 1] if i else None, role, mu)
        for name, bits, error in entry:
            assert bits <= MAX_BITS and error / (1 << bits) <= E, (name, bits, error)
    ev = evaluate(mu, path, role)
    assert ev['bytes'] == row['bytes'] and ev['seconds'] == row['seconds']
    assert ev['commit_sample_bytes'] == row['commit_sample_bytes']
    for name, bits, error in opening_phases(row) + commit_phases(row):
        assert 0 <= bits <= MAX_BITS and error / (1 << bits) <= E, (name, bits, error)


# ---------------------------------------------------------------- committed mode: slice join

DATA = None
_CACHE = {}


def init_worker(data):
    global DATA
    if DATA is not data:
        _CACHE.clear()
    DATA = data


def row_key(row):
    return tuple(row.get(key) for key in ('role', 't', 'set_id', 'b_s', 's'))


def memo(fn, row, *args):
    key = (fn.__name__, row_key(row)) + args
    if key not in _CACHE:
        _CACHE[key] = fn(row, *args)
    return _CACHE[key]


def two_recursions(trace, static):
    """The two-recursion committed opening: the joint phase, the trace body, the static body."""
    ph = memo(opening_phases, trace, True) + memo(static_body_phases, static)
    struct = memo(structure_bytes, trace) + memo(structure_bytes, static)
    return dict(name='two recursions', ph=tuple(ph),
                bytes=struct + sum((nonce_bytes(g) for _, g, _ in ph), F(0)),
                seconds=sum((grinding_time(g) for _, g, _ in ph), F(0)))


def prefix_structure(row, count):
    """Rounds, roots, count words, overflow and OOD answers of levels [0, count), and the
    query bytes of every level before the entrance level count - 1."""
    path = rebuild(row)
    levels = row['levels'][:count]
    size = F(sum((80 if v['kind'] == 'johnson' else 32) * v['k'] for v in levels)
             + 8 * count + 32 * (count - 1))
    size += sum(path[i]['qbytes'] for i in range(count - 1))
    size += sum(16 * OOD_SAMPLES for i in range(1, count) if levels[i]['kind'] == 'johnson')
    return size


def common_positions(entrances):
    """Least common Q for the sampled entrances at the largest entrance position site."""
    sampled = [v for v in entrances if not v['all']]
    if not sampled:
        return 0, 0, F(0)
    gq = max(v['gq'] for v in sampled)
    Q = max(query_count(v['d'], far_agreement(v['k'], v['c'], v['d'], v['A0'], v['kind']), gq)
            for v in sampled)
    return gq, Q, max(positions_error(v, Q) for v in sampled)


def prefix_phases(row, count):
    """Phases of levels [0, count) after the bridge, without the entrance's OOD and positions."""
    return level_phases(row, rebuild(row), 0, count, False)


def join(trace, static, it, js, tail):
    """The slice join entering the trace at level it-1 and the static table at js-1, with
    the tail recursion `tail` (a trace row at t = M) on the join root."""
    vt, vs = trace['levels'][it - 1], static['levels'][js - 1]
    M = max(vt['c'], vs['c'])
    assert tail['mu'] == M + 1
    tl = tail['levels'][0]
    ell = entry_list(tl['k'], tl['c'], tl['d'], tl['A0'], tl['kind'])
    gq, Q, perr = common_positions((vt, vs))
    qs = [(1 << v['d']) if v['all'] else Q for v in (vt, vs)]
    ph = [memo(opening_phases, trace, True)[0]]
    ph += memo(prefix_phases, trace, it)
    ph += memo(prefix_phases, static, js)
    samples = OOD_SAMPLES if tl['kind'] == 'johnson' else 0
    if samples:
        separation = separation_error(ell, M + 1, samples)
        if separation > E:
            return None
        ph.append(('ood join root', 0, separation))
    if Q:
        ph.append(('common entrance positions', gq, perr))
    nu = sum(qs)
    units = sample_batching_units(1 + nu, samples, ell) if tl['kind'] == 'johnson' else 1 + nu
    error = F(units, FIELD)
    gb = bits_for(error)
    if gb > MAX_BITS:
        return None
    ph.append(('join batching lambda_join, gamma_join' if tl['kind'] == 'johnson'
               else 'join batching lambda_join', gb, error))
    ph += memo(opening_phases, tail)[1:]
    entrance_q = sum(ceil_frac(L.query_bytes(v['d'], v['k'], q, v['all'])) for v, q in zip((vt, vs), qs))
    struct = (prefix_structure(trace, it) + prefix_structure(static, js) + 32 + 16 * samples
              + entrance_q + memo(structure_bytes, tail))
    return dict(name='slice join', it=it, js=js, tail_set=tail['set_id'], M=M, Q=Q, gq=gq, gb=gb,
                ph=tuple(ph), bytes=struct + sum((nonce_bytes(g) for _, g, _ in ph), F(0)),
                seconds=sum((grinding_time(g) for _, g, _ in ph), F(0)))


def select_key(x):
    framing = 5 if x['name'] == 'slice join' else 9
    return x['bytes'] + framing, sum(g for _, g, _ in x['ph'])


LEVEL_ZERO = ('kind', 'k', 'c', 'd')


def compatible(source, configured):
    """Whether `source` can open a commitment made under `configured` (section 11)."""
    a, b = source['levels'][0], configured['levels'][0]
    return (source['role'] == configured['role'] == 'trace' and source['mu'] == configured['mu']
            and all(a[key] == b[key] for key in LEVEL_ZERO)
            and source['commit_sample_bytes'] == configured['commit_sample_bytes'])


def source_row(t, source):
    """The single manifest row of a committed source parameter set at log T."""
    return next(r for r in DATA['traces'] if (r['t'], r['set_id']) == (t, source))


def trace_sources(t, set_id):
    """Configured source first, then compatible source sets in ascending id order."""
    key = ('sources', id(DATA), t, set_id)
    if key not in _CACHE:
        incumbent = source_row(t, set_id)
        _CACHE[key] = [(set_id, incumbent)] + [(p.id, row) for p in L.PARAMETER_SETS
                      if p.id != set_id for row in [source_row(t, p.id)] if compatible(row, incumbent)]
    return _CACHE[key]


def select_committed(job):
    """Least wire bytes, then summed difficulty bits, then enumeration index."""
    t, set_id, b_s = job
    traces = {(r['t'], r['set_id']): r for r in DATA['traces']}
    static = next(r for r in DATA['statics'] if r['b_s'] == b_s)
    candidates = []
    for source, trace in trace_sources(t, set_id):
        candidates.append(dict(two_recursions(trace, static), source=source))
        for it in range(1, len(trace['levels']) + 1):
            for js in range(1, len(static['levels']) + 1):
                M = max(trace['levels'][it - 1]['c'], static['levels'][js - 1]['c'])
                for p in L.PARAMETER_SETS:
                    x = join(trace, static, it, js, traces[M, p.id])
                    if x:
                        candidates.append(dict(x, source=source))
    admitted = [x for x in candidates if all(0 <= g <= MAX_BITS and e <= E * (1 << g)
                                            for _, g, e in x['ph'])]
    assert admitted, job
    best = min(admitted, key=select_key)
    keys = ('name', 'source', 'bytes', 'seconds')
    keys += ('it', 'js', 'tail_set', 'M', 'Q') if 'it' in best else ()
    out = {key: best[key] for key in keys}
    out.update(t=t, set_id=set_id, b_s=b_s, ph=tuple(best['ph']), bound=CB.phase_bound(best['ph']),
               commit=tuple(commit_phases(source_row(t, best['source']))),
               two_recursions=two_recursions(traces[t, set_id], static)['bytes'])
    return out


def committed_openings(data, workers, sets=None):
    sets = sets or [p.id for p in L.PARAMETER_SETS]
    jobs = [(t, s, b_s) for s in sets for t in range(32, 0, -1) for b_s in L.STATIC_ROW_EXPONENTS]
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker, initargs=(data,)) as pool:
        rows = list(pool.map(select_committed, jobs, chunksize=4))
    return {(r['t'], r['set_id'], r['b_s']): r for r in rows}


# ---------------------------------------------------------------- rows for other ledgers

@lru_cache(None)
def manifest():
    """The certified Johnson manifest, loaded once per process and installed for selection."""
    global DATA
    DATA = DATA or load_manifest()
    return DATA


@lru_cache(None)
def trace_row(t, set_id=L.DEFAULT_SET_ID):
    L.parameter_set(set_id)
    return next(r for r in manifest()['traces'] if (r['t'], r['set_id']) == (t, set_id))


@lru_cache(None)
def static_row(b_s):
    return next(r for r in manifest()['statics'] if r['b_s'] == b_s)


def site_bits(row):
    """Grinding bits of every phase of a row's opening, in transcript order, zero-bit
    phases included; their grinding time is the row's seconds."""
    return tuple(g for _, g, _ in opening_phases(row))


@lru_cache(None)
def committed_opening(t, b_s, set_id=L.DEFAULT_SET_ID):
    """The selected committed-mode opening of (log T, b_s): two recursions or a slice join."""
    manifest()
    return select_committed((t, set_id, b_s))


def committed_bounds(workers, sets=None):
    """{(t, set_id, b_s): (commit, opening)} Bounds of every selected committed-mode opening:
    the commit sample phases of its trace source, then its own phases."""
    return {key: (CB.phase_bound(r['commit']), r['bound'])
            for key, r in committed_openings(manifest(), workers, sets).items()}
