#!/usr/bin/env python3
"""Standalone wire costs for carry-less and register-pair calls.

The ledger charges record rounds in full and excludes native rounds, including
the pair's wider register reads. The verifier shares rounds with memory.bytecode.
These standalone totals cannot be added to a native proof size.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
from binary_jolt_family_sizing import capacity_layout, span_logs

def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


SL = _load('binary_jolt_segments_ledger', SCRIPTS / 'binary_jolt_segments_ledger.py')
ANALYSIS_INPUT = SL.load_analysis(SCRIPTS / 'binary_jolt_grinding_ledger.py')
LAYOUT = (20, 20)
ceil_log2 = SL.ceil_log2


def chunks(t, *, d_ptr=None):
    return len(SL.chunk_widths(t, d_ptr=d_ptr))


def placement(t, segments, layout=LAYOUT):
    """(w_C, placed rectangles with their sheet, s_R, every segment in a trace sheet)."""
    w_c, placed, _ = SL.place(ANALYSIS_INPUT, t, *layout, segments)
    w_t = ANALYSIS_INPUT.layout_geometry(
        *layout, log_T=t, segments=tuple(s for _, s in segments)).w
    trace_rows = 1 << (t + w_t - 8)
    in_trace = all(r0 + (1 << hs) <= trace_rows for _, _, _, r0, _, hs in placed)
    sheets = [(name, s, c0, r0 >> t, kw, hs) for name, s, c0, r0, kw, hs in placed]
    return w_c, sheets, SL.cover(placed, t + w_c - 8), in_trace


def total(rows):
    return sum(a + b for a, b in rows.values())


def cl_values(t, *, d_ptr=None):
    """Carry-less RecordCheck values: flags 3, mul_left and mul_right, result_f 3, a b lo hi,
    and the one-slot pointer's mirror certificate (precompiles §6): d chunk reads D_i, the
    mirror read bar A_i per chunk and G, so 2d + 1."""
    d = chunks(t, d_ptr=d_ptr)
    return {'flags': 3, 'mul_left, mul_right': 2, 'result_f': 3, 'a, b, lo, hi': 4,
            'chunk reads D_i': d, 'mirror reads per chunk': d, 'G': 1}


def gf_values(t, *, d_ptr=None):
    """The pair reads one pointer at r_3 and r_5. Only r_3 needs the mirror certificate."""
    d = chunks(t, d_ptr=d_ptr)
    return {'flags': 3, 'a0, b0, p0, a1, b1, e, p1': 7,
            'chunk reads at r_3': d, 'chunk reads at r_5': d,
            'mirror reads per chunk': d, 'G': 1, 'a, b, p': 3}


def binary_layout(t, n_gf, n_cl, b=20, a=20):
    """Joint read-address and binary-family pointer choice."""
    try:
        from scripts.binary_jolt_ra_layout import choose_layout
    except ImportError:
        from binary_jolt_ra_layout import choose_layout
    families = tuple((name, n) for name, n in (('gf', n_gf), ('clmul', n_cl)) if n is not None)
    return choose_layout(b, a, log_T=t, families=families)


def _capacity(n):
    return 0 if n is None else 1 << n


def _binary_records(t, gf, cl, b, a):
    families, segments = [], []
    values = 0
    d_ptr = capacity_layout(t, cl, gf, b, a).d_ptr
    for capacity, make, storage, reads in ((gf, SL.gf_family, SL.gf_segments, gf_values),
                                           (cl, SL.clmul_family, SL.clmul_segments, cl_values)):
        if capacity:
            families.append(make(t, (capacity - 1).bit_length(), d_ptr=d_ptr))
            for log in span_logs(capacity):
                segments.extend(storage(t, log, d_ptr=d_ptr))
            values += sum(reads(t, d_ptr=d_ptr).values())
    # Each link sends z_link, three weights and count. The pair adds three high
    # values. Advice and inc_link are shared by all occupied binary families.
    trace = 5 * len(families) + 3 * bool(gf) + 2 * bool(families)
    degrees = SL.record_check_degrees(t, families) if families else []
    return families, segments, degrees, trace, values


def pair_memory_rows(n_gf):
    """Reflected register claims carried only when the pair family is occupied."""
    return {} if n_gf is None else {'memory.read': (0, 4), 'memory.value': (0, 2)}


def binary_rows(t, n_gf, n_cl):
    """Binary-field families with the historical SegmentReduce closure."""
    _, segments, degrees, trace, values = _binary_records(t, _capacity(n_gf), _capacity(n_cl), *LAYOUT)
    w_c, _, s_reduce, _ = placement(t, segments)
    return {'batch `router.cycles`, trace side': (0, trace), **pair_memory_rows(n_gf),
            'RecordCheck': (sum(degrees), values),
            'SegmentReduce': (2 * s_reduce, 128)}, w_c, s_reduce


def binary_rows_cycle_select(t, n_gf, n_cl):
    """Historical two-slot CycleSelect comparison, before the one-hot pointer."""
    D = ceil_log2(t)
    rows, values, cs_values, segments, trace, m_max = {}, 0, 0, [], 0, 0
    if n_gf is not None:
        values += 11
        cs_values += 6 * D
        segments += [n_gf + 8, n_gf + 7, n_gf + (5 if t + 3 <= 32 else 6)]
        trace += 9
        m_max = max(m_max, n_gf + 1)
    if n_cl is not None:
        values += 13
        cs_values += 2 * D
        segments += [n_cl + 8, n_cl + (5 if t + 3 <= 32 else 6)]
        trace += 9 if n_gf is None else 8
        m_max = max(m_max, n_cl)
    v = max(n for n in (n_gf, n_cl) if n is not None)
    rows['batch `router.cycles`, trace side'] = (0, trace)
    rows['RecordCheck'] = (3 * m_max, values)
    rows['CycleSelect'] = (3 * sum(v + j - 1 for j in range(1, D + 1)), cs_values)
    rows['SegmentReduce'] = (2 * max(segments), 128 * len(segments))
    return rows


def show(title, rows):
    tot = total(rows)
    print(f'{title}: {tot} elements, {tot * 16 / 1000:.1f} KB')
    for k, (a, b) in rows.items():
        print(f'  {k:22s} rounds {a:5d}  values {b:4d}  = {a + b}')
    print(f'  {"total":22s} rounds {sum(a for a, _ in rows.values()):5d}  values '
          f'{sum(b for _, b in rows.values()):4d}  = {tot}')


def protocol_binary_rows(t, n_gf, n_cl, b=20, a=20):
    """Power-of-two controls used by the wire-order comparison."""
    return capacity_binary_rows(t, _capacity(n_gf), _capacity(n_cl), b, a)


def capacity_binary_rows(t, gf, cl, b=20, a=20):
    """One RecordCheck per family over its logical height, with storage only below B."""
    families, segments, degrees, trace, values = _binary_records(t, gf, cl, b, a)
    if not families:
        return {}, 0
    wc, _, _, in_trace = placement(t, segments, (b, a))
    rows = {'router.cycles': (0, trace), **pair_memory_rows(gf or None),
            'RecordCheck': (sum(degrees), values),
            'open.columns': (0, 0) if in_trace else (2 * wc, 128)}
    bits = SL.ceil_log2(SL.link_degree(t, families))
    nonce = ANALYSIS_INPUT.expected_nonce_bytes(bits)
    nonce += sum(ANALYSIS_INPUT.expected_nonce_bytes(SL.ceil_log2(d)) for d in degrees)
    if not in_trace:
        nonce += wc * ANALYSIS_INPUT.expected_nonce_bytes(1)
    return rows, nonce


def main():
    for name, gf, cl in (('pair', 17, None), ('carryless', None, 17), ('both', 17, 17)):
        rows, nonce = protocol_binary_rows(22, gf, cl)
        print(name, 'standalone elements', total(rows), 'nonce_bytes', round(float(nonce), 6), 'rows', rows)


if __name__ == '__main__':
    main()
