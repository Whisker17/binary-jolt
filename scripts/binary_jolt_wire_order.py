#!/usr/bin/env python3
"""Register-pair cells and hosted RecordCheck tail rounds in wire order."""
from __future__ import annotations

import argparse
import hashlib
import sys

sys.dont_write_bytecode = True

import binary_jolt_family_wire_counts as FW
import binary_jolt_segments_ledger as SL

def value(name):
    """A distinct F128 value per field name: 16 bytes of SHA3-256."""
    return hashlib.sha3_256(name.encode()).digest()[:16]


def encode(names):
    assert len({value(x) for x in names}) == len(names), 'field names must be distinct'
    return b''.join(value(x) for x in names)


def rounds(prefix, widths):
    # `a{k}` is the k-th serialized slot of the round, not the coefficient of degree k.
    return [f'{prefix}.round{j}.a{k}' for j, w in enumerate(widths) for k in range(w)]


def pair_vector(t=22, n=17):
    layout = FW.binary_layout(t, n, None)
    family = SL.gf_family(t, n, d_ptr=layout.d_ptr)
    degrees = SL.record_check_degrees(t, [family])
    out = ['header.e_gf', 'router.cycles.in.z_link_gf', 'router.cycles.out.advice',
           'router.cycles.out.gf.w0', 'router.cycles.out.gf.w1', 'router.cycles.out.gf.w2',
           'router.cycles.out.gf.inc_link', 'router.cycles.out.gf.count',
           'router.cycles.out.gf.rs1_hi_value', 'router.cycles.out.gf.rs2_hi_value',
           'router.cycles.out.gf.rd_hi_pre_value',
           'memory.read.pair', 'memory.read.rs1_reflected', 'memory.read.rs2_reflected',
           'memory.read.rd_reflected', 'memory.value.rd_reflected', 'memory.value.inc_hi']
    out += rounds('memory.bytecode.RecordCheck', degrees)
    rc = 'memory.bytecode.RecordCheck.out.gf'
    out += [f'{rc}.fl{f}' for f in range(3)]
    out += [f'{rc}.{word}' for word in ('a0', 'b0', 'p0', 'a1', 'b1', 'e', 'p1')]
    out += [f'{rc}.{point}.D{u}' for point in ('r3', 'r5') for u in range(layout.d_ptr)]
    out += [f'{rc}.Abar{u}' for u in range(layout.d_ptr)]
    out += [f'{rc}.G', f'{rc}.a', f'{rc}.b', f'{rc}.p']
    return out


def pair_superseded(t=22, n=17):
    """Negative control with GfIdentity reads before the pointer."""
    v = pair_vector(t, n)
    rc = 'memory.bytecode.RecordCheck.out.gf'
    ident = [f'{rc}.a', f'{rc}.b', f'{rc}.p']
    rest = [x for x in v if x not in ident]
    k = rest.index(f'{rc}.p1') + 1
    return rest[:k] + ident + rest[k:]


def show(names):
    for x in names:
        print(x)


FROZEN_PAIR = (
    'header.e_gf', 'router.cycles.in.z_link_gf', 'router.cycles.out.advice',
    'router.cycles.out.gf.w0', 'router.cycles.out.gf.w1', 'router.cycles.out.gf.w2',
    'router.cycles.out.gf.inc_link', 'router.cycles.out.gf.count',
    'router.cycles.out.gf.rs1_hi_value', 'router.cycles.out.gf.rs2_hi_value',
    'router.cycles.out.gf.rd_hi_pre_value',
    'memory.read.pair', 'memory.read.rs1_reflected', 'memory.read.rs2_reflected',
    'memory.read.rd_reflected', 'memory.value.rd_reflected', 'memory.value.inc_hi',
    'memory.bytecode.RecordCheck.round0.a0',
    'memory.bytecode.RecordCheck.round0.a1', 'memory.bytecode.RecordCheck.round0.a2',
    'memory.bytecode.RecordCheck.round0.a3', 'memory.bytecode.RecordCheck.round0.a4',
    'memory.bytecode.RecordCheck.round0.a5', 'memory.bytecode.RecordCheck.round0.a6',
    'memory.bytecode.RecordCheck.round1.a0', 'memory.bytecode.RecordCheck.round1.a1',
    'memory.bytecode.RecordCheck.round1.a2', 'memory.bytecode.RecordCheck.round1.a3',
    'memory.bytecode.RecordCheck.round1.a4', 'memory.bytecode.RecordCheck.round1.a5',
    'memory.bytecode.RecordCheck.round1.a6', 'memory.bytecode.RecordCheck.round2.a0',
    'memory.bytecode.RecordCheck.round2.a1', 'memory.bytecode.RecordCheck.round2.a2',
    'memory.bytecode.RecordCheck.round2.a3', 'memory.bytecode.RecordCheck.round2.a4',
    'memory.bytecode.RecordCheck.round2.a5', 'memory.bytecode.RecordCheck.round2.a6',
    'memory.bytecode.RecordCheck.round3.a0', 'memory.bytecode.RecordCheck.round3.a1',
    'memory.bytecode.RecordCheck.round3.a2', 'memory.bytecode.RecordCheck.round3.a3',
    'memory.bytecode.RecordCheck.round3.a4', 'memory.bytecode.RecordCheck.round3.a5',
    'memory.bytecode.RecordCheck.round3.a6', 'memory.bytecode.RecordCheck.round4.a0',
    'memory.bytecode.RecordCheck.round4.a1', 'memory.bytecode.RecordCheck.round4.a2',
    'memory.bytecode.RecordCheck.round4.a3', 'memory.bytecode.RecordCheck.round4.a4',
    'memory.bytecode.RecordCheck.round4.a5', 'memory.bytecode.RecordCheck.round4.a6',
    'memory.bytecode.RecordCheck.round5.a0', 'memory.bytecode.RecordCheck.round5.a1',
    'memory.bytecode.RecordCheck.round5.a2', 'memory.bytecode.RecordCheck.round5.a3',
    'memory.bytecode.RecordCheck.round5.a4', 'memory.bytecode.RecordCheck.round5.a5',
    'memory.bytecode.RecordCheck.round5.a6', 'memory.bytecode.RecordCheck.round6.a0',
    'memory.bytecode.RecordCheck.round6.a1', 'memory.bytecode.RecordCheck.round6.a2',
    'memory.bytecode.RecordCheck.round6.a3', 'memory.bytecode.RecordCheck.round6.a4',
    'memory.bytecode.RecordCheck.round6.a5', 'memory.bytecode.RecordCheck.round6.a6',
    'memory.bytecode.RecordCheck.round7.a0', 'memory.bytecode.RecordCheck.round7.a1',
    'memory.bytecode.RecordCheck.round7.a2', 'memory.bytecode.RecordCheck.round7.a3',
    'memory.bytecode.RecordCheck.round7.a4', 'memory.bytecode.RecordCheck.round7.a5',
    'memory.bytecode.RecordCheck.round7.a6', 'memory.bytecode.RecordCheck.round8.a0',
    'memory.bytecode.RecordCheck.round8.a1', 'memory.bytecode.RecordCheck.round8.a2',
    'memory.bytecode.RecordCheck.round8.a3', 'memory.bytecode.RecordCheck.round8.a4',
    'memory.bytecode.RecordCheck.round8.a5', 'memory.bytecode.RecordCheck.round8.a6',
    'memory.bytecode.RecordCheck.round9.a0', 'memory.bytecode.RecordCheck.round9.a1',
    'memory.bytecode.RecordCheck.round9.a2', 'memory.bytecode.RecordCheck.round9.a3',
    'memory.bytecode.RecordCheck.round9.a4', 'memory.bytecode.RecordCheck.round9.a5',
    'memory.bytecode.RecordCheck.round9.a6', 'memory.bytecode.RecordCheck.round10.a0',
    'memory.bytecode.RecordCheck.round10.a1', 'memory.bytecode.RecordCheck.round10.a2',
    'memory.bytecode.RecordCheck.round10.a3', 'memory.bytecode.RecordCheck.round10.a4',
    'memory.bytecode.RecordCheck.round10.a5', 'memory.bytecode.RecordCheck.round10.a6',
    'memory.bytecode.RecordCheck.round11.a0', 'memory.bytecode.RecordCheck.round11.a1',
    'memory.bytecode.RecordCheck.round11.a2', 'memory.bytecode.RecordCheck.round11.a3',
    'memory.bytecode.RecordCheck.round11.a4', 'memory.bytecode.RecordCheck.round11.a5',
    'memory.bytecode.RecordCheck.round11.a6', 'memory.bytecode.RecordCheck.round12.a0',
    'memory.bytecode.RecordCheck.round12.a1', 'memory.bytecode.RecordCheck.round12.a2',
    'memory.bytecode.RecordCheck.round12.a3', 'memory.bytecode.RecordCheck.round12.a4',
    'memory.bytecode.RecordCheck.round12.a5', 'memory.bytecode.RecordCheck.round12.a6',
    'memory.bytecode.RecordCheck.round13.a0', 'memory.bytecode.RecordCheck.round13.a1',
    'memory.bytecode.RecordCheck.round13.a2', 'memory.bytecode.RecordCheck.round13.a3',
    'memory.bytecode.RecordCheck.round13.a4', 'memory.bytecode.RecordCheck.round13.a5',
    'memory.bytecode.RecordCheck.round13.a6', 'memory.bytecode.RecordCheck.round14.a0',
    'memory.bytecode.RecordCheck.round14.a1', 'memory.bytecode.RecordCheck.round14.a2',
    'memory.bytecode.RecordCheck.round14.a3', 'memory.bytecode.RecordCheck.round14.a4',
    'memory.bytecode.RecordCheck.round14.a5', 'memory.bytecode.RecordCheck.round14.a6',
    'memory.bytecode.RecordCheck.round15.a0', 'memory.bytecode.RecordCheck.round15.a1',
    'memory.bytecode.RecordCheck.round15.a2', 'memory.bytecode.RecordCheck.round15.a3',
    'memory.bytecode.RecordCheck.round15.a4', 'memory.bytecode.RecordCheck.round15.a5',
    'memory.bytecode.RecordCheck.round15.a6', 'memory.bytecode.RecordCheck.round16.a0',
    'memory.bytecode.RecordCheck.round16.a1', 'memory.bytecode.RecordCheck.round16.a2',
    'memory.bytecode.RecordCheck.round16.a3', 'memory.bytecode.RecordCheck.round16.a4',
    'memory.bytecode.RecordCheck.round16.a5', 'memory.bytecode.RecordCheck.round16.a6',
    'memory.bytecode.RecordCheck.out.gf.fl0', 'memory.bytecode.RecordCheck.out.gf.fl1',
    'memory.bytecode.RecordCheck.out.gf.fl2', 'memory.bytecode.RecordCheck.out.gf.a0',
    'memory.bytecode.RecordCheck.out.gf.b0', 'memory.bytecode.RecordCheck.out.gf.p0',
    'memory.bytecode.RecordCheck.out.gf.a1', 'memory.bytecode.RecordCheck.out.gf.b1',
    'memory.bytecode.RecordCheck.out.gf.e', 'memory.bytecode.RecordCheck.out.gf.p1',
    'memory.bytecode.RecordCheck.out.gf.r3.D0', 'memory.bytecode.RecordCheck.out.gf.r3.D1',
    'memory.bytecode.RecordCheck.out.gf.r3.D2', 'memory.bytecode.RecordCheck.out.gf.r3.D3',
    'memory.bytecode.RecordCheck.out.gf.r3.D4', 'memory.bytecode.RecordCheck.out.gf.r5.D0',
    'memory.bytecode.RecordCheck.out.gf.r5.D1', 'memory.bytecode.RecordCheck.out.gf.r5.D2',
    'memory.bytecode.RecordCheck.out.gf.r5.D3', 'memory.bytecode.RecordCheck.out.gf.r5.D4',
    'memory.bytecode.RecordCheck.out.gf.Abar0', 'memory.bytecode.RecordCheck.out.gf.Abar1',
    'memory.bytecode.RecordCheck.out.gf.Abar2', 'memory.bytecode.RecordCheck.out.gf.Abar3',
    'memory.bytecode.RecordCheck.out.gf.Abar4', 'memory.bytecode.RecordCheck.out.gf.G',
    'memory.bytecode.RecordCheck.out.gf.a', 'memory.bytecode.RecordCheck.out.gf.b',
    'memory.bytecode.RecordCheck.out.gf.p',
)


def check_counts():
    pair = pair_vector()
    rows, _ = FW.protocol_binary_rows(22, 17, None)
    elements = [x for x in pair if not x.startswith('header.')]
    assert len(elements) == FW.total(rows) == 164, (len(elements), FW.total(rows))
    assert sum('.out.gf.' in x and 'RecordCheck' in x for x in pair) == rows['RecordCheck'][1] == 29
    assert sum('.round' in x for x in pair) == rows['RecordCheck'][0] == 119


def check():
    check_counts()
    generated = pair_vector()
    assert generated == list(FROZEN_PAIR)
    assert encode(generated) == encode(FROZEN_PAIR)
    swapped = list(FROZEN_PAIR)
    k = len(swapped) // 2
    swapped[k], swapped[k + 1] = swapped[k + 1], swapped[k]
    assert sorted(swapped) == sorted(FROZEN_PAIR) and encode(swapped) != encode(FROZEN_PAIR)
    old = pair_superseded()
    assert sorted(old) == sorted(FROZEN_PAIR) and encode(old) != encode(FROZEN_PAIR)
    print('PASS: pair wire order, values, and permutation controls')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.parse_args()
    check()
