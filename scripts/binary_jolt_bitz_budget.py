#!/usr/bin/env python3
"""Independent pre-q grinding inventory for the BitZ integer section.

The input schedules are frozen planner vectors; the auxiliary events come from
its real admitted WHIR manifest, never the P6 closing-byte stand-in. Native
hosted rounds are excluded because the native front-end ledger prices their
maximum degrees once. Run --check, or --write to update the integer fixture.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import binary_jolt_grinding_ledger as L
import f128_johnson_committed as J
import binary_jolt_ra_layout as RA
import binary_jolt_composition_bound as C
import binary_jolt_segments_ledger as SL

FIXTURE = ROOT / 'crates/binary-jolt-verifier/tests/fixtures/bitz_budget.json'
VECTORS = ROOT / 'crates/binary-jolt-verifier/tests/vectors/binary_jolt_bitz_planner_vectors.json'
MANIFEST = ROOT / 'scripts/binary_jolt_johnson_schedules.json'
# Fixed and sampled primes, zero-record-variable terminals, comparison-only,
# decoder-only 32/64-bit, joint, sign-extension-only, and several auxiliary depths.
PROOF_ROWS = (0, 3, 6, 7, 83, 96, 106, 110, 114, 158, 160, 162, 181)
MAX_GRINDING_BITS = int(re.search(
    r'pub const MAX_GRINDING_BITS: u32 = (\d+);',
    (ROOT / 'crates/binary-jolt-keccak/src/nonce.rs').read_text()).group(1))
POLICY = (ROOT / 'crates/binary-jolt-verifier/src/grinding/policy.rs').read_text()
CLASS_MAXIMA = {name: int(re.search(r'pub const '+name+r': u32 = (\d+);', POLICY).group(1))
                for name in ('DEFAULT_MAX_BITS', 'BITZ_PRIME_MAX_BITS')}
AUXILIARY = frozenset(('AuxiliaryCommitSamples', 'AuxiliaryBridge',
                       'AuxiliaryFold', 'AuxiliaryQueries', 'AuxiliaryBatch',
                       'AuxiliaryClosing', 'AuxiliarySamples'))
PRIME = frozenset(('PrimeProjection', 'FqJoint', 'FqOuter', 'FqLambda', 'FqInner'))
COMPARISON = frozenset(('DIVU', 'REMU', 'DIVUW', 'REMUW', 'DIV', 'DIVW'))
DECODER = frozenset(('REM', 'REMW'))
SIGN_EXTENSION = frozenset(('MULW', 'DIVW', 'DIVUW', 'REMW', 'REMUW'))


def bits(loss: int) -> int:
    return (loss - 1).bit_length() if loss else 0


def fq_bits(loss: int, q: int) -> int:
    g = 0
    while q << g < loss << 128:
        g += 1
    return g


def expected_hashes(difficulty: int, count: int) -> int:
    if not 0 <= difficulty <= MAX_GRINDING_BITS:
        raise ValueError(f'invalid difficulty {difficulty}')
    if difficulty == 0:
        return 0
    return count << difficulty


def auxiliary_variables(levels) -> int:
    if len(levels) <= 1:
        return 0
    partial = levels[0][0] - levels[0][1] + 7
    return max(partial + int(len(levels) > 2), 9)


def inventory(row: dict) -> dict:
    events = Counter()
    def add(name, difficulty, count=1):
        expected_hashes(difficulty, count)
        maximum = (CLASS_MAXIMA['DEFAULT_MAX_BITS'] if name in AUXILIARY else
                   CLASS_MAXIMA['BITZ_PRIME_MAX_BITS'] if name in PRIME else MAX_GRINDING_BITS)
        if difficulty > maximum:
            raise ValueError(f'{name} exceeds its class maximum')
        if count:
            events[name, difficulty] += count

    plan, counts = row['plan'], row['counts']
    prime = plan['prime']
    q = int(prime['fixed']) if 'fixed' in prime else prime['eighths'] * (1 << (125-plan['r_max']))
    add('PrimeProjection', prime.get('projection_grind', 0))
    for name, loss, count in (
        ('FqJoint', row['m'] + int(bool(row['guards'])), 1),
        ('FqOuter', 2, row['m']), ('FqLambda', 1, 1),
        ('FqInner', 2, row['log_n']),
    ):
        add(name, fq_bits(loss, q), count)

    levels = plan['levels']
    column_log = max(n-r for n, r, _ in levels)
    slot_log = (2*len(levels)-2).bit_length()
    max_height = max(max(r for _, r, _ in levels), 7 if len(levels) > 1 else 0)
    layers = (max_height+1)//2
    add('ExponentColumn', bits(column_log), int(column_log != 0))
    add('ExponentSlot', bits(slot_log), int(slot_log != 0))
    for layer in range(layers):
        parent = column_log + 2*layer + slot_log
        add('ExponentRound', bits(4), parent)
        add('ExponentChild', bits(2))

    add('EquationCombination', 0)
    caps = {name: (count-1).bit_length() for name, count in counts.items()}
    comparison = max((caps[c] for c in COMPARISON & counts.keys()), default=None)
    sign_extension = max((caps[c] for c in SIGN_EXTENSION & counts.keys()), default=None)
    variables = auxiliary_variables(levels)
    loss = max(comparison+7 if comparison is not None else 0,
               sign_extension+6 if sign_extension is not None else 0,
               int(bool(DECODER & counts.keys()) or variables != 0))
    add('SparsePrologue', bits(loss), int(loss != 0))

    if variables:
        manifest = json.loads(MANIFEST.read_text())
        schedule = next(r for r in manifest['traces']+manifest['auxiliary']
                        if r['t'] == variables-8 and r['set'] == f"r{plan['rate_log']}-s1")
        for i, level in enumerate(schedule['levels']):
            previous = schedule['levels'][i-1] if i else None
            phases, samples = J.entry_phases(level, i, previous, 'trace', schedule['mu'])
            if i == 0:
                add('AuxiliaryCommitSamples', 0, samples)
                add('AuxiliaryBridge', phases[-1][1])
            for g in level.get('gf', []):
                add('AuxiliaryFold', g)
            if not level.get('all', False):
                add('AuxiliaryQueries', level['gq'])
            if i+1 < len(schedule['levels']):
                following, _ = J.entry_phases(schedule['levels'][i+1], i+1, level, 'trace', schedule['mu'])
                add('AuxiliarySamples', 0, 2 if schedule['levels'][i+1]['kind'] == 'johnson' else 0)
                add('AuxiliaryBatch', following[-1][1])
        for g in schedule['closing_g']:
            add('AuxiliaryClosing', g)
    charges = {aux: sum(expected_hashes(g, count) for (name, g), count in events.items()
                        if (name in AUXILIARY) == aux) for aux in (False, True)}
    return dict(counts=counts, log_t=row['log_t'],
                events=[[name, g, count] for (name, g), count in sorted(events.items())],
                nonopening_hashes=str(charges[False]), auxiliary_hashes=str(charges[True]))


def hosting_row(t, b, a, counts, gf=0, cl=0, keccak=0, d=None, levels=None):
    """Retained record hosting before the port schedule is added.

    `d` is the admitted packed pointer's chunk count, a geometry input like `b` and `a`:
    the Rust selector tests own the pointer choice, and the Rust check asserts it."""
    families = tuple((name, exponent-1) for name, exponent in (('gf', gf), ('clmul', cl)) if exponent)
    if keccak:
        n, kd = keccak-1, (t+4)//5
        indicators = sum(1 << w for w in RA.balanced_widths(t, kd))
        blocks = tuple(k for k in range(indicators.bit_length()-1, -1, -1) if indicators >> k & 1)
        segments = (n+11,)*4 + tuple(n+5+k for _ in range(3) for k in blocks) + (n+7,)
    else:
        segments = ()
    layout = RA.choose_layout(b, a, log_T=t, segments=segments, families=families)
    entries = L.front_end_entries(t, b, a, chunk_rule=lambda _b, _a: (layout.bytecode_widths, layout.ram_widths))
    native = [entry[1:] for entry in C.mirror_entries(entries) if entry[0] == 'rounds']
    names = ('Outer', 'Slots', 'Cycles', 'Read', 'Value', 'Bytecode', 'Reduction')
    widths = {name: [degree]*rounds for name, (rounds, degree) in zip(names, native)}
    def merge(before, member):
        n = max(len(before), len(member))
        return [max(x, y) for x, y in zip([1]*(n-len(before))+before, [1]*(n-len(member))+member)]
    if gf:
        # Pair reads raise the 32-register member's high-aligned window to degree four.
        widths['Read'] = merge(widths['Read'], [4]*(t+5))
    if keccak:
        widths['Bytecode'] = merge(widths['Bytecode'], [kd+2]*n)
    binary = [SL.gf_family(t, gf-1, d_ptr=layout.d_ptr)] if gf else []
    if cl:
        binary.append(SL.clmul_family(t, cl-1, d_ptr=layout.d_ptr))
    binary_records = SL.record_check_degrees(t, binary, slot_degree=2) if binary else []
    link = SL.link_degree(t, binary)
    for opcode, count in counts.items():
        log_capacity = (count-1).bit_length()
        if opcode in COMPARISON:
            widths['Outer'] = merge(widths['Outer'], [3]*6 + [2]*6 + [5]*log_capacity)
        if opcode in DECODER:
            bits_in_word = 5 if opcode.endswith('W') else 6
            widths['Outer'] = merge(widths['Outer'], [2]*(bits_in_word+6) + [4]*log_capacity)
    if levels is not None:
        variables = auxiliary_variables(levels)
        widths['Outer'] = merge(widths['Outer'], [2]*variables)
    if counts:
        # The live mask is folded into the weight table. The mirror and
        # padding checks still have degree three.
        records = [max(d+1, 3)]*(sum(counts.values())-1).bit_length()
        widths['Bytecode'] = merge(widths['Bytecode'], records)
    widths['Bytecode'] = merge(widths['Bytecode'], binary_records)
    return dict(log_t=t, b=b, a=a, counts=counts, retained=dict(gf=gf, cl=cl, keccak=keccak),
                **({'pointer_chunks': d} if counts else {}),
                **({'auxiliary_rounds': variables} if levels is not None else {}),
                outer_degrees=widths['Outer'], read_degrees=widths['Read'], value_degrees=widths['Value'],
                bytecode_degrees=widths['Bytecode'], link_degree=link,
                reduction_member_count=int(bool(counts or binary or keccak)))


def hosting_rows(vectors):
    aux = vectors[6]
    return [hosting_row(*args) for args in (
        (4, 4, 6, {}, 0, 0, 0),
        (4, 4, 6, {'MUL': 1}, 0, 0, 0, 1),
        (8, 5, 10, {}, 0, 1, 0),
        (8, 5, 10, {}, 1, 0, 0),
        (8, 17, 14, {}, 6, 0, 0),
        (4, 4, 6, {'MULW': 3}, 0, 0, 10, 1),
        (12, 20, 6, {'MUL': 3}, 0, 0, 13, 3),
        (12, 4, 6, {'MUL': 1024, 'DIVW': 3}, 3, 4, 10, 2),
        (12, 20, 20, {'REMW': 64}, 0, 0, 10, 3),
        (24, 20, 20, {'MUL': 1048576, 'DIVU': 3}, 8, 9, 15, 4),
        (24, 20, 20, {'MUL': 3}, 0, 0, 20, 8),
        (aux['log_t'], 4, 6, aux['counts'], 0, 0, 0,
         3, aux['plan']['levels']),
        (RA.LOG_T_MAX, 4, 5, {'MULW': 1}, 0, 0, 0, 12),
    )]

def certificate() -> dict:
    vectors = json.loads(VECTORS.read_text())['proofs']
    return dict(schema='bitz-grinding-inventory-v2',
                source='default-version frozen planner vectors and admitted WHIR events',
                rows=[inventory(vectors[i]) for i in PROOF_ROWS], hosting_rows=hosting_rows(vectors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    value = certificate()
    if args.write:
        # One event inventory per line keeps this generated fixture below the file cap.
        FIXTURE.write_text('{"schema":'+json.dumps(value['schema'])
                           +',\n"source":'+json.dumps(value['source'])+',\n"rows":[\n'
                           +',\n'.join(json.dumps(row, separators=(',', ':')) for row in value['rows'])+'\n],\n\"hosting_rows\":[\n'
                           +',\n'.join(json.dumps(row, separators=(',', ':')) for row in value['hosting_rows'])+'\n]}\n')
    if args.check or not args.write:
        assert json.loads(FIXTURE.read_text()) == value, 'stale BitZ grinding inventory fixture'
        print(f"Verified {len(value['rows'])} independent BitZ grinding inventories")


if __name__ == '__main__':
    main()
