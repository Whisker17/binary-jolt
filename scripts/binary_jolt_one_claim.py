#!/usr/bin/env python3
"""One-claim algebra and deterministic hosted scheduling, using only the standard library.

Run with --check to verify the continuation algebra and degree merging.
Counts are family increments at the same committed geometry."""
from __future__ import annotations

import argparse
import json
import sys
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]


import binary_jolt_segments_ledger as SL
import binary_jolt_grinding_ledger as L
import binary_jolt_composition_bound as C
import binary_jolt_configuration_counts as CF
C.ledger = L
H = C.H
# Native hosts of the one-lane mirror design: batch
# The inner sum-check's index is reserved. reduce.cycles is never a host.
NAMES = ('spartan.outer', 'router.slots', 'router.cycles', 'memory.read', 'memory.value', 'memory.bytecode')
# A tree layer that no native batch hosts and that runs before the first native batch
# is its own batch, after commit (precompiles §7).


def rounds(t, b, a, *, segments=(), implemented=False):
    """Native round batches in protocol order, (rounds, degree) each:

    spartan.outer (6 + log T, 3), router.slots, router.cycles, memory.read, memory.value,
    memory.bytecode and reduce.cycles, whose degree is max(d_bytecode + 1, d_ram + 1, 3)
    with ChunkMirror (mirror-one-lane §D7). binary_jolt_composition_bound.mirror_entries
    converts the grinding ledger's implemented front end to this form. `implemented=True`
    gives the eight pre-mirror batches (including the inner sum-check), pinned to the implemented
    protocol until the implementation PR regenerates the Rust Keccak budget fixture.
    """
    entries = L.front_end_entries(t, b, a, segments=segments)
    return [(n, d) for kind, n, d in (entries if implemented else C.mirror_entries(entries))
            if kind == 'rounds']


def protected(name, degree):
    if not degree:
        return []
    g = SL.ceil_log2(degree)
    return ([(name + ' seed', 0, F(0))] if g else []) + [(name, g, degree * H)]


def phase_rounds(name, ds):
    return [p for i, d in enumerate(ds) for p in protected(f'{name} r{i}', d)]


def charge(ph):
    return (sum(bool(g) for _, g, _ in ph),
            sum(L.expected_nonce_bytes(g) for _, g, _ in ph),
            L.expected_hashes(g for _, g, _ in ph))


@lru_cache(None)
def round_charge(degrees):
    return charge(phase_rounds('round', degrees))


def merged_degrees(native, members):
    """Native window stays intact at the tail; new members use tail windows too."""
    n, d = native
    length = max([n] + [m for m, _ in members])
    return [max([d if i >= length - n else 1] +
                [e if i >= length - m else 1 for m, e in members])
            for i in range(length)]


def growth_phases(w_C, name):
    return phase_rounds(name, [2] * w_C) if w_C > 8 else []


MASK = (1 << 128) - 1


def mul(x, y):
    z = 0
    while y:
        if y & 1:
            z ^= x
        x <<= 1
        if x >> 128:
            x ^= (1 << 128) | 0x87
        y >>= 1
    return z & MASK


def fold(v, r):
    v = list(v)
    for q in r:
        v = [x ^ mul(q, x ^ y) for x, y in zip(v[::2], v[1::2])]
    assert len(v) == 1
    return v[0]


def algebra_check():
    # Two row variables, two column/sheet variables. The row restriction of
    # Omega*Bits is NOT the product of row restrictions until sum-check ends.
    bits = [((i * 7 + 3) >> 2) & 1 for i in range(16)]
    omega = [(1 << (i + 20)) ^ (i * 13 + 1) for i in range(16)]
    r = [0x12983, 0x34576]
    q = [0x38491, 0xabcdef]
    vals = [fold(bits[4*x:4*x+4], r) for x in range(4)]
    weights = [fold(omega[4*x:4*x+4], r) for x in range(4)]
    u = 0
    for x, y in zip(vals, weights):
        u ^= mul(x, y)
    # The column continuation initial claim equals the cycle endpoint.
    gamma = [17, 31, 129, 413]
    for c_f in (0, 1, 0x123497):
        native = mul(vals[0], vals[1]) ^ vals[3]
        final_claim = native ^ mul(c_f, u)
        residual = final_claim ^ native
        target = residual
        for x, y in zip(vals, gamma):
            target ^= mul(x, y)
        new = 0
        for x, y, z in zip(vals, weights, gamma):
            new ^= mul(x, mul(c_f, y) ^ z)
        assert new == target
    assert fold(vals, q) == fold(bits, r + q)
    # A trace point with growth coordinate zero cannot constrain growth bits.
    assert fold([0, 1], [0]) == 0 and fold([0, 1], [17]) == 17
    # False C chosen after a known column challenge can vanish at that point.
    assert fold([17, 16], [17]) == 0


def check():
    algebra_check()
    assert merged_degrees((4, 3), [(2, 6)]) == [3, 3, 6, 6]
    print('PASS: one-claim continuation, zero coefficient and growth separation')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    parser.parse_args()
    check()
