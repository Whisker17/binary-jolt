"""Reference planner rules and cost inventory of the BitZ integer argument.

`binary_jolt_bitz_check.py` loads this module by path; it is not a prover.
Every rule here is a deterministic function of public statement data. Byte
counts are 16 bytes per H or Fq element. The auxiliary opening uses the
trace-role rows of `scripts/binary_jolt_johnson_schedules.json` (rates 1/2 to
1/16) and of `scripts/binary_jolt_bitz_aux_schedules.json` (rates 2^-5 to 2^-10,
the same search) as a stand-in until the auxiliary manifest of spec section 13
(gate A3) exists.
"""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
import importlib.util
import json
import math
from pathlib import Path
import re
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
EL = 16
LOG_T_MAX = 31
MAX_LOG_ROWS = 32
BITZ_PRIME_MAX_BITS = int(re.search(
    r'pub const BITZ_PRIME_MAX_BITS: u32 = (\d+);',
    (ROOT / 'crates/binary-jolt-verifier/src/grinding/policy.rs').read_text()).group(1))

# Pinned M catalog (spec 3.1): (w, logical Fq bits, committed advice bits,
# defect bits D_c, comparison class, packed-REM decoder, Fq rows).
M_CATALOG = {
    'MUL': (64, 256, 64, 128, False, False, 1), 'MULH': (64, 256, 64, 128, False, False, 1),
    'MULHSU': (64, 256, 64, 128, False, False, 1), 'MULHU': (64, 256, 64, 128, False, False, 1),
    'MULW': (32, 128, 32, 64, False, False, 1),
    'DIVU': (64, 257, 64, 128, True, False, 2), 'REMU': (64, 257, 64, 128, True, False, 2),
    'DIVUW': (32, 129, 32, 64, True, False, 2), 'REMUW': (32, 129, 32, 64, True, False, 2),
    'DIV': (64, 258, 64, 128, True, False, 4), 'DIVW': (32, 130, 32, 64, True, False, 4),
    'REM': (64, 320, 64, 128, False, True, 4), 'REMW': (32, 160, 32, 64, False, True, 4),
}


def _bigint_catalog():
    """One class per Xbigint flavour, slot by slot with MULMOD before INVMOD, from the
    independent arithmetic checker. Widths, logical bits (the views A, B, C, S and Q),
    committed advice bits (S and Q) and the defect bits (the larger of the main and guard
    residual bounds) come from its rows. The Xbigint class design fixes the rest:
    the guard C + S = p - 1 makes C canonical, so no class is a comparison or packed-REM
    class, and each record has two Fq rows, the main equation and the guard."""
    path = ROOT / 'scripts/binary_jolt_bigint_check.py'
    spec = importlib.util.spec_from_file_location('binary_jolt_bigint_check', path)
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    catalog, views = {}, {}
    for row in checker.check():
        curve, modulus = row['modulus_name'].split()
        slot = curve.lower().replace('-', '') + ('_scalar' if modulus == 'n' else '')
        op = {'MULMOD': 'mul', 'INVMOD': 'inv'}[row['op']]
        catalog[f'{slot}_{op}'] = (row['width'], row['logical_bits'], row['advice_bits'],
                                   row['D'], False, False, 2)
        # C occurs in both the main equation and the guard.
        views[f'{slot}_{op}'] = ([(row['width'], 1)] * (2 if op == 'mul' else 1)
                                 + [(row['width'], 2), (row['slack_bits'], 1), (row['quotient_bits'], 1)])
    return catalog, views


BIG_CATALOG, BIG_VIEWS = _bigint_catalog()
CATALOG = {**M_CATALOG, **BIG_CATALOG}
# Wire class ids and P1 tie order: the M classes in MOpcode::ALL order, then the bigint classes.
CLASS_ORDER = ('MUL', 'MULH', 'MULHSU', 'MULHU', 'DIV', 'DIVU', 'REM', 'REMU', 'MULW', 'DIVW',
               'DIVUW', 'REMW', 'REMUW', *BIG_CATALOG)
assert sorted(CLASS_ORDER) == sorted(CATALOG)
# The secp256k1 recovery census of bigint-ecrecover-benchmarks.md (ecrecover-xbigint.elf):
# MULMOD p and n, INVMOD p and n calls.
RECOVERY_CALLS = {'secp256k1_mul': 2467, 'secp256k1_scalar_mul': 8,
                  'secp256k1_inv': 1, 'secp256k1_scalar_inv': 1}
MIXES = {
    'mul': {'MUL': 1.0},
    'div': {'DIVU': .25, 'REMU': .25, 'DIV': .25, 'REM': .25},
    'word': {'MULW': .4, 'DIVW': .15, 'DIVUW': .15, 'REMW': .15, 'REMUW': .15},
    'mixed': {'MUL': .5, 'MULHU': .1, 'DIVU': .1, 'DIV': .1, 'REM': .1, 'MULW': .1},
    # mixed plus a tenth as many bigint records, spread evenly so every flavour is priced.
    'mixed+big': {'MUL': .5, 'MULHU': .1, 'DIVU': .1, 'DIV': .1, 'REM': .1, 'MULW': .1,
                  **{c: .1/len(BIG_CATALOG) for c in BIG_CATALOG}},
    # A measured workload: the recovery census.
    'bigint': {c: k/sum(RECOVERY_CALLS.values()) for c, k in RECOVERY_CALLS.items()},
}
# Starting rate 2^-r of the trace-role rows, by row name. r <= 4 rows come from the trace
# manifest; the others from the auxiliary file, which covers t <= AUX_T_MAX.
RATE_DENOMINATOR = {f'r{r}-s1': 1 << r for r in range(1, 11)}
RATE_SETS = {name: f'1/{den}' for name, den in RATE_DENOMINATOR.items()}
AUX_T_MAX = 22

_J = json.loads((ROOT/'scripts/binary_jolt_johnson_schedules.json').read_text())
_A = json.loads((ROOT/'scripts/binary_jolt_bitz_aux_schedules.json').read_text())
JOHNSON = {}
for _row in _J['traces']+_A['rows']:
    _work = sum(2**g for lv in _row['levels'] for g in lv.get('gf', []))
    _work += sum(2**lv['gq'] for lv in _row['levels'] if lv.get('gq'))
    _work += sum(2**g for g in _row['closing_g'] if g)
    JOHNSON[(_row['set'], _row['t'])] = (Fraction(int(_row['bytes'][0]), int(_row['bytes'][1])), _work)


def next2(x: int) -> int:
    return 1 << (x-1).bit_length() if x > 0 else 0


def workload(mix: str, records: int) -> dict:
    return {c: max(1, round(f*records)) for c, f in MIXES[mix].items()}


# ---- P1 logical layout --------------------------------------------------------------
def spans(length: int):
    """(start, log height) of aligned spans, widest first."""
    first = 0
    while first < length:
        log = (length-first).bit_length()-1
        yield first, log
        first += 1 << log


def slot_spans(caps: dict):
    """(class, first rank, log height, slot base) of each outer block."""
    ranks = [(-log, i, first) for i, c in enumerate(CLASS_ORDER)
             for first, log in spans(caps.get(c, 0))]
    base = 0
    for neg_log, i, first in sorted(ranks):
        yield CLASS_ORDER[i], first, -neg_log, base
        base += 1 << -neg_log


def layout(counts: dict, policy: str = 'rule'):
    """Historical sections 12 and 14 round each class before choosing widths."""
    caps = {c: next2(k) for c, k in counts.items()}
    return capacity_layout(caps, 'minimize' if policy == 'rule' else policy)


def capacity_layout(caps: dict, policy: str = 'rule'):
    """Epoch-5 P1 returns (N, area-ordered piece sizes, split classes).
    'rule' widens classes to Q(b) inside the spare domain bits to maximize bit
    pieces saved, breaking ties by fewest spare bits spent and least widening
    mask in catalogue order. 'minimize' preserves the historical least split-mask
    tie-break for section 12/14 inventory tables. 'pad' widens every class."""
    eligible = [c for c in CLASS_ORDER if caps.get(c) and CATALOG[c][1].bit_count() > 1]
    if policy == 'pad':
        split = set()
    elif policy == 'split':
        split = set(eligible)
    elif policy == 'minimize':
        # Historical section 12/14 inventory tie-break: fewest pieces, least split mask.
        target = next2(sum(CATALOG[c][1]*k for c, k in caps.items()))
        padded = sum(next2(CATALOG[c][1])*k for c, k in caps.items())
        choices = [
            ((next2(CATALOG[c][1])-CATALOG[c][1])*caps[c],
             (CATALOG[c][1].bit_count()-1)*caps[c].bit_count())
            for c in eligible
        ]
        def masks():
            for mask in range(1 << len(eligible)):
                savings = pieces = 0
                for i, (saving, cost) in enumerate(choices):
                    if mask >> i & 1:
                        savings += saving
                        pieces += cost
                if padded-savings <= target:
                    yield pieces, mask
        _, mask = min(masks())
        split = {c for i, c in enumerate(eligible) if mask >> i & 1}
    else:
        logical = sum(CATALOG[c][1]*k for c, k in caps.items())
        spare = next2(logical)-logical
        choices = [
            ((next2(CATALOG[c][1])-CATALOG[c][1])*caps[c],
             (CATALOG[c][1].bit_count()-1)*caps[c].bit_count())
            for c in eligible
        ]
        best = (0, 0, 0)
        for mask in range(1 << len(eligible)):
            cost = saved = 0
            for i, (c, s) in enumerate(choices):
                if mask >> i & 1:
                    cost += c
                    saved += s
            if cost <= spare and (-saved, cost, mask) < (-best[0], best[1], best[2]):
                best = (saved, cost, mask)
        widen = best[2]
        split = {c for i, c in enumerate(eligible) if not (widen >> i & 1)}
    sizes = []
    for c, _, h, _ in slot_spans(caps):
        b = CATALOG[c][1]
        if c in split:
            sizes.extend(1 << (h+j) for _, j in spans(b))
        else:
            sizes.append(next2(b) << h)
    sizes.sort(reverse=True)
    return next2(sum(sizes)), sizes, split


# ---- P2 defect bound, prime interval and grinding ------------------------------------
def defect_bits(counts: dict) -> int:
    return max(CATALOG[c][3] for c in counts)


# The vector generator loads the planner by path, including from other checkouts.
_prime_spec = importlib.util.spec_from_file_location(
    'binary_jolt_bitz_prime', Path(__file__).with_name('binary_jolt_bitz_prime.py'))
_prime = importlib.util.module_from_spec(_prime_spec)
_prime_spec.loader.exec_module(_prime)
INTERVAL_CANDIDATES = _prime.INTERVAL_CANDIDATES
MR_BASES, SAMPLER_CAP, DRAW_CAP = _prime.MR_BASES, _prime.SAMPLER_CAP, _prime.DRAW_CAP
TD_PRIMES = _prime.TD_PRIMES
W_TD = 1                                            # one trial division; a guess
bad_prime_count = _prime.bad_prime_count
prime_count_floor = _prime.prime_count_floor
exact_q_grind = _prime.exact_q_grind
expected_grind_work = _prime.expected_grind_work
fq_sites = _prime.fq_sites
choose_interval = _prime.choose_interval
fixed_prime = _prime.fixed_prime
check_proth = _prime.check_proth
mr_test_mults = _prime.mr_test_mults
is_probable_prime = _prime.is_probable_prime
log2_prime_lower = _prime.log2_prime_lower


def projection_grind(defect: int, low: Fraction, high: Fraction) -> int:
    return _prime.projection_grind(defect, low, high, prime_count_floor)


def sampler_cost(low: Fraction, high: Fraction, bases: int = MR_BASES, liars: bool = True,
                 tails: bool = False):
    return _prime.sampler_cost(low, high, bases, liars, tails, w_fq=W_FQ, w_perm=W_PERM,
                               w_td=W_TD, sponge_rate=SPONGE_RATE)


# ---- P5 recursive BitZ schedule --------------------------------------------------------
def tree_elements(n: int, r: int, compressed: bool = True, arity_log: int = 2) -> int:
    """Product-tree messages for 2^n leaves and row exponent r."""
    k, layers = 1 << arity_log, r//arity_log
    per = k if compressed else k+1
    total = sum(per*(n-arity_log*l)+k for l in range(1, layers+1))
    rest = r-arity_log*layers
    if rest:
        top = 1 << rest
        total += (top if compressed else top+1)*(n-r)+top
    return total


def aux_closing(cap_bits: int, rate_set: str = 'r3-s1'):
    """Stand-in auxiliary closing: root 64 B, Johnson opening at t=log2(cap)-8,
    and a linear reduction of 2(log2 cap-7)+128 elements (cost-model report)."""
    if not cap_bits:
        return Fraction(0), 0
    t = max(1, cap_bits.bit_length()-1-8)
    if t > MAX_LOG_ROWS:
        return Fraction(10**12), 10**12
    opening, work = JOHNSON[(rate_set, t)]
    return 64+opening+EL*(2*(cap_bits.bit_length()-1-7)+128), work


# ---- verifier work (spec 12.1) -----------------------------------------------------------
# Unit: one GF(2^128) multiplication. A fixed-base exponentiation g^e, e < 2^128,
# uses the static 8-bit window table (16 windows x 255 entries) and at most 15
# multiplications. W_FQ and W_PERM are latency-bound costs measured on one M4 laptop
# core (F128 product 3.859 ns, 128-bit Montgomery product 6.343 ns, Keccak-f 117.99 ns).
W_H, W_FQ, W_EXP, W_PERM = 1, Fraction(41, 25), 15, Fraction(153, 5)
UNIT_NS = 3.859
W_BITZ = 131_072                                    # historical sweep and Xbigint
C6_WORK_BUDGET = 262_144
SPONGE_RATE = 128                                   # transcript duplex rate in bytes (16 lanes)
CONTROL_W = {18: 286_000, 20: 361_000, 22: 434_000}  # measured M-free verifier, by log T
# H multiplications per GKR round and per GKR layer, indexed (arity two, arity four): the
# verifier's normalized A+1 and 2A-2, including a zero-variable layer's direct product check.
GKR_ROUND_H, GKR_LAYER_H = (3, 5), (2, 6)


def gkr_layer_shapes(n: int, r: int, arity_log: int = 2):
    """(arity_log, rounds) of each layer from the root down: a binary top layer when r is odd."""
    top = r % arity_log
    layers = [(top, n-r)] if top else []
    return layers+[(arity_log, n-r+top+arity_log*l) for l in range(r//arity_log)]


def gkr_rounds(n: int, r: int, arity_log: int = 2) -> int:
    return sum(rounds for _, rounds in gkr_layer_shapes(n, r, arity_log))


def gkr_h(n: int, r: int, arity_log: int = 2) -> int:
    return sum(GKR_ROUND_H[a-1]*rounds+GKR_LAYER_H[a-1] for a, rounds in gkr_layer_shapes(n, r, arity_log))


def level_cost(n: int, r: int, terminal: bool, first: bool = True):
    """(elements, H mults, Fq mults, exponentiations) outside the batch.

    Row bases (spec 12.1): the first level evaluates R bases g^lift(a_i) directly.
    A later level's row coefficient is 2^k c'_j mod q with the bit position k in
    its low seven row coordinates, so each block of 128 rows is one seed
    exponentiation and 127 steps beta <- beta^2 (g^-q)^[2a >= q], at most two H
    multiplications each. With r < 7 the rows are the constants g^(2^k)."""
    equations = 2 if terminal else 3
    row_scalings = (1 << r)+(0 if terminal else 128)
    h = 2*(1 << r)+row_scalings+equations
    if first:
        fq = exps = 1 << r
        exps += 0 if terminal else 1                  # g^(-q), shared by later levels
    elif r >= 7:
        fq = exps = 1 << (r-7)
        h += 2*((1 << r)-exps)
    else:
        fq = exps = 0
    if terminal:
        c = 1 << (n-r)
        return c, h+3*c, fq+c, exps+c
    return 0, h+2*128, fq, exps


def level_work(n, r, terminal, first: bool = True):
    _, h, fq, exps = level_cost(n, r, terminal, first)
    return W_H*h+W_FQ*fq+W_EXP*exps


def recurrence_saving(levels) -> int:
    """Work the 12.1 row-base recurrence saves against direct exponentiation."""
    later = levels[1:]                              # direct pricing has no g^(-q)
    return round(sum(level_work(*lv)-level_work(*lv, False)-(0 if lv[2] else W_EXP) for lv in later)
                 - (W_EXP if later else 0))


def level_totals(levels, first: bool = True):
    totals = [0, 0, 0, 0]
    for i, level in enumerate(levels):
        totals = [a+b for a, b in zip(totals, level_cost(*level, first and i == 0))]
    return totals


@lru_cache(None)
def batch_counts(columns: int, rows: int, length: int):
    """(Elements, rounds, layers, derived inputs) of the arity-four batch."""
    if length == 0:
        return 0, 0, 0, 0
    occupied = 2*length-1
    padded_rows = max(rows, 7) if length > 1 else rows
    layers = (padded_rows+1)//2
    top_dimension = columns+(occupied-1).bit_length()
    rounds = layers*(top_dimension+layers-1)
    return length-1+occupied+4*(rounds+layers), rounds, layers, layers-int(layers > 0 and top_dimension == 0)


def batch_geometry(levels):
    return (max((n-r for n, r, _ in levels), default=0),
            max((r for _, r, _ in levels), default=0), len(levels))


def batch_h(rounds, layers):
    return GKR_ROUND_H[1]*rounds+GKR_LAYER_H[1]*layers


def aux_live_bits(levels):
    return sum(1 << (n-r+7) for n, r, terminal in levels if not terminal)


def schedule_totals(levels, first: bool = True):
    elements, h, fq, exps = level_totals(levels, first)
    fields, rounds, layers, _ = batch_counts(*batch_geometry(levels))
    return [elements+fields, h+batch_h(rounds, layers), fq, exps, rounds], aux_live_bits(levels)


def schedule_input_claims(levels):
    """Derived input values bound by the single driver, one per positive-dimensional layer."""
    return batch_counts(*batch_geometry(levels))[3]


def schedule_equations(levels):
    """Exponent/parity equations fixed before the independent combination draw."""
    return sum(2 if terminal else 3 for _, _, terminal in levels)


def combination_transcript_bytes(equations):
    """Combination absorbs no bytes and squeezes one H coefficient per equation."""
    return (0, EL * equations) if equations else (0, 0)


def transcript_work(plain, input_claims, m, n, equations):
    absorbed, squeezed = combination_transcript_bytes(equations)
    absorbed += plain+EL*(input_claims+int(m > 0)+int(n > 0))
    return W_PERM*(-(-absorbed//SPONGE_RATE)-(-squeezed//SPONGE_RATE))


def arity_compare(levels):
    """(Elements, rounds, GKR H multiplications) of isolated trees at arities four and two."""
    def count(arity_log):
        elements = rounds = h = 0
        for n, r, terminal in levels:
            trees = [(n, r)]+([] if terminal else [(n-r+7, 7)])
            elements += sum(tree_elements(a, b, True, arity_log) for a, b in trees)
            rounds += sum(gkr_rounds(a, b, arity_log) for a, b in trees)
            h += sum(gkr_h(a, b, arity_log) for a, b in trees)
        return elements, rounds, h
    return count(2), count(1)


# The mul schedules selected by the isolated pricing model before batched pricing.
ISOLATED_MUL_ROWS = {
    18: (12,), 22: (11,), 26: (11, 12), 30: (11, 11, 11, 11), 32: (10, 12, 11, 10, 10),
}


def isolated_arity_experiment(n):
    """Section 5.3 byte and work deltas, with both work estimates on isolated forests."""
    original_n = n
    rows = ISOLATED_MUL_ROWS[n]
    levels = []
    for i, r in enumerate(rows):
        levels.append((n, r, i == len(rows)-1))
        n = n-r+7
    (e4, r4, h4), (e2, r2, h2) = arity_compare(levels)
    n, defect, m, fq_rows, mults = mix_input('mul', original_n)
    fq_elements, fq_work = fq_part(m, n, fq_rows, mults)
    _, interval, _ = choose_interval(defect, m, n, max(rows), 1)
    high = Fraction(1 << (128-max(rows)))
    sampler = sampler_cost(high*interval, high)['expected']
    terminal_n, terminal_r, _ = levels[-1]
    plain = EL*(e2+len(levels)-1+(1 << (terminal_n-terminal_r))+fq_elements)
    claims = sum(v > 0 for a, b, terminal in levels
                 for leaves, height in ([(a, b)] if terminal else [(a, b), (a-b+7, 7)])
                 for _, v in gkr_layer_shapes(leaves, height, 1))
    non_gkr = sum(level_work(*level, i == 0) for i, level in enumerate(levels))
    work = fq_work+non_gkr+W_H*h2+W_PERM*r2+sampler
    work += transcript_work(plain, claims, m, n, schedule_equations(levels))
    return EL*(e2-e4), r4, r2, round(W_H*(h2-h4)+W_PERM*(r2-r4)), work > W_BITZ


def spec_schedule(n: int, r: int, terminal_columns: int = 128):
    """The superseded rule at 089c9baabe: constant r, stop when C <= 128."""
    levels = []
    while True:
        re = min(r, n)
        terminal = 1 << (n-re) <= terminal_columns
        levels.append((n, re, terminal))
        if terminal:
            return tuple(levels)
        n = n-re+7


# ---- P5 schedule program (spec 12.2) -----------------------------------------------------
class Tail(NamedTuple):
    elements: int
    work: Fraction
    levels: tuple
    columns: int
    rows: int


@lru_cache(None)
def tails(n: int, r_max: int, first: bool = True):
    """Pareto tails by additive cost at fixed batch dimensions and auxiliary geometry.

    A common prefix extends equal column and row maxima and equal lengths to
    equal batch dimensions. It fixes the auxiliary capacity in terms of
    whether the suffix has a nonterminal level, which the length determines.
    For complete chains the auxiliary capacity must agree before pruning.
    """
    groups = {}

    def add(tail):
        key = (tail.columns, tail.rows, len(tail.levels), aux_key(tail.levels) if first else None)
        if first:
            fields, rounds, layers, _ = batch_counts(tail.columns, tail.rows, len(tail.levels))
            tail = tail._replace(elements=tail.elements+fields,
                                 work=tail.work+W_H*batch_h(rounds, layers)+W_PERM*rounds)
        groups.setdefault(key, []).append(tail)

    for r in range(1, min(r_max, n)+1):
        terminal = (n, r, True)
        add(Tail(1 << (n-r), level_work(*terminal, first), (terminal,), n-r, r))
        if r >= 8 and n-r >= 1:
            head = (n, r, False)
            work = level_work(*head, first)
            for tail in tails(n-r+7, r_max, False):
                add(Tail(tail.elements, work+tail.work, (head,)+tail.levels,
                         max(n-r, tail.columns), max(r, tail.rows)))
    out = []
    for group in groups.values():
        group.sort(key=lambda tail: (tail.elements, tail.work, tail.levels))
        below = None                                # least work over fewer elements
        block = here = least_rows = None            # this element count: least work, least rows
        for tail in group:
            elements, work, levels = tail[:3]
            if elements != block:
                if here is not None:
                    below = here if below is None else min(below, here)
                block, here, least_rows = elements, work, levels
                dominated = below is not None and below <= work
            else:
                dominated = (below is not None and below <= work) or least_rows < levels
                least_rows = min(least_rows, levels)
            if not dominated:
                out.append(tail)
    return tuple(out)


def aux_key(levels):
    """Nonterminal tables 2^(n-r+7) strictly decrease (r >= 8), so the one-root
    capacity is 2^first, or 2^(first+1) with more than one table."""
    if len(levels) < 2:
        return 0, False
    n, r, _ = levels[0]
    return n-r+7, len(levels) > 2


# ---- P6 auxiliary root and rate ----------------------------------------------------------
AUX_SYMBOL_TARGET = 1 << 24     # bytes of initial code symbols a small root may fill (16 MiB)
AUX_RATE_LOG_BASE = 4           # every root may use rates down to 1/16
AUX_RATE_LOG_MAX = 8            # no root uses a rate below 1/256


def aux_rate_log_cap(cap_bits: int, target: int = AUX_SYMBOL_TARGET, log_max: int = AUX_RATE_LOG_MAX) -> int:
    """P6 taper: the largest log2(1/rate) admitted for a root of `cap_bits`. It is the
    largest r whose initial symbols cap_bits/8 * 2^r bytes fit `target`, clamped to
    [AUX_RATE_LOG_BASE, log_max]."""
    assert log_max <= max(r for r in range(1, 11) if f'r{r}-s1' in RATE_DENOMINATOR)
    fill = (target*8 // cap_bits).bit_length()-1
    return min(log_max, max(AUX_RATE_LOG_BASE, fill))


def aux_rate(cap: int, aux_symbol_cap: int, rates=None, target: int = AUX_SYMBOL_TARGET,
             log_max: int = AUX_RATE_LOG_MAX):
    """P6 for one root of `cap` bits: the least-byte rate from 1/2 down to
    2^-aux_rate_log_cap whose initial symbols fit the cap; ties to fewer symbols.
    Returns (bytes, symbol bytes, rate name), or None."""
    top = aux_rate_log_cap(cap, target, log_max)
    best = None
    for rate, den in RATE_DENOMINATOR.items():
        if den > 1 << top or cap*den//8 > aux_symbol_cap or (rates is not None and rate not in rates):
            continue
        assert den <= 16 or cap.bit_length()-9 <= AUX_T_MAX, 'no auxiliary row at this capacity'
        cost = aux_closing(cap, rate)[0]
        if best is None or cost < best[0]:
            best = (cost, cap*den//8, rate)
    return best


def partition_cost(levels, roots: int, aux_symbol_cap: int, **kw):
    """Bytes and initial symbol bytes of a contiguous root partition, each root at its
    own P6 rate, or None when a root has no rate or the total exceeds the cap."""
    tables = [1 << (n-r+7) for n, r, t in levels if not t]
    groups = [[x] for x in tables[:roots-1]]+[tables[roots-1:]]
    total, symbols = Fraction(0), 0
    for g in (g for g in groups if g):
        choice = aux_rate(next2(sum(g)), aux_symbol_cap, **kw)
        if choice is None:
            return None
        total, symbols = total+choice[0], symbols+choice[1]
    return (total, symbols) if symbols <= aux_symbol_cap else None


def aux_choice(levels, aux_symbol_cap: int, rates=None, **kw):
    """P6: one root over all nonterminal tables at its P6 rate. Returns (live bits, bytes,
    symbol bytes, rate)."""
    first, multi = aux_key(levels)
    if not first:
        return 0, Fraction(0), 0, None
    cap = 1 << (first+1 if multi else first)
    live = aux_live_bits(levels)
    best = aux_rate(cap, aux_symbol_cap, rates, **kw)
    return (live,)+best if best else (live, None, None, None)


def multi_root_never_wins(levels, aux_symbol_cap: int, **kw) -> bool:
    """No contiguous multi-root partition, each root at its own P6 rate and all within
    the cap, has fewer bytes than P6's one root."""
    single = aux_choice(levels, aux_symbol_cap, **kw)[1]
    tables = sum(not t for _, _, t in levels)
    return single is None or all(cost is None or cost[0] >= single
                                 for cost in (partition_cost(levels, k, aux_symbol_cap, **kw)
                                              for k in range(2, tables+1)))


AUX_CURVE_CAPS = (16, 18, 19, 20, 21, 22, 23, 24, 26, 28, 30)
AUX_CURVE_RATES = (2, 4, 5, 6, 7, 8, 10)


def aux_curve_row(log_cap: int) -> str:
    """Section 10.2: closing bytes by rate at one capacity, then P6's rate, bytes and
    initial symbol bytes at the default caps."""
    cap = 1 << log_cap
    cells = [f'{round(aux_closing(cap, f"r{r}-s1")[0]):,}' for r in AUX_CURVE_RATES]
    cost, symbols, rate = aux_rate(cap, 1 << 30)
    size = f'{symbols >> 20:,} MiB' if symbols >= 1 << 20 else f'{symbols >> 10:,} KiB'
    return f"|2^{log_cap}|"+'|'.join(cells)+f"|{RATE_SETS[rate]}|{round(cost):,}|{size}|"


# Section 12.1 W(r) plans: per M class and part (the set bit j of b for a split class, 'w'
# for the whole class), the Fq products of D_k(r) and the highest dyadic block it reads. The
# Rust verifier's plans reproduce these (vectors 'w_plans').
W_PLANS = {
    'MUL': {'w': (5, 6), 8: (5, 6)}, 'MULH': {'w': (29, 6), 8: (29, 6)},
    'MULHSU': {'w': (22, 6), 8: (22, 6)}, 'MULHU': {'w': (5, 6), 8: (5, 6)},
    'MULW': {'w': (5, 5), 7: (5, 5)},
    'DIVU': {'w': (14, 6), 8: (4, 6), 0: (0, 0)}, 'REMU': {'w': (14, 6), 8: (4, 6), 0: (0, 0)},
    'DIVUW': {'w': (13, 5), 7: (4, 5), 0: (0, 0)}, 'REMUW': {'w': (13, 5), 7: (4, 5), 0: (0, 0)},
    'DIV': {'w': (39, 6), 8: (28, 6), 1: (2, 0)}, 'DIVW': {'w': (35, 5), 7: (25, 5), 1: (2, 0)},
    'REM': {'w': (43, 6), 8: (30, 6), 6: (8, 6)}, 'REMW': {'w': (39, 5), 7: (27, 5), 5: (7, 5)},
}
# Forms with a nonzero constant per M class.
CONSTANT_FORMS = {'MUL': 0, 'MULH': 0, 'MULHSU': 0, 'MULHU': 0, 'MULW': 0, 'DIVU': 1, 'REMU': 1,
                  'DIVUW': 1, 'REMUW': 1, 'DIV': 2, 'DIVW': 2, 'REM': 2, 'REMW': 2}
BIGINT_HEIGHT = 6                                   # a bigint rectangle's 64-bit limbs


@lru_cache(None)
def bigint_factor(c: str, first: int, j: int):
    """Price the aligned blocks of each 64-bit limb inside this bit piece."""
    kappa = height = start = 0
    for width, copies in BIG_VIEWS[c]:
        for lo in range(start, start+width, 64):
            bit = max(first, lo)
            stop = min(first+(1 << j), lo+64, start+width)
            while bit < stop:
                local = bit-first
                h = (stop-bit).bit_length()-1
                if local:
                    h = min(h, (local & -local).bit_length()-1)
                kappa += copies*(1+j-h+int(h > 0))
                height = max(height, h)
                bit += 1 << h
        start += width
    return kappa, height


def fq_mults(caps: dict, split, m: int, n: int, *, includes_xbigint=False) -> int:
    """Section 12.1 prices constants once per span, bit factors once per class and
    bit range, and both selectors for each piece. Versions without Xbigint retain
    the historical bigint stand-in price for their comparison vectors."""
    rows = max(CATALOG[c][6] for c in caps)
    total = 3*m+5*rows+2*n
    height = 0
    for c, cap in caps.items():
        logs = [h for _, h in spans(cap)]
        constants = CONSTANT_FORMS.get(c, 2+int(includes_xbigint and c.endswith('_inv')))
        total += sum(max(m-h, 0)+constants+int(constants > 0 and m > h) for h in logs)
        b = CATALOG[c][1]
        for first, j in spans(b if c in split else next2(b)):
            if c in W_PLANS:
                kappa, top = W_PLANS[c][j if c in split else 'w']
            elif includes_xbigint:
                kappa, top = bigint_factor(c, first, j)
            else:
                kappa, top = 3*CATALOG[c][6]*(j+1), min(BIGINT_HEIGHT, j)
            height = max(height, top)
            total += kappa + sum(2*h+max(n-j-h, 0) for h in logs)
    return total+2*max(height-1, 0)


def shared_fq_mults(counts: dict, m: int, b: int) -> int:
    """Charge the shared trie at the largest live tile count for each capacity."""
    rows = max(M_CATALOG[c][6] for c in counts)
    tiles = sum(max(k.bit_count(), k.bit_length()-1) for k in counts.values())
    edges = 2*(tiles-1)+max(0, m-1)
    weight_work = max(2*edges+3*m+tiles, (4+2*len(counts))*m)
    return (3*m+5*rows+2*(m+b)+10+weight_work
            + sum(W_PLANS[c]['w'][0]+b-(M_CATALOG[c][1]-1).bit_length()+CONSTANT_FORMS[c]+2
                  for c in counts))


def fq_part(m: int, n: int, rows: int, mults: int):
    """Fq bytes and verifier work outside the BitZ levels, with `mults` from fq_mults."""
    elements = 2*m+3*rows+2*n+1
    work = W_FQ*mults+W_PERM*(m+n+3)
    return elements, work


def plan(n: int, defect: int, m: int, rows: int, mults: int, comparison=None, decoder=None,
         budget: int | None = None, aux_symbol_cap: int = 1 << 30,
         guards: int = 1, r_cap: int = 12, least_work: bool = False, rates=None,
         aux_target: int = AUX_SYMBOL_TARGET, aux_log_max: int = AUX_RATE_LOG_MAX, *, c6=False):
    """P5 minimizes C6 or historical proof bytes subject to work <= budget, each projection/Fq
    site <= BITZ_PRIME_MAX_BITS and auxiliary initial symbols <= aux_symbol_cap. Ties: verifier work,
    Fq grind, auxiliary symbol bytes, fewer levels, lexicographically smaller schedule.
    `comparison` and `decoder` are the P8 dimensions of `sparse_dims`: every candidate pays
    the late batch's elements, in its bytes and transcript permutations, and its rounds at
    W_H per scheduled coefficient and W_PERM per round, before the work cap."""
    if budget is None:
        budget = C6_WORK_BUDGET if c6 else W_BITZ
    if c6:
        r_cap = min(r_cap, 9 if n <= 22 else 10 if n <= 26 else 11 if n <= 28 else 12)
    fq_elements, fq_work = fq_part(m, n, rows, mults)
    late = late_batch(comparison, decoder)
    late_rounds, late_elements = (late[1], late[2]) if late else (0, 0)
    late_work = W_H*late_elements+W_PERM*late_rounds
    best = None
    for r_max in range(1, min(r_cap, n)+1):
        q0 = fixed_prime(r_max)[1]
        if defect < q0.bit_length()-1:
            # P3's sum of count * 2^g over every site, as in the interval branch: a site
            # with g = 0 (the joint draw when m = 0 without guards) counts 2^0 = 1.
            grind = sum(cnt << exact_q_grind(c, q0) for c, cnt in fq_sites(m, n, guards))
            interval = None
            low, projection_bits = q0, 0
        else:
            grind, interval, projection_bits = choose_interval(defect, m, n, r_max, guards)
            low = int((1 << (128-r_max))*interval)
        high = Fraction(1 << (128-r_max))
        sampler = sampler_cost(high*interval, high)['expected'] if interval else 0
        if projection_bits > BITZ_PRIME_MAX_BITS or any(
                exact_q_grind(c, low) > BITZ_PRIME_MAX_BITS
                for c, count in fq_sites(m, n, guards) if count):
            continue
        for tail in tails(n, r_max):
            if tail.rows != r_max:
                continue
            levels = tail.levels
            aux_live, aux_bytes, symbols, rate = aux_choice(levels, aux_symbol_cap, rates,
                                                            target=aux_target, log_max=aux_log_max)
            if aux_bytes is None:
                continue
            input_claims = schedule_input_claims(levels)
            plain = EL*(tail.elements+fq_elements+late_elements)
            work = tail.work+late_work+fq_work
            total_work = math.ceil(work+transcript_work(plain, input_claims, m, n, schedule_equations(levels))+sampler)
            if total_work > budget:
                continue
            size = plain+aux_bytes
            cost = size + ((total_work >> 6) + (len(levels) << 9) + (symbols >> 16) if c6 else 0)
            score = (total_work,) if least_work else (cost, size, total_work, grind, symbols, len(levels), levels)
            if best is None or score < best[0]:
                best = (score, dict(levels=levels, r_max=r_max, interval=interval, rate=rate,
                                    bytes=float(plain+aux_bytes), plain=plain, work=total_work,
                                    grind=grind, aux_bits=aux_live, symbols=symbols,
                                    exps=schedule_totals(levels)[0][3], sampler=sampler, late=late))
    return best[1] if best else None


def mix_input(mix: str, n: int):
    """Schedule table rows, as plan's (n, defect, m, rows, mults): mul is one MUL block of
    m = max(0, n-8) and D = 128; bigint one secp256k1_mul block of m = max(0, n-11) in its
    three P1 parts, with the largest bigint defect and two rows per record."""
    if mix == 'mul':
        m = max(0, n-8)
        return n, 128, m, 1, fq_mults({'MUL': 1 << m}, (), m, n)
    m = max(0, n-11)
    defect = max(entry[3] for entry in BIG_CATALOG.values())
    mul = 'secp256k1_mul'
    return n, defect, m, 2, fq_mults({mul: 1 << m}, {mul}, m, n, includes_xbigint=False)


def mix_plan(mix: str, n: int, **kw):
    return plan(*mix_input(mix, n), **kw)


# ---- section 12.3 and 12.4 tables -------------------------------------------------------
SWEEP_N = (18, 22, 26, 28, 32)
SWEEP_BUDGETS = (65_536, 98_304, 122_880, W_BITZ, 163_840, 196_608, 1 << 18)


def control_share(mix: str, n: int, work: int) -> str:
    """Work over the measured M-free verifier at the nearest measured log T, taking
    log T = log2(records)+2 as in the measured M programs; '-' beyond one step."""
    log_t = n-(6 if mix == 'mul' else 9)
    near = min(CONTROL_W, key=lambda t: (abs(t-log_t), t))
    return f'{100*work/CONTROL_W[near]:.0f}% ({near})' if abs(near-log_t) <= 1 else '-'


def table_row(mix: str, n: int) -> str:
    p = mix_plan(mix, n)
    least = mix_plan(mix, n, least_work=True)['work']
    levels = p['levels']
    rate = RATE_SETS[p['rate']] if p['rate'] else '-'
    interval = 'q0' if p['interval'] is None else str(p['interval'])
    return (f"|{n}|{','.join(str(r) for _, r, _ in levels)}|{'clear' if len(levels) == 1 else 'committed'}"
            f"|{1 << (levels[-1][0]-levels[-1][1])}|{round(p['bytes']):,}|{p['work']:,}|{p['exps']:,}"
            f"|{round(float(p['grind'])):,}|{p['aux_bits']:,}|{rate}|{interval}|{least:,}"
            f"|{control_share(mix, n, p['work'])}|{p['work']*UNIT_NS/1e6:.2f}|")


def schedule_text(levels) -> str:
    runs = []
    for _, r, _ in levels:
        if runs and runs[-1][0] == r:
            runs[-1][1] += 1
        else:
            runs.append([r, 1])
    return ','.join(f'{r}x{k}' if k > 1 else str(r) for r, k in runs)


def sweep_row(budget: int) -> str:
    cells = []
    for n in SWEEP_N:
        p = mix_plan('mul', n, budget=budget)
        cells.append(f"{round(p['bytes']):,} ({schedule_text(p['levels'])})" if p else 'infeasible')
    return f"|{budget:,}|"+'|'.join(cells)+'|'


def crossover_row(mix: str, budget) -> str:
    """Section 12.3: the last disclosed (clear) plan and the first committed plan."""
    shift = 8 if mix == 'mul' else 11
    cells, last = [], None
    for n in range(10, 33):
        p = mix_plan(mix, n, budget=math.inf if budget is None else budget)
        if len(p['levels']) > 1:
            for k, q in ((n-1, last), (n, p)):
                cells.append(f"{k} (2^{k-shift}) | {schedule_text(q['levels'])} | {round(q['bytes']):,} "
                             f"| {q['work']:,}")
            jump = round(100*(p['bytes']/last['bytes']-1))
            break
        last = p
    cap = 'none' if budget is None else f'{budget:,}'
    return f"| {mix} | {BITZ_PRIME_MAX_BITS} bits/site | {cap} | "+' | '.join(cells)+f' | {jump:+d}% |'


def default_budget(slack: float = 0.03, step: int = 8192, ceiling: int = 1 << 18, *, c6=False) -> int:
    """Spec 12.4: the least multiple of `step` at which no table row pays more than
    `slack` extra bytes over its unconstrained optimum, capped at `ceiling`."""
    rows = [(mix, n) for mix in ('mul', 'bigint') for n in range(10, 33)]
    free = {key: plan_bytes(*key, budget=None, c6=c6) for key in rows}
    budget = step
    while budget < ceiling:
        if all((b := plan_bytes(*key, budget=budget, c6=c6)) is not None and b <= (1+slack)*free[key]
               for key in rows):
            return budget
        budget += step
    return ceiling


def plan_bytes(mix: str, n: int, budget, *, c6=False):
    p = mix_plan(mix, n, budget=math.inf if budget is None else budget, c6=c6)
    return p['bytes'] if p else None


def least_budget():
    """Smallest W_BITZ that admits every n in [10, 32] for both table mixes, with the
    (mix, n) row that sets it. Returns (work, mix, n)."""
    return max((mix_plan(mix, n, least_work=True)['work'], mix, n)
               for mix in ('mul', 'bigint') for n in range(10, 33))


# ---- P7 pointer chunks -------------------------------------------------------------------
def pointer_bits(log_t: int, chunks: int) -> int:
    low, high = divmod(log_t, chunks)
    return (chunks-high)*((1 << low)-1)+high*((1 << (low+1))-1)


POINTER_CHUNK_CAP = 12                              # largest pointer chunk count (section 3.4)


def record_bits_min() -> int:
    """Least admitted M_RECORD_BITS: the widest M advice plus POINTER_CHUNK_CAP-1. Below
    log T = POINTER_CHUNK_CAP, d = log T has one-bit chunks and log T pointer bits, so it
    fits, and P7's fallback arises only at log T >= POINTER_CHUNK_CAP, where it is 12."""
    return max(v[2] for v in M_CATALOG.values())+POINTER_CHUNK_CAP-1


POINTER_CHUNK_BITS_CAP = 12                         # widest pointer chunk the native layout builds


def m_advice_strides(counts: dict) -> tuple:
    """(shared, upper, wide records) of the unified RV64M advice, or zeros without M.
    Every record keeps the narrowest live hint's dyadic width; records of a wider
    opcode keep the remaining cells in the upper segment."""
    widths = {op: next2(entry[2]) for op, entry in M_CATALOG.items() if counts.get(op)}
    if not widths:
        return 0, 0, 0
    shared, full = min(widths.values()), max(widths.values())
    wide = sum(counts[op] for op, width in widths.items() if width > shared)
    return shared, next2(full-shared) if full > shared else 0, wide


POINTER_CELL_CAP = 512                              # most indicator cells a packed pointer reserves


def pointer_frontier(log_t: int) -> list:
    """(chunks, indicator cells per record) of the balanced pointers no other admitted
    pointer matches or beats in both, by increasing cell count
    (A/src/family/pointer/packed.rs). Each record reserves exactly its cells: the pointer
    occupies one aligned span per set bit of the cell count."""
    points = {(d, pointer_bits(log_t, d)) for d in range(1, min(log_t, POINTER_CHUNK_CAP)+1)}
    points = {(d, c) for d, c in points if c <= POINTER_CELL_CAP}
    return sorted((p for p in points
                   if not any(q != p and q[0] <= p[0] and q[1] <= p[1] for q in points)),
                  key=lambda p: p[1])


def unified_m_placement(counts: dict, log_t: int, native_columns: int) -> dict:
    """Area model for M alone on a gap-free native sheet of the given width. Each of the
    L live records reserves exactly its advice word and pointer cells; wide records keep
    their upper cells in their word when both halves have one width and the wide slots
    pad to L's power of two, else in a padded upper segment. The baseline is the widest
    frontier pointer of at most 64 cells, or the narrowest when it needs fewer sheets.
    The pointer then widens while the sheet count holds and the two certificate tables
    of 2^m entries a chunk saves cover three coefficients per added cell."""
    advice_stride, upper_stride, wide = m_advice_strides(counts)
    if not advice_stride:
        return dict(advice_stride=0, upper_stride=0, upper_slots=0, pointer_cells=0,
                    pointer_chunks=0, committed_sheets=1)
    live = sum(counts.get(opcode, 0) for opcode in M_CATALOG)
    log_records = (next2(live)-1).bit_length()
    upper_slots = next2(wide) if upper_stride else 0
    in_word = upper_stride == advice_stride and upper_slots == next2(live)
    word = advice_stride << in_word
    upper = 0 if in_word else upper_stride*upper_slots
    cycles = 1 << log_t

    def sheets(point):
        cells = (word + point[1])*live + upper
        return next2(native_columns+(cells+cycles-1)//cycles+255 >> 8)

    frontier = pointer_frontier(log_t)
    preferred = max(sum(1 for _, c in frontier if c <= 64)-1, 0)
    index = min(dict.fromkeys([preferred, 0]), key=lambda i: sheets(frontier[i]))
    while index+1 < len(frontier):
        (d, c), (next_d, next_c) = frontier[index], frontier[index+1]
        if (sheets(frontier[index+1]) != sheets(frontier[index])
                or 3*(next_c-c) > (d-next_d) << (log_records+1)):
            break
        index += 1
    chunks, cells = frontier[index]
    return dict(advice_stride=advice_stride, upper_stride=upper_stride, upper_slots=upper_slots,
                pointer_cells=cells, pointer_chunks=chunks,
                committed_sheets=sheets(frontier[index]))


def record_bits_max() -> int:
    """Largest admitted M_RECORD_BITS. A pointer with a chunk of POINTER_CHUNK_BITS_CAP+1 bits
    commits at least 2^(POINTER_CHUNK_BITS_CAP+1)-1 bits, so below that plus the narrowest M
    advice no such candidate fits and the least-d rule never picks a chunk the layout cannot build."""
    return min(v[2] for v in M_CATALOG.values())+(1 << (POINTER_CHUNK_BITS_CAP+1))-2


def pointer_chunks(log_t: int, advice: int, record_bits: int = 128) -> int:
    """P7: least d <= min(POINTER_CHUNK_CAP, log T) with advice + P(log T, d) <= record_bits,
    else that bound, which is POINTER_CHUNK_CAP on the admitted record widths."""
    assert record_bits >= record_bits_min(), f'M_RECORD_BITS below {record_bits_min()}'
    assert record_bits <= record_bits_max(), f'M_RECORD_BITS above {record_bits_max()}'
    bound = min(POINTER_CHUNK_CAP, log_t)
    for d in range(1, bound+1):
        if advice+pointer_bits(log_t, d) <= record_bits:
            return d
    return bound


# ---- P8 late sparse batch ----------------------------------------------------------------
POSITION_ROUNDS = 6         # the native position k in [0, 64) has two three-bit digits (6.5, 6.6)
COMPARISON_BIT_ROUNDS = 6   # comparison keys are zero-extended to 64 bits (3.2)


def sparse_dims(counts: dict):
    """P8 inputs from the catalog's coordinate inventory: (comparison, decoder), each None
    when no class of that kind is present, else (m, bit rounds) with m the largest record
    exponent of its classes. A decoder reads the w source bits of its packed word (6.6), so
    its bit rounds are the largest log2 w of its classes."""
    def dims(kind: int, bit_rounds):
        present = [c for c in counts if CATALOG[c][kind]]
        if not present:
            return None
        return (max(next2(counts[c]).bit_length()-1 for c in present),
                max(bit_rounds(c) for c in present))
    return (dims(4, lambda c: COMPARISON_BIT_ROUNDS),
            dims(5, lambda c: CATALOG[c][0].bit_length()-1))


def late_batch(comparison, decoder):
    """P8: the one sparse batch after every exponent forest, as (placement, rounds, H
    elements), or None without sparse checks. 'joint_late' runs the packed-REM decoder
    with the comparisons, if any; without comparisons it is the decoder alone.
    'comparison_only' runs the comparisons when no decoder class is present.

    Rounds: bit rounds (the larger inventory), POSITION_ROUNDS, then max(m_C, m_D) record
    rounds. Every late batch uses ordinary compressed rounds (section 9.4), which send
    their degree in coefficients. A bit round has degree three with comparisons and two
    without; a position round has degree two. A comparison record round includes eq(tau,i)
    in its degree-five polynomial and sends five; a decoder record round alone has degree
    four (6.6) and sends four. At 64 bits: 30+5m_C, 24+4m_D, 30+5m_C+4 max(0, m_D-m_C)."""
    if decoder is not None:
        m_dec, dec_bits = decoder
        m_cmp, cmp_bits = comparison if comparison is not None else (0, 0)
        bits = max(cmp_bits, dec_bits)
        degree = 3 if comparison is not None else 2
        rounds = bits+POSITION_ROUNDS+max(m_cmp, m_dec)
        elements = degree*bits+2*POSITION_ROUNDS+5*m_cmp+4*max(0, m_dec-m_cmp)
        return 'joint_late', rounds, elements
    if comparison is not None:
        m_cmp, bits = comparison
        return 'comparison_only', bits+POSITION_ROUNDS+m_cmp, 3*bits+2*POSITION_ROUNDS+5*m_cmp
    return None


# ---- whole-proof inventory ---------------------------------------------------------------
LOG_N_MAX = 32       # Historical reference ceiling for frozen vectors and section 14.


class TraceExponentTooLarge(ValueError):
    """The execution exceeds the largest admitted trace exponent."""


def check_trace_exponent(log_t: int):
    if log_t > LOG_T_MAX:
        raise TraceExponentTooLarge(f'log T = {log_t} exceeds LOG_T_MAX = {LOG_T_MAX}')


class LayoutTooLarge(ValueError):
    """The P1 layout exceeds the selected ceiling."""


def m_admission(counts: dict, log_t: int, *, log_n_max: int = 36, **kw):
    """Price M capacities, retrying the shared layout only when no schedule fits.

    The return value prices BitZ fields and auxiliary closing, as in `plan`.
    `proof` below keeps the historical whole-proof comparison model.
    """
    check_trace_exponent(log_t)
    if log_t < 1:
        raise ValueError('trace exponent must be positive')
    if counts.keys() - M_CATALOG.keys() or any(type(k) is not int or k < 0 for k in counts.values()):
        raise ValueError('expected nonnegative integer counts for M classes')
    counts = {c: k for c, k in counts.items() if k}
    if not counts:
        return None
    rows = sum(M_CATALOG[c][6] for c in counts)
    comparison, decoder = sparse_dims(counts)
    guards = int(rows > len(counts))

    def select(n, m, mults):
        return plan(n, defect_bits(counts), m, rows, mults, comparison, decoder, guards=guards, c6=True, **kw)

    N, _, split = capacity_layout(counts)
    reserved = sum(counts.values())
    n, m = N.bit_length()-1, (reserved-1).bit_length()
    if n > log_n_max:
        raise LayoutTooLarge(f'log N = {n} exceeds LOG_N_MAX = {log_n_max}')
    mults = fq_mults(counts, split, m, n)
    p = select(n, m, mults)
    if p is not None:
        return dict(p, N=N, n=n, m=m, shared_width=None, fq_multiplications=mults)

    b = max((M_CATALOG[c][1]-1).bit_length() for c in counts)
    n = m+b
    h = max(0, min(kw.get('r_cap', 12), n)-b)
    if (reserved <= 1 << log_t and m <= 28 and n <= log_n_max and h <= 5
            and all(64 << min(h, k.bit_length()-1) <= 2048 for k in counts.values())):
        mults = shared_fq_mults(counts, m, b)
        p = select(n, m, mults)
        if p is not None:
            return dict(p, N=1 << n, n=n, m=m, shared_width=b, fq_multiplications=mults)
    return None


def proof(counts: dict, log_t: int, design: str = 'new', record_bits: int = 128,
          compressed: bool = False, log_n_max: int = LOG_N_MAX, **kw):
    """Bytes, committed bits, Fq grind and verifier work, or None when no schedule meets
    the caps. The ordinary design raises LayoutTooLarge above N = 2^log_n_max.
    The reference defaults to the historical ceiling of 32. The ordinary Rust
    planner considers layouts through log N = 36. Pass log_n_max=36 to price
    that geometry with this reference's auxiliary closing model.
    'capacity' prices the epoch-5 default vector inputs. The other designs
    reproduce the historical tables. 'head' is the spec at 089c9baabe: R=1024, [2^116,2^118), C<=128, padded
    layout, uncompressed codecs (compressed=True prices it with section 9.4), rate 1/8."""
    check_trace_exponent(log_t)
    new = design != 'head'
    c6 = design == 'capacity'
    caps = counts if c6 else {c: next2(k) for c, k in counts.items()}
    policy = 'rule' if c6 else 'minimize' if new else 'pad'
    N, _, split = capacity_layout(caps, policy)
    n = N.bit_length()-1
    if new and n > log_n_max:
        raise LayoutTooLarge(f'log N = {n} exceeds LOG_N_MAX = {log_n_max}')
    m = (sum(caps.values())-1).bit_length()
    defect = defect_bits(counts)
    rows = sum(CATALOG[c][6] for c in counts)+(0 if new else sum(c in ('DIV', 'DIVW') for c in counts))
    rem = [c for c in counts if CATALOG[c][5]]
    cmp_ = [c for c in counts if CATALOG[c][4]]
    comparison, decoder = sparse_dims(counts)
    shared, upper, _ = m_advice_strides(counts)
    w_max = shared+upper
    d = pointer_chunks(log_t, w_max if new else 64, record_bits if new else 128)
    committed = sum(counts[c]*(CATALOG[c][2]+(pointer_bits(log_t, d) if c in M_CATALOG else 0))
                    for c in counts)
    guards = int(rows > len(counts))
    comparison_fields = sum(8 if not new or c in ('DIV', 'DIVW') else 7 for c in cmp_)
    sparse = EL*(comparison_fields+3*len(rem))
    native = EL*((1 if new else 2)+(4 if w_max else 0)+(17 if cmp_ else 0)
                 + (4 if any(c in BIG_CATALOG for c in counts) else 0)+(d if w_max else 0))
    if new:
        p = plan(n, defect, m, rows, fq_mults(caps, split, m, n, includes_xbigint=False),
                 comparison, decoder, guards=guards, c6=c6, **kw)
        if p is None:
            return None
        return dict(N=N, n=n, m=m, D=defect, committed=committed, d=d,
                    bytes=round(p['bytes']+sparse+native), grind=p['grind'], work=p['work'],
                    exps=p['exps'], aux_bits=p['aux_bits'], levels=p['levels'], rate=p['rate'],
                    interval=p['interval'], r_max=p['r_max'], late=p['late'])
    levels = spec_schedule(n, 10)
    exps = level_totals(levels)[3]
    aux_bits = aux_live_bits(levels)
    elements = sum(tree_elements(a, b, compressed)+((1 << (a-b)) if t else tree_elements(a-b+7, 7, compressed)+1)
                   for a, b, t in levels)
    high = Fraction(1 << 118)
    low = high/4
    g_proj = projection_grind(defect, low, high)
    grind = (1 << g_proj)+sum(cnt << exact_q_grind(c, int(low)) for c, cnt in fq_sites(m, n, guards))
    cap = next2(aux_bits)
    plain = EL*(elements+(2 if compressed else 3)*m+3*rows+2*n+1)
    (_, rounds, h), _ = arity_compare(levels)
    mults = fq_mults(caps, split, m, n, includes_xbigint=False)
    work = math.ceil(sum(level_work(*lv) for lv in levels)+fq_part(m, n, rows, mults)[1]
                     + W_H*h+W_PERM*(rounds-(-plain//SPONGE_RATE)))
    return dict(N=N, n=n, m=m, D=defect, committed=committed, d=d,
                bytes=round(plain+float(aux_closing(cap, 'r3-s1')[0])+sparse+native),
                grind=grind, work=work, exps=exps, aux_bits=cap, levels=levels, rate='r3-s1',
                interval=Fraction(1, 4), r_max=10)


# Measured on one M4 MacBook Air core: the M program
# minus an M-free control build at the same log T. (M records, extra W in thousands
# including the PCS, extra F128 mults and permutations outside the PCS, extra proof
# bytes, extra verify ms). modmul256 runs MUL and MULHU; the split is assumed even.
MEASURED_M = {
    ('mix13', 18): (60_632, 649, 575_817, 156, 49_832, 2.82),
    ('mix13', 20): (242_567, 719, 651_990, 164, 56_322, 2.93),
    ('mix13', 22): (970_294, 786, 705_267, 172, 73_041, 3.29),
    ('modmul256', 18): (47_506, 652, 575_979, 158, 49_616, 2.73),
    ('modmul256', 20): (190_093, 725, 652_154, 166, 57_488, 2.96),
    ('modmul256', 22): (760_417, 795, 705_433, 175, 76_055, 3.16),
}
MIX13 = ('MUL', 'MULH', 'MULHSU', 'MULHU', 'MULW', 'DIV', 'DIVU', 'DIVW', 'DIVUW',
         'REM', 'REMU', 'REMW', 'REMUW')


def measured_row(program: str, log_t: int) -> str:
    """Section 14: measured current-M deltas beside the modeled BitZ proof."""
    records, total_k, mults, perms, extra_bytes, ms = MEASURED_M[(program, log_t)]
    if program == 'mix13':
        counts = {c: round(records/13) for c in MIX13}
    else:
        counts = {'MUL': records//2, 'MULHU': records-records//2}
    p = proof(counts, log_t)
    outside = round(mults+W_PERM*perms)
    return (f"| {program} ({log_t}) | {records:,} | {extra_bytes:,} | {total_k}K | {outside:,} "
            f"| {ms:.2f} | {p['n']} | {p['bytes']:,} | {p['work']:,} | {p['work']*UNIT_NS/1e6:.2f} |")


def recovery(mix: str, log_t: int, log_records: int):
    """Section 14: bytes after each change, applied in order to the 089c9baabe design."""
    counts = workload(mix, 1 << log_records)
    head = proof(counts, log_t, 'head')
    codec = proof(counts, log_t, 'head', compressed=True)
    rules = proof(counts, log_t, rates=('r3-s1',))
    full = proof(counts, log_t)
    return [('head', head['bytes']), ('codec', codec['bytes']),
            ('rules', rules['bytes'] if rules else None), ('rate', full['bytes'] if full else None)]


def nonce_bytes(g: float) -> float:
    if g <= 0:
        return 0.0
    total, x = 1.0, 128
    while x < 2**(g+8):
        total += math.exp(-x/2**g)
        x <<= 7
    return total
