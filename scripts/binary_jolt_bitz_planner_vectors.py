#!/usr/bin/env python3
"""Generated tables and frozen test vectors for the Rust BitZ planner.

The reference planner `scripts/binary_jolt_bitz_planner.py` is the oracle. This tool loads it by path and writes two artifacts:

  crates/binary-jolt-verifier/src/bitz/plan/tables.rs
      version constants the per-proof planner reads instead of computing them: the P3 Proth
      primes, per-interval constants of the prime-count bound and the sampler model (computed
      here with 60-digit decimal arithmetic), the trial-division constants, and the auxiliary
      closing bytes of every trace-role Johnson row (the section 13.3 stand-in);
  crates/binary-jolt-verifier/tests/vectors/binary_jolt_bitz_planner_vectors.json
      the reference planner's decisions for the section 12.3 rows, the 12.4 budget sweep, the
      switch rows, whole-proof shapes and edge cases, which the Rust tests replay field by field.

  --write     regenerate both files
  --check     regenerate both in memory and fail if either file differs
  --coverage  print how many vectors reach each planner branch and placement

Both modes fail if some branch in `REQUIRED` has no vector.

`--prime-table-r-max N` sets the coverage of the Proth and sampled-prime tables.
It leaves the reference proof cases unchanged.

`--reference DIR` names the directory that holds the reference planner and
`binary_jolt_bitz_aux_schedules.json` (default: this checkout's `scripts/`). The planner reads the
trace manifest from its own checkout. Both artifacts record the sha256 of every file they read.
"""
from __future__ import annotations

import argparse
import contextlib
import decimal
import hashlib
import importlib.util
import json
import math
import re
import sys
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from functools import cache, wraps
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / 'crates/binary-jolt-verifier/src/bitz/plan/tables.rs'
VECTORS = ROOT / 'crates/binary-jolt-verifier/tests/vectors/binary_jolt_bitz_planner_vectors.json'
CLASSES = ('MUL', 'MULH', 'MULHSU', 'MULHU', 'MULW', 'DIVU', 'REMU', 'DIVUW', 'REMUW', 'DIV', 'DIVW',
           'REM', 'REMW', 'secp256k1_mul', 'secp256k1_inv', 'secp256k1_scalar_mul',
           'secp256k1_scalar_inv', 'p256_mul', 'p256_inv', 'p256_scalar_mul', 'p256_scalar_inv',
           'bn254_mul', 'bn254_inv')
RATE_LOGS = range(1, 11)
PRIME_TABLE_R_MAX = 12
Q64 = 1 << 64
decimal.getcontext().prec = 60


def load_reference(reference: Path):
    spec = importlib.util.spec_from_file_location('bitz_planner_reference', reference / 'binary_jolt_bitz_planner.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert tuple(module.CATALOG) == CLASSES, 'catalog order changed'
    # These reference functions read model globals. Include every knob in the
    # cache key so model() can restore settings without discarding prior tables.
    model_functions = ['tails', 'sampler_cost', 'level_work']
    pure_functions = ['aux_rate', 'choose_interval']
    if hasattr(module, 'batch_counts'):
        pure_functions.append('level_cost')
    else:
        model_functions.append('level_cost')
    for name in model_functions:
        function = getattr(module, name)
        setattr(module, name, model_cached(module, getattr(function, '__wrapped__', function)))
    for name in pure_functions:
        setattr(module, name, cache(getattr(module, name)))
    return module


def sources(P, reference: Path) -> dict:
    paths = {'planner': reference / 'binary_jolt_bitz_planner.py',
             'aux_schedules': reference / 'binary_jolt_bitz_aux_schedules.json',
             'trace_schedules': P.ROOT / 'scripts/binary_jolt_johnson_schedules.json'}
    prime = reference / 'binary_jolt_bitz_prime.py'
    if prime.exists():
        paths['prime'] = prime
    return {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}


# ---- version constants -------------------------------------------------------------------
def ln(x: Decimal) -> Decimal:
    return x.ln()


def prime_count_lower(low: int, high: int) -> Decimal:
    """Spec 9.1: ((U-L) - (U/ln U + L/ln L)/80) / ln U, the [BMOR] lower bound."""
    lo, hi = Decimal(low), Decimal(high)
    return ((hi-lo)-(hi/ln(hi)+lo/ln(lo))/80)/ln(hi)


def base_draws(low: int, high: int) -> Decimal:
    """Spec 12.1: mean over [L,U) of 2^bitlen(n-3)/(n-3), the expected squeezes per base."""
    total = Decimal(0)
    for e in range(low.bit_length()-1, high.bit_length()-1):
        a, z = max(low, 1 << e), 1 << (e+1)
        total += Decimal(z)*ln(Decimal(z)/Decimal(a))
    return total/Decimal(high-low)


def q64(x) -> int:
    return int((Decimal(x.numerator)/Decimal(x.denominator) if isinstance(x, Fraction) else x)*Q64
               + Decimal('0.5'))


def interval_constants(P, r_max):
    eighths = [int(f*8) for f in P.INTERVAL_CANDIDATES]
    assert [Fraction(e, 8) for e in eighths] == list(P.INTERVAL_CANDIDATES)
    rows = []
    for r in range(1, r_max + 1):
        high = 1 << (128-r)
        row = []
        for e in eighths:
            low = high*e//8
            bound = prime_count_lower(low, high)
            floor = int(bound)
            assert floor == P.prime_count_floor(Fraction(low), Fraction(high)), 'uncertified prime-count floor'
            assert Decimal('1e-20') < bound-floor < 1-Decimal('1e-20'), 'prime-count bound too close to an integer'
            candidates = Decimal((high-low)//2)/bound
            row.append((floor, q64(candidates), q64(base_draws(low, high))))
        rows.append(row)
    return eighths, rows


def trial_division(P):
    survive, divisions = Fraction(1), Fraction(0)
    for d in P.TD_PRIMES:
        divisions, survive = divisions+survive, survive*(1-Fraction(1, d))
    return len(P.TD_PRIMES), P.TD_PRIMES[-1], q64(survive), q64(divisions)


def expected_bytes(x: Fraction):
    whole = x.numerator//x.denominator
    frac = (x-whole)*(1 << 128)
    assert frac.denominator == 1, 'closing bytes are not dyadic with denominator dividing 2^128'
    return whole, int(frac)


def opening_bytes(P):
    table = []
    for rate in RATE_LOGS:
        table.append([expected_bytes(P.JOHNSON[(f'r{rate}-s1', t)][0]) if (f'r{rate}-s1', t) in P.JOHNSON
                      else None for t in range(1, P.MAX_LOG_ROWS+1)])
    return table


def tables_text(P, hashes, prime_table_r_max=PRIME_TABLE_R_MAX) -> str:
    eighths, intervals = interval_constants(P, prime_table_r_max)
    count, bound, survive, divisions = trial_division(P)
    out = ['// @generated by `python3 scripts/binary_jolt_bitz_planner_vectors.py --write`; do not edit.',
           '// Reference sha256: ' + ', '.join(f'{k} {v}' for k, v in hashes.items()) + '.',
           '',
           'use super::aux::ExpectedBytes;',
           'use super::prime::{IntervalConstants, ProthPrime};',
           '',
           f'/// P3 fixed primes `q0 = k*2^64 + 1`, the largest below `2^(128-r)`, for r = 1..={prime_table_r_max}, with',
           '/// the Proth witness of each.',
           '#[rustfmt::skip]',
           f'pub(super) const PROTH_PRIMES: [ProthPrime; {prime_table_r_max}] = [']
    for r in range(1, prime_table_r_max + 1):
        k, q0, witness = P.fixed_prime(r)
        assert P.check_proth(k, q0, witness)
        out.append(f'    ProthPrime {{ k: {k:_}, witness: {witness} }}, // r = {r}')
    out += ['];', '',
            '/// P3 interval candidates `L = (e/8) U`, ascending.',
            f'pub(super) const INTERVAL_EIGHTHS: [u8; {len(eighths)}] = {eighths};',
            '',
            f'/// Per row exponent r = 1..={prime_table_r_max} and interval candidate: `floor(P_lower)`, where',
            '/// `P_lower` is the certified lower bound on the number of primes between L and U, and in Q64',
            '/// the expected candidate count `((U-L)/2)/P_lower` and the expected squeezes per',
            '/// Miller-Rabin base, both rounded to nearest.',
            '#[rustfmt::skip]',
            f'pub(super) const INTERVALS: [[IntervalConstants; {len(eighths)}]; {prime_table_r_max}] = [']
    for r, row in enumerate(intervals, 1):
        out.append(f'    [ // r = {r}')
        for floor, candidates, draws in row:
            out.append(f'        IntervalConstants {{ prime_count_floor: {floor:_}, candidates_q64: {candidates:_}, '
                       f'base_draws_q64: {draws:_} }},')
        out.append('    ],')
    out += ['];', '',
            f'/// The sampler trial-divides by the {count} odd primes at most {bound}. In Q64: the probability',
            '/// that a uniform odd integer has none of them as a divisor, and the expected divisions until',
            '/// the first divisor (or all of them).',
            f'pub(super) const TRIAL_DIVISION_PRIMES: u64 = {count};',
            f'pub(super) const TRIAL_SURVIVE_Q64: u128 = {survive:_};',
            f'pub(super) const TRIAL_DIVISIONS_Q64: u128 = {divisions:_};',
            '',
            '/// Expected bytes of the trace-role Johnson opening (shrink 1) at starting rate `2^-rate` and',
            f'/// `t = log2(capacity) - 8`, indexed `[rate - 1][t - 1]` for rate = 1..={RATE_LOGS.stop-1},',
            f'/// row exponent = 1..={P.MAX_LOG_ROWS}; `None` where neither manifest has a row.',
            '#[rustfmt::skip]',
            f'pub(super) const OPENING_BYTES: [[Option<ExpectedBytes>; {P.MAX_LOG_ROWS}]; {len(RATE_LOGS)}] = [']
    for rate, row in zip(RATE_LOGS, opening_bytes(P)):
        out.append(f'    [ // rate 2^-{rate}')
        for t, cell in enumerate(row, 1):
            value = 'None' if cell is None else f'Some(ExpectedBytes::new({cell[0]:_}, {cell[1]:_}))'
            out.append(f'        {value}, // t = {t}')
        out.append('    ],')
    out.append('];')
    return '\n'.join(out)+'\n'


# ---- reference decisions ------------------------------------------------------------------
# Section 12.1 model constants a vector may override, by fixture key and reference name.
MODEL = {'w_h': 'W_H', 'w_fq': 'W_FQ', 'w_exp': 'W_EXP', 'w_perm': 'W_PERM', 'w_td': 'W_TD',
         'gkr_round_h': 'GKR_ROUND_H', 'gkr_layer_h': 'GKR_LAYER_H'}
MODELS = (
    dict(w_h=Fraction(3), w_fq=Fraction(7, 4), w_exp=Fraction(12), w_perm=Fraction(29), w_td=Fraction(2),
         gkr_round_h=(6, 9), gkr_layer_h=(1, 4)),
    dict(w_h=Fraction(1, 2), w_fq=Fraction(41, 25), w_exp=Fraction(17, 3), w_perm=Fraction(153, 5),
         w_td=Fraction(1, 3), gkr_round_h=(2, 3), gkr_layer_h=(7, 8)),
)


def sweep_inputs():
    planner = load_reference(ROOT / "scripts")
    models = [model_knobs({key: getattr(planner, name) for key, name in MODEL.items()}),
              *(model_knobs(knobs) for knobs in MODELS)]
    counts = sorted({tuple(census.get(c, 0) for c in planner.CLASS_ORDER)
                     for census, _, _ in proof_inputs(planner)})
    return models, counts


def prepare_tables(path: Path, requested=PRIME_TABLE_R_MAX, *, write=True,
                   planner=None, hashes=None) -> tuple[bool, str | None]:
    """Return whether Rust can run and the bootstrap text, if written."""
    # The Rust sweep uses the default proof cases even when emitting a smaller table.
    required = max(requested, PRIME_TABLE_R_MAX)
    if path.is_file():
        lengths = re.findall(r'const (?:PROTH_PRIMES|INTERVALS): .*; (\d+)\] = \[', path.read_text())
        if len(lengths) == 2 and min(map(int, lengths)) >= required:
            return True, None
    if not write:
        return False, None
    if planner is None:
        planner = load_reference(ROOT / 'scripts')
    if hashes is None:
        hashes = sources(planner, ROOT / 'scripts')
    text = tables_text(planner, hashes, required)
    path.write_text(text)
    return True, text


def use_frontiers(P):
    # The isolated CLI (-I) does not put the script directory on sys.path.
    spec = importlib.util.spec_from_file_location("sweeps", ROOT / "scripts/binary_jolt_sweeps.py")
    sweeps = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sweeps)
    frontiers, layouts = sweeps.sweep("bitz")
    for counts, n, sizes, split in layouts:
        caps = {c: k for c, k in zip(P.CLASS_ORDER, counts) if k}
        assert P.capacity_layout(caps) == (1 << n, sizes, {P.CLASS_ORDER[i] for i in split}), caps
    for name in ('aux_choice', 'schedule_input_claims', 'schedule_equations'):
        setattr(P, name, cache(getattr(P, name)))
    defaults = tuple(getattr(P, key) for key in MODEL.values())
    models = [defaults, *(tuple(knobs[key] for key in MODEL) for knobs in MODELS)]

    @cache
    def priced(index, n, r_max):
        result = []
        for chain in frontiers[index][r_max-1][n-r_max]:
            levels = tuple(map(tuple, chain))
            (elements, h, fq, exps, rounds), _ = P.schedule_totals(levels)
            work = P.W_H*h + P.W_FQ*fq + P.W_EXP*exps + P.W_PERM*rounds
            result.append(P.Tail(elements, work, levels, *P.batch_geometry(levels)[:2]))
        return tuple(result)

    # Keep the reference P3, P6, P8, transcript charges and final tie order.
    def tails(n, r_max):
        return priced(models.index(tuple(getattr(P, key) for key in MODEL.values())), n, r_max)

    P.tails = tails


def model_cached(P, function):
    @cache
    def cached(settings, args, kwargs):
        return function(*args, **dict(kwargs))

    @wraps(function)
    def call(*args, **kwargs):
        settings = tuple(getattr(P, name) for name in MODEL.values())
        return cached(settings, args, tuple(sorted(kwargs.items())))
    return call


@contextlib.contextmanager
def model(P, overrides):
    """Runs the reference with the given work weights and GKR constants."""
    saved = {name: getattr(P, name) for name in MODEL.values()}
    try:
        for key, value in (overrides or {}).items():
            setattr(P, MODEL[key], value)
        yield
    finally:
        for name, value in saved.items():
            setattr(P, name, value)


def model_knobs(overrides) -> dict:
    return {key: [value.numerator, value.denominator] if key.startswith('w_') else value
            for key, value in (overrides or {}).items()}


class Capture:
    """Records the arguments and result of the reference's inner `plan` call made by `proof`,
    so a whole-proof vector carries every inner decision."""

    def __init__(self, P):
        self.P, self.plan = P, P.plan
        self.calls = {}

        def plan(*args, **kw):
            result = self.plan(*args, **kw)
            self.calls['plan'] = (args, kw, result)
            return result
        P.plan = plan

    def take(self):
        calls, self.calls = self.calls, {}
        return calls


def fraction(x: Fraction):
    return [str(x.numerator), str(x.denominator)]


def dims(value):
    return None if value is None else dict(m=value[0], bit_rounds=value[1])


def late_vector(late):
    return None if late is None else dict(placement=late[0], rounds=late[1], elements=late[2])


def plan_vector(P, result, n, defect, m, guards, kw):
    if result is None:
        return None
    levels, r_max = result['levels'], result['r_max']
    if result['interval'] is None:
        prime = {'fixed': str(P.fixed_prime(r_max)[1])}
        grind = Fraction(result['grind'])
    else:
        work, frac, gp = P.choose_interval(defect, m, n, r_max, guards)
        assert frac == result['interval'] and work == result['grind']
        prime = {'eighths': int(frac*8), 'projection_grind': gp}
        grind = work
    _, aux, _, rate = P.aux_choice(levels, kw.get('aux_symbol_cap', 1 << 30), None,
                                   target=kw.get('aux_target', P.AUX_SYMBOL_TARGET),
                                   log_max=kw.get('aux_log_max', P.AUX_RATE_LOG_MAX))
    assert rate == result['rate']
    total = result['plain']+aux
    assert float(total) == result['bytes']
    return dict(levels=[list(lv) for lv in levels], r_max=r_max, prime=prime,
                rate_log=None if rate is None else P.RATE_DENOMINATOR[rate].bit_length()-1,
                bytes=[str(v) for v in expected_bytes(Fraction(total))], plain=result['plain'],
                work=result['work'], grind=fraction(grind), aux_bits=result['aux_bits'],
                symbols=result['symbols'] or 0, exps=result['exps'], sampler=result['sampler'],
                late=late_vector(result['late']))


def version(kw: dict) -> dict:
    out = dict(kw)
    if 'budget' in out and out['budget'] == math.inf:
        out['budget'] = None
    return out


def schedule_case(P, n, defect, m, rows, mults, comparison=None, decoder=None, guards=1, overrides=None,
                  **kw):
    call = dict(kw)
    if call.get('budget', 0) is None:
        call['budget'] = math.inf
    with model(P, overrides):
        result = P.plan(n, defect, m, rows, mults, comparison, decoder, guards=guards, c6=True, **call)
        planned = plan_vector(P, result, n, defect, m, guards, call)
    return dict(input=dict(n=n, defect=defect, m=m, rows=rows, fq_mults=mults, comparison=dims(comparison),
                           decoder=dims(decoder), guards=guards),
                version=version(kw) | model_knobs(overrides), plan=planned)


def word_input(P, n):
    """A split REMW block of m = n-8 (four rows, two rectangles), the decoder class."""
    m = max(0, n-8)
    return n, 64, m, 4, P.fq_mults({'REMW': 1 << m}, {'REMW'}, m, n)


def schedule_cases(P):
    cases = []
    for mix in ('mul', 'bigint'):
        for n in range(1, 33):
            cases.append(schedule_case(P, *P.mix_input(mix, n)))
        for n in range(10, 33):
            cases.append(schedule_case(P, *P.mix_input(mix, n), budget=None))
    for budget in P.SWEEP_BUDGETS:
        for n in P.SWEEP_N:
            cases.append(schedule_case(P, *P.mix_input('mul', n), budget=budget))
    least = {mix: P.mix_plan(mix, 32, least_work=True, c6=True)['work'] for mix in ('mul', 'bigint')}
    # Keep the isolated-pricing boundary inputs when the diagnostic or least-work budgets move.
    isolated_budgets = (172_032, 117_352, 117_353, 117_097, 117_096)
    current_budgets = (P.default_budget(c6=True)-8192, least['bigint']-1, least['bigint'],
                       least['mul'], least['mul']-1)
    for budget in dict.fromkeys((*isolated_budgets, *current_budgets)):
        for mix in ('mul', 'bigint'):
            cases.append(schedule_case(P, *P.mix_input(mix, 32), budget=budget))
    # Word-only defects, every late-batch shape and no guards, the taper knobs, and rejections.
    for n in (8, 16, 22, 23, 28, 32):
        m, m_late = max(0, n-8), max(0, n-9)
        word = word_input(P, n)
        cases.append(schedule_case(P, *word, None, (m_late, 5), guards=1))
        cases.append(schedule_case(P, *word, (m_late, 6), (max(0, m_late-2), 5)))
        cases.append(schedule_case(P, n, 128, m, 4, P.fq_mults({'REM': 1 << m}, {'REM'}, m, n),
                                   (max(0, m_late-2), 6), (m_late, 6)))
        cases.append(schedule_case(P, n, 128, m, 4, P.fq_mults({'REM': 1 << m}, (), m, n), None, (m_late, 6)))
        cases.append(schedule_case(P, n, 128, m, 2, P.fq_mults({'REMU': 1 << m}, (), m, n), (m_late, 6), None))
        cases.append(schedule_case(P, *P.mix_input('mul', n), None, None, guards=0))
    cases.append(schedule_case(P, 7, 64, 0, 1, P.fq_mults({'MULW': 1}, (), 0, 7), None, guards=0))
    cases.append(schedule_case(P, 7, 64, 0, 1, P.fq_mults({'MULW': 1}, (), 0, 7), None, guards=0, r_cap=3))
    for target, log_max in ((0, 4), (1 << 30, 8), (1 << 26, 10), (1 << 20, 6)):
        for n in (23, 26, 28, 32):
            cases.append(schedule_case(P, *P.mix_input('mul', n), aux_target=target, aux_log_max=log_max))
    for n in (23, 30, 32):
        cases.append(schedule_case(P, *P.mix_input('mul', n), aux_symbol_cap=1 << 31))
        cases.append(schedule_case(P, *P.mix_input('mul', n), aux_symbol_cap=0))
        cases.append(schedule_case(P, *P.mix_input('mul', n), aux_symbol_cap=0, budget=1 << 18))
    for n in (10, 20, 32):
        cases.append(schedule_case(P, *P.mix_input('bigint', n), budget=20_000))
        _, _, m, rows, mults = P.mix_input('bigint', n)
        cases.append(schedule_case(P, n, 1 << 20, m, rows, mults))
        cases.append(schedule_case(P, *P.mix_input('mul', n), r_cap=10))
    cases.append(schedule_case(P, *P.mix_input('mul', 23), r_cap=11, aux_symbol_cap=0, budget=1 << 18))
    # Nondefault work weights and GKR constants, with decoders on one and several levels.
    for overrides in MODELS:
        for mix in ('mul', 'bigint'):
            for n in (6, 12, 20, 24, 28, 32):
                for budget in (P.W_BITZ, 1 << 18):
                    cases.append(schedule_case(P, *P.mix_input(mix, n), overrides=overrides, budget=budget))
        for n in (16, 22, 28):
            cases.append(schedule_case(P, *word_input(P, n), (max(0, n-10), 6), (max(0, n-9), 5),
                                       overrides=overrides, budget=1 << 18))
    # Price both layouts on the historical shared and rejected workloads.
    for rem, div, remu in ((8_388_610, 4_194_306, 4_194_300),
                          (16_777_217, 8_388_609, 8_388_606),
                          (33_554_433, 16_777_217, 8_388_609)):
        counts = {'REM': rem, 'DIV': div, 'REMU': remu}
        N, _, split = P.capacity_layout(counts)
        n, m = N.bit_length()-1, (sum(counts.values())-1).bit_length()
        shared_b = max((P.M_CATALOG[c][1]-1).bit_length() for c in counts)
        dimensions = P.sparse_dims(counts)
        defect = P.defect_bits(counts)
        rows = sum(P.M_CATALOG[c][6] for c in counts)
        cases.append(schedule_case(P, n, defect, m, rows, P.fq_mults(counts, split, m, n), *dimensions))
        cases.append(schedule_case(P, m+shared_b, defect, m, rows,
                                   P.shared_fq_mults(counts, m, shared_b), *dimensions))
    return cases


def proof_case(P, capture, counts, log_t, overrides=None, **kw):
    counts = {c: k for c, k in counts.items() if k}
    vector = dict(counts=counts, log_t=log_t, version=version(kw) | model_knobs(overrides))
    with model(P, overrides):
        try:
            result = P.proof(counts, log_t, design='capacity', **kw)
        except P.TraceExponentTooLarge:
            assert not capture.take()
            vector.update(rejected='trace_exponent_too_large')
            return vector
        except P.LayoutTooLarge:
            assert not capture.take()
            N, _, _ = P.capacity_layout(counts)
            vector.update(log_n=N.bit_length()-1, rejected='layout_too_large')
            return vector
        N, sizes, split = P.capacity_layout(counts)
        calls = capture.take()
        (n, defect, m, rows, mults, comparison, decoder), plan_kw, inner = (
            calls['plan'][0][:7], calls['plan'][1], calls['plan'][2])
        assert N.bit_length()-1 == n
        assert (comparison, decoder) == P.sparse_dims(counts)
        vector.update(log_n=n, rectangles=sizes, split=sorted(split, key=CLASSES.index), defect=defect, m=m,
                      rows=rows, fq_mults=mults, guards=plan_kw['guards'], comparison=dims(comparison),
                      decoder=dims(decoder),
                      plan=plan_vector(P, inner, n, defect, m, plan_kw['guards'], plan_kw))
    if result is not None:
        assert result['levels'] == inner['levels'] and result['late'] == inner['late']
        vector.update(committed=result['committed'], pointer_chunks=result['d'])
    return vector


def proof_inputs(P):
    def case(counts, log_t, **options):
        return counts, log_t, options

    for mix in P.MIXES:
        for log_r in (0, 2, 6, 10, 11, 14, 15, 18, 20, 22, 24):
            yield case(P.workload(mix, 1 << log_r), log_r+2)
    for c in CLASSES:
        for k, log_t in ((1, 1), (1, 10), (3, 12), (1000, 20)):
            yield case({c: k}, log_t)
    # The decoder-only late batch on several levels, and comparisons beside a smaller decoder.
    for c in ('REM', 'REMW'):
        for log_k, log_t in ((16, 20), (20, 24)):
            yield case({c: 1 << log_k}, log_t)
    yield case({'DIVU': 1 << 12, 'REMW': 1 << 6}, 16)
    for log_t in range(1, P.LOG_T_MAX + 2):
        yield case({'MUL': 5, 'REMW': 2}, log_t)
        yield case({'MULW': 3}, log_t)
    yield case({'MUL': 1, 'secp256k1_mul': 3}, 12)
    yield case({'secp256k1_mul': 511}, 14)
    yield case({'DIVU': 1, 'DIV': 4, 'secp256k1_mul': 1}, 12)
    yield case({c: 1 << 10 for c in CLASSES}, 16)
    yield case({c: i+1 for i, c in enumerate(CLASSES)}, 9)
    for cap in (1 << 31, 1 << 32):
        for mix in ('mul', 'word', 'div'):
            yield case(P.workload(mix, 1 << 24), P.LOG_T_MAX, aux_symbol_cap=cap, budget=1 << 18)
    for log_t, record_bits in ((20, 96), (P.LOG_T_MAX, 96), (20, 160)):
        yield case(P.workload('mixed', 1 << 12), log_t, record_bits=record_bits)
    yield case(P.workload('word', 1 << 18), 22, aux_target=0)
    # No schedule: the work cap, and a nonterminal level without auxiliary symbols.
    yield case({'MUL': 1000}, 20, budget=1000)
    yield case({'MUL': 1 << 16}, 20, aux_symbol_cap=0)
    for overrides in MODELS:
        for mix in ('mul', 'div', 'word', 'bigint'):
            for log_r in (4, 12, 18):
                yield case(P.workload(mix, 1 << log_r), log_r+2, overrides=overrides, budget=1 << 18)
    yield case({'MUL': 1 << 25}, 26)


def proof_cases(P):
    capture = Capture(P)
    try:
        return [proof_case(P, capture, counts, log_t, **options)
                for counts, log_t, options in proof_inputs(P)]
    finally:
        P.plan = capture.plan


def late_cases(P):
    """P8 over the sparse dimensions alone: comparisons and decoders at either inventory, with
    the comparison exponent below, equal to and above the decoder's."""
    comparisons = [None]+[(m, 6) for m in (0, 4, 20, 24)]
    decoders = [None]+[(m, bits) for m in (0, 4, 20, 24) for bits in (5, 6)]
    cases = []
    for comparison in comparisons:
        for decoder in decoders:
            cases.append(dict(comparison=dims(comparison), decoder=dims(decoder),
                              late=late_vector(P.late_batch(comparison, decoder))))
    return cases


def unified_m_placement_cases(P):
    # The minimum native width is 81 plus the fewest indicator columns of each address:
    # 81 + 28 + 28 at exponents 20/20, 81 + 24 + 24 at 18/18 and 81 + 6 + 6 at 6/6. The
    # sparse singleton checks the cell cap. The dense MUL censuses at log T 23 and 18
    # keep one sheet with exact pointer and live-rank spans. The 19/18/18
    # census keeps both advice halves in one word.
    cases = [(counts, 20, 20, 137) for counts in (
        {'MULW': 917_504}, {'MULW': 917_503, 'MUL': 1}, {'MUL': 917_504},
        {'MUL': 3, 'MULW': 2}, {})]
    cases += [({'MUL': 1}, 22, 6, 93), ({'MUL': 7_340_032}, 23, 20, 137),
              ({'MUL': 253_828}, 18, 18, 129),
              ({'MUL': 131_073, 'MULW': 131_071}, 19, 18, 129)]
    return [dict(counts=counts, log_t=log_t, log_k_bytecode=log_k, log_k_ram=log_k,
                 native_columns=native, **P.unified_m_placement(counts, log_t, native))
            for counts, log_t, log_k, native in cases]


def primitive_cases(P):
    eighths = [int(f*8) for f in P.INTERVAL_CANDIDATES]
    intervals, expected = [], []
    for r in range(1, 13):
        high = Fraction(1 << (128-r))
        for e in eighths:
            low = high*e/8
            intervals.append(dict(r=r, eighths=e, sampler=P.sampler_cost(low, high)['expected'],
                                  projection_grind={str(d): P.projection_grind(d, low, high)
                                                    for d in (64, 128, 256, 512, 513, 514, 800, 1024)}))
            for c in (0, 1, 2, 3, 7, 25, 33, 63, 64, 100, 1000):
                expected.append(dict(c=c, r=r, eighths=e, value=fraction(P.expected_grind_work(c, low, high))))
    exact = []
    for q in sorted({P.fixed_prime(r)[1] for r in range(1, 13)} | {(1 << 116)+1, (3 << 115)+1, (1 << 118)-1,
                                                                  (1 << 127)-1, (5 << 112)+3}):
        for c in (0, 1, 2, 3, 25, 33, 64, 1000):
            exact.append(dict(c=c, q=str(q), bits=P.exact_q_grind(c, q)))
    chunks = [dict(log_t=t, advice=a, record_bits=b, chunks=P.pointer_chunks(t, a, b))
              for t in range(1, P.LOG_T_MAX + 1) for a in (0, 32, 64) for b in (96, 128, 160)]
    rates = []
    for log_cap in range(8, 34):
        for cap, target, log_max in ((1 << 30, P.AUX_SYMBOL_TARGET, 8), (1 << 30, 0, 4), (1 << 27, 1 << 26, 10),
                                     (1 << 20, P.AUX_SYMBOL_TARGET, 8)):
            if log_cap-8 > P.MAX_LOG_ROWS:
                continue
            try:
                choice = P.aux_rate(1 << log_cap, cap, target=target, log_max=log_max)
            except AssertionError:
                continue
            rates.append(dict(log_capacity=log_cap, symbol_cap=cap, target=target, log_max=log_max,
                              choice=None if choice is None else dict(
                                  rate_log=P.RATE_DENOMINATOR[choice[2]].bit_length()-1,
                                  bytes=[str(v) for v in expected_bytes(choice[0])], symbols=choice[1])))
    plans = [dict(name=c, part=part, kappa=kappa, height=height, constants=P.CONSTANT_FORMS[c])
             for c in CLASSES if c in P.W_PLANS for part, (kappa, height) in P.W_PLANS[c].items()]
    return dict(intervals=intervals, expected_grind=expected, exact_grind=exact, pointer_chunks=chunks,
                aux_rates=rates, late=late_cases(P), w_plans=plans)


def pointer_fallback(P, log_t, advice, record_bits, chunks) -> bool:
    return advice+P.pointer_bits(log_t, chunks) > record_bits


# Every branch and placement the vectors must reach; `coverage` names them.
REQUIRED = (
    ['schedule: none', 'schedule: one level', 'schedule: several levels', 'prime: fixed', 'prime: sampled',
     'auxiliary: none', 'guards: 0', 'guards: 1', 'model: nondefault schedule', 'model: nondefault proof',
     'proof: layout too large', 'proof: trace exponent too large', 'proof: no schedule', 'P7: no M class', 'P7: fits', 'P7: fallback',
     'primitive P7: fits', 'primitive P7: fallback']
    + [f'{source} late: {shape}' for source in ('schedule', 'proof', 'primitive')
       for shape in ('none', 'joint', 'decoder only', 'word decoder only', 'comparison only')]
    + [f'{source} late {schedule}' for source in ('schedule', 'proof') for schedule in ('one level', 'several levels')]
    + [f'auxiliary rate 2^-{r}' for r in RATE_LOGS])


def coverage(P, data) -> Counter:
    hits = Counter()

    def late(source, case):
        comparison, decoder = case['comparison'], case['decoder']
        if decoder is None:
            shape = 'none' if comparison is None else 'comparison only'
        elif comparison is not None:
            shape = 'joint'
        else:
            shape = 'word decoder only' if decoder['bit_rounds'] < 6 else 'decoder only'
        hits[f'{source} late: {shape}'] += 1
        return shape != 'none'

    def planned(plan, source=None, case=None):
        if plan is None:
            hits['schedule: none'] += 1
            return
        one = len(plan['levels']) == 1
        hits['schedule: one level' if one else 'schedule: several levels'] += 1
        hits['prime: fixed' if 'fixed' in plan['prime'] else 'prime: sampled'] += 1
        hits['auxiliary: none' if plan['rate_log'] is None else f"auxiliary rate 2^-{plan['rate_log']}"] += 1
        if source is not None and late(source, case):
            hits[f"{source} late {'one level' if one else 'several levels'}"] += 1
    nondefault = set(MODEL)
    for case in data['schedules']:
        planned(case['plan'], 'schedule', case['input'])
        hits[f"guards: {case['input']['guards']}"] += 1
        if nondefault & set(case['version']):
            hits['model: nondefault schedule'] += 1
    for case in data['proofs']:
        if 'rejected' in case:
            hits['proof: ' + case['rejected'].replace('_', ' ')] += 1
            continue
        planned(case['plan'], 'proof', case)
        if nondefault & set(case['version']):
            hits['model: nondefault proof'] += 1
        if case['plan'] is None:
            hits['proof: no schedule'] += 1
            continue
        advice = [P.CATALOG[c][2] for c in case['counts'] if c in P.M_CATALOG]
        if not advice:
            hits['P7: no M class'] += 1
        else:
            bits = case['version'].get('record_bits', 128)
            fallback = pointer_fallback(P, case['log_t'], max(advice), bits, case['pointer_chunks'])
            hits['P7: fallback' if fallback else 'P7: fits'] += 1
    for case in data['pointer_chunks']:
        fallback = pointer_fallback(P, case['log_t'], case['advice'], case['record_bits'], case['chunks'])
        hits['primitive P7: fallback' if fallback else 'primitive P7: fits'] += 1
    for case in data['late']:
        late('primitive', case)
    for case in data['aux_rates']:
        if case['choice'] is not None:
            hits[f"auxiliary rate 2^-{case['choice']['rate_log']}"] += 1
    return hits


# keep: (c) Mixed classes share the outer cube and each bit range has one factor.
def check_slot_spans(P):
    mul = 'secp256k1_mul'
    assert list(P.slot_spans({'MUL': 1, mul: 3})) == [(mul, 0, 1, 0), ('MUL', 0, 0, 2), (mul, 2, 0, 3)]
    caps = {mul: 511}
    N, pieces, split = P.capacity_layout(caps)
    assert N == 1 << 20 and len(pieces) == 9 and not split
    assert P.bigint_factor(mul, 0, 11)[0] == 180
    assert [P.bigint_factor(mul, first, j)[0] for first, j in P.spans(1281)] == [120, 16, 1]
    assert P.fq_mults(caps, split, 9, 20, includes_xbigint=True) == 456


def vectors_data(P, hashes) -> dict:
    check_slot_spans(P)
    data = dict(schema='bitz-planner-vectors-v3', reference=hashes, **primitive_cases(P),
                schedules=schedule_cases(P), proofs=proof_cases(P),
                unified_m_placement=unified_m_placement_cases(P))
    hits = coverage(P, data)
    missing = [branch for branch in REQUIRED if not hits[branch]]
    assert not missing, f'no vector reaches: {missing}'
    return data


def vectors_text(data) -> str:
    # Group short scalar cases while keeping each proof and schedule on its own line.
    lines = ['{']
    for i, (key, value) in enumerate(sorted(data.items())):
        comma = ',' if i < len(data)-1 else ''
        if isinstance(value, list):
            lines.append(f'"{key}": [')
            width = 10 if key in ('exact_grind', 'expected_grind', 'pointer_chunks') else 1
            items = [json.dumps(item, sort_keys=True, separators=(',', ':')) for item in value]
            lines.append(',\n'.join(','.join(items[j:j+width]) for j in range(0, len(items), width)))
            lines.append(']'+comma)
        else:
            lines.append(f'"{key}": '+json.dumps(value, sort_keys=True)+comma)
    lines.append('}')
    return '\n'.join(lines)+'\n'


def check_record_bits_bound(P):
    """At the largest admitted M_RECORD_BITS the spec's least-d P7 rule equals the native layout's
    (which skips chunks wider than 12 bits) for every M advice width and log T; one past it, and
    8255 at log T 13 (where the rules would differ), are rejected."""
    top = P.record_bits_max()
    native_cap = P.POINTER_CHUNK_BITS_CAP
    for advice in {entry[2] for entry in P.M_CATALOG.values()}:
        for log_t in range(1, P.LOG_T_MAX + 1):
            bound = min(P.POINTER_CHUNK_CAP, log_t)
            native = next((d for d in range(1, bound+1)
                           if -(-log_t//d) <= native_cap and advice+P.pointer_bits(log_t, d) <= top), bound)
            assert P.pointer_chunks(log_t, advice, top) == native, (advice, log_t)
    for past in (top+1, 8255):
        try:
            P.pointer_chunks(13, 64, past)
        except AssertionError:
            continue
        raise AssertionError(f'record_bits {past} was admitted')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--reference', type=Path, default=ROOT / 'scripts')
    parser.add_argument('--prime-table-r-max', type=int, default=PRIME_TABLE_R_MAX,
                        help='largest row exponent covered by the generated prime tables')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--write', action='store_true')
    mode.add_argument('--check', action='store_true')
    mode.add_argument('--coverage', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.prime_table_r_max < 16:
        parser.error('--prime-table-r-max must fit the four-bit row exponent (1..15)')
    reference = args.reference.resolve()
    P = load_reference(reference)
    hashes = sources(P, reference)
    table = None
    if reference == (ROOT / "scripts").resolve():
        ready, table = prepare_tables(TABLES, args.prime_table_r_max, write=args.write,
                                      planner=P, hashes=hashes)
        if ready:
            use_frontiers(P)
    check_record_bits_bound(P)
    data = vectors_data(P, hashes)
    if args.coverage:
        hits = coverage(P, data)
        for branch in REQUIRED:
            print(f'{hits[branch]:6}  {branch}')
        return 0
    if table is None or args.prime_table_r_max < PRIME_TABLE_R_MAX:
        table = tables_text(P, hashes, args.prime_table_r_max)
    outputs = {TABLES: table, VECTORS: vectors_text(data)}
    stale = []
    for path, text in outputs.items():
        if args.write:
            if not path.exists() or path.read_bytes() != text.encode():
                path.write_text(text)
            print(path.relative_to(ROOT))
        elif not path.exists() or path.read_text() != text:
            stale.append(str(path.relative_to(ROOT)))
    if stale:
        print('stale: '+', '.join(stale), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
