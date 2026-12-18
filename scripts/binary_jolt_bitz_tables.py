#!/usr/bin/env python3
"""Price versioned BitZ layouts, pin the table values, and print the BitZ tables.

`--write` regenerates `binary_jolt_bitz_table_pins.json`, the default run checks it, and
`--print` writes the schedule, budget and prime-ledger tables to stdout as Markdown. The
script never edits documentation.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import binary_jolt_bitz_planner as planner
from scripts import binary_jolt_planner_prefix as prefix

PINS = Path(__file__).with_name('binary_jolt_bitz_table_pins.json')


class Rectangle(NamedTuple):
    cls: str
    first_bit: int
    width: int       # log2 columns
    height: int      # log2 rows, the class capacity
    offset: int      # P1 bit address

    @property
    def size(self):
        return 1 << (self.width + self.height)

    def address(self, row, bit):
        column = bit - self.first_bit
        if not (0 <= row < 1 << self.height and 0 <= column < 1 << self.width):
            raise ValueError('source is outside rectangle')
        return self.offset + (row << self.width) + column


class LogicalLayout(NamedTuple):
    N: int
    rectangles: tuple[Rectangle, ...]
    split: frozenset[str]


def placed_layout(counts, split):
    rectangles = []
    for cls, count in counts.items():
        bits = planner.CATALOG[cls][1]
        widths = ([j for j in range(bits.bit_length()) if bits >> j & 1]
                  if cls in split else [(bits-1).bit_length()])
        height = (count-1).bit_length()
        for j in widths:
            first = bits >> (j+1) << (j+1) if cls in split else 0
            rectangles.append(Rectangle(cls, first, j, height, 0))
    rectangles.sort(key=lambda rect: -rect.size)  # stable: class order
    offset = 0
    for i, rect in enumerate(rectangles):
        rectangles[i] = rect._replace(offset=offset)
        offset += rect.size
    return LogicalLayout(planner.next2(offset), tuple(rectangles), frozenset(split))


def p1_layout(counts, log_n_max=planner.LOG_N_MAX):
    """Return the ordinary P1 geometry, or raise LayoutTooLarge above the limit."""
    if type(log_n_max) is not int or not 0 <= log_n_max <= planner.LOG_N_MAX:
        raise ValueError('layout limit exceeds the version domain')
    if counts.keys() - planner.CATALOG.keys() or any(type(k) is not int or k < 0 for k in counts.values()):
        raise ValueError('expected nonnegative integer counts for catalog classes')
    counts = {c: counts[c] for c in planner.CLASS_ORDER if counts.get(c)}
    ordinary_size, _, split = planner.layout(counts)
    if ordinary_size > 1 << log_n_max:
        raise planner.LayoutTooLarge(f'ordinary log N = {ordinary_size.bit_length()-1}, limit = {log_n_max}')
    return placed_layout(counts, split)


def price_layout(counts, log_n_max=planner.LOG_N_MAX, **kw):
    """Return the P1 layout with its P5 schedule, or None for no schedule/empty."""
    layout = p1_layout(counts, log_n_max)
    counts = {c: k for c, k in counts.items() if k}
    if not counts:
        return None
    caps = {c: planner.next2(k) for c, k in counts.items()}
    m = (sum(caps.values())-1).bit_length()
    rows = sum(planner.CATALOG[c][6] for c in counts)
    comparison, decoder = planner.sparse_dims(counts)
    n = layout.N.bit_length()-1
    schedule = planner.plan(n, planner.defect_bits(counts), m, rows, planner.fq_mults(caps, layout.split, m, n),
                            comparison, decoder, guards=int(rows > len(counts)), **kw)
    return None if schedule is None else dict(schedule, N=layout.N, m=m, layout=layout)


def budgeted_prime_security():
    """Check prime density and composite acceptance for the shared sampler."""
    identity, version = prefix.budgeted_prime_identity()
    inventory = prefix.prime_phase_inventory()
    candidates, bases, attempts = planner.SAMPLER_CAP, planner.MR_BASES, planner.DRAW_CAP
    assert (candidates, bases, attempts) == (
        inventory['candidate_cap'], inventory['miller_rabin_bases'],
        inventory['attempts_per_uniform_integer'])
    assert candidates * planner.Fraction(1, 4)**bases == planner.Fraction(1, 1 << 128)
    for r in range(1, 13):
        high = planner.Fraction(1 << (128-r))
        for fraction in planner.INTERVAL_CANDIDATES:
            low = high*fraction
            assert (high-low)/2 <= 45*planner.prime_count_floor(low, high)
    row = inventory['descriptor_versions'][str(version)]
    assert row['policy_identity'] == identity
    return {'descriptor_version': version, **row}


def budgeted_prime_security_table():
    value = budgeted_prime_security()
    certificate = value['honest_abort_certificate']
    tilt = certificate['rational_tilt_witness']
    return f'''| Event or resource | Certified bound |
|---|---|
| Ordinary integer descriptor | v{value['descriptor_version']} |
| Ordinary protocol identity | `{value['policy_identity']}` |
| Composite acceptance loss before grind filtering | 4096·4^-70 = 2^-128 |
| Joint projection and composite loss | ε_prime ≤ min(1, k/P₀ + 2^-128) |
| Joint grind selection | k·2^128 ≤ floor(P₀)·(2^g−1) |
| Shared raw-draw cap | {value['maximum_raw_draws']:,} |
| Whole prime phase, including its eight-byte check | {value['maximum_squeeze_bytes']:,} bytes / {value['maximum_rate_blocks']:,} blocks |
| Combined candidate, range-attempt and raw-cap exhaustion | ≤ 2^-{certificate['budget_bits']} |
| Accepted rational tilt z | {tilt['numerator']}/{tilt['denominator']} |
| Joint Chernoff inequality | M(z)/z^(N+1) + (44/45)^4096 + 4096·71·2^-256 ≤ 2^-{certificate['budget_bits']} |
| Prime-phase permutation coefficient 2L_phase² | {value['bounded_L_permutation_coefficient']:,} |
'''


def check_prime_class(selected, defect, m, n):
    """Check each Fq inequality at the lowest prime admitted by the interval."""
    q = (planner.fixed_prime(selected['r_max'])[1] if selected['interval'] is None else
         int((1 << (128-selected['r_max'])) * selected['interval']))
    assert all((q << planner.BITZ_PRIME_MAX_BITS) >= c << 128
               for c, count in planner.fq_sites(m, n, 1) if count), 'Fq class bound'
    if selected['interval'] is not None:
        high = planner.Fraction(1 << (128-selected['r_max']))
        low = high * selected['interval']
        projection = planner.projection_grind(defect, low, high)
        assert projection <= planner.BITZ_PRIME_MAX_BITS, 'projection class bound'
        error = (planner.Fraction(planner.bad_prime_count(defect, math.ceil(low)),
                                  planner.prime_count_floor(low, high))
                 + planner.Fraction(1, 1 << 128))
        assert error/(1 << projection) <= planner.Fraction(1, 1 << 128), 'joint prime bound'
        assert projection == 0 or error/(1 << (projection-1)) > planner.Fraction(1, 1 << 128), 'least joint grind'


def first_committed_rates():
    first = next(n for n in range(10, 33) if len(planner.mix_plan('mul', n)['levels']) > 1)
    plan = planner.mix_plan('mul', first)
    _, untapered_closing, _, untapered_rate = planner.aux_choice(plan['levels'], 1 << 30, None, target=0)
    return first, plan, planner.next2(plan['aux_bits']), untapered_closing, untapered_rate


def schedule_tables():
    header = ('| log2 N | r_k | Partials | Terminal C | Bytes | Work | Exps | Fq grind | '
              'Aux live bits | Rate | L/U | Least W_BITZ | Share of control | Time (ms, model) |\n'
              '|---:|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|')
    domains = range(10, 33)
    crossovers = '\n'.join(planner.crossover_row(mix, budget) for mix in ('mul', 'bigint')
                           for budget in (planner.W_BITZ, None))
    return f'''Mul

{header}
{chr(10).join(planner.table_row('mul', n) for n in domains)}

Bigint

{header}
{chr(10).join(planner.table_row('bigint', n) for n in domains)}

| Family | Prime class maximum | W_BITZ | Last clear log N (records) | r_k | Bytes | Work | First committed log N (records) | r_k | Bytes | Work | Jump |
|---|---|---:|---|---|---:|---:|---|---|---:|---:|---:|
{crossovers}
'''


def budget_sweep():
    sweep = '\n'.join(planner.sweep_row(budget) for budget in planner.SWEEP_BUDGETS)
    return f'''| W_BITZ | n=18 | n=22 | n=26 | n=28 | n=32 |
|---:|---|---|---|---|---|
{sweep}
'''


def markdown():
    return '\n'.join((
        '### Schedule tables\n', schedule_tables(),
        '### Budget sweep\n', budget_sweep(),
        '### Budgeted prime ledger\n', budgeted_prime_security_table()))


# The three log T = 26 census cuts whose ordinary layout exceeds LOG_N_MAX.
CENSUS_OVERFLOWS = {
    0: {'MUL': 5_559_379, 'MULHU': 5_171_967, 'DIVU': 1},
    11: {'MUL': 5_837_937, 'MULHU': 5_444_407, 'DIVU': 700},
    14: {'MUL': 4_750_846, 'MULHU': 4_410_153, 'DIVU': 1_883},
}


def check_price(plan):
    """Check admission and return the auxiliary parameter-set ID, if any."""
    assert plan is not None, 'no admissible schedule'
    assert plan['work'] <= planner.W_BITZ, 'integer work exceeds the cap'
    assert plan['symbols'] <= 1 << 30, 'auxiliary symbols exceed the cap'
    rate = plan['rate']
    if rate is None:
        assert plan['aux_bits'] == plan['symbols'] == 0
        return None
    capacity = planner.next2(plan['aux_bits'])
    assert plan['symbols'] == capacity * planner.RATE_DENOMINATOR[rate] // 8
    log_rows = max(1, capacity.bit_length() - 9)
    registered = planner._J['traces'] + planner._J['auxiliary']
    rows = [row for row in registered if row['set'] == rate and row['t'] == log_rows]
    assert len(rows) == 1, f'no unique registered row for rate {rate}, t={log_rows}'
    return rows[0]['set_id']


def census_table(path):
    """Audit all 22 log T = 26 cuts and check their receipts against current prices."""
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    cuts = [row for row in lines if row['kind'] == 'family_chunk']
    assert [cut['index'] for cut in cuts] == list(range(22)), 'expected the original 22 cuts'
    table = [
        '| Cut | Live class counts | log N | Row exponents | Auxiliary rate | Symbol bytes | Work |',
        '|---:|---|---:|---|---:|---:|---:|',
    ]
    rejected = set()
    for cut in cuts:
        index, receipt = cut['index'], cut['plan']
        assert cut['log_T'] == 26
        counts = {name: count for name, count in cut['class_counts'].items() if count}
        live_counts = ', '.join(f'{name} {count:,}' for name, count in counts.items())
        try:
            selected = price_layout(counts)
        except planner.LayoutTooLarge:
            rejected.add(index)
            assert CENSUS_OVERFLOWS.get(index) == counts and cut['status'] == 'rejected'
            assert receipt['error'] == 'LayoutTooLarge { needed: 33, limit: 32 }'
            log_n = planner.layout(counts)[0].bit_length() - 1
            assert log_n == 33
            table.append(f'| {index} | {live_counts} | {log_n} (rejected) | - | - | - | - |')
            continue
        parameter_set = check_price(selected)
        log_n = selected['N'].bit_length() - 1
        assert cut['status'] == 'admitted'
        auxiliary = receipt['auxiliary']['Ok']
        if (auxiliary is None) != (parameter_set is None):
            raise ValueError(f'cut {index}: receipt auxiliary presence disagrees with current pricing')
        if auxiliary is None:
            auxiliary = {'parameter_set': None, 'symbol_bytes': 0}
        for field, actual, expected in (
            ('log_N', receipt.get('log_N'), log_n),
            ('work', receipt.get('work'), selected['work']),
            ('parameter_set', auxiliary.get('parameter_set'), parameter_set),
            ('symbol_bytes', auxiliary.get('symbol_bytes'), selected['symbols']),
        ):
            if actual != expected:
                raise ValueError(f'cut {index}: receipt {field} is {actual!r}, '
                                 f'current pricing expects {expected!r}')
        rate = planner.RATE_SETS[selected['rate']] if selected['rate'] is not None else 'none'
        row_exponents = ', '.join(str(r) for _, r, _ in selected['levels'])
        table.append(f'| {index} | {live_counts} | {log_n} | {row_exponents} | '
                     f'{rate} | {selected["symbols"]:,} | {selected["work"]:,} |')
    assert rejected == set(CENSUS_OVERFLOWS), 'P1 must reject exactly the three overflow cuts'
    return f'Ordinary P1 admitted {len(cuts) - len(rejected)}/22.\n\n' + '\n'.join(table)


def pins():
    arity = [[n, *planner.isolated_arity_experiment(n)] for n in (18, 22, 26, 30, 32)]
    first, taper, capacity, before_closing, before_rate = first_committed_rates()
    word = planner.workload('word', 1 << 18)
    small, plain = planner.proof(word, 22), planner.proof(word, 22, aux_target=0)
    return {'owner': 'scripts/binary_jolt_bitz_tables.py --write',
            'budgeted_prime_security': budgeted_prime_security(),
            'class_maximum': planner.BITZ_PRIME_MAX_BITS,
            'work_cap': planner.W_BITZ,
            'three_percent_diagnostic': planner.default_budget(),
            'least_budget': list(planner.least_budget()),
            'arity': arity,
            'first_committed_mul': [first, taper['rate'], round(taper['bytes']),
                                    before_rate, round(taper['plain']+before_closing), capacity,
                                    round(planner.aux_closing(capacity, taper['rate'])[0]), round(before_closing)],
            'symbol_cap_2g_mul32': round(planner.mix_plan('mul', 32, aux_symbol_cap=1 << 31)['bytes']),
            'target_1g_mul28': round(planner.mix_plan('mul', 28, aux_target=1 << 30)['bytes']),
            'word_taper': [small['rate'], plain['rate'], plain['bytes'] - small['bytes']]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--write', action='store_true', help='regenerate the pins file')
    mode.add_argument('--print', action='store_true', help='print the BitZ tables as Markdown')
    mode.add_argument('--census', type=Path, help='audit the log T = 26 JSONL census against current prices')
    args = parser.parse_args()
    if args.census:
        try:
            print(census_table(args.census))
        except ValueError as error:
            parser.exit(1, f'{error}\n')
        return
    if args.print:
        print(markdown(), end='')
        return
    expected_pins = json.dumps(pins(), sort_keys=True, indent=2) + '\n'
    if args.write:
        PINS.write_text(expected_pins)
        print(PINS.relative_to(ROOT))
    elif not PINS.exists() or PINS.read_text() != expected_pins:
        raise SystemExit('BitZ table pins are stale. Run --write.')
    else:
        print('BitZ table pins match their owners')


if __name__ == '__main__':
    main()
