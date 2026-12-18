#!/usr/bin/env python3
"""Copy certified Rust-owned Johnson rows for the BitZ auxiliary pricing model.

`--write` extracts t=1..22, rates 2^-5..2^-10, shrink one from the guarded
manifest. Rates 2^-5..2^-8 have production auxiliary identities. Rates 2^-9
and 2^-10 are forecasts in `auxiliary_pricing`, with no runtime identity.
`--check` verifies every exact phase bound and Theorem 4.10 hypothesis and
requires the installed pricing file to match its Rust-owned source rows.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'scripts/binary_jolt_bitz_aux_schedules.json'
MANIFEST = ROOT / 'scripts/binary_jolt_johnson_schedules.json'
AUX_T = range(1, 23)
AUX_RATE_LOGS = range(5, 11)
REPRODUCE = ((10, 'r4-s1'), (11, 'r4-s1'), (14, 'r2-s1'))


def ledger():
    if 'f128_johnson_committed' in sys.modules:
        return sys.modules['f128_johnson_committed']
    spec = importlib.util.spec_from_file_location('f128_johnson_committed', ROOT / 'scripts/f128_johnson_committed.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules['f128_johnson_committed'] = module
    spec.loader.exec_module(module)
    return module


def rate_name(r0: int) -> str:
    return f'r{r0}-s1'


def source_rows():
    J = ledger()
    data = json.loads(MANIFEST.read_text())
    assert data['schema'] == J.SCHEMA, 'regenerate the Rust-owned WHIR manifest first'
    assert data['max_grinding_bits'] == J.MAX_BITS
    selected = {}
    for row in data['auxiliary'] + data['auxiliary_pricing']:
        rate = row['levels'][0]['d'] - row['levels'][0]['c']
        if row['t'] not in AUX_T or rate not in AUX_RATE_LOGS:
            continue
        key = row['t'], rate
        assert key not in selected, f'duplicate auxiliary pricing shape {key}'
        row['set'] = rate_name(rate)
        selected[key] = J.decode_row(row)
    keys = [(t, r) for t in AUX_T for r in AUX_RATE_LOGS]
    assert set(selected) == set(keys), 'Rust-owned auxiliary pricing coverage is incomplete'
    return [selected[key] for key in keys]


def file_text(rows) -> str:
    J = ledger()
    header = dict(schema='bitz-aux-johnson-v2', source=J.SCHEMA,
                  manifest_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
                  role='trace', shrink=1, t=[AUX_T.start, AUX_T.stop-1],
                  rate_logs=[AUX_RATE_LOGS.start, AUX_RATE_LOGS.stop-1])
    body = ',\n'.join('  '+json.dumps(r, default=J.encode) for r in rows)
    return '{\n'+''.join(f' {json.dumps(k)}: {json.dumps(v)},\n' for k, v in header.items()) \
        + f' "rows": [\n{body}\n ]\n}}\n'


def load(path: Path = OUT):
    data = json.loads(path.read_text())
    for row in data['rows']:
        for key in ('bytes', 'seconds'):
            row[key] = Fraction(int(row[key][0]), int(row[key][1]))
    return data


def check_row(row) -> None:
    J = ledger()
    t, levels = row['t'], row['levels']
    r0 = levels[0]['d']-levels[0]['c']
    assert row['set'] == rate_name(r0) and row['mu'] == t+1 and row['role'] == 'trace'
    assert all(v['d'] == levels[i-1]['d']-1 for i, v in enumerate(levels) if i)
    J.verify_row(row)


def certify(rows, workers):
    if workers == 1:
        list(map(check_row, rows))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(check_row, rows))
    J = ledger()
    manifest = {(r['t'], r['set']): J.decode_row(r)
                for r in json.loads(MANIFEST.read_text())['traces']}
    for key in REPRODUCE:
        J.verify_row(manifest[key])


def check(workers: int) -> int:
    rows = source_rows()
    certify(rows, workers)
    assert OUT.read_text() == file_text(rows), f'{OUT} is stale; run this owner with --write'
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--write', action='store_true')
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--workers', type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    if not (args.write or args.check) or args.workers < 1:
        parser.error('choose --write or --check and a positive worker count')
    if args.write:
        rows = source_rows()
        certify(rows, args.workers)
        text = file_text(rows)
        with NamedTemporaryFile(mode='w', dir=OUT.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(text)
        try:
            temporary.replace(OUT)
        finally:
            temporary.unlink(missing_ok=True)
        print(OUT)
    if args.check:
        print(f'Certified {check(args.workers)} Rust-owned auxiliary Johnson pricing rows; '
              'every phase error <= 2^-128 and every Theorem 4.10 hypothesis holds.')


if __name__ == '__main__':
    main()
