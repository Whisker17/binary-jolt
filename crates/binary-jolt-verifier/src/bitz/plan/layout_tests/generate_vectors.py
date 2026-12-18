#!/usr/bin/env python3
"""Generate the Rust P1 layout vectors from the Python reference."""

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[5]))
from scripts import binary_jolt_bitz_planner as planner


BIGINT_RUST_CLASSES = {name: ''.join(part.capitalize() for part in name.split('_')) + 'Mod'
                       for name in planner.BIG_CATALOG}
BIGINT_PYTHON_CLASSES = {rust: python for python, rust in BIGINT_RUST_CLASSES.items()}


def rust_class(name):
    if name is None:
        return None
    return BIGINT_RUST_CLASSES.get(name, name.title())


def python_class(name):
    return BIGINT_PYTHON_CLASSES.get(name, name.upper())


def layout_vector(name, counts, limit):
    _, expected_sizes, split = planner.capacity_layout(counts)
    pieces = []
    for cls, first, height, _ in planner.slot_spans(counts):
        bits = planner.CATALOG[cls][1]
        if cls in split:
            for bit, width in planner.spans(bits):
                pieces.append((-(height + width), planner.CLASS_ORDER.index(cls), first, bit,
                               cls, height, width))
        else:
            width = (bits - 1).bit_length()
            pieces.append((-(height + width), planner.CLASS_ORDER.index(cls), first, 0,
                           cls, height, width))
    rectangles, offset = [], 0
    for neg_log, _, first, bit, cls, height, width in sorted(pieces):
        size = 1 << -neg_log
        part = {'Bit': width} if cls in split else 'Whole'
        rectangles.append(dict(cls=rust_class(cls), part=part, size=size, offset=offset,
                               first=first, bit=bit, height=height, width=width))
        offset += size
    assert [r['size'] for r in rectangles] == expected_sizes
    log_n = (offset - 1).bit_length() if offset else None
    return dict(name=name, counts={rust_class(c): k for c, k in counts.items()}, limit=limit,
                candidates=[] if offset > 1 << limit else [dict(log_n=log_n, rectangles=rectangles)])


def write_or_check(path, result, check):
    if check:
        if path.read_text() != result:
            raise SystemExit(f'{path} differs from the Python reference')
    else:
        path.write_text(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='compare instead of writing generated fixtures')
    args = parser.parse_args()
    cases = [
        ('empty', {'MUL': 0, 'DIVU': 0}, 12),
        ('power_of_two_fits', {'MUL': 8}, 11),
        ('power_of_two_overflows', {'MUL': 8, 'MULHU': 8, 'DIVU': 1}, 12),
        ('singleton', {'MUL': 1}, 7),
        ('ordinary_fits', {'MUL': 5, 'MULHU': 5, 'DIVU': 1}, 13),
        ('power_of_two_plus_one', {'MUL': 5, 'MULHU': 5, 'DIVU': 1}, 12),
        ('last_live', {'MUL': 11, 'MULHU': 11, 'DIVU': 1}, 14),
        ('rectangle_count_before_class', {'MUL': 5, 'MULHU': 6, 'MULW': 1, 'DIVU': 1}, 12),
        ('mulh', {'MUL': 5, 'MULH': 5, 'DIVU': 1}, 12),
        ('mulhsu', {'MUL': 5, 'MULHSU': 5, 'DIVU': 1}, 12),
        ('mulw', {'MUL': 5, 'MULW': 9, 'DIVU': 1}, 12),
        ('multiple_overflow', {'MUL': 9, 'MULHU': 9, 'MULH': 5}, 13),
        ('nonzero_dummy', {'MUL': 8, 'DIVU': 5}, 12),
    ]
    layouts = [json.dumps(layout_vector(*case), separators=(',', ':')) for case in cases]
    write_or_check(HERE / 'vectors.json', '[\n  ' + ',\n  '.join(layouts) + '\n]\n', args.check)


if __name__ == '__main__':
    main()
