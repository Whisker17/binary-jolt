#!/usr/bin/env python3
"""Canonical balanced read-address layout of binary-jolt-protocol section 2.

Family segment exponents couple chunk selection to the committed-sheet placement
of binary-jolt-segments section 3. The trace occupies sheet 0. Width lists are ordered from the least significant chunk.
"""
from collections import namedtuple
from functools import lru_cache
from pathlib import Path
import json
import sys

# Layout::new uses the balanced rule within the bytecode limit of the static schedules.
RUST_RULE = "balanced"
Domain = namedtuple('Domain', 'chunk_bits bytecode_exponents ram_exponents '
                    'max_trace_sheets static_row_exponents binding_layout')
SPEC_DOMAIN = Domain(5, range(1, 29), range(5, 33), 1, range(2, 30), (28, 32))
RUST_DOMAIN = SPEC_DOMAIN._replace(
    bytecode_exponents=range(1, 25), static_row_exponents=range(2, 26),
)

MAX_CHUNK_BITS = SPEC_DOMAIN.chunk_bits
MAX_CHUNKS = 12
LOG_T_MAX = 31
MAX_LOG_ROWS = 32
FIXED_COLUMNS = 81
SHEET_COLUMNS = 256
MAX_TRACE_SHEETS = SPEC_DOMAIN.max_trace_sheets

ReadAddressLayout = namedtuple(
    'ReadAddressLayout', 'bytecode_widths ram_widths p_t p_c used gaps key d_ptr',
    defaults=(None,))


def balanced_widths(bits, count):
    """Split an index evenly, putting the wider chunks on its low bits."""
    if not 1 <= count <= bits:
        raise ValueError('chunk count must be in 1..=index bits')
    narrow, wider = divmod(bits, count)
    return [narrow + 1] * wider + [narrow] * (count - wider)


def trace_geometry(bytecode_widths, ram_widths):
    """Place RAM then bytecode chunks, with no chunk crossing a trace sheet."""
    cursor, gaps = FIXED_COLUMNS, []
    for bits in (*ram_widths, *bytecode_widths):
        columns = (1 << bits) - 1
        if cursor % SHEET_COLUMNS + columns > SHEET_COLUMNS:
            end = cursor + SHEET_COLUMNS - cursor % SHEET_COLUMNS
            gaps.append((cursor, end))
            cursor = end
        cursor += columns
    sheets = 1 << (((cursor + SHEET_COLUMNS - 1) // SHEET_COLUMNS) - 1).bit_length()
    return sheets, cursor, tuple(gaps)


def aligned_runs(columns):
    """Maximal aligned power-of-two runs confined to one trace sheet."""
    out, present, index = [], set(columns), 0
    while index < len(columns):
        column, bits = columns[index], 0
        while (column % (1 << (bits + 1)) == 0
               and column // SHEET_COLUMNS == (column + (1 << (bits + 1)) - 1) // SHEET_COLUMNS
               and all(column + offset in present for offset in range(1 << (bits + 1)))):
            bits += 1
        out.append((column, bits))
        index += 1 << bits
    return out


def committed_sheets(log_T, p_t, used, gaps, segments):
    """Count committed sheets with the canonical section 3 segment allocator."""
    return _committed_sheets(log_T, p_t, used, tuple(gaps), tuple(segments))


@lru_cache(32768)
def _committed_sheets(log_T, p_t, used, gaps, segments):
    spare = set(range(used, p_t * SHEET_COLUMNS))
    for start, end in gaps:
        spare.update(range(start, end))
    T, sheets = 1 << log_T, p_t
    free = [(column % SHEET_COLUMNS, column // SHEET_COLUMNS * T, bits, log_T)
            for column, bits in aligned_runs(sorted(spare))]
    for exponent in sorted(segments, reverse=True):
        while not any(bits + height >= exponent for _, _, bits, height in free):
            free.append((0, sheets * T, 8, log_T + sheets.bit_length() - 1))
            sheets *= 2
        chosen = min((run for run in free if run[2] + run[3] >= exponent),
                     key=lambda run: (-run[2], run[2] + run[3], run[1], run[0]))
        free.remove(chosen)
        column, row, bits, height = chosen
        width = min(exponent, bits)
        target_height = exponent - width
        while height > target_height:
            height -= 1
            free.append((column, row + (1 << height), bits, height))
        while bits > width:
            bits -= 1
            free.append((column + (1 << bits), row, bits, height))
    return sheets


@lru_cache(None)
def _candidates(log_K_bytecode, log_K_ram):
    if not (log_K_bytecode in SPEC_DOMAIN.bytecode_exponents
            and log_K_ram in SPEC_DOMAIN.ram_exponents):
        raise ValueError('unsupported front-end layout')
    candidates = []
    for d_bytecode in range(1, min(MAX_CHUNKS, log_K_bytecode) + 1):
        bytecode = balanced_widths(log_K_bytecode, d_bytecode)
        if bytecode[0] > MAX_CHUNK_BITS:
            continue
        for d_ram in range(1, min(MAX_CHUNKS, log_K_ram) + 1):
            ram = balanced_widths(log_K_ram, d_ram)
            if ram[0] > MAX_CHUNK_BITS:
                continue
            p_t, used, gaps = trace_geometry(bytecode, ram)
            if p_t > MAX_TRACE_SHEETS:
                continue
            columns = sum((1 << bits) - 1 for bits in (*bytecode, *ram))
            key = (1, d_bytecode + d_ram, max(d_bytecode, d_ram), columns, d_ram)
            candidates.append(ReadAddressLayout(tuple(bytecode), tuple(ram), p_t, p_t, used, gaps, key))
    if not candidates:
        raise ValueError('no admissible read-address layout')
    return tuple(sorted(candidates, key=lambda layout: layout.key))


@lru_cache(None)
def _minimum_occupied_columns(log_K_bytecode, log_K_ram):
    return min(layout.used - sum(end - start for start, end in layout.gaps)
               for layout in _candidates(log_K_bytecode, log_K_ram))


@lru_cache(None)
def _choose(log_K_bytecode, log_K_ram, log_T, segments):
    if any(exponent < 0 for exponent in segments):
        raise ValueError('unsupported segment dimensions')
    candidates = _candidates(log_K_bytecode, log_K_ram)
    if not segments:
        return candidates[0]
    occupied = _minimum_occupied_columns(log_K_bytecode, log_K_ram) << log_T
    cells = occupied + sum(1 << exponent for exponent in segments)
    sheet_cells = SHEET_COLUMNS << log_T
    required = (cells + sheet_cells - 1) // sheet_cells
    sheet_floor = 1 << (required - 1).bit_length()
    best = None
    for layout in candidates:
        # Disjoint trace/family area bounds every candidate from below. Once
        # attained, later candidates cannot improve the remaining key.
        if best is not None and best.p_c == sheet_floor:
            break
        p_c = committed_sheets(log_T, layout.p_t, layout.used, layout.gaps, segments)
        candidate = layout._replace(p_c=p_c, key=(p_c, *layout.key[1:]))
        if best is None or candidate.key < best.key:
            best = candidate
    return best


def family_segments(log_T, families, d_ptr):
    """Separate-family sizing model, with one shared balanced pointer count."""
    try:
        from scripts import binary_jolt_segments_ledger as ledger
    except ImportError:
        import binary_jolt_segments_ledger as ledger
    builders = {'clmul': ledger.clmul_segments,
                'gf': ledger.gf_segments}
    return tuple(exponent for name, n in families
                 for _, exponent in builders[name](log_T, n, d_ptr=d_ptr))


def check_trace_exponent(log_T):
    if not 1 <= log_T <= LOG_T_MAX:
        raise ValueError('trace exponent outside domain')


def choose_layout(log_K_bytecode, log_K_ram, *, log_T=22, segments=(), families=(),
                  d_ptr=None):
    """Select the least native layout key, deriving the binary pointer when present."""
    check_trace_exponent(log_T)
    if families:
        return _choose_families(log_K_bytecode, log_K_ram, log_T,
                                tuple(sorted(segments, reverse=True)),
                                tuple(sorted(families)), d_ptr)
    if d_ptr is not None:
        raise ValueError('pointer chunks require families')
    segments = tuple(sorted(segments, reverse=True))
    if segments:
        # When every segment has at least 256 cells, this removes a common
        # power of two from row coordinates without changing allocator choices.
        shift = min(log_T - 1, min(segments) - 8)
        if shift > 0:
            log_T -= shift
            segments = tuple(exponent - shift for exponent in segments)
    return _choose(log_K_bytecode, log_K_ram, log_T, segments)


@lru_cache(None)
def _choose_families(log_K_bytecode, log_K_ram, log_T, segments, families, d_ptr):
    low, high = (log_T + 4) // 5, min(MAX_CHUNKS, log_T)
    if d_ptr is not None and not low <= d_ptr <= high:
        raise ValueError('unsupported pointer chunk count')
    counts = range(low, high + 1) if d_ptr is None else (d_ptr,)
    best = None
    seen_segments = set()
    for count in counts:
        exponents = tuple(sorted(segments + family_segments(log_T, families, count),
                                 reverse=True))
        # Equal segment sizes give the same sheet/read-address key; the earlier
        # count wins the final pointer tie-break.
        if exponents in seen_segments:
            continue
        seen_segments.add(exponents)
        layout = choose_layout(log_K_bytecode, log_K_ram, log_T=log_T,
                               segments=exponents)
        candidate = layout._replace(key=(*layout.key, count), d_ptr=count)
        if best is None or candidate.key < best.key:
            best = candidate
        # No candidate can improve on one sheet and the least read-address key.
        if candidate.key[:-1] == _candidates(log_K_bytecode, log_K_ram)[0].key:
            break
    return best

def chunk_widths(log_K_bytecode, log_K_ram, *, log_T=22, segments=()):
    """Return (bytecode widths, RAM widths), chunk 0 first, as two lists."""
    layout = choose_layout(log_K_bytecode, log_K_ram, log_T=log_T, segments=segments)
    return list(layout.bytecode_widths), list(layout.ram_widths)


RUST_FIXTURE = (Path(__file__).resolve().parents[1] / 'crates' /
                'binary-jolt-arith/tests/fixtures/ra_layout_widths.json')


def rust_fixture_text():
    """Widths and placement of every implemented layout, for Layout::new to match."""
    rows = []
    for b in RUST_DOMAIN.bytecode_exponents:
        for a in RUST_DOMAIN.ram_exponents:
            layout = choose_layout(b, a)
            assert layout.p_t == 1 and not layout.gaps
            rows.append(json.dumps({'b': b, 'a': a, 'bytecode': list(layout.bytecode_widths),
                                    'ram': list(layout.ram_widths), 'used': layout.used}))
    return '[\n' + ',\n'.join('  ' + row for row in rows) + '\n]\n'


def rust_chunk_widths(log_K_bytecode, log_K_ram):
    """Widths implemented by Layout::new, for files shared with Rust only."""
    if not (log_K_bytecode in RUST_DOMAIN.bytecode_exponents
            and log_K_ram in RUST_DOMAIN.ram_exponents):
        raise ValueError('unsupported implemented front-end layout')
    return chunk_widths(log_K_bytecode, log_K_ram)


if __name__ == '__main__':
    if sys.argv[1:] == ['--write-fixture']:
        RUST_FIXTURE.write_text(rust_fixture_text())
        print(RUST_FIXTURE)
    elif sys.argv[1:] == ['--check-fixture']:
        assert RUST_FIXTURE.read_text() == rust_fixture_text(), 'run --write-fixture'
    else:
        sys.exit('usage: binary_jolt_ra_layout.py --write-fixture | --check-fixture')
