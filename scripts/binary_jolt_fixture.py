"""Digest manifests and validated, disposable full-output caches.

Canonical JSON uses sorted keys, separators (',', ':'), ensure_ascii=False,
no trailing newline, and UTF-8. Checks compare both the digest and projection.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from fractions import Fraction

HERE = Path(__file__).resolve().parent
NAMES = ('transcript_policy', 'public_positional')


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False).encode('utf-8')


def digest(data):
    return hashlib.sha3_256(canonical(data)).hexdigest()


def manifest(name, data):
    result = dict(manifest_schema='binary-jolt-digest-v1',
                  canonical_json='sorted keys; separators , and :; ensure_ascii=false; UTF-8; no newline',
                  sha3_256=digest(data))
    if name == 'transcript_policy':
        result.update(summary=data['summary'],
                      phase_eta_values=[list(v) for v in sorted({tuple(r['eta']) for r in data['phase_rows']})],
                      row_counts={k: len(v) for k, v in data['costs'].items()},
                      phase_row_count=len(data['phase_rows']))
        rows = []
        for row in data['phase_rows']:
            if row['set_id'] != 1:
                continue
            selected = {k: v for k, v in row.items() if k not in ('FV', 'eta')}
            scaled = Fraction(*map(int, row['FV'])) * (1 << 128)
            truncated = scaled.numerator * 10**6 // scaled.denominator
            selected['FV_times_2_pow_128'] = f'{truncated // 10**6}.{truncated % 10**6:06d}'
            rows.append(selected)
        result['set1_phase_summary'] = rows
    elif name == 'public_positional':
        result.update(row_count=len(data), configuration='rv64i',
                      sets=list(range(1, 7)), t_range=[min(r['t'] for r in data), max(r['t'] for r in data)], widths=sorted({r['w'] for r in data}),
                      reference_rows=[r for r in data if (r['set_id'], r['t']) == (1, 22)],
                      set1_maxima=[dict(w=w, **{k: max(r[k] for r in data if r['set_id'] == 1 and r['w'] == w)
                                               for k in ('K', 'G')}) for w in sorted({r['w'] for r in data})])
    else:
        raise ValueError(name)
    return json.loads(canonical(result))


def paths(name, here=HERE):
    if name not in NAMES:
        raise ValueError(name)
    filename = f'binary_jolt_{name}.json'
    return here / filename, here / '.binary-jolt-cache' / filename


def write_json(path, data, *, ensure_ascii=True):
    """Preserve mtimes when a Rust include_str! input is byte-identical."""
    encoded = (json.dumps(data, indent=2, ensure_ascii=ensure_ascii) + '\n').encode()
    if not path.exists() or path.read_bytes() != encoded:
        path.write_bytes(encoded)


def publish(name, data, write=False, here=HERE):
    path, cache = paths(name, here)
    projected = manifest(name, data)
    if write:
        write_json(path, projected, ensure_ascii=False)
    else:
        assert json.loads(path.read_text(encoding='utf-8')) == projected, f'generated JSON differs: {path.name}'
    cache.parent.mkdir(exist_ok=True)
    # Workers may request the same cache concurrently; readers see complete JSON.
    with tempfile.NamedTemporaryFile(dir=cache.parent, delete=False) as output:
        output.write(canonical(data))
        temporary = Path(output.name)
    temporary.replace(cache)


def load(name, here=HERE):
    path, cache = paths(name, here)
    expected = json.loads(path.read_text(encoding='utf-8'))
    try:
        data = json.loads(cache.read_text(encoding='utf-8'))
        if digest(data) == expected['sha3_256'] and manifest(name, data) == expected:
            return data
    except (OSError, ValueError, KeyError, TypeError):
        pass
    command = [str(here / 'binary_jolt_transcript_policy.py'),
               '--public-check' if name == 'public_positional' else '--check']
    subprocess.run([sys.executable, '-B', *command], check=True, capture_output=True)
    data = json.loads(cache.read_text(encoding='utf-8'))
    assert manifest(name, data) == expected, f'invalid regenerated cache: {cache}'
    return data
