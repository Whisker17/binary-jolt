#!/usr/bin/env python3
"""Print the prime-phase squeeze-domain bound from the current source."""

import argparse
import json
import re
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.locked_jolt import checkout
from scripts import binary_jolt_prime_cap as prime_cap


VERSION_OWNER = Path('crates/binary-jolt-verifier/src/bitz/plan/version.rs')
INTEGER_OWNER = Path('crates/binary-jolt-integer/src/sample.rs')
CHALLENGE_OWNER = Path('crates/jolt-transcript/src/challenge.rs')


def _source_integer(source, name):
    match = re.search(r'\bconst\s+' + re.escape(name)
                      + r'\s*:\s*\w+\s*=\s*([0-9_]+)\s*;', source)
    if match is None:
        raise ValueError('missing literal source constant: ' + name)
    return int(match[1].replace('_', ''))


def budgeted_prime_identity(root=ROOT):
    """Read the exact-cap identity from its single Rust owner."""
    source = (root / VERSION_OWNER).read_text()
    match = re.search(r'\bconst\s+BUDGETED_PRIME_PROTOCOL\s*:[^=]+='
                      r'\s*b"([^"\n]+/v([0-9]+))"\s*;', source)
    if match is None:
        raise ValueError('missing literal BUDGETED_PRIME_PROTOCOL identity')
    return match[1], int(match[2])


def prime_phase_inventory(root=ROOT):
    """Deterministic sampled-prime phase bounds, independent of honest fixtures.

    The ordinary version names the policy. A complete mixed-field transcript
    inventory remains an admission obligation.
    """
    version = (root / VERSION_OWNER).read_text()
    integer = (root / INTEGER_OWNER).read_text()
    challenge = (checkout(root / 'Cargo.toml') / CHALLENGE_OWNER).read_text()
    candidates = _source_integer(version, 'MAX_PRIME_CANDIDATES')
    attempts = _source_integer(integer, 'MAX_SAMPLE_ATTEMPTS')
    squeeze_bytes = _source_integer(version, 'SQUEEZE_BYTES')
    bases = _source_integer(version, 'PRIME_MR_BASES')
    nonce_bytes, rate_bytes = 8, 128
    identity, budgeted_version = budgeted_prime_identity(root)
    if budgeted_version != _source_integer(version, 'BUDGETED_PRIME_DESCRIPTOR_VERSION'):
        raise ValueError('budgeted prime protocol and descriptor versions differ')
    budgeted_cap = _source_integer(version, 'BUDGETED_PRIME_RAW_DRAWS')
    exact = prime_cap.certificate()
    liar_inverse = _source_integer(version, 'PRIME_LIAR_INVERSE')
    if (budgeted_cap, candidates, attempts, bases, liar_inverse) != (
            exact['raw_draw_cap'], prime_cap.CANDIDATES, prime_cap.RANGE_ATTEMPTS,
            prime_cap.BASES, 1 / (1 - prime_cap.COMPOSITE_REJECT)):
        raise ValueError('budgeted prime sampler differs from the exact abort certificate')
    phase_bytes = nonce_bytes + budgeted_cap * squeeze_bytes
    blocks = (phase_bytes + rate_bytes - 1) // rate_bytes
    if (phase_bytes, blocks) != (exact['maximum_squeeze_bytes'], exact['maximum_rate_blocks']):
        raise ValueError('budgeted prime phase differs from the exact abort certificate')
    phase = {
        'maximum_raw_draws': budgeted_cap,
        'maximum_squeeze_bytes': phase_bytes,
        'maximum_rate_blocks': blocks,
        'bounded_L_permutation_coefficient': 2 * blocks * blocks,
        'policy_identity': identity,
        'honest_abort_certificate': exact,
    }
    return {
        'scope': 'sampled BitZ prime phase, public and committed modes',
        'complete_mixed_field_inventory': False,
        'candidate_cap': candidates,
        'miller_rabin_bases': bases,
        'attempts_per_uniform_integer': attempts,
        'bytes_per_raw_draw': squeeze_bytes,
        'nonce_check_bytes': nonce_bytes,
        'rate_bytes': rate_bytes,
        'descriptor_versions': {str(budgeted_version): phase},
        'fixed_prime_sampler_draws': 0,
        'residue_challenge_bytes': _source_integer(challenge, 'RUNTIME_PRIME_WIDE_BYTES'),
    }


def squeeze_domain_maximum(root=ROOT):
    """Version-scoped prime bounds beside the historical native/family envelope.

    The 4096-byte result comes from the pinned C5 argument. Adding the prime
    phase does not certify unenumerated private Residue challenge phases.
    """
    return {
        'native_family': {'maximum_squeeze_bytes': 4096, 'maximum_rate_blocks': 32,
                          'reserved_L': 32, 'argument': 'pinned historical C5 inventory'},
        'prime': prime_phase_inventory(root),
        'complete_mixed_field_inventory': False,
    }


def mixed_row_components(root=ROOT):
    """Compute the enumerated mixed components, leaving the full inventory open."""
    verifier = root / 'crates/binary-jolt-verifier/src'
    arith = root / 'crates/binary-jolt-arith/src'
    prime = prime_phase_inventory(root)
    _, version = budgeted_prime_identity(root)
    upstream = checkout(root / 'Cargo.toml')
    word_bytes = _source_integer(
        (upstream / 'crates/jolt-transcript/src/codec.rs').read_text(), 'WORD_BYTES')
    rate = word_bytes * _source_integer(
        (root / 'crates/binary-jolt-transcript/src/lane.rs').read_text(), 'RATE')
    field_bytes = _source_integer(
        (upstream / 'crates/jolt-algebra/src/binary/f128.rs').read_text(), 'NUM_BYTES')
    check_bytes = _source_integer(
        (upstream / 'crates/jolt-transcript/src/pow.rs').read_text(), 'CHECK_BYTES')

    def blocks(size):
        return (size + rate - 1) // rate

    phase = prime['descriptor_versions'][str(version)]
    phase_bytes = check_bytes + phase['maximum_raw_draws'] * prime['bytes_per_raw_draw']
    if (phase_bytes, blocks(phase_bytes)) != (
            phase['maximum_squeeze_bytes'], phase['maximum_rate_blocks']):
        raise ValueError('mixed prime phase differs from the versioned certificate')

    prime_prefixes = {}
    for name, delayed_bases in (('single_base', 1), ('metered', 3)):
        draws = 1 + delayed_bases * prime['attempts_per_uniform_integer']
        size = draws * prime['bytes_per_raw_draw']
        prime_prefixes[name] = {
            'raw_draws': draws, 'squeeze_bytes': size,
            'with_check_bytes': size + check_bytes, 'rate_blocks': blocks(size + check_bytes),
        }

    schedule = (verifier / 'whir/snapshot_johnson.rs').read_text()
    records = re.findall(r'^\s*&\[([\d, ]+)\],\s*// snapshot s=(\d+)\s*$', schedule, re.M)
    if len(records) != len(re.findall(r'^\s*&\[', schedule, re.M)):
        raise ValueError('unrecognised snapshot schedule record')
    position_phases = []
    for payload, exponent in records:
        # Generated record order follows Record::level in whir/johnson.rs.
        record = bytes(map(int, payload.split(',')))
        exponent = int(exponent)
        remaining = exponent + 1
        cursor = 2
        for level in range(record[1]):
            kind, folds, _, _ = record[cursor:cursor + 4]
            remaining -= folds
            cursor += 4
            if kind == 1:
                count = int.from_bytes(record[cursor:cursor + 2], 'big')
                grind, next_batch = record[cursor + 2:cursor + 4]
                if not grind or (level + 1 < record[1] and not next_batch):
                    raise ValueError('unseparated snapshot position phase')
                # draw_positions uses u32 coordinates and squeezes whole F128 elements.
                requested = 4 * count
                size = check_bytes + (requested + field_bytes - 1) // field_bytes * field_bytes
                position_phases.append((size, exponent))
                cursor += 3
            elif kind != 0:
                raise ValueError('unexpected level kind in snapshot schedule')
            cursor += 1 + folds
        if remaining < 0 or cursor + remaining != len(record):
            raise ValueError('unexpected snapshot schedule length')
    position_bytes, peak_exponent = max(position_phases)

    columns = _source_integer((arith / 'layout.rs').read_text(), 'SHEET_COLUMNS')
    growth_bytes = columns * field_bytes

    # Use the upper register count for the conservative transcript allowance.
    configuration = (arith / 'configuration.rs').read_text()
    register_counts = re.search(
        r'fn register_count\(self\) -> usize \{\s*if self\.hid\(\) \{\s*(\d+)'
        r'\s*\} else \{\s*(\d+)\s*\}', configuration)
    if register_counts is None:
        raise ValueError('unexpected register_count definition')
    session = (verifier / 'transcript/session.rs').read_text()
    tag_bytes = int(re.search(r'fn bytes\(self\) -> \[u8; (\d+)\]', session)[1])
    digest_bytes = int(re.search(r'struct Digest256\(pub \[u8; (\d+)\]\)', session)[1])
    endpoint = max(map(int, register_counts.groups())) * word_bytes
    endpoint += digest_bytes + 2 * field_bytes + word_bytes
    role_header = tag_bytes + 2 * word_bytes
    outgoing_header = 2 * word_bytes
    return {
        'prime': phase,
        'prime_prefixes': prime_prefixes,
        'snapshot_certificate': {
            'maximum_squeeze_bytes': position_bytes, 'maximum_rate_blocks': blocks(position_bytes),
            'peak_exponent': peak_exponent,
        },
        'growth': {'squeeze_bytes': growth_bytes, 'rate_blocks': blocks(growth_bytes)},
        'role_statement_additions': {
            'Single': 0,
            'First': role_header + outgoing_header + endpoint,
            'Middle': role_header + outgoing_header + 2 * endpoint,
            'Last': role_header + endpoint,
        },
        'complete_mixed_field_inventory': False,
        'whole_row_maximum': None,
    }


class PrimeInventoryTests(unittest.TestCase):
    def test_versioned_prime_bounds_include_nonce(self):
        result = prime_phase_inventory()
        _, budgeted_version = budgeted_prime_identity()
        self.assertEqual(set(result['descriptor_versions']), {str(budgeted_version)})
        current = result['descriptor_versions'][str(budgeted_version)]
        self.assertEqual(current['maximum_raw_draws'], 19788)
        self.assertEqual(current['maximum_squeeze_bytes'], 316616)
        self.assertEqual(current['maximum_rate_blocks'], 2474)
        self.assertEqual(current['bounded_L_permutation_coefficient'], 12241352)
        self.assertEqual(current['honest_abort_certificate'], prime_cap.certificate())
        self.assertEqual(result['fixed_prime_sampler_draws'], 0)
        self.assertEqual(result['residue_challenge_bytes'], 40)
        self.assertFalse(result['complete_mixed_field_inventory'])

    def test_source_constant_reader_rejects_unknown_expressions(self):
        with self.assertRaises(ValueError):
            _source_integer('const CAP: u32 = 1 << 15;', 'CAP')
        with self.assertRaises(ValueError):
            _source_integer('const OTHER: u32 = 19788;', 'CAP')
        self.assertEqual(_source_integer('pub const CAP: u32 = 19_788;', 'CAP'), 19788)

    def test_mixed_row_prime_components(self):
        result = mixed_row_components()
        self.assertEqual(result['prime']['maximum_squeeze_bytes'], 316616)
        self.assertEqual(result['prime']['maximum_rate_blocks'], 2474)
        self.assertEqual(result['prime_prefixes'], {
            'single_base': {
                'raw_draws': 257, 'squeeze_bytes': 4112, 'with_check_bytes': 4120, 'rate_blocks': 33,
            },
            'metered': {
                'raw_draws': 769, 'squeeze_bytes': 12304, 'with_check_bytes': 12312, 'rate_blocks': 97,
            },
        })

    def test_mixed_row_growth_snapshot_and_header_components(self):
        result = mixed_row_components()
        self.assertEqual(result['growth'], {'squeeze_bytes': 4096, 'rate_blocks': 32})
        self.assertEqual(result['snapshot_certificate'], {
            'maximum_squeeze_bytes': 1016, 'maximum_rate_blocks': 8, 'peak_exponent': 12,
        })
        self.assertEqual(result['role_statement_additions'], {
            'Single': 0, 'First': 648, 'Middle': 1232, 'Last': 632,
        })
        self.assertFalse(result['complete_mixed_field_inventory'])
        self.assertIsNone(result['whole_row_maximum'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--test', action='store_true')
    args = parser.parse_args()
    if args.test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(PrimeInventoryTests)
        return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1
    print(json.dumps(squeeze_domain_maximum(), sort_keys=True, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
