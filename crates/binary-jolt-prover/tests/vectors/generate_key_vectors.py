#!/usr/bin/env python3
"""Check the frozen SHA3-256 key literals after generate_digest_fixture --keys-only."""
import argparse
import importlib.util
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('digest_reference', HERE / 'generate_digest_vectors.py')
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)
word = reference.word
PC = 0x80000000
# The source words of generate_digest_fixture's key_vectors: the counting loop
# before the end rule, ending ADDI x4,1; SD x4,0(x2); JAL x0,0.
KEY_LOOP = (
    reference.COUNTING_LOOP[0][:6] + [(0, 0, 0, 4, 1), (25, 0, 2, 4, 0), (38, 0, 0, 0, 0)],
    reference.COUNTING_LOOP[1][:6] + [0x100213, 0x413023, 0x6f],
)


def canonical_programs(version):
    # Decoded rows (variant, rs1, rs2, rd, immediate), plus relative image words.
    cases = [
        ([(38, 0, 0, 0, 0)], [(2, 0x6f)]),
        ([(18, 0, 2, 1, -8), (25, 0, 1, 2, -8)], []),
        ([(11, 0, 1, 2, 4)], []),
        ([(37, 0, 0, 0, 0)], []),
        ([(38, 0, 0, 0, 0)], [(3, 0x0123456789abcdef)]),
    ]
    for rows, image in cases:
        body = f'binary-jolt-program-v{version}'.encode() + word(len(rows))
        for i, (variant, rs1, rs2, rd, immediate) in enumerate(rows):
            body += word(PC + 4*i) + bytes([variant, rs1, rs2, rd]) + word(immediate)
        body += word(len(image))
        for index, value in image:
            body += word(PC - 16 + 8*index) + word(value)
        yield body


def rust_constant(source, name):
    pattern = rf'const {name}: &str =\s*"([0-9a-f]*)";'
    match = re.search(pattern, source)
    assert match, name
    return match[1]


def check_vectors():
    reference.ref.vectors()
    source = (HERE.parents[1] / 'src/key/tests.rs').read_text()
    old_programs = re.search(r'const PROGRAM_DIGESTS: \[&str; 5\] = \[(.*?)\];', source, re.S)
    old_programs = re.findall(r'"([0-9a-f]+)"', old_programs[1])
    digest = lambda body: reference.ref.digest_reference(body).hex()
    data = json.loads((HERE / 'key-vectors-sha3.json').read_text())
    programs = [[digest(body) for body in canonical_programs(version)] for version in (1, '1-configured', '1-pair')]
    loop_v1 = digest(reference.program_bytes(KEY_LOOP))
    loop_body = reference.program_bytes(KEY_LOOP)
    loop_configured = digest(loop_body.replace(b'binary-jolt-program-v1', b'binary-jolt-program-v1-configured', 1))
    loop_pair = digest(loop_body.replace(b'binary-jolt-program-v1', b'binary-jolt-program-v1-pair', 1))
    for case, profile, b, families, program in [
        ('counting_loop_whir', 1, 4, b'', loop_v1),
        ('counting_loop_transparent', 1, 4, b'', loop_v1),
        ('configured_zicclsm', 3, 11, bytes.fromhex('020900200a0020'), loop_configured),
        ('configured_zbc_xgf128', 13, 4, bytes.fromhex('02010020040020'), loop_pair),
    ]:
        vector = data[case]
        key = bytes.fromhex(vector['key'])
        prefix = b'BJKY' + reference.ref.EPOCH_BYTES + bytes([2])
        assert key.startswith(prefix), (case, 'key header')
        key = key[len(prefix):]
        registration, key = key[:32], key[32:]
        metadata = b''.join(map(word, [profile, PC, b, 9, PC-32, 4, 3, PC]))
        assert key[:32].hex() == vector['program_digest'] == program, (case, 'program')
        assert key[32:96] == metadata and key[96:96+len(families)] == families, (case, 'metadata')
        payload = key[96+len(families):]
        assert len(payload) == (1024 if case == 'counting_loop_transparent' else 32), (case, 'payload')
        assert reference.static_key_digest(registration, key).hex() == vector['key_digest'], (case, 'key digest')
    assert programs[0] == old_programs
    for case, prefix in [('counting_loop_whir', 'WHIR'), ('counting_loop_transparent', 'TRANSPARENT')]:
        assert data[case]['key'] == rust_constant(source, prefix + '_KEY')
        assert data[case]['key_digest'] == rust_constant(source, prefix + '_DIGEST')
    assert data['whir_sample_point'] == rust_constant(source, 'WHIR_Z0')
    assert all(f'"{literal}"' in source for group in programs[1:] for literal in group)
    assert loop_configured == rust_constant(source, 'CONFIGURED_LOOP_DIGEST')
    assert loop_pair == rust_constant(source, 'PAIR_LOOP_DIGEST')
    fused = data['configured_zbc_xgf128']
    assert f'"{fused["key"][-64:]}"' in source
    assert f'"{fused["key_digest"]}"' in source
    # The Zicclsm JSON uses b=11. The Rust test uses b=4, with the same
    # commitment as the plain WHIR case and the Zicclsm family list.
    zicclsm = bytes.fromhex(data['configured_zicclsm']['key'])[9:]
    registration, zicclsm = zicclsm[:32], zicclsm[32:]
    root = bytes.fromhex(data['counting_loop_whir']['key'][-64:])
    body = zicclsm[:48] + word(4) + zicclsm[56:-32] + root
    active_digest = reference.static_key_digest(registration, body).hex()
    assert f'"{active_digest}"' in source

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.parse_args()
    check_vectors()
    print('PASS: independent SHA3-256 program and static-key digest vectors')
