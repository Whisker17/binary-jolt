#!/usr/bin/env python3
"""Statement-preamble vectors for Tests/Transcript; --write freezes, --check compares.

A public-program statement instance
(crates/binary-jolt-verifier/src/transcript.rs::statement_instance, no continuation, families or
records) under the session (digest 0, RV64I, public, parameter set 1): the instance's SHA3-256, the
session id and the 16 bytes squeezed after the preamble. The instance absorbs no protocol tag. It
ends with the record words of
crates/binary-jolt-arith/src/family/capacity/entries.rs::statement_words, which for an empty record
list are the single count word 0.

The session id and the response come from `session` and `response` of the independent Python
model crates/binary-jolt-verifier/tests/vectors/generate_session_vectors.py, which this script
loads by path and does not modify. The digest comes from Python's hashlib. Nothing here calls the
Rust transcript. The output is statement_vectors.json beside this script.
"""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL = HERE.parent.parent / 'crates/binary-jolt-verifier/tests/vectors/generate_session_vectors.py'
OUTPUT = HERE / 'statement_vectors.json'


def load_model():
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location('session_model', MODEL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def statement_vectors(model):
    le = lambda w: w.to_bytes(8, 'little')
    padded = lambda b: le(len(b)) + b + bytes((-len(b)) % 8)
    words = [20, 10, 16, 0x7fff8000, 0x80000000] + [0x1000 + 0x10 * i for i in range(18)]
    digest = bytes((11 * i + 5) % 256 for i in range(32))
    body = (b''.join(map(le, words)) + padded(bytes(range(1, 10))) + padded(bytes([0xaa]))
            + le(1) + digest + le(0x80000124) + le(0))
    seed = model.session(0, 1, 0, 1)
    return {'statement_preamble': dict(
        instance_bytes=len(body), instance_sha3=hashlib.sha3_256(body).hexdigest(),
        session=seed.hex(), response=model.response(seed, body).hex())}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    result = statement_vectors(load_model())
    if args.write:
        OUTPUT.write_text(json.dumps(result, indent=2) + '\n')
    else:
        if not OUTPUT.exists() or json.loads(OUTPUT.read_text()) != result:
            sys.exit(f'FAIL: {OUTPUT.name} differs from the generated statement vectors')
        print('PASS: statement-preamble vectors')
