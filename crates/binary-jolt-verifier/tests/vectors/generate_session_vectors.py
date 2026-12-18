#!/usr/bin/env python3
"""Independent binary v1 session/native-response vectors; --write freezes, --check compares.

Uses Python hashlib for FIPS SHAKE/SHA3 and the Keccak reference round mapping
below for overwrite-duplex responses, never the Rust transcript implementation.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from scripts.binary_jolt_format import format_epoch
from scripts.binary_jolt_fixture import write_json

EPOCH_BYTES = format_epoch(ROOT).to_bytes(4, "little")

MASK = (1 << 64) - 1
RC = [0x1, 0x8082, 0x800000000000808a, 0x8000000080008000, 0x808b,
      0x80000001, 0x8000000080008081, 0x8000000000008009, 0x8a, 0x88,
      0x80008009, 0x8000000a, 0x8000808b, 0x800000000000008b,
      0x8000000000008089, 0x8000000000008003, 0x8000000000008002,
      0x8000000000000080, 0x800a, 0x800000008000000a,
      0x8000000080008081, 0x8000000000008080, 0x80000001,
      0x8000000080008008]
RHO = [[0, 36, 3, 41, 18], [1, 44, 10, 45, 2], [62, 6, 43, 15, 61],
       [28, 55, 25, 21, 56], [27, 20, 39, 8, 14]]

def rol(x, n):
    return ((x << n) | (x >> ((64 - n) % 64))) & MASK

def permute(a):
    for rc in RC:
        c = [a[x] ^ a[x+5] ^ a[x+10] ^ a[x+15] ^ a[x+20] for x in range(5)]
        d = [c[(x-1)%5] ^ rol(c[(x+1)%5], 1) for x in range(5)]
        b = [0] * 25
        for x in range(5):
            for y in range(5):
                b[y + 5*((2*x+3*y)%5)] = rol(a[x+5*y] ^ d[x], RHO[x][y])
        a = [b[x+5*y] ^ ((~b[(x+1)%5+5*y]) & b[(x+2)%5+5*y])
             for y in range(5) for x in range(5)]
        a[0] ^= rc
    return a

def digest_reference(body, pad=6):
    padded = bytearray(body)
    padded.append(pad)
    padded.extend(bytes((-len(padded)) % 136))
    padded[-1] |= 0x80
    a = [0] * 25
    for start in range(0, len(padded), 136):
        block = padded[start:start+136]
        for i in range(17):
            a[i] ^= int.from_bytes(block[8*i:8*i+8], 'little')
        a = permute(a)
    return b''.join(x.to_bytes(8, 'little') for x in a)[:32]

DUPLEX_RATE = 128  # transcript duplex rate; the digest above keeps the 136-byte SHA3-256 rate

def session(digest, profile, mode, parameter, static=False):
    prefix = b'binary-jolt/static-key/v1' if static else b'binary-jolt/transcript/v1'
    identity = prefix + EPOCH_BYTES + b''.join(x.to_bytes(8, 'little') for x in [digest, profile, mode, parameter])
    return hashlib.shake_128(identity).digest(32)

def instance():
    body = bytes([2, 3, 5, 7, 11])
    return ((0x0123456789abcdef).to_bytes(8, 'little')
            + len(body).to_bytes(8, 'little') + body.ljust(8, b'\0')
            + bytes((7*i+3) % 256 for i in range(32)))

def response(seed, body):
    state = bytearray(200)
    pos = 0
    for byte in seed + body:
        if pos == DUPLEX_RATE:
            words = [int.from_bytes(state[i:i+8], 'little') for i in range(0, 200, 8)]
            state = bytearray(b''.join(x.to_bytes(8, 'little') for x in permute(words)))
            pos = 0
        state[pos] = byte
        pos += 1
    words = [int.from_bytes(state[i:i+8], 'little') for i in range(0, 200, 8)]
    return b''.join(x.to_bytes(8, 'little') for x in permute(words))[:16]

class Duplex:
    """Specification byte sponge: overwrite rate, lazy exhaustion, separate cursors."""
    def __init__(self, seed):
        self.state = bytearray(200)
        self.absorbed, self.squeezed = 0, DUPLEX_RATE
        self.absorb(seed)

    def permutation(self):
        words = [int.from_bytes(self.state[i:i+8], 'little') for i in range(0, 200, 8)]
        self.state[:] = b''.join(x.to_bytes(8, 'little') for x in permute(words))

    def absorb(self, body):
        if not body:
            return
        self.squeezed = DUPLEX_RATE
        for byte in body:
            if self.absorbed == DUPLEX_RATE:
                self.permutation()
                self.absorbed = 0
            self.state[self.absorbed] = byte
            self.absorbed += 1

    def squeeze(self, size):
        if not size:
            return b''
        self.absorbed = 0
        result = bytearray()
        for _ in range(size):
            if self.squeezed == DUPLEX_RATE:
                self.permutation()
                self.squeezed = 0
            result.append(self.state[self.squeezed])
            self.squeezed += 1
        return bytes(result)

    def snapshot(self):
        return dict(lanes=self.state.hex(), absorb_pos=self.absorbed, squeeze_pos=self.squeezed)


def round_vectors(seed):
    import copy
    first = 0x729ac481852f9b371305a1e702489bdf
    second = 0x95382047abcdef017931204802345678
    result = []
    for kind, fields, bits, absorbed, squeezed in [
        ('ordinary-D3', [first, second, 0], 2, 0, 0),
        ('quotient-D2', [first, 0], 1, 16, 0),
        ('no-round-payload', [], 0, 0, 16),
        ('whir-fold', [second, 0], 1, 16, 16),
        ('whir-closing', [second, 0], 4, 3, 5),
    ]:
        sponge = Duplex(seed)
        sponge.absorb(instance())
        sponge.squeeze(16)
        sponge.absorb(bytes([0xa7]) * (absorbed * 8))
        sponge.squeeze(squeezed * 8)
        before = sponge.snapshot()
        sponge.absorb(b''.join(x.to_bytes(16, 'little') for x in fields))
        after_round = sponge.snapshot()
        nonce, check = None, None
        if bits:
            for candidate in range(1 << (bits + 7)):
                trial = copy.deepcopy(sponge)
                trial.absorb(candidate.to_bytes(8, 'little'))
                word = trial.squeeze(8)
                if int.from_bytes(word, 'little') & ((1 << bits) - 1) == 0:
                    nonce, check, sponge = candidate, word.hex(), trial
                    break
            assert nonce is not None
        challenge = sponge.squeeze(16)
        result.append(dict(kind=kind, fields=[x.to_bytes(16, 'little').hex() for x in fields],
                           bits=bits, absorbed_words=absorbed, squeezed_words=squeezed,
                           before=before, round=after_round, nonce=nonce, check=check,
                           challenge=challenge.hex(), final=sponge.snapshot()))
    return result


def device_vectors():
    """Digest-independent device session used by the prepared PoW ABI KATs."""
    seed = b''.join(x.to_bytes(8, 'little') for x in [742471801862748132,
        4215496447109533520, 13895106855309323883, 10558424367370433167])
    result = []
    for bits, word, nonce in [(1, 0, 0), (4, 20, 0), (14, 4458, 0),
                             (15, 7258, 0), (16, 15580, 0), (17, 47403, 0),
                             (18, 275707, 0), (19, 468391, 0), (20, 468391, 0),
                             (8, 771, 256), (25, 74849733, (1 << 32)-1)]:
        body = word.to_bytes(8, 'little') + bytes(24)
        sponge = Duplex(seed)
        sponge.absorb(b'device-pow-v2'.ljust(32, b'\0'))
        sponge.absorb(body)
        before = sponge.snapshot()
        assert sponge.absorbed == 96
        sponge.absorb(nonce.to_bytes(8, 'little'))
        check = int.from_bytes(sponge.squeeze(8), 'little')
        assert check & ((1 << bits)-1) == 0
        if bits == 25:
            assert check == 10406525376627998720
        if nonce == 256:
            for candidate in range(nonce):
                trial = Duplex(seed)
                trial.absorb(b'device-pow-v2'.ljust(32, b'\0') + body)
                trial.absorb(candidate.to_bytes(8, 'little'))
                assert int.from_bytes(trial.squeeze(8), 'little') & 255
        result.append(dict(bits=bits, seed=body.hex(), nonce=nonce, check=check,
                           prepared=before, nonce_word_index=12,
                           next=sponge.squeeze(16).hex(), final=sponge.snapshot()))
    return result


def vectors():
    for body in [b'', b'abc', bytes(range(256))]:
        assert digest_reference(body) == hashlib.sha3_256(body).digest()
    grid = b''.join(session(0, p, m, s, static)
                    for static in [False, True] for p in range(1, 33)
                    for m in [0, 1] for s in range(1, 7))
    seed = session(0, 1, 1, 3)
    return {
        'device_pow': device_vectors(),
        '0': dict(proof_session=seed.hex(),
                  static_session=session(0, 1, 1, 1, True).hex(),
                  identity_grid_sha3=hashlib.sha3_256(grid).hexdigest(),
                  native_response_proof=response(seed, instance()).hex(),
                  scheduled_rounds=round_vectors(seed)),
    }


def run_vectors(path, generate, description, success):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--write', action='store_true')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    result = generate()
    if args.write:
        write_json(path, result)
    else:
        assert result == json.loads(path.read_text())
        print(success)


if __name__ == '__main__':
    run_vectors(Path(__file__).with_name('session_vectors.json'), vectors, __doc__,
                'PASS: independent raw-SHAKE identities and overwrite-duplex native proof vectors')
