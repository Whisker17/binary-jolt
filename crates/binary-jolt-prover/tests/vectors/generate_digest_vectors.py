#!/usr/bin/env python3
"""Independent digest KATs for the counting-loop wire fixtures.

First run generate_digest_fixture on Linux with SHA3-256 digests. Then run this
script with --write (or --check). Program bytes and witness rows are literal
protocol/arithmetic fixtures, independent of Rust's encoder. Hashing uses the
byte-oriented Keccak permutation checked against FIPS SHA3.
The proof reconstruction selects transmitted messages from transcript events
in verifier order. The prover and verifier check the round arithmetic.
"""
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parents[2] / 'binary-jolt-verifier/tests/vectors/generate_session_vectors.py'
spec = importlib.util.spec_from_file_location('session_reference', REFERENCE)
ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)


# AUIPC; ADDI x2,-8; ADDI x1,0; ADDI x3,3; ADDI x1,1; BLT x1,x3,-4; jolt.success.
# Decoded rows (variant, rs1, rs2, rd, immediate) and source words. The run ends
# before the halt row (SUCCESS, variant 50), which final_pc addresses.
COUNTING_LOOP = (
    [(34, 0, 0, 2, 0), (0, 2, 0, 2, -8), (0, 0, 0, 1, 0), (0, 0, 0, 3, 3),
     (0, 1, 0, 1, 1), (28, 1, 3, 0, -4), (50, 0, 0, 0, 0)],
    [0x117, 0xff810113, 0x93, 0x300193, 0x108093, 0xfe30cee3, 0x305b],
)
PC = 0x80000000
LOWEST = 0x7fffffe0
LOG_K_BYTECODE = (len(COUNTING_LOOP[0]) - 1).bit_length()
IMAGE_WORDS = (len(COUNTING_LOOP[1]) + 1) // 2
# StaticGeometry::for_image_words: at least LOG_ROW_WORDS = 2.
LOG_IMAGE_WORDS = max((IMAGE_WORDS - 1).bit_length(), 2)
FINAL_PC = PC + 4 * (len(COUNTING_LOOP[0]) - 1)

# Protocol batch inventory at (t,b,a,m)=(6,3,5,2): rounds, stored width, outputs, round bits.
BATCHES = [
    ('spartan.outer', 12, 3, 3, 2), ('router.slots', 17, 2, 5, 1),
    ('router.cycles', 6, 5, 18, 3), ('memory.read', 11, 3, 7, 2),
    ('memory.image', 2, 2, 256, 1), ('memory.value', 6, 4, 4, 2),
    ('memory.bytecode', 3, 2, 257, 1), ('reduce.cycles', 6, 3, 256, 2),
]


def front_sites():
    for index, (name, count, _, _, bits) in enumerate(BATCHES):
        if index == 0:
            yield 'tau.f2', 4
        elif index == 3:
            yield 'tau.output', 3
        yield from [(name, bits)] * count


def word(value):
    return (value & ((1 << 64) - 1)).to_bytes(8, 'little')


def program_bytes(program=COUNTING_LOOP):
    rows, words = program
    body = b'binary-jolt-program-v1' + word(len(rows))
    for i, (variant, rs1, rs2, rd, immediate) in enumerate(rows):
        body += word(PC + 4*i) + bytes([variant, rs1, rs2, rd]) + word(immediate)
    body += word((len(words) + 1) // 2)
    for i in range(0, len(words), 2):
        value = words[i] | ((words[i+1] if i+1 < len(words) else 0) << 32)
        body += word(PC + 4*i) + word(value)
    return body


def trace_bytes():
    prefix = [
        [0x80000000, 0, 0, 0], [0xfffffff8, 0x1000000000000, 0, 0],
        [0, 0x2000000000000, 0, 0], [3, 0x4000000000000, 0, 0],
        [1, 0x8000000000000, 0, 0], [0, 0x10000000010005, 0, 0],
        [3, 0x8000000000000, 0, 0], [0, 0x10000000010001, 0, 0],
        # The final BLT compares 3 with 3: KeysDiffer (bit 80) is zero.
        [1, 0x8000000000000, 0, 0], [0, 0x10000000000000, 0, 0],
    ]
    # Stall rows repeat the jolt.success halt at bytecode index 6 with no write.
    # The index digit indicators start at bit 112; digit 0 has none.
    rows = prefix + [[0, 1 << (47 + 6), 0, 0]] * (64 - len(prefix))
    return b''.join(word(value) for row in rows for value in row)


def static_key_digest(registration, body):
    return ref.digest_reference(b'binary-jolt/static-key-digest/registration-descriptor/v1'
                                + ref.EPOCH_BYTES + bytes([1]) + registration + body)


def preamble(key_digest, registration):
    lowest = LOWEST
    program_size = 8 * IMAGE_WORDS
    # The 18 MemoryLayout words end at io_end = output_end; the stack ends after
    # the program and the empty heap after the 128-byte stack canary.
    dimensions = [6, LOG_K_BYTECODE, 5, lowest, PC, program_size, 0, lowest, lowest,
                  0, lowest, lowest, 8, 8, lowest, lowest+8, lowest+8,
                  lowest+16, 0, PC + program_size, 0, PC + program_size + 128,
                  lowest+16]
    return (b''.join(map(word, dimensions))
            + word(2) + bytes([0x12, 0x34, 0, 0, 0, 0, 0, 0])
            + word(0) + word(0) + key_digest + word(FINAL_PC) + registration + word(0))


def proof_header(registration):
    assert len(registration) == 32
    # The counting loop declares zero records after log_T and log_K_ram.
    packed = b'BJPF' + ref.EPOCH_BYTES + bytes([2]) + registration + bytes([6, 5, 0]) + word(FINAL_PC)
    assert len(packed) == 52
    return packed + bytes(-len(packed) % 8)


def stream_wire(registration, events, ends, nonces):
    """Select the committed counting-loop messages independently of the Rust writer."""
    def message(index, width):
        kind, value = events[index]
        assert kind == 'absorb' and len(value) == width, index
        return bytes(value)

    nonce_sites = iter(nonces)

    def grind(index):
        at, nonce = next(nonce_sites)
        assert at == index and message(index, 8) == word(nonce)
        assert events[index + 1] == ['squeeze', 8]
        assert events[index + 2][0] == 'challenges'
        return word(nonce)

    header = proof_header(registration)
    wire = bytearray(header)
    wire.extend(message(0, 32))
    previous_end = 1
    rounds = 0
    for (name, count, width, outputs, _), end in zip(BATCHES, ends, strict=True):
        start = end - outputs - 4 * count
        assert start >= previous_end
        # F2 and Output each protect a challenge vector before this batch's first round.
        if name in ('spartan.outer', 'memory.read'):
            wire.extend(grind(previous_end))
        elif name == 'memory.image':
            # The sole transmitted native input precedes its batching coefficient.
            assert start == previous_end + 2 and events[previous_end + 1][0] == 'challenges'
            wire.extend(message(previous_end, 16))
        for index in range(start, end - outputs, 4):
            wire.extend(message(index, 16 * width))
            wire.extend(grind(index + 1))
            assert len(events[index + 3][1]) == 16
            rounds += 1
        for index in range(end - outputs, end):
            wire.extend(message(index, 16))
        previous_end = end
    assert next(nonce_sites, None) is None
    rows = trace_bytes()
    wire.extend(rows)
    fields = sum(count * width + outputs for _, count, width, outputs, _ in BATCHES) + 1
    assert len(wire) == len(header) + 32 + 16 * fields + 8 * len(nonces) + len(rows)
    return bytes(wire), rounds


def replay(key_digest, registration):
    import copy
    tape = json.loads((HERE / 'events-sha3.json').read_text())
    sponge = ref.Duplex(ref.session(0, 1, 1, 1))
    instance = preamble(key_digest, registration)
    sponge.absorb(instance)
    initial = sponge.snapshot()
    sites = list(front_sites())
    bits = iter(bit for _, bit in sites)
    ends = tape['batch_ends']
    assert len(ends) == 8 and ends == sorted(set(ends))
    events = tape['events']
    # The bytecode batch draws 17 scalars and one batching coefficient.
    bytecode_start = ends[6] - 257 - 4 * LOG_K_BYTECODE
    assert bytecode_start == ends[5] + 18
    assert all(kind == 'challenges' and len(value) == 16
               for kind, value in events[ends[5]:bytecode_start])
    states = []
    absorbed, squeezed = 0, 0
    nonces = []
    for index, (kind, value) in enumerate(tape['events']):
        if kind == 'absorb':
            before = copy.deepcopy(sponge)
            previous = bytes(value)
            sponge.absorb(previous)
            absorbed += len(previous)
        elif kind == 'squeeze':
            assert value == 8 and len(previous) == 8
            difficulty = next(bits)
            nonce = int.from_bytes(previous, 'little')
            assert nonce < 1 << (difficulty + 7)
            for candidate in range(nonce + 1):
                trial = copy.deepcopy(before)
                trial.absorb(word(candidate))
                check = int.from_bytes(trial.squeeze(8), 'little')
                if check & ((1 << difficulty) - 1) == 0:
                    assert candidate == nonce
                    break
            else:
                raise AssertionError('nonce failed the independent duplex predicate')
            assert int.from_bytes(sponge.squeeze(8), 'little') & ((1 << difficulty) - 1) == 0
            squeezed += 8
            nonces.append((index - 1, nonce))
        else:
            assert kind == 'challenges'
            assert sponge.squeeze(len(value)) == bytes(value), index
            squeezed += len(value)
        if index + 1 in ends:
            states.append(sponge.snapshot())
    assert next(bits, None) is None and len(nonces) == 65
    wire, rounds = stream_wire(registration, events, ends, nonces)
    charges = {}
    for (owner, difficulty), (_, nonce) in zip(sites, nonces, strict=True):
        charge = charges.setdefault(owner, dict(v3=0, v4=0, v5=0))
        charge['v3'] += (difficulty + 14) // 8
        charge['v4'] += max(1, (nonce.bit_length() + 6) // 7)
        charge['v5'] += 8
    transcript = dict(preamble=instance.hex(), initial=initial, batch_ends=ends,
                batch_states=states, final=sponge.snapshot(), nonce_sites=len(nonces),
                round_count_words=0, fixed_width_rounds=rounds, absorbed_bytes=absorbed,
                front_end_nonce_bytes=8 * len(nonces), nonce_widths=charges,
                squeezed_bytes=squeezed, event_count=len(tape['events']),
                effects_sha3_256=hashlib.sha3_256(json.dumps(tape, sort_keys=True, separators=(',', ':')).encode()).hexdigest())
    return transcript, wire


def vectors():
    ref.vectors()  # Validate the reference permutation against FIPS SHA3.
    metadata = b''.join(map(word, [1, PC, LOG_K_BYTECODE, len(COUNTING_LOOP[0]),
                                   LOWEST, 4, LOG_IMAGE_WORDS, PC]))
    rows = trace_bytes()
    key = (HERE / 'key-sha3.bin').read_bytes()
    proof = (HERE / 'wire-sha3.bin').read_bytes()
    program = ref.digest_reference(program_bytes())
    key_header = b'BJKY' + ref.EPOCH_BYTES + bytes([2])
    assert key.startswith(key_header)
    key = key[len(key_header):]
    registration, key = key[:32], key[32:]
    assert key[:32] == program
    assert key[32:96] == metadata
    # Transparent static table: 2^(1 + max(b, m - 2)) rows of four words.
    assert len(key[96:]) == 32 << (1 + max(LOG_K_BYTECODE, LOG_IMAGE_WORDS - 2))
    commitment = ref.digest_reference(word(6) + rows)
    header = proof_header(registration)
    assert len(header) == 56 and proof.startswith(header)
    assert proof[len(header):len(header)+32] == commitment
    assert proof.endswith(rows)
    key_digest = static_key_digest(registration, key)
    transcript, independent_wire = replay(key_digest, registration)
    assert proof == independent_wire, 'native wire differs from the independent native encoder'
    return {'sha3': dict(program_digest=program.hex(),
        key_digest=key_digest.hex(), transcript=transcript,
        trace_commitment=commitment.hex(), wire_length=len(independent_wire),
        wire_sha3_256=hashlib.sha3_256(independent_wire).hexdigest())}


if __name__ == '__main__':
    ref.run_vectors(HERE / 'digest_vectors.json', vectors, __doc__,
                    'PASS: independent counting-loop program/key/commitment digest vectors')
