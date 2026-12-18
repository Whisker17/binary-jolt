#!/usr/bin/env python3
"""Keccak spec arithmetic, RMFE identity, wire, layout and composed ledger.

Run: python3 scripts/binary_jolt_keccak_check.py
Uses the committed calibration and certificate fixtures; standard-library only.
"""
import math
import json
import hashlib
import argparse
import sys
from fractions import Fraction as F
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import combinations
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import binary_jolt_one_claim as O
import binary_jolt_composition_bound as C
import binary_jolt_grinding_ledger as L
import binary_jolt_ra_layout as RA
import binary_jolt_configuration_counts as CF
import f128_johnson_committed as JC

Q = 1 << 128
FLAVOURS = ('KECCAKF', 'KECCAKF_XOR', 'SHA3_256_64', 'KECCAK256_64')
FLAG_PAIRS = tuple(combinations(range(len(FLAVOURS)), 2))
GLUE_RELATIONS = 6
VECTOR_DIGEST = 'ddcb52f233e6988aa9047d2aed8e026dcab8560a281118d74b00364ecadfeb5e'
# Two frozen T records from the pinned crate's tests/data/field-vectors.txt.
FIELD_VECTORS = '''T 0x8ff3be26fb2308fb 0x5e20c4a2b30f86c5 0xf4c27dd7eb17c52c 0x19da93c6764033a2 0xa76932571dc7d6ba 0x92bffd441960e6ab 0x38943a97e819b36d 0xa82cdf41b37906b0
T 0x9ea4f7c5f146e701 0x2b28e69217b46704 0x1b1cdb0b68ea5185 0xb8738055f11b2a36 0xd010515de0e5bfce 0xfd47b733587b3f4d 0x17e68b744b38413e 0x0d3ca3d0f09f8713'''
EMBED = (0x40c50b, 0x7f79f2, 0x4b4e0a, 0x72740c,
         0x5357da, 0x1d1c9e, 0x04be6e, 0x785246,
         0x097cdc, 0x109e7e, 0x1f1454, 0x213cfc,
         0x4cfcc8, 0x775770, 0x187386, 0x818a16)
PROJECT = (0x1, 0x7fffffffffff, 0x274e9d3a74e9, 0x1d3a74e9d3a7,
           0x65cb972e5cb9, 0x5cb972e5cb97, 0x6690aec7cd21, 0x5d8f9a42bb1f,
           0x73485763e690, 0x3750967c6ea1, 0x12cf8dd4259f, 0x1ba84b3e3750,
           0x0ad0c9f715a1, 0x064fb8ad0c9f, 0x456864fb8ad0, 0x400000000000)


def clmul(a, b):
    result = 0
    while b:
        if b & 1:
            result ^= a
        a <<= 1
        b >>= 1
    return result


def mul(a, b):
    p = clmul(a, b)
    modulus = Q | 0x87
    while p.bit_length() > 128:
        p ^= modulus << (p.bit_length() - 129)
    return p


def conjugate64(a):
    for _ in range(64):
        a = mul(a, a)
    return a


def inverse(a):
    assert a
    result = a
    for _ in range(1,127):
        result = mul(mul(result,result),a)
    return mul(result,result)


def field_vectors(data):
    counts = {}
    for line in data.splitlines():
        if not line or line.startswith('#'):
            continue
        kind,*words = line.split()
        values = [int(word,16) for word in words]
        a,b,product = [values[i] | (values[i+1] << 64) for i in (0,2,4)]
        assert mul(a,b) == product
        if kind == 'T':
            assert mul(a,values[6] | (values[7] << 64)) == 1
        assert a.to_bytes(16,'little') == values[0].to_bytes(8,'little')+values[1].to_bytes(8,'little')
        counts[kind] = counts.get(kind,0)+1
    return counts


def keccak(state, rounds=24):
    """Specification arithmetic only; frozen vectors and hashlib are the oracle."""
    constants = (0x1,0x8082,0x800000000000808a,0x8000000080008000,
                 0x808b,0x80000001,0x8000000080008081,0x8000000000008009,
                 0x8a,0x88,0x80008009,0x8000000a,0x8000808b,
                 0x800000000000008b,0x8000000000008089,0x8000000000008003,
                 0x8000000000008002,0x8000000000000080,0x800a,
                 0x800000008000000a,0x8000000080008081,0x8000000000008080,
                 0x80000001,0x8000000080008008)
    mask=(1 << 64)-1
    def rot(value,count):
        count %= 64
        return ((value << count) | (value >> ((64-count)%64))) & mask
    offsets=[0]*25
    x,y=1,0
    for i in range(24):
        offsets[x+5*y]=((i+1)*(i+2)//2)%64
        x,y=y,(2*x+3*y)%5
    a=list(state)
    for rc in constants[:rounds]:
        c=[a[x]^a[x+5]^a[x+10]^a[x+15]^a[x+20] for x in range(5)]
        b=[0]*25
        for y in range(5):
            for x in range(5):
                value=a[x+5*y]^c[(x-1)%5]^rot(c[(x+1)%5],1)
                b[y+5*((2*x+3*y)%5)]=rot(value,offsets[x+5*y])
        a=[b[x+5*y]^((mask^b[(x+1)%5+5*y])&b[(x+2)%5+5*y])
           for y in range(5) for x in range(5)]
        a[0]^=rc
    return a


def shapes(t, n):
    d = (t + 4) // 5
    widths = RA.balanced_widths(t, d)
    indicators = sum(1 << w for w in widths)
    blocks = tuple(k for k in range(indicators.bit_length()-1,-1,-1)
                   if indicators & (1 << k))
    return d, widths, indicators, (n+11, n+11, n+11, n+11,
                                  *(n+5+k for _ in range(3) for k in blocks), n+7)


def gkr_phases(n):
    ph = [('keccak initial segment/lane vector', 4, 16*C.H)]
    for layer in range(12):
        # The product point is redrawn outside F_(2^64) (Keccak spec section 7).
        ph.append((f'keccak {layer} RMFE', 6, F(46, Q - (1 << 64))))
        ph.extend((f'keccak {layer} pack {i}', 2, 3*C.H) for i in range(n-3))
        ph.extend((f'keccak {layer} position {i}', 2, 3*C.H) for i in range(11))
        ph.append((f'keccak {layer} beta', 1, 2*C.H))
    ph.extend((f'keccak opening {i}', 1, 2*C.H) for i in range(16))
    ph.append(('keccak slice vector',3,6*C.H))
    return ph


def proof_len(n, depth=12):
    assert 9 <= n <= 18 and 24 % depth == 0
    segments = 24//depth
    b = (segments-1).bit_length()
    slots = 5+b
    return (depth*(47+2*(n-4+b)+33+3)
            +(2+2*slots if segments>1 else 0)+2*(4+slots)+64)


@lru_cache(None)
def public_opening(log_rows, set_id=1):
    """The single class-bounded public opening selected for this trace shape."""
    return tuple(JC.opening_phases(JC.trace_row(log_rows, set_id)))


@lru_cache(None)
def committed_opening(log_rows, static_rows, set_id=1):
    """The committed-mode opening (johnson-opening section 8): two recursions or the
    least slice join, priced by the Johnson ledger's committed selector."""
    if JC.DATA is None:
        JC.init_worker(JC.load_manifest())
    return JC.select_committed((log_rows, set_id, static_rows))


def reference(t, n, mode, *, report=True, implemented=False):
    """`implemented=True` is a historical pre-lane comparison. The runtime fixture
    and report use the one-lane front end. Both paths use mirror link degree n + 6.
    With `report=False` it returns the phases and the runtime's opening: the source parameter set, the selection (public, join or two_recursions) and the
    opening phases."""
    assert not (implemented and report)
    d, widths, indicators, segments = shapes(t, n)
    layout = RA.choose_layout(20, 20, log_T=t, segments=segments)
    wc = 8 + layout.p_c.bit_length()-1
    config = CF.configuration('rv64i_xkeccak')
    before, after = config.front_end(C, t, 20, 20, segments=segments, implemented=implemented)
    ph = list(before) + list(C.image_phases(2)) + list(after)
    if mode == 'public':
        ph = [p for p in ph if 'b5i' not in p[0] and p[0] != 'pi_S']
    native = O.rounds(t, 20, 20, segments=segments, implemented=implemented)
    degree = d + 2
    index = O.NAMES.index('memory.bytecode')
    host = C.BATCH_LABELS[index]
    bytecode = native[host if implemented else index]
    ds = O.merged_degrees(bytecode, [(n+5, degree)])
    increment = sum(ds) - bytecode[0]*bytecode[1]
    at = next(i for i,p in enumerate(ph) if p[0]=='batching b3')
    # The link identity's degree n + 6; the mirror one-hot test draws nothing (precompiles §6).
    link_degree = n+6
    ph[at:at] = O.protected('keccak link', link_degree)
    at = next(i for i,p in enumerate(ph) if p[0]==f'batching b{host}')
    ph[at:at] = [('keccak record draws',0,C.H)]
    start = next(i for i,p in enumerate(ph) if p[0].startswith(f'seed round b{host} r0'))
    end = start
    while end < len(ph) and (ph[end][0].startswith(f'seed round b{host} r') or ph[end][0].startswith(f'round b{host} r')):
        end += 1
    ph[start:end] = O.phase_rounds('keccak record host',ds)
    at = next(i for i,p in enumerate(ph) if p[0].startswith('rho_B') or p[0]=='pi_S')
    batch_n = min(n,18)
    batches = 1 << (n-batch_n)
    ph[at:at] = [p for _ in range(batches) for p in gkr_phases(batch_n)]
    # Independent family tensor coefficients share the existing linear phase.
    if layout.p_c > 1:
        at = next(i for i,p in enumerate(ph) if p[0] in ('S_0','rho'))
        ph[at:] = [('open.columns coefficients',0,C.H), ('open.columns batching',0,C.H)] + O.growth_phases(wc,'open.columns')
    log_rows = t+wc-8
    assert log_rows <= 32
    # The trace commitment's level-0 sample phases precede the front end in every mode.
    # Equal root geometry does not fix the sample-error bound: use the selected source's list.
    commit = list(JC.commit_phases(JC.trace_row(log_rows)))
    source, selection = 1, mode
    if mode == 'committed':
        selected = committed_opening(log_rows, config.static_rows_exponent(20, 2))
        opening, commit, source = selected['ph'], selected['commit'], selected['source']
        selection = 'join' if selected['name'] == 'slice join' else 'two_recursions'
    else:
        opening = public_opening(log_rows)
    ph = C.positional_phases(list(commit) + ph + list(opening))
    if not report:
        return ph, (source, selection, opening)
    bd = C.phase_bound(ph)
    assert C.terms(ph) == (bd.eta,bd.FV)
    assert bd.eta == C.H
    k = C.trunc3(C.kappa_avg(bd.eta,bd.FV,1 << (30 if mode=='committed' else 21)))
    assert k >= C.NATIVE_KAPPA[mode], (t,n,mode,k)
    inner = batches*(proof_len(batch_n)+54)
    # Three pointers, each with d D and d mirror reads (precompiles §6), and one G per
    # pointer and prefix block; flags, forms and glue words.
    record_values = 6*d+len(FLAVOURS)+8+3*indicators.bit_count()
    # z_link, W[4], IsLane, Tag, IncLink (owned by this sole family).
    trace_values = 8
    closure = 0 if layout.p_c == 1 else 2*wc+128
    total = inner + record_values + trace_values + increment + closure
    expected = {(22,14):(1,6,95,51,1412,0,1566),
                (22,18):(8,6,121,51,1508,150,1838),
                (31,24):(2,6,221,60,96512,146,96947)}
    if (t,n) in expected:
        assert (layout.p_c,host,increment,record_values,inner,closure,total)==expected[t,n]
    if report:
        print('reference', (t,n), mode, 'P_C',layout.p_c,'host',host,
          'record_increment',increment, 'record_values',record_values,
          'inner',inner,'closure',closure,'family_elements',total,
          'FV*2^128',format(float(bd.FV/C.H),'.17g'),'kappa',k)
    return ph


def kappa_avg(mode, ph):
    """kappa_avg of a complete phase list: v = 2^21 in public mode, 2^30 in committed mode."""
    bd = C.phase_bound(ph)
    assert C.terms(ph) == (bd.eta,bd.FV) and bd.eta == C.H
    return C.trunc3(C.kappa_avg(bd.eta,bd.FV,1 << (30 if mode == 'committed' else 21)))


ROOT = Path(__file__).resolve().parents[1]
MIXED_DIGESTS = ROOT / 'scripts/binary_jolt_keccak_mixed_digests.json'


def mixed_parameter_inventory():
    """Complete GF/Keccak replay across all six parameter sets and opening branches."""
    config = CF.configuration('rv64i_xgf128_xkeccak')
    t, ng, nk, a, m = 21, 17, 14, 20, 2
    rows = []
    # The two bytecode dimensions cover both committed opening branches per set.
    for b in (5, 20):
        layout = RA.choose_layout(b, a, log_T=t, segments=shapes(t, nk)[3],
                                  families=(('gf', ng),))
        db = layout.d_ptr
        binary_widths = RA.balanced_widths(t, db)
        kd, k_widths, _, _ = shapes(t, nk)
        native_entries = L.front_end_entries(
            t, b, a, chunk_rule=lambda _b, _a: (layout.bytecode_widths, layout.ram_widths))
        # The one-lane mirror front end omits the inner sum-check.
        native_entries = C.mirror_entries(native_entries)
        names = ('Outer', 'Slots', 'Cycles', 'Read', 'Value', 'Bytecode', 'Reduction')
        native = [entry[1:] for entry in native_entries if entry[0] == 'rounds']
        assert len(native) == len(names)
        members = [[] for _ in names]
        members[names.index('Reduction')].append((t, 2))
        host = names.index('Bytecode')
        members[host].append((nk + 5, kd + 2))
        widths = [O.merged_degrees(batch, own) for batch, own in zip(native, members)]
        # L_link = max_P (m_P + 1) under the mirror one-hot test (no alpha_oh term).
        link_degree = max(ng + 2, nk + 6)
        r = t + layout.p_c.bit_length() - 1
        bs = config.static_rows_exponent(b, m)
        for mode in ('public', 'committed'):
            front = []
            def draw(name, degree):
                g = L.ceil_log2(degree)
                if g:
                    front.append((name, g))
            def rounds(name, degrees):
                for i, degree in enumerate(degrees):
                    draw(f'{name} r{i}', degree)
            draw('F2', 6 + t)
            for name, degrees in zip(names, widths):
                if name == 'Cycles': draw('Link', link_degree)
                if name == 'Read': draw('Output', a)
                rounds(name, degrees)
                if name == 'Read' and mode == 'committed': rounds('Image', [2] * m)
                if name == 'Bytecode':
                    rounds('BinaryRecords', [3] + [db + 2] * ng)
                if name == 'Reduction' and layout.p_c > 1:
                    rounds('Columns', [2] * (8 + layout.p_c.bit_length() - 1))
            native_phases = gkr_phases(min(nk, 18)) * (1 << max(0, nk - 18))
            native_bits = [g for _, g, _ in native_phases if g]
            front_bits = [g for _, g in front]
            for parameter in range(1, 7):
                if mode == 'committed':
                    selected = committed_opening(r, bs, parameter)
                    selection = 'join' if selected['name'] == 'slice join' else 'two_recursions'
                    opening = selected['ph']
                else:
                    selection = 'public'
                    opening = public_opening(r, parameter)
                opening_bits = [g for _, g, _ in opening if g]
                components = [L.expected_hashes(bits) for bits in (front_bits, native_bits, opening_bits)]
                assert all(g <= L.DEFAULT_MAX_BITS and e <= (1 << g) * C.H for _, g, e in opening)
                rows.append(dict(t=t, b=b, a=a, m=m, ng=ng, nk=nk, mode=mode,
                    parameter_set=parameter, opening_selection=selection,
                    committed_sheets=layout.p_c, log_rows=r, static_rows=bs,
                    bytecode_chunks=list(layout.bytecode_widths), ram_chunks=list(layout.ram_widths),
                    binary_pointer_chunks=binary_widths,
                    keccak_host=names[host], link_degree=link_degree,
                    front_sites=[dict(phase=name, bits=g) for name, g in front],
                    native_bits=native_bits, opening_bits=opening_bits,
                    front_expected_hashes=components[0], native_expected_hashes=components[1],
                    opening_expected_hashes=components[2], total_expected_hashes=sum(components)))
    return rows


def case_label(row):
    return f"b{row['b']}-{row['mode']}-p{row['parameter_set']}"


def row_digest(row):
    data = json.dumps(row, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(data).hexdigest()


def check_fixtures(write=False):
    cases = {case_label(row): row_digest(row) for row in mixed_parameter_inventory()}
    if write:
        MIXED_DIGESTS.write_text(json.dumps(cases, indent=2) + '\n')
    else:
        stored_cases = json.loads(MIXED_DIGESTS.read_text())
        changed = [label for label in sorted(cases.keys() | stored_cases.keys())
                   if label not in cases or cases[label] != stored_cases.get(label)]
        if changed:
            raise AssertionError('stale mixed Keccak digests for ' + ', '.join(changed))
    print('24 mixed GF+Keccak site inventories: PASS')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-fixtures', action='store_true')
    parser.add_argument('--check-fixtures', action='store_true')
    args=parser.parse_args()
    check_fixtures(args.write_fixtures)
    assert field_vectors(FIELD_VECTORS)=={'T':2}
    print('Pinned GKR field vectors: two frozen product/inverse/encoding records PASS')
    data = (ROOT / 'crates/binary-jolt-keccak-gkr/tests/data/field-vectors.txt').read_bytes()
    assert hashlib.sha256(data).hexdigest() == VECTOR_DIGEST
    counts = field_vectors(data.decode())
    assert counts == {'T': 256, 'U': 64}
    print('Full frozen GKR field vectors:', counts, 'PASS; SHA256', VECTOR_DIGEST)
    for i, a in enumerate(EMBED):
        assert a.bit_length() <= 24
        for j, b in enumerate(EMBED):
            product = clmul(a,b)
            result = sum(((product & mask).bit_count() & 1) << k for k,mask in enumerate(PROJECT))
            assert result == ((1 << i) if i==j else 0)
    assert conjugate64(0)==0 and conjugate64(1)==1 and conjugate64(2)!=2
    subfield=2^conjugate64(2)
    assert subfield not in (0,1) and conjugate64(subfield)==subfield
    assert mul(1 << 127,1 << 127)==0xc0000000000000000000000000001067
    tail=[mul(1 << (1 << j),inverse(1^(1 << (1 << j)))) for j in range(6)]
    gamma=(1 << 64)-1
    for z in range(64):
        weight=1
        for j in range(6):
            weight=mul(weight,tail[j] if z>>j&1 else 1^tail[j])
        assert mul(weight,gamma)==1 << z
    print('RMFE: all 256 basis products, degree 46; F128 and subfield controls: PASS')
    print('Fixed word-tail identity: all 64 bit weights PASS')
    words = [(0b1100001 << 25) | (f << 12) | 0b0001011 for f in range(len(FLAVOURS))]
    assert words == [0xc200000b,0xc200100b,0xc200200b,0xc200300b]
    assert words[3].to_bytes(4,'little') == bytes.fromhex('0b 30 00 c2')
    assert tuple(96+f for f in range(len(FLAVOURS))) == (96,97,98,99)
    for f,word in enumerate(words):
        assert word & 127 == 11 and word >> 25 == 0b1100001
        assert (word>>12)&7 == f and word & 0x01ff8f80 == 0
    print('encoding:',*[f'{w:08x}' for w in words])
    assert keccak([0]*25)[0]==0xf1258f7940e1dde7
    assert any(keccak([0]*25,12))
    print('Keccak zero-state lane: PASS')
    # Frozen with sha3 0.10.9's Sha3_256 and Keccak256; see spec §10.
    vectors = (
        ('zeros64', bytes(64),
         '070fa1ab6fcc557ed14d42941f1967693048551eb9042a8d0a057afbd75e81e0',
         'ad3228b676f7d3cd4284a5443f17f1962b36e491b30a40b2405849e597ba5fb5'),
        ('00..3f', bytes(range(64)),
         'c8ad478f4e1dd9d47dfc3b985708d92db1f8db48fe9cddd459e63c321f490402',
         '002030bde3d4cf89919649775cd71875c4d0ab1708a380e03fefc3a28aa24831'))
    for label, message, sha3_digest, keccak_digest in vectors:
        assert sha3_digest != keccak_digest
        assert hashlib.sha3_256(message).hexdigest() == sha3_digest
        for f, domain, expected in ((2,0x06,sha3_digest), (3,0x01,keccak_digest)):
            padded=[int.from_bytes(message[8*l:8*l+8],'little') for l in range(8)]+[0]*17
            padded[8]=domain
            padded[16]=0x8000000000000000
            digest=b''.join(x.to_bytes(8,'little') for x in keccak(padded)[:4])
            assert digest.hex() == expected
            print(FLAVOURS[f],label,'PASS',digest.hex())
    port_slots=(((0,range(25)),),((0,range(17)),(1,range(25))),
                ((0,range(4)),(1,range(4,8)),(2,range(4))),
                ((0,range(4)),(1,range(4,8)),(2,range(4))))
    tags=[1+l+32*(port+4*f+16) for f,ports in enumerate(port_slots)
          for port,slots in ports for l in slots]
    assert len(port_slots) == len(FLAVOURS)
    assert len(tags)==len(set(tags)) and all(0<tag<65536 for tag in tags)
    assert max(tags) == 964 and 1+31+32*(3+4*3+16) == 1024
    assert [1+sum(len(slots) for _,slots in ports) for ports in port_slots]==[26,43,13,13]
    print('Lane tags and cycles: PASS 26 43 13 13; leaf core',25+4*43)
    expected = [(55428,57472),(30852,32896),(12420,14464),(8324,10368),(6276,8320)]
    for states, row in zip((25,13,4,2,1),expected):
        logical=32*(64*(states+1)+3*22)+64+len(FLAVOURS)
        allocated=32*(64*(states+1)+128)+128
        assert (logical,allocated)==row
        print('plan calibration states',states,'logical',logical,'allocated',allocated)
    assert FLAG_PAIRS == ((0,1),(0,2),(0,3),(1,2),(1,3),(2,3))
    for t in (20,22,31):
        d,widths,indicators,segments=shapes(t,9)
        logical=32*(256+3*indicators)+64+len(FLAVOURS)
        allocated=sum(1 << (s-9) for s in segments)
        assert (logical,allocated)=={20:(20548,20608),22:(19012,19072),31:(23620,23680)}[t]
        print('current allocation t',t,'widths',widths,'indicator_bits',indicators,
              'logical',logical,'allocated/call',allocated,'floor_bits',allocated*512)
        draws=4+len(FLAG_PAIRS)+6*d+GLUE_RELATIONS
        assert draws == {20:40,22:46,31:58}[t], (t, draws)
        print('record t',t,'flags',len(FLAVOURS),'flag_pairs',len(FLAG_PAIRS),
              'glue_relations',GLUE_RELATIONS,'draws',draws)
    assert sum(1 << (s-9) for s in shapes(22,9)[3])==19072
    for n in (9,14,18,24):
        k=min(n,18)
        batches=1 << (n-k)
        raw=F(batches*(38*k+918),Q-(1 << 64))
        gp=gkr_phases(k)*batches
        assert all(e/(1 << g)<=C.H for _,g,e in gp)
        attempts=sum(1 << g for _,g,_ in gp if g)
        nonce=sum((L.expected_nonce_bytes(g) for _,g,_ in gp if g),F(0))
        print('GKR n',n,'raw_coefficient',float(raw*Q),'raw_bits',format(float(C.nlog2(raw)),'.6f'),
              'batches',batches,'elements',batches*(proof_len(k)+54),'protected_sites',sum(g>0 for _,g,_ in gp),
              'grind_attempts',attempts,'expected_nonce_bytes',format(float(nonce),'.6f'))
        print('subfield completeness bound',n,format(batches*12/2.0**256,'.6e'))
    for depth,expected in ((6,769),(12,1383)):
        segment_bits=((24//depth)-1).bit_length()
        slot_bits=(25*(24//depth)-1).bit_length()
        native=depth*(2*14+2*segment_bits+75)+1+(2*slot_bits+1)+(2*(4+slot_bits)+64)+25
        assert native==expected
        assert proof_len(14,depth)+25==expected
        print('G1 depth',depth,'elements',native)
    for n in (9,14,18):
        print('GKR proof_len',n,[(d,proof_len(n,d)) for d in (6,12,24)])
    for t,n in ((22,14),(22,18),(31,24)):
        for mode in ('committed','public'):
            reference(t,n,mode)
    print('PASS: Keccak arithmetic, current binary-family inventory, and exact native floors')


if __name__ == '__main__':
    main()
