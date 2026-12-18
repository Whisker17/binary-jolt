#!/usr/bin/env python3
"""Check the algebra, the reference planner and the pinned table values of the BitZ integer argument.

This is a reproducible check, not a prover or cryptographic security proof. Run from any
directory with Python 3.10+; no third-party packages. It never reads documentation: the
planner, `binary_jolt_bitz_table_pins.json` and the Rust-exported M catalog are its inputs.
"""
from __future__ import annotations

import importlib.util
from fractions import Fraction
from functools import reduce
from itertools import product
import json
import math
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]
TABLE_PINS = ROOT / 'scripts/binary_jolt_bitz_table_pins.json'
# The 256-bit moduli of the bigint classes: secp256k1 p and n, then P-256 p and n.
BIGINT_MODULI = (
    2**256 - 2**32 - 977,
    0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141,
    2**256 - 2**224 + 2**192 + 2**96 - 1,
    0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551,
)


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def signed(value: int, width: int) -> int:
    return value - ((value >> (width - 1)) << width)


def isa_division(a_word: int, b_word: int, width: int, is_signed: bool):
    modulus = 1 << width
    if b_word == 0:
        return modulus - 1, a_word
    a, b = (signed(a_word, width), signed(b_word, width)) if is_signed else (a_word, b_word)
    quotient = abs(a) // abs(b)
    if (a < 0) != (b < 0):
        quotient = -quotient
    remainder = a - b * quotient
    return quotient % modulus, remainder % modulus


def compare_lane(left, right, position, different, target, width):
    diff = left ^ right
    below = diff & ((1 << position)-1)
    return (different * (below ^ (1 << position)) == diff
            and different * ((right >> position)&1) == target)


def compare_target(left, right, target, width):
    diff = left ^ right
    return compare_lane(left, right, diff.bit_length()-1 if diff else 0,
                        int(bool(diff)), target, width)


def m_rows(kind, a_word, b_word, output, advice, width, zero=0, overflow=0, split=0):
    """The uniform product core, rank-one guards, and native condition."""
    m, h = 1 << width, 1 << (width-1)
    sa, sb, so = (x >> (width-1) for x in (a_word,b_word,output))
    a, b, out_signed = (signed(x,width) for x in (a_word,b_word,output))
    native, guards = True, []
    if kind == 'mul':
        core = (a_word,b_word,output+m*advice)
    elif kind == 'mulhu':
        core = (a_word,b_word,advice+m*output)
    elif kind == 'mulh':
        core = (a,b,advice+m*out_signed)
    elif kind == 'mulhsu':
        core = (a,b_word,advice+m*out_signed)
    elif kind in ('divu','remu'):
        q,r = (output,advice) if kind == 'divu' else (advice,output)
        core = (b_word,q,a_word-r)
        guards = [(zero,q-(m-1),0)]
        native = compare_target(r,b_word,1-zero,width)
    elif kind == 'div':
        complement = advice ^ ((m-1)*sa)
        core = (b,out_signed,a-complement+(m-1)*sa+m*overflow)
        guards = [(zero,b_word,0),(zero,output-(m-1),0),(overflow,b+1,0)]
        v = b_word ^ ((m-1)*sb)
        different = int(advice != v)
        target = (1-zero)*(1-sb*(1-different))
        native = compare_target(advice,v,target,width)
    elif kind == 'rem':
        # The toy native position range is [0,2w), as REMW's k is in [0,64).
        check(0 <= split < 2*width, 'signed REM split domain')
        u = (a_word ^ ((m-1)*sa))+sa
        v = (b_word ^ ((m-1)*sb))+sb
        t = (output ^ ((m-1)*so))+so
        # The decoder sums only k<w; an out-of-range position decodes to Q=G=0.
        q, gap = (advice >> split, advice & ((1 << split)-1)) if split < width else (0,0)
        core = (v,q,u-t)
        guards = [(1-zero,v-t-1,gap),(zero,v,0),(so-sa,t,0)]
    else:
        raise AssertionError(kind)
    return core, guards, native


def accepted_m(kind, a, b, output, advice, width, zero=0, overflow=0, split=0):
    core, guards, native = m_rows(kind,a,b,output,advice,width,zero,overflow,split)
    return native and all(x*y == c for x,y,c in [core]+guards)


def packed_remainder_advice(a_word,b_word,width):
    a,b = abs(signed(a_word,width)),abs(signed(b_word,width))
    if not b:
        return 0,0,1
    q,t = divmod(a,b)
    gap = b-t-1
    split = gap.bit_length()
    word = gap+(q << split)
    check(split < width and word < 1 << width, 'signed REM advice exceeds width')
    return word,split,0


def check_m_equations():
    counts = dict(compare=0,multiply=0,signed_div=0)
    for width in (2,3,4):
        m, h = 1 << width, 1 << (width-1)
        for a,b,p,k,l in product(range(m),range(m),range(width),(0,1),(0,1)):
            diff=a^b
            expected=(k == int(bool(diff)) and (not k or p == diff.bit_length()-1)
                      and l == int(a < b))
            check(compare_lane(a,b,p,k,l,width) == expected, 'native comparison certificate')
            counts['compare'] += 1
        for a,b in product(range(m),repeat=2):
            uq,ur=isa_division(a,b,width,False)
            sq,sr=isa_division(a,b,width,True)
            products = {'mul':a*b, 'mulhu':a*b,
                        'mulh':signed(a,width)*signed(b,width),
                        'mulhsu':signed(a,width)*b}
            for output,advice in product(range(m),repeat=2):
                for kind,value in products.items():
                    encoded=value % (m*m)
                    pair=(encoded % m, encoded//m) if kind == 'mul' else (encoded//m,encoded % m)
                    check(accepted_m(kind,a,b,output,advice,width) == ((output,advice) == pair),
                          f'multiply relation: {(width,kind,a,b,output,advice)}')
                    counts['multiply'] += 1
                for zero in (0,1):
                    for overflow in (0,1):
                        expected=(output == sq and advice == abs(signed(sr,width))
                                  and zero == int(b == 0) and overflow == int(a == h and b == m-1))
                        check(accepted_m('div',a,b,output,advice,width,zero,overflow) == expected,
                              f'signed DIV relation: {(width,a,b,output,advice,zero,overflow)}')
                        counts['signed_div'] += 1
    # Boundary and seeded full-width inputs exercise all five word aliases too.
    rng=random.Random(20261116)
    for width in (32,64):
        m,h=1 << width,1 << (width-1)
        corners=(0,1,h-1,h,m-2,m-1)
        inputs=list(product(corners,repeat=2))+[(rng.randrange(m),rng.randrange(m)) for _ in range(256)]
        for a,b in inputs:
            uq,ur=isa_division(a,b,width,False)
            sq,sr=isa_division(a,b,width,True)
            word,split,zero=packed_remainder_advice(a,b,width)
            witnesses=[('divu',uq,ur,int(b==0),0,0),('remu',ur,uq,int(b==0),0,0),
                       ('div',sq,abs(signed(sr,width)),int(b==0),int(a==h and b==m-1),0),
                       ('rem',sr,word,zero,0,split)]
            for kind,out,adv,z,o,k in witnesses:
                check(accepted_m(kind,a,b,out,adv,width,z,o,k), 'full-width division witness')
                check(not accepted_m(kind,a,b,out^1,adv,width,z,o,k), 'changed output accepted')
                if width == 32:
                    extended=signed(out,32) % (1 << 64)
                    check(extended == out+((1 << 64)-(1 << 32))*(out >> 31), 'word sign extension')
            for kind in ('mul','mulhu','mulh','mulhsu'):
                value=(signed(a,width) if kind in ('mulh','mulhsu') else a)*(
                    signed(b,width) if kind == 'mulh' else b)
                value %= m*m
                out,adv=(value % m,value//m) if kind == 'mul' else (value//m,value % m)
                check(accepted_m(kind,a,b,out,adv,width), 'full-width multiply witness')
        if width == 32:
            for _ in range(64):
                a64,b64=rng.getrandbits(64),rng.getrandbits(64)
                a,b=a64&(m-1),b64&(m-1)
                low=(a*b)&(m-1); high=(a*b)>>32
                check(accepted_m('mul',a,b,low,high,width), 'MULW truncation')
                check(signed(low,32) % (1 << 64) == low+((1 << 64)-m)*(low >> 31), 'MULW output')
    return counts


def check_unsigned_division_exhaustive():
    """Enumerate every DIVU/REMU assignment (A,B,O,W,z,K,k) at widths 1..4.

    The comparison certificate is not computed from the honest keys: every flag
    K and every position k in a double-width native range (modelling word keys
    zero-extended into the 64-bit position) is tried against the target 1-z.
    """
    cases = 0
    for width in range(1,5):
        m = 1 << width
        for a,b in product(range(m),repeat=2):
            uq,ur = isa_division(a,b,width,False)
            for kind,pair in (('divu',(uq,ur)),('remu',(ur,uq))):
                honest = 0
                for output,advice,zero in product(range(m),range(m),(0,1)):
                    core,guards,_ = m_rows(kind,a,b,output,advice,width,zero)
                    rows = all(x*y == c for x,y,c in [core]+guards)
                    remainder = advice if kind == 'divu' else output
                    for different,position in product((0,1),range(2*width)):
                        cases += 1
                        if rows and compare_lane(remainder,b,position,different,1-zero,width):
                            check((output,advice) == pair and zero == int(b == 0),
                                  f'unsigned division admitted {(width,kind,a,b,output,advice,zero)}')
                            honest += 1
                check(honest > 0, f'honest unsigned witness rejected: {(width,kind,a,b)}')
    return cases


def check_signed_remainder_exhaustive():
    """Enumerate every signed-REM assignment (A,B,O,W,z,k) at widths 1..4.

    Positions cover the full toy native range [0,2w), including k>=w, which
    decodes to Q=G=0. Any accepted assignment must output the ISA remainder,
    and the honest packed witness must be accepted.
    """
    cases = 0
    for width in range(1,5):
        m = 1 << width
        for a,b in product(range(m),repeat=2):
            _,remainder = isa_division(a,b,width,True)
            word,split,zero = packed_remainder_advice(a,b,width)
            check(accepted_m('rem',a,b,remainder,word,width,zero,split=split),
                  f'honest packed REM rejected: {(width,a,b)}')
            for output,advice,zero,split in product(range(m),range(m),(0,1),range(2*width)):
                cases += 1
                if accepted_m('rem',a,b,output,advice,width,zero,split=split):
                    check(output == remainder,
                          f'signed REM admitted {(width,a,b,output,advice,zero,split)}')
    return cases


def gf_mul(a, b):
    value = 0
    while b:
        if b & 1:
            value ^= a
        b >>= 1
        a <<= 1
        if a & 256:
            a ^= 0x11B
    return value


def gf_sum(values):
    return reduce(int.__xor__, values, 0)


def eq(point, index):
    value = 1
    for k, r in enumerate(point):
        value = gf_mul(value, r if index >> k & 1 else 1 ^ r)
    return value


def mle(values, point):
    return gf_sum(gf_mul(eq(point,i),v) for i,v in enumerate(values))


def check_virtual_bridge():
    rng = random.Random(20261115)
    # Four records, four cycles, four bit positions. Includes a duplicate pointer.
    pointers = [0,2,2,3]
    source = [[rng.randrange(2) for _ in range(4)] for _ in range(4)]
    weights = [[rng.randrange(256) for _ in range(4)] for _ in range(4)]
    pushed = [[gf_sum(weights[i][b] for i in range(4) if pointers[i] == t)
               for b in range(4)] for t in range(4)]
    direct = gf_sum(gf_mul(weights[i][b], source[pointers[i]][b])
                    for i,b in product(range(4),repeat=2))
    scattered = gf_sum(gf_mul(pushed[t][b],source[t][b])
                       for t,b in product(range(4),repeat=2))
    check(direct == scattered, "virtual gather/scatter identity")
    rb, rt = [37,91], [19,203]
    at_cycle = [mle(row, rb) for row in pushed]
    endpoint = mle(at_cycle, rt)
    record_sum = gf_sum(gf_mul(mle(weights[i],rb),eq(rt,pointers[i])) for i in range(4))
    check(endpoint == record_sum, "non-Boolean pointer reduction")
    # Independently interpolate each quadratic prefix round from three values.
    # Its Boolean sum starts at the original gather claim, and its last value
    # must equal the cycle continuation with the fixed non-Boolean bit point.
    claim, prefix = direct, []
    inverse_six = reduce(gf_mul, [6]*254, 1)
    for coordinate, challenge in enumerate(rb):
        def round_value(x):
            return gf_sum(
                gf_mul(mle(pushed[t], prefix+[x]+list(tail)),
                       mle(source[t], prefix+[x]+list(tail)))
                for t in range(4)
                for tail in product((0,1), repeat=len(rb)-coordinate-1)
            )
        p0, at_one, at_two = (round_value(x) for x in (0,1,2))
        check(p0 ^ at_one == claim, "prefix round input sum")
        linear_plus_quadratic = p0 ^ at_one
        p2 = gf_mul(at_two ^ p0 ^ gf_mul(linear_plus_quadratic,2), inverse_six)
        p1 = linear_plus_quadratic ^ p2
        claim = p0 ^ gf_mul(p1,challenge) ^ gf_mul(p2,gf_mul(challenge,challenge))
        check(claim == round_value(challenge), "prefix round degree-two interpolation")
        prefix.append(challenge)
    cycle_claim = gf_sum(gf_mul(mle(pushed[t],rb),mle(source[t],rb)) for t in range(4))
    check(claim == cycle_claim, "prefix continuation target")
    # Equality weights may not be moved inside products of unrelated MLEs.
    check(mle([0,0], [37]) != gf_mul(mle([0,1],[37]),mle([1,0],[37])),
          "non-Boolean product counterexample")


def tensor(factors, i, q):
    return math.prod(pair[(i >> k) & 1] for k,pair in enumerate(factors)) % q


def check_m_views():
    rng=random.Random(20261117)
    for _ in range(64):
        width=4
        words=[rng.randrange(1 << width) for _ in range(4)]
        # Native positions [0,2w) as for REMW; k>=w must decode to Q=G=0.
        splits=[rng.randrange(2*width) for _ in range(4)]
        q_weights=[[rng.randrange(256) for _ in range(width)] for _ in words]
        g_weights=[[rng.randrange(256) for _ in range(width)] for _ in words]
        lhs=0
        for i,(word,k) in enumerate(zip(words,splits)):
            q,g=(word>>k, word&((1 << k)-1)) if k < width else (0,0)
            lhs ^= gf_sum(q_weights[i][b] for b in range(width) if q>>b&1)
            lhs ^= gf_sum(g_weights[i][b] for b in range(width) if g>>b&1)
        rhs=0
        for i,t,k in product(range(4),range(width),range(2*width)):
            lo=int((splits[i]&1)==(k&1))
            hi=int((splits[i]>>1)==(k>>1))
            if k >= width:
                continue
            coefficient=q_weights[i][t-k] if t>=k else g_weights[i][t]
            rhs ^= gf_mul(coefficient,lo*hi*((words[i]>>t)&1))
        check(lhs == rhs, 'packed advice shift/mask tensor')
        signs=[rng.randrange(2) for _ in words]
        for i,word in enumerate(words):
            weights=q_weights[i]
            transformed=word^(((1 << width)-1)*signs[i])
            direct=gf_sum(weights[b] for b in range(width) if transformed>>b&1)
            raw=gf_sum(weights[b] for b in range(width) if word>>b&1)
            check(direct == raw ^ gf_mul(signs[i],gf_sum(weights)), 'complement endpoint')
            sign=word>>(width-1)
            tagged=word^(((1 << (width-1))-1)*sign)
            magnitude=(tagged&((1 << (width-1))-1))+(tagged>>(width-1))
            check(magnitude == abs(signed(word,width)), 'tagged magnitude view')
            k=splits[i]
            gap=word&((1 << k)-1) if k < width else 0
            zero=signs[i]
            tagged_gap=gap+(zero << (width-1))
            check(tagged_gap&((1 << (width-1))-1) == gap, 'tagged gap value')
            check(tagged_gap>>(width-1) == zero, 'tagged gap flag')


def check_sparse_m():
    rng = random.Random(20261118)
    for _ in range(64):
        width, count = 4, 4
        left = [[rng.randrange(2) for _ in range(width)] for _ in range(count)]
        right = [[rng.randrange(2) for _ in range(width)] for _ in range(count)]
        positions = [rng.randrange(width) for _ in range(count)]
        flags = [[rng.randrange(2) for _ in range(3)] for _ in range(count)]
        tau, rho = [rng.randrange(256) for _ in range(2)], [rng.randrange(256) for _ in range(2)]
        alpha, beta = rng.randrange(256), rng.randrange(256)
        direct, expanded = 0, 0
        for i in range(count):
            different, zero, sign = flags[i]
            target = (1 ^ zero) * (1 ^ (sign * (1 ^ different)))
            body = gf_sum(gf_mul(eq(rho,b),
                          different * (int(b < positions[i])*(left[i][b]^right[i][b])
                                       ^ int(b == positions[i])) ^ left[i][b] ^ right[i][b])
                          for b in range(width))
            direct ^= gf_mul(eq(tau,i), gf_mul(alpha,body)
                             ^ gf_mul(beta,different*right[i][positions[i]] ^ target))
            for b,k in product(range(width),repeat=2):
                p = int(k == positions[i])
                d = left[i][b] ^ right[i][b]
                body = gf_mul(alpha,gf_mul(eq(rho,b),p*(different*(int(b<k)*d ^ int(b==k)) ^ d)))
                output = gf_mul(beta,int(b==0)*(p*different*right[i][k] ^ int(k==0)*target))
                expanded ^= gf_mul(eq(tau,i),body ^ output)
        check(direct == expanded, 'sparse comparator Boolean identity')
        # The record-first contraction also holds at a non-Boolean record point.
        ri = [rng.randrange(256) for _ in range(2)]
        d = [mle([left[i][b]^right[i][b] for i in range(count)],ri) for b in range(width)]
        r = [mle([right[i][b] for i in range(count)],ri) for b in range(width)]
        lo = [mle([int(positions[i]%2 == k) for i in range(count)],ri) for k in range(2)]
        hi = [mle([int(positions[i]//2 == k) for i in range(count)],ri) for k in range(2)]
        different,zero,sign = [mle([flags[i][j] for i in range(count)],ri) for j in range(3)]
        target = gf_mul(1^zero,1^gf_mul(sign,1^different))
        expanded = 0
        for b,k in product(range(width),repeat=2):
            p = gf_mul(lo[k%2],hi[k//2])
            body = gf_mul(alpha,gf_mul(eq(rho,b),gf_mul(p,
                   gf_mul(different,int(b<k)*d[b] ^ int(b==k)) ^ d[b])))
            output = gf_mul(beta,int(b==0)*(gf_mul(p,gf_mul(different,r[k])) ^ int(k==0)*target))
            expanded ^= body ^ output
        a = [gf_mul(alpha,gf_mul(eq(rho,b),d[b])) for b in range(width)]
        v = [gf_sum(a[:k]) ^ gf_mul(alpha,eq(rho,k)) ^ gf_mul(beta,r[k]) for k in range(width)]
        contraction = gf_mul(different,gf_sum(gf_mul(hi[h],gf_sum(gf_mul(lo[l],v[l+2*h])
                                for l in range(2))) for h in range(2))) ^ gf_sum(a) ^ gf_mul(beta,target)
        check(expanded == contraction, 'sparse comparator non-Boolean contraction')
    # The decoder reads Wbar = live*W (6.6): its Boolean sum needs no live factor because
    # dead records have the dummy W=0 and k=0, and Wbar's terminal claim is a linear claim
    # on the raw advice whose prefix mask splits into one aligned window per set bit of k_c.
    records, width = 8, 4
    for live in range(records+1):
        raw = [[rng.randrange(2) for _ in range(width)] for _ in range(records)]
        wbar = [[raw[i][t]*int(i < live) for t in range(width)] for i in range(records)]
        positions = [rng.randrange(width) if i < live else 0 for i in range(records)]
        table = [[[rng.randrange(256) for _ in range(width)] for _ in range(width)] for _ in range(records)]
        masked = gf_sum(gf_mul(table[i][t][k], int(i < live)*raw[i][t]*int(k == positions[i]))
                        for i in range(records) for t in range(width) for k in range(width))
        unmasked = gf_sum(gf_mul(table[i][t][k], wbar[i][t]*int(k == positions[i]))
                          for i in range(records) for t in range(width) for k in range(width))
        check(masked == unmasked, 'decoder live factor on zero-extended advice')
        s, r = [rng.randrange(256) for _ in range(2)], [rng.randrange(256) for _ in range(3)]
        terminal = mle([wbar[i][t] for i in range(records) for t in range(width)], s+r)
        windows, offset = 0, 0
        for j in reversed(range(4)):
            if live >> j & 1:
                scale = eq(r[j:], offset >> j)
                read = gf_sum(gf_mul(eq(r[:j], i), gf_mul(eq(s, t), raw[offset+i][t]))
                              for i in range(1 << j) for t in range(width))
                windows ^= gf_mul(scale, read)
                offset += 1 << j
        check(terminal == windows, 'decoder prefix-masked advice claim as aligned windows')
    # Toy word outputs: low two bits must sign-extend to four bits.
    for word in range(16):
        residual = [((word>>b)&1)^((word>>min(b,1))&1) for b in range(4)]
        check((not any(residual)) == (word == signed(word&3,2)%16), 'linear word extension')
        weights = [23,71,109,201]
        mapped = gf_sum(gf_mul(weights[b],residual[b]) for b in range(4))
        coefficients = [0,gf_sum(weights[2:]),weights[2],weights[3]]
        check(mapped == gf_sum(coefficients[b] for b in range(4) if word>>b&1),
              'linear word-extension source map')


def check_m_hosting():
    for ell in range(25,33):
        host = [5]*((ell-10)+(ell-8))
        for m in range(ell-5):
            comparison = [3]*6+[2]*6+[5]*m
            check(len(comparison) <= len(host), 'early BitZ comparison host capacity')
            check(all(d <= host[j] for j,d in enumerate(comparison)), 'host degree increase')
            decoder = [2]*12+[4]*m
            decoder_host = [5]*((ell-13)+(ell-11)+(ell-9))
            check((1 << (ell-10)) > 128, 'next recursive left forest exists')
            check(len(decoder) <= len(decoder_host), 'next-level decoder host capacity')
            check(all(d <= decoder_host[j] for j,d in enumerate(decoder)), 'decoder host degree')
    rng = random.Random(20261119)
    def polynomial(dimensions, factors):
        tables = [[rng.randrange(256) for _ in range(1 << dimensions)] for _ in range(factors)]
        return lambda point: reduce(gf_mul,(mle(table,point) for table in tables),1)
    def remaining(poly, dimensions, prefix):
        return gf_sum(poly(prefix+list(tail)) for tail in product((0,1),repeat=dimensions-len(prefix)))
    for _ in range(32):
        # G1 ends while C continues; C then ends inside G2. No continuation wire.
        g1,g2,comp = polynomial(2,5),polynomial(3,5),polynomial(4,5)
        a1,a2,b = (rng.randrange(1,256) for _ in range(3))
        pc,pg = [],[]
        claim = gf_mul(a1,remaining(g1,2,[])) ^ gf_mul(b,remaining(comp,4,[]))
        for _ in range(2):
            def round_value(x):
                return gf_mul(a1,remaining(g1,2,pg+[x])) ^ gf_mul(b,remaining(comp,4,pc+[x]))
            check(round_value(0)^round_value(1) == claim, 'first hosted input sum')
            x = rng.randrange(256)
            claim = round_value(x)
            pg.append(x); pc.append(x)
        carry = claim ^ gf_mul(a1,g1(pg))
        check(carry == gf_mul(b,remaining(comp,4,pc)), 'derived comparison continuation')
        claim = gf_mul(a2,remaining(g2,3,[])) ^ carry
        pg = []
        for _ in range(2):
            def round_value(x):
                return gf_mul(a2,remaining(g2,3,pg+[x])) ^ gf_mul(b,remaining(comp,4,pc+[x]))
            check(round_value(0)^round_value(1) == claim, 'resumed hosted input sum')
            x = rng.randrange(256)
            claim = round_value(x)
            pg.append(x); pc.append(x)
        carry = claim ^ gf_mul(b,comp(pc))
        check(carry == gf_mul(a2,remaining(g2,3,pg)), 'derived weighted GKR continuation')
        check(gf_mul(a2,g2(pg+[0]))^gf_mul(a2,g2(pg+[1])) == carry, 'remaining GKR round')
        x = rng.randrange(256)
        check(gf_mul(a2,g2(pg+[x])) == gf_mul(a2,remaining(g2,3,pg+[x])), 'host final endpoint')


def pointer_bits(log_t, chunks):
    low, high = divmod(log_t, chunks)
    return (chunks-high)*((1 << low)-1)+high*((1 << (low+1))-1)


def pointer_profile(log_t, advice=64, record_bits=128):
    """Rule P7: least d <= min(12, log T) with advice + P <= record_bits, else 12."""
    for chunks in range(1, min(12, log_t)+1):
        if advice+pointer_bits(log_t, chunks) <= record_bits:
            return chunks, pointer_bits(log_t, chunks)
    return 12, pointer_bits(log_t, 12)


def check_m_defects():
    for width in (2,3,4,32,64):
        m,h=1 << width,1 << (width-1)
        # Interval bounds use only word ranges and the defining bit views.
        intervals=[
            (0,(m-1)**2,0,m*m-1),
            (-h*(h-1),h*h,-m*h,m*h-1),
            (-h*(m-1),(h-1)*(m-1),-m*h,m*h-1),
            (0,(m-1)**2,-(m-1),m-1),
            (-h*(h-1),h*h,-(m-1),2*m-2),
            (0,h*(m-1),-h,h),
        ]
        for prod_lo,prod_hi,rhs_lo,rhs_hi in intervals:
            check(max(abs(prod_lo-rhs_hi),abs(prod_hi-rhs_lo)) < m*m,
                  'main M residual exceeds defect bound')
        check(m < m*m, 'guard residual bound')


def check_recursive_parity():
    powers = [1]
    for _ in range(255):
        powers.append(gf_mul(powers[-1],3))
    check(len(set(powers[:255])) == 255 and powers[255] == 1, "toy generator order")
    for s,t in product(range(256),repeat=2):
        check(((s-t) % 255 == 0 and (s-t) % 2 == 0) == (s == t),
              "parity did not remove a group-order alias")
    rng, links = random.Random(20261116), 0
    for _ in range(32):
        q, rows = 13, 16
        bits = [rng.randrange(2) for _ in range(256)]
        factors = [(rng.randrange(q),rng.randrange(q)) for _ in range(8)]
        target = sum(v*tensor(factors,i,q) for i,v in enumerate(bits)) % q
        while True:
            a = [tensor(factors[:4],i,q) for i in range(rows)]
            c_factors = factors[4:]
            partials = [sum(a[i]*bits[i+rows*j] for i in range(rows))
                        for j in range(len(bits)//rows)]
            check(sum(t*tensor(c_factors,j,q) for j,t in enumerate(partials)) % q == target,
                  "recursive Fq claim")
            for j,t in enumerate(partials):
                check(t < 256, "partial width")
                lhs = reduce(gf_mul, (powers[a[i]] if bits[i+rows*j] else 1 for i in range(rows)),1)
                check(lhs == powers[t], "exponent linkage")
                check(sum((a[i]&1)*bits[i+rows*j] for i in range(rows)) % 2 == (t&1), "parity linkage")
                links += 1
            if len(partials) <= 2:
                break
            bits = [(t >> k)&1 for t in partials for k in range(8)]
            factors = [(1,pow(2,1 << k,q)) for k in range(3)]+c_factors
    return links


def tree_elements(n,r,compressed=False):
    layers, per = r//2, 4 if compressed else 5
    return (per*sum(n-2*l for l in range(1,layers+1))+4*layers
            + (((2 if compressed else 3)*(n-r)+2) if r%2 else 0))


def gf_eval(coefficients, x):
    """Horner evaluation over the toy field GF(2^8)."""
    return reduce(lambda acc, c: gf_mul(acc, x) ^ c, reversed(coefficients), 0)


def check_compressed_rounds():
    """Normalized cofactors reconstruct and continue from h's value."""
    rng, cases = random.Random(20261120), 0
    for degree in (2,3,5):
        for r_j in [0,1]+[rng.randrange(2,256) for _ in range(30)]:
            h = [rng.randrange(256) for _ in range(degree)]       # deg h = d-1
            claim = gf_mul(1 ^ r_j, gf_eval(h, 0)) ^ gf_mul(r_j, gf_eval(h, 1))
            sent = h[1:]
            check(len(sent) == degree-1, 'compressed round sends d-1 values')
            derived = [claim ^ gf_mul(r_j, gf_sum(sent))]+sent
            check(derived == h, 'compressed round reconstruction')
            x = rng.randrange(256)
            eq_x = gf_mul(1 ^ r_j, 1 ^ x) ^ gf_mul(r_j, x)
            check(eq_x == 1 ^ r_j ^ x, 'eq is 1+r+x in characteristic two')
            check(gf_eval(derived, x) == gf_eval(h, x), 'normalized cofactor evaluation')
            cases += 1
    return cases


def tightened_bigint_quotients():
    """Inverse-division quotients fit 256 bits; residuals stay below 2^512."""
    word = (1 << 256)-1
    for p in BIGINT_MODULI:
        check((p-1)*word//p+1 < 1 << 256 and ((p-1)*word-1+p)//p < 1 << 256, 'Q0 width')
        check((p-1)*word//p < 1 << 256, 'Q1 width')
        q_max = (1 << 256)-1
        check(max(word*word-1+p, q_max*p-(p-1)) < 1 << 512, 'inverse residual bound')
        check(max(word*word, q_max*p+word) < 1 << 512, 'product residual bound')
    return len(BIGINT_MODULI)


def schedule(n,r,compressed=False):
    aux, elements, levels = 0,0,0
    while True:
        levels += 1
        columns = 1 << (n-r)
        elements += tree_elements(n,r,compressed)
        if columns <= 128:
            break
        nxt = n-r+7
        aux += 1 << nxt
        elements += tree_elements(nxt,7,compressed)+1
        n = nxt
    capacity = 1 << (aux-1).bit_length() if aux else 0
    return levels,aux,capacity,16*(elements+columns)


def check_tables():
    planner = load_planner()
    for log_t in range(25, planner.LOG_T_MAX + 1):
        chunks,bits=pointer_profile(log_t)
        check(chunks+2 <= 14, 'pointer RecordCheck degree exceeds the native cap')
    check(129 << 24 <= 1 << 32 < 129 << 25, 'largest comparison class at N<=2^32')
    check(16*(5*24+30) == 2_400, 'standalone comparison bound at m=24')
    check(schedule(25,10)[3] == 38_752, 'small GKR message budget')
    check(schedule(32,10)[3] == 76_208, 'large GKR message budget')
    check(schedule(25,10,True)[3] == 31_376, 'small compressed budget')
    check(schedule(32,10,True)[3] == 61_488, 'large compressed budget')
    check(schedule(32,10)[2]//8 == 128*2**20, 'aggregate PCS capacity')
    for rate_log,expected_mib in [(2,512),(3,1024),(4,2048)]:
        symbol_bytes = schedule(32,10)[2]//8 * (1 << rate_log)
        check(symbol_bytes == expected_mib*2**20, 'rate expansion budget')
    return [(1 << r, schedule(32,r)) for r in (9,10,11,12)]


def load_planner(filename='binary_jolt_bitz_planner.py'):
    spec = importlib.util.spec_from_file_location('bitz_planner', ROOT / 'scripts' / filename)
    planner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(planner)
    return planner


def check_planner():
    planner = load_planner()
    table_owner = load_planner('binary_jolt_bitz_tables.py')
    pins = json.loads(TABLE_PINS.read_text())
    check(pins['class_maximum'] == planner.BITZ_PRIME_MAX_BITS
          and pins['work_cap'] == planner.W_BITZ, 'table pin policy')
    for log_t in range(1, planner.LOG_T_MAX + 1):
        check(planner.pointer_chunks(log_t,64) == pointer_profile(log_t)[0], 'P7 owner disagrees')
    check(planner.layout({'DIVU':1,'DIV':4,'secp256k1_mul':1}) == (4096,[2048,1024,512,8],{'DIV'}),
          'P1 minimizes rectangles (greedy gives five)')
    for r in range(1,13):
        check(planner.check_proth(*planner.fixed_prime(r)), f'Proth certificate for r={r}')
        check(planner.fixed_prime(r)[1] < 1 << (128-r), 'fixed prime bound')
    for q in (planner.fixed_prime(10)[1], (1 << 116)+1, (3 << 115)+1, (1 << 118)-1):
        for c in (1,2,3,25):
            g = planner.exact_q_grind(c,q)
            check((q << g) >= c << 128 and (g == 0 or (q << (g-1)) < c << 128), 'P4 least grind')
            check(g <= max(0,math.ceil(128+math.log2(c)-(q.bit_length()-1))), 'P4 never grinds more')
    rows = 0
    for mix in ('mul','bigint'):
        for n in range(10,33):
            selected = planner.mix_plan(mix,n)
            levels = selected['levels']
            table_owner.check_prime_class(selected, planner.mix_input(mix,n)[1],
                                          planner.mix_input(mix,n)[2], n)
            check(all(r >= 8 for _,r,t in levels if not t) and levels[-1][2], 'P5 level shape')
            check(planner.multi_root_never_wins(levels,1 << 30), f'multi-root wins at {mix} {n}')
            rows += 1
    check_sampler(planner)
    check_w_plans(planner)
    check_m_catalog(planner)
    aux_rows = check_aux(planner)
    diagnostic = planner.default_budget()
    check(diagnostic == pins['three_percent_diagnostic']
          and diagnostic <= 1 << 18 and diagnostic % 8192 == 0, 'W_BITZ default rule')
    least, mix, n = planner.least_budget()
    check([least,mix,n] == pins['least_budget'] and least <= planner.W_BITZ,
          'least admissible budget and the row that sets it')
    actual_arity = []
    for n in (18,22,26,30,32):
        delta, r4, r2, work, over = planner.isolated_arity_experiment(n)
        check(delta >= 0 and r2 >= r4, f'arity byte and round counts at n={n}')
        actual_arity.append([n,delta,r4,r2,work,over])
    check(actual_arity == pins['arity'], 'arity byte and round pins')
    check(table_owner.pins() == pins,
          'stale BitZ table pins: run python3 -I scripts/binary_jolt_bitz_tables.py --write')
    return rows, aux_rows


def check_w_plans(planner):
    """The W(r) plans, the constant-form counts and the two worked counts."""
    check(list(planner.W_PLANS) == list(planner.M_CATALOG), 'W(r) plans for every M class')
    for c, parts in planner.W_PLANS.items():
        b = planner.M_CATALOG[c][1]
        check(set(parts) == {'w'} | {j for j in range(b.bit_length()) if b >> j & 1}, f'{c} W(r) parts')
    check(set(planner.CONSTANT_FORMS.values()) <= {0, 1, 2}, 'nu_c values')
    mixed = {'MUL': 8, 'MULHU': 16, 'DIV': 4, 'REMU': 8, 'MULW': 1, 'DIVW': 2}
    n, _, split = planner.layout({'MUL': 5, 'MULHU': 9, 'DIV': 3, 'REMU': 7, 'MULW': 1, 'DIVW': 2})
    n, m = n.bit_length()-1, planner.next2(sum(mixed.values())).bit_length()-1
    rem = planner.fq_mults({'REM': 1}, planner.layout({'REM': 1})[2], 0, 9)
    check((m, n, planner.fq_mults(mixed, split, m, n), rem) == (6, 14, 258, 93), 'worked F counts')


def check_m_catalog(planner):
    """M_CATALOG against the Rust catalog's exported quantities. The Rust test
    derived_quantities_match_the_exported_catalog checks the same file against
    binary_jolt_arith::integer. Only D may differ: the planner pins 2w for signed
    DIV, above the Rust interval bound 2w - 1."""
    exported = json.loads((ROOT / 'crates/binary-jolt-arith/src/integer/tests/m_catalog.json').read_text())
    check([row[0] for row in exported] == list(planner.M_CATALOG), 'Rust M catalog names or order')
    looser = []
    for name, *derived in exported:
        pinned, derived = planner.M_CATALOG[name], tuple(derived)
        check(pinned[:3] == derived[:3] and pinned[4:] == derived[4:] and pinned[3] >= derived[3],
              f'Rust M catalog disagrees with M_CATALOG on {name}')
        if pinned[3] != derived[3]:
            looser.append(name)
    check(looser == ['DIV', 'DIVW'], f'planner D above the Rust bound for {looser}')


def check_aux(planner):
    """P6: certify the low-rate auxiliary rows and the switch bytes before and after the taper."""
    spec = importlib.util.spec_from_file_location('bitz_aux', ROOT / 'scripts/binary_jolt_bitz_aux_schedules.py')
    aux = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(aux)
    rows = aux.check(1)
    for log_cap in planner.AUX_CURVE_CAPS:
        planner.aux_curve_row(log_cap)
    first = next(n for n in range(10,33) if len(planner.mix_plan('mul',n)['levels']) > 1)
    taper = planner.mix_plan('mul',first)
    untapered = planner.mix_plan('mul',first,aux_target=0)
    capacity = planner.next2(taper['aux_bits'])
    _, untapered_closing, _, untapered_rate = planner.aux_choice(taper['levels'], 1 << 30, None, target=0)
    before = taper['plain']+untapered_closing
    closing = [round(planner.aux_closing(capacity, taper['rate'])[0]),round(untapered_closing)]
    pins = json.loads(TABLE_PINS.read_text())
    check([first,taper['rate'],round(taper['bytes']),untapered_rate,round(before),
           capacity,*closing] == pins['first_committed_mul'], 'P6 first committed plan pins')
    check(taper['bytes'] <= untapered['bytes'] <= before and closing[0] <= closing[1],
          'P6 taper at the switch')
    return rows


def round_up(x: float) -> str:
    """x rounded up to two significant digits, so a printed bound stays a bound."""
    unit = 10.0**(math.floor(math.log10(x))-1)
    return f'{math.ceil(x/unit)*unit:.2g}'


def check_sampler(planner):
    """The sampler charge against an independent simulation (1,500 runs on
    [2^117,2^118), 80 bases, 4-bit window: 41 candidates, 7.2 composites, 12,530 products)."""
    F = Fraction
    sim = planner.sampler_cost(F(1 << 117), F(1 << 118), 80, False)
    check(abs(sim['candidates']-41) < 0.5 and abs(sim['composites']-7.2) < 0.2
          and 12_530 <= sim['mults'] <= 12_530*1.04, f'sampler model vs simulation {sim}')
    high = F(1 << 118)
    r10 = planner.sampler_cost(high/4, high, tails=True)
    cheaper = [r10['expected']-planner.sampler_cost(high/4, high, t)['expected'] for t in (67, 47)]
    most = max(planner.sampler_cost(F(1 << (128-r))*f, F(1 << (128-r)))['candidates']
               for r in range(1, 13) for f in planner.INTERVAL_CANDIDATES)
    check(most <= 45 and math.log2(most)-140 < -134.5 and math.log2(45)-134 < -128.5+0.1,
          'sampler candidate mean and error bounds')
    check(r10['expected'] <= r10['limit'] and all(saving > 0 for saving in cheaper),
          f'sampler charge {r10} {cheaper}')


def check_pins():
    """g=x has exact order 2^128-1; the sampler's worst-case squeeze bound."""
    def mul(a, b):
        product = 0
        while b:
            if b & 1:
                product ^= a
            a, b = a << 1, b >> 1
        for bit in range(product.bit_length()-1, 127, -1):
            if product >> bit & 1:
                product ^= 0x87 << (bit-128) | 1 << bit
        return product
    def power(e):
        result, base = 1, 2
        while e:
            result, base, e = (mul(result,base) if e & 1 else result), mul(base,base), e >> 1
        return result
    primes = [3,5,17,257,641,65537,274177,6700417,67280421310721]
    order = (1 << 128)-1
    def prime(p):  # Miller-Rabin with these bases is deterministic below 3.4e14
        d, s = p-1, 0
        while d % 2 == 0:
            d, s = d//2, s+1
        for a in (2,3,5,7,11,13,17):
            if p == a:
                return True
            x = pow(a,d,p)
            if x not in (1,p-1) and all(pow(x,1 << i,p) != p-1 for i in range(1,s)):
                return False
        return True
    check(math.prod(primes) == order and all(p < 34*10**13 and prime(p) for p in primes),
          '2^128-1 factorization')
    check(power(order) == 1 and all(power(order//p) != 1 for p in primes), 'x has exact order 2^128-1')
    rng = random.Random(1215)
    for _ in range(4):  # successor-level row bases: beta_(k+1) = beta_k^2 (g^-q)^[2a_k >= q]
        q = rng.getrandbits(116) | 1 << 116 | 1
        a, inverse = rng.randrange(q), power(order-q)
        beta = power(a)
        for _ in range(127):
            beta, a = mul(mul(beta, beta), inverse if 2*a >= q else 1), 2*a % q
            check(beta == power(a), 'row-base recurrence')
    pins, owner = json.loads(TABLE_PINS.read_text()), load_planner('binary_jolt_bitz_tables.py')
    check(owner.budgeted_prime_security() == pins['budgeted_prime_security'], 'budgeted prime security pins')
    return len(primes)


def check_inventory():
    """Workload prices, unsupported layouts and the auxiliary levers."""
    planner = load_planner()
    pins = json.loads(TABLE_PINS.read_text())
    trace_max = planner.LOG_T_MAX
    cases = [(mix,(22,18)) for mix in planner.MIXES]+[('mul',(trace_max,24)),('word',(trace_max,24))]
    for mix,(log_t,log_r) in cases:
        new = planner.proof(planner.workload(mix, 1 << log_r), log_t)
        check(new['work'] <= planner.W_BITZ, f'{mix} ({log_t},{log_r}) work above W_BITZ')
    # Price unsupported layouts separately from production admission.
    big = {mix: planner.workload(mix, 1 << 24) for mix in ('div', 'mixed', 'mixed+big', 'bigint')}
    for mix, counts in big.items():
        try:
            planner.proof(counts, trace_max)
            rejected = False
        except planner.LayoutTooLarge:
            rejected = True
        check(rejected, f'{mix} ({trace_max},24) above LOG_N_MAX not rejected')
    lifted = max(planner.layout(counts)[0].bit_length()-1 for counts in big.values())
    unsupported = lambda mix, **kw: planner.proof(big[mix], trace_max, log_n_max=lifted, **kw)
    for mix in big:
        default = unsupported(mix)
        free = unsupported(mix, budget=math.inf)
        least = unsupported(mix, budget=math.inf, least_work=True)
        caps = [unsupported(mix, aux_symbol_cap=cap, budget=1 << 18) for cap in (1 << 31, 1 << 32)]
        check((default is None) == (planner.W_BITZ < least['work']) and least['work'] <= free['work'],
              f'{mix} ({trace_max},24) default work cap with capacity lifted')
        check(free['bytes'] <= least['bytes'] and all(a['work'] <= 1 << 18 for a in caps),
              f'{mix} ({trace_max},24) least-byte and budgeted schedules')
        if default is not None:
            check(default['work'] <= planner.W_BITZ and free['bytes'] <= default['bytes'],
                  f'{mix} ({trace_max},24) selected schedule under the default cap')
        check(caps[1]['bytes'] <= caps[0]['bytes'], f'{mix} ({trace_max},24) prices with relaxed symbol cap')
    cap_bytes = round(planner.mix_plan('mul',32,aux_symbol_cap=1 << 31)['bytes'])
    check(cap_bytes == pins['symbol_cap_2g_mul32']
          and cap_bytes <= round(planner.mix_plan('mul',32)['bytes']), '2 GiB symbol cap')
    word = planner.workload('word', 1 << 18)
    taper, before = planner.proof(word, 22), planner.proof(word, 22, aux_target=0)
    check([taper['rate'],before['rate'],before['bytes']-taper['bytes']] == pins['word_taper']
          and taper['bytes'] <= before['bytes'], 'P6 taper on word (22,18)')
    filled = round(planner.mix_plan('mul',28,aux_target=1 << 30)['bytes'])
    check(filled == pins['target_1g_mul28'] and filled <= round(planner.mix_plan('mul',28)['bytes']),
          '1 GiB auxiliary fill lever')
    first = next(n for n in range(10,33) if len(planner.mix_plan('mul',n)['levels']) > 1)
    clear = planner.mix_plan('mul',first,aux_symbol_cap=0,budget=math.inf)
    check(len(clear['levels']) == 1, 'disclosure at the switch')
    return len(cases)


if __name__ == '__main__':
    print(f'M equations and comparison certificates: {check_m_equations()}; 32/64-bit boundary and seeded vectors passed')
    print(f'Unsigned DIVU/REMU without z*B=0: all {check_unsigned_division_exhaustive():,} '
          'assignments (A,B,O,W,z,K,k) at widths 1-4 admit only the ISA output')
    print(f'Signed REM with zero decoding for k>=w: all {check_signed_remainder_exhaustive():,} '
          'assignments (A,B,O,W,z,k) at widths 1-4 admit only the ISA remainder')
    print(f'Recursive parity CRT: {check_recursive_parity():,} links; all 65,536 toy aliases checked')
    check_virtual_bridge()
    print('Virtual bridge: Boolean scatter and non-Boolean pointer/continuation identities passed')
    check_m_views()
    print('M views: complemented bits and packed shift/mask decoding passed')
    check_sparse_m()
    print("Sparse M checks: comparison tensors, non-Boolean contractions, linear word-extension checks passed")
    check_m_hosting()
    print("M hosting: comparison/decoder layer capacities and weighted cross-layer/prefix continuations passed")
    check_m_defects()
    print('M defects: main-row residual intervals below 2^(2w) passed')
    print(f'Tightened inverse-division quotients: 256-bit Q0, Q1 and D=512 for all {tightened_bigint_quotients()} moduli')
    print(f'Compressed round codec: {check_compressed_rounds()} rounds reconstructed from coefficients')
    print(f'Parameter, recursion, message and rate tables passed: {check_tables()}')
    rows, aux_rows = check_planner()
    print(f'Planner: {rows} schedule rows, {aux_rows} certified auxiliary Johnson rows, '
          'budget sweeps, Proth primes, exact-q grinding and arity counts passed')
    print(f'Cost inventory: {check_inventory()} workloads, unsupported layouts and levers passed')
    print(f'Pinned generator: x has exact order 2^128-1 ({check_pins()} prime factors); sampler bound passed')
    print('All BitZ checks passed; no production prover or whole-proof security claim.')
