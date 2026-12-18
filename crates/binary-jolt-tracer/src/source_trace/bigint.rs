use binary_jolt_arith::integer::bigint::{BigintInput, BigintOutputs};
use binary_jolt_arith::records::BigintCallRecord;
use binary_jolt_isa::{BigintFlavour, PortWords, SourceTraceError};

#[inline]
fn u256_ge(a: &[u64; 4], b: &[u64; 4]) -> bool {
    if a[3] != b[3] {
        return a[3] > b[3];
    }
    if a[2] != b[2] {
        return a[2] > b[2];
    }
    if a[1] != b[1] {
        return a[1] > b[1];
    }
    a[0] >= b[0]
}

#[inline]
fn u256_sub(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    let (v0, bw0) = a[0].overflowing_sub(b[0]);
    let (v1a, bw1a) = a[1].overflowing_sub(b[1]);
    let (v1, bw1b) = v1a.overflowing_sub(u64::from(bw0));
    let (v2a, bw2a) = a[2].overflowing_sub(b[2]);
    let (v2, bw2b) = v2a.overflowing_sub(u64::from(bw1a | bw1b));
    let v3 = a[3].wrapping_sub(b[3]).wrapping_sub(u64::from(bw2a | bw2b));
    [v0, v1, v2, v3]
}

#[inline]
fn u320_ge(a: &[u64; 5], b: &[u64; 5]) -> bool {
    for i in (0..5).rev() {
        if a[i] != b[i] {
            return a[i] > b[i];
        }
    }
    true
}

#[inline]
fn u320_add(a: &[u64; 5], b: &[u64; 5]) -> [u64; 5] {
    let mut out = [0_u64; 5];
    let mut carry = 0_u128;
    for i in 0..5 {
        let sum = u128::from(a[i]) + u128::from(b[i]) + carry;
        out[i] = sum as u64;
        carry = sum >> 64;
    }
    out
}

#[inline]
fn u320_sub(a: &[u64; 5], b: &[u64; 5]) -> [u64; 5] {
    let mut out = [0_u64; 5];
    let mut borrow = 0_u128;
    for i in 0..5 {
        let sub = u128::from(b[i]) + borrow;
        let cur = u128::from(a[i]);
        out[i] = cur.wrapping_sub(sub) as u64;
        borrow = u128::from(cur < sub);
    }
    out
}

#[inline]
fn mul_u256_u64(a: &[u64; 4], m: u64) -> [u64; 5] {
    let mut out = [0_u64; 5];
    let mut carry = 0_u128;
    for i in 0..4 {
        let prod = u128::from(a[i]) * u128::from(m) + carry;
        out[i] = prod as u64;
        carry = prod >> 64;
    }
    out[4] = carry as u64;
    out
}

#[inline]
fn u256_bitlen(a: &[u64; 4]) -> u32 {
    for i in (0..4).rev() {
        if a[i] != 0 {
            return (i as u32) * 64 + (64 - a[i].leading_zeros());
        }
    }
    0
}

#[inline]
fn extract_approx(x: &[u64; 4], shift: u32) -> u64 {
    let word = (shift >> 6) as usize;
    let bit = shift & 63;
    let lo = x[word] >> bit;
    let hi = if bit != 0 && word + 1 < 4 {
        x[word + 1] << (64 - bit)
    } else {
        0
    };
    ((lo | hi) << 31) | (x[0] & 0x7fff_ffff)
}

#[inline]
fn lincomb_shr31(a: &[u64; 4], b: &[u64; 4], f: i64, g: i64) -> ([u64; 4], bool) {
    let pa = mul_u256_u64(a, f.unsigned_abs());
    let pb = mul_u256_u64(b, g.unsigned_abs());
    let (sum, neg) = if (f < 0) == (g < 0) {
        (u320_add(&pa, &pb), f < 0)
    } else if u320_ge(&pa, &pb) {
        (u320_sub(&pa, &pb), f < 0)
    } else {
        (u320_sub(&pb, &pa), g < 0)
    };
    (
        [
            (sum[0] >> 31) | (sum[1] << 33),
            (sum[1] >> 31) | (sum[2] << 33),
            (sum[2] >> 31) | (sum[3] << 33),
            (sum[3] >> 31) | (sum[4] << 33),
        ],
        neg,
    )
}

#[inline]
fn mod_lincomb_div2_31(
    u: &[u64; 4],
    v: &[u64; 4],
    f: i64,
    g: i64,
    p: &[u64; 4],
    p_inv31: u64,
) -> [u64; 4] {
    let u_adj = if f < 0 && (u[0] | u[1] | u[2] | u[3]) != 0 {
        u256_sub(p, u)
    } else {
        *u
    };
    let v_adj = if g < 0 && (v[0] | v[1] | v[2] | v[3]) != 0 {
        u256_sub(p, v)
    } else {
        *v
    };
    let s = u320_add(
        &mul_u256_u64(&u_adj, f.unsigned_abs()),
        &mul_u256_u64(&v_adj, g.unsigned_abs()),
    );
    let q = s[0].wrapping_mul(p_inv31) & 0x7fff_ffff;
    let s = u320_add(&s, &mul_u256_u64(p, q));
    let mut r = [
        (s[0] >> 31) | (s[1] << 33),
        (s[1] >> 31) | (s[2] << 33),
        (s[2] >> 31) | (s[3] << 33),
        (s[3] >> 31) | (s[4] << 33),
    ];
    if (s[4] >> 31) != 0 || u256_ge(&r, p) {
        r = u256_sub(&r, p);
    }
    r
}

/// Fast stack-only 31-bit batched binary extended GCD (Pornin, ePrint 2020/972)
/// modulo an odd 254..=256-bit modulus.
pub(crate) fn invmod_u256(b: &[u64; 4], p: &[u64; 4]) -> Option<[u64; 4]> {
    if p[0] & 1 == 0 || (p[0] | p[1] | p[2] | p[3]) <= 1 {
        return None;
    }
    let mut a = *b;
    while u256_ge(&a, p) {
        a = u256_sub(&a, p);
    }
    if (a[0] | a[1] | a[2] | a[3]) == 0 {
        return None;
    }
    let mut inv = p[0];
    for _ in 0..4 {
        inv = inv.wrapping_mul(2_u64.wrapping_sub(p[0].wrapping_mul(inv)));
    }
    let p_inv31 = inv.wrapping_neg() & 0x7fff_ffff;
    let mut b_cur = *p;
    let mut u = [1_u64, 0, 0, 0];
    let mut v = [0_u64; 4];
    loop {
        if (a[1] | a[2] | a[3]) == 0 {
            if a[0] == 0 {
                return ((b_cur[1] | b_cur[2] | b_cur[3]) == 0 && b_cur[0] == 1).then_some(v);
            }
            if a[0] == 1 {
                return Some(u);
            }
        }
        if (b_cur[1] | b_cur[2] | b_cur[3]) == 0 && b_cur[0] == 1 {
            return Some(v);
        }
        let len = u256_bitlen(&a).max(u256_bitlen(&b_cur));
        let (mut xa, mut xb) = if len <= 64 {
            (a[0], b_cur[0])
        } else {
            let shift = len - 33;
            (extract_approx(&a, shift), extract_approx(&b_cur, shift))
        };
        let (mut f0, mut g0, mut f1, mut g1) = (1_i64, 0_i64, 0_i64, 1_i64);
        for _ in 0..31 {
            if xa & 1 == 0 {
                xa >>= 1;
            } else {
                if xa < xb {
                    std::mem::swap(&mut xa, &mut xb);
                    std::mem::swap(&mut f0, &mut f1);
                    std::mem::swap(&mut g0, &mut g1);
                }
                xa = (xa - xb) >> 1;
                f0 -= f1;
                g0 -= g1;
            }
            f1 <<= 1;
            g1 <<= 1;
        }
        let (next_a, next_b) = if len <= 64 {
            ([xa, 0, 0, 0], [xb, 0, 0, 0])
        } else {
            let (na, neg_a) = lincomb_shr31(&a, &b_cur, f0, g0);
            let (nb, neg_b) = lincomb_shr31(&a, &b_cur, f1, g1);
            if neg_a {
                f0 = -f0;
                g0 = -g0;
            }
            if neg_b {
                f1 = -f1;
                g1 = -g1;
            }
            (na, nb)
        };
        let next_u = mod_lincomb_div2_31(&u, &v, f0, g0, p, p_inv31);
        let next_v = mod_lincomb_div2_31(&u, &v, f1, g1, p, p_inv31);
        a = next_a;
        b_cur = next_b;
        u = next_u;
        v = next_v;
    }
}

pub(super) fn port_result(
    flavour: BigintFlavour,
    pc: u64,
    ports: &[PortWords],
    unsupported: SourceTraceError,
) -> Result<[u64; BigintFlavour::WORDS], SourceTraceError> {
    let input = BigintCallRecord::input(flavour, ports).ok_or(unsupported)?;
    if let BigintInput::InvMod { b } = input {
        if flavour.is_inverse() {
            return invmod_u256(b, &flavour.modulus())
                .ok_or(SourceTraceError::NonInvertibleBigint { pc });
        }
    }
    BigintOutputs::result_from_words(flavour, input)
        .map_err(|_| SourceTraceError::NonInvertibleBigint { pc })
}

pub(super) fn port_output(
    flavour: BigintFlavour,
    pc: u64,
    ports: &[PortWords],
    unsupported: SourceTraceError,
) -> Result<BigintOutputs, SourceTraceError> {
    let input = BigintCallRecord::input(flavour, ports).ok_or(unsupported)?;
    modular_result(flavour, pc, input)
}

fn modular_result(
    flavour: BigintFlavour,
    pc: u64,
    input: BigintInput<'_, [u64; BigintFlavour::WORDS]>,
) -> Result<BigintOutputs, SourceTraceError> {
    if let BigintInput::InvMod { b } = input {
        if flavour.is_inverse() {
            let inverse = invmod_u256(b, &flavour.modulus())
                .ok_or(SourceTraceError::NonInvertibleBigint { pc })?;
            return BigintOutputs::from_words_with_result(flavour, input, inverse)
                .map_err(|_| SourceTraceError::NonInvertibleBigint { pc });
        }
    }
    BigintOutputs::from_words(flavour, input)
        .map_err(|_| SourceTraceError::NonInvertibleBigint { pc })
}

#[cfg(test)]
mod tests;
