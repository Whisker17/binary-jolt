//! Fixed-width little-endian arithmetic for bigint records and execution.

use std::mem;

use binary_jolt_isa::BigintFlavour;

pub(super) const WORDS: usize = BigintFlavour::WORDS;

// Division needs the top limb and modular halving needs an odd modulus.
const _: () = {
    let mut index = 0;
    while let Some(flavour) = BigintFlavour::from_index(index) {
        assert!(flavour.modulus()[WORDS - 1] != 0);
        assert!(flavour.modulus()[0] & 1 != 0);
        index += 1;
    }
};

/// `a * b = quotient * modulus + remainder` with `remainder < modulus`.
/// The modulus's top word is nonzero.
pub(super) fn mul_div_rem(
    a: &[u64; WORDS],
    b: &[u64; WORDS],
    modulus: &[u64; WORDS],
) -> ([u64; WORDS + 1], [u64; WORDS]) {
    let mut quotient = [0; WORDS + 1];
    let remainder = mul_reduce(a, b, modulus, Some(&mut quotient));
    (quotient, remainder)
}

pub(super) fn mul_rem(a: &[u64; WORDS], b: &[u64; WORDS], modulus: &[u64; WORDS]) -> [u64; WORDS] {
    mul_reduce(a, b, modulus, None)
}

/// Variable-time binary extended GCD for an unreduced port value and an odd
/// catalogue modulus. Both coefficients stay canonical, with x*b = u and
/// y*b = v modulo p. Only u can be even or zero.
pub(super) fn inv_mod(b: [u64; WORDS], p: [u64; WORDS]) -> Option<[u64; WORDS]> {
    const ONE: [u64; WORDS] = [1, 0, 0, 0];
    let less = |a: &[u64; WORDS], b: &[u64; WORDS]| a.iter().rev().lt(b.iter().rev());
    let (mut u, mut v) = (b, p);
    let (mut x, mut y) = (ONE, [0; WORDS]);
    while u != [0; WORDS] {
        while u[0] & 1 == 0 {
            u = halve(u, false);
            let (sum, carry) = add_if(x, &p, x[0] & 1 != 0);
            x = halve(sum, carry);
        }
        if u == ONE {
            return Some(x);
        }
        if less(&u, &v) {
            mem::swap(&mut u, &mut v);
            mem::swap(&mut x, &mut y);
        }
        u = sub(&u, &v, false);
        x = add_if(sub(&x, &y, false), &p, less(&x, &y)).0;
    }
    None
}

#[inline]
fn add_if(mut a: [u64; WORDS], b: &[u64; WORDS], add: bool) -> ([u64; WORDS], bool) {
    let mask = 0_u64.wrapping_sub(u64::from(add));
    let mut carry = false;
    for (word, &rhs) in a.iter_mut().zip(b) {
        (*word, carry) = word.carrying_add(rhs & mask, carry);
    }
    (a, carry)
}

#[inline]
fn halve([a, b, c, d]: [u64; WORDS], carry: bool) -> [u64; WORDS] {
    [
        (a >> 1) | (b << 63),
        (b >> 1) | (c << 63),
        (c >> 1) | (d << 63),
        (d >> 1) | (u64::from(carry) << 63),
    ]
}

#[inline]
fn mul_reduce(
    a: &[u64; WORDS],
    b: &[u64; WORDS],
    modulus: &[u64; WORDS],
    quotient: Option<&mut [u64; WORDS + 1]>,
) -> [u64; WORDS] {
    let product = product(a, b);
    match *modulus {
        [low, u64::MAX, u64::MAX, u64::MAX] if low != 0 => fold_reduce(product, low, quotient),
        _ => div_reduce(&product, modulus, quotient),
    }
}

#[expect(
    clippy::indexing_slicing,
    reason = "every index is below a fixed array length by the loop bounds"
)]
fn product(a: &[u64; WORDS], b: &[u64; WORDS]) -> [u64; 2 * WORDS] {
    let mut product = [0_u64; 2 * WORDS];
    for (i, &a) in a.iter().enumerate() {
        let mut carry = 0_u128;
        for (word, &b) in product[i..i + WORDS].iter_mut().zip(b) {
            let t = u128::from(a) * u128::from(b) + u128::from(*word) + carry;
            *word = t as u64;
            carry = t >> u64::BITS;
        }
        product[i + WORDS] = carry as u64;
    }
    product
}

/// For `p = 2^256 - c`, each fold replaces `high * 2^256` by `high * c`
/// and adds `high` to the quotient.
#[inline(always)]
fn fold_reduce(
    product: [u64; 2 * WORDS],
    modulus_low: u64,
    quotient: Option<&mut [u64; WORDS + 1]>,
) -> [u64; WORDS] {
    let [w0, w1, w2, w3, w4, w5, w6, w7] = product;
    let mut remainder = [w0, w1, w2, w3];
    let mut high = [w4, w5, w6, w7];
    let c = u128::from(modulus_low.wrapping_neg());
    let mut excess = 0;
    for (word, high) in remainder.iter_mut().zip(high) {
        let folded = u128::from(*word) + u128::from(high) * c + excess;
        *word = folded as u64;
        excess = folded >> u64::BITS;
    }
    let mut increment = 0;
    while excess != 0 {
        if quotient.is_some() {
            increment += excess;
        }
        excess = add_wide(&mut remainder, excess * c);
    }
    let [low, hi0, hi1, hi2] = remainder;
    if low >= modulus_low && [hi0, hi1, hi2] == [u64::MAX; 3] {
        remainder = [low - modulus_low, 0, 0, 0];
        if quotient.is_some() {
            increment += 1;
        }
    }
    if let Some(quotient) = quotient {
        let top = add_wide(&mut high, increment) as u64;
        let [q0, q1, q2, q3] = high;
        *quotient = [q0, q1, q2, q3, top];
    }
    remainder
}

fn add_wide(words: &mut [u64; WORDS], mut carry: u128) -> u128 {
    for word in words {
        let (sum, overflow) = word.overflowing_add(carry as u64);
        *word = sum;
        carry = (carry >> u64::BITS) + u128::from(overflow);
    }
    carry
}

/// `dividend = quotient * modulus + remainder` with `remainder < modulus`,
/// by Knuth's algorithm D (TAOCP 4.3.1). The modulus's top word is nonzero.
#[expect(
    clippy::indexing_slicing,
    reason = "every index is below a fixed array length by the loop bounds"
)]
#[inline(always)]
fn div_reduce(
    dividend: &[u64; 2 * WORDS],
    modulus: &[u64; WORDS],
    mut quotient: Option<&mut [u64; WORDS + 1]>,
) -> [u64; WORDS] {
    let shift = modulus[WORDS - 1].leading_zeros();
    let divisor = shl(modulus, shift);
    // The normalized dividend, one word longer for the shifted-out bits; the
    // remainder replaces it.
    let mut window = [0_u64; 2 * WORDS + 1];
    let mut top = 0;
    for (word, &source) in window.iter_mut().zip(dividend) {
        *word = (source << shift) | top;
        top = if shift == 0 {
            0
        } else {
            source >> (u64::BITS - shift)
        };
    }
    window[2 * WORDS] = top;
    let (high, second) = (
        u128::from(divisor[WORDS - 1]),
        u128::from(divisor[WORDS - 2]),
    );
    for j in (0..=WORDS).rev() {
        let numerator =
            (u128::from(window[j + WORDS]) << u64::BITS) | u128::from(window[j + WORDS - 1]);
        let mut digit = numerator / high;
        let mut rest = numerator - digit * high;
        while digit >> u64::BITS != 0
            || digit * second > ((rest << u64::BITS) | u128::from(window[j + WORDS - 2]))
        {
            digit -= 1;
            rest += high;
            if rest >> u64::BITS != 0 {
                break;
            }
        }
        let mut borrow = 0_i128;
        for (i, &d) in divisor.iter().enumerate() {
            let p = digit * u128::from(d);
            let t = i128::from(window[i + j]) - borrow - i128::from(p as u64);
            window[i + j] = t as u64;
            borrow = (p >> u64::BITS) as i128 - (t >> u64::BITS);
        }
        let t = i128::from(window[j + WORDS]) - borrow;
        window[j + WORDS] = t as u64;
        if t < 0 {
            let mut carry = 0_u128;
            for (i, &d) in divisor.iter().enumerate() {
                let t = u128::from(window[i + j]) + u128::from(d) + carry;
                window[i + j] = t as u64;
                carry = t >> u64::BITS;
            }
            window[j + WORDS] = window[j + WORDS].wrapping_add(carry as u64);
        }
        if let Some(quotient) = quotient.as_deref_mut() {
            quotient[j] = (digit as u64).wrapping_sub(u64::from(t < 0));
        }
    }
    let mut remainder = [0_u64; WORDS];
    for (i, word) in remainder.iter_mut().enumerate() {
        *word = window[i] >> shift;
        if shift != 0 {
            *word |= window[i + 1] << (u64::BITS - shift);
        }
    }
    remainder
}

/// `a - b - borrow` modulo the port radix.
pub(super) fn sub(a: &[u64; WORDS], b: &[u64; WORDS], borrow: bool) -> [u64; WORDS] {
    let mut borrow = borrow;
    let mut difference = [0; WORDS];
    for ((difference, &a), &b) in difference.iter_mut().zip(a).zip(b) {
        let (word, first) = a.overflowing_sub(b);
        let (word, second) = word.overflowing_sub(u64::from(borrow));
        *difference = word;
        borrow = first || second;
    }
    difference
}

fn shl(words: &[u64; WORDS], shift: u32) -> [u64; WORDS] {
    if shift == 0 {
        return *words;
    }
    let mut carry = 0;
    words.map(|word| {
        let shifted = (word << shift) | carry;
        carry = word >> (u64::BITS - shift);
        shifted
    })
}
