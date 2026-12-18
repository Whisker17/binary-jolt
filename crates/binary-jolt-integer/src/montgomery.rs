//! Two-limb Montgomery kernels for an odd modulus q in `[2^64, 2^128)` with
//! R = 2^128. Every function takes plain `u128` values; [`crate::field`]
//! enforces the range preconditions through its types.

/// Returns `a * b + c + d` as (low, high) 64-bit limbs. The sum cannot
/// overflow 128 bits: `(2^64 - 1)^2 + 2 (2^64 - 1) = 2^128 - 1`.
#[inline(always)]
const fn mac(a: u64, b: u64, c: u64, d: u64) -> (u64, u64) {
    let wide = (a as u128) * (b as u128) + (c as u128) + (d as u128);
    (wide as u64, (wide >> 64) as u64)
}

#[inline(always)]
const fn adc(a: u64, b: u64) -> (u64, u64) {
    let wide = (a as u128) + (b as u128);
    (wide as u64, (wide >> 64) as u64)
}

/// Returns `-q^{-1} mod 2^64` for odd `q_low` by Newton iteration: each step
/// doubles the number of correct low bits, starting from 1 bit (any odd value
/// is its own inverse mod 2).
pub(crate) const fn neg_inverse_mod_2_64(q_low: u64) -> u64 {
    let mut inverse: u64 = 1;
    let mut step = 0;
    while step < 6 {
        inverse = inverse.wrapping_mul(2u64.wrapping_sub(q_low.wrapping_mul(inverse)));
        step += 1;
    }
    inverse.wrapping_neg()
}

/// Montgomery product `a * b * 2^-128 mod q`, fully reduced into `[0, q)`.
///
/// Requires `a * b < q * 2^128`, which holds whenever both inputs are below q,
/// and also when one input is any `u128` and the other is below q. Branchless
/// two-limb CIOS interleaves each limb product of `a` with its word reduction.
/// The result before the final subtraction is below `2q < 2^129`, so the carry
/// `top` is 0 or 1.
#[inline]
pub(crate) fn mul(a: u128, b: u128, q: u128, neg_q_inv: u64) -> u128 {
    let (a0, a1) = (a as u64, (a >> 64) as u64);
    let (b0, b1) = (b as u64, (b >> 64) as u64);

    let (t0, carry) = mac(a0, b0, 0, 0);
    let (t1, t2) = mac(a0, b1, carry, 0);
    let (t0, carry) = cancel_limb(t0, t1, q, neg_q_inv);
    let (t1, t2_carry) = adc(t2, carry);

    let (t0, carry) = mac(a1, b0, t0, 0);
    let (t1, carry) = mac(a1, b1, t1, carry);
    let (t2, top) = adc(t2_carry, carry);
    let (t0, carry) = cancel_limb(t0, t1, q, neg_q_inv);
    let (t1, carry) = adc(t2, carry);
    let top = top + carry;

    let low = ((t1 as u128) << 64) | (t0 as u128);
    if top != 0 || low >= q {
        low.wrapping_sub(q)
    } else {
        low
    }
}

/// Canonical Montgomery square for `a < q`.
#[inline]
pub(crate) fn square(a: u128, q: u128, neg_q_inv: u64) -> u128 {
    reduce(square_product(a), q, neg_q_inv)
}

#[inline(always)]
fn reduce([t0, t1, t2, t3]: [u64; 4], q: u128, neg_q_inv: u64) -> u128 {
    let (t1, carry) = cancel_limb(t0, t1, q, neg_q_inv);
    let (t2, carry) = adc(t2, carry);
    let (t3, top) = adc(t3, carry);

    let (t2, carry) = cancel_limb(t1, t2, q, neg_q_inv);
    let (t3, carry) = adc(t3, carry);
    let top = top + carry;

    let low = ((t3 as u128) << 64) | (t2 as u128);
    if top != 0 || low >= q {
        low.wrapping_sub(q)
    } else {
        low
    }
}

/// `a + b mod q` for `a, b < q`.
#[inline]
pub(crate) fn add(a: u128, b: u128, q: u128) -> u128 {
    let (sum, overflow) = a.overflowing_add(b);
    if overflow || sum >= q {
        sum.wrapping_sub(q)
    } else {
        sum
    }
}

/// `a - b mod q` for `a, b < q`.
#[inline]
pub(crate) fn sub(a: u128, b: u128, q: u128) -> u128 {
    if a >= b {
        a - b
    } else {
        a.wrapping_sub(b).wrapping_add(q)
    }
}

/// `a / 2 mod q` for `a < q` and odd q. For odd a, `(a + q) / 2` is computed
/// as `floor(a/2) + floor(q/2) + 1` so that it cannot overflow.
#[inline]
pub(crate) fn half(a: u128, q: u128) -> u128 {
    if a & 1 == 0 {
        a >> 1
    } else {
        (a >> 1) + (q >> 1) + 1
    }
}

/// Canonical inverse of `a` modulo odd q by the binary extended Euclidean
/// algorithm, or `None` when `gcd(a, q) != 1` (including `a = 0`).
///
/// Invariants: `x1 * a = u` and `x2 * a = v` modulo q, with `gcd(u, v) =
/// gcd(a, q)`. The loop ends when either side reaches 1 (a unit) or 0 (the
/// common odd factor reached both sides). Running time depends on `a`.
pub(crate) fn invert(a: u128, q: u128) -> Option<u128> {
    let (mut u, mut v) = (a, q);
    let (mut x1, mut x2) = (1u128, 0u128);
    while u != 1 && v != 1 {
        if u == 0 {
            return None;
        }
        while u & 1 == 0 {
            u >>= 1;
            x1 = half(x1, q);
        }
        while v & 1 == 0 {
            v >>= 1;
            x2 = half(x2, q);
        }
        if u >= v {
            u -= v;
            x1 = sub(x1, x2, q);
        } else {
            v -= u;
            x2 = sub(x2, x1, q);
        }
    }
    Some(if u == 1 { x1 } else { x2 })
}

/// Montgomery product `a * b * 2^-128 mod q` without the final subtraction,
/// in `[0, 2q)`.
///
/// Requires `q < 2^127` and `a * b < q * 2^128`. Pass 0 can leave a 1-bit
/// `t2_carry` when `b >= q`; Pass 1's exact sum is below `2q * 2^64 < 2^192`,
/// so neither high-limb addition overflows `u64`.
#[inline(always)]
pub(crate) fn mul_lazy(a: u128, b: u128, q: u128, neg_q_inv: u64) -> u128 {
    let (a0, a1) = (a as u64, (a >> 64) as u64);
    let (b0, b1) = (b as u64, (b >> 64) as u64);

    let (t0, carry) = mac(a0, b0, 0, 0);
    let (t1, t2) = mac(a0, b1, carry, 0);
    let (t0, carry) = cancel_limb(t0, t1, q, neg_q_inv);
    let (t1, t2_carry) = adc(t2, carry);

    let (t0, carry) = mac(a1, b0, t0, 0);
    let (t1, carry) = mac(a1, b1, t1, carry);
    let t2 = t2_carry.wrapping_add(carry);
    let (t0, carry) = cancel_limb(t0, t1, q, neg_q_inv);
    let t1 = t2.wrapping_add(carry);
    ((t1 as u128) << 64) | (t0 as u128)
}

/// Montgomery square with the ranges in [`mul_lazy`], taking `a = b`.
#[inline(always)]
pub(crate) fn square_lazy(a: u128, q: u128, neg_q_inv: u64) -> u128 {
    reduce_lazy(square_product(a), q, neg_q_inv)
}

#[inline(always)]
fn reduce_lazy([t0, t1, t2, t3]: [u64; 4], q: u128, neg_q_inv: u64) -> u128 {
    let (t1, carry) = cancel_limb(t0, t1, q, neg_q_inv);
    let (t2, carry) = adc(t2, carry);
    let t3 = t3.wrapping_add(carry);

    let (t2, carry) = cancel_limb(t1, t2, q, neg_q_inv);
    let t3 = t3.wrapping_add(carry);
    ((t3 as u128) << 64) | (t2 as u128)
}

/// Adds `m * q` to the two low limbs, with `m = -lo * q^-1 mod 2^64`.
/// The low limb of `m * q` is `-lo mod 2^64`, so adding `lo` carries
/// exactly when `lo != 0`. The upper limb of the product of two `u64`s
/// is at most `2^64 - 2`, so adding the carry fits.
#[inline(always)]
fn cancel_limb(lo: u64, hi: u64, q: u128, neg_q_inv: u64) -> (u64, u64) {
    let m = lo.wrapping_mul(neg_q_inv);
    let low_product = u128::from(m) * u128::from(q as u64);
    let carry = (low_product >> 64) as u64 + u64::from(lo != 0);
    mac(m, (q >> 64) as u64, hi, carry)
}

/// [`mul_lazy`] for a Proth modulus `q = k * 2^64 + 1` (`q_high = k`).
///
/// Then `-q^-1 = -1 mod 2^64`, so each CIOS reduction step takes `m = -t0` and
/// the low limb of `m q` is `m` itself: `m + t0` is `0` with carry `[t0 != 0]`.
#[inline(always)]
pub(crate) fn mul_lazy_proth(a: u128, b: u128, q_high: u64) -> u128 {
    let (a0, a1) = (a as u64, (a >> 64) as u64);
    let (b0, b1) = (b as u64, (b >> 64) as u64);

    let (t0, carry) = mac(a0, b0, 0, 0);
    let (t1, t2) = mac(a0, b1, carry, 0);
    let m0 = t0.wrapping_neg();
    let (t0, carry) = mac(m0, q_high, t1, u64::from(t0 != 0));
    let (t1, t2_carry) = adc(t2, carry);

    let (t0, carry) = mac(a1, b0, t0, 0);
    let (t1, carry) = mac(a1, b1, t1, carry);
    let t2 = t2_carry.wrapping_add(carry);
    let m1 = t0.wrapping_neg();
    let (t0, carry) = mac(m1, q_high, t1, u64::from(t0 != 0));
    let t1 = t2.wrapping_add(carry);
    ((t1 as u128) << 64) | (t0 as u128)
}

/// Montgomery square with the ranges in [`mul_lazy_proth`], taking `a = b`.
#[inline(always)]
pub(crate) fn square_lazy_proth(a: u128, q_high: u64) -> u128 {
    reduce_lazy_proth(square_product(a), q_high)
}

#[inline(always)]
fn reduce_lazy_proth([t0, t1, t2, t3]: [u64; 4], q_high: u64) -> u128 {
    let m = t0.wrapping_neg();
    let (t1, carry) = mac(m, q_high, t1, u64::from(t0 != 0));
    let (t2, carry) = adc(t2, carry);
    let t3 = t3.wrapping_add(carry);

    let m = t1.wrapping_neg();
    let (t2, carry) = mac(m, q_high, t2, u64::from(t1 != 0));
    let t3 = t3.wrapping_add(carry);
    ((t3 as u128) << 64) | (t2 as u128)
}

/// The 256-bit square `a^2` as four little-endian limbs, with the cross
/// product computed once. The upper half of a 256-bit square fits in `u128`.
#[inline(always)]
fn square_product(a: u128) -> [u64; 4] {
    let (low, high) = (u128::from(a as u64), a >> 64);
    let low_square = low * low;
    let cross = low * high;
    let (middle, carry) = adc((low_square >> 64) as u64, (cross as u64) << 1);
    let upper = high * high + (cross >> 63) + u128::from(carry);
    [
        low_square as u64,
        middle,
        upper as u64,
        (upper >> 64) as u64,
    ]
}

/// Exact integer sum of products of `u128` values, held as four unpropagated
/// columns: column `k` accumulates 64-bit partial-product words of weight
/// `2^(64 k)`. A term costs four 64x64 products and eight 128-bit additions,
/// with no carry chain between columns; [`Columns::normalize`] propagates
/// once at the end. Each term adds less than `3 * 2^64` to a column, so `2^62`
/// terms keep every column below `2^128`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Columns([u128; 4]);

impl Columns {
    #[inline(always)]
    pub(crate) fn add_product(&mut self, a: u128, b: u128) {
        let (a0, a1) = (a as u64 as u128, a >> 64);
        let (b0, b1) = (b as u64 as u128, b >> 64);
        let (p00, p01, p10, p11) = (a0 * b0, a0 * b1, a1 * b0, a1 * b1);
        let [c0, c1, c2, c3] = &mut self.0;
        *c0 += p00 as u64 as u128;
        *c1 += (p00 >> 64) + (p01 as u64 as u128) + (p10 as u64 as u128);
        *c2 += (p01 >> 64) + (p10 >> 64) + (p11 as u64 as u128);
        *c3 += p11 >> 64;
    }

    /// [`Self::add_product`] for a 64-bit `b`: two limb products, not four.
    #[inline(always)]
    pub(crate) fn add_product_u64(&mut self, a: u128, b: u64) {
        let b = u128::from(b);
        let (p0, p1) = ((a as u64 as u128) * b, (a >> 64) * b);
        let [c0, c1, c2, _] = &mut self.0;
        *c0 += p0 as u64 as u128;
        *c1 += (p0 >> 64) + (p1 as u64 as u128);
        *c2 += p1 >> 64;
    }

    /// Adds `a`, a term of at most `2^128 - 1`.
    #[inline(always)]
    pub(crate) fn add(&mut self, a: u128) {
        let [c0, c1, ..] = &mut self.0;
        *c0 += a as u64 as u128;
        *c1 += a >> 64;
    }

    /// Adds `a` when `bit` is set, without a branch.
    #[inline(always)]
    pub(crate) fn add_masked(&mut self, a: u128, bit: bool) {
        self.add(a & 0u128.wrapping_sub(u128::from(bit)));
    }

    pub(crate) fn merge(&mut self, other: Self) {
        for (mine, theirs) in self.0.iter_mut().zip(other.0) {
            *mine += theirs;
        }
    }

    /// The column sum as one integer: fewer than `2^62` terms of at most
    /// `2^256` each sum below `2^318`, so it fits the 320-bit [`Wide`].
    pub(crate) fn normalize(self) -> Wide {
        let [c0, c1, c2, c3] = self.0;
        let low_carry = (c0 >> 64) + c1;
        let mid = (low_carry >> 64) + c2;
        let high_carry = (mid >> 64) + c3;
        Wide {
            low: ((low_carry as u64 as u128) << 64) | (c0 as u64 as u128),
            high: ((high_carry as u64 as u128) << 64) | (mid as u64 as u128),
            head: (high_carry >> 64) as u64,
        }
    }
}

/// A nonnegative integer `low + high * 2^128 + head * 2^256`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Wide {
    pub(crate) low: u128,
    pub(crate) high: u128,
    pub(crate) head: u64,
}

impl Wide {
    /// `self * 2^-128 mod q`, canonical, for the modulus constants `r = R mod
    /// q` and `r2 = R^2 mod q`: `low R^-1 + high + head R`. When `high < q`,
    /// `low + high * 2^128 < q * 2^128` reduces in a single `reduce` call.
    pub(crate) fn redc(self, q: u128, neg_q_inv: u64, r: u128, r2: u128) -> u128 {
        let mut acc = if self.high < q {
            reduce(
                [
                    self.low as u64,
                    (self.low >> 64) as u64,
                    self.high as u64,
                    (self.high >> 64) as u64,
                ],
                q,
                neg_q_inv,
            )
        } else {
            let low = reduce(
                [self.low as u64, (self.low >> 64) as u64, 0, 0],
                q,
                neg_q_inv,
            );
            add(low, mul(self.high, r, q, neg_q_inv), q)
        };
        if self.head != 0 {
            acc = add(acc, mul(u128::from(self.head), r2, q, neg_q_inv), q);
        }
        acc
    }
}

/// A two's-complement 256-bit sum of signed products of a `u128` and a
/// 64-bit integer. Each product is below `2^192` in magnitude, so `2^63`
/// terms keep the sum within `(-2^255, 2^255)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SignedSum {
    low: u128,
    high: u128,
}

impl SignedSum {
    /// `a * b` as a 192-bit value `(low, high)`.
    #[inline(always)]
    fn product_u64(a: u128, b: u64) -> (u128, u128) {
        let p0 = (a as u64 as u128) * u128::from(b);
        let p1 = (a >> 64) * u128::from(b);
        let (low, carry) = p0.overflowing_add(p1 << 64);
        (low, (p1 >> 64) + u128::from(carry))
    }

    #[inline(always)]
    pub(crate) fn add_i64(&mut self, a: u128, b: i64) {
        self.add_signed(a, b.unsigned_abs(), b < 0);
    }

    /// Adds `a * magnitude`, negated when `negative`.
    #[inline(always)]
    pub(crate) fn add_signed(&mut self, a: u128, magnitude: u64, negative: bool) {
        let (low, high) = Self::product_u64(a, magnitude);
        // Branch-free conditional negation of the 256-bit product.
        let mask = 0u128.wrapping_sub(u128::from(negative));
        let (low, high) = (low ^ mask, high ^ mask);
        let (low, carry) = low.overflowing_add(mask & 1);
        let high = high.wrapping_add(u128::from(carry));
        let (sum, carry) = self.low.overflowing_add(low);
        self.low = sum;
        self.high = self.high.wrapping_add(high).wrapping_add(u128::from(carry));
    }

    pub(crate) fn merge(&mut self, other: Self) {
        let (low, carry) = self.low.overflowing_add(other.low);
        self.low = low;
        self.high = self
            .high
            .wrapping_add(other.high)
            .wrapping_add(u128::from(carry));
    }

    /// The sum as (negative, magnitude).
    pub(crate) fn magnitude(self) -> (bool, Wide) {
        let negative = self.high >> 127 == 1;
        let (low, high) = if negative {
            let (low, carry) = (!self.low).overflowing_add(1);
            (low, (!self.high).wrapping_add(u128::from(carry)))
        } else {
            (self.low, self.high)
        };
        (negative, Wide { low, high, head: 0 })
    }
}

#[cfg(test)]
mod tests {
    use super::{add, invert, mul, mul_lazy, mul_lazy_proth, neg_inverse_mod_2_64, square, Wide};
    use num_bigint::BigUint;

    fn reference_montgomery(a: u128, b: u128, q: u128) -> u128 {
        let q_big = BigUint::from(q);
        let r_inv: BigUint = BigUint::from(1u8) << 128u32;
        let inv = r_inv.modinv(&q_big).unwrap_or_default();
        let prod = (BigUint::from(a) * BigUint::from(b) * inv) % q_big;
        u128::try_from(prod).unwrap_or_default()
    }

    // keep: (c) CIOS handles 129-bit carries and unscaled operands across full modulus range
    #[test]
    fn cios_mul_handles_129_bit_carries_and_unscaled_edges() {
        for q in [
            (1u128 << 64) + 1,
            (1u128 << 118) - 5,
            (1u128 << 127) - 1,
            (1u128 << 127) + 1,
            u128::MAX - 158,
            u128::MAX,
        ] {
            let neg_q_inv = neg_inverse_mod_2_64(q as u64);
            let edges = [
                0,
                1,
                u128::from(u64::MAX),
                1u128 << 64,
                q - 1,
                q / 2,
                ((q >> 64) << 64) | u128::from(u64::MAX),
            ];
            for a in edges {
                if a >= q {
                    continue;
                }
                for b in edges.into_iter().chain([q, u128::MAX - 1, u128::MAX]) {
                    let expected = reference_montgomery(a, b, q);
                    assert_eq!(mul(a, b, q, neg_q_inv), expected);
                    assert_eq!(mul(b, a, q, neg_q_inv), expected);
                }
            }
        }
    }

    // keep: (c) lazy CIOS and Proth CIOS stay in [0, 2q) and agree with canonical reduction
    #[test]
    fn lazy_cios_preserves_range_and_residue_for_generic_and_proth() {
        let moduli = [
            ((1u128 << 64) + 1, true),
            ((18_014_398_509_481_932u128 << 64) | 1, true),
            (((1u128 << 62) - 1) << 64 | 1, true),
            ((1u128 << 118) - 5, false),
            ((1u128 << 126) - 1, false),
            ((1u128 << 127) - 1, false),
        ];
        for (q, is_proth) in moduli {
            let neg_q_inv = neg_inverse_mod_2_64(q as u64);
            let q_high = (q >> 64) as u64;
            let lazy_vals = [0, 1, u128::from(u64::MAX), q - 1, q, 2 * q - 1];
            for a in lazy_vals {
                for b in lazy_vals {
                    let fits = BigUint::from(a) * BigUint::from(b) < (BigUint::from(q) << 128);
                    if !fits {
                        continue;
                    }
                    let expected = reference_montgomery(a, b, q);
                    let got = mul_lazy(a, b, q, neg_q_inv);
                    assert!(got < 2 * q);
                    assert_eq!(got % q, expected);
                    if is_proth {
                        let got_proth = mul_lazy_proth(a, b, q_high);
                        assert!(got_proth < 2 * q);
                        assert_eq!(got_proth % q, expected);
                    }
                }
            }
            for a in [0, 1, q - 1] {
                for b in [u128::MAX - 1, u128::MAX] {
                    let expected = reference_montgomery(a, b, q);
                    let got = mul_lazy(a, b, q, neg_q_inv);
                    assert!(got < 2 * q);
                    assert_eq!(got % q, expected);
                    if is_proth {
                        let got_proth = mul_lazy_proth(a, b, q_high);
                        assert!(got_proth < 2 * q);
                        assert_eq!(got_proth % q, expected);
                    }
                }
            }
        }
    }

    // keep: (c) Montgomery inverse identity
    #[test]
    fn neg_inverse_cancels_low_limb() {
        for q_low in [1u64, 3, 0xffff_ffff_ffff_ffff, 0x1234_5678_9abc_def1] {
            assert_eq!(q_low.wrapping_mul(neg_inverse_mod_2_64(q_low)), u64::MAX);
        }
    }

    // keep: (e) Montgomery inversion rejects nonunits
    #[test]
    fn invert_rejects_shared_factor() {
        let q = 3u128 * ((1u128 << 70) + 1);
        assert_eq!(invert(0, q), None);
        assert_eq!(invert(3, q), None);
        assert_eq!(invert(1, q), Some(1));
    }

    // keep: (c) single-reduce Wide::redc matches three-product reference at q boundaries
    #[test]
    fn wide_redc_matches_reference_across_limb_edges() {
        for q in [
            (18_014_398_509_481_932u128 << 64) | 1,
            (1u128 << 118) - 5,
            u128::MAX - 158,
        ] {
            let neg_q_inv = neg_inverse_mod_2_64(q as u64);
            let r = q.wrapping_neg() % q;
            let mut r2 = add(r, r, q);
            for _ in 0..7 {
                r2 = square(r2, q, neg_q_inv);
            }
            for low in [0u128, 1, q - 1, u128::MAX] {
                for high in [0u128, 1, q - 1, q, u128::MAX] {
                    for head in [0u64, 1, u64::MAX] {
                        let wide = Wide { low, high, head };
                        let expected = add(
                            add(mul(low, 1, q, neg_q_inv), mul(high, r, q, neg_q_inv), q),
                            mul(u128::from(head), r2, q, neg_q_inv),
                            q,
                        );
                        assert_eq!(wide.redc(q, neg_q_inv, r, r2), expected);
                    }
                }
            }
        }
    }
}
