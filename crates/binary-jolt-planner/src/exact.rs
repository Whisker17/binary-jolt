//! Exact number types of the planner: dyadic errors, bytes over `2^128`, and grinding
//! seconds in units of one common denominator.

use std::cmp::Ordering;
use std::iter::Sum;
use std::ops::{Add, AddAssign, Mul};

use num::bigint::BigUint;
use num::integer::Integer;
use num::{BigInt, BigRational, One, Zero};

/// `2^128`, the field size `q` of F128.
pub const FIELD_BITS: u32 = 128;
/// Bytes of one F128 symbol.
pub const SYMBOL_BYTES: u32 = FIELD_BITS / 8;

/// A non-negative dyadic rational `num / 2^exp`, kept in lowest terms.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Dyadic {
    num: BigUint,
    exp: u64,
}

impl Dyadic {
    pub fn new(num: BigUint, exp: u64) -> Self {
        if num.is_zero() {
            return Self { num, exp: 0 };
        }
        let shift = num.trailing_zeros().unwrap_or(0).min(exp);
        Self {
            num: num >> shift,
            exp: exp - shift,
        }
    }

    pub fn zero() -> Self {
        Self {
            num: BigUint::zero(),
            exp: 0,
        }
    }

    /// `units / q`.
    pub fn units(units: impl Into<BigUint>) -> Self {
        Self::new(units.into(), u64::from(FIELD_BITS))
    }

    pub fn num(&self) -> &BigUint {
        &self.num
    }

    pub fn exp(&self) -> u64 {
        self.exp
    }

    pub fn is_zero(&self) -> bool {
        self.num.is_zero()
    }

    /// `self / 2^bits`.
    pub fn shr(&self, bits: u64) -> Self {
        Self::new(self.num.clone(), self.exp + bits)
    }

    /// `self^power`.
    #[expect(clippy::expect_used, reason = "powers are query counts below 2^32")]
    pub fn pow(&self, power: u64) -> Self {
        let power32 = u32::try_from(power).expect("dyadic power fits u32");
        Self::new(
            num::pow::pow(self.num.clone(), power32 as usize),
            self.exp * power,
        )
    }

    /// `self * 2^exp` when that is an integer, else its ceiling.
    pub fn ceil_scaled(&self, exp: u64) -> BigUint {
        if self.exp <= exp {
            &self.num << (exp - self.exp)
        } else {
            let shift = self.exp - exp;
            (&self.num + ((BigUint::one() << shift) - 1u32)) >> shift
        }
    }

    /// Least multiple of 2^-exp no smaller than this bound.
    pub fn ceil_at(&self, exp: u64) -> Self {
        Self::new(self.ceil_scaled(exp), exp)
    }

    /// `self / 2^bits <= 2^-128`.
    pub fn filtered_within_target(&self, bits: u32) -> bool {
        *self <= Self::new(BigUint::one() << bits, u64::from(FIELD_BITS))
    }

    pub fn to_rational(&self) -> BigRational {
        BigRational::new(
            BigInt::from(self.num.clone()),
            BigInt::from(BigUint::one() << self.exp),
        )
    }
}

impl Ord for Dyadic {
    fn cmp(&self, other: &Self) -> Ordering {
        let top = self.exp.max(other.exp);
        (&self.num << (top - self.exp)).cmp(&(&other.num << (top - other.exp)))
    }
}

impl PartialOrd for Dyadic {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Add for &Dyadic {
    type Output = Dyadic;

    fn add(self, other: &Dyadic) -> Dyadic {
        let top = self.exp.max(other.exp);
        Dyadic::new(
            (&self.num << (top - self.exp)) + (&other.num << (top - other.exp)),
            top,
        )
    }
}

impl Mul for &Dyadic {
    type Output = Dyadic;

    fn mul(self, other: &Dyadic) -> Dyadic {
        Dyadic::new(&self.num * &other.num, self.exp + other.exp)
    }
}

/// The least `g >= 0` with `error * 2^-g <= 2^-128`, as `bits_for` of the ledger
/// computes it: the bit length of `ceil(error * 2^128) - 1`.
#[expect(clippy::expect_used, reason = "a bit count fits u32")]
pub fn bits_for(error: &Dyadic) -> u32 {
    let scaled = error.ceil_scaled(u64::from(FIELD_BITS));
    if scaled.is_zero() {
        // Python's (-1).bit_length() is 1; no phase error is zero.
        return 1;
    }
    u32::try_from((scaled - 1u32).bits()).expect("bit count fits u32")
}

#[cfg(test)]
mod tests {
    use super::{bits_for, Dyadic};
    use binary_jolt_verifier::grinding::{phase_bits, MAX_GRINDING_BITS};

    // keep: (c) exact and integer phase prices agree with independent ledger values
    #[test]
    fn planner_exact_bits_agree_with_grind_bits_for_loss() {
        // Exact ceil(log2(loss)) at (2^k - 1, 2^k, 2^k + 1) / 2^128.
        let neighbors = (2..=MAX_GRINDING_BITS).flat_map(|k| {
            let power = 1_u64 << k;
            [(power - 1, k), (power, k), (power + 1, k + 1)]
        });
        for (loss, python_bits) in [(1, 0), (2, 1)].into_iter().chain(neighbors) {
            if loss > 1_u64 << MAX_GRINDING_BITS {
                break;
            }
            let integer_bits = phase_bits(loss).map(|bits| bits.map_or(0, |b| u32::from(b.get())));
            assert_eq!(integer_bits, Ok(python_bits), "integer loss {loss}");
            assert_eq!(
                bits_for(&Dyadic::units(loss)),
                python_bits,
                "exact loss {loss}"
            );
        }
    }
}

/// Opening bytes: an integer part and a fraction over `2^128`. Every byte count of the
/// ledger (integers plus expected nonce bytes) has this form.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Bytes {
    whole: u64,
    frac: u128,
}

impl Bytes {
    pub const ZERO: Self = Self { whole: 0, frac: 0 };

    pub const fn whole(whole: u64) -> Self {
        Self { whole, frac: 0 }
    }

    pub const fn from_parts(whole: u64, frac: u128) -> Self {
        Self { whole, frac }
    }

    /// `self * 2^128` as an integer.
    pub fn scaled(self) -> BigUint {
        (BigUint::from(self.whole) << FIELD_BITS) + self.frac
    }

    /// Lowest-terms `(numerator, denominator)`.
    pub fn fraction(self) -> (BigUint, BigUint) {
        let scaled = self.scaled();
        let shift = scaled
            .trailing_zeros()
            .unwrap_or(0)
            .min(u64::from(FIELD_BITS));
        (
            scaled >> shift,
            BigUint::one() << (u64::from(FIELD_BITS) - shift),
        )
    }

    /// `self - other`, or `None` when negative.
    pub fn checked_sub(self, other: Self) -> Option<Self> {
        let (frac, borrow) = self.frac.overflowing_sub(other.frac);
        let whole = self
            .whole
            .checked_sub(other.whole)?
            .checked_sub(u64::from(borrow))?;
        Some(Self { whole, frac })
    }

    pub fn to_rational(self) -> BigRational {
        BigRational::new(
            BigInt::from(self.scaled()),
            BigInt::from(BigUint::one() << FIELD_BITS),
        )
    }
}

impl Add for Bytes {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        let (frac, carry) = self.frac.overflowing_add(other.frac);
        Self {
            whole: self.whole + other.whole + u64::from(carry),
            frac,
        }
    }
}

impl AddAssign for Bytes {
    fn add_assign(&mut self, other: Self) {
        *self = *self + other;
    }
}

impl Sum for Bytes {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::ZERO, Add::add)
    }
}

/// Lowest-terms `(numerator, denominator)` of `num / den`.
pub fn reduced(num: u128, den: u128) -> (u128, u128) {
    let g = num.gcd(&den);
    (num / g, den / g)
}
