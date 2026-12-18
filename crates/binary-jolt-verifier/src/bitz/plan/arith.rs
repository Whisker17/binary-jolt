//! Exact integer arithmetic for the planner: reduced rationals, Q64 fixed point and a 256-bit
//! product. No planner decision reads a float.

use serde::{Deserialize, Serialize};

use std::cmp::Ordering;

use super::PlanError;

pub(super) const fn gcd(mut a: u128, mut b: u128) -> u128 {
    if a == 0 {
        return b;
    }
    if b == 0 {
        return a;
    }
    let shift = (a | b).trailing_zeros();
    a >>= a.trailing_zeros();
    loop {
        b >>= b.trailing_zeros();
        if a > b {
            (a, b) = (b, a);
        }
        b -= a;
        if b == 0 {
            return a << shift;
        }
    }
}

pub(super) fn lcm(a: u128, b: u128) -> Option<u128> {
    a.checked_div(gcd(a, b))?.checked_mul(b)
}

/// `x * 2^shift` when it fits in 128 bits (unlike `checked_shl`, which drops high bits).
pub(super) fn shl_exact(x: u128, shift: u32) -> Option<u128> {
    if shift >= u128::BITS {
        return (x == 0).then_some(0);
    }
    x.checked_mul(1 << shift)
}

/// Ceiling of division by 2^shift, including when 2^shift exceeds u128.
pub(super) fn ceil_shift(x: u128, shift: u32) -> u128 {
    x.checked_sub(1)
        .map_or(0, |value| value.checked_shr(shift).unwrap_or(0) + 1)
}

/// The full product `a*b` as `(high, low)` 128-bit halves.
pub(super) fn wide_mul(a: u128, b: u128) -> (u128, u128) {
    const MASK: u128 = u64::MAX as u128;
    let (a1, a0) = (a >> 64, a & MASK);
    let (b1, b0) = (b >> 64, b & MASK);
    let low = a0 * b0;
    let cross_a = a1 * b0;
    let cross_b = a0 * b1;
    let (cross, cross_carry) = cross_a.overflowing_add(cross_b);
    let (low, low_carry) = low.overflowing_add(cross << 64);
    let high = a1 * b1 + (cross >> 64) + (u128::from(cross_carry) << 64) + u128::from(low_carry);
    (high, low)
}

/// A nonnegative rational in lowest terms with a nonzero denominator, so the derived
/// equality is value equality.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ratio {
    num: u128,
    den: u128,
}

impl Ratio {
    /// Constructs a reduced ratio with a nonzero denominator.
    pub const fn new(num: u128, den: u128) -> Result<Self, PlanError> {
        if den == 0 {
            return Err(PlanError::Overflow);
        }
        let g = gcd(num, den);
        if g == 1 {
            return Ok(Self { num, den });
        }
        if num <= u64::MAX as u128 && den <= u64::MAX as u128 {
            let g64 = g as u64;
            return Ok(Self {
                num: (num as u64 / g64) as u128,
                den: (den as u64 / g64) as u128,
            });
        }
        Ok(Self {
            num: num / g,
            den: den / g,
        })
    }

    /// Adding an integer preserves the reduced denominator.
    pub(super) fn checked_add_integer(self, value: u128) -> Result<Self, PlanError> {
        let num = value
            .checked_mul(self.den)
            .and_then(|product| self.num.checked_add(product))
            .ok_or(PlanError::Overflow)?;
        Ok(Self { num, den: self.den })
    }

    pub(super) const fn integer(value: u128) -> Self {
        Self { num: value, den: 1 }
    }

    pub const fn numerator(self) -> u128 {
        self.num
    }

    pub const fn denominator(self) -> u128 {
        self.den
    }
}

impl Ord for Ratio {
    fn cmp(&self, other: &Self) -> Ordering {
        wide_mul(self.num, other.den).cmp(&wide_mul(other.num, self.den))
    }
}

impl PartialOrd for Ratio {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// An unsigned Q64 fixed-point value `raw / 2^64`. Every operation rounds down.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Q64(pub u128);

impl Q64 {
    pub const ONE: Self = Self(1 << 64);

    pub fn from_int(value: u64) -> Self {
        Self(u128::from(value) << 64)
    }

    pub fn add(self, other: Self) -> Result<Self, PlanError> {
        self.0
            .checked_add(other.0)
            .map(Self)
            .ok_or(PlanError::Overflow)
    }

    pub fn sub(self, other: Self) -> Result<Self, PlanError> {
        self.0
            .checked_sub(other.0)
            .map(Self)
            .ok_or(PlanError::Overflow)
    }

    pub fn mul(self, other: Self) -> Result<Self, PlanError> {
        let (high, low) = wide_mul(self.0, other.0);
        if high >> 64 != 0 {
            return Err(PlanError::Overflow);
        }
        Ok(Self((high << 64) | (low >> 64)))
    }

    /// `self * num / den`.
    pub fn scale(self, num: u64, den: u64) -> Result<Self, PlanError> {
        self.0
            .checked_mul(u128::from(num))
            .and_then(|x| x.checked_div(u128::from(den)))
            .map(Self)
            .ok_or(PlanError::Overflow)
    }

    pub fn ceil(self) -> Result<u64, PlanError> {
        u64::try_from(self.0.div_ceil(1 << 64)).map_err(|_| PlanError::Overflow)
    }
}
