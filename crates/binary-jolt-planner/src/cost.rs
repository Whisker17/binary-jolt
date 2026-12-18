//! The grinding cost model of `scripts/binary_jolt_grinding_ledger.py` (cost model
//! version 2): calibrated grinding seconds, expected LEB128 nonce bytes, and expected
//! query bytes of a WHIR level.

use std::iter::Sum;
use std::ops::{Add, AddAssign, Mul, RangeInclusive};
use std::sync::OnceLock;

use num::bigint::BigUint;
use num::integer::Integer;
use num::{BigInt, BigRational, One, ToPrimitive, Zero};

use crate::cache::Cache;
use crate::exact::{Bytes, FIELD_BITS};

/// The largest grinding site, `MAX_GRINDING_BITS` of the ledger.
pub use binary_jolt_verifier::grinding::MAX_GRINDING_BITS as MAX_BITS;

/// Trace row exponents `log T` of the schedule domain.
pub const TRACE_EXPONENTS: RangeInclusive<u32> = 1..=32;

/// Static row exponents `b_s` of the specified layout domain.
pub const STATIC_ROW_EXPONENTS: RangeInclusive<u32> = 2..=29;

fn ratio(num: u64, den: u64) -> BigRational {
    BigRational::new(BigInt::from(num), BigInt::from(den))
}

/// Calibrated time of one grinding site of `bits` bits on 12 threads.
fn grinding_time_exact(bits: u32) -> BigRational {
    if bits == 0 {
        return BigRational::zero();
    }
    let giga = 1_000_000_000_u64;
    let call_overhead = ratio(25, giga);
    let rate = |cycles: u64| ratio(2_097_152 * giga, cycles);
    let miss = BigRational::one() - BigRational::new(BigInt::one(), BigInt::one() << bits);
    let pow2 = BigRational::from_integer(BigInt::one() << bits);
    let scalar = &call_overhead + &pow2 / rate(278_360_167);
    let vector = &call_overhead
        + BigRational::from_integer(16.into())
            / (BigRational::one() - num::pow::pow(miss.clone(), 16))
            / rate(125_054_333);
    let small = &call_overhead
        + BigRational::from_integer(2.into())
            / (BigRational::one() - num::pow::pow(miss, 2))
            / rate(125_384_833);
    let serial = scalar.min(vector).min(small);
    let pool = ratio(126_498_458, 3000 * giga)
        + (pow2 + BigRational::from_integer(192.into())) / rate(16_859_500);
    serial.min(pool)
}

/// The conditional geometric-search LEB128 mean of a `bits`-bit nonce, rounded down to
/// 128 binary places (`expected_nonce_bytes` of the ledger).
///
/// The ledger evaluates it with 160-digit decimals. This evaluates the exact mean in
/// 1024-bit fixed point with directed rounding and takes the floor of `2^128` times it,
/// asserting that the lower and upper bounds give the same floor.
#[expect(clippy::expect_used, reason = "the mean nonce length is positive")]
fn expected_nonce_bytes(bits: u32) -> Bytes {
    if bits == 0 {
        return Bytes::ZERO;
    }
    const P: u32 = 1024;
    let one = BigUint::one() << P;
    let q = &one - (BigUint::one() << (P - bits));
    // q^(2^j) for j = 0..=bits + 7, rounded down and up.
    let mut lower = vec![q.clone()];
    let mut upper = vec![q];
    for j in 0..(bits + 7) as usize {
        let lo = &lower[j];
        let hi = &upper[j];
        lower.push((lo * lo) >> P);
        upper.push((hi * hi + (&one - 1u32)) >> P);
    }
    let bound_index = (bits + 7) as usize;
    let thresholds: Vec<usize> = (1..5)
        .map(|j| 7 * j)
        .filter(|&exponent| exponent < bound_index)
        .collect();
    let floor_scaled = |powers: &[BigUint], tail: &BigUint| {
        let sum: BigInt = thresholds
            .iter()
            .map(|&i| BigInt::from(powers[i].clone()) - BigInt::from(tail.clone()))
            .sum();
        let den = BigInt::from(&one - tail);
        (BigInt::one() << FIELD_BITS) + (sum << FIELD_BITS).div_floor(&den)
    };
    let low = floor_scaled(&lower, &upper[bound_index]);
    let high = floor_scaled(&upper, &lower[bound_index]);
    assert_eq!(
        low, high,
        "nonce mean of {bits} bits is too close to a grid point"
    );
    let scaled = low.to_biguint().expect("positive mean");
    let whole = (&scaled >> FIELD_BITS).to_u64().expect("whole bytes");
    let frac = (scaled & ((BigUint::one() << FIELD_BITS) - 1u32))
        .to_u128()
        .expect("fraction below 2^128");
    Bytes::from_parts(whole, frac)
}

struct Model {
    /// Common denominator of every grinding time, in units of seconds.
    lcd: u128,
    grind: Vec<u128>,
    nonce: Vec<Bytes>,
}

#[expect(
    clippy::expect_used,
    reason = "the calibrated model tables are constants"
)]
fn model() -> &'static Model {
    static MODEL: OnceLock<Model> = OnceLock::new();
    MODEL.get_or_init(|| {
        let exact: Vec<BigRational> = (0..=MAX_BITS).map(grinding_time_exact).collect();
        let lcd = exact
            .iter()
            .fold(BigInt::one(), |acc, t| acc.lcm(t.denom()));
        let grind = exact
            .iter()
            .map(|t| {
                (t * BigRational::from_integer(lcd.clone()))
                    .to_integer()
                    .to_u128()
                    .expect("grinding units fit u128")
            })
            .collect();
        Model {
            lcd: lcd.to_u128().expect("grinding denominator fits u128"),
            grind,
            nonce: (0..=MAX_BITS).map(expected_nonce_bytes).collect(),
        }
    })
}

/// Grinding seconds as an integer count of `1 / lcd` seconds, where `lcd` is the common
/// denominator of every calibrated grinding time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Seconds(u128);

impl Seconds {
    pub const ZERO: Self = Self(0);

    /// Calibrated time of one grinding site of `bits` bits.
    pub fn grinding(bits: u32) -> Self {
        Self(model().grind[bits as usize])
    }

    pub fn to_rational(self) -> BigRational {
        BigRational::new(BigInt::from(self.0), BigInt::from(model().lcd))
    }

    /// Lowest-terms `(numerator, denominator)`.
    pub fn fraction(self) -> (u128, u128) {
        crate::exact::reduced(self.0, model().lcd)
    }
}

impl Add for Seconds {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self(self.0 + other.0)
    }
}

impl Mul<u32> for Seconds {
    type Output = Self;

    fn mul(self, count: u32) -> Self {
        Self(self.0 * u128::from(count))
    }
}

impl AddAssign for Seconds {
    fn add_assign(&mut self, other: Self) {
        self.0 += other.0;
    }
}

impl Sum for Seconds {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::ZERO, Add::add)
    }
}

/// Expected wire bytes of a `bits`-bit nonce.
pub fn nonce_bytes(bits: u32) -> Bytes {
    model().nonce[bits as usize]
}

/// `agree^count * 2^(128 - gq) <= 2^(d * count)`.
fn positions_within(d: u32, agree: u64, gq: u32, count: u64) -> bool {
    let room = i128::from(d) * i128::from(count) - i128::from(FIELD_BITS - gq);
    let Ok(room) = u64::try_from(room) else {
        return false;
    };
    let power = num::pow::pow(BigUint::from(agree), count as usize);
    power.bits() <= room || power.bits() == room + 1 && power == BigUint::one() << room
}

/// The least `Q >= 1` with `agree^Q * 2^(128 - gq) <= n^Q` on `n = 2^d` positions: the
/// position count that makes a word of agreement `agree` pass every query with
/// probability at most `2^-(128 - gq)`.
pub fn query_count(d: u32, agree: u64, gq: u32) -> u64 {
    static CACHE: OnceLock<Cache<(u32, u64, u32), u64>> = OnceLock::new();
    if agree == 0 {
        return 1;
    }
    assert!(agree < 1 << d, "agreement below the domain size");
    CACHE
        .get_or_init(Cache::new)
        .get_or_insert((d, agree, gq), || {
            // Floats only propose the start; the loops decide exactly.
            let slope = f64::from(d) - (agree as f64).log2();
            let mut count = ((f64::from(FIELD_BITS - gq) / slope) as u64)
                .saturating_sub(2)
                .max(1);
            while count > 1 && positions_within(d, agree, gq, count - 1) {
                count -= 1;
            }
            while !positions_within(d, agree, gq, count) {
                count += 1;
            }
            count
        })
}

/// `ceil` of the expected query bytes of a level on `2^d` positions with `2^k` lanes and
/// `count` queries, or of opening every position when `all` (`expected_query_bytes`
/// of `scripts/binary_jolt_grinding_ledger.py`).
#[expect(
    clippy::expect_used,
    reason = "query bytes of a level with d <= 32 fit u64"
)]
pub fn query_bytes(d: u32, k: u32, count: u64, all: bool) -> u64 {
    static CACHE: OnceLock<Cache<(u32, u32, u64), u64>> = OnceLock::new();
    if all {
        return (1_u64 << d) * (1_u64 << k) * 16;
    }
    CACHE
        .get_or_init(Cache::new)
        .get_or_insert((d, k, count), || {
            // Over the common denominator n^count = 2^(d count):
            // leaves = n (n^count - (n - 1)^count) and digests =
            // sum_h 2^(d - h) ((n - 2^h)^count - (n - 2^(h + 1))^count).
            let n = BigUint::one() << d;
            let power = |base: BigUint| num::pow::pow(base, count as usize);
            let scale = u64::from(d) * count;
            let leaves = (BigUint::one() << d) * ((BigUint::one() << scale) - power(&n - 1u32));
            let mut digests = BigUint::zero();
            let mut below = power(&n - 1u32);
            for h in 0..d {
                let next = if h + 1 == d {
                    BigUint::zero()
                } else {
                    power(&n - (BigUint::one() << (h + 1)))
                };
                digests += (&below - &next) << (d - h);
                below = next;
            }
            let total = (leaves << (k + 4)) + digests * 32u32;
            let ceil = (total + ((BigUint::one() << scale) - 1u32)) >> scale;
            ceil.to_u64().expect("query bytes fit u64")
        })
}
