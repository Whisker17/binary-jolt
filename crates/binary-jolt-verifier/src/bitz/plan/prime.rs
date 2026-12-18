//! P3 prime source and P4 exact-q grinding, with the expected-grind pricing
//! P3 and P5 use before q exists.

use serde::{Deserialize, Serialize};

use super::arith::{ceil_shift, shl_exact, Ratio};
use super::tables::{INTERVALS, INTERVAL_EIGHTHS, PROTH_PRIMES};
use super::PlanError;
use crate::grinding::policy::BITZ_PRIME_MAX_BITS;
use num_bigint::BigUint;

/// A version-published fixed prime `q0 = k*2^64 + 1` with its Proth witness.
#[derive(Clone, Copy, Debug)]
pub(super) struct ProthPrime {
    pub k: u64,
    pub witness: u8,
}

impl ProthPrime {
    pub const fn q0(self) -> u128 {
        ((self.k as u128) << 64) | 1
    }
}

/// Generated constants of one sampling interval `[L,U)`: `floor(P_lower)`, with `P_lower` a lower
/// bound on its prime count, and in Q64 the expected candidate count `((U-L)/2)/P_lower` and
/// expected squeezes per base.
#[derive(Clone, Copy, Debug)]
pub(super) struct IntervalConstants {
    pub prime_count_floor: u128,
    pub candidates_q64: u128,
    pub base_draws_q64: u128,
}

/// The P3 decision for the schedule's largest row exponent `r_max`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PrimeSource {
    /// `D < 127 - r_max`: the fixed prime `q0(r_max)`; no sampler, projection grind or
    /// primality test.
    Fixed { r_max: u8, q0: u128, witness: u8 },
    /// Sample q from `[low, high)`, `high = 2^(128-r_max)`, `low = (eighths/8) high`; the
    /// projection grinds `projection_grind` bits.
    Sampled {
        r_max: u8,
        eighths: u8,
        low: u128,
        high: u128,
        projection_grind: u8,
    },
}

/// The post-q Fq challenge sites of P4: the joint draw `tau||eta` (coefficient `m+1` with
/// guards, `m` without), `m` normalized outer rounds (quotient degree 2),
/// `lambda` (1) and `n` inner rounds (2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FqSites {
    pub joint: u64,
    pub outer_rounds: u64,
    pub inner_rounds: u64,
}

/// P4 grind bits of each Fq site for the actual q.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FqGrind {
    pub joint: u8,
    pub outer: u8,
    pub lambda: u8,
    pub inner: u8,
}

impl FqSites {
    pub(crate) fn new(log_records: u8, log_N: u8, guards: bool) -> Self {
        let m = u64::from(log_records);
        Self {
            joint: m + u64::from(guards),
            outer_rounds: m,
            inner_rounds: u64::from(log_N),
        }
    }

    /// `(coefficient, count)` of every site, in transcript order.
    pub fn sites(self) -> [(u64, u64); 4] {
        [
            (self.joint, 1),
            (2, self.outer_rounds),
            (1, 1),
            (2, self.inner_rounds),
        ]
    }

    /// Loss, multiplicity and live bits of every P4 site, in transcript order.
    pub fn priced(self, grind: FqGrind) -> [(u64, u64, u8); 4] {
        let [joint, outer, lambda, inner] = self.sites();
        [
            (joint.0, joint.1, grind.joint),
            (outer.0, outer.1, grind.outer),
            (lambda.0, lambda.1, grind.lambda),
            (inner.0, inner.1, grind.inner),
        ]
    }

    /// P4 geometry used by a candidate of the admitted-domain projection.
    #[cfg(feature = "test-utils")]
    pub fn for_geometry(log_records: u8, log_bits: u8, guards: bool) -> Self {
        Self::new(log_records, log_bits, guards)
    }

    /// P4 for a prime q >= 1.
    fn grind(self, q: u128) -> Result<FqGrind, PlanError> {
        Ok(FqGrind {
            joint: exact_q_grind(self.joint, q)?,
            outer: exact_q_grind(2, q)?,
            lambda: exact_q_grind(1, q)?,
            inner: exact_q_grind(2, q)?,
        })
    }

    /// Grind work `sum count * 2^g(q0)` at a fixed prime: P3's sum over every site, so a site
    /// with `g = 0` (the joint draw when `m = 0` without guards) counts 1, as in
    /// [`Self::expected_work`].
    fn fixed_work(self, q0: u128) -> Result<u128, PlanError> {
        self.sites().iter().try_fold(0u128, |acc, &(c, count)| {
            let g = exact_q_grind(c, q0)?;
            shl_exact(u128::from(count), u32::from(g))
                .and_then(|work| acc.checked_add(work))
                .ok_or(PlanError::Overflow)
        })
    }

    /// `sum count * E[2^g(q)]` for q uniform on `[L,U)`, `U = 2^(128-r)`, `L = (eighths/8) U`.
    ///
    /// Every boundary that matters is a multiple of `2^e`, `e = 127 - r - max(2, bitlen c)`:
    /// the threshold `c*2^(128-g)` of grind g exceeds `L >= 2^(126-r)` only if
    /// `128 - g >= 127 - r - bitlen(c)`, and `L`, `U` are multiples of `2^(125-r)`. The sum is
    /// therefore exact over the integers in units of `2^e`.
    pub(super) fn expected_work(self, r: u8, eighths: u8) -> Result<Ratio, PlanError> {
        let width = self
            .sites()
            .iter()
            .map(|&(c, _)| c.bit_width())
            .max()
            .unwrap_or(0);
        let unit = 127 - u32::from(r) - width.max(2);
        let high = 1u128 << (128 - u32::from(r) - unit);
        let low = high / 8 * u128::from(eighths);
        // Below `2^unit` the threshold is at most L (see above), so it reads as zero; past
        // 128 bits it exceeds U, so it saturates.
        let threshold = |c: u64, g: u32| -> u128 {
            (128 - unit).checked_sub(g).map_or(0, |shift| {
                shl_exact(u128::from(c), shift).unwrap_or(u128::MAX)
            })
        };
        let mut total = 0u128;
        let two_rounds = u128::from(self.outer_rounds) + u128::from(self.inner_rounds);
        for (c, count) in [(self.joint, 1u128), (1, 1u128), (2, two_rounds)] {
            if count == 0 {
                continue;
            }
            let mut site = 0u128;
            let mut top = high;
            // For c > 0 and g < r + bitlen(c), threshold(c, g) >= high, so (a, b) is empty.
            let g_start = if c == 0 {
                0
            } else {
                u32::from(r) + c.bit_width()
            };
            for g in g_start..=128u32 {
                let bound = threshold(c, g);
                let (a, b) = (low.max(bound), high.min(top));
                if b > a {
                    site = shl_exact(b - a, g)
                        .and_then(|x| site.checked_add(x))
                        .ok_or(PlanError::Overflow)?;
                }
                if bound <= low {
                    break;
                }
                top = bound;
            }
            total = site
                .checked_mul(count)
                .and_then(|x| total.checked_add(x))
                .ok_or(PlanError::Overflow)?;
        }
        Ratio::new(total, high - low)
    }
}

/// P4: the least `g >= 0` with `2^g q >= 2^128 c`. It exists below 256 for every `q >= 1`.
pub(super) fn exact_q_grind(c: u64, q: u128) -> Result<u8, PlanError> {
    if c == 0 {
        return Ok(0);
    }
    if q == 0 {
        return Err(PlanError::Overflow);
    }
    let c = u128::from(c);
    let fits = |g: u32| match 128u32.checked_sub(g) {
        Some(_) => minimum_modulus(c, g).is_some_and(|need| q >= need),
        None => shl_exact(q, g - 128).is_none_or(|scaled| scaled >= c),
    };
    let est = (128u32 + c.ilog2()).saturating_sub(q.ilog2());
    let g = if fits(est) { est } else { est + 1 };
    u8::try_from(g)
        .ok()
        .filter(|&g| fits(u32::from(g)))
        .ok_or(PlanError::Overflow)
}

fn minimum_modulus(loss: u128, bits: u32) -> Option<u128> {
    128u32
        .checked_sub(bits)
        .and_then(|shift| shl_exact(loss, shift))
}

fn projection_prime_count(r_max: u8, eighths: u8) -> Result<u128, PlanError> {
    let index = usize::from(r_max)
        .checked_sub(1)
        .ok_or(PlanError::Overflow)?;
    INTERVALS
        .get(index)
        .and_then(|row| {
            INTERVAL_EIGHTHS
                .iter()
                .zip(row)
                .find_map(|(&e, constants)| (e == eighths).then_some(constants.prime_count_floor))
        })
        .ok_or(PlanError::Overflow)
}

impl PrimeSource {
    pub const fn r_max(self) -> u8 {
        match self {
            Self::Fixed { r_max, .. } | Self::Sampled { r_max, .. } => r_max,
        }
    }

    /// P3 for `r_max`, with the expected grinding work that P5 ranks after bytes and work.
    pub(super) fn choose(
        defect_bits: u32,
        r_max: u8,
        sites: FqSites,
    ) -> Result<(Self, Ratio), PlanError> {
        let index = usize::from(r_max)
            .checked_sub(1)
            .ok_or(PlanError::Overflow)?;
        let proth = *PROTH_PRIMES.get(index).ok_or(PlanError::Overflow)?;
        let q0 = proth.q0();
        if q0.checked_ilog2().is_some_and(|bits| defect_bits < bits) {
            let source = Self::Fixed {
                r_max,
                q0,
                witness: proth.witness,
            };
            return Ok((source, Ratio::integer(sites.fixed_work(q0)?)));
        }
        let row = INTERVALS.get(index).ok_or(PlanError::Overflow)?;
        let high = 1u128 << (128 - u32::from(r_max));
        let mut best: Option<(Ratio, Self)> = None;
        for (&eighths, constants) in INTERVAL_EIGHTHS.iter().zip(row) {
            let low = high / 8 * u128::from(eighths);
            let projection_grind =
                projection_grind(defect_bits, r_max, eighths, constants.prime_count_floor)?;
            let expected = sites.expected_work(r_max, eighths)?;
            let projection = if projection_grind == 0 {
                0
            } else {
                shl_exact(1, u32::from(projection_grind)).ok_or(PlanError::Overflow)?
            };
            let work = expected.checked_add_integer(projection)?;
            if best.is_none_or(|(least, _)| work < least) {
                let source = Self::Sampled {
                    r_max,
                    eighths,
                    low,
                    high,
                    projection_grind,
                };
                best = Some((work, source));
            }
        }
        best.map(|(work, source)| (source, work))
            .ok_or(PlanError::Overflow)
    }

    /// A P3 choice that could survive P5's prime gate for this geometry.
    #[cfg(feature = "test-utils")]
    pub fn domain_candidate(
        defect_bits: u32,
        r_max: u8,
        sites: FqSites,
    ) -> Result<Option<Self>, PlanError> {
        let (source, _) = Self::choose(defect_bits, r_max, sites)?;
        Ok(source.admissible(sites)?.then_some(source))
    }

    /// Least odd q in each constant-P4-price interval. Composites are included
    /// in the envelope because the upper bound decreases throughout an interval.
    pub fn price_interval_starts(self, sites: FqSites) -> Result<Vec<u128>, PlanError> {
        let (low, high) = match self {
            Self::Fixed { q0, .. } => return Ok(vec![q0]),
            Self::Sampled { low, high, .. } => (low, high),
        };
        let mut q = low | 1;
        let mut starts = Vec::new();
        while q < high {
            starts.push(q);
            let grind = self.fq_grind(sites, q)?;
            let next = sites
                .priced(grind)
                .into_iter()
                .filter(|&(loss, count, bits)| loss != 0 && count != 0 && bits > 0)
                .filter_map(|(loss, _, bits)| {
                    minimum_modulus(u128::from(loss), u32::from(bits - 1))
                })
                .map(|boundary| boundary | 1)
                .filter(|&boundary| boundary > q)
                .min();
            let Some(next) = next else { break };
            q = next;
        }
        Ok(starts)
    }

    pub(crate) fn projection_requirement(self, defect_bits: u32) -> Result<u8, PlanError> {
        let Self::Sampled { r_max, eighths, .. } = self else {
            return Ok(0);
        };
        projection_grind(
            defect_bits,
            r_max,
            eighths,
            projection_prime_count(r_max, eighths)?,
        )
    }

    /// Inputs to the sampled projection error (P3).
    #[cfg(feature = "test-utils")]
    pub fn projection_error_counts(
        self,
        defect_bits: u32,
    ) -> Result<Option<(u32, u128)>, PlanError> {
        let Self::Sampled { r_max, eighths, .. } = self else {
            return Ok(None);
        };
        Ok(Some((
            bad_prime_count(defect_bits, r_max, eighths)?,
            projection_prime_count(r_max, eighths)?,
        )))
    }

    /// P4 grind bits for the bound q, which must be this source's prime.
    pub fn fq_grind(self, sites: FqSites, q: u128) -> Result<FqGrind, PlanError> {
        let admitted = match self {
            Self::Fixed { q0, .. } => q == q0,
            Self::Sampled { low, high, .. } => (low..high).contains(&q),
        };
        if admitted {
            sites.grind(q)
        } else {
            Err(PlanError::PrimeOutsideSource)
        }
    }

    /// The smallest admitted q needs the most Fq bits. The projection and every present
    /// Fq site must meet the BitZ prime policy before P5 considers this source's schedules.
    pub fn admissible(self, sites: FqSites) -> Result<bool, PlanError> {
        let (q, projection_bits) = match self {
            Self::Fixed { q0, .. } => (q0, 0),
            Self::Sampled {
                low,
                projection_grind,
                ..
            } => (low, u32::from(projection_grind)),
        };
        if projection_bits > BITZ_PRIME_MAX_BITS {
            return Ok(false);
        }
        for (coefficient, count) in sites.sites() {
            if count != 0 && u32::from(exact_q_grind(coefficient, q)?) > BITZ_PRIME_MAX_BITS {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

/// Whether `(eighths · 2^low_shift)^k < 2^defect_bits`.
fn below_defect(defect_bits: u32, low_shift: u8, eighths: u8, k: u32) -> bool {
    let Some(room) = u64::from(defect_bits).checked_sub(u64::from(k) * u64::from(low_shift)) else {
        return false;
    };
    let base = u128::from(eighths);
    if let Some(power) = base.checked_pow(k) {
        return u64::from(power.bit_width()) <= room;
    }
    // The small power overflowed. Bound its bit length before allocating the
    // exact power. For powers of two the lower bound is exact.
    let width = u64::from(base.bit_width());
    let k_wide = u64::from(k);
    let min_bits = (width - 1) * k_wide + 1;
    if room < min_bits {
        return false;
    }
    if base.is_power_of_two() || room >= width * k_wide {
        return true;
    }
    BigUint::from(eighths).pow(k).bits() <= room
}

/// Largest count of primes at least L whose product can be below the defect bound.
fn bad_prime_count(defect_bits: u32, r: u8, eighths: u8) -> Result<u32, PlanError> {
    let low_shift = 125u8.checked_sub(r).ok_or(PlanError::Overflow)?;
    let bound_bits = low_shift.checked_ilog2().ok_or(PlanError::Overflow)?;
    let mut high = defect_bits >> bound_bits;
    let mut low = 0;
    while low < high {
        let mid = low + (high - low).div_ceil(2);
        if below_defect(defect_bits, low_shift, eighths, mid) {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    Ok(low)
}

/// The projection grind includes the composite acceptance bound
/// `4096 * 4^-70 = 2^-128`. For `g <= 128`, the joint
/// inequality is equivalent to `k * 2^(128-g) <= P - ceil(P / 2^g)`,
/// where `P = floor(P_lower)`. This form fits in u128.
pub(super) fn projection_grind(
    defect_bits: u32,
    r: u8,
    eighths: u8,
    prime_count_floor: u128,
) -> Result<u8, PlanError> {
    let bad = bad_prime_count(defect_bits, r, eighths)?;
    if bad == 0 {
        return Ok(0);
    }
    let bad = u128::from(bad);
    (0..=128u8)
        .find(|&g| {
            let composite = ceil_shift(prime_count_floor, u32::from(g));
            let available = prime_count_floor - composite;
            shl_exact(bad, 128 - u32::from(g)).is_some_and(|need| available >= need)
        })
        .ok_or(PlanError::Overflow)
}

#[cfg(test)]
mod tests {
    use num_bigint::BigUint;

    use super::{
        bad_prime_count, below_defect, projection_grind, PlanError, INTERVALS, INTERVAL_EIGHTHS,
    };

    // keep: (c) Adding a whole grind cost preserves the normalized rational.
    #[test]
    #[expect(clippy::unwrap_used, reason = "the test uses positive denominators")]
    fn whole_grind_cost_matches_normalization() {
        use super::Ratio;

        for den in [1, 2, 3, 7, u128::MAX / 23, u128::MAX] {
            for num in [0, 1, den - 1, den, u128::MAX] {
                let reduced = Ratio::new(num, den).unwrap();
                for addend in [0, 1, 2, den, u128::MAX] {
                    let den = reduced.denominator();
                    let expected = addend
                        .checked_mul(den)
                        .and_then(|product| reduced.numerator().checked_add(product))
                        .ok_or(PlanError::Overflow)
                        .and_then(|sum| Ratio::new(sum, den));
                    assert_eq!(reduced.checked_add_integer(addend), expected);
                }
            }
        }
    }

    // keep: (c) Projection's power-of-two ceiling matches arithmetic at divisor boundaries.
    #[test]
    fn projection_ceiling_matches_division() {
        use super::ceil_shift;

        for shift in 0..u128::BITS {
            let divisor = 1_u128 << shift;
            for value in [0, 1, divisor - 1, divisor, divisor + 1, u128::MAX] {
                assert_eq!(ceil_shift(value, shift), value.div_ceil(divisor));
            }
        }
        assert_eq!(ceil_shift(0, u128::BITS), 0);
        assert_eq!(ceil_shift(u128::MAX, u128::BITS), 1);
    }

    // keep: (c) Projection uses a strict defect-bound inequality
    #[test]
    fn projection_excludes_a_product_equal_to_the_defect_bound() {
        let difficulty = INTERVALS
            .get(9)
            .and_then(|row| row.first())
            .map(|interval| projection_grind(232, 10, 2, interval.prime_count_floor));
        assert_eq!(bad_prime_count(116, 10, 2), Ok(0));
        assert_eq!(bad_prime_count(232, 10, 2), Ok(1));
        assert_eq!(difficulty, Some(Ok(17)));
        assert_eq!(bad_prime_count(233, 10, 2), Ok(2));
    }

    // keep: (c) Projection grinding accounts for composite acceptance
    #[test]
    fn joint_projection_grind_accounts_for_composite_acceptance_at_a_tie() {
        let tied = 1_u128 << 108;
        let joint_floor = u128::MAX / ((1_u128 << 20) - 1) + 1;
        let grind = |floor| projection_grind(232, 10, 2, floor);
        assert_eq!(grind(tied), Ok(21));
        assert_eq!(grind(joint_floor - 1), Ok(21));
        assert_eq!(grind(joint_floor), Ok(20));
        assert_eq!(projection_grind(116, 10, 2, tied), Ok(0));
    }

    // keep: (c) Bad-prime counts stay valid beyond machine-word powers
    #[test]
    fn projection_counts_all_bad_primes_after_small_power_overflow() {
        for (eighths, expected) in INTERVAL_EIGHTHS
            .into_iter()
            .zip([8738, 8695, 8665, 8642, 8624])
        {
            assert_eq!(bad_prime_count(1 << 20, 6, eighths), Ok(expected));
        }
    }

    // keep: (c) Projection comparison agrees with arbitrary-precision powers
    #[test]
    fn projection_comparison_matches_full_integer_power() {
        for r in 6..=13 {
            let shift = 125 - r;
            for eighths in INTERVAL_EIGHTHS {
                let lower = BigUint::from(eighths) << usize::from(shift);
                for defect in [
                    0, 1, 127, 128, 129, 255, 256, 257, 511, 512, 513, 514, 544, 800, 1023, 1024,
                    1025, 8191, 8192, 8193, 16383, 16384, 16385,
                ] {
                    let bound = BigUint::from(1u8) << defect as usize;
                    for k in 0..=defect / u32::from(shift) + 1 {
                        assert_eq!(
                            below_defect(defect, shift, eighths, k),
                            lower.pow(k) < bound,
                            "D={defect} r={r} e={eighths} k={k}",
                        );
                    }
                }
                for k in [127, 128, 8192, 8738, 8739] {
                    let power = lower.pow(k);
                    let boundary = power.bits() as u32;
                    for defect in [boundary - 1, boundary, boundary + 1] {
                        assert_eq!(
                            below_defect(defect, shift, eighths, k),
                            power < BigUint::from(1u8) << defect as usize,
                            "D={defect} r={r} e={eighths} k={k}",
                        );
                    }
                }
            }
        }
    }

    // keep: (c) Maximum defect exponent agrees with a closed-form bound
    #[test]
    fn projection_comparison_at_maximum_defect_exponent() {
        let k = u32::MAX / 120;
        assert_eq!(bad_prime_count(u32::MAX, 6, 2), Ok(k));
        assert!(below_defect(u32::MAX, 119, 2, k));
        assert!(!below_defect(u32::MAX, 119, 2, k + 1));
    }

    // keep: (c) Closed-form grind and pruned expected-work loop match exhaustive definitions
    #[test]
    #[expect(clippy::unwrap_used, reason = "bounded test shifts never overflow")]
    fn fast_grind_and_expected_work_match_reference() {
        use super::{exact_q_grind, minimum_modulus, shl_exact, FqSites, Ratio};
        for c in [0, 1, 2, 3, 7, 15, 31, 63, 64, 65, 1 << 32, u64::MAX] {
            for q in [
                0,
                1,
                2,
                3,
                1 << 64,
                (1u128 << 116) - 1,
                1u128 << 116,
                (1u128 << 127) - 1,
                1u128 << 127,
                u128::MAX,
            ] {
                let reference = (0..=u8::MAX)
                    .find(|&g| {
                        let g = u32::from(g);
                        match 128u32.checked_sub(g) {
                            Some(_) => {
                                minimum_modulus(u128::from(c), g).is_some_and(|need| q >= need)
                            }
                            None => shl_exact(q, g - 128).is_none_or(|s| s >= u128::from(c)),
                        }
                    })
                    .ok_or(PlanError::Overflow);
                assert_eq!(exact_q_grind(c, q), reference, "c={c} q={q}");
            }
        }
        for r in 1..=12u8 {
            for eighths in INTERVAL_EIGHTHS {
                for (m, n, guards) in [
                    (0, 1, false),
                    (1, 10, true),
                    (15, 26, false),
                    (26, 36, true),
                ] {
                    let sites = FqSites::new(m, n, guards);
                    let width = sites
                        .sites()
                        .iter()
                        .map(|&(c, _)| c.bit_width())
                        .max()
                        .unwrap_or(0);
                    let unit = 127 - u32::from(r) - width.max(2);
                    let high = 1u128 << (128 - u32::from(r) - unit);
                    let low = high / 8 * u128::from(eighths);
                    let mut total = 0u128;
                    for (c, count) in sites.sites() {
                        let mut site = 0u128;
                        let mut top = high;
                        for g in 0..=128u32 {
                            let bound = (128 - unit).checked_sub(g).map_or(0, |shift| {
                                shl_exact(u128::from(c), shift).unwrap_or(u128::MAX)
                            });
                            let (a, b) = (low.max(bound), high.min(top));
                            if b > a {
                                site += shl_exact(b - a, g).unwrap();
                            }
                            if bound <= low {
                                break;
                            }
                            top = bound;
                        }
                        total += site * u128::from(count);
                    }
                    assert_eq!(
                        sites.expected_work(r, eighths),
                        Ratio::new(total, high - low),
                        "r={r} e={eighths} m={m} n={n} g={guards}"
                    );
                }
            }
        }
    }
}
