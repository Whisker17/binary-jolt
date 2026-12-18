//! Primality primitives for the BitZ prime sampler: trial
//! division by every prime up to 257 and the strong-probable-prime
//! (Miller-Rabin) test to one base. Both are pure; the sampler chooses
//! candidates and bases from its transcript.

use crate::field::{Modulus, ModulusError};
use crate::montgomery::neg_inverse_mod_2_64;
use std::num::NonZeroU64;
use thiserror::Error;

/// Largest trial divisor; the prime sampler fixes it at 257.
pub const TRIAL_DIVISION_BOUND: u32 = 257;

/// Every prime at most [`TRIAL_DIVISION_BOUND`], in increasing order.
pub const SMALL_PRIMES: [u32; 55] = [
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
    101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193,
    197, 199, 211, 223, 227, 229, 233, 239, 241, 251, 257,
];

#[expect(
    clippy::indexing_slicing,
    reason = "both tables have the same statically bounded length"
)]
const TRIAL_DIVISORS: [(NonZeroU64, u64); SMALL_PRIMES.len()] = {
    let mut divisors = [(NonZeroU64::MIN, 0); SMALL_PRIMES.len()];
    let mut index = 0;
    while index < SMALL_PRIMES.len() {
        let prime = NonZeroU64::new(SMALL_PRIMES[index] as u64).expect("nonzero trial divisor");
        let radix = ((1u128 << 64) % prime.get() as u128) as u64;
        divisors[index] = (prime, radix);
        index += 1;
    }
    divisors
};

#[derive(Clone, Copy)]
struct OddDivisor {
    inverse: u64,
    limit: u64,
}

impl OddDivisor {
    const fn new(prime: u64) -> Self {
        Self {
            inverse: neg_inverse_mod_2_64(prime).wrapping_neg(),
            limit: u64::MAX / prime,
        }
    }

    fn divides(self, value: u64) -> bool {
        // Exactly the multiples of the divisor map to their ordinary quotients.
        value.wrapping_mul(self.inverse) <= self.limit
    }
}

const ODD_DIVISORS: [OddDivisor; SMALL_PRIMES.len() - 1] = {
    let mut divisors = [OddDivisor::new(1); SMALL_PRIMES.len() - 1];
    let (_, mut primes) = SMALL_PRIMES.split_at(1);
    let mut slots = divisors.as_mut_slice();
    while let Some((divisor, rest)) = slots.split_first_mut() {
        let Some((&prime, tail)) = primes.split_first() else {
            panic!("missing odd prime");
        };
        *divisor = OddDivisor::new(prime as u64);
        primes = tail;
        slots = rest;
    }
    divisors
};

#[derive(Clone, Copy)]
struct TrialGroup {
    product: u64,
    reciprocal: u64,
    radix: u64,
    divisors: &'static [OddDivisor],
}

const TRIAL_GROUPS: [TrialGroup; 12] = {
    let (_, mut odd_primes) = SMALL_PRIMES.split_at(1);
    let mut odd_divisors = ODD_DIVISORS.as_slice();
    let mut groups = [TrialGroup {
        product: 1,
        reciprocal: 0,
        radix: 0,
        divisors: &[],
    }; 12];
    let mut slots = groups.as_mut_slice();
    while let Some((group, rest)) = slots.split_first_mut() {
        let mut product = 1u32;
        let mut count = 0;
        let mut candidates = odd_primes;
        while let Some((&prime, tail)) = candidates.split_first() {
            let Some(next) = product.checked_mul(prime) else {
                break;
            };
            product = next;
            count += 1;
            candidates = tail;
        }
        assert!(count > 0);
        let (_, rest_primes) = odd_primes.split_at(count);
        let (divisors, rest_divisors) = odd_divisors.split_at(count);
        let product = product as u64;
        *group = TrialGroup {
            product,
            reciprocal: ((1u128 << 64) / product as u128) as u64,
            radix: ((1u128 << 64) % product as u128) as u64,
            divisors,
        };
        odd_primes = rest_primes;
        odd_divisors = rest_divisors;
        slots = rest;
    }
    let [] = odd_primes else {
        panic!("trial groups must cover every small odd prime");
    };
    groups
};

impl TrialGroup {
    #[inline(always)]
    fn remainder(self, value: u64) -> u64 {
        // The high half estimates the quotient at most one below the exact value.
        let quotient = ((u128::from(value) * u128::from(self.reciprocal)) >> 64) as u64;
        let remainder = value - quotient * self.product;
        if remainder >= self.product {
            remainder - self.product
        } else {
            remainder
        }
    }

    #[inline(always)]
    fn has_factor(self, low: u64, high: u64) -> bool {
        // The fold is at most product * (product - 1) and preserves the residue
        // modulo every prime in the group.
        let folded = self.remainder(low) + self.remainder(high) * self.radix;
        self.divisors.iter().any(|divisor| divisor.divides(folded))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum PrimalityError {
    /// The candidate is even or below [`crate::MIN_MODULUS`]. The test runs
    /// under the candidate's own [`ProofPrime`](crate::ProofPrime), which needs both.
    #[error("unsupported candidate: {0}")]
    Candidate(#[from] ModulusError),
    /// The base lies outside `[2, n - 2]`.
    #[error("base {base} is outside [2, n - 2] for n = {candidate}")]
    BaseOutOfRange { base: u128, candidate: u128 },
}

/// The smallest prime at most 257 that divides `n`, or `None` if there is
/// none. This reports divisibility, not primality: a small prime n is its own
/// factor, `n = 0` reports 2, and `n = 1` reports `None`.
pub fn smallest_small_prime_factor(n: u128) -> Option<u32> {
    let (low, high) = (n as u64, (n >> 64) as u64);
    TRIAL_DIVISORS
        .iter()
        .copied()
        // The folded sum is at most `(prime - 1) * prime`.
        .find(|&(prime, radix)| {
            (low % prime + (high % prime) * radix).is_multiple_of(prime.get())
        })
        .map(|(prime, _)| prime.get() as u32)
}

/// Whether a prime at most 257 divides `n`, including when `n` is that prime.
pub fn has_small_prime_factor(n: u128) -> bool {
    if n.is_multiple_of(2) {
        return true;
    }
    let (low, high) = (n as u64, (n >> 64) as u64);
    // Keep each group's fold modulus constant so the compiler can specialize it.
    let [a, b, c, d, e, f, g, h, i, j, k, l] = TRIAL_GROUPS;
    a.has_factor(low, high)
        || b.has_factor(low, high)
        || c.has_factor(low, high)
        || d.has_factor(low, high)
        || e.has_factor(low, high)
        || f.has_factor(low, high)
        || g.has_factor(low, high)
        || h.has_factor(low, high)
        || i.has_factor(low, high)
        || j.has_factor(low, high)
        || k.has_factor(low, high)
        || l.has_factor(low, high)
}

/// Strong-probable-prime test of `n` to `base`; see [`strong_probable_prime`].
pub fn is_strong_probable_prime(n: u128, base: u128) -> Result<bool, PrimalityError> {
    strong_probable_prime(&Modulus::new(n)?, base)
}

/// Strong-probable-prime test of n, the modulus value, to `base`.
///
/// Writes `n - 1 = d * 2^s` with d odd and accepts when `base^d = 1` or
/// `base^(d 2^j) = -1` for some `0 <= j < s`, all modulo n. A prime always
/// passes. An odd composite passes for at most a quarter of the bases in
/// `[1, n - 1]` (HAC fact 4.23).
///
/// Fails closed: a base outside `[2, n - 2]` is an error rather than a
/// trivially passing test, and [`Modulus`] already excludes even n and
/// `n < 2^64`. Small candidates are outside the supported range because BitZ
/// samples primes of at least 114 bits.
pub fn strong_probable_prime(modulus: &Modulus, base: u128) -> Result<bool, PrimalityError> {
    let n = modulus.value();
    if base < 2 || base > n - 2 {
        return Err(PrimalityError::BaseOutOfRange { base, candidate: n });
    }
    let n_minus_one = n - 1;
    let s = n_minus_one.trailing_zeros();
    let d = n_minus_one >> s;
    Ok(modulus.with_proof_prime(|fq| {
        let one = fq.one();
        let minus_one = fq.neg(one);
        let mut x = fq.pow(fq.reduce_u128(base), d);
        if x == one || x == minus_one {
            return true;
        }
        for _ in 1..s {
            x = fq.square(x);
            if x == minus_one {
                return true;
            }
            if x == one {
                return false;
            }
        }
        false
    }))
}

#[cfg(test)]
mod tests {
    use super::{OddDivisor, SMALL_PRIMES, TRIAL_GROUPS};

    #[test]
    fn odd_trial_divisors_match_remainders() {
        let (_, primes) = SMALL_PRIMES.split_at(1);
        let divisors = TRIAL_GROUPS.iter().flat_map(|group| group.divisors);
        let mut sample = 0x3a45_7b81_e582_0ae9u64;
        for (&prime, &OddDivisor { inverse, limit }) in primes.iter().zip(divisors) {
            let prime = u64::from(prime);
            let divisor = OddDivisor { inverse, limit };
            assert_eq!(prime.wrapping_mul(inverse), 1);
            assert_eq!(u128::from(limit), ((1u128 << 64) - 1) / u128::from(prime));
            let last_multiple = prime * limit;
            assert!(divisor.divides(last_multiple));
            for value in [0, 1, prime, last_multiple - 1, u64::MAX] {
                assert_eq!(divisor.divides(value), value.checked_rem(prime) == Some(0));
            }
            for _ in 0..16_384 {
                sample ^= sample << 13;
                sample ^= sample >> 7;
                sample ^= sample << 17;
                assert_eq!(
                    divisor.divides(sample),
                    sample.checked_rem(prime) == Some(0)
                );
            }
        }
    }
}
