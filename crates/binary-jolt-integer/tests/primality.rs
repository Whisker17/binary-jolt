//! Known-answer and reference tests for trial division and the
//! strong-probable-prime test.
#![expect(
    clippy::unwrap_used,
    reason = "test fixtures and assertions fail by panicking"
)]

use binary_jolt_integer::primality::has_small_prime_factor;
use binary_jolt_integer::{
    is_strong_probable_prime, smallest_small_prime_factor, ModulusError, PrimalityError,
    SMALL_PRIMES, TRIAL_DIVISION_BOUND,
};
use num_bigint::BigUint;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;

/// Primes at the BitZ interval endpoints and the edges of the supported range.
const PRIMES: [u128; 14] = [
    (1 << 64) + 13,
    (1 << 89) - 1,
    (1 << 107) - 1,
    (1 << 114) + 43,
    (1 << 114) - 11,
    (1 << 116) + 33,
    (1 << 116) - 3,
    (1 << 118) + 25,
    (1 << 118) - 5,
    (1 << 119) + 9,
    (1 << 119) - 69,
    (1 << 127) + 29,
    (1 << 127) - 1,
    u128::MAX - 158,
];

/// Chernick Carmichael numbers `(6k+1)(12k+1)(18k+1)` with their strong liars
/// below 60. Every base coprime to n is a Fermat liar, yet base 2 is not a
/// strong liar for any of them.
const CARMICHAEL: [(u128, &[u128]); 4] = [
    (
        73_897_909_792_703_340_121,
        &[3, 7, 9, 16, 20, 21, 25, 27, 34, 47, 48, 49],
    ),
    (
        1_237_956_586_406_235_786_030_085_081,
        &[3, 9, 16, 20, 25, 27, 47, 48, 49],
    ),
    (
        83_076_753_839_119_802_074_174_173_221_649_169,
        &[3, 9, 11, 16, 19, 23, 27, 31, 33, 40, 48, 57, 58],
    ),
    (
        332_307_000_650_284_694_314_588_925_517_351_601,
        &[3, 9, 16, 19, 20, 25, 27, 41, 46, 48, 57],
    ),
];

/// Composites `p (2p - 1)` with p and 2p - 1 prime, with their strong liars
/// below 40: two strong pseudoprimes to base 2 only among small primes, and
/// one to bases 2 and 3.
const STRONG_PSEUDOPRIMES: [(u128, &[u128]); 3] = [
    (1_288_963_851_918_805_601_281, &[2, 4, 8, 16, 31, 32]),
    (
        48_237_487_758_719_007_746_737_226_712_666_841,
        &[2, 4, 8, 16, 32],
    ),
    (
        47_978_957_009_993_854_742_402_563_132_698_781,
        &[2, 3, 4, 6, 8, 9, 12, 16, 18, 24, 27, 31, 32, 35, 36],
    ),
];

/// Textbook strong-probable-prime test on arbitrary-precision integers.
fn reference_spp(n: u128, base: u128) -> bool {
    let n_big = BigUint::from(n);
    let minus_one = BigUint::from(n - 1);
    let one = BigUint::from(1u8);
    let mut d = n - 1;
    let mut s = 0;
    while d.is_multiple_of(2) {
        d /= 2;
        s += 1;
    }
    let mut x = BigUint::from(base).modpow(&BigUint::from(d), &n_big);
    if x == one || x == minus_one {
        return true;
    }
    for _ in 1..s {
        x = (&x * &x) % &n_big;
        if x == minus_one {
            return true;
        }
    }
    false
}

fn liars_below(n: u128, limit: u128) -> Vec<u128> {
    (2..limit)
        .filter(|&base| is_strong_probable_prime(n, base).unwrap())
        .collect()
}

// keep: (c) complete trial divisor table against brute force
#[test]
fn small_primes_are_every_prime_up_to_the_bound() {
    let sieve: Vec<u32> = (2..=TRIAL_DIVISION_BOUND)
        .filter(|&n| (2..n).all(|d| n % d != 0))
        .collect();
    assert_eq!(SMALL_PRIMES.to_vec(), sieve);
}

// keep: (c) smallest trial factor against brute force
#[test]
fn trial_division_finds_the_smallest_small_factor() {
    let brute = |n: u128| (2..=TRIAL_DIVISION_BOUND).find(|&d| n.is_multiple_of(u128::from(d)));
    let mut rng = ChaCha20Rng::seed_from_u64(1);
    let mut cases: Vec<u128> = vec![
        0,
        1,
        2,
        3,
        4,
        257,
        259,
        263 * 269,
        257 * 263,
        (1 << 64) - 1,
        1 << 64,
        (1 << 64) + 1,
        43 * 241 * ((1 << 107) - 1),
        u128::MAX - 2,
        u128::MAX,
    ];
    cases.extend(SMALL_PRIMES.map(|prime| u128::from(prime) * ((1 << 116) + 33)));
    cases.extend(PRIMES);
    cases.extend(CARMICHAEL.iter().map(|&(n, _)| n));
    cases.extend((0..2000).map(|_| rng.gen::<u128>() >> rng.gen_range(0..64)));
    for n in cases {
        let factor = brute(n);
        assert_eq!(smallest_small_prime_factor(n), factor, "n = {n}");
        assert_eq!(has_small_prime_factor(n), factor.is_some(), "n = {n}");
    }
    assert_eq!(smallest_small_prime_factor(1 << 116), Some(2));
    assert_eq!(smallest_small_prime_factor((1 << 118) - 1), Some(3));
    assert_eq!(
        smallest_small_prime_factor(251 * 257 * ((1 << 100) + 277)),
        Some(251)
    );
}

// keep: (c) known primes pass strong probable-prime tests
#[test]
fn primes_pass_every_base() {
    let mut rng = ChaCha20Rng::seed_from_u64(2);
    for n in PRIMES {
        assert_eq!(smallest_small_prime_factor(n), None, "n = {n}");
        let bases = [2, 3, 5, 7, n - 3, n - 2]
            .into_iter()
            .chain((0..32).map(|_| rng.gen_range(2..=n - 2)));
        for base in bases {
            assert!(
                is_strong_probable_prime(n, base).unwrap(),
                "n = {n}, base = {base}"
            );
        }
    }
}

// keep: (e) known witnesses reject Carmichael composites
#[test]
fn carmichael_numbers_depend_on_the_base() {
    for (n, liars) in CARMICHAEL {
        assert!(n >= 1 << 64);
        assert_eq!(smallest_small_prime_factor(n), None);
        assert_eq!(liars_below(n, 60), liars, "n = {n}");
        assert!(!is_strong_probable_prime(n, 2).unwrap());
        assert!(is_strong_probable_prime(n, 3).unwrap());
    }
}

// keep: (e) known witnesses reject strong pseudoprimes
#[test]
fn strong_pseudoprimes_depend_on_the_base() {
    for (n, liars) in STRONG_PSEUDOPRIMES {
        assert_eq!(smallest_small_prime_factor(n), None);
        assert_eq!(liars_below(n, 40), liars, "n = {n}");
        assert!(is_strong_probable_prime(n, 2).unwrap());
        assert!(!is_strong_probable_prime(n, 5).unwrap());
    }
}

// keep: (e) composite candidates with a strong witness are rejected
#[test]
fn random_candidates_agree_with_reference() {
    let mut rng = ChaCha20Rng::seed_from_u64(3);
    let mut accepted = 0;
    for _ in 0..3000 {
        let bits = rng.gen_range(65..=116);
        let n = (rng.gen::<u128>() >> (128 - bits)) | (1 << (bits - 1)) | 1;
        let base = rng.gen_range(2..=n - 2);
        let got = is_strong_probable_prime(n, base).unwrap();
        assert_eq!(got, reference_spp(n, base), "n = {n}, base = {base}");
        accepted += usize::from(got);
    }
    // About 1/40 of random odd 65-116-bit integers are prime.
    assert!(accepted > 20, "only {accepted} candidates passed");
}

// keep: (e) strong witnesses reject candidates at BitZ interval endpoints
#[test]
fn near_endpoint_composites_agree_with_reference() {
    for center in [1u128 << 114, 1 << 116, 1 << 118, 1 << 119] {
        for offset in (1..200).step_by(2) {
            for n in [center + offset, center - offset] {
                for base in [2, 3, 5, 7, 11, 13] {
                    assert_eq!(
                        is_strong_probable_prime(n, base).unwrap(),
                        reference_spp(n, base),
                        "n = {n}, base = {base}"
                    );
                }
            }
        }
    }
}

// keep: (e) primality rejects invalid candidates and bases
#[test]
fn unsupported_inputs_fail_closed() {
    let n = (1u128 << 116) + 33;
    for base in [0, 1, n - 1, n, u128::MAX] {
        assert_eq!(
            is_strong_probable_prime(n, base),
            Err(PrimalityError::BaseOutOfRange { base, candidate: n })
        );
    }
    assert_eq!(
        is_strong_probable_prime(1 << 116, 3),
        Err(PrimalityError::Candidate(ModulusError::Even {
            modulus: 1 << 116
        }))
    );
    for small in [3u128, 101, (1 << 64) - 59] {
        assert_eq!(
            is_strong_probable_prime(small, 2),
            Err(PrimalityError::Candidate(ModulusError::BelowMinimum {
                modulus: small
            }))
        );
    }
}
