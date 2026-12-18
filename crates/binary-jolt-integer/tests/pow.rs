//! `ProofPrime::pow` (4-bit sliding window) against `BigUint::modpow`.
#![expect(
    clippy::unwrap_used,
    reason = "test fixtures and assertions fail by panicking"
)]

use binary_jolt_integer::with_modulus;
use num_bigint::BigUint;
use proptest::prelude::*;

/// Primes and odd composites at BitZ scales, and the largest 128-bit values.
const MODULI: [u128; 6] = [
    (1 << 114) + 43,
    (1 << 116) + 33,
    (1 << 119) - 69,
    u128::MAX - 158,
    (1 << 116) + 59,
    u128::MAX,
];

/// Checks `pow` against `BigUint::modpow` on canonical integers.
fn check(q: u128, base: u128, exponent: u128) {
    let modulus = BigUint::from(q);
    let expected = BigUint::from(base).modpow(&BigUint::from(exponent), &modulus);
    with_modulus(q, |fq| {
        let x = fq.reduce_u128(base);
        assert_eq!(
            BigUint::from(fq.to_canonical(fq.pow(x, exponent))),
            expected,
            "{base}^{exponent} mod {q}"
        );
    })
    .unwrap();
}

// keep: (c) exponentiation boundaries against BigUint
#[test]
fn edge_exponents_and_bases() {
    for q in MODULI {
        let exponents = (0..=70u128)
            .chain([
                q - 1,
                q - 2,
                q >> 1,
                u128::MAX,
                u128::MAX - 1,
                1 << 127,
                (1 << 127) + 1,
            ])
            .chain((0..128).map(|bit| 1u128 << bit))
            .chain((1..128).map(|bits| u128::MAX >> (128 - bits)));
        for exponent in exponents {
            for base in [
                0,
                1,
                2,
                3,
                q - 1,
                q - 2,
                q >> 1,
                0x1234_5678_9abc_def0_1357_9bdf_0246_8ace,
            ] {
                check(q, base, exponent);
            }
        }
    }
}

// keep: (c) exponentiation against BigUint
proptest! {
    // keep: (c) exponentiation against BigUint
    #[test]
    fn matches_square_and_multiply(
        qi in 0..MODULI.len(),
        base in any::<u128>(),
        exponent in any::<u128>(),
        shift in 0u32..128,
        thin in any::<u128>(),
    ) {
        let q = MODULI[qi];
        // Dense, truncated and sparse exponents, so runs of zeros and ones both occur.
        for e in [exponent, exponent >> shift, exponent & thin, exponent & thin & (thin >> 3)] {
            check(q, base, e);
        }
    }

    // keep: (c) Montgomery operations and setup agree with arbitrary-precision arithmetic
    #[test]
    fn montgomery_matches_big_integer(q in any::<u128>(), a in any::<u128>(), b in any::<u128>()) {
        for q in [(1 << 64) + 1, (1 << 114) + 1, (1 << 127) - 1, u128::MAX, q.max(1 << 64) | 1] {
            let modulus = BigUint::from(q);
            with_modulus(q, |fq| {
                for (a, b) in [(a, b), (0, q - 1), (1, q - 1), (q - 1, q - 1), (u128::MAX, u128::MAX)] {
                    let lhs = fq.reduce_u128(a);
                    let rhs = fq.reduce_u128(b);
                    let product = BigUint::from(a) * BigUint::from(b) % &modulus;
                    let square = BigUint::from(a) * BigUint::from(a) % &modulus;
                    assert_eq!(BigUint::from(fq.to_canonical(fq.mul(lhs, rhs))), product);
                    assert_eq!(BigUint::from(fq.to_canonical(fq.pow(lhs, 2))), square);
                }
            }).unwrap();
        }
    }
}
