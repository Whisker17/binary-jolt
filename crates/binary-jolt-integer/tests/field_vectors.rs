//! Arithmetic vectors against `num-bigint` for prime and composite odd moduli
//! at the BitZ interval endpoints and at the edges of the supported range.
#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "test fixtures and assertions fail by panicking"
)]

use binary_jolt_integer::{
    with_modulus, EncodingError, InversionError, LengthMismatch, Modulus, ModulusError, ProofPrime,
    Residue, MIN_MODULUS,
};
use num_bigint::BigUint;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;

const PRIMES: [u128; 11] = [
    (1 << 64) + 13,
    (1 << 114) + 43,
    (1 << 114) - 11,
    (1 << 116) + 33,
    (1 << 116) - 3,
    (1 << 118) + 25,
    (1 << 118) - 5,
    (1 << 119) - 69,
    (1 << 119) + 9,
    (1 << 127) - 1,
    u128::MAX - 158,
];

const COMPOSITES: [u128; 9] = [
    (1 << 64) + 1,
    (1 << 114) + 1,
    (1 << 116) + 1,
    // Divisible by 3, 5 and 7.
    (1 << 116) + 59,
    (1 << 118) - 1,
    (1 << 119) - 1,
    // Chernick Carmichael number (6k+1)(12k+1)(18k+1), k = 40021328941.
    83_076_753_839_119_802_074_174_173_221_649_169,
    (1 << 127) + 1,
    u128::MAX,
];

const RANDOM_CASES: usize = 200;

fn big(value: u128) -> BigUint {
    BigUint::from(value)
}

fn small(value: &BigUint) -> u128 {
    u128::try_from(value).unwrap()
}

fn edge_values(q: u128) -> Vec<u128> {
    vec![
        0,
        1,
        2,
        q - 1,
        q - 2,
        u64::MAX as u128,
        1 << 64,
        q / 2,
        q / 2 + 1,
    ]
}

fn operands(q: u128, rng: &mut ChaCha20Rng) -> Vec<u128> {
    let mut values = edge_values(q);
    values.extend((0..RANDOM_CASES).map(|_| rng.gen_range(0..q)));
    values
}

/// Checks every binary operation on all pairs of edge values and on random
/// pairs. `modinv` decides independently whether an inverse exists.
fn check_modulus(q: u128, seed: u64) {
    let mut rng = ChaCha20Rng::seed_from_u64(seed);
    let values = operands(q, &mut rng);
    let modulus = big(q);
    let edges = edge_values(q);
    let pairs: Vec<(u128, u128)> = edges
        .iter()
        .flat_map(|&a| edges.iter().map(move |&b| (a, b)))
        .chain((0..RANDOM_CASES).map(|_| (rng.gen_range(0..q), rng.gen_range(0..q))))
        .collect();
    let exponents: Vec<u128> = [0, 1, 2, q - 1, q - 2, u128::MAX]
        .into_iter()
        .chain((0..8).map(|_| rng.gen()))
        .collect();

    with_modulus(q, |fq| {
        assert_eq!(fq.modulus().value(), q);
        assert_eq!(fq.to_canonical(fq.zero()), 0);
        assert_eq!(fq.to_canonical(fq.one()), 1);
        let decode = |value: u128| fq.from_canonical(value).unwrap();

        for &(a, b) in &pairs {
            let (x, y) = (decode(a), decode(b));
            let (a_big, b_big) = (big(a), big(b));
            assert_eq!(
                fq.to_canonical(fq.add(x, y)),
                small(&((&a_big + &b_big) % &modulus))
            );
            assert_eq!(
                fq.to_canonical(fq.sub(x, y)),
                small(&((&a_big + &modulus - &b_big) % &modulus))
            );
            let product = small(&((&a_big * &b_big) % &modulus));
            assert_eq!(fq.to_canonical(fq.mul(x, y)), product);
            assert_eq!(fq.mul_integer_to_canonical(a, y), product);
        }
        let edge = decode(q - 1);
        for value in [q, q.saturating_add(1), u128::MAX, rng.gen()] {
            assert_eq!(
                fq.mul_integer_to_canonical(value, edge),
                small(&((big(value) * big(q - 1)) % &modulus))
            );
        }

        for &a in &values {
            let x = decode(a);
            let a_big = big(a);
            assert_eq!(fq.to_canonical(x), a);
            assert_eq!(fq.to_le_bytes(x), a.to_le_bytes());
            assert_eq!(fq.from_le_bytes(a.to_le_bytes()).unwrap(), x);
            assert_eq!(
                fq.to_canonical(fq.neg(x)),
                small(&((&modulus - &a_big) % &modulus))
            );
            assert_eq!(
                fq.to_canonical(fq.square(x)),
                small(&((&a_big * &a_big) % &modulus))
            );
            for &exponent in &exponents {
                assert_eq!(
                    fq.to_canonical(fq.pow(x, exponent)),
                    small(&a_big.modpow(&big(exponent), &modulus)),
                    "{a}^{exponent} mod {q}"
                );
            }
            match (fq.inverse(x), a_big.modinv(&modulus)) {
                (Ok(inverse), Some(expected)) => {
                    assert_eq!(fq.to_canonical(inverse), small(&expected));
                }
                (Err(InversionError::Zero), None) => assert_eq!(a, 0),
                (Err(InversionError::NonUnit), None) => assert_ne!(a, 0),
                (got, expected) => panic!("inverse of {a} mod {q}: {got:?} vs {expected:?}"),
            }
        }

        for invalid in [q, q.wrapping_add(1), u128::MAX] {
            if invalid >= q {
                let expected = Err(EncodingError::NotCanonical { value: invalid });
                assert_eq!(fq.from_canonical(invalid), expected);
                assert_eq!(fq.from_le_bytes(invalid.to_le_bytes()), expected);
            }
        }

        check_wide_reduction(&fq, &modulus, &mut rng);
    })
    .unwrap();
}

fn check_wide_reduction(fq: &ProofPrime<'_>, modulus: &BigUint, rng: &mut ChaCha20Rng) {
    for limb_count in [0usize, 1, 2, 3, 4, 5, 8] {
        for case in 0..20 {
            let limbs: Vec<u64> = (0..limb_count)
                .map(|_| if case == 0 { u64::MAX } else { rng.gen() })
                .collect();
            let bytes: Vec<u8> = limbs.iter().flat_map(|limb| limb.to_le_bytes()).collect();
            let expected = small(&(BigUint::from_bytes_le(&bytes) % modulus));
            assert_eq!(fq.to_canonical(fq.reduce_le_limbs(&limbs)), expected);
            assert_eq!(fq.to_canonical(fq.reduce_le_bytes(&bytes)), expected);
        }
    }
    for byte_count in [1usize, 15, 17, 31, 33, 40] {
        let bytes: Vec<u8> = (0..byte_count).map(|_| rng.gen()).collect();
        let expected = small(&(BigUint::from_bytes_le(&bytes) % modulus));
        assert_eq!(fq.to_canonical(fq.reduce_le_bytes(&bytes)), expected);
    }
    for value in [
        0,
        1,
        u128::MAX,
        small(modulus),
        small(modulus) - 1,
        rng.gen(),
    ] {
        assert_eq!(
            fq.to_canonical(fq.reduce_u128(value)),
            small(&(big(value) % modulus))
        );
    }
    let word: u64 = rng.gen();
    assert_eq!(fq.to_canonical(fq.from_u64(word)), word as u128);
}

// keep: (c) prime field operations against BigUint
#[test]
fn prime_moduli_match_bigint() {
    for (index, &q) in PRIMES.iter().enumerate() {
        check_modulus(q, index as u64);
    }
}

// keep: (c) composite residue operations against BigUint
#[test]
fn composite_moduli_match_bigint() {
    for (index, &q) in COMPOSITES.iter().enumerate() {
        check_modulus(q, 100 + index as u64);
    }
}

// keep: (e) unsupported modulus rejection
#[test]
fn construction_rejects_even_and_small_moduli() {
    for q in [0u128, 2, 1 << 64, (1 << 116) + 34, u128::MAX - 1] {
        assert_eq!(Modulus::new(q), Err(ModulusError::Even { modulus: q }));
    }
    for q in [1u128, 3, u64::MAX as u128, MIN_MODULUS - 1] {
        assert_eq!(
            Modulus::new(q),
            Err(ModulusError::BelowMinimum { modulus: q })
        );
    }
    assert!(Modulus::new(MIN_MODULUS + 1).is_ok());
    assert!(Modulus::new(u128::MAX).is_ok());
    assert!(with_modulus(1 << 116, |_| ()).is_err());
}

/// Canonical value whose Montgomery representation is `q - 1`, the largest,
/// so that sums of its products carry into the accumulator's top limb.
fn largest_representation(q: u128) -> u128 {
    let modulus = big(q);
    let r_inverse = (BigUint::from(1u8) << 128u32).modinv(&modulus).unwrap();
    small(&(big(q - 1) * r_inverse % &modulus))
}

fn check_sum_of_products(fq: &ProofPrime<'_>, lhs: &[u128], rhs: &[u128]) {
    let modulus = big(fq.modulus().value());
    let expected = lhs
        .iter()
        .zip(rhs)
        .fold(BigUint::from(0u8), |acc, (&a, &b)| acc + big(a) * big(b))
        % &modulus;
    let elements = |values: &[u128]| -> Vec<Residue<'_>> {
        values
            .iter()
            .map(|&value| fq.from_canonical(value).unwrap())
            .collect()
    };
    let (lhs, rhs) = (elements(lhs), elements(rhs));
    let sum = fq.sum_of_products(&lhs, &rhs).unwrap();
    assert_eq!(fq.to_canonical(sum), small(&expected));
    let termwise = lhs
        .iter()
        .zip(&rhs)
        .fold(fq.zero(), |acc, (&a, &b)| fq.add(acc, fq.mul(a, b)));
    assert_eq!(sum, termwise);
}

// keep: (c) fused dot product against BigUint
#[test]
fn sum_of_products_matches_bigint() {
    let mut rng = ChaCha20Rng::seed_from_u64(11);
    for &q in PRIMES.iter().chain(&COMPOSITES) {
        with_modulus(q, |fq| {
            let largest = largest_representation(q);
            for len in [0, 1, 2, 3, 64, 1 << 10] {
                let mut random =
                    || -> Vec<u128> { (0..len).map(|_| rng.gen_range(0..q)).collect() };
                let (lhs, rhs) = (random(), random());
                check_sum_of_products(&fq, &lhs, &rhs);
                check_sum_of_products(&fq, &vec![largest; len], &vec![largest; len]);
            }
            let edges = edge_values(q);
            let reversed: Vec<u128> = edges.iter().rev().copied().collect();
            check_sum_of_products(&fq, &edges, &reversed);
        })
        .unwrap();
    }
    for q in [u128::MAX - 158, u128::MAX] {
        let full = vec![largest_representation(q); 1 << 16];
        with_modulus(q, |fq| check_sum_of_products(&fq, &full, &full)).unwrap();
    }
}

// keep: (e) dot product rejects unequal lengths
#[test]
fn sum_of_products_rejects_length_mismatch() {
    with_modulus((1 << 116) + 33, |fq| {
        let one = [fq.one()];
        assert_eq!(
            fq.sum_of_products(&one, &[]),
            Err(LengthMismatch { lhs: 1, rhs: 0 })
        );
    })
    .unwrap();
}

// keep: (c) batch inversion against BigUint
#[test]
fn batch_inverse_matches_modinv() {
    let mut rng = ChaCha20Rng::seed_from_u64(7);
    for &q in &PRIMES {
        let modulus = big(q);
        let canonical: Vec<u128> = [1, q - 1]
            .into_iter()
            .chain((0..64).map(|_| rng.gen_range(1..q)))
            .collect();
        with_modulus(q, |fq| {
            for len in [1, 2, 3, canonical.len()] {
                let batch = &canonical[..len];
                let mut values: Vec<_> = batch
                    .iter()
                    .map(|&a| fq.from_canonical(a).unwrap())
                    .collect();
                fq.batch_inverse(&mut values).unwrap();
                for (&a, &inverse) in batch.iter().zip(&values) {
                    assert_eq!(
                        fq.to_canonical(inverse),
                        small(&big(a).modinv(&modulus).unwrap())
                    );
                }
            }
            let mut empty: [Residue<'_>; 0] = [];
            assert_eq!(fq.batch_inverse(&mut empty), Ok(()));
        })
        .unwrap();
    }
}

// keep: (e) failed batch inversion is atomic
#[test]
fn batch_inverse_failures_leave_input_unchanged() {
    let q = (1u128 << 116) + 33;
    with_modulus(q, |fq| {
        let original = vec![fq.from_u64(3), fq.zero(), fq.from_u64(5), fq.zero()];
        let mut values = original.clone();
        assert_eq!(
            fq.batch_inverse(&mut values),
            Err(InversionError::ZeroEntry { index: 1 })
        );
        assert_eq!(values, original);
    })
    .unwrap();

    // 2^116 + 59 is divisible by 3, 5 and 7.
    let composite = (1u128 << 116) + 59;
    with_modulus(composite, |fq| {
        let original = vec![fq.from_u64(2), fq.from_u64(11), fq.from_u64(35)];
        let mut values = original.clone();
        assert_eq!(fq.batch_inverse(&mut values), Err(InversionError::NonUnit));
        assert_eq!(values, original);
        assert_eq!(fq.inverse(fq.from_u64(35)), Err(InversionError::NonUnit));
    })
    .unwrap();

    // Nonzero non-units whose product is zero modulo q = 3 (2^70 + 1).
    let cofactor = (1u128 << 70) + 1;
    with_modulus(3 * cofactor, |fq| {
        let original = vec![fq.from_u64(3), fq.from_canonical(cofactor).unwrap()];
        assert!(fq.mul(original[0], original[1]).is_zero());
        let mut values = original.clone();
        assert_eq!(fq.batch_inverse(&mut values), Err(InversionError::NonUnit));
        assert_eq!(values, original);
    })
    .unwrap();
}
