//! Algebraic properties of the runtime field and the sampler.
#![expect(
    clippy::unwrap_used,
    reason = "test fixtures and assertions fail by panicking"
)]

use binary_jolt_integer::{sample_below, with_modulus, InversionError};
use proptest::prelude::*;

/// A prime per BitZ interval endpoint and the largest 128-bit prime.
const PRIMES: [u128; 4] = [
    (1 << 114) + 43,
    (1 << 116) + 33,
    (1 << 119) - 69,
    u128::MAX - 158,
];

/// Odd composites at the same scales.
const COMPOSITES: [u128; 2] = [(1 << 116) + 59, u128::MAX];

fn modulus() -> impl Strategy<Value = u128> {
    prop::sample::select(
        PRIMES
            .iter()
            .chain(&COMPOSITES)
            .copied()
            .collect::<Vec<_>>(),
    )
}

fn prime() -> impl Strategy<Value = u128> {
    prop::sample::select(PRIMES.to_vec())
}

// keep: (c) ring, encoding, reduction and sampling properties
proptest! {
    // keep: (c) residue ring axioms
    #[test]
    fn ring_axioms(q in modulus(), a in any::<u128>(), b in any::<u128>(), c in any::<u128>()) {
        with_modulus(q, |fq| {
            let (x, y, z) = (fq.reduce_u128(a), fq.reduce_u128(b), fq.reduce_u128(c));
            prop_assert_eq!(fq.add(x, y), fq.add(y, x));
            prop_assert_eq!(fq.mul(x, y), fq.mul(y, x));
            prop_assert_eq!(fq.add(fq.add(x, y), z), fq.add(x, fq.add(y, z)));
            prop_assert_eq!(fq.mul(fq.mul(x, y), z), fq.mul(x, fq.mul(y, z)));
            prop_assert_eq!(fq.mul(x, fq.add(y, z)), fq.add(fq.mul(x, y), fq.mul(x, z)));
            prop_assert_eq!(fq.add(fq.sub(x, y), y), x);
            prop_assert_eq!(fq.add(x, fq.neg(x)), fq.zero());
            prop_assert_eq!(fq.mul(x, fq.one()), x);
            prop_assert_eq!(fq.square(x), fq.mul(x, x));
            prop_assert_eq!(fq.add(fq.halve(x), fq.halve(x)), x);
            Ok(())
        }).unwrap()?;
    }

    // keep: (c) canonical residue encoding round trips
    #[test]
    fn canonical_encoding_round_trips(q in modulus(), a in any::<u128>()) {
        with_modulus(q, |fq| {
            let x = fq.reduce_u128(a);
            let canonical = fq.to_canonical(x);
            prop_assert_eq!(canonical, a % q);
            prop_assert_eq!(fq.from_canonical(canonical).unwrap(), x);
            prop_assert_eq!(fq.from_le_bytes(fq.to_le_bytes(x)).unwrap(), x);
            prop_assert_eq!(fq.from_canonical(a).is_ok(), a < q);
            Ok(())
        }).unwrap()?;
    }

    // keep: (c) exponent addition identity
    #[test]
    fn exponents_add(q in modulus(), a in any::<u128>(), e in any::<u64>(), f in any::<u64>()) {
        with_modulus(q, |fq| {
            let x = fq.reduce_u128(a);
            let sum = u128::from(e) + u128::from(f);
            prop_assert_eq!(fq.pow(x, sum), fq.mul(fq.pow(x, e.into()), fq.pow(x, f.into())));
            Ok(())
        }).unwrap()?;
    }

    // keep: (c) multiplicative inverse identity
    #[test]
    fn prime_field_inverses(q in prime(), a in any::<u128>()) {
        with_modulus(q, |fq| {
            let x = fq.reduce_u128(a);
            if x.is_zero() {
                prop_assert_eq!(fq.inverse(x), Err(InversionError::Zero));
            } else {
                prop_assert_eq!(fq.mul(x, fq.inverse(x).unwrap()), fq.one());
                prop_assert_eq!(fq.pow(x, q - 1), fq.one());
            }
            Ok(())
        }).unwrap()?;
    }

    // keep: (c) wide reduction identity
    #[test]
    fn wide_reduction_is_horner(q in modulus(), limbs in prop::collection::vec(any::<u64>(), 0..9)) {
        with_modulus(q, |fq| {
            let base = fq.reduce_u128(1 << 64);
            let horner = limbs
                .iter()
                .rev()
                .fold(fq.zero(), |acc, &limb| fq.add(fq.mul(acc, base), fq.from_u64(limb)));
            prop_assert_eq!(fq.reduce_le_limbs(&limbs), horner);
            Ok(())
        }).unwrap()?;
    }

    // keep: (c) sampling range invariant
    #[test]
    fn samples_lie_below_the_bound(bound in 1..=u128::MAX, seed in any::<u64>()) {
        let mut state = seed;
        let mut source = |count: u32| -> u128 {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            let wide = (u128::from(state) << 64) | u128::from(state.rotate_left(29));
            if count == 0 { 0 } else { wide >> (128 - count) }
        };
        if let Ok(value) = sample_below(&mut source, bound) {
            prop_assert!(value < bound);
        }
    }
}
