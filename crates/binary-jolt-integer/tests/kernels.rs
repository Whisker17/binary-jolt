//! Deferred-reduction sums, the trait accumulator and the lazy kernels against
//! `num-bigint`, including column and signed sums driven to `2^62` terms at
//! the largest odd modulus.
#![expect(
    clippy::unwrap_used,
    reason = "test fixtures and assertions fail by panicking"
)]

use binary_jolt_integer::{
    LazyKernel, LazyOps, LazyResidue, Modulus, ProductSum, Reduction, Residue, ResidueAccumulator,
    ResidueSum, LAZY_MODULUS_BOUND,
};
use jolt_field::Accumulator;
use num_bigint::{BigInt, BigUint};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;

/// Proth, generic and canonical-path moduli, each at the edge of its
/// reduction: the largest Proth and generic moduli below
/// [`LAZY_MODULUS_BOUND`], the bound itself plus one, and `2^128 - 1`.
const MODULI: [u128; 7] = [
    (18_014_398_509_481_932 << 64) | 1,
    (1 << 118) - 5,
    (((1 << 62) - 1) << 64) | 1,
    (1 << 126) - 3,
    (1 << 126) + 1,
    u128::MAX - 158,
    u128::MAX,
];

const DOUBLINGS: u32 = 62;

fn modular(value: &BigInt, q: u128) -> u128 {
    let q = BigInt::from(q);
    let reduced = ((value % &q) + &q) % &q;
    u128::try_from(reduced.to_biguint().unwrap()).unwrap()
}

fn residues(rng: &mut ChaCha20Rng, q: u128, n: usize) -> Vec<u128> {
    let mut values: Vec<u128> = (0..n).map(|_| rng.gen::<u128>() % q).collect();
    values.extend([0, 1, q - 1, q - 2]);
    values
}

// keep: (c) mixed accumulator arithmetic against BigInt
#[test]
fn accumulator_matches_bigint_for_every_operand_type() {
    let mut rng = ChaCha20Rng::seed_from_u64(1);
    for q in MODULI {
        Modulus::new(q)
            .unwrap()
            .with_lease(|fq| {
                let values = residues(&mut rng, q, 64);
                let mut expected = BigInt::from(0);
                let mut halves = [ResidueAccumulator::default(); 2];
                for (i, pair) in values.windows(2).enumerate() {
                    let (a, b) = (pair[0], pair[1]);
                    let (x, y) = (fq.reduce_u128(a), fq.reduce_u128(b));
                    let (small, signed, wide) =
                        (rng.gen::<u64>(), rng.gen::<i64>(), rng.gen::<u128>());
                    let bit = i % 3 == 0;
                    let acc = &mut halves[i % 2];
                    acc.fmadd(x, y);
                    acc.fmadd_u8(x, small as u8);
                    acc.fmadd_u64(x, small);
                    acc.fmadd_i64(y, signed);
                    acc.fmadd_i64(y, i64::MIN);
                    acc.fmadd_signed_u64(x, small, bit);
                    acc.fmadd_u128(y, wide);
                    acc.fmadd_bool(x, bit);
                    acc.add(y);
                    let (a, b) = (BigInt::from(a), BigInt::from(b));
                    let sign = if bit { 1 } else { -1 };
                    expected += &a * &b
                        + &a * (small as u8)
                        + &a * small
                        + &b * signed
                        + &b * i64::MIN
                        + &a * small * sign
                        + &b * wide
                        + if bit { a.clone() } else { BigInt::from(0) }
                        + &b;
                }
                let [mut acc, other] = halves;
                acc.merge(other);
                assert_eq!(
                    fq.to_canonical(acc.reduce()),
                    modular(&expected, q),
                    "q = {q:#x}"
                );
            })
            .unwrap();
    }
}

/// One maximal term per slot, then 62 self-merges: every slot holds `2^62`
/// terms, the documented capacity, at the largest odd modulus.
// keep: (c) accumulator carry bounds at full width
#[test]
fn accumulator_slots_hold_their_capacity_at_the_largest_modulus() {
    let q = u128::MAX;
    Modulus::new(q)
        .unwrap()
        .with_lease(|fq| {
            for negative in [false, true] {
                let top = fq.reduce_u128(q - 1);
                let mut acc = ResidueAccumulator::default();
                acc.fmadd(top, top);
                acc.fmadd_u128(top, u128::MAX);
                if negative {
                    acc.fmadd_i64(top, i64::MIN);
                } else {
                    acc.fmadd_u64(top, u64::MAX);
                }
                for _ in 0..DOUBLINGS {
                    let copy = acc;
                    acc.merge(copy);
                }
                let top = BigInt::from(q - 1);
                let scalar = if negative {
                    BigInt::from(i64::MIN)
                } else {
                    BigInt::from(u64::MAX)
                };
                let term = &top * &top + &top * u128::MAX + &top * scalar;
                let expected = term << DOUBLINGS;
                assert_eq!(fq.to_canonical(acc.reduce()), modular(&expected, q));
            }
        })
        .unwrap();
}

// keep: (c) column sum carry bounds at full width
#[test]
fn column_sums_hold_their_capacity_at_the_largest_modulus() {
    let q = u128::MAX;
    Modulus::new(q).unwrap().with_proof_prime(|fq| {
        let top = fq.reduce_u128(q - 1);
        let mut products = ProductSum::default();
        products.add(top, top);
        let mut sums = ResidueSum::default();
        sums.fmadd_u128(top, u128::MAX);
        sums.fmadd_u64(top, u64::MAX);
        for _ in 0..DOUBLINGS {
            let (p, s) = (products, sums);
            products.merge(p);
            sums.merge(s);
        }
        let top = BigUint::from(q - 1);
        let expected_products = (&top * &top) << DOUBLINGS;
        let expected_sums = (&top * u128::MAX + &top * u64::MAX) << DOUBLINGS;
        let reduce = |value: BigUint| u128::try_from(value % q).unwrap();
        assert_eq!(
            fq.to_canonical(products.reduce(&fq)),
            reduce(expected_products)
        );
        assert_eq!(fq.to_canonical(sums.reduce(&fq)), reduce(expected_sums));
    });
}

/// A chain of every lazy operation over the given canonical inputs; returns
/// the canonical results in order.
struct Chain<'a, 'q> {
    inputs: &'a [Residue<'q>],
    scalars: &'a [u128],
    challenge: Residue<'q>,
}

impl<'q> LazyKernel<'q> for Chain<'_, 'q> {
    type Output = (Vec<Residue<'q>>, ProductSum<'q>);

    fn run<K: Reduction>(self, ops: LazyOps<'q, K>) -> Self::Output {
        let mut out = Vec::new();
        let mut table: Vec<LazyResidue<'q>> = self.inputs.iter().map(|&x| x.into()).collect();
        let mut acc = LazyResidue::from(self.challenge);
        let mut sum = ProductSum::default();
        for (pair, &n) in table.windows(2).zip(self.scalars) {
            let (a, b) = (pair[0], pair[1]);
            acc = ops.mul(ops.add(acc, a), ops.sub(b, acc));
            acc = ops.neg_if(acc, n & 1 == 1);
            let scaled = ops.mul_unscaled(acc, n);
            sum.add(scaled, acc);
            out.extend([acc, scaled, ops.fold(acc, a, b)].map(|x| ops.canonical(x)));
        }
        out.push(ops.canonical(ops.neg_if(LazyResidue::from(self.inputs[0]), true)));
        ops.bind(&mut table, self.challenge);
        out.extend(table.iter().map(|&x| ops.canonical(x)));
        (out, sum)
    }
}

// keep: (c) lazy reduction against BigInt
#[test]
fn lazy_kernels_match_bigint_under_every_reduction() {
    let mut rng = ChaCha20Rng::seed_from_u64(2);
    for q in MODULI {
        Modulus::new(q).unwrap().with_proof_prime(|fq| {
            let raw = residues(&mut rng, q, 61);
            let scalars: Vec<u128> = (0..raw.len())
                .map(|i| {
                    if i % 5 == 0 {
                        u128::MAX - i as u128
                    } else {
                        rng.gen()
                    }
                })
                .collect();
            let challenge_raw = rng.gen::<u128>() % q;
            let inputs: Vec<Residue<'_>> = raw.iter().map(|&v| fq.reduce_u128(v)).collect();
            let (got, sum) = fq.run_lazy(Chain {
                inputs: &inputs,
                scalars: &scalars,
                challenge: fq.reduce_u128(challenge_raw),
            });

            let qb = BigInt::from(q);
            let m = |x: BigInt| ((x % &qb) + &qb) % &qb;
            let radix_inverse = BigInt::from(
                (BigUint::from(1u8) << 128u32)
                    .modinv(&BigUint::from(q))
                    .unwrap(),
            );
            let mut expected = Vec::new();
            let mut expected_sum = BigInt::from(0);
            let mut acc = BigInt::from(challenge_raw);
            for (pair, &n) in raw.windows(2).zip(&scalars) {
                let (a, b) = (BigInt::from(pair[0]), BigInt::from(pair[1]));
                acc = m((&acc + &a) * (&b - &acc));
                if n & 1 == 1 {
                    acc = m(-acc);
                }
                let scaled = m(&acc * n * &radix_inverse);
                expected_sum += &scaled * &acc;
                let fold = m(&a + &acc * (&b - &a));
                expected.extend([acc.clone(), scaled, fold]);
            }
            expected.push(m(-BigInt::from(raw[0])));
            let r = BigInt::from(challenge_raw);
            for pair in raw.chunks(2) {
                let even = BigInt::from(pair[0]);
                let odd = BigInt::from(pair.get(1).copied().unwrap_or(0));
                expected.push(m(&even + &r * (odd - &even)));
            }
            let got: Vec<BigInt> = got
                .iter()
                .map(|&x| BigInt::from(fq.to_canonical(x)))
                .collect();
            assert_eq!(
                got,
                expected,
                "q = {q:#x}, lazy = {}",
                q < LAZY_MODULUS_BOUND
            );
            assert_eq!(
                BigInt::from(fq.to_canonical(sum.reduce(&fq))),
                m(expected_sum)
            );
        });
    }
}

// keep: (c) radix correction against BigUint
#[test]
fn radix_turns_unscaled_products_exact() {
    let q = (1u128 << 118) - 5;
    Modulus::new(q).unwrap().with_proof_prime(|fq| {
        struct Exact<'q>(Residue<'q>, Residue<'q>);
        impl<'q> LazyKernel<'q> for Exact<'q> {
            type Output = Residue<'q>;
            fn run<K: Reduction>(self, ops: LazyOps<'q, K>) -> Residue<'q> {
                let scaled = ops.mul(self.0.into(), self.1.into());
                ops.canonical(ops.mul_unscaled(scaled, u128::MAX))
            }
        }
        let a = fq.from_u64(12_345);
        let got = fq.run_lazy(Exact(a, fq.radix()));
        let expected = BigUint::from(12_345u32) * u128::MAX % q;
        assert_eq!(BigUint::from(fq.to_canonical(got)), expected);
    });
}
