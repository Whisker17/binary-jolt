use super::{mirror_pair, mirror_residual, mirror_target, DigitZero, MirrorError};
use crate::layout::{BitsRow, Chunk, ChunkError};
use jolt_field::{Field, F128};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::ops::{Add, Mul};

// keep: (c) The one-bit exemption relies on the virtual zero digit, even for committed bits.
#[test]
fn one_bit_mirror_residual_distinguishes_full_arrays() {
    assert!(!DigitZero::Affine.needs_mirror(1));
    assert!(DigitZero::Stored.needs_mirror(1));
    let point = [F128::from_raw(7)];
    for b in [F128::from_raw(0), F128::from_raw(1)] {
        assert_eq!(
            mirror_residual(&[b], &point, DigitZero::Affine).unwrap(),
            F128::from_raw(0)
        );
        assert_ne!(
            mirror_residual(&[b, b], &point, DigitZero::Stored).unwrap(),
            F128::from_raw(0)
        );
    }
}

/// Coefficients of a polynomial ring over a field of characteristic 2.
trait Coefficient: Copy + PartialEq + Add<Output = Self> + Mul<Output = Self> {
    const ZERO: Self;
    const ONE: Self;
}

/// `GF(2)` itself, as a Boolean.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Gf2(bool);

impl Add for Gf2 {
    type Output = Self;
    #[expect(clippy::suspicious_arithmetic_impl, reason = "GF(2) addition is XOR")]
    fn add(self, rhs: Self) -> Self {
        Self(self.0 ^ rhs.0)
    }
}

impl Mul for Gf2 {
    type Output = Self;
    #[expect(
        clippy::suspicious_arithmetic_impl,
        reason = "GF(2) multiplication is AND"
    )]
    fn mul(self, rhs: Self) -> Self {
        Self(self.0 & rhs.0)
    }
}

impl Coefficient for Gf2 {
    const ZERO: Self = Self(false);
    const ONE: Self = Self(true);
}

impl Coefficient for F128 {
    const ZERO: Self = F128::from_raw(0);
    const ONE: Self = F128::from_raw(1);
}

/// Monomial coefficients of `f_e(X)` (if `mirrored` is false) or `f_e(1 + X)`,
/// indexed by the subset `S` of variables of `X^S`. `eq(X, v)` has `X^S` with
/// coefficient one exactly when `v ⊆ S`, and `eq(1 + X, v) = eq(X, v̄)`.
fn multilinear_coefficients<C: Coefficient>(e: &[C], k: usize, mirrored: bool) -> Vec<C> {
    let full = (1 << k) - 1;
    (0..1_usize << k)
        .map(|s| {
            (0..1_usize << k)
                .filter(|&v| {
                    let u = if mirrored { v ^ full } else { v };
                    u & !s == 0
                })
                .fold(C::ZERO, |sum, v| sum + e[v])
        })
        .collect()
}

/// Coefficients of `f_e(X)·f_e(1 + X)`, indexed by the exponent vector in
/// base 3 (each variable has degree at most 2).
fn mirror_polynomial<C: Coefficient>(e: &[C], k: usize) -> Vec<C> {
    let left = multilinear_coefficients(e, k, false);
    let right = multilinear_coefficients(e, k, true);
    let ternary =
        |s: usize| (0..k).fold(0, |index, h| index + ((s >> h) & 1) * 3_usize.pow(h as u32));
    let mut product = vec![C::ZERO; 3_usize.pow(k as u32)];
    for (s, &a) in left.iter().enumerate() {
        for (t, &b) in right.iter().enumerate() {
            product[ternary(s) + ternary(t)] = product[ternary(s) + ternary(t)] + a * b;
        }
    }
    product
}

/// Coefficients of `Π_h X_h(1 + X_h) = Π_h (X_h + X_h²)`: one exactly at the
/// exponent vectors with every entry in `{1, 2}`.
fn mirror_target_polynomial<C: Coefficient>(k: usize) -> Vec<C> {
    (0..3_usize.pow(k as u32))
        .map(|mut index| {
            let mut every = true;
            for _ in 0..k {
                every &= index % 3 != 0;
                index /= 3;
            }
            if every {
                C::ONE
            } else {
                C::ZERO
            }
        })
        .collect()
}

fn satisfies_identity<C: Coefficient>(e: &[C], k: usize) -> bool {
    mirror_polynomial(e, k) == mirror_target_polynomial(k)
}

// keep: (e) mirror identity rejects non-one-hot Boolean tables
#[test]
fn polynomial_identity_holds_exactly_on_one_hot_tables_over_gf2_and_f128() {
    for k in 1..=4 {
        let size = 1 << k;
        let mut passing = 0;
        for pattern in 0_u32..(1 << size) {
            let gf2: Vec<Gf2> = (0..size).map(|v| Gf2((pattern >> v) & 1 == 1)).collect();
            let embedded: Vec<F128> = (0..size)
                .map(|v| F128::from_raw(u128::from((pattern >> v) & 1)))
                .collect();
            let one_hot = pattern.is_power_of_two();
            assert_eq!(
                satisfies_identity(&gf2, k),
                one_hot,
                "GF(2) k={k} {pattern:#x}"
            );
            assert_eq!(
                satisfies_identity(&embedded, k),
                one_hot,
                "F128 k={k} {pattern:#x}"
            );
            passing += usize::from(one_hot);
        }
        assert_eq!(passing, size);
    }
}

/// `base^exponent` by square and multiply.
fn power(base: F128, exponent: u128) -> F128 {
    (0..128).rev().fold(F128::from_raw(1), |acc, bit| {
        let acc = acc * acc;
        if (exponent >> bit) & 1 == 1 {
            acc * base
        } else {
            acc
        }
    })
}

/// A primitive cube root of unity `ω`, so `GF(4) = {0, 1, ω, ω²} ⊂ F128`.
fn cube_root_of_unity() -> F128 {
    let one = F128::from_raw(1);
    (2_u128..1024)
        .map(|g| power(F128::from_raw(g), u128::MAX / 3))
        .find(|&omega| omega != one)
        .unwrap()
}

// keep: (e) mirror identity rejects the selected non-Boolean table
#[test]
fn polynomial_identity_fails_on_gf4_tables_with_an_entry_outside_gf2() {
    let one = F128::from_raw(1);
    let omega = cube_root_of_unity();
    assert_eq!(omega * omega + omega + one, F128::from_raw(0));
    let gf4 = [F128::from_raw(0), one, omega, omega * omega];
    let mut rng = ChaCha8Rng::seed_from_u64(0x6f34_6d69);
    for k in [2, 3] {
        for _ in 0..10_000 {
            let mut table: Vec<F128> = (0..1 << k).map(|_| gf4[rng.gen_range(0..4)]).collect();
            let forced = rng.gen_range(0..table.len());
            table[forced] = gf4[rng.gen_range(2..4)];
            assert!(!satisfies_identity(&table, k), "k={k} {table:?}");
        }
    }
}

/// `f_e(point)` by folding the table one variable at a time, low variable
/// first: independent of `mirror_pair`'s per-entry products.
fn fold(table: &[F128], point: &[F128]) -> F128 {
    let mut values = table.to_vec();
    for &r in point {
        values = values
            .chunks(2)
            .map(|pair| pair[0] + (pair[0] + pair[1]) * r)
            .collect();
    }
    values[0]
}

fn affine_full(stored: &[F128]) -> Vec<F128> {
    let zero = stored.iter().fold(F128::from_raw(1), |sum, &e| sum + e);
    std::iter::once(zero)
        .chain(stored.iter().copied())
        .collect()
}

// keep: (c) mirror MLE against direct evaluation
#[test]
fn random_point_pair_matches_direct_evaluation_in_both_forms() {
    let one = F128::from_raw(1);
    let mut rng = ChaCha8Rng::seed_from_u64(0x6d69_7272);
    for k in 1..=8_usize {
        let size = 1 << k;
        let point: Vec<F128> = (0..k).map(|_| F128::random(&mut rng)).collect();
        let flipped: Vec<F128> = point.iter().map(|&r| one + r).collect();
        let bits = |weight: usize, rng: &mut ChaCha8Rng| {
            let mut table = vec![F128::from_raw(0); size];
            let mut placed = 0;
            while placed < weight {
                let v = rng.gen_range(0..size);
                if table[v] == F128::from_raw(0) {
                    table[v] = one;
                    placed += 1;
                }
            }
            table
        };
        let mut cases: Vec<(Vec<F128>, bool)> = Vec::new();
        for v in 0..size {
            let mut table = vec![F128::from_raw(0); size];
            table[v] = one;
            cases.push((table, true));
        }
        for weight in [0, 2, 3] {
            if weight <= size {
                for _ in 0..4 {
                    cases.push((bits(weight, &mut rng), false));
                }
            }
        }
        for _ in 0..4 {
            let table: Vec<F128> = (0..size)
                .map(|_| F128::from_raw(u128::from(rng.gen::<bool>())))
                .collect();
            let weight = table.iter().filter(|&&e| e == one).count();
            cases.push((table, weight == 1));
            cases.push(((0..size).map(|_| F128::random(&mut rng)).collect(), false));
        }
        for (table, one_hot) in cases {
            let direct = [fold(&table, &point), fold(&table, &flipped)];
            assert_eq!(
                mirror_pair(&table, &point, DigitZero::Stored).unwrap(),
                direct
            );
            let residual = mirror_residual(&table, &point, DigitZero::Stored).unwrap();
            assert_eq!(residual, direct[0] * direct[1] + mirror_target(&point));
            assert_eq!(residual == F128::from_raw(0), one_hot, "k={k} {table:?}");
            // The affine form over the stored digits 1.. gives the same full table
            // when the table's digit zero is the complemented sum.
            let stored = &table[1..];
            let full = affine_full(stored);
            assert_eq!(
                mirror_pair(stored, &point, DigitZero::Affine).unwrap(),
                [fold(&full, &point), fold(&full, &flipped)]
            );
        }
    }
}

// keep: (e) mirror residual detects multiple indicators involving digit zero
#[test]
fn affine_digit_zero_weight_two_is_a_full_table_of_weight_three() {
    let one = F128::from_raw(1);
    let mut rng = ChaCha8Rng::seed_from_u64(0x0aff_1e00);
    for k in 2..=6_usize {
        let point: Vec<F128> = (0..k).map(|_| F128::random(&mut rng)).collect();
        let mut stored = vec![F128::from_raw(0); (1 << k) - 1];
        stored[0] = one;
        stored[(1 << k) - 2] = one;
        // Affine digit zero: e_0 = 1 + 1 + 1 = 1, so the full table has weight 3.
        let full = affine_full(&stored);
        assert_eq!(full.iter().filter(|&&e| e == one).count(), 3);
        assert_ne!(
            mirror_residual(&stored, &point, DigitZero::Affine).unwrap(),
            F128::from_raw(0)
        );
        // A full array of weight 2 stores e_0 = 0: a different table, also rejected.
        let mut array = vec![F128::from_raw(0); 1 << k];
        array[1] = one;
        array[(1 << k) - 1] = one;
        assert_ne!(full, array);
        assert_ne!(
            mirror_residual(&array, &point, DigitZero::Stored).unwrap(),
            F128::from_raw(0)
        );
        // Affine with one stored indicator, or none (digit zero), is one-hot.
        for digit in 0..(1 << k) {
            let mut stored = vec![F128::from_raw(0); (1 << k) - 1];
            if digit > 0 {
                stored[digit - 1] = one;
            }
            assert_eq!(
                mirror_residual(&stored, &point, DigitZero::Affine).unwrap(),
                F128::from_raw(0)
            );
        }
    }
}

// keep: (e) mirror evaluator rejects a mismatched evaluation point
#[test]
fn table_length_must_fit_the_point() {
    let point = [F128::from_raw(3); 2];
    for (len, zero) in [
        (3, DigitZero::Stored),
        (5, DigitZero::Stored),
        (4, DigitZero::Affine),
    ] {
        let table = vec![F128::from_raw(0); len];
        assert_eq!(
            mirror_pair(&table, &point, zero),
            Err(MirrorError::Dimension {
                entries: len,
                variables: 2,
                zero,
            })
        );
    }
    assert_eq!(mirror_target(&[]), F128::from_raw(1));
    assert_eq!(
        mirror_residual(&[F128::from_raw(1)], &[], DigitZero::Stored),
        Ok(F128::from_raw(0))
    );
    assert_eq!(
        mirror_residual(&[], &[], DigitZero::Affine),
        Ok(F128::from_raw(0))
    );
}

// keep: (e) mirror rows reject two indicators in one chunk
#[test]
fn chunk_mirror_residual_accepts_every_digit_and_rejects_two_indicators() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x00c4_0c4e);
    for bits in 1..=6_u8 {
        for start in [0_u16, 61, 192] {
            let chunk = Chunk::new(start, bits).unwrap();
            let point: Vec<F128> = (0..bits).map(|_| F128::random(&mut rng)).collect();
            let mut row: BitsRow = std::array::from_fn(|_| rng.gen());
            for digit in 0..=chunk.indicators() as u8 {
                chunk.write_digit(&mut row, digit).unwrap();
                assert_eq!(
                    chunk.mirror_residual(&row, &point),
                    Ok(F128::from_raw(0)),
                    "bits={bits} digit={digit}"
                );
            }
            if chunk.indicators() >= 2 {
                chunk.write_digit(&mut row, 1).unwrap();
                let column = usize::from(start) + chunk.indicators() - 1;
                row[column / 64] |= 1 << (column % 64);
                assert_ne!(chunk.mirror_residual(&row, &point), Ok(F128::from_raw(0)));
            }
            assert_eq!(
                chunk.mirror_residual(&row, &point[1..]),
                Err(ChunkError::PointDimension {
                    coordinates: usize::from(bits) - 1,
                    bits
                })
            );
        }
    }
}
