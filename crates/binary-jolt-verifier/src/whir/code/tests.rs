use super::{
    coordinates, encode_by_definition, final_code, DomainTable, QueryWeights, STEPS,
    SUBSPACE_AT_BASIS,
};
use crate::whir::error::{WhirError, WhirPart};
use jolt_field::{Field, One, Zero, F128};

fn word(raw: u64) -> F128 {
    F128::from_raw(u128::from(raw))
}
fn raw_words(mut f: impl FnMut(usize) -> F128) -> F128 {
    F128::from_raw(f(0).to_raw() | (f(1).to_raw() << 64))
}

// keep: (d) Small WHIR codewords match literal vectors
#[test]
fn code_smallest_literal_words() {
    for lane in 0..2 {
        let unit = |raw| raw_words(|i| if i == lane { word(raw) } else { F128::zero() });
        for (message, expected) in [([1, 0], [1, 1, 1, 1]), ([0, 1], [0, 1, 2, 3])] {
            assert_eq!(
                encode_by_definition(&message.map(unit), 1, 2, 1).unwrap(),
                expected.map(unit)
            );
        }
        for (w, expected) in [(0, [1, 1]), (1, [2, 4]), (2, [1, 6]), (3, [2, 24])] {
            let mut message = [F128::zero(); 4];
            message[w] = unit(1);
            let output = encode_by_definition(&message, 2, 3, 1).unwrap();
            assert_eq!(output[2], unit(expected[0]));
            assert_eq!(output[4], unit(expected[1]));
        }
    }
    let table = DomainTable::<F128>::new(2, 3).unwrap();
    assert_eq!(
        (0..5)
            .map(|x| table.w_hat(1, x).to_raw())
            .collect::<Vec<_>>(),
        [0, 0, 1, 1, 6]
    );
}

// keep: (c) Query weights agree with direct equality sums
#[test]
fn query_weight_matches_direct_equality_sum() {
    for d in 0..=6 {
        for (c, variant) in (0..=d).flat_map(|c| (0..3).map(move |variant| (c, variant))) {
            // Variants: generic, every other coordinate zero, every coordinate one.
            let q: Vec<_> = (0..c)
                .map(|l| match variant {
                    1 if l % 2 == 0 => F128::zero(),
                    2 => F128::one(),
                    _ => raw_words(|i| {
                        word(0x0123_4567_89ab_cdef_u64.rotate_left((l * 3 + i) as u32))
                    }),
                })
                .collect();
            let weights = QueryWeights::new(&q).unwrap();
            let lanes = 1usize << c;
            let mut units = vec![F128::zero(); lanes * lanes];
            for w in 0..lanes {
                units[w * lanes + w] = F128::one();
            }
            let basis = encode_by_definition(&units, c, d, lanes).unwrap();
            for x in 0..(1usize << d) {
                let mut sum = F128::zero();
                for w in 0..lanes {
                    let eq = q.iter().enumerate().fold(F128::one(), |value, (l, q_l)| {
                        value
                            * if (w >> l) & 1 == 0 {
                                F128::one() + *q_l
                            } else {
                                *q_l
                            }
                    });
                    sum += eq * basis[x * lanes + w];
                }
                assert_eq!(weights.at(x as u32), sum);
            }
        }
    }
}

// keep: (e) Code and query construction reject out-of-domain dimensions
#[test]
fn code_dimensions_reject_typed_faults() {
    for (c, d, expected, actual) in [
        (2, 1, 1, 2),
        (0, 33, 32, 33),
        (usize::MAX, 32, 32, usize::MAX),
    ] {
        assert!(
            matches!(DomainTable::<F128>::new(c, d), Err(WhirError::Shape { part: WhirPart::Levels, expected: got_expected, actual: got_actual }) if got_expected == expected && got_actual == actual)
        );
    }
    let table = DomainTable::<F128>::new(2, 3).unwrap();
    assert_eq!(
        table.validate_dimensions(3, 3),
        Err(WhirError::Shape {
            part: WhirPart::Levels,
            expected: 2,
            actual: 3
        })
    );
    assert_eq!(
        table.validate_dimensions(2, 4),
        Err(WhirError::Shape {
            part: WhirPart::Levels,
            expected: 3,
            actual: 4
        })
    );
    assert_eq!(
        encode_by_definition::<F128>(&[], 1, 2, 1),
        Err(WhirError::Shape {
            part: WhirPart::FinalValues,
            expected: 2,
            actual: 0
        })
    );
    assert_eq!(
        encode_by_definition::<F128>(&[], 1, 2, 0),
        Err(WhirError::Shape {
            part: WhirPart::LaneValues,
            expected: 1,
            actual: 0
        })
    );
    assert_eq!(
        encode_by_definition::<F128>(&[], 1, 2, 3),
        Err(WhirError::Shape {
            part: WhirPart::LaneValues,
            expected: 4,
            actual: 3
        })
    );
    assert_eq!(table.w_hat(usize::MAX, u32::MAX), F128::zero());
    assert_eq!(table.w_hat(1, u32::MAX), F128::zero());
    assert!(QueryWeights::new(&[F128::one(); 33]).is_none());
}

// keep: (e) Final code evaluation rejects incompatible message and positions
#[test]
fn final_code_evaluation_literal_and_shape() {
    let message =
        [1, 2, 4, 8].map(|raw| raw_words(|i| if i == 0 { word(raw) } else { F128::zero() }));
    // Coefficients at 2 are (1,x,1,x), at 4 (1,x²,x²+x,x⁴+x³).
    let literal = [17, 209].map(|raw| raw_words(|i| if i == 0 { word(raw) } else { F128::zero() }));
    assert_eq!(final_code(2, 3, &[2, 4], &message).unwrap(), literal);
    assert_eq!(
        final_code(2, 3, &[4, 2], &message).unwrap(),
        [literal[1], literal[0]]
    );
    assert_eq!(
        final_code(2, 3, &[0], &message[..3]),
        Err(WhirError::Shape {
            part: WhirPart::FinalValues,
            expected: 4,
            actual: 3
        })
    );
    assert_eq!(
        final_code(2, 3, &[2, 8], &message),
        Err(WhirError::FinalCodeMismatch { position: 8 })
    );
}

// keep: (c) Novel basis polynomials have the required subspace roots
#[test]
fn polynomial_basis_rank_and_subspace_roots_pin_the_domain() {
    let basis: Vec<_> = (0..32).map(|i| F128::from_raw(1u128 << i)).collect();
    for (i, beta) in basis.iter().enumerate() {
        assert_eq!(beta.to_raw().count_ones(), 1);
        assert_eq!(beta.to_raw().trailing_zeros() as usize, i);
        assert!(!basis[..i].contains(beta));
    }
    let domain = DomainTable::<F128>::new(6, 7).unwrap();
    for (l, beta) in basis.iter().take(6).enumerate() {
        let subspace =
            |x: F128| (0..1u128 << l).fold(F128::one(), |p, root| p * (x + F128::from_raw(root)));
        let denominator = subspace(*beta);
        assert_ne!(denominator, F128::zero());
        for raw in 0..128u128 {
            let value = subspace(F128::from_raw(raw));
            assert_eq!(value == F128::zero(), raw < 1 << l);
            assert_eq!(domain.w_hat(l, raw as u32) * denominator, value);
        }
    }
}

// keep: (c) Scalar fibers agree with independent quotient-basis inversion
#[test]
fn every_small_scalar_fiber_inverts_and_uses_the_quotient_basis() {
    // Root-product evaluation and Gaussian elimination provide independent
    // ground truth for both the quotient basis and the fiber coordinate map.
    let subspace = |k: usize, x: F128| {
        (0..1u128 << k).fold(F128::one(), |p, root| p * (x + F128::from_raw(root)))
    };
    for k in 1..=3 {
        let lanes = 1usize << k;
        for d in 1..=5 - k {
            let c = d;
            let quotient_basis: Vec<_> = (0..d)
                .map(|l| subspace(k, F128::from_raw(1u128 << (k + l))))
                .collect();
            let quotient_novel = |w: usize, y: F128| {
                (0..c)
                    .filter(|l| (w >> l) & 1 != 0)
                    .fold(F128::one(), |p, l| {
                        let eval = |z: F128| {
                            (0..1usize << l).fold(F128::one(), |product, bits| {
                                let root = quotient_basis
                                    .iter()
                                    .take(l)
                                    .enumerate()
                                    .filter(|(i, _)| (bits >> i) & 1 != 0)
                                    .fold(F128::zero(), |r, (_, beta)| r + *beta);
                                product * (z + root)
                            })
                        };
                        p * eval(y) * eval(quotient_basis[l]).inverse().unwrap()
                    })
            };
            let native_novel = |w: usize, x: F128| {
                (0..k + c)
                    .filter(|l| (w >> l) & 1 != 0)
                    .fold(F128::one(), |p, l| {
                        p * subspace(l, x)
                            * subspace(l, F128::from_raw(1u128 << l)).inverse().unwrap()
                    })
            };
            for column in 0..1usize << d {
                let representative = F128::from_raw((column << k) as u128);
                let y = subspace(k, representative);
                let expected: Vec<F128> = (0..lanes)
                    .map(|lane| {
                        (0..1usize << c)
                            .map(|w| {
                                F128::from_raw((1 + lane + lanes * w) as u128)
                                    * quotient_novel(w, y)
                            })
                            .sum()
                    })
                    .collect();
                let mut augmented = vec![vec![F128::zero(); lanes + 1]; lanes];
                let mut inverse = vec![vec![F128::zero(); 2 * lanes]; lanes];
                for u in 0..lanes {
                    let x = representative + F128::from_raw(u as u128);
                    for w in 0..1usize << c {
                        assert_eq!(native_novel(w << k, x), quotient_novel(w, y));
                    }
                    for v in 0..lanes {
                        let entry = native_novel(v, x);
                        augmented[u][v] = entry;
                        inverse[u][v] = entry;
                        augmented[u][lanes] += entry * expected[v];
                    }
                    inverse[u][lanes + u] = F128::one();
                }
                for pivot in 0..lanes {
                    let row = (pivot..lanes)
                        .find(|row| inverse[*row][pivot] != F128::zero())
                        .unwrap();
                    inverse.swap(pivot, row);
                    augmented.swap(pivot, row);
                    let scale = inverse[pivot][pivot].inverse().unwrap();
                    for item in &mut inverse[pivot] {
                        *item *= scale;
                    }
                    for item in &mut augmented[pivot] {
                        *item *= scale;
                    }
                    let pivot_inverse = inverse[pivot].clone();
                    let pivot_augmented = augmented[pivot].clone();
                    for (row, (inverse_row, augmented_row)) in
                        inverse.iter_mut().zip(&mut augmented).enumerate()
                    {
                        if row == pivot {
                            continue;
                        }
                        let scale = inverse_row[pivot];
                        for (entry, pivot_entry) in inverse_row.iter_mut().zip(&pivot_inverse) {
                            *entry += scale * *pivot_entry;
                        }
                        for (entry, pivot_entry) in augmented_row.iter_mut().zip(&pivot_augmented) {
                            *entry += scale * *pivot_entry;
                        }
                    }
                }
                for (row, (inverse_row, (augmented_row, expected_value))) in inverse
                    .iter()
                    .zip(augmented.iter().zip(&expected))
                    .enumerate()
                {
                    assert_eq!(augmented_row[lanes], *expected_value);
                    for (col, value) in inverse_row.iter().take(lanes).enumerate() {
                        let expected_entry = if row == col {
                            F128::one()
                        } else {
                            F128::zero()
                        };
                        assert_eq!(*value, expected_entry);
                    }
                }
                let changed: Vec<_> = expected
                    .iter()
                    .enumerate()
                    .map(|(v, value)| {
                        *value
                            + if v == column % lanes {
                                F128::one()
                            } else {
                                F128::zero()
                            }
                    })
                    .collect();
                let native_column_differs = expected != changed;
                let scalar_column_differs = (0..lanes).any(|u| {
                    let x = representative + F128::from_raw(u as u128);
                    let encode = |lane_values: &[F128]| {
                        lane_values
                            .iter()
                            .enumerate()
                            .map(|(v, value)| *value * native_novel(v, x))
                            .sum::<F128>()
                    };
                    encode(&expected) != encode(&changed)
                });
                assert_eq!(native_column_differs, scalar_column_differs);
            }
        }
    }
}

// keep: (c) Tiny-domain interpolation recovers novel-basis coefficients
#[test]
fn every_tiny_domain_interpolates_back_to_novel_basis_coefficients() {
    for d in 0..=5 {
        for c in 0..=d {
            let dimension = 1usize << c;
            let message: Vec<_> = (0..dimension)
                .map(|i| F128::from_raw((i as u128 + 1).rotate_left(101) ^ (31 * i as u128 + 7)))
                .collect();
            let all: Vec<_> = (0..1usize << d).collect();
            let code = final_code(c, d, &all, &message).unwrap();
            // Root products construct the interpolation matrix independently
            // of the production evaluator's triangular subspace constants.
            let subspace = |l: usize, x: F128| {
                (0..1u128 << l).fold(F128::one(), |product, root| {
                    product * (x + F128::from_raw(root))
                })
            };
            let mut matrix: Vec<Vec<F128>> = (0..1usize << d)
                .map(|position| {
                    let x = F128::from_raw(position as u128);
                    let factors: Vec<_> = (0..c)
                        .map(|l| {
                            subspace(l, x)
                                * subspace(l, F128::from_raw(1u128 << l)).inverse().unwrap()
                        })
                        .collect();
                    let mut row: Vec<_> = (0..dimension)
                        .map(|w| {
                            factors
                                .iter()
                                .enumerate()
                                .filter(|(l, _)| (w >> l) & 1 != 0)
                                .fold(F128::one(), |product, (_, factor)| product * *factor)
                        })
                        .collect();
                    row.push(code[position]);
                    row
                })
                .collect();
            for pivot in 0..dimension {
                let row = matrix
                    .iter()
                    .enumerate()
                    .skip(pivot)
                    .find(|(_, row)| row[pivot] != F128::zero())
                    .map(|(row, _)| row)
                    .unwrap();
                matrix.swap(pivot, row);
                let scale = matrix[pivot][pivot].inverse().unwrap();
                for entry in &mut matrix[pivot] {
                    *entry *= scale;
                }
                let pivot_row = matrix[pivot].clone();
                for (row, entries) in matrix.iter_mut().enumerate() {
                    if row == pivot {
                        continue;
                    }
                    let scale = entries[pivot];
                    for (entry, pivot_entry) in entries.iter_mut().zip(&pivot_row) {
                        *entry += scale * *pivot_entry;
                    }
                }
            }
            let interpolated: Vec<_> = matrix
                .iter()
                .take(dimension)
                .map(|row| row[dimension])
                .collect();
            assert_eq!(interpolated, message, "c={c},d={d}");
            assert!(matrix
                .iter()
                .skip(dimension)
                .flatten()
                .all(|entry| *entry == F128::zero()));
        }
    }
}

// keep: (c) Novel recurrence agrees with normalized subspace root products
#[test]
fn novel_recurrence_is_the_normalized_subspace_polynomial() {
    // Ŵ_l(β_l) = 1 fixes κ_{l−1} given Ŵ_{l−1}; Ŵ_l(β_i) = 0 for i < l.
    let mut y = [F128::zero(); 33];
    for i in 0..33 {
        coordinates(1 << i, &mut y);
        for (l, value) in y.iter().enumerate().skip(i) {
            assert_eq!(*value, if i == l { F128::one() } else { F128::zero() });
        }
    }
    let subspace = |l: usize, x: F128| {
        (0..1u128 << l).fold(F128::one(), |p, root| p * (x + F128::from_raw(root)))
    };
    // s_l(β_l) against root products, and κ_l = s_l(β_l)²/s_{l+1}(β_{l+1}).
    let at_basis = SUBSPACE_AT_BASIS.map(F128::from_raw);
    for (l, value) in at_basis.iter().enumerate().take(9) {
        assert_eq!(*value, subspace(l, F128::from_raw(1 << l)));
    }
    for (l, kappa) in STEPS.iter().enumerate().take(at_basis.len() - 1) {
        assert_eq!(
            F128::from_raw(*kappa) * at_basis[l + 1],
            at_basis[l] * at_basis[l]
        );
    }
    let table = DomainTable::<F128>::new(32, 32).unwrap();
    // keep: (a) WHIR domain validation accepts both dimensions at the cap
    assert!(table.validate_dimensions(32, 32).is_ok());
    let q: Vec<_> = (0..32u128)
        .map(|l| u128::from(l % 5 != 3) * ((l + 3).rotate_left(71) ^ (l * 0x9e37_79b9 + 1)))
        .map(F128::from_raw)
        .collect();
    let weights = QueryWeights::new(&q).unwrap();
    for x in [0, 1, 0x8000_0000, 0xdead_beef, u32::MAX] {
        let expected = q.iter().enumerate().fold(F128::one(), |product, (l, q_l)| {
            product * (F128::one() + *q_l + *q_l * table.w_hat(l, x))
        });
        assert_eq!(weights.at(x), expected, "x={x:#x}");
    }
    let mut seed = 0x2545_f491_u32;
    for _ in 0..64 {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        coordinates(seed as usize, &mut y);
        for (l, w) in y.iter().enumerate().take(32) {
            assert_eq!(*w, table.w_hat(l, seed));
            if l <= 8 {
                let x = F128::from_raw(u128::from(seed));
                assert_eq!(*w * subspace(l, F128::from_raw(1 << l)), subspace(l, x));
            }
        }
    }
}

// keep: (e) Final code evaluation rejects positions outside the domain
#[test]
fn final_code_at_any_positions_matches_encoding_by_definition() {
    let mut seed = 0x9e37_79b9_u64;
    let mut next = |bound: usize| {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) as usize % bound
    };
    for c in 0..=6 {
        let message: Vec<_> = (0..1u128 << c)
            .map(|i| F128::from_raw((i + 11).rotate_left(83) ^ (i * 0x6a09_e667 + 5)))
            .collect();
        for d in c..=c + 3 {
            let expected = encode_by_definition(&message, c, d, 1).unwrap();
            let all: Vec<_> = (0..1usize << d).collect();
            assert_eq!(final_code(c, d, &all, &message).unwrap(), expected);
            for (x, value) in expected.iter().enumerate() {
                assert_eq!(final_code(c, d, &[x], &message).unwrap(), [*value]);
            }
            for count in [2, 3, 5, 9] {
                let mut positions: Vec<_> = (0..count).map(|_| next(1 << d)).collect();
                let code = final_code(c, d, &positions, &message).unwrap();
                let by_definition: Vec<_> = positions.iter().map(|&x| expected[x]).collect();
                assert_eq!(code, by_definition, "unsorted c={c} d={d}");
                positions.sort_unstable();
                let code = final_code(c, d, &positions, &message).unwrap();
                let by_definition: Vec<_> = positions.iter().map(|&x| expected[x]).collect();
                assert_eq!(code, by_definition, "sorted c={c} d={d}");
            }
            assert_eq!(final_code(c, d, &[], &message).unwrap(), []);
            assert_eq!(
                final_code(c, d, &[0, 1 << d], &message),
                Err(WhirError::FinalCodeMismatch { position: 1 << d })
            );
        }
    }
}

// keep: (c) Maximum-dimension evaluation agrees with root products
#[test]
fn final_code_at_the_top_of_the_largest_domain() {
    // `Ŵ_l = s_l/s_l(β_l)` by root products, independent of the recurrence.
    let subspace = |l: usize, x: F128| {
        (0..1u128 << l).fold(F128::one(), |p, root| p * (x + F128::from_raw(root)))
    };
    let message: Vec<_> = (0..8u128)
        .map(|i| F128::from_raw((i + 5).rotate_left(77) ^ (i * 0x510e_527f + 3)))
        .collect();
    let positions = [0xffff_fff0, 0xffff_fff3, 0xffff_ffff, 0x8000_0005, 7];
    let code = final_code(3, 32, &positions, &message).unwrap();
    for (&x, value) in positions.iter().zip(code) {
        let point = F128::from_raw(x as u128);
        let w: Vec<_> = (0..3)
            .map(|l| subspace(l, point) * subspace(l, F128::from_raw(1 << l)).inverse().unwrap())
            .collect();
        let expected = message
            .iter()
            .enumerate()
            .map(|(k, m)| {
                (0..3)
                    .filter(|l| (k >> l) & 1 != 0)
                    .fold(*m, |product, l| product * w[l])
            })
            .sum::<F128>();
        assert_eq!(value, expected, "x={x:#x}");
    }
}
