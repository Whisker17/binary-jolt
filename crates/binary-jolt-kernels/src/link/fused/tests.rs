#![expect(
    clippy::unwrap_used,
    reason = "independent polynomial ground truth uses checked fixture geometry"
)]
use super::*;
use jolt_field::{One, Zero};

#[test]
fn rounds_evaluate_products_of_the_original_multilinear_columns() {
    for use_eq in [false, true] {
        let eq_point = [
            F128::zero(),
            F128::one(),
            F128::from_raw(13),
            F128::from_raw(27),
        ];
        let mut columns: Vec<Vec<_>> = (0..6)
            .map(|column| {
                (0..16)
                    .map(|row| {
                        if column < 2 {
                            F128::from_raw(((row >> column) & 1) as u128)
                        } else {
                            F128::from_raw((17 + row * (column + 1)) as u128)
                        }
                    })
                    .collect()
            })
            .collect();
        if use_eq {
            columns[0] = (0..16)
                .map(|row| {
                    eq_point
                        .iter()
                        .enumerate()
                        .map(|(bit, &p)| {
                            if row >> bit & 1 == 1 {
                                p
                            } else {
                                F128::one() + p
                            }
                        })
                        .product()
                })
                .collect();
        }
        let terms = [
            vec![(3, vec![0, 2, 3, 4]), (5, vec![1, 2, 3, 4])],
            vec![
                (7, vec![2, 3, 4]),
                (11, vec![2, 5]),
                (13, Vec::new()),
                (17, vec![2, 2, 3]),
            ],
        ];
        let inputs = terms
            .iter()
            .map(|terms| {
                terms
                    .iter()
                    .map(|(c, f)| ProductTerm {
                        coefficient: F128::from_raw(*c),
                        factors: f.clone(),
                    })
                    .collect()
            })
            .collect();
        let values: Vec<RecordColumn> = columns.iter().cloned().map(Into::into).collect();
        let mut kernels = if use_eq {
            FusedRecordKernel::with_eq(4, values, inputs, &eq_point, F128::one()).unwrap()
        } else {
            FusedRecordKernel::new(4, values, inputs).unwrap()
        };
        let mut point = Vec::new();
        let at = |column: usize, point: &[F128]| -> F128 {
            columns[column]
                .iter()
                .enumerate()
                .map(|(index, &v)| {
                    v * point
                        .iter()
                        .enumerate()
                        .map(|(bit, &x)| {
                            if index >> bit & 1 == 1 {
                                x
                            } else {
                                F128::one() + x
                            }
                        })
                        .product::<F128>()
                })
                .sum()
        };
        let mut claims: Vec<_> = kernels.iter().map(|k| k.initial_sum().unwrap()).collect();
        for round in 0..4 {
            let r = [
                F128::one(),
                F128::zero(),
                F128::from_raw(31),
                F128::from_raw(37),
            ][round];
            for (member, kernel) in kernels.iter_mut().enumerate() {
                let poly = kernel
                    .prove_round(point.last().copied(), round, claims[member])
                    .unwrap();
                for y in [F128::zero(), F128::one(), F128::from_raw(7)] {
                    let expected: F128 = (0..1usize << (3 - round))
                        .map(|row| {
                            let p: Vec<_> = point
                                .iter()
                                .copied()
                                .chain([y])
                                .chain(
                                    (0..3 - round)
                                        .map(|bit| F128::from_raw(((row >> bit) & 1) as u128)),
                                )
                                .collect();
                            terms[member]
                                .iter()
                                .map(|(c, f)| {
                                    F128::from_raw(*c)
                                        * f.iter().map(|&col| at(col, &p)).product::<F128>()
                                })
                                .sum::<F128>()
                        })
                        .sum();
                    assert_eq!(poly.evaluate(y), expected);
                }
                claims[member] = poly.evaluate(r);
            }
            point.push(r);
        }
        for kernel in &mut kernels {
            kernel.finish_rounds(*point.last().unwrap()).unwrap();
        }
        let expected: Vec<_> = (0..columns.len()).map(|col| at(col, &point)).collect();
        for kernel in &kernels {
            assert_eq!(kernel.endpoint().unwrap(), expected);
        }
    }
}

#[test]
fn reused_polynomial_workspaces_preserve_products_at_arbitrary_points() {
    let evaluate = |coefficients: &[F128], x: F128| {
        coefficients
            .iter()
            .rev()
            .fold(F128::zero(), |sum, &c| sum * x + c)
    };
    let mut output = vec![F128::zero(); 40];
    for a_len in 0..20 {
        for b_len in 0..20 {
            let mut a: Vec<_> = (0..a_len)
                .map(|i| F128::from_raw((i * 17 + a_len) as u128))
                .collect();
            let mut b: Vec<_> = (0..b_len)
                .map(|i| F128::from_raw((i * 29 + b_len) as u128))
                .collect();
            if a_len % 3 == 0 {
                if let Some(last) = a.last_mut() {
                    *last = F128::zero();
                }
            }
            if b_len % 2 == 0 {
                if let Some(last) = b.last_mut() {
                    *last = F128::zero();
                }
            }
            let scale = [F128::from_raw(19)];
            let len = polynomial::product_into(&a, &b, &mut output);
            for x in [F128::zero(), F128::one(), F128::from_raw(53)] {
                assert_eq!(
                    evaluate(&output[..len], x),
                    evaluate(&a, x) * evaluate(&b, x)
                );
            }
            let parts = [a.as_slice(), b.as_slice(), scale.as_slice()];
            let len = polynomial::product_many_into(parts.into_iter(), &mut output);
            for x in [F128::zero(), F128::one(), F128::from_raw(71)] {
                assert_eq!(
                    evaluate(&output[..len], x),
                    parts.iter().map(|p| evaluate(p, x)).product()
                );
            }
        }
    }
}
