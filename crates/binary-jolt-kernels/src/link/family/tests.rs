#![expect(
    clippy::unwrap_used,
    reason = "independent sumcheck ground truth uses checked fixture geometry"
)]
use super::*;

fn values(seed: &mut u128, len: usize) -> Vec<F128> {
    (0..len)
        .map(|_| {
            *seed = seed
                .wrapping_mul(0x2545_f491_4f6c_dd1d)
                .wrapping_add(0x9e37_79b9);
            F128::from_raw(*seed)
        })
        .collect()
}

fn factor(seed: &mut u128, low: Range<usize>, high: Range<usize>) -> FamilyFactor {
    let len = 1 << (low.len() + high.len());
    FamilyFactor {
        low,
        high,
        values: values(seed, len),
        tail: Vec::new(),
    }
}

/// A factor over `low` and the records whose rows past `live` repeat
/// `tail`, or a zero tail when `zero`.
fn tailed(seed: &mut u128, low: Range<usize>, shape: FamilyShape, zero: bool) -> FamilyFactor {
    let lanes = 1 << low.len();
    let tail = if zero {
        vec![F128::from_raw(0); lanes]
    } else {
        values(seed, lanes)
    };
    FamilyFactor {
        low,
        high: shape.lanes..shape.lanes + shape.records,
        values: values(seed, shape.live * lanes),
        tail,
    }
}

/// The table on the cube of variables `from..variables`, from the tensor
/// definition, each record past the live ones repeating the tail.
fn dense(factors: &[&FamilyFactor], from: usize, variables: usize) -> Vec<F128> {
    (0..1usize << (variables - from))
        .map(|row| {
            factors.iter().fold(F128::from_raw(1), |value, factor| {
                let index = (factor.low.clone().chain(factor.high.clone()))
                    .enumerate()
                    .map(|(bit, variable)| (row >> (variable - from) & 1) << bit)
                    .sum::<usize>();
                let entry = (factor.values.get(index).copied())
                    .unwrap_or_else(|| factor.tail[index % factor.tail.len()]);
                value * entry
            })
        })
        .collect()
}

/// `table` with its lowest variable bound to `r`.
fn bind(table: &[F128], r: F128) -> Vec<F128> {
    (table.chunks(2))
        .map(|pair| pair[0] + r * (pair[0] + pair[1]))
        .collect()
}

/// The sum over the rows of `tables` of `products`.
fn sum(products: &[(F128, Vec<usize>)], tables: &[Vec<F128>]) -> F128 {
    (0..tables.first().map_or(1, Vec::len))
        .map(|row| {
            (products.iter())
                .map(|(coefficient, factors)| {
                    (factors.iter())
                        .fold(*coefficient, |value, &column| value * tables[column][row])
                })
                .sum::<F128>()
        })
        .sum()
}

/// Drives every member's rounds over one challenge per family variable and
/// checks against the dense tables each member's initial sum, each round
/// polynomial (its degree bound and its values at one more point than that
/// bound), its terminal claim and its endpoint.
fn prove(
    shape: FamilyShape,
    factors: Vec<FamilyFactor>,
    tables: Vec<Vec<usize>>,
    members: Vec<FamilyMember>,
) {
    let mut seed = 11;
    let variables = shape.lanes + shape.records;
    let mut dense_tables: Vec<Vec<_>> = (members.iter())
        .map(|member| {
            (member.columns.iter())
                .map(|&table| {
                    let table: Vec<_> = tables[table].iter().map(|&f| &factors[f]).collect();
                    dense(&table, member.offset, variables)
                })
                .collect()
        })
        .collect();
    let products: Vec<Vec<_>> = (members.iter())
        .map(|member| {
            (member.terms.iter())
                .map(|term| (term.coefficient, term.factors.clone()))
                .collect()
        })
        .collect();
    let expected: Vec<F128> = (products.iter().zip(&dense_tables))
        .map(|(products, tables)| sum(products, tables))
        .collect();
    let mut kernels = FamilyKernel::build(shape, factors, tables, members).unwrap();
    let mut claims: Vec<_> = kernels
        .iter()
        .map(|kernel| kernel.initial_sum().unwrap())
        .collect();
    assert_eq!(claims, expected);
    let challenges = values(&mut seed, variables);
    for (variable, &challenge) in challenges.iter().enumerate() {
        let members = kernels.iter_mut().zip(&mut claims).zip(&mut dense_tables);
        for (((kernel, claim), tables), products) in members.zip(&products) {
            let Some(round) = variable.checked_sub(kernel.offset) else {
                continue;
            };
            let previous = (round > 0).then(|| challenges[variable - 1]);
            let polynomial = kernel.prove_round(previous, round, *claim).unwrap();
            let degree = (products.iter().map(|(_, factors)| factors.len()).max()).unwrap_or(0);
            assert!(polynomial.coefficients().len() <= degree + 1);
            for point in (0..=degree as u128).map(F128::from_raw) {
                let at: Vec<_> = tables.iter().map(|table| bind(table, point)).collect();
                assert_eq!(polynomial.evaluate(point), sum(products, &at));
            }
            *tables = tables.iter().map(|table| bind(table, challenge)).collect();
            *claim = polynomial.evaluate(challenge);
        }
    }
    for kernel in kernels.iter_mut().filter(|kernel| kernel.rounds > 0) {
        kernel.finish_rounds(challenges[variables - 1]).unwrap();
    }
    for (((kernel, claim), tables), products) in
        kernels.iter().zip(claims).zip(dense_tables).zip(&products)
    {
        assert_eq!(claim, sum(products, &tables));
        let opened: Vec<_> = tables.iter().map(|table| table[0]).collect();
        assert_eq!(kernel.endpoint().unwrap(), opened);
    }
}

// keep: (c) every member's rounds, none included, form a valid sumcheck of its products over shared split tables with live prefixes and tails
#[test]
fn members_prove_their_products_over_shared_tables() {
    let (lanes, records) = (2, 3);
    let variables = lanes + records;
    for (live, whole) in [(0, false), (5, false), (8, false), (5, true)] {
        let mut seed = 7 + live as u128;
        let shape = FamilyShape {
            lanes,
            records,
            live,
        };
        let factors = vec![
            tailed(&mut seed, 0..lanes, shape, false),
            tailed(&mut seed, 1..lanes, shape, true),
            factor(&mut seed, lanes..lanes, lanes..lanes + 1),
            factor(&mut seed, lanes + 1..variables, variables..variables),
            factor(&mut seed, 0..lanes, variables..variables),
            tailed(&mut seed, lanes..lanes, shape, false),
            factor(&mut seed, 0..lanes, lanes..variables),
            factor(&mut seed, variables..variables, variables..variables),
            factor(&mut seed, variables..variables, variables..variables),
            tailed(&mut seed, lanes..lanes, shape, true),
            factor(&mut seed, 0..lanes, lanes..lanes + 1),
        ];
        let tables = vec![
            vec![0],
            vec![1],
            vec![2, 3],
            vec![4],
            vec![5],
            vec![6],
            vec![7],
            vec![8],
            vec![9],
            vec![10, 3],
        ];
        let coefficients = values(&mut seed, 4);
        let term = |coefficient: usize, factors: Vec<usize>| ProductTerm {
            coefficient: coefficients[coefficient],
            factors,
        };
        let mut members = vec![
            FamilyMember {
                offset: 0,
                columns: vec![0, 1, 3, 5, 2, 9],
                terms: vec![
                    term(0, vec![0, 1, 2]),
                    term(1, vec![3, 1, 3]),
                    term(2, vec![1, 4, 3]),
                    term(3, vec![5, 1]),
                ],
            },
            FamilyMember {
                offset: lanes,
                columns: vec![2, 4, 8, 6],
                terms: vec![
                    term(3, vec![0, 1, 2]),
                    term(0, vec![0]),
                    term(1, vec![0, 1, 1]),
                    term(2, vec![0, 3, 1]),
                    term(2, vec![1, 3]),
                    term(1, vec![3]),
                ],
            },
            FamilyMember {
                offset: variables,
                columns: vec![6, 7],
                terms: vec![term(1, vec![0, 1]), term(2, vec![1])],
            },
        ];
        if whole {
            members.push(FamilyMember {
                offset: 0,
                columns: vec![0, 2],
                terms: vec![term(3, vec![0, 1])],
            });
        }
        prove(shape, factors, tables, members);
    }
}

// keep: (a) the public family constructor rejects geometry its views could not prove: an overflowing shape, a reversed factor range, an unread member column outside the tables, and a family no view binds from variable 0
#[test]
fn build_rejects_geometry_its_views_cannot_prove() {
    let shape = FamilyShape {
        lanes: 1,
        records: 1,
        live: 2,
    };
    let build = |shape, factor: FamilyFactor, offset, columns: Vec<usize>| {
        let terms = vec![ProductTerm {
            coefficient: F128::from_raw(1),
            factors: vec![0],
        }];
        let member = FamilyMember {
            offset,
            columns,
            terms: if offset == 0 { Vec::new() } else { terms },
        };
        FamilyKernel::build(shape, vec![factor], vec![vec![0]], vec![member]).err()
    };
    let mut seed = 3;
    let overflowing = FamilyShape {
        lanes: usize::MAX,
        ..shape
    };
    assert!(matches!(
        build(overflowing, factor(&mut seed, 0..2, 2..2), 0, vec![0]),
        Some(RecordKernelError::Rounds { .. })
    ));
    let reversed = FamilyFactor {
        low: Range { start: 64, end: 0 },
        high: 2..2,
        values: vec![F128::from_raw(1)],
        tail: Vec::new(),
    };
    assert!(matches!(
        build(shape, reversed, 0, vec![0]),
        Some(RecordKernelError::Scope { column: 0, .. })
    ));
    assert!(matches!(
        build(shape, factor(&mut seed, 0..2, 2..2), 0, vec![0, 5]),
        Some(RecordKernelError::Column {
            column: 5,
            columns: 1
        })
    ));
    assert!(matches!(
        build(shape, factor(&mut seed, 1..2, 2..2), 1, vec![0]),
        Some(RecordKernelError::Schedule)
    ));
}
