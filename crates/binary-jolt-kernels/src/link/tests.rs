#![expect(
    clippy::unwrap_used,
    reason = "checked literal tables and completed sumcheck fixtures"
)]

use super::{
    ColumnTable, PendingFolds, ProductTerm, RecordColumn, RecordKernel, RecordKernelError,
    SharedColumnTable, SharedLevelStorage, SharedLevelView, SharedRecordTable,
};
use jolt_field::{One, Zero, F128};
use jolt_sumcheck::ProveRounds;
use rayon::prelude::*;
use rayon::ThreadPoolBuilder;
use std::sync::Arc;

fn table() -> SharedRecordTable {
    SharedRecordTable::new(
        10,
        (0..769).map(|row| F128::from_raw(3 * row + 7)).collect(),
        vec![F128::from_raw(19), F128::from_raw(23)],
    )
    .unwrap()
}

#[test]
fn shared_fold_prefix_expires_when_the_last_active_consumer_advances() {
    let table = table();
    let mut consumers: [_; 6] = std::array::from_fn(|_| table.level(0).unwrap());
    for current in &mut consumers {
        *current = table.bind(0, F128::from_raw(31), current).unwrap();
    }
    assert!(consumers
        .iter()
        .all(|level| Arc::ptr_eq(level, &consumers[0])));
    let first = Arc::downgrade(&consumers[0]);
    for current in &mut consumers[..5] {
        *current = table.bind(1, F128::from_raw(37), current).unwrap();
    }
    assert!(first.upgrade().is_some());
    consumers[5] = table.bind(1, F128::from_raw(37), &consumers[5]).unwrap();
    assert!(first.upgrade().is_none());
    assert!(consumers
        .iter()
        .all(|level| Arc::ptr_eq(level, &consumers[0])));
    assert!(table.level(0).is_ok());
}

// keep: (c) consumers folding one table from Rayon workers share the direct fold
#[test]
fn concurrent_consumers_share_a_parallel_fold() {
    let values: Vec<_> = (0..1 << 13)
        .map(|row| F128::from_raw(5 * row + 3))
        .collect();
    let table = SharedRecordTable::new(13, values.clone(), vec![F128::zero()]).unwrap();
    let challenges = [F128::from_raw(41), F128::from_raw(43)];
    let pool = ThreadPoolBuilder::new().num_threads(2).build().unwrap();
    let levels: Vec<_> = pool.install(|| {
        (0..16)
            .into_par_iter()
            .map(|_| {
                let mut level = table.level(0).unwrap();
                for (coordinate, &challenge) in challenges.iter().enumerate() {
                    level = table.bind(coordinate, challenge, &level).unwrap();
                }
                level
            })
            .collect()
    });
    let mut expected = values;
    for challenge in challenges {
        expected = (expected.chunks(2))
            .map(|pair| pair[0] + challenge * (pair[0] + pair[1]))
            .collect();
    }
    for level in &levels {
        assert!((0..expected.len()).all(|row| level.at(row) == expected[row]));
    }
}

// keep: (c) a pending fold installs the level every consumer of the factor binds to
#[test]
fn pending_folds_install_the_level_consumers_bind() {
    let low = SharedRecordTable::new(
        2,
        [3, 5, 11, 17].map(F128::from_raw).to_vec(),
        vec![F128::zero()],
    )
    .unwrap();
    let high =
        SharedRecordTable::new(3, vec![F128::from_raw(23)], vec![F128::from_raw(37)]).unwrap();
    let tensor = SharedRecordTable::tensor(low.clone(), high).unwrap();
    let make = |table, rounds| {
        RecordKernel::from_shared(
            rounds,
            vec![SharedColumnTable {
                table,
                variables: vec![true; rounds],
                common_weight: false,
            }],
            vec![ProductTerm {
                coefficient: F128::one(),
                factors: vec![0],
            }],
        )
        .unwrap()
    };
    let mut kernels = [make(tensor, 5), make(low.clone(), 2)];
    let challenge = F128::from_raw(41);
    let mut pending = PendingFolds::default();
    for kernel in &kernels {
        pending.append(kernel.pending_folds());
    }
    let binds: Vec<_> = pending.shared().collect();
    assert_eq!(binds.len(), 2);
    assert_eq!(binds[0].coordinate, 0);
    assert_eq!(binds[1].coordinate, 0);
    assert!(matches!(
        binds[0].current.storage(),
        SharedLevelStorage::Tensor { low, .. } if low.identity() == binds[1].current.identity()
    ));
    let folded = pending.fold(challenge).unwrap();
    let level = low.level(1).unwrap();
    let levels: Vec<_> = folded.levels().collect();
    assert_eq!(levels.len(), 1);
    assert_eq!(
        levels[0].identity(),
        SharedLevelView::new(&level).identity()
    );
    for kernel in &mut kernels {
        kernel.bind(challenge).unwrap();
    }
    let bound =
        |kernel: &RecordKernel| Arc::clone(&kernel.shared.as_ref().unwrap().columns[0].values);
    assert!(Arc::ptr_eq(
        &bound(&kernels[0]).tensor.as_ref().unwrap().0,
        &level
    ));
    assert!(Arc::ptr_eq(&bound(&kernels[1]), &level));
}

#[test]
fn released_initial_prefix_remains_available_until_every_consumer_advances() {
    let table = table();
    let mut consumers: [_; 6] = std::array::from_fn(|_| table.level(0).unwrap());
    let initial = Arc::downgrade(&consumers[0]);
    table.release_initial().unwrap();
    for current in &mut consumers[..5] {
        *current = table.bind(0, F128::from_raw(31), current).unwrap();
    }
    assert!(initial.upgrade().is_some());
    consumers[5] = table.bind(0, F128::from_raw(31), &consumers[5]).unwrap();
    assert!(initial.upgrade().is_none());
    assert!(matches!(
        table.level(0),
        Err(RecordKernelError::SharedState)
    ));
    consumers[0] = table.bind(1, F128::from_raw(37), &consumers[0]).unwrap();
    assert!(matches!(
        table.bind(1, F128::from_raw(38), &consumers[1]),
        Err(RecordKernelError::SharedChallenge { coordinate: 1 })
    ));
    assert!(matches!(
        RecordKernel::from_shared(
            10,
            vec![SharedColumnTable {
                table,
                variables: vec![true; 10],
                common_weight: false,
            }],
            vec![ProductTerm {
                coefficient: F128::from_raw(1),
                factors: vec![0],
            }],
        ),
        Err(RecordKernelError::SharedState)
    ));
}

#[test]
fn lagging_consumers_recompute_released_folds_and_reject_archived_challenge_changes() {
    let table = table();
    let base = table.level(0).unwrap();
    table.release_initial().unwrap();
    let first = table.bind(0, F128::from_raw(31), &base).unwrap();
    let released = Arc::downgrade(&first);
    let head = table.bind(1, F128::from_raw(37), &first).unwrap();
    drop(first);
    assert!(released.upgrade().is_none());
    let replay = table.bind(0, F128::from_raw(31), &base).unwrap();
    for row in 0..replay.size {
        let low = base.at(2 * row);
        assert_eq!(
            replay.at(row),
            low + F128::from_raw(31) * (low + base.at(2 * row + 1))
        );
    }
    let replay_head = table.bind(1, F128::from_raw(37), &replay).unwrap();
    assert!(Arc::ptr_eq(&head, &replay_head));
    assert!(matches!(
        table.bind(0, F128::from_raw(32), &base),
        Err(RecordKernelError::SharedChallenge { coordinate: 0 })
    ));
}

#[test]
fn releasing_a_tensor_propagates_to_factors_without_dropping_a_lagging_factor() {
    let low = SharedRecordTable::new(
        1,
        vec![F128::from_raw(3), F128::from_raw(5)],
        vec![F128::from_raw(0)],
    )
    .unwrap();
    let high = SharedRecordTable::new(
        1,
        vec![F128::from_raw(11), F128::from_raw(17)],
        vec![F128::from_raw(0)],
    )
    .unwrap();
    let low_initial = Arc::downgrade(&low.level(0).unwrap());
    let mut tail = high.level(0).unwrap();
    let high_initial = Arc::downgrade(&tail);
    let tensor = SharedRecordTable::tensor(low, high.clone()).unwrap();
    let mut full = tensor.level(0).unwrap();
    tensor.release_initial().unwrap();
    full = tensor.bind(0, F128::from_raw(23), &full).unwrap();
    assert!(low_initial.upgrade().is_none());
    full = tensor.bind(1, F128::from_raw(29), &full).unwrap();
    assert!(high_initial.upgrade().is_some());
    tail = high.bind(0, F128::from_raw(29), &tail).unwrap();
    assert!(high_initial.upgrade().is_none());
    let low_value = F128::from_raw(3) + F128::from_raw(23) * F128::from_raw(0x03 ^ 0x05);
    let high_value = F128::from_raw(11) + F128::from_raw(29) * F128::from_raw(0x0b ^ 0x11);
    assert_eq!(full.at(0), low_value * high_value);
    assert_eq!(tail.at(0), high_value);
}

fn evaluate(table: &[F128], point: &[F128]) -> F128 {
    table
        .iter()
        .enumerate()
        .map(|(row, &value)| {
            point.iter().enumerate().fold(value, |value, (bit, &r)| {
                value * (F128::from_raw(1) + r + F128::from_raw((row >> bit & 1) as u128))
            })
        })
        .sum()
}

fn finish(kernel: &mut RecordKernel, point: &[F128]) -> F128 {
    let mut claim = kernel.initial_sum();
    let mut bind = None;
    for (round, &challenge) in point.iter().enumerate() {
        let polynomial = kernel.prove_round(bind, round, claim).unwrap();
        assert_eq!(
            polynomial.evaluate(F128::from_raw(0)) + polynomial.evaluate(F128::from_raw(1)),
            claim
        );
        claim = polynomial.evaluate(challenge);
        bind = Some(challenge);
    }
    kernel.finish_rounds(*point.last().unwrap()).unwrap();
    claim
}

#[test]
fn tensor_factors_support_member_order_replay_against_dense_multilinear_values() {
    let low_values = [3, 5, 11, 17].map(F128::from_raw);
    let high_values = [23, 29, 37, 37, 37, 37, 37, 37].map(F128::from_raw);
    let low = SharedRecordTable::new(2, low_values.to_vec(), vec![F128::from_raw(0)]).unwrap();
    let high =
        SharedRecordTable::new(3, high_values[..2].to_vec(), vec![F128::from_raw(37)]).unwrap();
    let tensor = SharedRecordTable::tensor(low, high.clone()).unwrap();
    let make = |table, rounds| {
        RecordKernel::from_shared(
            rounds,
            vec![SharedColumnTable {
                table,
                variables: vec![true; rounds],
                common_weight: false,
            }],
            vec![ProductTerm {
                coefficient: F128::from_raw(1),
                factors: vec![0, 0],
            }],
        )
        .unwrap()
    };
    let mut full = make(tensor.clone(), 5);
    let mut tail = make(high, 3);
    let point = [41, 43, 47, 53, 59].map(F128::from_raw);
    let value = evaluate(&low_values, &point[..2]) * evaluate(&high_values, &point[2..]);
    assert_eq!(finish(&mut full, &point), value * value);
    assert_eq!(full.endpoint().unwrap(), vec![value]);
    let tail_value = evaluate(&high_values, &point[2..]);
    assert_eq!(finish(&mut tail, &point[2..]), tail_value * tail_value);
    assert_eq!(tail.endpoint().unwrap(), vec![tail_value]);
    let mut late = make(tensor, 5);
    assert_eq!(finish(&mut late, &point), value * value);
    assert_eq!(late.endpoint().unwrap(), vec![value]);
}

#[test]
fn shared_products_match_dense_multilinear_values_with_constants_and_periodic_tails() {
    for weighted in [false, true] {
        let mut dense = vec![
            [0, 5, 13, 17, 13, 17, 13, 17].map(F128::from_raw),
            [3; 8].map(F128::from_raw),
            [0; 8].map(F128::from_raw),
            [19, 29, 23, 29, 23, 29, 23, 29].map(F128::from_raw),
        ];
        if weighted {
            dense.push([31, 37, 41, 43, 47, 53, 59, 61].map(F128::from_raw));
        }
        let mut terms = vec![
            ProductTerm {
                coefficient: F128::from_raw(5),
                factors: vec![0, 0, 1],
            },
            ProductTerm {
                coefficient: F128::from_raw(7),
                factors: vec![0, 2],
            },
            ProductTerm {
                coefficient: F128::from_raw(11),
                factors: vec![0, 3],
            },
            ProductTerm {
                coefficient: F128::from_raw(13),
                factors: vec![],
            },
            ProductTerm {
                coefficient: F128::from_raw(17),
                factors: vec![1, 1],
            },
        ];
        if weighted {
            for term in &mut terms {
                term.factors.push(4);
            }
        }
        for point in [[0, 1, 17], [19, 23, 1u128 << 100]].map(|p| p.map(F128::from_raw)) {
            let columns = dense
                .iter()
                .enumerate()
                .map(|(column, values)| SharedColumnTable {
                    table: if weighted && column == 4 {
                        SharedRecordTable::new(3, values.to_vec(), vec![F128::from_raw(0)])
                    } else {
                        SharedRecordTable::new(3, values[..2].to_vec(), values[2..4].to_vec())
                    }
                    .unwrap(),
                    variables: vec![true; 3],
                    common_weight: weighted && column == 4,
                })
                .collect();
            let expected = terms
                .iter()
                .map(|term| {
                    term.factors
                        .iter()
                        .fold(term.coefficient, |value, &column| {
                            value * evaluate(&dense[column], &point)
                        })
                })
                .sum::<F128>();
            let owned_terms = terms
                .iter()
                .map(|term| ProductTerm {
                    coefficient: term.coefficient,
                    factors: term.factors.clone(),
                })
                .collect();
            let mut kernel = RecordKernel::from_shared(3, columns, owned_terms).unwrap();
            assert_eq!(finish(&mut kernel, &point), expected);
        }
    }
}

#[test]
fn indexed_prefix_folds_and_replays_against_dense_multilinear_values() {
    let dense = [7, 3, 5, 7, 3, 13, 11, 13].map(F128::from_raw);
    let table = SharedRecordTable::indexed(
        3,
        vec![2, 0, 1, 2, 0],
        [3, 5, 7].map(F128::from_raw).to_vec(),
        [11, 13].map(F128::from_raw).to_vec(),
    )
    .unwrap();
    let point = [17, 23, 31].map(F128::from_raw);
    let base = table.level(0).unwrap();
    for (row, &value) in dense.iter().enumerate() {
        assert_eq!(base.at(row), value);
    }
    let first = table.bind(0, point[0], &base).unwrap();
    for row in 0..4 {
        assert_eq!(
            first.at(row),
            dense[2 * row] + point[0] * (dense[2 * row] + dense[2 * row + 1])
        );
    }
    let released = Arc::downgrade(&first);
    let head = table.bind(1, point[1], &first).unwrap();
    drop(first);
    assert!(released.upgrade().is_none());
    let replay = table.bind(0, point[0], &base).unwrap();
    assert!(Arc::ptr_eq(
        &head,
        &table.bind(1, point[1], &replay).unwrap()
    ));
    let expected = evaluate(&dense, &point);
    for _ in 0..2 {
        let mut kernel = RecordKernel::from_shared(
            3,
            vec![SharedColumnTable {
                table: table.clone(),
                variables: vec![true; 3],
                common_weight: false,
            }],
            vec![ProductTerm {
                coefficient: F128::from_raw(1),
                factors: vec![0, 0],
            }],
        )
        .unwrap();
        assert_eq!(finish(&mut kernel, &point), expected * expected);
        assert_eq!(kernel.endpoint().unwrap(), vec![expected]);
    }
}

#[test]
fn indexed_prefix_rejects_invalid_indices_and_dimensions() {
    let zero = F128::from_raw(0);
    assert!(matches!(
        SharedRecordTable::indexed(2, vec![0, 2], vec![zero; 2], vec![zero]),
        Err(RecordKernelError::PrefixIndex {
            row: 1,
            index: 2,
            values: 2
        })
    ));
    for lookup in [Vec::new(), vec![zero; 257]] {
        assert!(matches!(
            SharedRecordTable::indexed(2, Vec::new(), lookup, vec![zero]),
            Err(RecordKernelError::PrefixLookup { .. })
        ));
    }
    assert!(matches!(
        SharedRecordTable::indexed(2, vec![0; 5], vec![zero], vec![zero]),
        Err(RecordKernelError::Table {
            expected: 4,
            actual: 5,
            ..
        })
    ));
    assert!(matches!(
        SharedRecordTable::indexed(2, Vec::new(), vec![zero], vec![zero; 3]),
        Err(RecordKernelError::Table { .. })
    ));
}

#[test]
fn indexed_prefix_accepts_full_byte_lookup_and_empty_prefix() {
    let table = SharedRecordTable::indexed(
        0,
        vec![255],
        (0..256).map(F128::from_raw).collect(),
        vec![F128::from_raw(0)],
    )
    .unwrap();
    assert_eq!(table.level(0).unwrap().at(0), F128::from_raw(255));
    let table = SharedRecordTable::indexed(
        3,
        Vec::new(),
        vec![F128::from_raw(0)],
        [11, 13].map(F128::from_raw).to_vec(),
    )
    .unwrap();
    let level = table.level(0).unwrap();
    assert_eq!(level.at(0), F128::from_raw(11));
    assert_eq!(level.at(7), F128::from_raw(13));
}

#[test]
fn indexed_prefix_multilinear_extension_handles_repeated_and_distinct_pairs() {
    for values in [2, 16, 17] {
        let lookup = (0..values)
            .map(|index| F128::from_raw(3 + 5 * index as u128))
            .collect::<Vec<_>>();
        let indices = (0..512)
            .flat_map(|pair| [(pair / values % values) as u8, (pair % values) as u8])
            .collect::<Vec<_>>();
        let dense = indices
            .iter()
            .map(|&index| lookup[usize::from(index)])
            .collect::<Vec<_>>();
        for salt in [0, 19] {
            let table = SharedRecordTable::indexed(
                10,
                indices.clone(),
                lookup.clone(),
                vec![F128::from_raw(11)],
            )
            .unwrap();
            let point = (0..10)
                .map(|coordinate| F128::from_raw(salt + 17 * coordinate + (1u128 << 100)))
                .collect::<Vec<_>>();
            let expected = evaluate(&dense, &point);
            let mut kernel = RecordKernel::from_shared(
                10,
                vec![SharedColumnTable {
                    table: table.clone(),
                    variables: vec![true; 10],
                    common_weight: false,
                }],
                vec![ProductTerm {
                    coefficient: F128::from_raw(1),
                    factors: vec![0, 0],
                }],
            )
            .unwrap();
            assert_eq!(finish(&mut kernel, &point), expected * expected);
            assert_eq!(kernel.endpoint().unwrap(), vec![expected]);
        }
    }
}

#[test]
fn shared_zero_terms_preserve_multilinear_values_and_declared_degrees() {
    let zero = F128::from_raw(0);
    let one = F128::from_raw(1);
    let mut tables = vec![
        SharedRecordTable::new(3, vec![zero; 8], vec![one; 4]).unwrap(),
        SharedRecordTable::new(3, vec![zero; 7], [1, 2, 3, 0].map(F128::from_raw).to_vec())
            .unwrap(),
        SharedRecordTable::new(3, vec![zero; 6], [1, 2, 3, 0].map(F128::from_raw).to_vec())
            .unwrap(),
        SharedRecordTable::new(3, vec![zero; 7], [0, 0, 0, 1].map(F128::from_raw).to_vec())
            .unwrap(),
        SharedRecordTable::new(3, Vec::new(), [0, 1, 0, 0].map(F128::from_raw).to_vec()).unwrap(),
        SharedRecordTable::indexed(
            3,
            vec![0; 7],
            vec![zero, one],
            [1, 2, 3, 0].map(F128::from_raw).to_vec(),
        )
        .unwrap(),
        SharedRecordTable::indexed(3, vec![0, 0, 0, 0, 0, 0, 1], vec![zero, one], vec![zero])
            .unwrap(),
        SharedRecordTable::indexed(3, vec![0; 8], vec![zero, one], vec![one]).unwrap(),
    ];
    for (low, high) in [(zero, one), (one, zero), (one, one)] {
        tables.push(
            SharedRecordTable::tensor(
                SharedRecordTable::new(1, vec![low; 2], vec![one]).unwrap(),
                SharedRecordTable::new(2, vec![high; 4], vec![one]).unwrap(),
            )
            .unwrap(),
        );
    }
    tables.push(
        SharedRecordTable::tensor(
            SharedRecordTable::new(1, vec![zero, one], vec![one]).unwrap(),
            SharedRecordTable::new(2, vec![one; 4], vec![zero]).unwrap(),
        )
        .unwrap(),
    );
    for table in tables {
        let rounds = table.variables().unwrap();
        let point = [zero, one, F128::from_raw(1u128 << 100)];
        let mut level = table.level(0).unwrap();
        let dense = (0..level.size).map(|row| level.at(row)).collect::<Vec<_>>();
        for bound in 0..=rounds {
            assert_eq!(
                level.is_zero(),
                (0..level.size).all(|row| level.at(row) == zero)
            );
            for row in 0..level.size {
                assert_eq!(
                    level.at(row),
                    evaluate(&dense[row << bound..(row + 1) << bound], &point[..bound])
                );
            }
            if bound < rounds {
                level = table.bind(bound, point[bound], &level).unwrap();
            }
        }
        let value = evaluate(&dense, &point[..rounds]);
        for constant in [None, Some(F128::from_raw(7))] {
            let mut terms = vec![ProductTerm {
                coefficient: one,
                factors: vec![0, 0, 0],
            }];
            if let Some(coefficient) = constant {
                terms.push(ProductTerm {
                    coefficient,
                    factors: Vec::new(),
                });
            }
            let mut kernel = RecordKernel::from_shared(
                rounds,
                vec![SharedColumnTable {
                    table: table.clone(),
                    variables: vec![true; rounds],
                    common_weight: false,
                }],
                terms,
            )
            .unwrap();
            assert_eq!(kernel.degrees, vec![3; rounds]);
            assert_eq!(
                finish(&mut kernel, &point[..rounds]),
                value * value * value + constant.unwrap_or(zero)
            );
            assert_eq!(kernel.endpoint().unwrap(), vec![value]);
        }
    }
}

#[test]
fn shared_column_challenge_forks_evaluate_the_multilinear_extension() {
    for (prefix, tail) in [
        (vec![2, 3, 5, 11], 11),
        (vec![2, 3, 5], 11),
        (vec![2, 3, 5], 0),
        (Vec::new(), 11),
        (Vec::new(), 0),
    ] {
        let prefix: Vec<_> = prefix.into_iter().map(F128::from_raw).collect();
        let tail = F128::from_raw(tail);
        let values: [F128; 4] = std::array::from_fn(|row| prefix.get(row).copied().unwrap_or(tail));
        let column = RecordColumn::from_prefix(prefix, values.len(), tail).unwrap();
        for r in [F128::zero(), F128::one(), F128::from_raw(17)] {
            let first = column.successor(r);
            let second = column.clone().successor(r);
            for s in [F128::zero(), F128::one(), F128::from_raw(23)] {
                let weights = [
                    (F128::one() + r) * (F128::one() + s),
                    r * (F128::one() + s),
                    (F128::one() + r) * s,
                    r * s,
                ];
                let expected: F128 = values
                    .iter()
                    .zip(weights)
                    .map(|(&value, weight)| value * weight)
                    .sum();
                assert_eq!(first.successor(s).value(0), expected);
                assert_eq!(second.successor(s).value(0), expected);
            }
        }
        for (row, &value) in values.iter().enumerate() {
            assert_eq!(column.value(row), value);
        }
    }
    assert!(matches!(
        RecordColumn::from_prefix(vec![F128::one(); 3], 2, F128::zero()),
        Err(RecordKernelError::Prefix {
            actual: 3,
            logical_len: 2
        })
    ));
}

#[test]
fn compact_terms_match_the_full_multilinear_product() {
    let f = F128::from_raw;
    let zero_tables = [
        [2, 3, 5, 0, 0, 0, 0, 0].map(f),
        [7, 11, 13, 17, 19, 0, 0, 0].map(f),
        [0; 8].map(f),
    ];
    let tails = [
        [2, 3, 5, 7, 11, 13, 17, 19].map(f),
        [23, 29, 31, 37, 37, 37, 37, 37].map(f),
        [41, 43, 47, 47, 47, 47, 47, 47].map(f),
    ];
    for case in 0..3 {
        let (tables, terms) = if case == 0 {
            (
                zero_tables,
                vec![
                    ProductTerm {
                        coefficient: f(1),
                        factors: vec![0, 0],
                    },
                    ProductTerm {
                        coefficient: f(23),
                        factors: vec![0, 1],
                    },
                    ProductTerm {
                        coefficient: f(1),
                        factors: vec![1],
                    },
                    ProductTerm {
                        coefficient: f(1),
                        factors: vec![2],
                    },
                    ProductTerm {
                        coefficient: f(29),
                        factors: Vec::new(),
                    },
                ],
            )
        } else {
            (
                tails,
                vec![
                    ProductTerm {
                        coefficient: f(1),
                        factors: vec![0, 0, 1],
                    },
                    ProductTerm {
                        coefficient: f(37),
                        factors: vec![0, 0],
                    },
                    ProductTerm {
                        coefficient: f(1),
                        factors: vec![0, 2],
                    },
                    ProductTerm {
                        coefficient: f(47),
                        factors: vec![0],
                    },
                    ProductTerm {
                        coefficient: f(1),
                        factors: vec![1, 2],
                    },
                    ProductTerm {
                        coefficient: f(37) * f(47) + f(u128::from(case == 2)),
                        factors: Vec::new(),
                    },
                ],
            )
        };
        let evaluate = |point: &[F128]| {
            let values = tables.map(|table| {
                table
                    .iter()
                    .enumerate()
                    .map(|(row, &value)| {
                        let equality: F128 = point
                            .iter()
                            .enumerate()
                            .map(|(bit, &r)| {
                                if row >> bit & 1 == 1 {
                                    r
                                } else {
                                    F128::one() + r
                                }
                            })
                            .product();
                        value * equality
                    })
                    .sum::<F128>()
            });
            terms
                .iter()
                .map(|term| {
                    term.factors
                        .iter()
                        .fold(term.coefficient, |product, &column| {
                            product * values[column]
                        })
                })
                .sum::<F128>()
        };
        let prefixes = if case == 0 {
            [(3, f(0)), (5, f(0)), (0, f(0))]
        } else {
            [(8, f(19)), (3, f(37)), (2, f(47))]
        };
        let columns = tables
            .into_iter()
            .zip(prefixes)
            .map(|(values, (len, tail))| ColumnTable {
                values: RecordColumn::from_prefix(values[..len].to_vec(), values.len(), tail)
                    .unwrap(),
                variables: vec![true; 3],
            })
            .collect();
        let kernel_terms = terms
            .iter()
            .map(|term| ProductTerm {
                coefficient: term.coefficient,
                factors: term.factors.clone(),
            })
            .collect();
        let mut kernel = RecordKernel::new_shared(3, columns, kernel_terms).unwrap();
        let mut previous: F128 = (0..8)
            .map(|row| {
                evaluate(
                    &(0..3)
                        .map(|bit| f((row >> bit & 1) as u128))
                        .collect::<Vec<_>>(),
                )
            })
            .sum();
        assert_eq!(kernel.initial_sum(), previous);
        let mut bound = Vec::new();
        for round in 0..3 {
            let polynomial = kernel
                .prove_round(bound.last().copied(), round, previous)
                .unwrap();
            for candidate in [F128::zero(), F128::one(), f(31)] {
                let expected: F128 = (0..1usize << (2 - round))
                    .map(|tail| {
                        let mut point = bound.clone();
                        point.push(candidate);
                        point.extend((0..2 - round).map(|bit| f((tail >> bit & 1) as u128)));
                        evaluate(&point)
                    })
                    .sum();
                assert_eq!(polynomial.evaluate(candidate), expected);
            }
            let challenge = [F128::one(), F128::zero(), f(17)][round];
            previous = polynomial.evaluate(challenge);
            bound.push(challenge);
        }
        kernel.finish_rounds(*bound.last().unwrap()).unwrap();
        assert_eq!(previous, evaluate(&bound));
    }
}
