use super::super::{LinkColumn, LinkCore, LinkProduct};
use crate::stages::link::words::{LinkDense, LinkNativeSource, LinkNativeTrace};
use binary_jolt_arith::Layout;
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_verifier::points::eq_index;
use jolt_field::{One, Zero, F128};
use jolt_sumcheck::ProveRounds;
use std::sync::Arc;

struct NativeWords(Vec<u64>);

impl LinkNativeTrace for NativeWords {
    fn column(&self, _column: usize) -> &[u64] {
        &self.0
    }
    fn selector(&self, cycle: usize) -> u64 {
        self.0[cycle]
    }
    fn fetched(&self, _column: usize, cycle: usize) -> u64 {
        self.0[cycle]
    }
    fn ram_address(&self, cycle: usize) -> u64 {
        self.0[cycle]
    }
}

#[test]
fn shared_link_folds_preserve_divergent_challenges() {
    let values: Vec<_> = (0..16).map(|i| F128::from_raw(17 * i + 3)).collect();
    let table = LinkDense::new(values.clone());
    for point in [[2, 3, 5, 7], [2, 11, 13, 17], [19, 23, 29, 31]] {
        let point = point.map(F128::from_raw);
        let mut folded = table.bind(point[0]);
        for &challenge in &point[1..] {
            folded = folded.bind(challenge);
        }
        let expected: F128 = values
            .iter()
            .enumerate()
            .map(|(i, &value)| value * eq_index(&point, i).unwrap())
            .sum();
        assert_eq!(folded.at(0), expected);
    }
}

#[test]
fn native_link_folds_match_hypercube_with_sparse_products() {
    let weights = Arc::new(std::array::from_fn(|bit| {
        F128::from_raw((bit * 13 + 5) as u128)
    }));
    let layout = Arc::new(TraceLayout::new(&Layout::new(11, 6, 0x1000).unwrap()));
    for log_cycles in 0..=4 {
        let cycles = 1 << log_cycles;
        let words: Vec<_> = (0..cycles)
            .map(|i| (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x5a35)
            .collect();
        let explicit: Vec<F128> = words
            .iter()
            .map(|word| {
                weights
                    .iter()
                    .enumerate()
                    .filter(|(bit, _)| word >> bit & 1 != 0)
                    .map(|(_, &weight)| weight)
                    .sum()
            })
            .collect();
        let sparse: Vec<_> = (0..cycles)
            .map(|i| {
                if i % 3 == 0 {
                    F128::from_raw((i + 7) as u128)
                } else {
                    F128::zero()
                }
            })
            .collect();
        let other: Vec<_> = (0..cycles)
            .map(|i| {
                if i % 2 == 0 {
                    F128::from_raw((i + 11) as u128)
                } else {
                    F128::zero()
                }
            })
            .collect();
        let support = |values: &[F128]| {
            values
                .iter()
                .copied()
                .enumerate()
                .filter(|(_, value)| *value != F128::zero())
                .collect()
        };
        for increment in [false, true] {
            let source = if increment {
                LinkNativeSource::Increment {
                    bits: words.iter().map(|&word| [word, 0, 0, 0]).collect(),
                    layout: Arc::clone(&layout),
                }
            } else {
                LinkNativeSource::Trace {
                    trace: Arc::new(NativeWords(words.clone())),
                    column: 0,
                }
            };
            let root = Arc::new(LinkDense::native(source, Arc::clone(&weights), cycles));
            for seed in [0usize, 1, 2, 19] {
                let point: Vec<_> = (0..log_cycles)
                    .map(|i| {
                        F128::from_raw(
                            (if seed < 2 {
                                (seed + i) % 2
                            } else if i == 0 {
                                3
                            } else {
                                seed + i
                            }) as u128,
                        )
                    })
                    .collect();
                let evaluate = |values: &[F128], prefix: &[F128], row: usize| -> F128 {
                    let width = 1 << prefix.len();
                    (0..width)
                        .map(|i| values[row * width + i] * eq_index(prefix, i).unwrap())
                        .sum()
                };
                let mut table = Arc::clone(&root);
                for bound in 0..=log_cycles {
                    for row in 0..cycles >> bound {
                        assert_eq!(table.at(row), evaluate(&explicit, &point[..bound], row));
                    }
                    if bound < log_cycles {
                        table = table.bind(point[bound]);
                    }
                }
                let claim = (0..cycles)
                    .map(|i| sparse[i] * (F128::from_raw(6) * explicit[i] + other[i]))
                    .sum();
                let mut core = LinkCore {
                    rounds: log_cycles,
                    emitted: 0,
                    bound: 0,
                    columns: vec![
                        LinkColumn::Sparse(support(&sparse)),
                        LinkColumn::Dense(Arc::clone(&root)),
                        LinkColumn::Sparse(support(&other)),
                    ],
                    terms: vec![
                        LinkProduct {
                            coefficient: F128::from_raw(7),
                            sparse: 0,
                            other: vec![1],
                        },
                        LinkProduct {
                            coefficient: F128::one(),
                            sparse: 0,
                            other: vec![1],
                        },
                        LinkProduct {
                            coefficient: F128::one(),
                            sparse: 0,
                            other: vec![2],
                        },
                    ],
                    claim,
                    family: "test",
                    first: None,
                };
                let first = core.coefficients(true);
                assert_eq!(first[1] + first[2], claim);
                if log_cycles > 0 {
                    core.claim += F128::one();
                    assert!(core.prove_round(None, 0, claim).is_err());
                    core.claim = claim;
                }
                let mut previous = claim;
                for round in 0..log_cycles {
                    let message = core
                        .prove_round(round.checked_sub(1).map(|i| point[i]), round, previous)
                        .unwrap();
                    for z in [F128::zero(), F128::one(), F128::from_raw(23)] {
                        let prefix: Vec<_> = point[..round].iter().copied().chain([z]).collect();
                        let expected: F128 = (0..cycles >> (round + 1))
                            .map(|row| {
                                evaluate(&sparse, &prefix, row)
                                    * (F128::from_raw(6) * evaluate(&explicit, &prefix, row)
                                        + evaluate(&other, &prefix, row))
                            })
                            .sum();
                        assert_eq!(message.evaluate(z), expected);
                    }
                    previous = message.evaluate(point[round]);
                }
                if let Some(&last) = point.last() {
                    core.finish_rounds(last).unwrap();
                    assert_eq!(core.columns[1].at(0), evaluate(&explicit, &point, 0));
                }
            }
        }
    }
}
#[test]
fn link_endpoint_reuse_checks_identity_and_finish_order() {
    let values: Vec<_> = (0..16).map(|i| F128::from_raw(17 * i + 3)).collect();
    let root = Arc::new(LinkDense::new(values.clone()));
    let point = [2, 3, 5, 7].map(F128::from_raw);
    let first = root.bind(point[0]);
    let second = first.bind(point[1]);
    let penultimate = second.bind(point[2]);
    let expected: F128 = values
        .iter()
        .enumerate()
        .map(|(i, &value)| value * eq_index(&point, i).unwrap())
        .sum();
    let final_table = penultimate.bind(point[3]);
    assert_eq!(final_table.at(0), expected);
    assert!(Arc::ptr_eq(&final_table, &penultimate.bind(point[3])));
    let mut fork_point = point;
    fork_point[1] = F128::from_raw(11);
    let mut fork = first.bind(fork_point[1]);
    fork = fork.bind(fork_point[2]);
    fork = fork.bind(fork_point[3]);
    let fork_expected: F128 = values
        .iter()
        .enumerate()
        .map(|(i, &value)| value * eq_index(&fork_point, i).unwrap())
        .sum();
    assert_eq!(fork.at(0), fork_expected);
    let cached_final = penultimate.bind(point[3]);
    assert!(Arc::ptr_eq(&cached_final, &final_table));
    let weak = Arc::downgrade(&root);
    drop(root);
    assert!(weak.upgrade().is_none());
    drop((first, second, penultimate, final_table, cached_final, fork));
}
