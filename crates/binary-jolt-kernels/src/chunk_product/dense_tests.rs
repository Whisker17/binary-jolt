use super::{
    bytecode_weight, ChunkDenseEngine, ChunkFinish, ChunkPhase, ChunkProductError, ChunkRound,
    ChunkRoundPlan, ChunkWeightTerm, DenseProductSums, GATHERED_BINDS, ONE, TERM_LANES, ZERO,
};
use crate::oracle::{mle_at, round_polynomial};
use crate::source::{PrepareRequest, PresentGroup, ValidatedTrace};
use crate::synth::{SynthProfile, SyntheticTrace};
use jolt_field::{Field, F128};
use jolt_kernel_algorithms::lazy_ra::ChunkIndexSource;
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha20Rng;
use std::io::Error as IoError;
use std::sync::Arc;

fn source(log_t: usize, d: usize) -> PresentGroup {
    let source =
        Arc::new(SyntheticTrace::new(SynthProfile::UniformDigits, log_t, 1, 0xc8_d311).unwrap());
    ValidatedTrace::prepare(
        source,
        PrepareRequest {
            present: vec![(0..d - 1).chain([d.max(10)]).collect()],
            optional: vec![],
        },
    )
    .unwrap()
    .1
    .present
    .remove(0)
}

fn equality(point: &[F128], index: usize) -> F128 {
    point
        .iter()
        .enumerate()
        .map(|(bit, &r)| ONE + r + F128::from_raw((index >> bit & 1) as u128))
        .product()
}

fn random_point(length: usize, rng: &mut ChaCha20Rng) -> Vec<F128> {
    (0..length).map(|_| F128::random(rng)).collect()
}

fn bound(table: &[F128], r: F128) -> Vec<F128> {
    table
        .as_chunks::<2>()
        .0
        .iter()
        .map(|p| p[0] + r * (p[0] + p[1]))
        .collect()
}

fn defining_weight(log_t: usize, terms: &[ChunkWeightTerm]) -> Vec<F128> {
    (0..1 << log_t)
        .map(|j| {
            terms
                .iter()
                .map(|term| match term {
                    ChunkWeightTerm::Eq { coefficient, point } => *coefficient * equality(point, j),
                    ChunkWeightTerm::Next { coefficient, point } => j
                        .checked_sub(1)
                        .map_or(ZERO, |i| *coefficient * equality(point, i)),
                })
                .sum()
        })
        .collect()
}

struct Requested<'a> {
    group: &'a PresentGroup,
    plan: &'a ChunkRoundPlan,
    dense: Option<(usize, Vec<Vec<F128>>)>,
}

impl<'a> Requested<'a> {
    fn new(group: &'a PresentGroup, plan: &'a ChunkRoundPlan) -> Self {
        Self {
            group,
            plan,
            dense: None,
        }
    }
    fn entries(&mut self, phase: &ChunkPhase, bind: Option<F128>, len: usize) -> Vec<Vec<F128>> {
        match phase {
            ChunkPhase::Gather {
                weights,
                materialize,
            } => {
                let width = weights.len();
                let entries: Vec<Vec<F128>> = self
                    .plan
                    .tables()
                    .iter()
                    .enumerate()
                    .map(|(column, table)| {
                        (0..len)
                            .map(|j| {
                                weights
                                    .iter()
                                    .enumerate()
                                    .map(|(o, &w)| {
                                        w * table[self.group.index(column, j * width + o).unwrap()]
                                    })
                                    .sum()
                            })
                            .collect()
                    })
                    .collect();
                if *materialize {
                    self.dense = Some((width.trailing_zeros() as usize, entries.clone()));
                }
                entries
            }
            ChunkPhase::Dense { bound: binds } => {
                let (held, tables) = self.dense.take().unwrap();
                assert_eq!(held, *binds);
                let next: Vec<Vec<F128>> = tables
                    .iter()
                    .map(|table| bound(table, bind.unwrap()))
                    .collect();
                let entries = next.iter().map(|table| table[..len].to_vec()).collect();
                self.dense = Some((binds + 1, next));
                entries
            }
        }
    }

    fn dense_round(&mut self, request: &ChunkRound, weight: &mut Vec<F128>) -> DenseProductSums {
        assert_eq!(request.plan(), self.plan.id());
        if let Some(bind) = request.bind() {
            *weight = bound(weight, bind);
        }
        let columns = self.entries(request.phase(), request.bind(), 2 * request.pairs());
        assert_eq!(weight.len(), 2 * request.pairs());
        let mut sums = [F128::from_raw(u128::MAX); TERM_LANES];
        sums[..self.plan.lanes()].fill(ZERO);
        for p in 0..request.pairs() {
            let at = |x: F128| {
                (weight[2 * p] + x * (weight[2 * p] + weight[2 * p + 1]))
                    * columns
                        .iter()
                        .map(|c| c[2 * p] + x * (c[2 * p] + c[2 * p + 1]))
                        .product::<F128>()
            };
            sums[0] += at(ZERO);
            sums[1] += (weight[2 * p] + weight[2 * p + 1])
                * columns
                    .iter()
                    .map(|c| c[2 * p] + c[2 * p + 1])
                    .product::<F128>();
            for (node, sum) in sums.iter_mut().enumerate().take(columns.len() + 1).skip(2) {
                *sum += at(F128::from_raw(node as u128));
            }
        }
        sums
    }

    fn finish(&mut self, request: &ChunkFinish) -> Vec<F128> {
        assert_eq!(request.plan(), self.plan.id());
        self.entries(request.phase(), Some(request.bind()), 1)
            .into_iter()
            .map(|column| column[0])
            .collect()
    }
}

#[test]
fn the_dense_engine_proves_the_defining_rounds_from_shared_requests() {
    let mut rng = ChaCha20Rng::seed_from_u64(0xc8_d312);
    for d in [1, 2, 5, 8, 9, 10, 11, 12] {
        for log_t in 1..=6 {
            let source = source(log_t, d);
            let group = source.plan();
            let points = group
                .widths()
                .iter()
                .map(|&width| random_point(width, &mut rng))
                .collect::<Vec<_>>();
            let columns = points
                .iter()
                .enumerate()
                .map(|(column, point)| {
                    (0..source.cycles())
                        .map(|cycle| equality(point, source.index(column, cycle).unwrap()))
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            let first = random_point(log_t, &mut rng);
            let second = vec![ZERO; log_t];
            let third = vec![ONE; log_t];
            let challenges = (0..log_t)
                .map(|i| match i % 3 {
                    0 => ZERO,
                    1 => ONE,
                    _ => F128::random(&mut rng),
                })
                .collect::<Vec<_>>();
            for selected in 0..=6 {
                let coefficients: [F128; 5] = std::array::from_fn(|i| {
                    if selected == 6 || selected == i {
                        F128::random(&mut rng)
                    } else {
                        ZERO
                    }
                });
                let terms = [
                    ChunkWeightTerm::Eq {
                        coefficient: coefficients[0],
                        point: first.clone(),
                    },
                    ChunkWeightTerm::Eq {
                        coefficient: coefficients[1],
                        point: second.clone(),
                    },
                    ChunkWeightTerm::Eq {
                        coefficient: coefficients[2],
                        point: third.clone(),
                    },
                    ChunkWeightTerm::Eq {
                        coefficient: coefficients[3],
                        point: vec![ZERO; log_t],
                    },
                    ChunkWeightTerm::Next {
                        coefficient: coefficients[4],
                        point: first.clone(),
                    },
                ];
                let expected_weight = defining_weight(log_t, &terms);
                let mut weight = bytecode_weight(log_t, terms).unwrap();
                let leaves = std::iter::once(expected_weight.clone())
                    .chain(columns.iter().cloned())
                    .collect::<Vec<_>>();
                let oracle = leaves.iter().map(Vec::as_slice).collect::<Vec<_>>();
                let (mut engine, plan) = ChunkDenseEngine::new(&group, points.clone()).unwrap();
                assert_eq!(engine.num_rounds(), log_t);
                assert_eq!(plan.rounds(), log_t);
                assert_eq!(plan.group(), &group);
                assert_eq!(plan.lanes(), d + 1);
                assert_eq!(plan.terms(), []);
                let mut requested = Requested::new(&source, &plan);
                for round in 0..log_t {
                    let expected = (d <= 8).then(|| {
                        round_polynomial(&oracle, &challenges[..round], d + 1, |values| {
                            values.iter().copied().product::<F128>()
                        })
                        .unwrap()
                    });
                    let direct = |node| {
                        (0..1 << (log_t - round - 1))
                            .map(|suffix| {
                                let mut point = challenges[..round].to_vec();
                                point.push(node);
                                point.extend(
                                    (0..log_t - round - 1)
                                        .map(|bit| F128::from_raw(((suffix >> bit) & 1) as u128)),
                                );
                                leaves
                                    .iter()
                                    .map(|leaf| mle_at(leaf, &point).unwrap())
                                    .product::<F128>()
                            })
                            .sum::<F128>()
                    };
                    let claim = expected.as_ref().map_or_else(
                        || direct(ZERO) + direct(ONE),
                        |expected| expected.evaluate(ZERO) + expected.evaluate(ONE),
                    );
                    let bind = round.checked_sub(1).map(|previous| challenges[previous]);
                    let message = engine
                        .prove_round(bind, round, claim, |request| {
                            assert_eq!(request.round(), round);
                            assert_eq!(request.bind(), bind);
                            assert_eq!(request.last_read(), round == GATHERED_BINDS);
                            Ok::<_, IoError>(requested.dense_round(request, &mut weight))
                        })
                        .unwrap();
                    if let Some(expected) = expected {
                        assert_eq!(
                            message, expected,
                            "d={d}, t={log_t}, term={selected}, round={round}"
                        );
                    } else {
                        assert_eq!(message.coefficients().len(), d + 2);
                        for raw in 0..d + 2 {
                            let node = F128::from_raw(raw as u128);
                            assert_eq!(
                                message.evaluate(node),
                                direct(node),
                                "d={d}, t={log_t}, term={selected}, round={round}, node={raw}"
                            );
                        }
                    }
                }
                let chunks = columns
                    .iter()
                    .map(|column| mle_at(column, &challenges).unwrap())
                    .collect::<Vec<_>>();
                let last = challenges[log_t - 1];
                let output = engine
                    .finish_rounds(last, |request| {
                        weight = bound(&weight, request.bind());
                        let values = requested.finish(request);
                        Ok::<_, IoError>(((weight[0], values), 37))
                    })
                    .unwrap();
                assert_eq!(output, 37);
                assert_eq!(
                    engine.final_values().unwrap(),
                    (mle_at(&expected_weight, &challenges).unwrap(), chunks)
                );
            }
        }
    }
}

#[test]
fn the_dense_engine_refuses_invalid_transitions_and_failed_evaluations() {
    let group = source(1, 1).plan();
    let points = vec![vec![ONE; 3]];
    let (mut engine, plan) = ChunkDenseEngine::new(&group, points.clone()).unwrap();
    let (_, other) = ChunkDenseEngine::new(&group, points.clone()).unwrap();
    assert_ne!(plan.id(), other.id());
    let unreached = |_: &ChunkRound| -> Result<DenseProductSums, IoError> { panic!("evaluated") };
    assert!(matches!(
        engine.final_values(),
        Err(ChunkProductError::Unfinished)
    ));
    assert!(engine.prove_round(None, 1, ZERO, unreached).is_err());
    assert!(engine.prove_round(Some(ONE), 0, ZERO, unreached).is_err());
    assert!(engine
        .finish_rounds(ONE, |_| -> Result<((F128, Vec<F128>), ()), IoError> {
            panic!("evaluated")
        })
        .is_err());
    let _ = engine
        .prove_round(None, 0, ZERO, |request| {
            assert_eq!(request.plan(), plan.id());
            Ok::<_, IoError>([ZERO; TERM_LANES])
        })
        .unwrap();
    assert!(engine.prove_round(None, 0, ZERO, unreached).is_err());
    assert!(engine
        .finish_rounds(ONE, |_| Ok::<_, IoError>(((ZERO, Vec::new()), ())))
        .is_err());
    assert!(matches!(
        engine.final_values(),
        Err(ChunkProductError::Unfinished)
    ));
    assert!(engine
        .finish_rounds(ONE, |_| -> Result<((F128, Vec<F128>), ()), IoError> {
            panic!("evaluated")
        })
        .is_err());
    for fail_at_finish in [false, true] {
        let (mut failed, _) = ChunkDenseEngine::new(&group, points.clone()).unwrap();
        if fail_at_finish {
            let _ = failed
                .prove_round(None, 0, ZERO, |_| Ok::<_, IoError>([ZERO; TERM_LANES]))
                .unwrap();
            assert!(failed
                .finish_rounds(ONE, |_| -> Result<((F128, Vec<F128>), ()), IoError> {
                    Err(IoError::other("terminal"))
                })
                .is_err());
        } else {
            assert!(failed
                .prove_round(None, 0, ZERO, |_| Err(IoError::other("round")))
                .is_err());
        }
        assert!(failed.prove_round(None, 0, ZERO, unreached).is_err());
        assert!(matches!(
            failed.final_values(),
            Err(ChunkProductError::Unfinished)
        ));
    }
    let wide = source(3, 13);
    let points = wide
        .widths()
        .iter()
        .map(|&width| vec![ONE; width])
        .collect();
    assert!(matches!(
        ChunkDenseEngine::new(&wide.plan(), points),
        Err(ChunkProductError::AddressColumns { columns: 13 })
    ));
    assert!(matches!(
        ChunkDenseEngine::new(&group, Vec::new()),
        Err(ChunkProductError::PointCount { .. })
    ));
    assert!(matches!(
        ChunkDenseEngine::new(&group, vec![vec![ONE; 4]]),
        Err(ChunkProductError::PointLength { .. })
    ));
}
