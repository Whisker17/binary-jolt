//! The storage-free reduction engine under a literal dense evaluator.

use super::definition;
use crate::support::relation::Run;
use crate::support::{ONE, ZERO};
use binary_jolt_kernels::error::BinaryJoltKernelError;
use binary_jolt_kernels::oracle::mle_at;
use binary_jolt_kernels::reduction::{
    ReductionEngine, ReductionError, ReductionFinish, ReductionLeg, ReductionRound,
};
use binary_jolt_kernels::round::RoundError;
use jolt_field::F128;
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::SumcheckError;
use std::io::Error as IoError;

pub const HIGH: F128 = F128::from_raw((1 << 127) | (1 << 79) | 0x3b);
const ERROR_CODE: i32 = 0x55;

/// Dense tables bound and summed literally from each request.
pub struct DenseTables(pub Vec<Vec<F128>>);

impl DenseTables {
    fn bind(&mut self, challenge: F128) {
        for table in &mut self.0 {
            *table = table
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&[low, high]| low + challenge * (low + high))
                .collect();
        }
    }

    pub fn round(&mut self, request: &ReductionRound<'_>) -> Result<Vec<F128>, IoError> {
        assert_eq!(request.tables(), self.0.len());
        if let Some(challenge) = request.bind() {
            self.bind(challenge);
        }
        assert!(self.0.iter().all(|table| table.len() == request.length()));
        let sums = request.legs().iter().map(|leg| {
            let (inner, outer) = (leg.inner(), leg.outer());
            let pairs = self.0[leg.table()].as_chunks::<2>().0.iter().enumerate();
            pairs
                .map(|(pair, &[low, high])| {
                    (low + high) * inner[pair % inner.len()] * outer[pair / inner.len()]
                })
                .sum()
        });
        Ok(sums.collect())
    }
}

/// Checks each message that `prove(bind, round, claim)` returns against `run`.
pub fn check_rounds(
    run: &Run,
    mut prove: impl FnMut(
        Option<F128>,
        usize,
        F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>>,
) {
    let mut claim = run.claim;
    for (round, expected) in run.messages.iter().enumerate() {
        let bind = round
            .checked_sub(1)
            .map(|previous| run.challenges[previous]);
        let message = prove(bind, round, claim).unwrap();
        assert_eq!(message, *expected, "round {round}");
        claim = message.evaluate(run.challenges[round]);
    }
    assert_eq!(claim, run.value);
}

pub fn refused_round(_: &ReductionRound<'_>) -> Result<Vec<F128>, IoError> {
    panic!("a refused round reached the evaluator")
}

fn refused_finish(_: &ReductionFinish) -> Result<(Vec<F128>, ()), IoError> {
    panic!("a refused final bind reached the evaluator")
}

pub fn evaluator_error() -> IoError {
    IoError::from_raw_os_error(ERROR_CODE)
}

/// The evaluator's own error, or the `(expected, actual)` lengths of a malformed reply.
pub fn assert_failure(error: SumcheckError<F128>, lengths: Option<(usize, usize)>) {
    let SumcheckError::Backend { source } = error else {
        panic!("a callback failure stays a typed backend error");
    };
    if let Some((expected, actual)) = lengths {
        let Some(BinaryJoltKernelError::Reduction(error)) = source.downcast_ref() else {
            panic!("a malformed reply is a reduction error");
        };
        assert_eq!(*error, ReductionError::Reply { expected, actual });
    } else {
        let error = source.downcast_ref::<IoError>().unwrap();
        assert_eq!(error.raw_os_error(), Some(ERROR_CODE));
    }
}

const CHALLENGES: [F128; 4] = [ONE, ZERO, F128::from_raw(HIGH.to_raw() ^ 1), HIGH];

/// Three tables and legs whose points hold zero, one and high-limb coordinates.
fn case(shared: bool, zero_coefficient: bool) -> (Vec<Vec<F128>>, Vec<ReductionLeg>) {
    let tables: Vec<Vec<_>> = (0..3)
        .map(|table| {
            (0..16)
                .map(|row| {
                    F128::from_raw(
                        ((table + 1) << 117) | ((row + 1) << 65) | (17 * row + table + 1),
                    )
                })
                .collect()
        })
        .collect();
    let legs = [
        [ZERO, HIGH, ONE, HIGH + ONE],
        [ONE, ONE, HIGH + ONE, ZERO],
        [HIGH, ZERO, HIGH, ONE],
    ]
    .into_iter()
    .enumerate()
    .map(|(index, point)| {
        let table = if shared && index == 1 { 0 } else { index };
        ReductionLeg {
            table,
            point: point.to_vec(),
            coefficient: if zero_coefficient && index == 1 {
                ZERO
            } else {
                HIGH + F128::from_raw(index as u128)
            },
            claim: mle_at(&tables[table], &point).unwrap(),
        }
    })
    .collect();
    (tables, legs)
}

// keep: (a) messages equal the definition, and a refused call neither evaluates nor loses a round
#[test]
fn matches_definition_between_refusals() {
    for (shared, zero_coefficient) in [(false, false), (true, false), (true, true)] {
        let (tables, legs) = case(shared, zero_coefficient);
        let run = definition(&tables, &legs).run(&CHALLENGES);
        let mut evaluator = DenseTables(tables);
        let mut engine = ReductionEngine::new(3, 16, legs).unwrap();
        assert_eq!(engine.num_rounds(), 4);
        assert!(matches!(
            engine.prove_round(None, 1, run.claim, refused_round),
            Err(SumcheckError::WrongNumberOfRounds {
                expected: 0,
                got: 1
            })
        ));
        check_rounds(&run, |bind, round, claim| {
            let wrong_bind = bind.is_none().then_some(ONE);
            assert!(matches!(
                engine.prove_round(wrong_bind, round, claim, refused_round),
                Err(SumcheckError::MissingEvaluationSource { .. })
            ));
            assert!(engine.finish_rounds(ONE, refused_finish).is_err());
            let message = engine.prove_round(bind, round, claim, |request| {
                assert_eq!(request.round(), round);
                assert_eq!(request.legs().len(), 3);
                evaluator.round(request)
            });
            assert_eq!(engine.final_values(), Err(ReductionError::Unfinished));
            message
        });
        let output = engine
            .finish_rounds(CHALLENGES[3], |request| {
                assert_eq!(request.tables(), 3);
                evaluator.bind(request.bind());
                let values = evaluator.0.iter().flatten().copied().collect();
                Ok::<_, IoError>((values, 41))
            })
            .unwrap();
        assert_eq!(output, 41);
        assert!(engine.finish_rounds(CHALLENGES[3], refused_finish).is_err());
        assert_eq!(engine.final_values().unwrap(), &run.leaf_values[..3]);
    }
}

fn assert_poisoned(engine: &mut ReductionEngine, claim: F128) {
    for round in 0..engine.num_rounds() {
        let bind = round.checked_sub(1).map(|_| ONE);
        assert!(engine
            .prove_round(bind, round, claim, refused_round)
            .is_err());
    }
    assert!(engine.finish_rounds(ONE, refused_finish).is_err());
    assert_eq!(engine.final_values(), Err(ReductionError::Unfinished));
}

// keep: (e) a callback error, a wrong reply length or a false claim poisons the engine
#[test]
fn failures_poison_engine() {
    let (tables, legs) = case(false, false);
    let run = definition(&tables, &legs).run(&CHALLENGES);
    let new_engine = || ReductionEngine::new(3, 16, legs.clone()).unwrap();
    for length in [None, Some(2), Some(4)] {
        let reply = || {
            length
                .map(|length| vec![ZERO; length])
                .ok_or_else(evaluator_error)
        };
        let lengths = length.map(|length| (3, length));

        let mut engine = new_engine();
        let failed = engine.prove_round(None, 0, run.claim, |_| reply());
        assert_failure(failed.unwrap_err(), lengths);
        assert_poisoned(&mut engine, run.claim);

        let mut engine = new_engine();
        let mut evaluator = DenseTables(tables.clone());
        check_rounds(&run, |bind, round, claim| {
            engine.prove_round(bind, round, claim, |request| evaluator.round(request))
        });
        let failed = engine.finish_rounds(CHALLENGES[3], |_| reply().map(|values| (values, ())));
        assert_failure(failed.unwrap_err(), lengths);
        assert_poisoned(&mut engine, run.claim);
    }
    let mut engine = new_engine();
    assert!(matches!(
        engine.prove_round(None, 0, run.claim + ONE, |request| {
            DenseTables(tables.clone()).round(request)
        }),
        Err(SumcheckError::RoundCheckFailed { round: 0, .. })
    ));
    assert_poisoned(&mut engine, run.claim);
}

// keep: (e) the engine checks its geometry without any table storage
#[test]
fn rejects_malformed_geometry() {
    let length = |actual| ReductionError::TableLength {
        table: 0,
        actual,
        expected: None,
    };
    for (tables, cycles, expected) in [
        (0, 2, length(0)),
        (3, 0, length(0)),
        (3, 3, length(3)),
        (3, 1, ReductionError::Round(RoundError::EmptyPoint)),
    ] {
        assert_eq!(
            ReductionEngine::new(tables, cycles, vec![]).err(),
            Some(expected)
        );
    }
}
