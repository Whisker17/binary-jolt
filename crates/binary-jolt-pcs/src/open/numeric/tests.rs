#![expect(
    clippy::unwrap_used,
    reason = "tests assert certified geometry and refusal contracts"
)]

use super::{EncodingBuffers, HostNumeric, LevelFold};
use crate::measure::Event;
use crate::open::closing::TailExport;
use crate::{bridge::FoldedBridge, ntt::Encoder};
use binary_jolt_verifier::commitment::BitsGeometry;
use binary_jolt_verifier::whir::code::DomainTable;
use binary_jolt_verifier::whir::error::{WhirError, WhirPart};
use binary_jolt_verifier::whir::params::Schedule;
use jolt_field::{Zero, F128};

// keep: (e) host folds reject plans for a different level, completion or geometry
#[test]
fn host_numeric_rejects_mismatched_level_plans_before_folding() {
    let schedule = Schedule::new(BitsGeometry { log_rows: 16 }).unwrap();
    let first = &schedule.levels()[0];
    let table = DomainTable::new(first.c, first.d).unwrap();
    let initial = LevelFold::new(&table, &schedule, 0, 0).unwrap();
    let other = Schedule::new(BitsGeometry { log_rows: 7 }).unwrap();
    let len = initial.input_len();
    let numeric = HostNumeric::new(FoldedBridge {
        message: vec![F128::from_raw(17); len],
        weight: vec![F128::from_raw(31); len],
    })
    .unwrap();
    numeric.check_input(initial).unwrap();
    for plan in [
        LevelFold::new(&table, &schedule, 1, 0).unwrap(),
        LevelFold::new(&table, &schedule, 0, 1).unwrap(),
        LevelFold::new(&table, &other, 0, 0).unwrap(),
    ] {
        assert_eq!(
            numeric.check_input(plan).unwrap_err(),
            WhirError::Shape {
                part: WhirPart::FinalValues,
                expected: plan.input_len(),
                actual: len,
            }
        );
        assert!(numeric
            .dense
            .message
            .iter()
            .all(|&value| value == F128::from_raw(17)));
        assert!(numeric
            .dense
            .weight
            .iter()
            .all(|&value| value == F128::from_raw(31)));
    }
}

// keep: (e) host opening rejects malformed encoding requests before effects
#[test]
fn host_numeric_rejects_wrong_encode_message_before_effects() {
    let table = DomainTable::new(2, 3).unwrap();
    let snapshot = |values: &Vec<F128>| (values.clone(), values.as_ptr(), values.capacity());
    for actual in [0, 4, 7, 9, 16] {
        let mut numeric = HostNumeric::new(FoldedBridge {
            message: vec![F128::from_raw(11); 8],
            weight: vec![F128::from_raw(19); 8],
        })
        .unwrap();
        numeric.dense.message.resize(actual, F128::from_raw(23));
        let message = snapshot(&numeric.dense.message);
        let weight = snapshot(&numeric.dense.weight);
        let next = vec![F128::from_raw(31); 4];
        let spare = vec![F128::from_raw(53); 2];
        let buffers = (snapshot(&next), snapshot(&spare));
        numeric.buffers = EncodingBuffers::Initial { next, spare };
        let mut events = Vec::new();
        let error = numeric
            .encode_next(Encoder::new(&table, 2, 3, 2).unwrap(), 1, &mut |event| {
                events.push(event);
            })
            .err()
            .unwrap();
        assert_eq!(
            error,
            WhirError::Shape {
                part: WhirPart::FinalValues,
                expected: 8,
                actual,
            }
        );
        assert_eq!(events, [] as [Event; 0]);
        assert_eq!(snapshot(&numeric.dense.message), message);
        assert_eq!(snapshot(&numeric.dense.weight), weight);
        let retained = match &numeric.buffers {
            EncodingBuffers::Initial { next, spare } => Some((snapshot(next), snapshot(spare))),
            _ => None,
        };
        assert_eq!(retained, Some(buffers));
    }
}

// keep: (e) host opening rejects wrong-sized level arrays
#[test]
fn host_numeric_rejects_wrong_level_arrays_before_response() {
    let schedule = Schedule::new(BitsGeometry { log_rows: 7 }).unwrap();
    let level = &schedule.levels()[0];
    let table = DomainTable::new(level.c, level.d).unwrap();
    for (message_len, weight_len, part, actual) in [
        (127, 128, WhirPart::FinalValues, 127),
        (129, 128, WhirPart::FinalValues, 129),
        (128, 127, WhirPart::LaneValues, 127),
        (128, 129, WhirPart::LaneValues, 129),
        (64, 64, WhirPart::FinalValues, 64),
        (256, 256, WhirPart::FinalValues, 256),
    ] {
        let mut numeric = HostNumeric::new(FoldedBridge {
            message: vec![F128::zero(); 128],
            weight: vec![F128::zero(); 128],
        })
        .unwrap();
        numeric.dense.message.resize(message_len, F128::zero());
        numeric.dense.weight.resize(weight_len, F128::zero());
        let mut calls = 0;
        let error = numeric
            .run_level(
                LevelFold::new(&table, &schedule, 0, 1).unwrap(),
                &mut |_| {
                    calls += 1;
                    Ok(F128::from_raw(1))
                },
            )
            .unwrap_err();
        assert_eq!(
            error,
            WhirError::Shape {
                part,
                expected: 128,
                actual
            }
        );
        assert_eq!(calls, 0);
    }
    let error = LevelFold::new(&table, &schedule, 0, 6).unwrap_err();
    assert_eq!(
        error,
        WhirError::Shape {
            part: WhirPart::Rounds,
            expected: 5,
            actual: 6
        }
    );
    for index in [schedule.levels().len(), usize::MAX] {
        assert_eq!(
            LevelFold::new(&table, &schedule, index, 0).unwrap_err(),
            WhirError::InvalidSchedule { level: index }
        );
    }
}

// keep: (c) host folds preserve constants at level boundaries
#[test]
fn host_numeric_preserves_constant_multilinears_at_certified_level_ends() {
    for t in [7, 15, 16, 22, 23, 25] {
        let schedule = Schedule::new(BitsGeometry { log_rows: t }).unwrap();
        let len = 1 << schedule.res();
        let index = schedule.levels().len() - 1;
        let level = &schedule.levels()[index];
        let first = &schedule.levels()[0];
        let table = DomainTable::new(first.c, first.d).unwrap();
        let constant = F128::from_raw((1 << 127) | 7);
        let mut numeric = HostNumeric::new(FoldedBridge {
            message: vec![constant; 2 * len],
            weight: vec![F128::zero(); 2 * len],
        })
        .unwrap();
        let mut calls = 0;
        numeric
            .run_level(
                LevelFold::new(&table, &schedule, index, level.k - 1).unwrap(),
                &mut |coefficients| {
                    calls += 1;
                    assert_eq!(coefficients, [F128::zero(); 2]);
                    Ok(F128::from_raw((1 << 126) | 3))
                },
            )
            .unwrap();
        assert_eq!(calls, 1);
        numeric
            .run_level(
                LevelFold::new(&table, &schedule, index, level.k).unwrap(),
                &mut |_| {
                    calls += 1;
                    Ok(F128::zero())
                },
            )
            .unwrap();
        assert_eq!(
            calls, 1,
            "an already completed level has no response barrier"
        );
        let (dense, _buffers) = numeric.into_parts();
        TailExport::new(&schedule).unwrap().check(&dense).unwrap();
        assert_eq!(dense.message, vec![constant; len]);
        assert_eq!(dense.weight, vec![F128::zero(); len]);
    }
}
