//! The two-leg reduction of the packed Bits columns.

use super::definition;
use super::engine::{
    assert_failure, check_rounds, evaluator_error, refused_round, DenseTables, HIGH,
};
use crate::support::relation::Run;
use crate::support::{ONE, ZERO};
use binary_jolt_arith::{BitsRow, SHEET_COLUMNS};
use binary_jolt_kernels::oracle::mle_at;
use binary_jolt_kernels::par::ParError;
use binary_jolt_kernels::reduction::{
    BitsFinish, BitsFinishValues, BitsReductionCore, BitsReductionEngine, BitsReductionInputs,
    BitsReductionPlan, ReductionError, ReductionLeg,
};
use binary_jolt_kernels::round::RoundError;
use jolt_field::F128;
use jolt_sumcheck::{ProveRounds, SumcheckError};
use std::io::Error as IoError;
use std::sync::Arc;

type Supports = [Vec<(usize, F128)>; 5];

fn refused_finish(_: &BitsFinish<'_>) -> Result<BitsFinishValues, IoError> {
    panic!("a refused final bind reached the evaluator")
}

/// Inputs with zero coefficients and claims; sparse indices are checked even then.
fn inputs(columns: usize, supports: &Supports, points: [Vec<F128>; 2]) -> BitsReductionInputs<'_> {
    BitsReductionInputs {
        columns,
        supports,
        coefficients: [ZERO; 5],
        claims: [ZERO; 5],
        pos_zero: [ZERO; 2],
        points,
    }
}

// keep: (c) hand-computed weights and claim of five functionals over two weight groups
#[test]
fn functionals_group_into_two_weights() {
    let supports = [
        vec![(3, HIGH), (3, HIGH), (9, ONE)],
        vec![(5, HIGH)],
        vec![(5, HIGH)],
        vec![(7, ONE)],
        vec![(255, HIGH)],
    ];
    let plan = BitsReductionPlan::new(BitsReductionInputs {
        coefficients: [ONE; 5],
        claims: [1, 2, 4, 8, 16].map(F128::from_raw),
        pos_zero: [64, 128].map(F128::from_raw),
        ..inputs(256, &supports, [vec![HIGH], vec![HIGH]])
    })
    .unwrap();
    let mut expected = [vec![ZERO; 256], vec![ZERO; 256]];
    expected[0][9] = ONE;
    expected[0][7] = ONE;
    expected[1][255] = HIGH;
    assert_eq!(plan.weights(), &expected);
    let mut engine = BitsReductionEngine::new(plan).unwrap();
    // The five claims and the omitted-zero corrections XOR to 223.
    assert!(matches!(
        engine.prove_round(None, 0, ZERO, refused_round),
        Err(SumcheckError::RoundCheckFailed { round: 0, actual, .. })
            if actual == F128::from_raw(223)
    ));
}

/// Eight cycles of packed rows and the two weighted columns that the legs reduce.
struct Fixture {
    bits: Arc<[BitsRow]>,
    columns: Vec<Vec<F128>>,
    tables: Vec<Vec<F128>>,
    selected: [usize; 2],
    points: [Vec<F128>; 2],
    run: Run,
}

impl Fixture {
    fn new(sheets: usize, challenges: [F128; 3]) -> Self {
        let mut rows = vec![[0; 4]; 8 * sheets];
        let mut columns = vec![vec![ZERO; 8]; SHEET_COLUMNS * sheets];
        for (column, values) in columns.iter_mut().enumerate() {
            for (cycle, value) in values.iter_mut().enumerate() {
                if column % 11 != 0 && (cycle * 17 + column * 7 + column / 64) % 8 < 3 {
                    rows[column / SHEET_COLUMNS * 8 + cycle][column % SHEET_COLUMNS / 64] |=
                        1_u64 << (column % 64);
                    *value = ONE;
                }
            }
        }
        let selected = [5, columns.len() - 1];
        let tables: Vec<Vec<_>> = selected
            .iter()
            .map(|&column| columns[column].iter().map(|&bit| bit * HIGH).collect())
            .collect();
        let points = [vec![ZERO, HIGH, ONE], vec![HIGH, ONE, ZERO]];
        let legs = [0, 1].map(|table| ReductionLeg {
            table,
            point: points[table].clone(),
            coefficient: ONE,
            claim: mle_at(&tables[table], &points[table]).unwrap(),
        });
        Self {
            bits: rows.into(),
            run: definition(&tables, &legs).run(&challenges),
            columns,
            tables,
            selected,
            points,
        }
    }

    fn plan(&self) -> BitsReductionPlan {
        let mut supports = Supports::default();
        let mut claims = [ZERO; 5];
        for (group, functional) in [0, 4].into_iter().enumerate() {
            supports[functional] = vec![(self.selected[group], HIGH)];
            claims[functional] = mle_at(&self.tables[group], &self.points[group]).unwrap();
        }
        BitsReductionPlan::new(BitsReductionInputs {
            coefficients: [ONE; 5],
            claims,
            ..inputs(self.columns.len(), &supports, self.points.clone())
        })
        .unwrap()
    }

    fn terminal(&self) -> BitsFinishValues {
        BitsFinishValues {
            tables: self.run.leaf_values[..2].to_vec(),
            columns: self
                .columns
                .iter()
                .map(|column| mle_at(column, &self.run.challenges).unwrap())
                .collect(),
        }
    }

    fn check_engine_rounds(&self, engine: &mut BitsReductionEngine) {
        let mut evaluator = DenseTables(self.tables.clone());
        check_rounds(&self.run, |bind, round, claim| {
            engine.prove_round(bind, round, claim, |request| evaluator.round(request))
        });
    }
}

// keep: (c) rounds and every terminal column of one and two sheets equal the dense definition
#[test]
fn core_matches_definition() {
    for sheets in [1, 2] {
        for challenges in [[ONE, ZERO, ONE], [ZERO, HIGH, ONE]] {
            let fixture = Fixture::new(sheets, challenges);
            let (tables, bits) = (fixture.tables.clone(), fixture.bits.clone());
            let mut core = BitsReductionCore::new(tables, fixture.plan(), bits).unwrap();
            assert_eq!(core.num_rounds(), 3);
            let mut claim = fixture.run.claim;
            for round in 0..3 {
                claim = fixture.run.check_round(&mut core, round, claim);
                assert_eq!(core.columns(), Err(ReductionError::Unfinished));
            }
            assert_eq!(claim, fixture.run.value);
            core.finish_rounds(challenges[2]).unwrap();
            assert_eq!(core.columns().unwrap(), fixture.terminal().columns);
            assert!(core.finish_rounds(ONE).is_err());
        }
    }
}

// keep: (a) refused calls leave the engine usable, and the terminal evaluator runs once
#[test]
fn engine_recovers_from_refusals() {
    let fixture = Fixture::new(1, [ZERO, HIGH, ONE]);
    let claim = fixture.run.claim;
    let mut engine = BitsReductionEngine::new(fixture.plan()).unwrap();
    assert!(engine.finish_rounds(ONE, refused_finish).is_err());
    for (round, claim) in [(1, claim), (0, claim + ONE)] {
        assert!(engine
            .prove_round(None, round, claim, refused_round)
            .is_err());
    }
    fixture.check_engine_rounds(&mut engine);
    let mut calls = 0;
    engine
        .finish_rounds(ONE, |request| {
            calls += 1;
            assert_eq!(request.sheets(), 1);
            assert_eq!(request.equality().rows(), 8);
            assert_eq!(request.reduction().tables(), 2);
            Ok::<_, IoError>(fixture.terminal())
        })
        .unwrap();
    assert_eq!(calls, 1);
    assert_eq!(engine.columns().unwrap(), fixture.terminal().columns);
    assert!(engine.finish_rounds(ONE, refused_finish).is_err());
    assert_eq!(engine.columns().unwrap(), fixture.terminal().columns);
}

// keep: (e) a terminal error or a wrong scalar count keeps its type and publishes no column
#[test]
fn terminal_failures_poison_engine() {
    let fixture = Fixture::new(1, [ZERO, HIGH, ONE]);
    for (tables, columns, lengths) in [
        (2, 256, None),
        (1, 256, Some((2, 1))),
        (3, 256, Some((2, 3))),
        (2, 255, Some((256, 255))),
        (2, 257, Some((256, 257))),
    ] {
        let mut engine = BitsReductionEngine::new(fixture.plan()).unwrap();
        fixture.check_engine_rounds(&mut engine);
        let failed = engine.finish_rounds(ONE, |_| {
            let mut reply = fixture.terminal();
            reply.tables.resize(tables, ZERO);
            reply.columns.resize(columns, ZERO);
            lengths.map(|_| reply).ok_or_else(evaluator_error)
        });
        assert_failure(failed.unwrap_err(), lengths);
        assert_eq!(engine.columns(), Err(ReductionError::Unfinished));
        assert!(engine.finish_rounds(ONE, refused_finish).is_err());
        assert!(engine
            .prove_round(None, 0, fixture.run.claim, refused_round)
            .is_err());
    }
}

// keep: (e) each malformed recipe dimension, point and sparse index returns its typed error
#[test]
fn plan_rejects_malformed_inputs() {
    const WORD: usize = usize::BITS as usize;
    let empty = Supports::default();
    let zeros = |first, second| [vec![ZERO; first], vec![ZERO; second]];
    let plan = BitsReductionPlan::new(inputs(512, &empty, zeros(3, 3))).unwrap();
    assert_eq!(plan.weights().each_ref().map(Vec::len), [512; 2]);

    for columns in [0, 255, 257, 768, 1024] {
        assert_eq!(
            BitsReductionPlan::new(inputs(columns, &empty, zeros(3, 3))).err(),
            Some(ReductionError::WeightLength {
                weight: 0,
                actual: columns
            })
        );
    }
    let rounds = ParError::LogSize {
        log_t: WORD,
        limit: WORD,
    };
    let packed = ReductionError::PackedGeometry {
        cycles: 1 << (WORD - 1),
        sheets: 2,
    };
    let unequal = ReductionError::LegPoint {
        leg: 1,
        actual: 2,
        expected: 3,
    };
    for (columns, points, expected) in [
        (256, zeros(0, 0), RoundError::EmptyPoint.into()),
        (256, zeros(WORD, WORD), rounds.into()),
        (512, zeros(WORD - 1, WORD - 1), packed),
        (256, zeros(3, 2), unequal),
    ] {
        assert_eq!(
            BitsReductionPlan::new(inputs(columns, &empty, points)).err(),
            Some(expected)
        );
    }
    for functional in 0..5 {
        let mut supports = Supports::default();
        supports[functional].push((256, HIGH));
        assert_eq!(
            BitsReductionPlan::new(inputs(256, &supports, zeros(3, 3))).err(),
            Some(ReductionError::WeightColumn {
                functional,
                column: 256,
                columns: 256
            })
        );
    }
}

// keep: (e) the core rejects table and packed-row shapes that disagree with its plan
#[test]
fn core_rejects_malformed_storage() {
    let fixture = Fixture::new(1, [ZERO, HIGH, ONE]);
    let count = |actual| ReductionError::TableCount {
        expected: 2,
        actual,
    };
    let packed = |actual| ReductionError::PackedRows {
        expected: 8,
        actual,
    };
    let short = ReductionError::TableLength {
        table: 0,
        actual: 4,
        expected: Some(8),
    };
    for (tables, length, rows, expected) in [
        (0, 8, 8, count(0)),
        (1, 8, 8, count(1)),
        (3, 8, 8, count(3)),
        (4, 8, 8, count(4)),
        (2, 8, 7, packed(7)),
        (2, 8, 9, packed(9)),
        (2, 4, 8, short),
    ] {
        let tables = vec![vec![ZERO; length]; tables];
        let bits = vec![[0; 4]; rows].into();
        assert_eq!(
            BitsReductionCore::new(tables, fixture.plan(), bits).err(),
            Some(expected)
        );
    }
}
