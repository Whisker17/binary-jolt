//! Weighted bit tables and the reduction of their equality-weighted claims.

mod bits;
mod engine;

use crate::support::allocator::{
    with_allocation_pool, AllocationMeasurement, CountingAllocator, RAYON_WORKER_ALLOWANCE,
};
use crate::support::matrix::{bit_tables, bit_weights};
use crate::support::proof::Batch;
use crate::support::relation::Relation;
use crate::support::trace::TableTrace;
use crate::support::{assert_live, drive, equalities, on_pool, point, rng, ONE, POOLS, ZERO};
use binary_jolt_kernels::oracle::mle_at;
use binary_jolt_kernels::reduction::{
    g_pass_digits, ColumnMap, ReductionCore, ReductionError, ReductionLeg,
};
use binary_jolt_kernels::round::RoundError;
use binary_jolt_kernels::source::{CycleSource, ValidatedTrace};
use binary_jolt_kernels::synth::{SynthProfile, SyntheticTrace};
use jolt_field::{Field, F128};
use rand_chacha::rand_core::RngCore;
use rand_chacha::ChaCha20Rng;
use std::mem::{size_of, size_of_val};
use std::sync::Arc;

fn synthetic(log_t: usize, seed: u64) -> SyntheticTrace {
    let rows = 1 << log_t.saturating_sub(2);
    SyntheticTrace::new(SynthProfile::Local, log_t, rows, seed).unwrap()
}

/// Legs over the listed tables at random points, with true claims.
fn random_legs(
    tables: &[Vec<F128>],
    indices: &[usize],
    rng: &mut ChaCha20Rng,
) -> Vec<ReductionLeg> {
    indices
        .iter()
        .map(|&table| {
            let point = point(tables[table].len().ilog2() as usize, rng);
            ReductionLeg {
                table,
                claim: mle_at(&tables[table], &point).unwrap(),
                point,
                coefficient: F128::random(rng),
            }
        })
        .collect()
}

/// `sum_x sum_leg coefficient * table(x) * eq(point, x)`; the tables are the first leaves.
fn definition(tables: &[Vec<F128>], legs: &[ReductionLeg]) -> Relation {
    let points = legs.iter().map(|leg| equalities(&leg.point));
    let leaves = tables.iter().cloned().chain(points).collect();
    let terms: Vec<_> = legs
        .iter()
        .map(|leg| (leg.table, leg.coefficient))
        .collect();
    let count = tables.len();
    Relation::new(leaves, 2, move |values| {
        terms
            .iter()
            .zip(&values[count..])
            .map(|(&(table, coefficient), &equality)| coefficient * values[table] * equality)
            .sum()
    })
}

fn check_digit_pass(
    source: impl CycleSource,
    rows: &[[u64; 4]],
    map: &[ColumnMap],
    weights: &[Vec<F128>],
) {
    let trace = ValidatedTrace::new(Arc::new(source)).unwrap();
    for count in 1..=weights.len() {
        let weights = &weights[..count];
        assert_eq!(
            g_pass_digits(&trace, map, weights).unwrap(),
            bit_tables(rows, weights),
            "{count} weights over {} cycles",
            rows.len()
        );
    }
}

// keep: (c) words, indicators and flags, under partial and full weights, equal the bit sum
#[test]
fn digit_pass_matches_definition() {
    let mut rng = rng(718);
    let map = SyntheticTrace::column_map();
    let mut partial = bit_weights(&mut rng);
    partial.push(partial[0].clone());
    // The synthetic map covers the first 231 columns.
    let mut covered: Vec<_> = (0..4).map(|_| point(256, &mut rng)).collect();
    for weights in &mut covered {
        weights[231..].fill(ZERO);
    }
    let words = [0, 1, 2, 3].map(|trace_word| ColumnMap::Word {
        start: 64 * trace_word,
        trace_word,
    });
    let full: Vec<_> = (0..4).map(|_| point(256, &mut rng)).collect();
    for log_t in [3, 8] {
        for weights in [&partial, &covered] {
            let source = synthetic(log_t, 313);
            let rows = source.rows().to_vec();
            check_digit_pass(source, &rows, &map, weights);
        }
        let rows: Vec<[u64; 4]> = (0..1 << log_t)
            .map(|_| std::array::from_fn(|_| rng.next_u64()))
            .collect();
        let source = (0..4).fold(TableTrace::new(rows.len()), |source, word| {
            source.with_word(|cycle| rows[cycle][word])
        });
        check_digit_pass(source, &rows, &words, &full);
    }
}

// keep: (c) distinct, shared, repeated-point and zero-coefficient legs equal the definition
#[test]
fn legs_match_definition() {
    for rounds in 1..=8 {
        let mut rng = rng(771 + rounds as u64);
        let tables: Vec<_> = (0..3).map(|_| point(1 << rounds, &mut rng)).collect();
        let distinct = random_legs(&tables, &[0, 1, 2], &mut rng);
        let mut zero_coefficient = distinct.clone();
        zero_coefficient[1].coefficient = ZERO;
        let mut same_point = distinct.clone();
        same_point[2] = ReductionLeg {
            coefficient: F128::from_raw(73),
            ..distinct[1].clone()
        };
        for legs in [
            distinct,
            zero_coefficient,
            same_point,
            random_legs(&tables, &[0, 1, 2, 2], &mut rng),
            random_legs(&tables, &[0, 1, 2, 2, 1, 1, 1, 1], &mut rng),
        ] {
            let relation = definition(&tables, &legs);
            let mut core = ReductionCore::new(tables.clone(), legs).unwrap();
            core.check_claims().unwrap();
            assert_eq!(core.final_values(), Err(ReductionError::Unfinished));
            let batch = Batch::new(vec![(&relation, F128::from_raw(127))]);
            let proved = batch.check(&mut [&mut core]);
            assert_eq!(
                core.final_values().unwrap(),
                &relation.leaf_values(&proved.challenges)[..3]
            );
        }
    }
}

// keep: (e) a false leg claim is named by the diagnostic and fails only the terminal relation
#[test]
fn false_claim_fails_terminal_relation() {
    let mut rng = rng(779);
    let tables: Vec<_> = (0..3).map(|_| point(1 << 8, &mut rng)).collect();
    let mut legs = random_legs(&tables, &[0, 1, 2, 2], &mut rng);
    let relation = definition(&tables, &legs);
    let actual = legs[1].claim;
    let expected = actual + ONE;
    legs[1].claim = expected;
    let error = legs[1].coefficient;
    let mut core = ReductionCore::new(tables, legs).unwrap();
    assert_eq!(
        core.check_claims(),
        Err(ReductionError::Claim {
            leg: 1,
            expected,
            actual
        })
    );
    let proved = Batch::check_false_claim(&relation, error, &mut core);
    assert_eq!(
        core.final_values().unwrap(),
        &relation.leaf_values(&proved.challenges)[..3]
    );
}

// keep: (c) tables and rounds over two 4,096-cycle chunks are the same on every pool
#[test]
fn two_chunks_match_definition() {
    let mut rng = rng(173);
    let source = synthetic(13, 918);
    let map = SyntheticTrace::column_map();
    let weights = bit_weights(&mut rng);
    let expected = bit_tables(source.rows(), &weights);
    let trace = ValidatedTrace::new(Arc::new(source)).unwrap();
    let legs = random_legs(&expected, &[0, 1, 2, 2], &mut rng);
    let run = definition(&expected, &legs).run(&point(13, &mut rng));
    for threads in POOLS {
        on_pool(threads, || {
            let tables = g_pass_digits(&trace, &map, &weights).unwrap();
            assert_eq!(tables, expected);
            let mut core = ReductionCore::new(tables, legs.clone()).unwrap();
            core.check_claims().unwrap();
            run.check(&mut core);
            assert_eq!(core.final_values().unwrap(), &run.leaf_values[..3]);
        });
    }
}

// keep: (e) each malformed table or leg returns its typed error
#[test]
fn core_rejects_malformed_inputs() {
    let leg = |table, coordinates| ReductionLeg {
        table,
        point: vec![ZERO; coordinates],
        coefficient: ONE,
        claim: ZERO,
    };
    let table = |length| vec![ZERO; length];
    let length = ReductionError::TableLength {
        table: 0,
        actual: 12,
        expected: Some(12),
    };
    let leg_table = ReductionError::LegTable {
        leg: 0,
        table: 3,
        tables: 3,
    };
    let leg_point = ReductionError::LegPoint {
        leg: 0,
        actual: 2,
        expected: 3,
    };
    for (tables, legs, expected) in [
        (vec![table(12)], vec![], length),
        (vec![table(8); 3], vec![leg(3, 3)], leg_table),
        (vec![table(8)], vec![leg(0, 2)], leg_point),
        (
            vec![table(1)],
            vec![leg(0, 0)],
            RoundError::EmptyPoint.into(),
        ),
        (
            vec![table(8)],
            vec![leg(0, 3); 9],
            ReductionError::LegCount { count: 9 },
        ),
    ] {
        assert_eq!(ReductionCore::new(tables, legs).err(), Some(expected));
    }
}

// keep: (e) each malformed weight or map returns its typed error
#[test]
fn digit_pass_rejects_malformed_inputs() {
    let source = TableTrace::copy_of(&synthetic(3, 817)).with_column(1, |_| Some(0));
    let (words, columns) = (source.trace_words(), source.digit_columns());
    let one_bit = columns - 1;
    let trace = source.validated();
    let word = |start, trace_word| ColumnMap::Word { start, trace_word };
    let indicators = |start, column| ColumnMap::Indicators { start, column };
    let flags = |start, columns| ColumnMap::Flags { start, columns };
    let range = |start, length| ReductionError::MapRange { start, length };
    let width = |count, offending_column| ReductionError::MapFlags {
        count,
        offending_column,
    };
    let outside = ReductionError::MapColumn {
        column: columns,
        columns,
    };
    let overlap = ReductionError::MapOverlap { column: 64 };
    let trace_word = ReductionError::MapTraceWord {
        trace_word: words,
        words,
    };
    for (map, expected) in [
        (vec![word(200, 0)], range(200, 64)),
        (vec![flags(256, vec![18])], range(256, 1)),
        (vec![word(64, 0), indicators(64, 0)], overlap.clone()),
        (vec![flags(64, vec![18]), indicators(64, 0)], overlap),
        (vec![word(0, words)], trace_word),
        (vec![indicators(0, columns)], outside.clone()),
        (vec![flags(80, vec![18, columns])], outside),
        (vec![flags(80, vec![])], width(0, None)),
        (vec![flags(80, vec![18; 9])], width(9, None)),
        (vec![flags(0, vec![one_bit])], width(1, Some((one_bit, 1)))),
    ] {
        assert_eq!(g_pass_digits(&trace, &map, &[]), Err(expected));
    }
    let short = ReductionError::WeightLength {
        weight: 0,
        actual: 255,
    };
    let uncovered = ReductionError::Uncovered {
        weight: 0,
        column: 255,
    };
    let mut last_column = vec![ZERO; 256];
    last_column[255] = ONE;
    for (weights, expected) in [
        (vec![vec![ZERO; 255]], short),
        (
            vec![vec![ZERO; 256]; 5],
            ReductionError::WeightCount { count: 5 },
        ),
        (vec![last_column], uncovered),
    ] {
        let map = SyntheticTrace::column_map();
        assert_eq!(g_pass_digits(&trace, &map, &weights), Err(expected));
    }
}

// keep: (a) rounds allocate metadata only, and the core retains only its terminal values
#[test]
fn round_allocations() {
    with_allocation_pool(1, |pool| {
        pool.install(|| {
            let counts = [8, 13, 14, 17].map(|rounds| {
                let mut rng = rng(771 + rounds as u64);
                let tables: Vec<_> = (0..3).map(|_| point(1 << rounds, &mut rng)).collect();
                let legs = random_legs(&tables, &[0, 1, 2, 2], &mut rng);
                let claim = legs.iter().map(|leg| leg.coefficient * leg.claim).sum();
                let challenges = point(rounds, &mut rng);
                let device = CountingAllocator::live_bytes();
                let mut core = ReductionCore::new(tables.clone(), legs.clone()).unwrap();
                let measurement = AllocationMeasurement::begin();
                let _ = drive(&mut core, &challenges, claim);
                let stats = measurement.finish();
                assert!(
                    stats.allocs <= 16 * rounds + 64 + RAYON_WORKER_ALLOWANCE.allocs,
                    "{} allocations for {rounds} rounds",
                    stats.allocs
                );
                assert!(stats.peak_bytes <= 64 * 1024 + RAYON_WORKER_ALLOWANCE.bytes);
                assert_live(device + size_of_val(core.final_values().unwrap()), 1);
                drop(core);
                assert_live(device, 1);
                stats.allocs
            });
            // From 13 to 17 rounds the round-chunks grow from 14 to 74.
            assert!(counts[3] <= counts[1] + 16 * (17 - 13) + RAYON_WORKER_ALLOWANCE.allocs);
        });
    });
}

// keep: (a) the digit pass allocates lookups and views only, and retains only its output
#[test]
fn digit_pass_allocations() {
    with_allocation_pool(1, |pool| {
        pool.install(|| {
            let map = SyntheticTrace::column_map();
            let weights = bit_weights(&mut rng(818));
            let counts = [8, 14, 16].map(|log_t| {
                let source = synthetic(log_t, 713);
                let expected = bit_tables(source.rows(), &weights);
                let trace = ValidatedTrace::new(Arc::new(source)).unwrap();
                drop(g_pass_digits(&trace, &map, &weights).unwrap());
                let device = CountingAllocator::live_bytes();
                let measurement = AllocationMeasurement::begin();
                let tables = g_pass_digits(&trace, &map, &weights).unwrap();
                let stats = measurement.finish();
                assert!(
                    stats.allocs <= 256 + RAYON_WORKER_ALLOWANCE.allocs,
                    "{} allocations at log_t={log_t}",
                    stats.allocs
                );
                let output = tables.capacity() * size_of::<Vec<F128>>()
                    + tables
                        .iter()
                        .map(|table| table.capacity() * size_of::<F128>())
                        .sum::<usize>();
                assert!(stats.peak_bytes <= output + 128 * 1024 + RAYON_WORKER_ALLOWANCE.bytes);
                assert!(
                    (output..=output + RAYON_WORKER_ALLOWANCE.bytes).contains(&stats.final_bytes)
                );
                assert_eq!(tables, expected);
                drop(tables);
                assert_live(device, 1);
                stats.allocs
            });
            // From log_t 14 to 16 the tiles grow from 64 to 256.
            assert!(counts[2] <= counts[1] + RAYON_WORKER_ALLOWANCE.allocs);
        });
    });
}
