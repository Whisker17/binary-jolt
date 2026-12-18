use std::mem::size_of;
use std::sync::Arc;

use binary_jolt_kernels::router::cycle::RouterCycleRecipe;
use binary_jolt_kernels::router::lift::{lift_plan, source_lift_deferred, LiftPlan};
use binary_jolt_kernels::router::shape::{
    synthetic_router_shapes, BitEntry, RouterShapeRequest, SelectorFactor, WordSource,
};
use binary_jolt_kernels::router::short::RouterShortCore;
use binary_jolt_kernels::source::{CycleSource, ValidatedTrace};
use binary_jolt_kernels::synth::{SynthProfile, SyntheticTrace};
use jolt_field::F128;
use jolt_sumcheck::ProveRounds;

use super::definition::Definition;
use super::fixtures::{routed_shapes, shape, synthetic, tiny_shape, tiny_trace, Instance};
use crate::support::allocator::{with_allocation_pool, CountingAllocator};
use crate::support::{equalities, point, rng, weighted_bits, ONE, ZERO};

// keep: (c) an unrouted bit stays in the fold, and the short round is a hand-computed quadratic
#[test]
fn literal_fold_and_quadratic() {
    let words = [2, 0xd591, 0x7168, 0xa938, 0x8921, 0xb442, 0x3714, 0x6542];
    let source = tiny_trace(&words, |_| true);
    let shapes = [tiny_shape(WordSource::Trace(0), 6)];
    let folds = Instance::new(&source, &shapes, &[ZERO; 3], &[ZERO; 6]).check_fold();
    let mut expected = vec![ZERO; 64];
    expected[1] = ONE;
    assert_eq!(folds, [expected]);
    let mut short = RouterShortCore::with_output_weights(&shapes, &[ONE], folds).unwrap();
    let message = short.prove_round(None, 0, ZERO).unwrap();
    assert_eq!(message.coefficients(), [ZERO, ONE, ONE]);
    assert_eq!(message.evaluate(F128::from_raw(2)), F128::from_raw(6));
}

// keep: (c) a constant source folds to the weight of its present cycles at random and Boolean points
#[test]
fn constant_bank_with_absent_digits() {
    let mut rng = rng(1403);
    let x = point(6, &mut rng);
    let shapes = [tiny_shape(WordSource::Bits(vec![BitEntry::One]), 6)];
    for missing in [false, true] {
        let present = |cycle: usize| !missing || !cycle.is_multiple_of(3);
        let source = tiny_trace(&[0; 8], present);
        let random = Instance::new(&source, &shapes, &point(3, &mut rng), &x);
        let _ = random.check_fold();
        random.check_orders(RouterCycleRecipe::General);
        for cycle in 0..8 {
            let r_cycle = [0, 1, 2].map(|bit| F128::from_raw((cycle >> bit) & 1));
            let instance = Instance::new(&source, &shapes, &r_cycle, &x);
            let mut expected = vec![ZERO; 64];
            expected[0] = F128::from_raw(present(cycle as usize).into());
            assert_eq!(instance.check_fold(), [expected]);
            instance.check_orders(RouterCycleRecipe::General);
        }
    }
}

// keep: (a) into_word moves one table without copying and frees every other table
#[test]
fn into_word_moves_its_allocation() {
    with_allocation_pool(1, |pool| {
        pool.install(|| {
            let source = synthetic(8, 64, 1420);
            let trace = ValidatedTrace::new(Arc::clone(&source)).unwrap();
            let shapes = synthetic_router_shapes().unwrap();
            let x = point(17, &mut rng(1420));
            let bit_weights = equalities(&x[..6]);
            let bytes = |table: &Vec<F128>| table.capacity() * size_of::<F128>();
            let lift = |shapes| {
                let (_, lifts) = source_lift_deferred(&trace, shapes, &x, |_| true).unwrap();
                lifts
            };
            let words = lift(&shapes).word_indices().to_vec();
            assert!(words.len() > 1);
            for (index, word) in words.into_iter().enumerate() {
                let lifts = lift(&shapes);
                let original = &lifts.tables()[index];
                let layout = (original.as_ptr(), original.len(), original.capacity());
                let others = lifts.tables().iter().map(bytes).sum::<usize>() - bytes(original);
                let expected: Vec<_> = (0..source.cycles())
                    .map(|cycle| weighted_bits(&bit_weights, source.trace_word(word, cycle)))
                    .collect();
                let before = CountingAllocator::live_bytes();
                let table = lifts.into_word(word).unwrap();
                let after = CountingAllocator::live_bytes();
                assert_eq!((table.as_ptr(), table.len(), table.capacity()), layout);
                assert_eq!(table, expected);
                assert!(after + others <= before);
            }
            for word in [3, usize::MAX] {
                let lifts = lift(&shapes[..1]);
                assert!(!lifts.word_indices().contains(&word));
                let tables: usize = lifts.tables().iter().map(bytes).sum();
                let before = CountingAllocator::live_bytes();
                assert!(lifts.into_word(word).is_none());
                assert!(CountingAllocator::live_bytes() + tables <= before);
            }
        });
    });
}

// keep: (c) a word first read by the second shape tile is retained, even with a zero source coefficient
#[test]
fn later_shape_tile_retains_its_word() {
    let bit19 = 1 << 19;
    let words = [
        0,
        bit19,
        bit19 | 3,
        4,
        bit19 | (1 << 63),
        1 << 20,
        1 << 63,
        bit19 | 0x100,
    ];
    let source = tiny_trace(&words, |_| true);
    let mut sources = vec![WordSource::Bits(vec![BitEntry::One; 64]); 8];
    sources.push(WordSource::Trace(0));
    let shapes: Vec<_> = sources
        .into_iter()
        .map(|source| {
            shape(RouterShapeRequest {
                slots: 7,
                sources: vec![source, WordSource::Zero],
                factors: vec![SelectorFactor {
                    column: 0,
                    slots: vec![],
                }],
                word_slots: vec![6],
                log_outputs: 0,
                route: vec![],
            })
        })
        .collect();
    for word_point in [ONE, F128::from_raw(17)] {
        let x = [ONE, ONE, ZERO, ZERO, ONE, ZERO, word_point];
        let instance = Instance::new(&source, &shapes, &[ZERO; 3], &x);
        let (_, lifts) = instance.core();
        assert_eq!(lifts.word_indices(), [0]);
        assert_eq!(
            lifts.tables(),
            [[ZERO, ONE, ONE, ZERO, ONE, ZERO, ZERO, ONE]]
        );
        if word_point == ONE {
            let mut members = instance.definition.cycle.iter();
            assert!(members.all(|member| member.leaves[1] == [ZERO; 8]));
        }
    }
}

fn byte_lift(plan: &LiftPlan, word: u64) -> F128 {
    let tables = plan.lift().tables().iter();
    tables
        .zip(word.to_le_bytes())
        .map(|(table, byte)| table[usize::from(byte)])
        .sum()
}

// keep: (c) the compiled lift plan's terms sum to every defining source and word lift
#[test]
fn lift_plan_terms() {
    let mut rng = rng(1430);
    for profile in [
        SynthProfile::Local,
        SynthProfile::AllRows,
        SynthProfile::UniformDigits,
        SynthProfile::SmallValues,
        SynthProfile::Chained,
    ] {
        let source = Arc::new(SyntheticTrace::new(profile, 6, 16, 1430).unwrap());
        let trace = ValidatedTrace::new(Arc::clone(&source)).unwrap();
        for shapes in [synthetic_router_shapes().unwrap(), routed_shapes(&mut rng)] {
            let x = point(17, &mut rng);
            let bit_weights = equalities(&x[..6]);
            let definition = Definition::new(source.as_ref(), &shapes, &[ZERO; 6], &x);
            let plan = lift_plan(&trace, &shapes, &x).unwrap();
            let mut words: Vec<_> = shapes
                .iter()
                .flat_map(|shape| shape.sources())
                .filter_map(|word| match word {
                    WordSource::Trace(word) => Some(*word),
                    _ => None,
                })
                .collect();
            words.sort_unstable();
            words.dedup();
            assert_eq!(plan.trace_words(), words);
            assert_eq!(plan.shapes().len(), shapes.len());
            for (position, &column) in plan.columns().iter().enumerate() {
                for shape in plan.shapes() {
                    assert_eq!(shape.digits[position].len(), (1 << source.bits(column)) + 1);
                }
            }
            for cycle in 0..source.cycles() {
                let row = source.bytecode_index(cycle);
                let mut lifts = Vec::new();
                for &word in plan.trace_words() {
                    let value = source.trace_word(word, cycle);
                    let lift = byte_lift(&plan, value);
                    assert_eq!(lift, weighted_bits(&bit_weights, value));
                    lifts.push(lift);
                }
                lifts.extend(
                    plan.bytecode_words()
                        .iter()
                        .map(|&word| byte_lift(&plan, source.bytecode_word(word, row))),
                );
                for (shape, member) in plan.shapes().iter().zip(&definition.cycle) {
                    assert_eq!(shape.trace.len() + shape.bytecode.len(), lifts.len());
                    let word_terms = shape.trace.iter().chain(&shape.bytecode).zip(&lifts);
                    let digit_terms = plan.columns().iter().zip(&shape.digits);
                    let value = shape.constant
                        + word_terms
                            .map(|(&coefficient, &lift)| coefficient * lift)
                            .sum::<F128>()
                        + digit_terms
                            .map(|(&column, table)| {
                                table[source.digit(column, cycle).map_or(0, |digit| digit + 1)]
                            })
                            .sum::<F128>();
                    assert_eq!(value, member.leaves[1][cycle], "{profile:?}");
                }
            }
        }
    }
}
