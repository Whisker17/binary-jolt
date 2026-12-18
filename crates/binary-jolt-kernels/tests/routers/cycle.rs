use std::sync::Arc;

use binary_jolt_kernels::router::cycle::RouterCycleRecipe;
use binary_jolt_kernels::router::shape::{
    synthetic_router_shapes, BitEntry, RouterError, RouterShape, RouterShapeRequest,
    SelectorFactor, WordSource,
};
use jolt_field::F128;
use jolt_sumcheck::{GroupedRounds, ProveRounds};

use super::fixtures::{
    all_slots, check_group, cycle_point, request, shape, synthetic, tiny_shape, tiny_trace,
    Instance,
};
use super::validation::router_cause;
use crate::support::relation::Relation;
use crate::support::trace::TableTrace;
use crate::support::{point, rng, ONE, ZERO};

const TINY_WORDS: [u64; 8] = [
    0x2f13, 0x751b, 0x916d, 0x836f, 0xa481, 0xc697, 0xe2b9, 0x13df,
];
/// Zero and one equality coordinates make the round's linear factor vanish at one or zero.
const SINGULAR: &[F128] = &[ZERO, ONE];
const WEIGHTED: RouterCycleRecipe = RouterCycleRecipe::Weighted;
const GENERAL: RouterCycleRecipe = RouterCycleRecipe::General;

/// A source, its shapes, the first cycle coordinates and the recipe they select.
type Case = (
    Arc<TableTrace>,
    Vec<RouterShape>,
    &'static [F128],
    RouterCycleRecipe,
);

/// A shape routing nothing, with word slots after the bit and factor slots.
fn unrouted(sources: Vec<WordSource>, column: usize, width: usize) -> RouterShape {
    let words = 6 + width..6 + width + sources.len().ilog2() as usize;
    shape(RouterShapeRequest {
        slots: words.end,
        sources,
        factors: vec![SelectorFactor {
            column,
            slots: (6..6 + width).collect(),
        }],
        word_slots: words.collect(),
        log_outputs: 0,
        route: vec![],
    })
}

// keep: (c) every recipe's batch proof, lifts, terminals and claims equal the defining sums
#[test]
fn batches_match_definitions() {
    let mut rng = rng(1402);
    let canonical = synthetic_router_shapes().unwrap();
    let all_rows = |log_t: usize| {
        let source = synthetic(log_t, 1 << log_t.saturating_sub(2), 1402);
        Arc::new(TableTrace::copy_of(source.as_ref()))
    };
    let tiny = tiny_trace(&TINY_WORDS, |_| true);
    let digit_bits = WordSource::Bits(vec![
        BitEntry::DigitBit { column: 5, bit: 3 },
        BitEntry::Zero,
        BitEntry::One,
    ]);
    let mixed_bank = vec![
        WordSource::Trace(0),
        digit_bits,
        WordSource::Bytecode(0),
        WordSource::Zero,
    ];
    let bytecode_bank = |index: usize| {
        vec![
            WordSource::Bytecode(index % 4),
            WordSource::Bytecode((index + 1) % 4),
            WordSource::Bits(vec![BitEntry::One]),
            WordSource::Zero,
        ]
    };
    let cases: [Case; 11] = [
        (all_rows(1), canonical.clone(), &[], WEIGHTED),
        (all_rows(2), canonical.clone(), &[], WEIGHTED),
        (all_rows(5), canonical.clone(), &[], WEIGHTED),
        (all_rows(8), canonical.clone(), &[], WEIGHTED),
        (all_rows(8), canonical, SINGULAR, WEIGHTED),
        (all_rows(8), vec![unrouted(mixed_bank, 5, 4)], &[], GENERAL),
        // More than eight distinct factor columns leave the cached gathers.
        (
            all_rows(8),
            (0..9)
                .map(|column| unrouted(vec![WordSource::Trace(column % 4)], column, 4))
                .collect(),
            &[],
            GENERAL,
        ),
        // More than eight shapes span two row-tile batches.
        (
            all_rows(8),
            (0..9)
                .map(|index| unrouted(bytecode_bank(index), 12, 6))
                .collect(),
            &[],
            GENERAL,
        ),
        (
            Arc::clone(&tiny),
            vec![tiny_shape(WordSource::Trace(0), 6); 9],
            &[],
            GENERAL,
        ),
        (
            Arc::clone(&tiny),
            vec![
                tiny_shape(WordSource::Zero, 6),
                tiny_shape(WordSource::Trace(0), 6),
            ],
            SINGULAR,
            GENERAL,
        ),
        (
            tiny,
            vec![tiny_shape(WordSource::Trace(0), 6)],
            &[ZERO; 3],
            GENERAL,
        ),
    ];
    for (source, shapes, prefix, recipe) in cases {
        let r_cycle = cycle_point(source.cycles.ilog2() as usize, prefix, &mut rng);
        let x = point(shapes[0].slots(), &mut rng);
        Instance::new(&source, &shapes, &r_cycle, &x).check_orders(recipe);
    }
}

// keep: (c) a claims pass may list one retained word many times
#[test]
fn repeated_claim_words() {
    let mut rng = rng(1408);
    let source = tiny_trace(&TINY_WORDS, |_| true);
    let shapes = [tiny_shape(WordSource::Trace(0), 6)];
    let instance = Instance::new(&source, &shapes, &[ZERO; 3], &point(6, &mut rng));
    let (_, lifts) = instance.core();
    instance.check_claims(&lifts, &[0; 9], &point(3, &mut rng));
}

/// The `code`-th order of `0..count`, from its factorial-base digits.
fn permutation(count: usize, mut code: usize) -> Vec<usize> {
    let mut remaining: Vec<_> = (0..count).collect();
    (1..=count)
        .rev()
        .map(|radix| {
            let digit = code % radix;
            code /= radix;
            remaining.remove(digit)
        })
        .collect()
}

/// `base` with every digit column reference `c` replaced by `outer[c]`.
fn renumbered(base: &RouterShape, outer: &[usize]) -> RouterShape {
    let mut request = request(base);
    for factor in &mut request.factors {
        factor.column = outer[factor.column];
    }
    for source in &mut request.sources {
        let WordSource::Bits(entries) = source else {
            continue;
        };
        for entry in entries {
            if let BitEntry::Indicator { column, .. } | BitEntry::DigitBit { column, .. } = entry {
                *column = outer[*column];
            }
        }
    }
    shape(request)
}

// keep: (c) the weighted pass is recognized by role under every shape order, reversed factors and renumbered columns
#[test]
fn weighted_recipe_is_recognized_by_role() {
    let mut rng = rng(1417);
    let canonical = synthetic_router_shapes().unwrap();
    let source = synthetic(3, 4, 1417);
    let mut moved = TableTrace::copy_of(source.as_ref());
    let columns = moved.columns.len();
    moved.columns.rotate_left(7);
    let moved = Arc::new(moved);
    let outer: Vec<_> = (0..columns)
        .map(|column| (column + columns - 7) % columns)
        .collect();
    let x = point(17, &mut rng);
    let random = point(3, &mut rng);
    let singular = cycle_point(3, SINGULAR, &mut rng);
    for case in 0..120 {
        let shapes: Vec<_> = permutation(5, case)
            .into_iter()
            .map(|index| {
                let mut request = request(&canonical[index]);
                if case % 2 == 1 {
                    request.factors.reverse();
                }
                shape(request)
            })
            .collect();
        let r_cycle = if case % 3 == 0 { &singular } else { &random };
        let instance = Instance::new(&source, &shapes, r_cycle, &x);
        let mut selection = all_slots(5);
        if case % 5 == 0 {
            selection[0].1 = ZERO;
            selection.reverse();
        }
        instance.check_batch(&selection, WEIGHTED);
        if case % 4 == 0 {
            let shapes: Vec<_> = shapes
                .iter()
                .map(|shape| renumbered(shape, &outer))
                .collect();
            Instance::new(&moved, &shapes, r_cycle, &x).check_batch(&all_slots(5), WEIGHTED);
        }
    }
}

// keep: (c) every member subset and zero-coefficient pattern equals the defining messages
#[test]
fn every_member_subset() {
    let mut rng = rng(1416);
    let shapes = synthetic_router_shapes().unwrap();
    for log_t in [4, 5, 6] {
        let source = synthetic(log_t, 64, 1416);
        let x = point(17, &mut rng);
        for prefix in [&[][..], SINGULAR] {
            let r_cycle = cycle_point(log_t, prefix, &mut rng);
            let instance = Instance::new(&source, &shapes, &r_cycle, &x);
            for mask in 1_usize..1 << 5 {
                let slots: Vec<_> = (0..5).filter(|slot| (mask >> slot) & 1 != 0).collect();
                let full = slots.len() == 5;
                let mut zeroed = vec![vec![], vec![slots[0]], slots.clone()];
                if full {
                    zeroed.extend((1..5).map(|slot| vec![slot]));
                }
                zeroed.dedup();
                for zeroed in zeroed {
                    let coefficient = |slot: usize| {
                        if zeroed.contains(&slot) {
                            ZERO
                        } else {
                            F128::from_raw(slot as u128 + 2)
                        }
                    };
                    let selection: Vec<_> = slots
                        .iter()
                        .map(|&slot| (slot, coefficient(slot)))
                        .collect();
                    let recipe = if full { WEIGHTED } else { GENERAL };
                    instance.check_batch(&selection, recipe);
                }
            }
        }
    }
}

// keep: (c) shared triple weights initialize on a pair the first member is absent from
#[test]
fn pair_absent_from_the_first_triple() {
    let mut rng = rng(1415);
    let source = synthetic(8, 64, 1415);
    let canonical = synthetic_router_shapes().unwrap();
    let shapes = [canonical[1].clone(), canonical[3].clone()];
    let x = point(17, &mut rng);
    for prefix in [&[][..], &[ZERO], &[ONE]] {
        let r_cycle = cycle_point(8, prefix, &mut rng);
        let instance = Instance::new(&source, &shapes, &r_cycle, &x);
        let selected = |member: &Relation, cycle: usize| {
            let mut factors = member.leaves[2..].iter();
            factors.all(|factor| factor[cycle] != ZERO)
        };
        let members = &instance.definition.cycle;
        assert!((0..256).step_by(2).any(|low| {
            let pair = [low, low + 1];
            !pair.iter().any(|&cycle| selected(&members[0], cycle))
                && pair.iter().any(|&cycle| selected(&members[1], cycle))
        }));
        instance.check_orders(GENERAL);
    }
}

// keep: (c) a factor present on one side of the pair gives a hand-computed cubic
#[test]
fn literal_cubic() {
    let t = F128::from_raw(0x0081_a976);
    let challenge = F128::from_raw(0x1189);
    let source = tiny_trace(&[1, 0], |cycle| cycle == 1);
    let shapes = [tiny_shape(WordSource::Trace(0), 6)];
    let instance = Instance::new(&source, &shapes, &[t], &[ZERO; 6]);
    assert_eq!(instance.definition.cycle[0].leaves[1], [ONE, ZERO]);
    let runs = instance.runs(&[challenge]);
    assert_eq!(runs[0].claim, ZERO);
    assert_eq!(runs[0].messages[0].coefficients(), [ZERO, ONE + t, t, ONE]);
    assert_eq!(runs[0].leaf_values[1..], [ONE + challenge, challenge]);
    check_group(&mut instance.core().0, &[(0, ONE)], &runs);
    instance.check_orders(GENERAL);
}

// keep: (c) an equality scalar bound to zero gives zero messages and correct terminals
#[test]
fn vanishing_equality_scalar() {
    let mut rng = rng(1404);
    let source = tiny_trace(&[7, 11, 17, 23, 31, 41, 43, 53], |_| true);
    let shapes = [tiny_shape(WordSource::Trace(0), 7)];
    let r_cycle = [F128::from_raw(83), ZERO, ONE];
    let instance = Instance::new(&source, &shapes, &r_cycle, &point(7, &mut rng));
    let runs = instance.runs(&[ONE + r_cycle[0], F128::from_raw(109), F128::from_raw(127)]);
    let later = runs[0].messages[1..].iter();
    assert!(later
        .flat_map(|message| message.coefficients())
        .all(|&c| c == ZERO));
    check_group(&mut instance.core().0, &[(0, ONE)], &runs);
}

// keep: (a) dropped descriptors are allowed, and an unselected one cannot finish
#[test]
fn unselected_descriptors() {
    let mut rng = rng(1414);
    let source = synthetic(8, 64, 1414);
    let shapes = synthetic_router_shapes().unwrap();
    let (r_cycle, x) = (point(8, &mut rng), point(17, &mut rng));
    let challenges = point(8, &mut rng);
    let instance = Instance::new(&source, &shapes, &r_cycle, &x);
    let mut core = instance.core().0;
    let mut unselected = core.members().remove(4);
    let selection = [3, 1].map(|slot| (slot, F128::from_raw(slot as u128 + 5)));
    check_group(&mut core, &selection, &instance.runs(&challenges));
    assert_eq!(core.configured_recipe(), Ok(GENERAL));
    assert_eq!(unselected.final_values(), Err(RouterError::Unfinished));
    assert_eq!(
        router_cause(core.final_native_claim(4)),
        RouterError::UnselectedGroupSlot { slot: 4 }
    );
    // A descriptor cannot tell whether it is selected while rounds run; the
    // published completion has no values for it, so its finish is refused.
    for round in 0..8_usize {
        let bind = round.checked_sub(1).map(|previous| challenges[previous]);
        unselected.accept_group_round(bind, round).unwrap();
    }
    assert_eq!(
        router_cause(unselected.accept_group_finish(challenges[7])),
        RouterError::GroupFinalTransition
    );
    assert_eq!(unselected.final_values(), Err(RouterError::Unfinished));
}
