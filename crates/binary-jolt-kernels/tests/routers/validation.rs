use std::error::Error;
use std::fmt::Debug;
use std::sync::Arc;

use binary_jolt_kernels::packed::scatter::ScatterPlan;
use binary_jolt_kernels::round::RoundError;
use binary_jolt_kernels::router::claims::claims_pass;
use binary_jolt_kernels::router::cycle::{
    RouterCycleRecipe, RouterRoundPlan, RoutersCycleCore, WeightedMiss,
};
use binary_jolt_kernels::router::lift::source_lift_deferred;
use binary_jolt_kernels::router::shape::{
    synthetic_router_shapes, BitEntry, RouterError, RouterShape, RouterShapeRequest,
    SelectorFactor, WordSource,
};
use binary_jolt_kernels::router::short::RouterShortCore;
use binary_jolt_kernels::source::{CycleSource, ValidatedTrace};
use binary_jolt_kernels::BinaryJoltKernelError;
use jolt_field::F128;
use jolt_sumcheck::{GroupMemberInput, GroupedRounds, ProveRounds, SumcheckError};

use super::fixtures::{
    all_slots, inputs, shape, synthetic, tiny_shape, tiny_trace, weighted_claim, weighted_message,
    zero_claims, Instance,
};
use crate::support::proof::trimmed;
use crate::support::relation::Run;
use crate::support::trace::{optional_group, TableTrace};
use crate::support::{ONE, ZERO};

/// The router error inside a refused sum-check call.
pub(super) fn router_cause<T: Debug>(result: Result<T, SumcheckError<F128>>) -> RouterError {
    result
        .unwrap_err()
        .source()
        .and_then(|source| source.downcast_ref::<BinaryJoltKernelError>())
        .and_then(|kernel| kernel.source())
        .and_then(|source| source.downcast_ref::<RouterError>())
        .cloned()
        .unwrap()
}

fn factor(column: usize, slots: impl IntoIterator<Item = usize>) -> SelectorFactor {
    SelectorFactor {
        column,
        slots: slots.into_iter().collect(),
    }
}

fn one_word(slots: usize, source: WordSource, factors: Vec<SelectorFactor>) -> RouterShapeRequest {
    RouterShapeRequest {
        slots,
        sources: vec![source],
        factors,
        word_slots: vec![],
        log_outputs: 0,
        route: vec![],
    }
}

fn table_length(table: &'static str, expected: usize, actual: usize) -> RouterError {
    RouterError::TableLength {
        table,
        expected,
        actual,
    }
}

fn point_length(expected: usize, actual: usize) -> RouterError {
    RouterError::PointLength { expected, actual }
}

// keep: (e) the lift and the claims pass name each malformed point, word and column
#[test]
fn malformed_lifts_and_claims() {
    let source = synthetic(3, 2, 1405);
    let trace = Arc::new(ValidatedTrace::new(Arc::clone(&source)).unwrap());
    let plan = ScatterPlan::new(Arc::clone(&trace)).unwrap();
    let shapes = synthetic_router_shapes().unwrap();
    let lift = |shapes: &[RouterShape], x: &[F128]| {
        source_lift_deferred(&trace, shapes, x, |_| true).map(|(_, lifts)| lifts)
    };
    let x = [ZERO; 17];
    assert_eq!(lift(&shapes, &x[..16]).err(), Some(point_length(17, 16)));

    let words = source.trace_words();
    for (lifted, word, point, expected) in [
        (1, 3, 3, RouterError::MissingRetainedWord { word: 3 }),
        (5, 0, 2, point_length(3, 2)),
        (
            5,
            words,
            3,
            RouterError::WordIndex {
                bank: "trace",
                index: words,
                words,
            },
        ),
    ] {
        let lifts = lift(&shapes[..lifted], &x).unwrap();
        let claims = claims_pass(&trace, &lifts, &[word], &plan, &[ZERO; 3][..point]);
        assert_eq!(claims.err(), Some(expected));
    }

    let columns = source.digit_columns();
    let outside = || RouterError::Column {
        column: columns,
        columns,
    };
    let word_index = |bank, words| RouterError::WordIndex {
        bank,
        index: words,
        words,
    };
    let entry = |kind, value, bound| RouterError::Entry {
        column: 0,
        kind,
        value,
        bound,
    };
    let indicator = |column, value| WordSource::Bits(vec![BitEntry::Indicator { column, value }]);
    let digit_bit = |column, bit| WordSource::Bits(vec![BitEntry::DigitBit { column, bit }]);
    let width = RouterError::FactorWidth {
        column: 0,
        expected: 4,
        actual: 3,
    };
    let valid = || factor(12, 6..12);
    for (word, factor, expected) in [
        (
            WordSource::Trace(words),
            valid(),
            word_index("trace", words),
        ),
        (WordSource::Bytecode(4), valid(), word_index("bytecode", 4)),
        (WordSource::Zero, factor(columns, []), outside()),
        (indicator(columns, 0), valid(), outside()),
        (digit_bit(columns, 0), valid(), outside()),
        (WordSource::Zero, factor(0, 6..9), width),
        (indicator(0, 16), valid(), entry("indicator", 16, 16)),
        (digit_bit(0, 4), valid(), entry("digit bit", 4, 4)),
    ] {
        let invalid = shape(one_word(17, word, vec![factor]));
        assert_eq!(lift(&[invalid], &x).err(), Some(expected));
    }
}

// keep: (e) the short core refuses missing, mixed and mis-sized shapes, weights and folds
#[test]
fn malformed_short_cores() {
    let shapes = synthetic_router_shapes().unwrap();
    let tiny = [6, 7].map(|slots| tiny_shape(WordSource::Trace(0), slots));
    let folds: Vec<_> = shapes
        .iter()
        .map(|shape| vec![ZERO; shape.fold_len()])
        .collect();
    let mut short_fold = folds.clone();
    let fold = shapes[0].fold_len();
    short_fold[0].truncate(fold / 2);
    let mixed = RouterError::SlotCount {
        expected: 6,
        actual: 7,
    };
    for (shapes, weights, folds, expected) in [
        (&[][..], 1, vec![], RouterError::EmptyShapes),
        (&shapes[..], 1024, vec![], table_length("fold list", 5, 0)),
        (
            &shapes[..],
            2048,
            folds.clone(),
            table_length("output weights", 1024, 2048),
        ),
        (
            &shapes[..],
            1024,
            short_fold,
            table_length("fold", fold, fold / 2),
        ),
        (&tiny[..], 1, vec![vec![ZERO; 64]; 2], mixed),
    ] {
        let core = RouterShortCore::with_output_weights(shapes, &vec![ZERO; weights], folds);
        assert_eq!(core.err(), Some(expected));
    }
    let core = RouterShortCore::with_output_weights(&shapes, &[ZERO; 1024], folds).unwrap();
    assert_eq!(core.final_values(), Err(RouterError::Unfinished));
}

// keep: (e) the cycle core refuses wrong points, tables, group columns and widths
#[test]
fn malformed_cycle_cores() {
    let synthetic_source = synthetic(3, 2, 1405);
    let synthetic_shapes = synthetic_router_shapes().unwrap();
    let synthetic_group = || {
        optional_group(
            &synthetic_source,
            RoutersCycleCore::columns(&synthetic_shapes),
        )
    };
    let mut uneven = vec![vec![ZERO; 8]; 5];
    uneven[0].truncate(4);

    let tiny = [tiny_shape(WordSource::Trace(0), 6)];
    let tiny_group = |cycles: usize, columns: Vec<usize>| {
        optional_group(&tiny_trace(&vec![0; cycles], |_| true), columns)
    };

    let two_columns = |width: usize| {
        let trace = TableTrace::new(2).with_column(0, |_| Some(0));
        Arc::new(trace.with_column(width, |_| Some(0)))
    };
    let factors = vec![factor(1, [6]), factor(1, [7]), factor(0, [])];
    let ordered = vec![shape(one_word(8, WordSource::Zero, factors)); 2];
    assert_eq!(RoutersCycleCore::columns(&ordered), [1, 1, 0]);
    let wide = [shape(one_word(
        14,
        WordSource::Zero,
        vec![factor(1, 6..14)],
    ))];

    let cases = [
        (
            synthetic_group(),
            &synthetic_shapes[..],
            [3, 17],
            uneven,
            table_length("router source", 8, 4),
        ),
        (
            synthetic_group(),
            &synthetic_shapes[..],
            [4, 17],
            vec![vec![ZERO; 8]; 5],
            point_length(3, 4),
        ),
        (
            synthetic_group(),
            &synthetic_shapes[..],
            [3, 16],
            vec![vec![ZERO; 8]; 5],
            point_length(17, 16),
        ),
        (
            tiny_group(2, vec![]),
            &[][..],
            [1, 0],
            vec![],
            RouterError::EmptyShapes,
        ),
        (
            tiny_group(2, vec![0]),
            &tiny[..],
            [1, 6],
            vec![],
            table_length("router source tables", 1, 0),
        ),
        (
            tiny_group(1, vec![0]),
            &tiny[..],
            [0, 6],
            vec![vec![ZERO]],
            RouterError::Round(RoundError::EmptyPoint),
        ),
        (
            optional_group(&two_columns(7), vec![1]),
            &wide[..],
            [1, 14],
            vec![vec![ZERO; 2]],
            RouterError::GroupWidth {
                column: 1,
                expected: 8,
                actual: 7,
            },
        ),
        (
            optional_group(&two_columns(1), vec![0, 1, 1]),
            &ordered[..],
            [1, 8],
            vec![vec![ZERO; 2]; 2],
            RouterError::GroupColumns {
                expected: vec![1, 1, 0],
                actual: vec![0, 1, 1],
            },
        ),
        (
            optional_group(&two_columns(1), vec![1, 1, 0]),
            &ordered[..],
            [1, 8],
            vec![vec![ZERO; 4]; 2],
            table_length("router source", 2, 4),
        ),
    ];
    for (group, shapes, [log_t, slots], tables, expected) in cases {
        let zeros = [ZERO; 17];
        let core = RoutersCycleCore::new(group, shapes, &zeros[..log_t], &zeros[..slots], tables);
        assert_eq!(core.err(), Some(expected));
    }

    let core = RoutersCycleCore::new(
        synthetic_group(),
        &synthetic_shapes,
        &[ZERO; 3],
        &[ZERO; 17],
        vec![vec![ZERO; 8]; 5],
    )
    .unwrap();
    assert_eq!(
        core.members()[0].final_values(),
        Err(RouterError::Unfinished)
    );
    assert_eq!(
        core.with_additive(1, vec![false; 4]).err(),
        Some(table_length("router additive selector", 8, 4))
    );
}

// keep: (e) an unrepresentable slot count and a partial weighted selection are refused
#[test]
fn unrepresentable_shape_and_unweighted_plan() {
    let variables = usize::BITS as usize - 5;
    assert_eq!(
        RouterShape::new(one_word(variables, WordSource::Zero, vec![factor(0, [])])),
        Err(RouterError::Dimension { variables })
    );
    let shapes = synthetic_router_shapes().unwrap();
    let subset = zero_claims(&all_slots(4));
    let miss = WeightedMiss::Subset {
        selected: 4,
        shapes: 5,
    };
    assert_eq!(
        RouterRoundPlan::new(&shapes, &[ZERO; 17], &subset).err(),
        Some(RouterError::Unweighted { miss })
    );
}

const R_CYCLE: [F128; 2] = [F128::from_raw(181), F128::from_raw(193)];
const CHALLENGES: [F128; 2] = [F128::from_raw(211), F128::from_raw(227)];

/// Two identical one-factor shapes over four cycles: a general group with two
/// rounds, its runs at [`CHALLENGES`] and its inputs with distinct coefficients.
fn two_member_group(
    r_cycle: [F128; 2],
) -> (RoutersCycleCore, Vec<Run>, Vec<GroupMemberInput<F128>>) {
    let source = tiny_trace(&[1, 0, 1, 1], |_| true);
    let shapes = vec![tiny_shape(WordSource::Trace(0), 6); 2];
    let instance = Instance::new(&source, &shapes, &r_cycle, &[ZERO; 6]);
    let runs = instance.runs(&CHALLENGES);
    let inputs = inputs(&all_slots(2), &runs);
    (instance.core().0, runs, inputs)
}

// keep: (e) a group refuses empty, out-of-range and duplicate selections, and a second configuration
#[test]
fn group_configuration() {
    let (mut core, _, inputs) = two_member_group(R_CYCLE);
    for (slots, expected) in [
        (&[][..], RouterError::EmptyGroup),
        (&[0, 2][..], RouterError::GroupSlot { slot: 2, slots: 2 }),
        (&[1, 1][..], RouterError::DuplicateGroupSlot { slot: 1 }),
    ] {
        let members: Vec<_> = slots
            .iter()
            .map(|&slot| GroupMemberInput {
                slot,
                coefficient: ONE,
                input_claim: inputs[0].input_claim,
            })
            .collect();
        assert_eq!(router_cause(core.configure(&members)), expected);
    }
    assert_eq!(
        core.configured_recipe(),
        Err(RouterError::GroupNotConfigured)
    );
    core.configure(&inputs).unwrap();
    assert_eq!(core.configured_recipe(), Ok(RouterCycleRecipe::General));
    assert_eq!(
        router_cause(core.configure(&inputs)),
        RouterError::GroupAlreadyConfigured
    );
}

// keep: (e) the owner refuses rounds and finishes out of sequence without losing its state
#[test]
fn group_owner_sequence() {
    let (mut core, runs, inputs) = two_member_group(R_CYCLE);
    let transition = |round| RouterError::GroupTransition { round };
    let wrong_round = |result: Result<_, SumcheckError<F128>>, rounds: (usize, usize)| {
        let Err(SumcheckError::WrongNumberOfRounds { expected, got }) = result else {
            panic!("the owner accepted a round out of order")
        };
        assert_eq!((expected, got), rounds);
    };
    let [first_bind, last_bind] = CHALLENGES;
    let claim = weighted_claim(&inputs);
    assert_eq!(
        router_cause(core.prove_round(None, 0, claim)),
        RouterError::GroupNotConfigured
    );
    core.configure(&inputs).unwrap();
    assert_eq!(
        router_cause(core.final_native_claim(0)),
        RouterError::Unfinished
    );
    assert_eq!(
        router_cause(core.finish_rounds(last_bind)),
        RouterError::GroupFinalTransition
    );
    assert_eq!(
        router_cause(core.prove_round(Some(first_bind), 0, claim)),
        transition(0)
    );
    wrong_round(core.prove_round(None, 1, claim), (0, 1));
    let message = core.prove_round(None, 0, claim).unwrap();
    assert_eq!(
        trimmed(message.coefficients()),
        weighted_message(&all_slots(2), &runs, 0)
    );
    wrong_round(core.prove_round(None, 0, claim), (1, 0));
    let claim = message.evaluate(first_bind);
    assert_eq!(
        router_cause(core.prove_round(None, 1, claim)),
        transition(1)
    );
    let message = core.prove_round(Some(first_bind), 1, claim).unwrap();
    assert_eq!(
        trimmed(message.coefficients()),
        weighted_message(&all_slots(2), &runs, 1)
    );
    let claim = message.evaluate(last_bind);
    wrong_round(core.prove_round(Some(last_bind), 2, claim), (2, 2));
    core.finish_rounds(last_bind).unwrap();
    assert_eq!(
        router_cause(core.finish_rounds(last_bind)),
        RouterError::GroupFinalTransition
    );
    for (slot, run) in runs.iter().enumerate() {
        assert_eq!(core.final_native_claim(slot).unwrap(), run.value);
    }
    assert_eq!(
        router_cause(core.final_native_claim(2)),
        RouterError::GroupSlot { slot: 2, slots: 2 }
    );
}

// keep: (e) a failed round check leaves the owner refusing every later round
#[test]
fn group_owner_after_a_failed_round() {
    // A zero first coordinate makes the Gruen endpoint singular, so a wrong
    // input claim fails the round check after the pass ran.
    let (mut core, _, mut inputs) = two_member_group([ZERO, R_CYCLE[1]]);
    inputs[0].input_claim += ONE;
    let claim = weighted_claim(&inputs);
    core.configure(&inputs).unwrap();
    assert!(matches!(
        core.prove_round(None, 0, claim),
        Err(SumcheckError::RoundCheckFailed { round: 0, .. })
    ));
    assert_eq!(
        router_cause(core.prove_round(None, 0, claim)),
        RouterError::GroupTransition { round: 0 }
    );
}

// keep: (e) a descriptor checks its own round counter and finishes only with the published challenge
#[test]
fn descriptor_sequence() {
    let (mut core, runs, inputs) = two_member_group(R_CYCLE);
    let mut members = core.members();
    assert_eq!(
        router_cause(members[0].prove_round(None, 0, inputs[0].input_claim)),
        RouterError::GroupExecutionRequired
    );
    assert_eq!(
        router_cause(members[0].finish_rounds(CHALLENGES[1])),
        RouterError::GroupExecutionRequired
    );
    core.configure(&inputs).unwrap();
    let mut claim = weighted_claim(&inputs);
    for (round, challenge) in CHALLENGES.into_iter().enumerate() {
        let bind = round.checked_sub(1).map(|previous| CHALLENGES[previous]);
        let message = core.prove_round(bind, round, claim).unwrap();
        claim = message.evaluate(challenge);
        for (wrong_bind, wrong_round) in [(bind.xor(Some(challenge)), round), (bind, round + 1)] {
            assert_eq!(
                router_cause(members[0].accept_group_round(wrong_bind, wrong_round)),
                RouterError::GroupTransition { round: wrong_round }
            );
        }
        for member in &mut members {
            member.accept_group_round(bind, round).unwrap();
        }
        assert_eq!(
            router_cause(members[0].accept_group_round(bind, round)),
            RouterError::GroupTransition { round }
        );
    }
    let [other, last] = CHALLENGES;
    let final_transition = RouterError::GroupFinalTransition;
    assert_eq!(
        router_cause(members[0].accept_group_finish(last)),
        final_transition
    );
    assert_eq!(members[0].final_values(), Err(RouterError::Unfinished));
    core.finish_rounds(last).unwrap();
    assert_eq!(members[0].final_values(), Err(RouterError::Unfinished));
    assert_eq!(
        router_cause(members[0].accept_group_finish(other)),
        final_transition
    );
    members[0].accept_group_finish(last).unwrap();
    assert_eq!(
        router_cause(members[0].accept_group_finish(last)),
        final_transition
    );
    assert_eq!(
        router_cause(members[0].accept_group_round(Some(last), 2)),
        RouterError::GroupTransition { round: 2 }
    );
    assert_eq!(members[1].final_values(), Err(RouterError::Unfinished));
    members[1].accept_group_finish(last).unwrap();
    for (member, run) in members.iter().zip(&runs) {
        assert_eq!(member.final_values().unwrap().0, run.leaf_values[1]);
    }
}
