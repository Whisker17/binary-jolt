use std::borrow::Borrow;
use std::sync::Arc;

use binary_jolt_kernels::packed::scatter::ScatterPlan;
use binary_jolt_kernels::router::claims::claims_pass;
use binary_jolt_kernels::router::cycle::{RouterCycleMember, RouterCycleRecipe, RoutersCycleCore};
use binary_jolt_kernels::router::fold::{fold_pass, FoldLayout};
use binary_jolt_kernels::router::lift::{source_lift_deferred, RetainedWordLifts};
use binary_jolt_kernels::router::shape::{
    synthetic_router_shapes, RouteEntry, RouterError, RouterShape, RouterShapeRequest,
    SelectorFactor, WordSource,
};
use binary_jolt_kernels::source::{CycleSource, ValidatedTrace};
use binary_jolt_kernels::synth::{SynthProfile, SyntheticTrace};
use jolt_field::{Field, F128};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{GroupMemberInput, GroupedRounds, ProveRounds, SequentialRounds};
use rand_chacha::ChaCha20Rng;

use super::definition::{row_weights, Definition};
use crate::support::proof::{trimmed, Batch};
use crate::support::relation::Run;
use crate::support::trace::{optional_group, TableTrace};
use crate::support::{equalities, point, weighted_bits, ONE, ZERO};

pub(super) fn shape(request: RouterShapeRequest) -> RouterShape {
    RouterShape::new(request).unwrap()
}

/// The request that rebuilds `base`, to edit into a variant.
pub(super) fn request(base: &RouterShape) -> RouterShapeRequest {
    RouterShapeRequest {
        slots: base.slots(),
        sources: base.sources().to_vec(),
        factors: base.factors().to_vec(),
        word_slots: base.word_slots().to_vec(),
        log_outputs: base.log_outputs(),
        route: base.route().to_vec(),
    }
}

/// The five synthetic shapes, each with 48 random routes.
pub(super) fn routed_shapes(rng: &mut ChaCha20Rng) -> Vec<RouterShape> {
    let shapes = synthetic_router_shapes().unwrap();
    let mut route = |base: &RouterShape| {
        let value = F128::random(rng).to_raw();
        RouteEntry {
            column: value as usize & ((1 << base.log_outputs()) - 1),
            source: (value >> 32) as usize & (64 * base.sources().len() - 1),
            selector: (value >> 64) as usize & (base.selectors() - 1),
        }
    };
    shapes
        .iter()
        .map(|base| {
            shape(RouterShapeRequest {
                route: (0..48).map(|_| route(base)).collect(),
                ..request(base)
            })
        })
        .collect()
}

/// One source word, the zero-width digit column 0 and one route, from bit 0 to output 0.
pub(super) fn tiny_shape(source: WordSource, slots: usize) -> RouterShape {
    shape(RouterShapeRequest {
        slots,
        sources: vec![source],
        factors: vec![SelectorFactor {
            column: 0,
            slots: vec![],
        }],
        word_slots: vec![],
        log_outputs: 0,
        route: vec![RouteEntry {
            column: 0,
            source: 0,
            selector: 0,
        }],
    })
}

/// Trace word 0 and digit column 0, whose digit is present where `present` holds.
pub(super) fn tiny_trace(words: &[u64], present: impl Fn(usize) -> bool) -> Arc<TableTrace> {
    let trace = TableTrace::new(words.len())
        .with_word(|cycle| words[cycle])
        .with_column(0, |cycle| present(cycle).then_some(0));
    Arc::new(trace)
}

pub(super) fn synthetic(log_t: usize, rows: usize, seed: u64) -> Arc<SyntheticTrace> {
    Arc::new(SyntheticTrace::new(SynthProfile::AllRows, log_t, rows, seed).unwrap())
}

/// A random point whose first coordinates are `prefix`, as far as they fit.
pub(super) fn cycle_point(log_t: usize, prefix: &[F128], rng: &mut ChaCha20Rng) -> Vec<F128> {
    let mut point = point(log_t, rng);
    for (value, &fixed) in point.iter_mut().zip(prefix) {
        *value = fixed;
    }
    point
}

/// Every slot with a distinct nonzero coefficient, in shape order.
pub(super) fn all_slots(shapes: usize) -> Vec<(usize, F128)> {
    (0..shapes)
        .map(|slot| (slot, F128::from_raw(slot as u128 + 29)))
        .collect()
}

/// Shapes over a validated source at fixed points, with their defining sums.
pub(super) struct Instance<S: CycleSource> {
    pub(super) trace: Arc<ValidatedTrace<S>>,
    pub(super) shapes: Vec<RouterShape>,
    pub(super) r_cycle: Vec<F128>,
    pub(super) x: Vec<F128>,
    pub(super) definition: Definition,
    plan: ScatterPlan<S>,
}

impl<S: CycleSource> Instance<S> {
    pub(super) fn new(
        source: &Arc<S>,
        shapes: &[RouterShape],
        r_cycle: &[F128],
        x: &[F128],
    ) -> Self {
        let trace = Arc::new(ValidatedTrace::new(Arc::clone(source)).unwrap());
        Self {
            plan: ScatterPlan::new(Arc::clone(&trace)).unwrap(),
            trace,
            shapes: shapes.to_vec(),
            r_cycle: r_cycle.to_vec(),
            x: x.to_vec(),
            definition: Definition::new(source.as_ref(), shapes, r_cycle, x),
        }
    }

    pub(super) fn runs(&self, challenges: &[F128]) -> Vec<Run> {
        let members = self.definition.cycle.iter();
        members.map(|member| member.run(challenges)).collect()
    }

    /// Runs the fold pass and returns its folds, checked against the definition.
    pub(super) fn check_fold(&self) -> Vec<Vec<F128>> {
        let (trace, shapes) = (&self.trace, &self.shapes);
        let layout = FoldLayout::new(trace, shapes, &vec![vec![]; shapes.len()]).unwrap();
        let output = fold_pass(trace, shapes, &self.r_cycle, &self.plan, &layout, &[]).unwrap();
        assert_eq!(output.folds, self.definition.folds);
        assert_eq!(
            output.ra_fold,
            row_weights(trace.source().as_ref(), &self.r_cycle)
        );
        output.folds
    }

    /// Lifts the sources into a cycle core, with both lifts checked.
    pub(super) fn core(&self) -> (RoutersCycleCore, RetainedWordLifts) {
        let source = self.trace.source();
        let (deferred, lifts) =
            source_lift_deferred(&self.trace, &self.shapes, &self.x, |_| true).unwrap();
        let tables = deferred.materialize_tables();
        let members = self.definition.cycle.iter();
        assert!(members.map(|member| &member.leaves[1]).eq(&tables));
        let bit_weights = equalities(&self.x[..6]);
        for (&word, table) in lifts.word_indices().iter().zip(lifts.tables()) {
            let expected: Vec<_> = (0..source.cycles())
                .map(|cycle| weighted_bits(&bit_weights, source.trace_word(word, cycle)))
                .collect();
            assert_eq!(*table, expected, "word {word}");
        }
        let core = RoutersCycleCore::new(
            optional_group(source, RoutersCycleCore::columns(&self.shapes)),
            &self.shapes,
            &self.r_cycle,
            &self.x,
            tables,
        );
        (core.unwrap(), lifts)
    }

    /// Proves the `(slot, coefficient)` selection as one owned group, which must
    /// take `recipe`, then extracts the claims at the batch's cycle point.
    pub(super) fn check_batch(&self, selection: &[(usize, F128)], recipe: RouterCycleRecipe) {
        let (mut core, lifts) = self.core();
        let mut members = select(&core, selection);
        for (member, &(slot, _)) in members.iter().zip(selection) {
            let group = member.round_group().unwrap();
            assert!(group.key == *core.key() && group.slot == slot);
        }
        assert_eq!(
            core.configured_recipe(),
            Err(RouterError::GroupNotConfigured)
        );
        let relations = selection
            .iter()
            .map(|&(slot, coefficient)| (&self.definition.cycle[slot], coefficient));
        let mut handles: Vec<_> = members
            .iter_mut()
            .map(|member| member as &mut dyn ProveRounds<F128>)
            .collect();
        let proved = Batch::new(relations.collect()).check_with(
            &mut handles,
            &mut [&mut core],
            &mut SequentialRounds,
        );
        assert_eq!(core.configured_recipe(), Ok(recipe));
        for (member, &(slot, _)) in members.iter().zip(selection) {
            let leaves = self.definition.cycle[slot].leaf_values(&proved.challenges);
            let expected = (leaves[1], leaves[2..].to_vec());
            assert_eq!(member.final_values().unwrap(), expected);
        }
        let words: Vec<_> = lifts.word_indices().iter().rev().copied().collect();
        self.check_claims(&lifts, &words, &proved.challenges);
    }

    /// Checks the batch in shape order and, with several shapes, in reverse
    /// order with shape 0 at coefficient zero.
    pub(super) fn check_orders(&self, recipe: RouterCycleRecipe) {
        let mut selection = all_slots(self.shapes.len());
        self.check_batch(&selection, recipe);
        if selection.len() > 1 {
            selection[0].1 = ZERO;
            selection.reverse();
            self.check_batch(&selection, recipe);
        }
    }

    /// Checks the claims pass over `words` at `r_prime`.
    pub(super) fn check_claims(
        &self,
        lifts: &RetainedWordLifts,
        words: &[usize],
        r_prime: &[F128],
    ) {
        let source = self.trace.source();
        let bit_weights = equalities(&self.x[..6]);
        let sum = |weights: &[F128], word: &dyn Fn(usize) -> u64| -> F128 {
            let terms = weights.iter().enumerate();
            terms
                .map(|(index, &weight)| weight * weighted_bits(&bit_weights, word(index)))
                .sum()
        };
        let cycle_weights = equalities(r_prime);
        let rows = row_weights(source.as_ref(), r_prime);
        let trace_words: Vec<_> = words
            .iter()
            .map(|&word| sum(&cycle_weights, &|cycle| source.trace_word(word, cycle)))
            .collect();
        let bytecode_words: Vec<_> = (0..source.bytecode_words())
            .map(|word| sum(&rows, &|row| source.bytecode_word(word, row)))
            .collect();
        let output = claims_pass(&self.trace, lifts, words, &self.plan, r_prime).unwrap();
        assert_eq!(output.trace_words, trace_words);
        assert_eq!(output.bytecode_words, bytecode_words);
        assert_eq!(output.row_weights, rows);
    }
}

/// The descriptors of the selected slots, in selection order; the rest are dropped.
pub(super) fn select(
    core: &RoutersCycleCore,
    selection: &[(usize, F128)],
) -> Vec<RouterCycleMember> {
    let mut members: Vec<_> = core.members().into_iter().map(Some).collect();
    let slots = selection.iter().map(|&(slot, _)| slot);
    slots.map(|slot| members[slot].take().unwrap()).collect()
}

/// The group inputs of `selection` with the claims of `runs[slot]`.
pub(super) fn inputs(
    selection: &[(usize, F128)],
    runs: &[impl Borrow<Run>],
) -> Vec<GroupMemberInput<F128>> {
    selection
        .iter()
        .map(|&(slot, coefficient)| GroupMemberInput {
            slot,
            coefficient,
            input_claim: runs[slot].borrow().claim,
        })
        .collect()
}

/// The group inputs of `selection` with every claim zero.
pub(super) fn zero_claims(selection: &[(usize, F128)]) -> Vec<GroupMemberInput<F128>> {
    selection
        .iter()
        .map(|&(slot, coefficient)| GroupMemberInput {
            slot,
            coefficient,
            input_claim: ZERO,
        })
        .collect()
}

pub(super) fn weighted_claim(inputs: &[GroupMemberInput<F128>]) -> F128 {
    let terms = inputs.iter();
    terms
        .map(|input| input.coefficient * input.input_claim)
        .sum()
}

/// The coefficient-weighted message of one round, without trailing zeros.
pub(super) fn weighted_message(
    selection: &[(usize, F128)],
    runs: &[impl Borrow<Run>],
    round: usize,
) -> Vec<F128> {
    let mut sum = Vec::new();
    for &(slot, coefficient) in selection {
        let terms = runs[slot].borrow().messages[round].coefficients();
        sum.resize(sum.len().max(terms.len()), ZERO);
        for (total, &term) in sum.iter_mut().zip(terms) {
            *total += coefficient * term;
        }
    }
    trimmed(&sum)
}

/// Drives an owned group at fixed challenges in the batch engine's order: the
/// owner computes each round, and the finish, before its descriptors acknowledge it.
pub(super) fn drive_group(
    core: &mut RoutersCycleCore,
    members: &mut [RouterCycleMember],
    inputs: &[GroupMemberInput<F128>],
    challenges: &[F128],
) -> Vec<UnivariatePoly<F128>> {
    core.configure(inputs).unwrap();
    let mut claim = weighted_claim(inputs);
    let mut messages = Vec::with_capacity(challenges.len());
    for (round, &challenge) in challenges.iter().enumerate() {
        let bind = round.checked_sub(1).map(|previous| challenges[previous]);
        let message = core.prove_round(bind, round, claim).unwrap();
        assert_eq!(message.evaluate(ZERO) + message.evaluate(ONE), claim);
        for member in members.iter_mut() {
            member.accept_group_round(bind, round).unwrap();
        }
        claim = message.evaluate(challenge);
        messages.push(message);
    }
    let last = challenges[challenges.len() - 1];
    core.finish_rounds(last).unwrap();
    for member in members {
        member.accept_group_finish(last).unwrap();
    }
    messages
}

/// Drives `selection` at the challenges of `runs`, one run per shape, and checks
/// every message, terminal value and native claim.
pub(super) fn check_group(
    core: &mut RoutersCycleCore,
    selection: &[(usize, F128)],
    runs: &[impl Borrow<Run>],
) {
    let mut members = select(core, selection);
    let challenges = &runs[0].borrow().challenges;
    let messages = drive_group(core, &mut members, &inputs(selection, runs), challenges);
    for (round, message) in messages.iter().enumerate() {
        assert_eq!(
            trimmed(message.coefficients()),
            weighted_message(selection, runs, round),
            "round {round}"
        );
    }
    for (member, &(slot, _)) in members.iter().zip(selection) {
        let run = runs[slot].borrow();
        let expected = (run.leaf_values[1], run.leaf_values[2..].to_vec());
        assert_eq!(member.final_values().unwrap(), expected, "slot {slot}");
        assert_eq!(core.final_native_claim(slot).unwrap(), run.value);
    }
}
