#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "fixed signed DIV geometry and recorded challenge positions"
)]

use super::*;
use crate::bitz::bigint::BigintHeader;
use crate::bitz::bridge::claims::SourceId;
use crate::bitz::exponent::claims::{BitClaim, ClaimKind, TensorTerm};
use crate::bitz::leaves;
use crate::bitz::prepared::PreparedInteger;
use crate::bitz::sparse::{EndpointValues, SparsePrologue};
use crate::grinding::{PhaseTable, VectorProver};
use crate::key::FamilyEntry;
use crate::stages::router::cycles::ports::tests::router;
use crate::statement::FamilyDescriptor;
use crate::transcript::{recorded_fixture, RecordedTranscript};
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::{Addon, Configuration, Layout};
use jolt_transcript::{Transcript, TranscriptEvent};
use std::sync::Arc;

const CAP: u64 = 1 << 22;

fn div(live: u64) -> BigintHeader {
    BigintHeader {
        counts: Default::default(),
        integer_counts: MOpcode::ALL.map(|op| if op == MOpcode::DIV { live } else { 0 }),
    }
}

fn cold(live: u64) -> (FamilyDescriptor, PreparedInteger) {
    let config = Configuration::ALL_ON.with(Addon::Xbigint);
    let layout = Layout::new_with_configuration(20, 20, 0, config).unwrap();
    let families = FamilyDescriptor::new(&layout, 25, &FamilyEntry::of(config), &[0; 8])
        .unwrap()
        .with_joint_m_fixture(&div(CAP), &div(live))
        .unwrap();
    let prepared = PreparedInteger::for_bigint_records(&families).unwrap();
    (families, prepared)
}

fn run(
    families: &FamilyDescriptor,
    prepared: &PreparedInteger,
) -> (RecordedTranscript, Vec<SourceGather>, RecordReduction) {
    let placement = families.integer_placement().unwrap();
    let arithmetic = prepared.arithmetic().unwrap();
    let layout = &arithmetic.layout;
    let mut tape = recorded_fixture(b"DIV rebind");
    let point = |len: usize| {
        (0..len)
            .map(|i| F128::from_raw(i as u128 + 7))
            .collect::<Vec<_>>()
    };
    let levels = &arithmetic.plan.schedule.levels;
    let rows = levels.first().unwrap().r() as usize;
    let claim = BitClaim {
        kind: ClaimKind::LeftLeaf,
        level: 0,
        terms: vec![TensorTerm {
            table: 0,
            rows: point(1 << rows),
            columns: point(layout.log_bits() - rows),
        }],
        value: F128::default(),
    };
    let compiled = leaves::compile(layout, levels, &[claim]).unwrap();
    let mut splits = point(compiled.split_count());
    let discrepancy = splits.iter().copied().sum::<F128>() + compiled.claims()[0].constant();
    splits[0] += discrepancy;
    let bound = compiled.bind(&splits, &mut tape).unwrap();
    let sparse = SparsePrologue::draw(
        layout,
        &arithmetic.sparse,
        bound.decoder_inputs(),
        &mut tape,
    )
    .unwrap();
    let comparison =
        EndpointValues::SignedComparison([3, 5, 7, 11, 13, 17, 19, 23].map(F128::from_raw));
    tape.append(&Fields128::new(comparison.values(), 8).unwrap());
    let endpoint = point(sparse.members()[0].degrees().len());
    let extra = sparse
        .register([endpoint.as_slice()].into_iter(), &[comparison])
        .unwrap();
    assert_eq!(
        extra
            .native
            .iter()
            .filter(|e| e.claim.source == SourceId::Rs2Value)
            .count(),
        3
    );
    let native = bound.normalize_endpoints(extra).unwrap().native;
    let phases = PhaseTable::for_phases([
        membership_phase(placement).unwrap(),
        pointer_phase(placement, prepared.record_draws() - 1).unwrap(),
    ])
    .unwrap();
    let mut vectors = VectorProver::for_statement(phases.planned_phases());
    let start = tape.draws().len();
    let registered =
        RegisteredCoverage::register(placement, &native, (&mut tape, &mut vectors)).unwrap();
    let after = tape.draws().len();
    assert_eq!(after - start, 22 + prepared.gather_draws());
    assert_eq!(prepared.gather_draws(), native.len() + 2);
    let gathers = registered.gathers();
    let rs2 = gathers
        .iter()
        .find(|g| g.source == SourceId::Rs2Value)
        .unwrap();
    let terms = placement.live().count_ones() as usize;
    assert_eq!(rs2.omega.term_count(), 4 * terms);

    let pushed = point(gathers.len());
    let count = F128::from_raw(37);
    let coverage =
        check_coverage(placement, &[count], (&router(None, count), None), &mut tape).unwrap();
    let mut reductions = registered
        .prepare(
            &pushed,
            coverage,
            &point(6),
            &point(25),
            (&mut tape, &mut vectors),
        )
        .unwrap();
    let _ = vectors.finish().unwrap();
    let reduction = reductions.pop().unwrap();
    let scalar = |index: usize| {
        let TranscriptEvent::Challenges(values) = &tape.events()[tape.draws()[index].event] else {
            unreachable!()
        };
        assert_eq!(values.len(), 1);
        values[0]
    };
    let draws = native
        .iter()
        .enumerate()
        .filter(|(_, e)| e.claim.source == SourceId::Rs2Value);
    assert_eq!(draws.clone().count(), 4);
    for (_, endpoint) in draws.clone() {
        assert_eq!(
            endpoint
                .claim
                .omega
                .translated_len(endpoint.opcode, placement)
                .unwrap(),
            terms
        );
    }
    assert_eq!(
        rs2.value,
        draws
            .map(|(i, e)| scalar(start + 22 + i) * e.claim.value)
            .sum::<F128>()
    );
    assert_eq!(gathers.len() + 1, prepared.record_draws());
    assert_eq!(reduction.coverage, scalar(after + gathers.len()));
    assert_eq!(
        reduction.input,
        pushed
            .iter()
            .copied()
            .enumerate()
            .map(|(i, value)| scalar(after + i) * value)
            .sum::<F128>()
            + reduction.coverage * count
    );
    (tape, registered.gathers, reduction)
}

// keep: (b) Reusing a DIV schedule changes the tile lists but preserves both challenge stages.
#[test]
fn div_registration_and_preparation_match_cold_in_both_orders() {
    for (first, next) in [(CAP - 1, CAP), (CAP, CAP - 1)] {
        let (mut families, mut prepared) = cold(first);
        let _ = run(&families, &prepared);
        let live = div(next);
        families.bind_bigint_counts(&live).unwrap();
        let arithmetic = Arc::make_mut(families.bigint_arithmetic.as_mut().unwrap());
        arithmetic
            .layout
            .bind_bigint_counts(&live.integer_counts, &live.counts)
            .unwrap();
        arithmetic.sparse.bind_counts(&live.integer_counts).unwrap();
        prepared.bind_bigint_counts(&live.integer_counts, &families);

        let (fresh, plan) = cold(next);
        assert_eq!(prepared.arithmetic(), plan.arithmetic());
        let (actual, gathers, reduction) = run(&families, &prepared);
        let (expected, cold_gathers, cold_reduction) = run(&fresh, &plan);
        assert_eq!(actual.events(), expected.events());
        assert_eq!(gathers, cold_gathers);
        assert_eq!(reduction.input, cold_reduction.input);
        assert_eq!(reduction.omega, cold_reduction.omega);
    }
}
