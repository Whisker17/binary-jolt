#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "the malformed-root fixture uses admitted small coordinates"
)]

use super::*;
use crate::bitz::placement::write;
use crate::bitz::witness::grouped;
use crate::integer::IntegerRecords;
use crate::stages::hosted::prove_standalone;
use binary_jolt_arith::integer::placement::RecordPlacement;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::{Addon, Configuration, Layout};
use binary_jolt_verifier::bitz::bridge::coverage::{
    check_coverage, membership_phase, pointer_phase, RegisteredCoverage,
};
use binary_jolt_verifier::grinding::{PhaseTable, VectorProver};
use binary_jolt_verifier::points::equality_table;
use binary_jolt_verifier::stages::hosted::{verify_standalone, HostSchedule, HostedMember};
use binary_jolt_verifier::transcript::recorded_fixture;
use jolt_field::{One, Zero, F128};

fn committed(
    records: &IntegerRecords,
    placement: &RecordPlacement,
) -> (RecordReduction, Vec<BitsRow>) {
    let r_bit = vec![F128::from_raw(21); 6];
    let r_3 = (31..31 + u128::from(placement.log_t()))
        .map(F128::from_raw)
        .collect::<Vec<_>>();
    let cycles = equality_table(&r_3).unwrap();
    let mut base = recorded_fixture(b"g2-malformed-root");
    let plan = PhaseTable::for_phases(membership_phase(placement)).unwrap();
    let mut membership = VectorProver::for_statement(plan.planned_phases());
    let registered =
        RegisteredCoverage::register(placement, &[], (&mut base, &mut membership)).unwrap();
    let cov = records
        .cycles(MOpcode::MUL)
        .iter()
        .map(|&c| cycles[c as usize])
        .sum::<F128>();
    let log_records = placement.log_records().unwrap();
    let pushed = registered
        .gathers()
        .iter()
        .map(|g| {
            records
                .cycles(MOpcode::MUL)
                .iter()
                .enumerate()
                .map(|(i, &c)| {
                    let record = (0..log_records)
                        .map(|b| {
                            if i >> b & 1 == 1 {
                                F128::one()
                            } else {
                                F128::zero()
                            }
                        })
                        .collect::<Vec<_>>();
                    g.omega.evaluate(&record, &r_bit).unwrap() * cycles[c as usize]
                })
                .sum()
        })
        .collect::<Vec<_>>();
    let bound = check_coverage(
        placement,
        &[cov],
        (&super::advice_values(cov), None),
        &mut base,
    )
    .unwrap();
    let mut reductions = registered
        .prepare(
            &pushed,
            bound,
            &r_bit,
            &r_3,
            (
                &mut base,
                &mut VectorProver::for_statement(
                    PhaseTable::for_phases(pointer_phase(placement, registered.gathers().len()))
                        .unwrap()
                        .planned_phases(),
                ),
            ),
        )
        .unwrap();

    let mut honest = vec![[0; 4]; 1usize << placement.geometry().log_rows()];
    write(
        &mut honest,
        placement,
        &grouped(records, placement.pointer().unwrap()).unwrap(),
    )
    .unwrap();
    (reductions.pop().unwrap(), honest)
}

// keep: (a) the compact M certificate proves three direct digits, two mirrors and padding.
#[test]
fn compact_m_pointer_omits_the_one_bit_mirror() {
    use crate::bitz::bridge::certificate::CertificateTables;

    let records = IntegerRecords::new(
        &(1..32)
            .map(|cycle| (cycle, MOpcode::MUL, 7))
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let layout =
        Layout::new_with_configuration(22, 28, 0, Configuration::RV64I.with(Addon::M)).unwrap();
    let (_, placement) =
        RecordPlacement::with_native_layout(&layout, 5, &records.counts().map(|n| n as u64), &[])
            .unwrap();
    let widths = placement.pointer().unwrap().widths();
    assert_eq!(widths, &[2, 2, 1]);
    let (reduction, rows) = committed(&records, &placement);
    let tables = CertificateTables::new(&reduction, &rows).unwrap();
    assert_eq!(tables.tables.len(), 6 + 1); // Six reads and the record weight.
    let member = member(&reduction, &rows).unwrap();
    let schedule = HostSchedule::standalone(&[member.degrees()])
        .unwrap()
        .into_schedule();
    let transcript = || recorded_fixture(b"compact-M");
    let (proof, outcomes) =
        prove_standalone(vec![member], schedule.clone(), &mut transcript()).unwrap();
    let outputs = &outcomes[0].output_claims;
    assert_eq!((2 * widths.len() + 1 - outputs.len()) * 16, 16);
    let check = reduction.member(outputs.clone()).unwrap();
    let endpoints = verify_standalone(
        "reduce.families",
        &[&check as &dyn HostedMember],
        &schedule,
        &proof.proof,
        &mut transcript(),
    )
    .unwrap();
    assert_eq!(endpoints[0].point, outcomes[0].point);
}

/// Changes committed cells before proving, while keeping the native pushed
/// weights and every other input honest. Endpoint-only mutations are covered
/// by the native verifier tests; this test exercises the nonlinear certificate.
#[test]
fn malformed_committed_indicators_cannot_prove_the_record_relation() {
    let records = IntegerRecords::new(&[
        (1, MOpcode::MUL, 7),
        (3, MOpcode::MUL, 9),
        (5, MOpcode::MUL, 11),
    ])
    .unwrap();
    let layout =
        Layout::new_with_configuration(4, 5, 0, Configuration::RV64I.with(Addon::M)).unwrap();
    let placement =
        RecordPlacement::new(&layout, 6, &records.counts().map(|n| n as u64), &[]).unwrap();
    let (reduction, honest) = committed(&records, &placement);
    let (_, rect) = placement.record_rects().unwrap();
    for (record, digit) in [(0, 2), (2, 1)] {
        let mut malformed = honest.clone();
        let (column, row) = placement
            .pointer()
            .unwrap()
            .packed_cell(&rect, record, 0, digit)
            .unwrap()
            .unwrap();
        malformed[row as usize][column / 64] ^= 1 << (column % 64);
        let mut prover = recorded_fixture(b"g2-malformed-rounds");
        let mut verifier = recorded_fixture(b"g2-malformed-rounds");
        let member = member(&reduction, &malformed).unwrap();
        let schedule = HostSchedule::standalone(&[member.degrees()])
            .unwrap()
            .into_schedule();
        if let Ok((proof, outcomes)) = prove_standalone(vec![member], schedule.clone(), &mut prover)
        {
            let check = reduction.member(outcomes[0].output_claims.clone()).unwrap();
            assert!(verify_standalone(
                "reduce.families",
                &[&check as &dyn HostedMember],
                &schedule,
                &proof.proof,
                &mut verifier
            )
            .is_err());
        }
    }
}
