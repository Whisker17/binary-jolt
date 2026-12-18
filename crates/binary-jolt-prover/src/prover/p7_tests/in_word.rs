use super::super::execution::bridged::prove_integer_checked;
use super::super::CpuBackend;
use super::{
    advice_population, rejects_committed_edit, root_bit, set, Prepared, WitnessAdmission, MUL, MULW,
};
use crate::backend::BinaryJoltBackend;
use binary_jolt_arith::integer::{MOpcode, UpperCells};
use binary_jolt_arith::BitsRow;
use binary_jolt_verifier::bitz::bridge::weights::{Omega, OmegaTensor};
use binary_jolt_verifier::bitz::front::advice_claims;
use binary_jolt_verifier::bitz::leaves::{AdviceEndpoint, AdviceKind, NormalizedLeaves};
use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::transcript::BinaryJoltTranscript;
use binary_jolt_verifier::verifier::{verify, ByteAdmission, Single, VerifyRequest};
use binary_jolt_verifier::whir::WhirBits;
use jolt_field::{Zero, F128};
use std::sync::Arc;

fn prove_rows(
    prepared: &Prepared<WhirBits>,
    admission: &WitnessAdmission,
    rows: &Arc<[BitsRow]>,
) -> Vec<u8> {
    let (family, _) = admission.family().unwrap();
    let checked = admission
        .checked(
            &prepared.preprocessing,
            &prepared.statement,
            &prepared.witness,
        )
        .unwrap();
    let params = prepared.preprocessing.registered_parameters().unwrap();
    prove_integer_checked::<_, BinaryJoltTranscript, _>(
        &prepared.preprocessing,
        checked,
        &prepared.witness,
        admission.trace(&prepared.witness).unwrap(),
        Some((family, Some(rows))),
        &BinaryJoltBackend::optimized(),
        &CpuBackend,
        &params,
        |_| {},
    )
    .unwrap()
    .0
}

// keep: (b) Unused MULW cells can change in the commitment while all live bits remain bound.
#[test]
fn narrow_odd_cells_do_not_change_advice() {
    for mode in [ProgramMode::Public, ProgramMode::Committed] {
        let prepared = advice_population(&[MUL, MUL, MULW, MUL], mode);
        let (checked, admission) = WitnessAdmission::new(
            &prepared.preprocessing,
            &prepared.statement,
            &prepared.witness,
        )
        .unwrap();
        let placement = checked.families().integer_placement().unwrap();
        let layout = placement.advice().unwrap();
        assert_eq!(layout.upper_cells(), Some(UpperCells::InWord));
        let tile = placement.tiles_for(MOpcode::MULW).next().unwrap();
        assert_eq!((tile.global_start, tile.log_size), (3, 0));
        assert_eq!(layout.upper_rank(3), None);
        assert_eq!(layout.word_cell(40), 17);
        let (advice, _) = placement.record_rects().unwrap();
        let (_, rows) = admission.family().unwrap();
        let honest = rows.unwrap();
        let point = [2, 3, 5, 7, 11, 13].map(F128::from_raw);
        let leaves = NormalizedLeaves {
            advice: vec![AdviceEndpoint {
                kind: AdviceKind::M(MOpcode::MULW),
                omega: Omega::tensors(vec![OmegaTensor::word_window(0, vec![], &point).unwrap()])
                    .unwrap(),
                value: F128::zero(),
            }],
            ..Default::default()
        };
        let claims = advice_claims(placement, &leaves).unwrap();
        let read = |rows: &[BitsRow]| {
            (0..64)
                .map(|k| advice.cell(3, k).unwrap())
                .filter(|&cell| root_bit(rows, cell))
                .map(|(c, r)| claims[0].lifted_at_cell(c, r))
                .sum::<F128>()
        };
        let original = read(honest);
        for offsets in [vec![], vec![17], (0..32).map(|b| 2 * b + 1).collect()] {
            let mut edited = honest.to_vec();
            for &k in &offsets {
                let cell = advice.cell(3, k).unwrap();
                assert!(!root_bit(honest, cell));
                set(&mut edited, cell, true);
                assert!(root_bit(&edited, cell));
            }
            let changed: u32 = honest
                .iter()
                .flatten()
                .zip(edited.iter().flatten())
                .map(|(a, b)| (a ^ b).count_ones())
                .sum();
            assert_eq!(changed as usize, offsets.len());
            assert_eq!(read(&edited), original);
            let edited_rows: Arc<[BitsRow]> = edited.into();
            let proof = prove_rows(&prepared, &admission, &edited_rows);
            verify(VerifyRequest::bytes(
                prepared.preprocessing.verifier(),
                &prepared.statement,
                &proof,
                ByteAdmission::Integer,
                Single::default(),
            ))
            .unwrap();
        }
        for (case, rank, offset) in [("narrow even bit", 3, 0), ("wide odd bit", 0, 17)] {
            let cell = advice.cell(rank, offset).unwrap();
            rejects_committed_edit(&prepared, case, "reduce.cycles", |_, rows| {
                let flipped = !root_bit(rows, cell);
                set(rows, cell, flipped);
            });
        }
    }
}
