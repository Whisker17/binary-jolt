//! Whole-protocol rejection of independently changed proof and statement cells.
#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "invalid fixtures fail the enclosing test"
)]
use super::support;
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    commitment::transparent::{TransparentBits, TransparentError},
    error::BinaryJoltProverError,
    prover::{prove_with_transcript, wire_log, ProverPreprocessing},
};
use binary_jolt_verifier::{
    error::BinaryJoltVerifierError,
    format::PREFIX_BYTES,
    program::{MachineConfig, ProgramMode},
    proof::inspect,
    statement::CheckedInputs,
    transcript::BinaryJoltTranscript,
};
use std::sync::Arc;
#[path = "../../tests/support/tamper.rs"]
mod tamper_support;
use tamper_support::{batch_error, batch_rejection, copy, fixture, rejection};

#[test]
fn initial_ram_rejects_changed_missing_extra_reordered_and_zero_image_words() {
    let (statement, preprocessing, mut witness) = support::counting_loop_at(8);
    let original = witness.initial_ram().to_vec();
    let image = preprocessing.image();
    let image_word = original.iter().position(|word| *word == image[0]).unwrap();
    for case in 0..6 {
        let mut ram = original.clone();
        match case {
            0 => ram[image_word].1 ^= 1,
            1 => {
                let _ = ram.pop();
            }
            2 => ram.push((u64::MAX, 1)),
            3 => ram.swap(image_word, image_word + 1),
            4 => ram[image_word].1 = 0,
            5 => ram[image_word].0 += 1,
            _ => unreachable!(),
        }
        witness.initial_ram = Arc::new(ram);
        assert!(
            matches!(
                prove_with_transcript::<TransparentBits, BinaryJoltTranscript>(
                    &preprocessing,
                    &statement,
                    &witness,
                    &BinaryJoltBackend::optimized(),
                ),
                Err(BinaryJoltProverError::InitialRamMismatch)
            ),
            "image mismatch case {case}"
        );
    }
}

#[test]
fn proof_header_commitment_opening_and_preprocessing_are_bound() {
    let ((statement, preprocessing, proof), mut logs) = wire_log::capture(fixture);
    let log = logs.pop().unwrap();
    let offset = |label| log.iter().find(|i| i.label == label).unwrap().range.start;
    let header = inspect(&proof, preprocessing.verifier(), &statement).unwrap();
    let header_end = log
        .iter()
        .find(|i| i.label == "proof.header" && i.kind == "header")
        .unwrap()
        .range
        .end;
    let pc = header_end - 8..header_end;
    assert_eq!(proof[pc.clone()], header.final_pc().to_le_bytes());
    let mut altered = copy(preprocessing.verifier(), &statement, &proof);
    let log_ram = PREFIX_BYTES + 32 + 1;
    assert_eq!(altered[log_ram], header.log_K_ram());
    altered[log_ram] = 6;
    assert!(matches!(
        rejection(preprocessing.verifier(), &statement, &altered),
        BinaryJoltVerifierError::RamTooLarge
    ));
    let mut altered = copy(preprocessing.verifier(), &statement, &proof);
    altered[pc.clone()].copy_from_slice(&preprocessing.program().metadata().entry_pc.to_le_bytes());
    batch_error(
        batch_rejection(preprocessing.verifier(), &statement, &altered),
        "spartan.outer",
    );
    for (pc, misaligned) in [
        (0, false),
        (preprocessing.program().metadata().entry_pc + 1, true),
    ] {
        let mut altered = copy(preprocessing.verifier(), &statement, &proof);
        altered[header_end - 8..header_end].copy_from_slice(&pc.to_le_bytes());
        let error = rejection(preprocessing.verifier(), &statement, &altered);
        if misaligned {
            assert!(
                matches!(error, BinaryJoltVerifierError::FinalPcMisaligned { final_pc } if final_pc == pc)
            );
        } else {
            assert!(
                matches!(error, BinaryJoltVerifierError::FinalPcBelowBase { final_pc, .. } if final_pc == pc)
            );
        }
    }
    let mut altered = copy(preprocessing.verifier(), &statement, &proof);
    altered[offset("trace.commitment")] ^= 1;
    batch_error(
        batch_rejection(preprocessing.verifier(), &statement, &altered),
        "spartan.outer",
    );
    let mut altered = copy(preprocessing.verifier(), &statement, &proof);
    altered[offset("trace.rows")] ^= 1;
    match rejection(preprocessing.verifier(), &statement, &altered) {
        BinaryJoltVerifierError::Opening(error) => assert!(matches!(
            error.downcast_ref::<TransparentError>(),
            Some(TransparentError::Digest)
        )),
        other => panic!("unexpected failure: {other}"),
    }
    let checked = CheckedInputs::of_header(
        preprocessing.verifier(),
        &statement,
        header.log_T(),
        header.log_K_ram(),
        header.exponents(),
        header.final_pc(),
    )
    .unwrap();
    let mut program: Vec<_> = preprocessing
        .bytecode()
        .rows()
        .iter()
        .filter(|row| row.variant.is_some())
        .map(|row| {
            let offset = row.pc - checked.layout().lowest_address();
            let word = preprocessing
                .image()
                .iter()
                .find(|(index, _)| *index == offset / 8)
                .unwrap()
                .1;
            (row.pc, (word >> (8 * (offset % 8))) as u32)
        })
        .collect();
    program[0].1 = support::asm::addi(1, 0, 7);
    let changed_bytecode = support::harness::bytecode(&program, checked.layout());
    let changed = ProverPreprocessing::<TransparentBits>::new(
        changed_bytecode,
        preprocessing.image(),
        MachineConfig {
            program: ProgramMode::Committed,
            ..MachineConfig::default()
        },
        (),
        preprocessing.program().metadata().entry_pc,
    )
    .unwrap();
    assert_ne!(
        changed.key().unwrap().digest(),
        preprocessing.verifier().key().unwrap().digest()
    );
    batch_error(
        batch_rejection(&changed, &statement, &proof),
        "spartan.outer",
    );
}
