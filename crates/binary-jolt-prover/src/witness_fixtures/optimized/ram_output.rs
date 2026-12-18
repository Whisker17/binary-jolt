//! Final-RAM output preparation, rejection and release.
#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "invalid fixtures fail the enclosing test"
)]

use super::support;
use support::narrow;

use binary_jolt_kernels::{BinaryJoltKernelError, RamOutputError};
use binary_jolt_prover::state::BinaryProofState;
use binary_jolt_prover::{
    backend::BinaryJoltBackend, commitment::transparent::TransparentBits,
    error::BinaryJoltProverError, optimized::ram_output::RamOutputCheckPrepare, prover::prove,
};
use jolt_field::F128;
use jolt_kernels::{KernelError, PrepareKernelWithPlane, ProverInputs};
use jolt_prover::ProverError;
use jolt_sumcheck::SumcheckError;
use std::sync::Arc;
use support::ProvingFailure;

#[test]
fn ram_output_proofs_match_reference_and_release_final_ram() {
    let (statement, preprocessing, witness) = support::counting_loop();
    let _ = prove::<TransparentBits>(
        &preprocessing,
        &statement,
        &witness,
        &BinaryJoltBackend::optimized(),
    )
    .unwrap();
    assert_eq!(Arc::strong_count(&witness.final_ram), 1);
}

#[test]
fn ram_output_prepare_is_repeatable_and_rejects_bad_ram_geometry() {
    let (statement, preprocessing, mut witness) = support::counting_loop();
    let reference = support::reference_batches(&statement, &preprocessing, &witness);
    let batch = &reference.memory_read.inputs.batch;
    let challenges = batch
        .draw_challenges(&mut reference.memory_read.transcript.fork())
        .unwrap();
    let inputs = || ProverInputs {
        relation: batch.ram_output_check.as_ref().unwrap(),
        claims: reference
            .memory_read
            .inputs
            .claims
            .ram_output_check
            .as_ref()
            .unwrap(),
        points: reference
            .memory_read
            .inputs
            .points
            .ram_output_check
            .as_ref()
            .unwrap(),
        challenges: challenges.ram_output_check.as_ref().unwrap(),
    };
    let mut session = BinaryProofState::for_witness(narrow(&witness)).unwrap();
    let first = RamOutputCheckPrepare
        .prepare_with_plane(&mut session, narrow(&witness).plane_view(), inputs())
        .unwrap();
    let second = RamOutputCheckPrepare
        .prepare_with_plane(&mut session, narrow(&witness).plane_view(), inputs())
        .unwrap();
    assert_eq!(Arc::strong_count(&witness.final_ram), 3);
    drop((first, second));
    assert_eq!(Arc::strong_count(&witness.final_ram), 1);
    for length in [0, 31, 64] {
        Arc::get_mut(&mut witness.final_ram)
            .unwrap()
            .resize(length, 0);
        let Err(KernelError::Backend { source }) = RamOutputCheckPrepare.prepare_with_plane(
            &mut session,
            narrow(&witness).plane_view(),
            inputs(),
        ) else {
            panic!("final RAM length {length}: expected a backend failure");
        };
        let error = source.downcast_ref::<BinaryJoltKernelError>();
        assert!(
            match length {
                0 => matches!(
                    error,
                    Some(BinaryJoltKernelError::RamOutput(RamOutputError::Mask {
                        start: 0,
                        end: 2,
                        words: 0,
                    }))
                ),
                31 => matches!(
                    error,
                    Some(BinaryJoltKernelError::RamOutput(RamOutputError::Words {
                        words: 31
                    }))
                ),
                _ => matches!(
                    error,
                    Some(BinaryJoltKernelError::RamOutput(
                        RamOutputError::PointLength {
                            expected: 6,
                            actual: 5,
                        }
                    ))
                ),
            },
            "final RAM length {length}: {error:?}"
        );
        assert_eq!(Arc::strong_count(&witness.final_ram), 1);
    }
}

fn rejected_round(error: BinaryJoltProverError) -> (&'static str, usize, F128, F128) {
    let BinaryJoltProverError::Batch { batch, source } = error else {
        panic!("expected a batch error");
    };
    let BinaryJoltProverError::Prover(ProverError::Sumcheck(SumcheckError::RoundCheckFailed {
        round,
        expected,
        actual,
    })) = *source
    else {
        panic!("expected a round check error, found {source}");
    };
    (batch, round, expected, actual)
}

#[test]
fn ram_output_rejects_a_wrong_public_output_like_reference() {
    let fixture = support::proving_failure_fixture(ProvingFailure::WrongOutput);
    let preprocessing = fixture.verifier;
    let error = prove::<TransparentBits>(
        &preprocessing,
        &fixture.changed,
        &fixture.witness,
        &BinaryJoltBackend::optimized(),
    )
    .err()
    .unwrap();
    let (batch, round, expected, actual) = rejected_round(error);
    assert_eq!(batch, fixture.expected_batch);
    assert_eq!(round, 0);
    assert_ne!(expected, actual);
}
