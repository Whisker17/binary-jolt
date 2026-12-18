//! Helpers shared by `tests/tamper.rs` and its crate-private fixtures.
use super::support::{self, Program};
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    commitment::transparent::TransparentBits,
    prover::{prove_with_transcript, ProverPreprocessing},
};
use binary_jolt_transcript::RegrindingTranscript;
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::{
    error::BinaryJoltVerifierError,
    preprocessing::VerifierPreprocessing,
    proof::inspect,
    statement::Statement,
    transcript::BinaryJoltTranscript,
    verifier::{replay_bytes, verify, ByteAdmission, Single, VerifyRequest},
};
use jolt_verifier::VerifierError;

pub(super) type Proof = Vec<u8>;

pub(super) fn fixture() -> (Statement, ProverPreprocessing<TransparentBits>, Proof) {
    let (statement, preprocessing, witness) = support::program_fixture(Program::Separating, 8);
    let (proof, _) = prove_with_transcript::<TransparentBits, BinaryJoltTranscript>(
        &preprocessing,
        &statement,
        &witness,
        &BinaryJoltBackend::optimized(),
    )
    .unwrap();
    (statement, preprocessing, proof)
}

pub(super) fn copy<S: BitsCommitmentScheme>(
    preprocessing: &VerifierPreprocessing<S>,
    statement: &Statement,
    proof: &[u8],
) -> Vec<u8> {
    let header = inspect(proof, preprocessing, statement).unwrap();
    assert_eq!(header.body_offset() % 8, 0);
    proof.to_vec()
}

pub(super) fn rejection<S: BitsCommitmentScheme>(
    preprocessing: &VerifierPreprocessing<S>,
    statement: &Statement,
    proof: &[u8],
) -> BinaryJoltVerifierError {
    match verify(VerifyRequest::bytes(
        preprocessing,
        statement,
        proof,
        ByteAdmission::Execution,
        Single::default(),
    )) {
        Err(error) => error,
        Ok(()) => panic!("changed protocol input was accepted"),
    }
}

/// The batch driver's final-claim rejection. `router.slots` and `memory.image`
/// run the upstream driver, which reports `StageClaimOutputMismatch`; every
/// other batch runs the hosted driver, which reports a terminal mismatch
/// naming the batch.
fn final_claim_mismatch(error: &BinaryJoltVerifierError, batch: &str) -> bool {
    match error {
        BinaryJoltVerifierError::Verifier(VerifierError::StageClaimOutputMismatch { .. }) => {
            matches!(batch, "router.slots" | "memory.image")
        }
        BinaryJoltVerifierError::TerminalMismatch { batch: rejected } => *rejected == batch,
        _ => false,
    }
}

pub(super) fn batch_error(error: BinaryJoltVerifierError, expected: &str) {
    match error {
        BinaryJoltVerifierError::Batch { batch, source } => {
            assert_eq!(batch, expected);
            assert!(
                final_claim_mismatch(&source, expected),
                "unexpected batch failure: {source:?}"
            );
        }
        other => panic!("expected batch {expected}, found {other}"),
    }
}

pub(super) fn batch_rejection<S: BitsCommitmentScheme>(
    preprocessing: &VerifierPreprocessing<S>,
    statement: &Statement,
    proof: &[u8],
) -> BinaryJoltVerifierError {
    replay_bytes::<RegrindingTranscript, _>(VerifyRequest::bytes(
        preprocessing,
        statement,
        proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .map(drop)
    .unwrap_err()
}
