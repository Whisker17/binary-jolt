//! Early Keccak permutation and record-link proofs.

#![cfg(not(target_os = "zkvm"))]

pub mod framework;
pub mod port_link;
pub mod port_record;

mod native;

use crate::error::BinaryJoltProverError;
use binary_jolt_keccak::Error as ReductionError;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::points::PointsError;
use jolt_verifier::VerifierError;
use thiserror::Error;

/// Native completeness failures retain their wrapper type, including
/// `Error::Prove(SubfieldChallenge)` after four subfield product draws; callers
/// must discard the advanced transcript.
#[derive(Debug, Error)]
pub enum KeccakProverError {
    #[error(transparent)]
    Reduction(#[from] ReductionError),
    #[error(transparent)]
    Prover(#[from] BinaryJoltProverError),
    #[error(transparent)]
    Verifier(#[from] BinaryJoltVerifierError),
    #[error(transparent)]
    Points(#[from] PointsError),
}

impl From<KeccakProverError> for BinaryJoltProverError {
    fn from(error: KeccakProverError) -> Self {
        match error {
            KeccakProverError::Reduction(error) => Self::KeccakReduction(error),
            KeccakProverError::Prover(error) => error,
            KeccakProverError::Verifier(error) => error.into(),
            KeccakProverError::Points(error) => error.into(),
        }
    }
}

fn failure(reason: impl ToString) -> BinaryJoltProverError {
    BinaryJoltVerifierError::from(VerifierError::StageClaimSumcheckFailed {
        stage: "reduce.families:Keccak".to_owned(),
        reason: reason.to_string(),
    })
    .into()
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "independent dense and native reduction assertions"
)]
mod tests;
