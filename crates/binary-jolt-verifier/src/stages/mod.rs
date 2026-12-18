//! Binary Jolt protocol stages in execution order.
#[rustfmt::skip]
pub mod spartan;
#[rustfmt::skip]
pub mod router;
#[rustfmt::skip]
pub mod memory;
#[rustfmt::skip]
pub mod reduce;

pub mod hosted;
pub mod link;

#[cfg(any(test, feature = "test-utils"))]
use crate::sumcheck::RoundEvidence;
#[cfg(any(test, feature = "test-utils"))]
use binary_jolt_transcript::sumcheck::BinaryDegreeSchedule;
use jolt_field::F128;
#[cfg(any(test, feature = "test-utils"))]
use jolt_sumcheck::{BatchPrelude, DegreeSchedule};
#[cfg(any(test, feature = "test-utils"))]
use jolt_transcript::FieldTranscript;
use jolt_transcript::Transcript;
#[cfg(any(test, feature = "test-utils"))]
use jolt_verifier::VerifierError;

/// Absorbs a batch's output claims in order, one message per claim.
///
/// Every binary-jolt stage absorbs output claims this way, and so does the
/// prover's round recorder. The `#[derive(SumcheckBatch)]` method
/// `append_output_claims` absorbs the whole batch as one message instead. For
/// the unframed Keccak sponge both give the same state, but the recorded
/// absorb events differ, and the transcript tests rely on one event per claim.
/// The batch driver's `hosted::append_outputs` fixes the order of a batch's
/// native and hosted outputs on top of this rule.
pub fn append_output_values<T: Transcript>(transcript: &mut T, values: &[F128]) {
    for value in values {
        transcript.append(value);
    }
}

/// Enforces binary's exact scheduled widths before the first batch effect.
#[cfg(any(test, feature = "test-utils"))]
pub(crate) fn admit_rounds<T: FieldTranscript<F128>>(
    rounds: RoundEvidence<'_>,
    geometry: &BatchPrelude<F128>,
) -> Result<(), VerifierError> {
    rounds
        .validate::<T>(&DegreeSchedule::binary_uniform(
            geometry.max_num_vars,
            geometry.max_degree,
        ))
        .map_err(|error| VerifierError::StageClaimSumcheckFailed {
            stage: "binary-round-admission".to_owned(),
            reason: error.to_string(),
        })
}
