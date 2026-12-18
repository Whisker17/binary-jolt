//! Original-root statement binding for the staged integer and bigint placements.
//! Both envelopes supply the public counts to admission before committing the root.

use crate::commitment::BitsCommitmentScheme;
use crate::statement::CheckedInputs;
use crate::transcript::{self, absorb, Digest256, PaddedBytes, PayloadError, SessionTranscript};

/// Binds admitted P7 integer or bigint fixture placement before the original commitment.
/// Without either descriptor, uses the native preamble and its byte grammar.
pub fn commit_preamble<S: BitsCommitmentScheme, T: SessionTranscript>(
    checked: &CheckedInputs<'_, S>,
    parameter_set: u8,
) -> Result<T, PayloadError> {
    if checked
        .families()
        .registration_parameter_set()
        .is_some_and(|expected| expected != u16::from(parameter_set))
    {
        return Err(PayloadError::ParameterSet(parameter_set));
    }
    let mut transcript = transcript::preamble::<S, T>(checked, parameter_set)?;
    if checked.families().integer_placement().is_some()
        || checked.families().bigint_placement().is_some()
    {
        if let Some(digest) = checked.families().registration_digest() {
            absorb(&mut transcript, &Digest256(digest.0));
        }
        const DOMAIN: &[u8] = b"binary-jolt/p7-placement/v1";
        absorb(
            &mut transcript,
            &PaddedBytes::new(DOMAIN, DOMAIN.len() as u64)?,
        );
        absorb(
            &mut transcript,
            &Digest256(
                checked
                    .families()
                    .digest(checked.preprocessing().hash_suite()),
            ),
        );
        let protocol = checked
            .families()
            .bitz_version()
            .protocol(checked.families().has_integer_records());
        absorb(
            &mut transcript,
            &PaddedBytes::new(protocol, protocol.len() as u64)?,
        );
    }
    Ok(transcript)
}
