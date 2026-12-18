//! Standalone sumcheck oracle for member and transcript tests.

use super::{
    append_outputs, HostSchedule, HostedEndpoint, HostedMember, HostedRounds, TerminalError,
};
use binary_jolt_transcript::sumcheck::BINARY_ROUND_ENCODING;
use jolt_field::F128;
use jolt_sumcheck::{
    BatchMember, BatchPrelude, BooleanHypercube, CompressedSumcheckProof, DegreeSchedule,
    SumcheckError, SumcheckVerifier,
};
use jolt_transcript::FieldTranscript;
use jolt_verifier::VerifierError;

/// Verifies a standalone batch against the schedule stated by its caller.
/// Returns each member's endpoint in member order.
pub fn verify_standalone<T: FieldTranscript<F128>>(
    stage: &str,
    members: &[&dyn HostedMember],
    rounds: &DegreeSchedule,
    proof: &CompressedSumcheckProof<F128>,
    transcript: &mut T,
) -> Result<Vec<HostedEndpoint>, VerifierError> {
    verify_standalone_batch(stage, members, Some(rounds), proof, transcript)
}

pub(super) fn verify_standalone_batch<T: FieldTranscript<F128>>(
    stage: &str,
    members: &[&dyn HostedMember],
    stated: Option<&DegreeSchedule>,
    proof: &CompressedSumcheckProof<F128>,
    transcript: &mut T,
) -> Result<Vec<HostedEndpoint>, VerifierError> {
    let error = |reason: String| VerifierError::StageClaimSumcheckFailed {
        stage: stage.to_owned(),
        reason,
    };
    let degrees = members
        .iter()
        .map(|member| member.degrees())
        .collect::<Vec<_>>();
    let schedule = HostSchedule::standalone(&degrees)?;
    if stated.is_some_and(|rounds| !rounds.degrees().eq(schedule.degrees().iter().copied())) {
        return Err(error(
            "the round schedule does not match the members".to_owned(),
        ));
    }
    SumcheckVerifier::validate_compressed_scheduled::<F128, T>(&schedule.degrees, proof)
        .map_err(|source| error(source.to_string()))?;
    let reduced = reduce_admitted_standalone(members, &schedule.degrees, proof, transcript)
        .map_err(|source| error(source.to_string()))?;
    let endpoints = reduced
        .check_terminal(stage, &[], members)
        .map_err(|error| error.into_verifier_error(stage))?;
    append_outputs(transcript, &[], members);
    Ok(endpoints)
}

/// Absorbs every input claim before drawing one coefficient per tail-aligned member.
/// Each input pair contains the member's round count and claimed sum.
pub fn standalone_prelude<T: FieldTranscript<F128>>(
    members: impl ExactSizeIterator<Item = (usize, F128)>,
    schedule: &DegreeSchedule,
    transcript: &mut T,
) -> Result<BatchPrelude<F128>, SumcheckError<F128>> {
    let members = members.collect::<Vec<_>>();
    for (_, claim) in &members {
        transcript.append(claim);
    }
    let max_num_vars = schedule.num_rounds();
    let batch_members = members
        .into_iter()
        .enumerate()
        .map(|(member, (rounds, input_claim))| {
            let offset = max_num_vars.checked_sub(rounds).ok_or(
                SumcheckError::BatchMemberRoundsOutOfRange {
                    member,
                    rounds,
                    max_num_vars,
                },
            )?;
            Ok(BatchMember {
                input_claim,
                coefficient: transcript.challenge()?,
                windows: vec![(offset, rounds)],
            })
        })
        .collect::<Result<Vec<_>, SumcheckError<F128>>>()?;
    BatchPrelude::try_new_scheduled(
        batch_members,
        schedule.clone().with_round_encoding(BINARY_ROUND_ENCODING),
    )
}

/// Reduces a standalone batch after the caller has admitted the proof widths.
/// The descriptor may allow higher degrees than the member relations require.
fn reduce_admitted_standalone<T: FieldTranscript<F128>>(
    members: &[&dyn HostedMember],
    rounds: &DegreeSchedule,
    proof: &CompressedSumcheckProof<F128>,
    transcript: &mut T,
) -> Result<HostedRounds, SumcheckError<F128>> {
    let batch = standalone_prelude(
        members
            .iter()
            .map(|member| (member.degrees().len(), member.input_claim())),
        rounds,
        transcript,
    )?;
    let reduction = SumcheckVerifier::verify_compressed_scheduled(
        batch.claimed_sum,
        batch.degree_schedule(),
        proof,
        BooleanHypercube,
        transcript,
    )?;
    Ok(HostedRounds {
        batch,
        native_members: 0,
        native_offset: rounds.num_rounds(),
        domains: vec![2; rounds.num_rounds()],
        point: reduction.point.as_slice().to_vec(),
        value: reduction.value,
    })
}

impl TerminalError {
    /// The upstream error of a standalone batch, which reports a mismatch as a
    /// sumcheck failure of `stage`.
    fn into_verifier_error(self, stage: &str) -> VerifierError {
        match self {
            Self::Mismatch => VerifierError::StageClaimSumcheckFailed {
                stage: stage.to_owned(),
                reason: "the reduced claim disagrees with the native and hosted outputs".to_owned(),
            },
            Self::Invalid(error) => error,
        }
    }
}
