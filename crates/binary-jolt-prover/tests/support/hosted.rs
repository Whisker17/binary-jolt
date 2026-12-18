//! Standalone prover for member and transcript tests.

use super::{device, HostedProver, HostedRecorder, HostedRecording};
use crate::recorder::ClaimRecorder;
use binary_jolt_transcript::sumcheck::BINARY_ROUND_ENCODING;
use binary_jolt_verifier::stages::hosted::{standalone_prelude, HostSchedule};
use jolt_field::F128;
use jolt_sumcheck::{
    prove_batch, BatchPrelude, CompressedSumcheckProof, DegreeSchedule, SequentialRounds,
    SumcheckError,
};
use jolt_transcript::{FieldTranscript, ProverTranscript};

/// Proves the family members alone under the supplied degree schedule.
/// Input claims precede the batching coefficients, rounds, and output claims.
pub fn prove_standalone<T>(
    members: Vec<Box<dyn HostedProver>>,
    rounds: DegreeSchedule,
    transcript: &mut T,
) -> Result<HostedRecording<CompressedSumcheckProof<F128>>, SumcheckError<F128>>
where
    T: FieldTranscript<F128> + ProverTranscript,
{
    let mut degrees = Vec::with_capacity(members.len());
    for member in &members {
        let member_degrees = member.degrees();
        if member.num_rounds() != member_degrees.len() {
            return Err(SumcheckError::WrongNumberOfRounds {
                expected: member_degrees.len(),
                got: member.num_rounds(),
            });
        }
        degrees.push(member_degrees);
    }
    let prelude = standalone_batch(&degrees, rounds)?;
    let hosted = standalone_prelude(
        members
            .iter()
            .map(|member| (member.degrees().len(), member.input_claim())),
        prelude.degree_schedule(),
        transcript,
    )?;
    run_standalone(
        prelude,
        hosted,
        ClaimRecorder::default(),
        members,
        transcript,
    )
}

fn standalone_batch(
    degrees: &[&[usize]],
    rounds: DegreeSchedule,
) -> Result<BatchPrelude<F128>, SumcheckError<F128>> {
    let schedule = HostSchedule::standalone(degrees).map_err(SumcheckError::backend)?;
    if rounds.num_rounds() != schedule.rounds() {
        return Err(SumcheckError::WrongNumberOfRounds {
            expected: schedule.rounds(),
            got: rounds.num_rounds(),
        });
    }
    for (admitted, &required) in rounds.degrees().zip(schedule.degrees()) {
        if admitted < required {
            return Err(SumcheckError::DegreeBoundExceeded {
                got: required,
                max: admitted,
            });
        }
    }
    BatchPrelude::try_new_scheduled(
        Vec::new(),
        rounds.with_round_encoding(BINARY_ROUND_ENCODING),
    )
}

fn run_standalone<T>(
    native_prelude: BatchPrelude<F128>,
    hosted_prelude: BatchPrelude<F128>,
    inner: ClaimRecorder,
    members: Vec<Box<dyn HostedProver>>,
    transcript: &mut T,
) -> Result<HostedRecording<CompressedSumcheckProof<F128>>, SumcheckError<F128>>
where
    T: FieldTranscript<F128> + ProverTranscript,
{
    device::testing::observe(false, members.iter().map(Box::as_ref));
    let mut recorder = HostedRecorder::new(inner, members);
    recorder.degrees = native_prelude.degree_schedule().degrees().collect();
    for (hosted, member) in recorder.hosted.iter_mut().zip(hosted_prelude.members) {
        hosted.offset = member.windows.first().map_or(0, |&(offset, _)| offset);
        hosted.coefficient = member.coefficient;
    }
    let _ = prove_batch(
        &native_prelude,
        &mut [],
        &mut SequentialRounds,
        &mut recorder,
        transcript,
    )?;
    recorder.finish_hosted(&[], None, transcript)
}
