//! Prover driver for the shared seventeen short router rounds.
use crate::recorder::{ClaimRecorder, StreamRecorder};
use crate::stages::hosted::{HostedProver, HostedRecorder};
use crate::state::Host;

use crate::backend::delegate_kernels;
use crate::error::BinaryJoltProverError;
use crate::optimized::routers::RouterShortLanePrepare;
use crate::plane::{BinaryJoltPlane, DigitWord};
use crate::prover::backend::CpuKernels;
use crate::stages::StageProver;
use crate::state::BinaryProofState;
use binary_jolt_transcript::schedule::Output as Wire;
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::proof::{BatchProof, RouterFoldValues};
use binary_jolt_verifier::stages::router::slots as router_slots;
use binary_jolt_verifier::stages::router::slots::{verify::Inputs, Output};
use binary_jolt_verifier::stages::router::slots::{
    RouterShortLane, RouterSlotsBatchChallenges, RouterSlotsBatchInputClaims,
    RouterSlotsBatchInputPoints, RouterSlotsBatchOutputClaims, RouterSlotsBatchOutputPoints,
};
use binary_jolt_verifier::stages::spartan::lane::Output as SpartanOuterBatchOutput;
use binary_jolt_verifier::statement::CheckedInputs;
use binary_jolt_verifier::transcript::PreparedTranscript;
use jolt_field::{JoltField, F128};
use jolt_kernels::{KernelSlots, PrepareKernelWithPlane};
use jolt_sumcheck::{SequentialRounds, SumcheckRecorder};
use jolt_transcript::FieldTranscript;

pub use binary_jolt_verifier::stages::router::slots::RouterSlotsBatchSumchecks;

#[derive(KernelSlots)]
pub struct RouterSlotsBatchKernels<F: JoltField, D: DigitWord = u64> {
    pub router_short: Box<
        dyn PrepareKernelWithPlane<F, RouterShortLane<F>, BinaryJoltPlane, BinaryProofState<D>>,
    >,
}
impl<D: DigitWord> Default for RouterSlotsBatchKernels<F128, D> {
    fn default() -> Self {
        Self {
            router_short: Box::<RouterShortLanePrepare>::default(),
        }
    }
}

binary_jolt_verifier::router_slots_batch_sumchecks_members!(impl_binary_stage_prover label="router.slots", hosting=Some(Host::Slots), driver={plane=BinaryJoltPlane,},);

/// Proves this batch from checked dimensions and verified upstream cells in low-variable-first order.
/// The shared verifier input conversion obtains canonical route tensors from preprocessing.
/// Invalid points or equations return a typed error.
pub fn prove<
    D: DigitWord,
    S: BitsCommitmentScheme,
    T: FieldTranscript<F128> + PreparedTranscript,
>(
    checked: &CheckedInputs<'_, S>,
    kernels: &mut CpuKernels<'_, D>,
    transcript: &mut T,
    spartan_outer: &SpartanOuterBatchOutput,
) -> Result<(BatchProof<RouterFoldValues>, Output), BinaryJoltProverError> {
    let (rounds, output) = run(checked, kernels, transcript, spartan_outer, |members| {
        HostedRecorder::new(ClaimRecorder::derived_inputs(), members)
    })?;
    let values = router_slots::verify::values(&output.claims);
    Ok((BatchProof { rounds, values }, output))
}

/// The recorder sends one native exit for all prefix members, before the tail.
pub fn prove_stream<D: DigitWord, S: BitsCommitmentScheme, T: PreparedTranscript>(
    checked: &CheckedInputs<'_, S>,
    kernels: &mut CpuKernels<'_, D>,
    transcript: &mut T,
    spartan_outer: &SpartanOuterBatchOutput,
    wire: &mut Wire,
) -> Result<Output, BinaryJoltProverError> {
    let (_, output) = run(checked, kernels, transcript, spartan_outer, |members| {
        HostedRecorder::stream(
            StreamRecorder::new(wire, "router.slots").derived_inputs(),
            members,
        )
    })?;
    Ok(output)
}

fn run<D: DigitWord, S: BitsCommitmentScheme, T: PreparedTranscript, R: SumcheckRecorder<F128>>(
    checked: &CheckedInputs<'_, S>,
    kernels: &mut CpuKernels<'_, D>,
    transcript: &mut T,
    spartan_outer: &SpartanOuterBatchOutput,
    make_recorder: impl FnOnce(Vec<Box<dyn HostedProver>>) -> HostedRecorder<R>,
) -> Result<(R::Proof, Output), BinaryJoltProverError> {
    let Inputs {
        batch,
        claims: inputs,
        points,
    } = router_slots::verify::from_upstream(checked, spartan_outer)?;
    let challenges = batch
        .draw_challenges(transcript)
        .map_err(BinaryJoltVerifierError::from)?;
    let self_checks = kernels.session().prover_self_checks();
    let proved = batch.prove_with_recorder(
        kernels,
        &mut SequentialRounds,
        &inputs,
        &points,
        &challenges,
        make_recorder,
        transcript,
        self_checks,
    )?;
    let output = Output::new(proved.output_claims, proved.output_points)?;
    Ok((proved.recorded.proof, output))
}

binary_jolt_verifier::router_slots_batch_sumchecks_members!(delegate_kernels stage=router_slots,);
