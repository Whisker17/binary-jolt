//! Local reduce_cycles prover driver and kernel registry.
pub mod family;
pub(crate) mod walk;

use crate::backend::delegate_kernels;
use crate::error::BinaryJoltProverError;
use crate::optimized::mirror::ChunkMirrorPrepare;
use crate::optimized::tail::{BitsReductionPrepare, BytecodeReadCyclePrepare, RamRaProductPrepare};
use crate::plane::{BinaryJoltPlane, DigitWord};
use crate::prover::backend::ReduceCyclesInputs;
use crate::recorder::{ClaimRecorder, StreamRecorder};
use crate::stages::StageProver;
use crate::state::BinaryProofState;
use crate::state::Host;
use binary_jolt_transcript::schedule::Output as Wire;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::stages::reduce::cycles::bits_reduction::BitsColumnClaim;
use binary_jolt_verifier::stages::reduce::cycles::family::TensorClaim;
use binary_jolt_verifier::stages::reduce::cycles::{
    BitsReduction, BytecodeReadCycle, ChunkMirror, RamRaProduct, ReduceCyclesBatchChallenges,
    ReduceCyclesBatchInputClaims, ReduceCyclesBatchInputPoints, ReduceCyclesBatchOutputClaims,
    ReduceCyclesBatchOutputPoints,
};
use jolt_field::{JoltField, F128};
use jolt_kernels::{KernelContext, KernelSlots, PrepareKernelWithPlane};

pub use binary_jolt_verifier::stages::reduce::cycles::ReduceCyclesBatchSumchecks;
#[derive(KernelSlots)]
pub struct ReduceCyclesBatchKernels<F: JoltField, D: DigitWord = u64> {
    pub bytecode_read_cycle: Box<
        dyn PrepareKernelWithPlane<F, BytecodeReadCycle<F>, BinaryJoltPlane, BinaryProofState<D>>,
    >,
    pub ram_ra_product:
        Box<dyn PrepareKernelWithPlane<F, RamRaProduct<F>, BinaryJoltPlane, BinaryProofState<D>>>,
    pub bits_reduction:
        Box<dyn PrepareKernelWithPlane<F, BitsReduction<F>, BinaryJoltPlane, BinaryProofState<D>>>,
    pub chunk_mirror:
        Box<dyn PrepareKernelWithPlane<F, ChunkMirror<F>, BinaryJoltPlane, BinaryProofState<D>>>,
}
impl<D: DigitWord> Default for ReduceCyclesBatchKernels<F128, D> {
    fn default() -> Self {
        Self {
            bytecode_read_cycle: Box::<BytecodeReadCyclePrepare>::default(),
            ram_ra_product: Box::<RamRaProductPrepare>::default(),
            bits_reduction: Box::<BitsReductionPrepare>::default(),
            chunk_mirror: Box::<ChunkMirrorPrepare>::default(),
        }
    }
}
binary_jolt_verifier::reduce_cycles_batch_sumchecks_members!(impl_binary_stage_prover label="reduce.cycles", hosting=Some(Host::Reduction), driver={plane=BinaryJoltPlane, curate=|batch,claims,_points| { Ok(batch.opening_values(claims)) },},);

use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::proof::{BatchProof, BitsColumns};
use binary_jolt_verifier::stages::memory::bytecode::Output as MemoryBytecodeBatchOutput;
use binary_jolt_verifier::stages::memory::read::Output as MemoryReadBatchOutput;
use binary_jolt_verifier::stages::memory::value::Output as MemoryValueBatchOutput;
use binary_jolt_verifier::stages::reduce::cycles::verify::{self, Inputs, Output};
use binary_jolt_verifier::stages::router::cycles::Output as RouterCyclesBatchOutput;
use binary_jolt_verifier::stages::router::slots::Output as RouterSlotsBatchOutput;
use binary_jolt_verifier::statement::CheckedInputs;
use jolt_sumcheck::{SequentialRounds, SumcheckRecorder};
use jolt_transcript::{FieldTranscript, ProverTranscript};
use jolt_verifier::VerifierError;

/// Proves the terminal batch from the five earlier outputs it reads and absorbs its 256 columns.
/// The caller draws `rho` only after return and opens at `(rho, output.point)`, low variables first.
#[expect(
    clippy::too_many_arguments,
    reason = "the terminal driver receives its context and five upstream outputs"
)]
pub fn prove<
    B: ?Sized,
    D: DigitWord,
    S: BitsCommitmentScheme,
    T: FieldTranscript<F128> + ProverTranscript,
>(
    checked: &CheckedInputs<'_, S>,
    kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
    transcript: &mut T,
    router_slots: &RouterSlotsBatchOutput,
    router_cycles: &RouterCyclesBatchOutput,
    memory_read: &MemoryReadBatchOutput,
    memory_value: &MemoryValueBatchOutput,
    memory_bytecode: &MemoryBytecodeBatchOutput,
) -> Result<(BatchProof<BitsColumns>, Output), BinaryJoltProverError>
where
    ReduceCyclesBatchSumchecks<F128>: StageProver<F128, B, BinaryProofState<D>>,
{
    prove_hosting(
        checked,
        kernels,
        transcript,
        router_slots,
        router_cycles,
        memory_read,
        memory_value,
        memory_bytecode,
        |_, _| Ok(()),
    )
}

/// Proves this batch with `host` run after the native coefficient challenges and before
/// the input claims, where the families draw their weight coefficients `γ_i` and queue
/// the family member. The member's outcome is published under `reduce.cycles`.
#[expect(
    clippy::too_many_arguments,
    reason = "the terminal driver receives its context, five upstream outputs and the host hook"
)]
pub fn prove_hosting<
    B: ?Sized,
    D: DigitWord,
    S: BitsCommitmentScheme,
    T: FieldTranscript<F128> + ProverTranscript,
>(
    checked: &CheckedInputs<'_, S>,
    kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
    transcript: &mut T,
    router_slots: &RouterSlotsBatchOutput,
    router_cycles: &RouterCyclesBatchOutput,
    memory_read: &MemoryReadBatchOutput,
    memory_value: &MemoryValueBatchOutput,
    memory_bytecode: &MemoryBytecodeBatchOutput,
    host: impl FnOnce(
        &mut T,
        &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
    ) -> Result<(), BinaryJoltProverError>,
) -> Result<(BatchProof<BitsColumns>, Output), BinaryJoltProverError>
where
    ReduceCyclesBatchSumchecks<F128>: StageProver<F128, B, BinaryProofState<D>>,
{
    prove_reducing(
        checked,
        kernels,
        transcript,
        router_slots,
        router_cycles,
        memory_read,
        memory_value,
        memory_bytecode,
        None,
        |_| Ok(Vec::new()),
        |_, transcript, kernels| host(transcript, kernels),
    )
}

/// [`prove_hosting`] with a BitZ bridge's column reads when `bridge` is `Some`
/// (`BitsReduction`'s last functional). Collects the family claims before
/// drawing the native batch challenges.
#[expect(
    clippy::too_many_arguments,
    reason = "the terminal driver receives its context, five upstream outputs and the host hook"
)]
pub fn prove_reducing<
    B: ?Sized,
    D: DigitWord,
    S: BitsCommitmentScheme,
    T: FieldTranscript<F128> + ProverTranscript,
>(
    checked: &CheckedInputs<'_, S>,
    kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
    transcript: &mut T,
    router_slots: &RouterSlotsBatchOutput,
    router_cycles: &RouterCyclesBatchOutput,
    memory_read: &MemoryReadBatchOutput,
    memory_value: &MemoryValueBatchOutput,
    memory_bytecode: &MemoryBytecodeBatchOutput,
    bridge: Option<BitsColumnClaim<F128>>,
    families: impl FnOnce(&mut T) -> Result<Vec<TensorClaim>, BinaryJoltProverError>,
    host: impl FnOnce(
        Vec<TensorClaim>,
        &mut T,
        &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
    ) -> Result<(), BinaryJoltProverError>,
) -> Result<(BatchProof<BitsColumns>, Output), BinaryJoltProverError>
where
    ReduceCyclesBatchSumchecks<F128>: StageProver<F128, B, BinaryProofState<D>>,
{
    let inputs = verify::from_upstream(
        checked,
        router_slots,
        router_cycles,
        memory_read,
        memory_value,
        memory_bytecode,
    )?
    .with_bridge(bridge);
    let (rounds, values, output) = run(
        kernels,
        transcript,
        inputs,
        families,
        host,
        ClaimRecorder::derived_inputs(),
    )?;
    Ok((BatchProof { rounds, values }, output))
}

/// Send the trace columns at the terminal batch absorb and retain them for the opening.
pub fn prove_stream<
    B: ?Sized,
    D: DigitWord,
    S: BitsCommitmentScheme,
    T: FieldTranscript<F128> + ProverTranscript,
>(
    checked: &CheckedInputs<'_, S>,
    kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
    (transcript, wire): (&mut T, &mut Wire),
    inputs: ReduceCyclesInputs<'_>,
    families: impl FnOnce(&mut T) -> Result<Vec<TensorClaim>, BinaryJoltProverError>,
    host: impl FnOnce(
        Vec<TensorClaim>,
        &mut T,
        &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
    ) -> Result<(), BinaryJoltProverError>,
) -> Result<(BitsColumns, Output), BinaryJoltProverError>
where
    ReduceCyclesBatchSumchecks<F128>: StageProver<F128, B, BinaryProofState<D>>,
{
    let inputs = verify::from_upstream(
        checked,
        inputs.router_slots,
        inputs.router_cycles,
        inputs.memory_read,
        inputs.memory_value,
        inputs.memory_bytecode,
    )?
    .with_bridge(inputs.bridge);
    let recorder = StreamRecorder::new(wire, "reduce.cycles").derived_inputs();
    let (_, columns, output) = run(kernels, transcript, inputs, families, host, recorder)?;
    Ok((columns, output))
}

fn run<
    B: ?Sized,
    D: DigitWord,
    T: FieldTranscript<F128> + ProverTranscript,
    R: SumcheckRecorder<F128>,
>(
    kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
    transcript: &mut T,
    Inputs {
        batch,
        claims,
        points,
    }: Inputs,
    families: impl FnOnce(&mut T) -> Result<Vec<TensorClaim>, BinaryJoltProverError>,
    host: impl FnOnce(
        Vec<TensorClaim>,
        &mut T,
        &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
    ) -> Result<(), BinaryJoltProverError>,
    recorder: R,
) -> Result<(R::Proof, BitsColumns, Output), BinaryJoltProverError>
where
    ReduceCyclesBatchSumchecks<F128>: StageProver<F128, B, BinaryProofState<D>>,
{
    let family_claims = families(transcript)?;
    let challenges = batch
        .draw_challenges(transcript)
        .map_err(BinaryJoltVerifierError::from)?;
    host(family_claims, transcript, kernels)?;
    let self_checks = kernels.session().prover_self_checks();
    let proved = batch.prove_with_self_checks(
        kernels,
        &mut SequentialRounds,
        &claims,
        &points,
        &challenges,
        recorder,
        transcript,
        self_checks,
    )?;
    let point = proved
        .output_points
        .bits_reduction
        .columns
        .into_iter()
        .next()
        .ok_or(VerifierError::StageClaimOutputMismatch { stage: 6 })
        .map_err(BinaryJoltVerifierError::from)?;
    let columns = proved.output_claims.bits_reduction.columns;
    Ok((
        proved.recorded.proof,
        BitsColumns(columns),
        Output { point },
    ))
}

binary_jolt_verifier::reduce_cycles_batch_sumchecks_members!(delegate_kernels stage=reduce_cycles,);
