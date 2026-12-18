//! Local memory_bytecode prover driver and kernel registry.
use crate::backend::{delegate_kernels, BinaryJoltBackend};
use crate::error::BinaryJoltProverError;
use crate::optimized::address::BytecodeReadAddressPrepare;
use crate::plane::{BinaryJoltPlane, DigitWord};
use crate::prover::backend::MemoryBytecodeInputs;
use crate::recorder::{ClaimRecorder, StreamRecorder};
use crate::stages::StageProver;
use crate::state::Host;
use crate::state::BinaryProofState;
use binary_jolt_arith::SHEET_COLUMNS;
use binary_jolt_transcript::schedule::Output as Wire;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::stages::memory::bytecode::{
    BytecodeReadAddress, MemoryBytecodeBatchChallenges, MemoryBytecodeBatchInputClaims,
    MemoryBytecodeBatchInputPoints, MemoryBytecodeBatchOutputClaims,
    MemoryBytecodeBatchOutputPoints,
};
use jolt_field::{JoltField, F128};
use jolt_kernels::{KernelContext, KernelSlots, PrepareKernelWithPlane};

pub use binary_jolt_verifier::stages::memory::bytecode::MemoryBytecodeBatchSumchecks;
#[derive(KernelSlots)]
pub struct MemoryBytecodeBatchKernels<F: JoltField, D: DigitWord = u64> {
    pub bytecode_read_address: Box<
        dyn PrepareKernelWithPlane<F, BytecodeReadAddress<F>, BinaryJoltPlane, BinaryProofState<D>>,
    >,
}
impl<D: DigitWord> Default for MemoryBytecodeBatchKernels<F128, D> {
    fn default() -> Self {
        Self {
            bytecode_read_address: Box::<BytecodeReadAddressPrepare>::default(),
        }
    }
}
binary_jolt_verifier::memory_bytecode_batch_sumchecks_members!(impl_binary_stage_prover label="memory.bytecode", hosting=Some(Host::Bytecode), driver={plane=BinaryJoltPlane,},);

use binary_jolt_verifier::commitment::{BitsCommitmentScheme, Face};
use binary_jolt_verifier::proof::{BatchProof, BytecodeAddressValues, StaticColumns};
use binary_jolt_verifier::stages::memory::bytecode::verify::{
    self, BigintLaneClaims, Inputs, Output,
};
use binary_jolt_verifier::stages::memory::read::Output as MemoryReadBatchOutput;
use binary_jolt_verifier::stages::memory::value::Output as MemoryValueBatchOutput;
use binary_jolt_verifier::stages::router::cycles::Output as RouterCyclesBatchOutput;
use binary_jolt_verifier::stages::router::slots::Output as RouterSlotsBatchOutput;
use binary_jolt_verifier::statement::CheckedInputs;
use binary_jolt_verifier::transcript::static_columns;
use binary_jolt_verifier::transcript::PreparedTranscript;
use jolt_sumcheck::{SequentialRounds, SumcheckRecorder};
use jolt_transcript::FieldTranscript;

/// Proves batch `memory.bytecode` from verified earlier outputs at low-variable-first points.
/// Checked entry and final PCs enter the same member construction used by the verifier.
pub fn prove<
    D: DigitWord,
    S: BitsCommitmentScheme,
    T: FieldTranscript<F128> + PreparedTranscript,
>(
    checked: &CheckedInputs<'_, S>,
    kernels: &mut KernelContext<
        '_,
        F128,
        BinaryJoltBackend<F128, D>,
        BinaryJoltPlane,
        BinaryProofState<D>,
    >,
    transcript: &mut T,
    router_slots: &RouterSlotsBatchOutput,
    router_cycles: &RouterCyclesBatchOutput,
    memory_read: &MemoryReadBatchOutput,
    memory_value: &MemoryValueBatchOutput,
) -> Result<(BatchProof<BytecodeAddressValues>, Output), BinaryJoltProverError> {
    prove_hosting(
        checked,
        kernels,
        transcript,
        router_slots,
        router_cycles,
        memory_read,
        memory_value,
        |_, _| Ok(()),
    )
}

/// Proves this batch with `host` run after the native coefficient challenges and
/// before the input claims, where the RV64M families draw their record
/// coefficient vector and queue their `RecordCheck` members. The members'
/// outcomes are published under `memory.bytecode`.
#[expect(
    clippy::too_many_arguments,
    reason = "the driver receives its context, four upstream outputs and the host hook"
)]
pub fn prove_hosting<
    D: DigitWord,
    S: BitsCommitmentScheme,
    T: FieldTranscript<F128> + PreparedTranscript,
>(
    checked: &CheckedInputs<'_, S>,
    kernels: &mut KernelContext<
        '_,
        F128,
        BinaryJoltBackend<F128, D>,
        BinaryJoltPlane,
        BinaryProofState<D>,
    >,
    transcript: &mut T,
    router_slots: &RouterSlotsBatchOutput,
    router_cycles: &RouterCyclesBatchOutput,
    memory_read: &MemoryReadBatchOutput,
    memory_value: &MemoryValueBatchOutput,
    host: impl FnOnce(
        &mut T,
        &mut KernelContext<
            '_,
            F128,
            BinaryJoltBackend<F128, D>,
            BinaryJoltPlane,
            BinaryProofState<D>,
        >,
    ) -> Result<(), BinaryJoltProverError>,
) -> Result<(BatchProof<BytecodeAddressValues>, Output), BinaryJoltProverError> {
    prove_hosting_with_bigint(
        checked,
        kernels,
        transcript,
        router_slots,
        router_cycles,
        memory_read,
        memory_value,
        None,
        host,
    )
}

/// The same native batch with the bigint lane inputs at its cycle point.
#[expect(
    clippy::too_many_arguments,
    reason = "native upstream claims, bigint lanes and hosting hook"
)]
pub fn prove_hosting_with_bigint<
    D: DigitWord,
    S: BitsCommitmentScheme,
    T: FieldTranscript<F128> + PreparedTranscript,
>(
    checked: &CheckedInputs<'_, S>,
    kernels: &mut KernelContext<
        '_,
        F128,
        BinaryJoltBackend<F128, D>,
        BinaryJoltPlane,
        BinaryProofState<D>,
    >,
    transcript: &mut T,
    router_slots: &RouterSlotsBatchOutput,
    router_cycles: &RouterCyclesBatchOutput,
    memory_read: &MemoryReadBatchOutput,
    memory_value: &MemoryValueBatchOutput,
    bigint_lanes: Option<BigintLaneClaims>,
    host: impl FnOnce(
        &mut T,
        &mut KernelContext<
            '_,
            F128,
            BinaryJoltBackend<F128, D>,
            BinaryJoltPlane,
            BinaryProofState<D>,
        >,
    ) -> Result<(), BinaryJoltProverError>,
) -> Result<(BatchProof<BytecodeAddressValues>, Output), BinaryJoltProverError> {
    let inputs = verify::from_upstream(
        checked,
        router_slots,
        router_cycles,
        memory_read,
        memory_value,
        bigint_lanes,
    )?;
    let (rounds, output) = run(
        checked,
        kernels,
        transcript,
        inputs,
        |transcript, kernels, committed| {
            host(transcript, kernels)?;
            let recorder = ClaimRecorder::derived_inputs();
            Ok(if committed {
                recorder
            } else {
                recorder.skip_outputs(1..1 + SHEET_COLUMNS)
            })
        },
    )?;
    let values = BytecodeAddressValues {
        address_claim: output.claims.bytecode_read_address.address_claim,
        columns: output
            .face_claim()
            .map(|face| StaticColumns(face.columns.to_vec())),
    };
    Ok((BatchProof { rounds, values }, output))
}

/// The hosted prelude sends record addresses after their protected draws.
/// The verifier derives public columns from the program and the address point.
pub fn prove_stream<B: ?Sized, D: DigitWord, S: BitsCommitmentScheme, T: PreparedTranscript>(
    checked: &CheckedInputs<'_, S>,
    kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
    (transcript, wire): (&mut T, &mut Wire),
    inputs: MemoryBytecodeInputs<'_>,
    host: impl FnOnce(
        &mut T,
        &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
        &mut Wire,
    ) -> Result<(), BinaryJoltProverError>,
) -> Result<Output, BinaryJoltProverError>
where
    MemoryBytecodeBatchSumchecks<F128>: StageProver<F128, B, BinaryProofState<D>>,
{
    let inputs = verify::from_upstream(
        checked,
        inputs.router_slots,
        inputs.router_cycles,
        inputs.memory_read,
        inputs.memory_value,
        inputs.bigint_lanes,
    )?;
    let (_, output) = run(
        checked,
        kernels,
        transcript,
        inputs,
        move |transcript, kernels, committed| {
            host(transcript, kernels, wire)?;
            let recorder = StreamRecorder::new(wire, "memory.bytecode").derived_inputs();
            Ok(if committed {
                recorder
            } else {
                recorder.skip_outputs(1..1 + SHEET_COLUMNS)
            })
        },
    )?;
    Ok(output)
}

fn run<
    B: ?Sized,
    D: DigitWord,
    S: BitsCommitmentScheme,
    T: PreparedTranscript,
    R: SumcheckRecorder<F128>,
>(
    checked: &CheckedInputs<'_, S>,
    kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
    transcript: &mut T,
    Inputs {
        batch,
        claims,
        points,
    }: Inputs,
    host: impl FnOnce(
        &mut T,
        &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
        bool,
    ) -> Result<R, BinaryJoltProverError>,
) -> Result<(R::Proof, Output), BinaryJoltProverError>
where
    MemoryBytecodeBatchSumchecks<F128>: StageProver<F128, B, BinaryProofState<D>>,
{
    verify::check_public_halt(checked, &batch)?;
    let challenges = batch
        .draw_challenges(transcript)
        .map_err(BinaryJoltVerifierError::from)?;
    let committed = checked.preprocessing().key().is_some();
    let recorder = host(transcript, kernels, committed)?;
    let self_checks = kernels.session().prover_self_checks();
    // The ordinary driver keeps grinding on the host. Its hosted recorder
    // collects the ready certificate members in one device call.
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
    let column_point = committed
        .then(|| static_columns(transcript, Face::Bytecode))
        .transpose()
        .map_err(BinaryJoltVerifierError::from)?;
    let output = verify::finish(
        checked,
        &batch,
        proved.output_claims,
        proved.output_points,
        &challenges,
        column_point,
    )?;
    Ok((proved.recorded.proof, output))
}

binary_jolt_verifier::memory_bytecode_batch_sumchecks_members!(delegate_kernels stage=memory_bytecode,);
