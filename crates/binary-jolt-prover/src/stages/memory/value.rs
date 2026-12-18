//! The local batch `memory.value` driver wraps the verifier-owned batch and member order.
use crate::prover::backend::{CpuKernels, MemoryValueInputs};
use crate::recorder::{ClaimRecorder, StreamRecorder};
use binary_jolt_transcript::schedule::Output as Wire;

use crate::backend::{delegate_kernels, BinaryJoltBackend};
use crate::commitment::BitsCommitmentProver;
use crate::error::BinaryJoltProverError;
use crate::optimized::val::{RamValEvaluationPrepare, RegistersValEvaluationPrepare};
use crate::plane::{BinaryJoltPlane, BinaryWitnessView, DigitWord};
use crate::stages::StageProver;
use crate::state::BinaryProofState;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::points::PointsError;
use binary_jolt_verifier::proof::{BatchProof, ValEvaluationValues};
use binary_jolt_verifier::public::ram_init::InputEvaluation;
use binary_jolt_verifier::stages::memory::image::Output as MemoryImageBatchOutput;
use binary_jolt_verifier::stages::memory::read::verify::Output as MemoryReadBatchOutput;
use binary_jolt_verifier::stages::memory::value::val_evaluation::{
    RamValEvaluation, RegistersValEvaluation,
};
use binary_jolt_verifier::stages::memory::value::verify::{
    self, AdvisedRam, Output, SnapshotEvaluations,
};
use binary_jolt_verifier::stages::memory::value::{
    MemoryValueBatchChallenges, MemoryValueBatchInputClaims, MemoryValueBatchInputPoints,
    MemoryValueBatchOutputClaims, MemoryValueBatchOutputPoints,
};
use binary_jolt_verifier::stages::router::slots::Output as RouterSlotsBatchOutput;
use binary_jolt_verifier::statement::CheckedInputs;
use jolt_field::{JoltField, Zero, F128};
use jolt_kernels::KernelContext;
use jolt_kernels::{
    KernelError, KernelSlots, PrepareKernelWithPlane, ProverInputs, SumcheckKernel,
};
use jolt_sumcheck::{SequentialRounds, SumcheckRecorder};
use jolt_transcript::{FieldTranscript, ProverTranscript};
use rayon::prelude::{ParallelIterator, ParallelSlice};

pub use binary_jolt_verifier::stages::memory::value::MemoryValueBatchSumchecks;
#[derive(KernelSlots)]
pub struct MemoryValueBatchKernels<F: JoltField, D: DigitWord = u64> {
    pub registers_val_evaluation: Box<
        dyn PrepareKernelWithPlane<
            F,
            RegistersValEvaluation<F>,
            BinaryJoltPlane,
            BinaryProofState<D>,
        >,
    >,
    pub ram_val_evaluation: Box<
        dyn PrepareKernelWithPlane<F, RamValEvaluation<F>, BinaryJoltPlane, BinaryProofState<D>>,
    >,
}
impl<D: DigitWord> Default for MemoryValueBatchKernels<F128, D> {
    fn default() -> Self {
        Self {
            registers_val_evaluation: Box::<RegistersValEvaluationPrepare>::default(),
            ram_val_evaluation: Box::<RamValEvaluationPrepare>::default(),
        }
    }
}
binary_jolt_verifier::memory_value_batch_sumchecks_members!(impl_binary_stage_prover label="memory.value", hosting=None, driver={plane=BinaryJoltPlane, curate = |_batch, claims, _points| { Ok(claims.native_values()) },},);

/// Evaluates public RAM words with shared weights and ordered chunk reduction.
/// A one-thread pool and small inputs use the serial verifier-owned fold.
#[inline]
pub fn evaluate_words<S: BitsCommitmentProver>(
    checked: &CheckedInputs<'_, S>,
    words: &[(u64, u64)],
    a_ram: &[F128],
    r_bit: &[F128],
) -> Result<F128, PointsError> {
    let evaluation = InputEvaluation::new(checked, words.len(), a_ram, r_bit)?;
    if rayon::current_num_threads() == 1 || words.len() < 8192 {
        return evaluation.evaluate(words);
    }
    let partials: Vec<_> = words
        .par_chunks(4096)
        .map(|chunk| evaluation.evaluate(chunk))
        .collect();
    partials
        .into_iter()
        .try_fold(F128::zero(), |sum, value| value.map(|value| sum + value))
}

/// Proves update reductions from verified batches `router.slots` and `memory.read` at low-variable-first points.
/// Uses the verifier's conversion and returns the absorbed wire values with their downstream output.
pub fn prove<
    B: ?Sized,
    D: DigitWord,
    S: BitsCommitmentProver,
    T: FieldTranscript<F128> + ProverTranscript,
>(
    checked: &CheckedInputs<'_, S>,
    kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
    transcript: &mut T,
    router_slots: &RouterSlotsBatchOutput,
    memory_read: &MemoryReadBatchOutput,
    memory_image: Option<&MemoryImageBatchOutput>,
) -> Result<(BatchProof<ValEvaluationValues>, Output), BinaryJoltProverError>
where
    MemoryValueBatchSumchecks<F128>: StageProver<F128, B, BinaryProofState<D>>,
{
    prove_with_snapshots(
        checked,
        kernels,
        transcript,
        router_slots,
        memory_read,
        memory_image,
        &SnapshotEvaluations::default(),
    )
}

/// `snapshots` supplies a chunk's snapshot evaluations in place of the image
/// and final-RAM claims they replace.
pub fn prove_with_snapshots<
    B: ?Sized,
    D: DigitWord,
    S: BitsCommitmentProver,
    T: FieldTranscript<F128> + ProverTranscript,
>(
    checked: &CheckedInputs<'_, S>,
    kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
    transcript: &mut T,
    router_slots: &RouterSlotsBatchOutput,
    memory_read: &MemoryReadBatchOutput,
    memory_image: Option<&MemoryImageBatchOutput>,
    snapshots: &SnapshotEvaluations,
) -> Result<(BatchProof<ValEvaluationValues>, Output), BinaryJoltProverError>
where
    MemoryValueBatchSumchecks<F128>: StageProver<F128, B, BinaryProofState<D>>,
{
    prove_with_advice(
        checked,
        kernels,
        transcript,
        router_slots,
        memory_read,
        memory_image,
        snapshots,
        AdvisedRam::default(),
    )
}

/// [`prove_with_snapshots`] with `advice`, the genesis advice evaluation and the
/// protected read history this batch reduces.
#[expect(
    clippy::too_many_arguments,
    reason = "one argument per upstream claim source"
)]
pub fn prove_with_advice<
    B: ?Sized,
    D: DigitWord,
    S: BitsCommitmentProver,
    T: FieldTranscript<F128> + ProverTranscript,
>(
    checked: &CheckedInputs<'_, S>,
    kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
    transcript: &mut T,
    router_slots: &RouterSlotsBatchOutput,
    memory_read: &MemoryReadBatchOutput,
    memory_image: Option<&MemoryImageBatchOutput>,
    snapshots: &SnapshotEvaluations,
    advice: AdvisedRam,
) -> Result<(BatchProof<ValEvaluationValues>, Output), BinaryJoltProverError>
where
    MemoryValueBatchSumchecks<F128>: StageProver<F128, B, BinaryProofState<D>>,
{
    let (rounds, output) = run(
        checked,
        kernels,
        transcript,
        router_slots,
        memory_read,
        memory_image,
        snapshots,
        advice,
        |_| ClaimRecorder::derived_inputs(),
    )?;
    binary_jolt_verifier::stages::append_output_values(
        transcript,
        &output.claims.ram_val_evaluation.port_wa,
    );
    let values = output.claims.clone().into_wire();
    Ok((BatchProof { rounds, values }, output))
}

/// The RAM member shares Store and Inc with the register member.
pub fn prove_stream<
    D: DigitWord,
    S: BitsCommitmentProver,
    T: FieldTranscript<F128> + ProverTranscript,
>(
    checked: &CheckedInputs<'_, S>,
    kernels: &mut CpuKernels<'_, D>,
    (transcript, wire): (&mut T, &mut Wire),
    inputs: MemoryValueInputs<'_>,
) -> Result<Output, BinaryJoltProverError> {
    let recorder = StreamRecorder::new(wire, "memory.value").derived_inputs();
    let (_, output) = run(
        checked,
        kernels,
        transcript,
        inputs.router_slots,
        inputs.memory_read,
        inputs.memory_image,
        inputs.snapshots,
        inputs.advice,
        |batch| {
            let after_ram_ra =
                4 + 2 * usize::from(batch.registers_val_evaluation.has_pair_writes());
            recorder.derived_outputs(after_ram_ra..after_ram_ra + 2)
        },
    )?;
    for value in &output.claims.ram_val_evaluation.port_wa {
        wire.append("memory.value.wa", "output", &value.to_raw().to_le_bytes());
        transcript.append(value);
    }
    Ok(output)
}

#[expect(
    clippy::too_many_arguments,
    reason = "one argument per upstream claim source"
)]
fn run<
    B: ?Sized,
    R: SumcheckRecorder<F128>,
    D: DigitWord,
    S: BitsCommitmentProver,
    T: FieldTranscript<F128> + ProverTranscript,
>(
    checked: &CheckedInputs<'_, S>,
    kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
    transcript: &mut T,
    router_slots: &RouterSlotsBatchOutput,
    memory_read: &MemoryReadBatchOutput,
    memory_image: Option<&MemoryImageBatchOutput>,
    snapshots: &SnapshotEvaluations,
    advice: AdvisedRam,
    recorder: impl FnOnce(&MemoryValueBatchSumchecks<F128>) -> R,
) -> Result<(R::Proof, Output), BinaryJoltProverError>
where
    MemoryValueBatchSumchecks<F128>: StageProver<F128, B, BinaryProofState<D>>,
{
    kernels.session().ensure_native("memory.value")?;
    #[cfg(feature = "test-utils")]
    kernels
        .session()
        .preparation()
        .step_fault("value_public_ram")
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    let inputs = verify::from_upstream(
        checked,
        router_slots,
        memory_read,
        memory_image,
        snapshots,
        advice,
        evaluate_words,
    )
    .map_err(BinaryJoltVerifierError::from)?;
    let batch = inputs.batch;
    let challenges = batch
        .draw_ordered_challenges(transcript)
        .map_err(BinaryJoltVerifierError::from)?;
    let self_checks = kernels.session().prover_self_checks();
    let proved = batch.prove_with_self_checks(
        kernels,
        &mut SequentialRounds,
        &inputs.claims,
        &inputs.points,
        &challenges,
        recorder(&batch),
        transcript,
        self_checks,
    )?;
    let output = Output {
        claims: proved.output_claims,
        points: proved.output_points,
    };
    Ok((proved.recorded.proof, output))
}

impl<D: DigitWord>
    PrepareKernelWithPlane<F128, RamValEvaluation<F128>, BinaryJoltPlane, BinaryProofState<D>>
    for BinaryJoltBackend<F128, D>
{
    fn prepare_with_plane(
        &self,
        session: &mut BinaryProofState<D>,
        witness: BinaryWitnessView<'_>,
        inputs: ProverInputs<'_, F128, RamValEvaluation<F128>>,
    ) -> Result<
        Box<dyn SumcheckKernel<F128, BinaryProofState<D>, Relation = RamValEvaluation<F128>>>,
        KernelError<F128>,
    > {
        #[cfg(not(target_os = "zkvm"))]
        if !inputs.relation.ports().is_empty() {
            return super::read::ports::prepare_value(session, inputs);
        }
        self.memory_value
            .ram_val_evaluation
            .prepare_with_plane(session, witness, inputs)
    }
}

delegate_kernels! {
    stage = memory_value,
    batch = MemoryValueBatchSumchecks,
    label = "memory.value",
    aggregates = {},
    shape = members,
    members = [
        {name: registers_val_evaluation, relation: RegistersValEvaluation, presence: required},
    ]
}
