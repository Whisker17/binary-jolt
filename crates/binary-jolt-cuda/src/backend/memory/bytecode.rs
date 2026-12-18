mod records;

use std::error::Error as StdError;

use binary_jolt_arith::BitsRow;
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::plane::DigitWord;
use binary_jolt_prover::prover::backend::MemoryBytecodeInputs;
use binary_jolt_prover::prover::{CpuBackend, CpuKernels, ProvingBackend};
use binary_jolt_prover::state::{Host, ProofScope, PublishHosted, TakeHosted};
use binary_jolt_transcript::schedule::{
    replay_filtered, EndState, Failure, FieldSource, Output as WireOutput,
};
use binary_jolt_transcript::LaneKeccak;
use binary_jolt_verifier::commitment::{BitsCommitmentScheme, Face};
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::grinding::RoundBatch;
use binary_jolt_verifier::proof::{BatchProof, BytecodeAddressValues};
use binary_jolt_verifier::stages::memory::bytecode::verify::{self, Inputs, Output};
use binary_jolt_verifier::stages::memory::bytecode::{
    MemoryBytecodeBatchChallenges, MemoryBytecodeBatchOutputClaims, MemoryBytecodeBatchOutputPoints,
};
use binary_jolt_verifier::statement::{CheckedInputs, FamilyDescriptor};
use binary_jolt_verifier::transcript::{static_columns, PreparedTranscript};
use jolt_field::F128;
use jolt_transcript::{protocol_tag, ProverState};
use thiserror::Error;

pub(super) use records::RecordBytecodeLayout;

use super::CudaSession;
use crate::device::schedule::bytecode::{output_at, receipt, BytecodeJob, BytecodeLayout};
use crate::device::telemetry::{self, Phase};
use crate::device::ExpandedTrace;
use crate::CapabilityMiss;

const BATCH: &str = "memory.bytecode";

type Proof = BatchProof<BytecodeAddressValues>;
type Folded = (
    Proof,
    MemoryBytecodeBatchOutputClaims<F128>,
    MemoryBytecodeBatchOutputPoints<F128>,
);

#[derive(Debug, Error)]
enum ReceiptError {
    #[error("could not capture the bytecode batch transcript: {0:?}")]
    Capture(Failure),
    #[error("the bytecode receipt failed replay at schedule op {0}")]
    Replay(usize),
    #[error("the bytecode receipt has the wrong shape")]
    Shape,
    #[error("the bytecode verifier and replay ended at different transcripts")]
    State,
}

fn device(error: impl StdError + Send + Sync + 'static) -> BinaryJoltProverError {
    BinaryJoltProverError::Device(Box::new(error))
}

pub(super) fn replay_verifier(transcript: &ProverState<LaneKeccak>) -> ProverState<LaneKeccak> {
    let tag = const { protocol_tag(b"memory.bytecode replay") };
    let mut verifier = ProverState::<LaneKeccak>::new_with_seed(&tag.into(), &0_u64, [0; 32]);
    verifier.duplex_sponge_state = transcript.duplex_sponge_state.clone();
    verifier
}

struct ReleasePortsOnExit<'a, 'b> {
    session: &'a CudaSession<'b>,
    families: &'a FamilyDescriptor,
    proof: ProofScope,
}

impl Drop for ReleasePortsOnExit<'_, '_> {
    fn drop(&mut self) {
        self.session.release_compact_ports(self.families);
        // reduce.cycles can reuse the staged Xbigint tables immediately after bytecode.
        self.session.release_bigint_resident(self.proof);
    }
}

/// Select the driver before the native draws. A declared hosted layout
/// must complete on the device, including every queued projection.
#[expect(
    clippy::too_many_arguments,
    reason = "native and RecordCheck layouts use one batch prelude"
)]
pub(super) fn prove_bytecode<S, T, D>(
    session: &CudaSession<'_>,
    layout: Option<&BytecodeLayout>,
    records: Option<&RecordBytecodeLayout>,
    checked: &CheckedInputs<'_, S>,
    kernels: &mut CpuKernels<'_, D>,
    (transcript, out): (&mut T, &mut WireOutput),
    inputs: MemoryBytecodeInputs<'_>,
    host: impl FnOnce(
        &mut T,
        &mut CpuKernels<'_, D>,
        &mut WireOutput,
    ) -> Result<(), BinaryJoltProverError>,
) -> Result<(Output, bool), BinaryJoltProverError>
where
    S: BitsCommitmentScheme,
    T: PreparedTranscript,
    D: DigitWord,
{
    let proof = kernels.session().proof_scope();
    let _release = ReleasePortsOnExit {
        session,
        families: checked.families(),
        proof,
    };
    let bytecode = inputs.witness.bytecode();
    let hosting = checked.hosting().map_err(BinaryJoltVerifierError::from)?;
    let hosted = hosting.members(RoundBatch::Bytecode).next().is_some();
    let missing = || device(CapabilityMiss::Stage { stage: BATCH });
    let requested = layout.is_some();
    let layout = {
        let _span = tracing::info_span!("cuda.memory.bytecode.match").entered();
        match layout.filter(|layout| layout.holds_geometry(checked.log_T(), bytecode.rows().len()))
        {
            Some(layout)
                if hosted == records.is_some()
                    && transcript.device_duplex().map_err(device)?.is_some()
                    && session.with_proof_expansion(proof, |trace| {
                        Ok(trace.is_some_and(|trace| layout.holds_trace(session.context(), trace)))
                    })? =>
            {
                Some(layout)
            }
            _ => None,
        }
    };
    let Some(layout) = layout else {
        let legacy_m = checked.families().has_integer_records()
            && hosting.members(RoundBatch::Bytecode).count() == 1;
        if records.is_some() || (requested && hosted && !legacy_m) {
            return Err(missing());
        }
        session.allow_host(BATCH)?;
        let _span = tracing::info_span!("cuda.memory.bytecode.cpu", hosted).entered();
        if hosted {
            tracing::warn!("CPU bytecode selected for a shape without hosted projections");
        }
        return CpuBackend
            .memory_bytecode_stream(checked, kernels, (transcript, out), inputs, host)
            .map(|proof| (proof, false));
    };
    let (admitted, challenges) = {
        let _span = tracing::info_span!("cuda.memory.bytecode.admit").entered();
        let admitted = verify::from_upstream(
            checked,
            inputs.router_slots,
            inputs.router_cycles,
            inputs.memory_read,
            inputs.memory_value,
            inputs.bigint_lanes,
        )?;
        verify::check_public_halt(checked, &admitted.batch)?;
        let challenges = admitted
            .batch
            .draw_challenges(transcript)
            .map_err(BinaryJoltVerifierError::from)?;
        (admitted, challenges)
    };
    telemetry::phase(Phase::Drawn);
    let before_host = records.map(|_| replay_verifier(transcript.integer_prover_transcript()));
    let members = {
        let _span = tracing::info_span!("cuda.memory.bytecode.host").entered();
        host(transcript, kernels, out)?;
        kernels
            .apply_state(TakeHosted(Host::Bytecode))
            .map_err(device)?
    };
    if let Some(records) = records {
        records.validate(checked, &members)?;
    } else if !members.is_empty() {
        return Err(device(ReceiptError::Shape));
    }
    let committed = checked.preprocessing().key().is_some();
    let rows = kernels
        .session()
        .encoded_bytecode()
        .filter(|rows| rows.len() == bytecode.rows().len())
        .ok_or_else(missing)?;
    let ((_, claims, points), hosted) = session.with_proof_expansion(proof, |trace| {
        let trace = trace
            .filter(|trace| layout.holds_trace(session.context(), trace))
            .ok_or_else(missing)?;
        let job = tracing::info_span!("cuda.memory.bytecode.prepare")
            .in_scope(|| {
                let cache = trace
                    .rows()
                    .and_then(|rows| Some((rows.stream.as_deref()?, &rows.origin)));
                BytecodeJob::new_resident(
                    &admitted.batch,
                    &admitted.claims,
                    &challenges,
                    bytecode,
                    cache,
                )
            })
            .and_then(|job| job.for_program(committed))
            .map_err(device)?;
        let transcript = transcript.integer_prover_transcript();
        if let Some(records) = records {
            let (proof, point, terminals) = records.fold(
                session,
                layout,
                &job,
                (trace, rows),
                (
                    proof,
                    &inputs,
                    before_host.as_ref().ok_or_else(missing)?,
                    kernels.session().port_replay(),
                ),
                &members,
                &admitted,
                &challenges,
                (transcript, out),
                checked,
            )?;
            Ok((proof, Some((point, terminals))))
        } else {
            fold(
                session,
                layout,
                &job,
                (trace, rows),
                &admitted,
                &challenges,
                (transcript, out),
                committed,
            )
            .map(|proof| (proof, None))
        }
    })?;
    if let Some((point, terminals)) = hosted {
        let published =
            PublishHosted::from_device(Host::Bytecode, members, &point, terminals, None)
                .map_err(device)?;
        kernels.apply_state(published).map_err(device)?;
    }
    let batch = admitted.batch;
    let _span = tracing::info_span!("cuda.memory.bytecode.finish").entered();
    let column_point = committed
        .then(|| static_columns(transcript, Face::Bytecode))
        .transpose()
        .map_err(BinaryJoltVerifierError::from)?;
    let output = verify::finish(checked, &batch, claims, points, &challenges, column_point)?;
    Ok((output, true))
}

#[expect(
    clippy::too_many_arguments,
    reason = "resident graph and its transcript inputs"
)]
fn fold(
    session: &CudaSession<'_>,
    layout: &BytecodeLayout,
    job: &BytecodeJob,
    (trace, rows): (&ExpandedTrace, &[BitsRow]),
    admitted: &Inputs,
    challenges: &MemoryBytecodeBatchChallenges<F128>,
    (transcript, out): (&mut ProverState<LaneKeccak>, &mut WireOutput),
    committed: bool,
) -> Result<Folded, BinaryJoltProverError> {
    let capture = |t: &ProverState<LaneKeccak>| EndState::capture(t).map_err(ReceiptError::Capture);
    let start = capture(transcript).map_err(device)?;
    let uploaded = {
        let _span = tracing::info_span!("cuda.memory.bytecode.upload").entered();
        layout
            .upload_resident(job, session.context(), trace, rows, false)
            .map_err(device)?
    };
    let run = {
        let _span = tracing::info_span!("cuda.memory.bytecode.run").entered();
        uploaded.run(&start).map_err(device)?
    };
    let _span = tracing::info_span!("cuda.memory.bytecode.replay").entered();
    let mut verifier = replay_verifier(transcript);
    let wire = run
        .records
        .rounds
        .iter()
        .flat_map(|m| m.compressed.iter().copied())
        .collect::<Vec<_>>();
    let mut first = true;
    let reduced = replay_filtered(
        job.plan().canonical(),
        transcript,
        &mut job.values(),
        &run,
        &wire,
        |slot, _| output_at(job.plan(), &run.records.computed, slot).ok_or(Failure::UnsetValue),
        (out, |source, _| {
            source == FieldSource::Computed && (committed || std::mem::take(&mut first))
        }),
    )
    .map_err(|err| device(ReceiptError::Replay(err.0.op_index)))?
    .ok_or_else(|| device(ReceiptError::Shape))?;
    let (proof, claims, _) =
        receipt(&run, &reduced.point, committed).ok_or_else(|| device(ReceiptError::Shape))?;
    let (points, _) = admitted.batch.verify_hosted(
        &admitted.claims,
        &admitted.points,
        challenges,
        &claims,
        &proof.rounds,
        &[],
        &mut verifier,
        if committed {
            &run.records.computed
        } else {
            &run.records.computed[..1]
        },
    )?;
    if capture(transcript).map_err(device)? != capture(&verifier).map_err(device)? {
        return Err(device(ReceiptError::State));
    }
    Ok((proof, claims, points))
}
