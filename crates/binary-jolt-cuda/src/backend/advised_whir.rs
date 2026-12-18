//! Run commitments on CUDA and leave instruction-dependent proof stages on the host.

use binary_jolt_prover::prover::CpuBackend;
use binary_jolt_verifier::admission::descriptor::rows::RV64IM_ZICCLSM_XKECCAK;
use jolt_field::F128;

use super::{
    device, program_port_capability, scheme, AdviceCommitmentState, AdviceReductionProof,
    AdviceReductionRequest, AdviceRegion, Arc, BatchProof, BinaryJoltProverError,
    BinaryWitnessView, BitsCommitmentProver, BitsCommitmentScheme, BitsOpening, Bytecode,
    CapabilityMiss, CheckedInputs, ColumnsClaim, CommitExecution, Configuration,
    ContinuationSnapshots, CpuKernels, CudaOracle, CudaResidentRows, CudaSession, DigitWord,
    LaneValues, Output, PcsDispatchError, PreparedTranscript, ProvingBackend, TraceCommit,
    TraceOpeningRequest, TraceRows, VectorProver, WhirCommitment, WhirOpeningProof, WireOutput,
    ROW_WORDS,
};
use crate::continuation_plan::AdvisedWhirPlan;

/// A session for an admitted, host-controlled stream. Only the commitment
/// operations delegate to the device session.
pub struct AdvisedWhirSession<'a> {
    plan: &'a AdvisedWhirPlan,
    session: CudaSession<'a>,
}

impl<'a> AdvisedWhirSession<'a> {
    pub(crate) fn new(plan: &'a AdvisedWhirPlan, session: CudaSession<'a>) -> Self {
        Self { plan, session }
    }

    pub fn device_session(&self) -> &CudaSession<'a> {
        &self.session
    }
}

impl ProvingBackend for AdvisedWhirSession<'_> {
    type Oracle<S: BitsCommitmentProver> = CudaOracle<S>;
    type Resident = CudaResidentRows;

    fn check_configuration(
        &self,
        configuration: Configuration,
    ) -> Result<(), BinaryJoltProverError> {
        if configuration != RV64IM_ZICCLSM_XKECCAK {
            return Err(device(CapabilityMiss::Configuration { configuration }));
        }
        Ok(())
    }

    fn check_program(&self, program: &Bytecode) -> Result<(), BinaryJoltProverError> {
        self.check_configuration(program.configuration())?;
        program_port_capability(program).map_err(device)
    }

    fn continuation_snapshots(&self) -> Option<&dyn ContinuationSnapshots> {
        self.session.continuation_snapshots()
    }

    fn from_host_state<S: BitsCommitmentProver>(state: S::DispatchState) -> CudaOracle<S> {
        CudaSession::from_host_state::<S>(state)
    }

    fn host_state<S: BitsCommitmentProver>(
        oracle: CudaOracle<S>,
    ) -> Result<S::DispatchState, CudaOracle<S>> {
        CudaSession::host_state::<S>(oracle)
    }

    fn commit_advice<T: PreparedTranscript>(
        &self,
        region: AdviceRegion,
        rows: &Arc<[[u64; ROW_WORDS]]>,
        transcript: &mut T,
    ) -> Result<(WhirCommitment, AdviceCommitmentState), BinaryJoltProverError> {
        self.session.commit_advice(region, rows, transcript)
    }

    fn reduce_advice<T: PreparedTranscript>(
        &self,
        state: &AdviceCommitmentState,
        request: AdviceReductionRequest<'_>,
        transcript: &mut T,
    ) -> Result<(AdviceReductionProof, ColumnsClaim), BinaryJoltProverError> {
        self.session.reduce_advice(state, request, transcript)
    }

    fn reduce_advice_stream<T: PreparedTranscript>(
        &self,
        state: &AdviceCommitmentState,
        request: AdviceReductionRequest<'_>,
        transcript: &mut T,
        wire: &mut WireOutput,
    ) -> Result<(F128, ColumnsClaim), BinaryJoltProverError> {
        self.session
            .reduce_advice_stream(state, request, transcript, wire)
    }

    fn reduce_advice_stream_for_generation<T: PreparedTranscript>(
        &self,
        state: &AdviceCommitmentState,
        expected_generation: Option<u64>,
        request: AdviceReductionRequest<'_>,
        transcript: &mut T,
        wire: &mut WireOutput,
    ) -> Result<(F128, ColumnsClaim), BinaryJoltProverError> {
        self.session.reduce_advice_stream_for_generation(
            state,
            expected_generation,
            request,
            transcript,
            wire,
        )
    }

    fn reduce_advice_for_generation<T: PreparedTranscript>(
        &self,
        state: &AdviceCommitmentState,
        expected_generation: Option<u64>,
        request: AdviceReductionRequest<'_>,
        transcript: &mut T,
    ) -> Result<(AdviceReductionProof, ColumnsClaim), BinaryJoltProverError> {
        self.session
            .reduce_advice_for_generation(state, expected_generation, request, transcript)
    }

    fn open_advice<T: PreparedTranscript>(
        &self,
        state: AdviceCommitmentState,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
    ) -> Result<WhirOpeningProof, BinaryJoltProverError> {
        self.session.open_advice(state, opening, transcript)
    }

    fn open_advice_stream<T: PreparedTranscript>(
        &self,
        state: AdviceCommitmentState,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
        wire: &mut WireOutput,
    ) -> Result<(), BinaryJoltProverError> {
        self.session
            .open_advice_stream(state, opening, transcript, wire)
    }

    fn open_advice_stream_for_generation<T: PreparedTranscript>(
        &self,
        state: AdviceCommitmentState,
        expected_generation: Option<u64>,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
        wire: &mut WireOutput,
    ) -> Result<(), BinaryJoltProverError> {
        self.session.open_advice_stream_for_generation(
            state,
            expected_generation,
            opening,
            transcript,
            wire,
        )
    }

    fn open_advice_for_generation<T: PreparedTranscript>(
        &self,
        state: AdviceCommitmentState,
        expected_generation: Option<u64>,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
    ) -> Result<WhirOpeningProof, BinaryJoltProverError> {
        self.session
            .open_advice_for_generation(state, expected_generation, opening, transcript)
    }

    fn ingress<'a, S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        rows: TraceRows<'a, CudaResidentRows>,
    ) -> Result<TraceRows<'a, CudaResidentRows>, BinaryJoltProverError> {
        self.session.track_ingress(checked, || {
            self.plan.check_cut(checked).map_err(device)?;
            self.session.bind_whir_program(checked)?;
            let staged = self
                .session
                .measure(0, || self.session.stage_ingress(rows))?;
            if matches!(staged, TraceRows::Host(_)) {
                return Err(device(CapabilityMiss::Stage { stage: "ingress" }));
            }
            Ok(staged)
        })
    }

    fn commit_trace<S: BitsCommitmentProver, T: PreparedTranscript>(
        &self,
        commit: TraceCommit<'_, S>,
        rows: TraceRows<'_, CudaResidentRows>,
        transcript: &mut T,
        execution: CommitExecution,
    ) -> Result<(S::Commitment, CudaOracle<S>), PcsDispatchError> {
        let committed = self
            .session
            .commit_trace(commit, rows, transcript, execution)?;
        if matches!(committed.1, CudaOracle::Host { .. }) {
            return Err(scheme(CapabilityMiss::Stage {
                stage: "whir.commit",
            }));
        }
        Ok(committed)
    }

    fn outer<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        witness: BinaryWitnessView<'_>,
        transcript: &mut T,
        vectors: &mut VectorProver,
    ) -> Result<(BatchProof<LaneValues>, Output), BinaryJoltProverError> {
        // The opening must match this proof scope even when the CPU proves the lanes.
        self.session
            .for_proof(checked)?
            .bind_scope(kernels.session().proof_scope())?;
        CpuBackend.outer(checked, kernels, witness, transcript, vectors)
    }

    fn outer_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        witness: BinaryWitnessView<'_>,
        transcript: &mut T,
        vectors: &mut VectorProver,
        wire: &mut WireOutput,
    ) -> Result<Output, BinaryJoltProverError> {
        self.session
            .for_proof(checked)?
            .bind_scope(kernels.session().proof_scope())?;
        CpuBackend.outer_stream(checked, kernels, witness, transcript, vectors, wire)
    }

    fn open_trace_stream<S: BitsCommitmentProver, T: PreparedTranscript>(
        &self,
        setup: &S::ProverSetup,
        oracle: CudaOracle<S>,
        request: TraceOpeningRequest<'_, '_, S>,
        transcript: &mut T,
        wire: &mut WireOutput,
    ) -> Result<(), PcsDispatchError> {
        if matches!(oracle, CudaOracle::Host { .. }) {
            return Err(scheme(CapabilityMiss::Stage { stage: "whir.open" }));
        }
        self.session
            .open_trace_stream(setup, oracle, request, transcript, wire)
    }
}
