//! The proving backend, which places each batch that has a device implementation.

use super::advice;
pub use super::advice::{AdviceCommitmentState, AdviceReductionRequest, ResidentAdviceCommitment};
#[cfg(not(target_os = "zkvm"))]
use super::bigint::SharedKeccakDriver;
use super::bigint::{ResidentBigintBridge, ResidentBigintRun};
use crate::backend::BinaryJoltBackend;
use crate::bitz::auxiliary;
use crate::bitz::front::{error, shape};
pub use crate::bitz::front::{
    AuxiliaryCommitted, BitzAuxiliaryState, FrontTicket, FrontTicketKey, FrontTicketMeta,
    IntegerRun, IntegerSlot,
};
use crate::bitz::piop::BigintRows;
use crate::commitment::{BitsCommitmentProver, CommitExecution, PcsDispatchError};
use crate::continuation::ContinuationSnapshots;
use crate::error::BinaryJoltProverError;
use crate::family::{FamilyWitness, ResidentBigintSource};
use crate::plane::{
    BinaryJoltPlane, BinaryJoltWitness, BinaryWitnessView, CompactIngressInputs, CycleReader,
    DigitWord,
};
pub use crate::stages::hosted::device::*;
pub use crate::stages::hosted::{HostedOutcome, HostedProver, HostedRecording};
#[cfg(not(target_os = "zkvm"))]
pub use crate::stages::link::keccak::{
    framework::KeccakChain,
    port_link::{prove_link_shards, prove_link_shards_stream, PortPartition},
    KeccakProverError,
};
pub use crate::stages::memory::read::{prepare_memory_read, PreparedMemoryRead};
pub use crate::stages::router::cycles::{prepare_router_cycles, LinkWitness, PreparedRouterCycles};
use crate::stages::{
    memory::{
        bytecode as memory_bytecode, image as memory_image, read as memory_read,
        value as memory_value,
    },
    reduce::cycles as reduce_cycles,
    router::{cycles as router_cycles, slots as router_slots},
    spartan::lane as spartan_outer,
};
use crate::state::{BinaryProofState, ProofScope};
pub use crate::state::{Host, HostMembers, MemberGroup, PublishHosted, RestoreHosted, TakeHosted};
use binary_jolt_arith::family::segments::Rect;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::{BitsRow, Bytecode, Configuration, ROW_WORDS};
#[cfg(not(target_os = "zkvm"))]
use binary_jolt_kernels::memory::RamPortEvents;
use binary_jolt_transcript::schedule::Output;
use binary_jolt_verifier::advice::{reduction::AdviceReductionProof, AdviceError, AdviceRegion};
use binary_jolt_verifier::bitz::auxiliary::AuxSource;
#[cfg(not(target_os = "zkvm"))]
use binary_jolt_verifier::bitz::bridge::ports::OwnedPortPrefix;
use binary_jolt_verifier::bitz::leaves::NormalizedLeaves;
use binary_jolt_verifier::bitz::piop::{BigintCounts, BIGINT_CLASSES};
use binary_jolt_verifier::commitment::{
    BitsCommitmentScheme, BitsGeometry, BitsOpening, StaticOpening,
};
use binary_jolt_verifier::continuation::{Continuation, Role};
use binary_jolt_verifier::grinding::VectorChallenges;
use binary_jolt_verifier::grinding::VectorProver;
use binary_jolt_verifier::hash_suite::HashSuite;
use binary_jolt_verifier::program::Program;
pub use binary_jolt_verifier::proof::{
    BatchProof, BitsColumns, BytecodeAddressValues, ImageBatchProof, ReadCheckingValues,
    RouterCycleValues, RouterFoldValues, ValEvaluationValues,
};
use binary_jolt_verifier::snapshot::SnapshotIdentity;
pub use binary_jolt_verifier::stages::hosted::{HostSchedule, PrefixExit};
#[cfg(not(target_os = "zkvm"))]
pub use binary_jolt_verifier::stages::link::{
    keccak::{Proof as KeccakNativeProof, RoutedClaims, Routing, SplitTargets},
    keccak_port::{
        link::{EarlyLink, LinkGeometry},
        KeccakPortRecord, KeccakPortShape,
    },
};
use binary_jolt_verifier::stages::reduce::cycles::columns::ColumnsClaim;
use binary_jolt_verifier::stages::reduce::cycles::family::FamilyMember;
pub use binary_jolt_verifier::stages::{
    memory::{
        bytecode::{verify::BigintLaneClaims, Output as MemoryBytecodeBatchOutput},
        image::Output as MemoryImageBatchOutput,
        read::{ports::RamMemoryRead, Output as MemoryReadBatchOutput},
        value::{
            verify::{AdvisedRam, SnapshotEvaluations},
            Output as MemoryValueBatchOutput,
        },
    },
    reduce::cycles::{
        bits_reduction::BitsColumnClaim, family::TensorClaim, Output as ReduceCyclesBatchOutput,
    },
    router::{cycles::Output as RouterCyclesBatchOutput, slots::Output as RouterSlotsBatchOutput},
    spartan::lane::{verify::LaneValues, Output as SpartanOuterBatchOutput},
};
use binary_jolt_verifier::statement::CheckedInputs;
use binary_jolt_verifier::transcript::{statement_digest, PreparedTranscript};
use binary_jolt_verifier::whir::params::TraceOpening;
use binary_jolt_verifier::whir::wire::{WhirCommitment, WhirOpeningProof};
use jolt_field::F128;
use jolt_kernels::KernelContext;
use std::any::Any;
use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::io::{Error as IoError, ErrorKind};
use std::sync::Arc;

mod inputs;
pub use inputs::*;

/// Places each batch that has a device implementation.
///
/// Each method's default body runs the batch's CPU stage, and [`CpuBackend`]
/// keeps every default. A device backend overrides exactly the batches it
/// implements, so the backend type fixes each batch's placement at compile
/// time. A method advances `transcript` past its batch and returns the batch's
/// wire and output.
///
/// A device stage takes its hosted queue with `TakeHosted` after its prelude
/// and host callback (when present). It records the scheduled rounds and
/// publishes `PublishHosted::from_device` at the batch boundary.
pub trait ProvingBackend {
    /// Checks configuration support before any proof work on the device.
    fn check_configuration(&self, _: Configuration) -> Result<(), BinaryJoltProverError> {
        Ok(())
    }

    /// Checks the static program once before a stream commits advice or snapshots.
    fn check_program(&self, program: &Bytecode) -> Result<(), BinaryJoltProverError> {
        self.check_configuration(program.configuration())
    }

    /// Provides snapshot commitment and column evaluation for a continuation stream.
    fn continuation_snapshots(&self) -> Option<&dyn ContinuationSnapshots> {
        None
    }

    /// The trace commitment state carried from [`Self::commit_trace`] to
    /// [`Self::open_trace_stream`]. The CPU carries the scheme's dispatch state; a
    /// device backend carries its device-resident oracle, or the dispatch
    /// state when it committed on the CPU.
    type Oracle<S: BitsCommitmentProver>;

    /// The token [`Self::ingress`] returns with device-resident rows, which
    /// ties them to the backend that staged them.
    type Resident;

    /// The oracle of a trace that the scheme committed on the CPU.
    fn from_host_state<S: BitsCommitmentProver>(state: S::DispatchState) -> Self::Oracle<S>;

    /// The scheme's dispatch state when the CPU committed the trace, or the
    /// device-resident oracle unchanged.
    fn host_state<S: BitsCommitmentProver>(
        oracle: Self::Oracle<S>,
    ) -> Result<S::DispatchState, Self::Oracle<S>>;

    /// Commits the packed advice once and retains the genesis oracle.
    fn commit_advice<T: PreparedTranscript>(
        &self,
        region: AdviceRegion,
        rows: &Arc<[[u64; ROW_WORDS]]>,
        transcript: &mut T,
    ) -> Result<(WhirCommitment, AdviceCommitmentState), BinaryJoltProverError> {
        Ok(advice::commit(region, rows, transcript)?)
    }

    /// Reduces the genesis advice evaluation to the committed columns.
    fn reduce_advice<T: PreparedTranscript>(
        &self,
        state: &AdviceCommitmentState,
        request: AdviceReductionRequest<'_>,
        transcript: &mut T,
    ) -> Result<(AdviceReductionProof, ColumnsClaim), BinaryJoltProverError> {
        Ok(advice::reduce(state, request, transcript)?)
    }

    fn reduce_advice_stream<T: PreparedTranscript>(
        &self,
        state: &AdviceCommitmentState,
        request: AdviceReductionRequest<'_>,
        transcript: &mut T,
        wire: &mut Output,
    ) -> Result<(F128, ColumnsClaim), BinaryJoltProverError> {
        Ok(advice::reduce_stream(state, request, transcript, wire)?)
    }

    fn reduce_advice_stream_for_generation<T: PreparedTranscript>(
        &self,
        state: &AdviceCommitmentState,
        expected_generation: Option<u64>,
        request: AdviceReductionRequest<'_>,
        transcript: &mut T,
        wire: &mut Output,
    ) -> Result<(F128, ColumnsClaim), BinaryJoltProverError> {
        if expected_generation.is_some() {
            return Err(AdviceError::Identity.into());
        }
        self.reduce_advice_stream(state, request, transcript, wire)
    }

    /// Reduces genesis advice while enforcing the wrapper's expected resident
    /// generation when present.
    fn reduce_advice_for_generation<T: PreparedTranscript>(
        &self,
        state: &AdviceCommitmentState,
        expected_generation: Option<u64>,
        request: AdviceReductionRequest<'_>,
        transcript: &mut T,
    ) -> Result<(AdviceReductionProof, ColumnsClaim), BinaryJoltProverError> {
        let _ = expected_generation;
        self.reduce_advice(state, request, transcript)
    }

    /// Opens the advice oracle at the reduced genesis claim.
    fn open_advice<T: PreparedTranscript>(
        &self,
        state: AdviceCommitmentState,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
    ) -> Result<WhirOpeningProof, BinaryJoltProverError> {
        Ok(advice::open_committed(state, opening, transcript)?)
    }

    fn open_advice_stream<T: PreparedTranscript>(
        &self,
        state: AdviceCommitmentState,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
        wire: &mut Output,
    ) -> Result<(), BinaryJoltProverError> {
        Ok(advice::open_committed_stream(
            state, opening, transcript, wire,
        )?)
    }

    fn open_advice_stream_for_generation<T: PreparedTranscript>(
        &self,
        state: AdviceCommitmentState,
        expected_generation: Option<u64>,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
        wire: &mut Output,
    ) -> Result<(), BinaryJoltProverError> {
        if expected_generation.is_some() {
            return Err(AdviceError::Identity.into());
        }
        self.open_advice_stream(state, opening, transcript, wire)
    }

    /// Opens the advice oracle while enforcing the wrapper's expected resident
    /// generation when present.
    fn open_advice_for_generation<T: PreparedTranscript>(
        &self,
        state: AdviceCommitmentState,
        expected_generation: Option<u64>,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
    ) -> Result<WhirOpeningProof, BinaryJoltProverError> {
        let _ = expected_generation;
        self.open_advice(state, opening, transcript)
    }

    /// Prepares a cut directly on device from an opaque [`SourceTicket`] without
    /// constructing host witness rows. The default refuses with a typed error
    /// and never falls back to CPU witness construction.
    fn prepare_resident_source(
        &self,
        _ticket: SourceTicket,
    ) -> Result<ResidentRowHandle, BinaryJoltProverError> {
        Err(BinaryJoltProverError::Device(Box::new(IoError::new(
            ErrorKind::Unsupported,
            "the proving backend does not support resident source preparation",
        ))))
    }

    /// Returns `true` when this backend provides device-resident K2 headers for
    /// `proof` (via Stage A replay or pre-attached device headers) so host
    /// `KeccakChain::bound_headers` reconstruction is skipped.
    fn has_resident_k2_headers<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        proof: ProofScope,
    ) -> bool {
        let _ = (checked, proof);
        false
    }

    /// Returns `true` when this backend lowers hosted port families symbolically
    /// on device (reading device-resident Z2 history or `port_emit` compact
    /// scatter buffers and device `Prefix` tables), skipping host port record
    /// scans and host pushed-weight table construction.
    fn has_resident_ports<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        proof: ProofScope,
    ) -> bool {
        let _ = (checked, proof);
        false
    }

    /// Returns `true` when `memory.read` runs on device from the compact
    /// `PortPrefix` and never falls back to CPU `RamMemoryRead::words`.
    fn uses_device_memory_prefix<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        proof: ProofScope,
    ) -> bool {
        let _ = (checked, proof);
        false
    }

    /// Returns each placed partition's address share and live count in verifier order.
    #[cfg(not(target_os = "zkvm"))]
    fn resident_k2_addresses<S: BitsCommitmentScheme>(
        &self,
        _checked: &CheckedInputs<'_, S>,
        _proof: ProofScope,
        _links: &[EarlyLink<'_>],
    ) -> Result<Option<Vec<(F128, usize)>>, BinaryJoltProverError> {
        Ok(None)
    }

    /// Lets a device expand the committed rows once for both BitZ and the outer batch.
    fn prepare_integer_trace<D: DigitWord>(
        &self,
        _kernels: &CpuKernels<'_, D>,
        _witness: BinaryWitnessView<'_>,
    ) -> Result<(), BinaryJoltProverError> {
        Ok(())
    }

    /// Lets a device prepare immutable Outer inputs alongside the preceding proof.
    fn with_outer_preparation<S: BitsCommitmentScheme, R>(
        &self,
        _checked: &CheckedInputs<'_, S>,
        _proof: ProofScope,
        _witness: BinaryWitnessView<'_>,
        prove: impl FnOnce() -> Result<R, BinaryJoltProverError>,
    ) -> Result<R, BinaryJoltProverError> {
        prove()
    }

    /// Proves BitZ arithmetic after trace commitment, advancing the shared
    /// transcript to the bound source splits. The returned run carries the
    /// normalized leaves and any auxiliary commitment for the later batches.
    /// Pass `checked` to [`IntegerRun::from_arithmetic`] to retain the admitted
    /// auxiliary root shape. The closing hooks fill in the auxiliary proof.
    ///
    /// An override can delegate inputs it does not accelerate to
    /// `CpuBackend.prove_bitz` before consuming the witness or advancing the transcript.
    fn prove_bitz<S: BitsCommitmentScheme, T: PreparedTranscript>(
        &self,
        checked: &CheckedInputs<'_, S>,
        input: BitzInput<'_>,
        transcript: &mut T,
    ) -> Result<IntegerRun, BinaryJoltProverError> {
        match input {
            BitzInput::Prepared(slot) => IntegerRun::prove_with_backend(
                slot,
                checked.prepared_integer()?,
                self,
                transcript,
                #[cfg(not(target_os = "zkvm"))]
                None,
            ),
            BitzInput::Bigint { rows, witness } => {
                let rows = rows.try_into().map_err(|_| shape())?;
                IntegerRun::prove_bigint_with_backend(
                    checked,
                    rows,
                    witness,
                    self,
                    transcript,
                    #[cfg(not(target_os = "zkvm"))]
                    None,
                )
            }
            #[cfg(not(target_os = "zkvm"))]
            BitzInput::Shared(adapter) => adapter.prove_cpu(checked, self, transcript, None),
        }
    }

    fn prove_bitz_stream<S: BitsCommitmentScheme, T: PreparedTranscript>(
        &self,
        checked: &CheckedInputs<'_, S>,
        input: BitzInput<'_>,
        transcript: &mut T,
        wire: &mut Output,
    ) -> Result<IntegerRun, BinaryJoltProverError> {
        match input {
            BitzInput::Prepared(slot) => IntegerRun::prove_with_backend_stream(
                slot,
                checked.prepared_integer()?,
                self,
                transcript,
                Some(wire),
                #[cfg(not(target_os = "zkvm"))]
                None,
            ),
            BitzInput::Bigint { rows, witness } => {
                let rows = rows.try_into().map_err(|_| shape())?;
                IntegerRun::prove_bigint_with_backend_stream(
                    checked,
                    rows,
                    witness,
                    self,
                    transcript,
                    Some(wire),
                    #[cfg(not(target_os = "zkvm"))]
                    None,
                )
            }
            #[cfg(not(target_os = "zkvm"))]
            BitzInput::Shared(adapter) => adapter.prove_cpu(checked, self, transcript, Some(wire)),
        }
    }

    /// Prepares device-resident bigint execution (installing or validating the
    /// backend's per-proof strict binding) before `BigintSchedule::prepare`.
    fn prepare_bigint_resident<S: BitsCommitmentScheme, T: PreparedTranscript>(
        &self,
        _checked: &CheckedInputs<'_, S>,
        _proof: ProofScope,
        _active_cycles: usize,
        _family: Option<&FamilyWitness>,
        _transcript: &mut T,
    ) -> Result<(), BinaryJoltProverError> {
        Ok(())
    }

    /// Optionally promotes a host-staged [`FamilyWitness`] Xbigint source into a
    /// device-resident [`ResidentBigintSource`] when the backend stages resident
    /// Xbigint views on device. Default returns `Ok(None)` (CPU keeps host source).
    fn promote_bigint_resident<S: BitsCommitmentScheme>(
        &self,
        _checked: &CheckedInputs<'_, S>,
        _proof: ProofScope,
        _family: &FamilyWitness,
    ) -> Result<Option<ResidentBigintSource>, BinaryJoltProverError> {
        Ok(None)
    }

    /// Retires this proof's staged bigint resources on exit, including aborts
    /// before bytecode. Backends that release at last use must tolerate a repeat.
    fn release_bigint_resident(&self, _proof: ProofScope) {}

    /// Proves or consumes resident bigint arithmetic on the active backend.
    fn prove_bigint_resident<S: BitsCommitmentScheme, T: PreparedTranscript>(
        &self,
        checked: &CheckedInputs<'_, S>,
        bridge: &dyn ResidentBigintBridge,
        transcript: &mut T,
        vectors: &mut VectorProver,
        #[cfg(not(target_os = "zkvm"))] keccak: Option<&mut dyn SharedKeccakDriver>,
        wire: &mut Output,
    ) -> Result<IntegerRun, BinaryJoltProverError> {
        let run = bridge.prove_arithmetic(
            checked.families(),
            transcript.integer_prover_transcript(),
            vectors,
        )?;
        run.validate_front(checked.bigint_plan(), checked.bigint_auxiliary())?;
        run.send_component(wire)?;
        #[cfg(not(target_os = "zkvm"))]
        if let Some(driver) = keccak {
            bridge.drive_shared_keccak(
                checked.families(),
                driver,
                transcript.integer_prover_transcript(),
            )?;
        }
        Ok(run)
    }

    /// Records a completed shared-Keccak K6 split before bigint registration
    /// on `SharedKeccak` routes.
    fn record_shared_keccak_split<S: BitsCommitmentScheme>(
        &self,
        _checked: &CheckedInputs<'_, S>,
        _vector_draws: usize,
        _proof_fields: usize,
    ) -> Result<(), BinaryJoltProverError> {
        Ok(())
    }

    /// Checks whether host bigint registration is allowed before `Run::register`.
    fn check_host_bigint_registration<S: BitsCommitmentScheme>(
        &self,
        _checked: &CheckedInputs<'_, S>,
    ) -> Result<(), BinaryJoltProverError> {
        Ok(())
    }

    /// Registers resident bigint records after arithmetic completes and before
    /// `bind_placed_outer` binds any deferred sparse prologue.
    fn register_bigint_resident<S: BitsCommitmentScheme, T: PreparedTranscript>(
        &self,
        checked: &CheckedInputs<'_, S>,
        bridge: &dyn ResidentBigintBridge,
        normalized: &NormalizedLeaves,
        transcript: &mut T,
        vectors: &mut VectorProver,
    ) -> Result<Box<dyn ResidentBigintRun>, BinaryJoltProverError> {
        bridge.register(
            checked.families(),
            normalized,
            transcript.integer_prover_transcript(),
            vectors,
        )
    }

    /// Binds any deferred resident sparse prologue after X registration
    /// completes and before `outer` draws its challenges.
    fn bind_placed_outer<S: BitsCommitmentScheme, T: PreparedTranscript>(
        &self,
        _checked: &CheckedInputs<'_, S>,
        run: IntegerRun,
        _transcript: &mut T,
    ) -> Result<IntegerRun, BinaryJoltProverError> {
        Ok(run)
    }
    /// Binds and commits the completed auxiliary rows before the exponent proof.
    fn commit_bitz_auxiliary<T: PreparedTranscript>(
        &self,
        source: &AuxSource,
        rows: Arc<[[u64; 4]]>,
        transcript: &mut T,
    ) -> Result<AuxiliaryCommitted, BinaryJoltProverError> {
        let (bytes, committed) =
            auxiliary::commit(source.clone(), rows, transcript).map_err(error)?;
        Ok(AuxiliaryCommitted::Cpu(bytes, Box::new(committed)))
    }

    /// Opens a device auxiliary root at the claim produced by the CPU outer.
    /// The hook absorbs the auxiliary opening tag and returns the encoded WHIR opening.
    fn open_bitz_auxiliary<T: PreparedTranscript>(
        &self,
        _state: BitzAuxiliaryState,
        _claim: &ColumnsClaim,
        _transcript: &mut T,
    ) -> Result<Vec<u8>, BinaryJoltProverError> {
        Err(BinaryJoltProverError::Device(Box::new(IoError::new(
            ErrorKind::Unsupported,
            "the proving backend does not support device BitZ auxiliary opening",
        ))))
    }

    /// Prepares replay under the scope the batch kernels will use. Only a host
    /// source returns `None`. A consumed or invalid replay ticket must fail.
    fn prepare_batch_replay<S: BitsCommitmentScheme>(
        &self,
        _checked: &CheckedInputs<'_, S>,
        _proof: ProofScope,
        _witness: BinaryWitnessView<'_>,
        _rows: &Arc<[BitsRow]>,
    ) -> Result<Option<ResidentRowHandle>, BinaryJoltProverError> {
        Ok(None)
    }

    fn open_bitz_auxiliary_stream<T: PreparedTranscript>(
        &self,
        _state: BitzAuxiliaryState,
        _claim: &ColumnsClaim,
        _transcript: &mut T,
        _wire: &mut Output,
    ) -> Result<(), BinaryJoltProverError> {
        Err(BinaryJoltProverError::Device(Box::new(IoError::new(
            ErrorKind::Unsupported,
            "the proving backend does not support device BitZ auxiliary opening",
        ))))
    }

    /// Brings the admitted trace's committed rows into the proof before the
    /// commit. CPU rows are already host-resident and pass through unchanged.
    fn ingress<'a, S: BitsCommitmentScheme>(
        &self,
        _checked: &CheckedInputs<'_, S>,
        rows: TraceRows<'a, Self::Resident>,
    ) -> Result<TraceRows<'a, Self::Resident>, BinaryJoltProverError> {
        Ok(rows)
    }

    /// Brings the admitted trace's committed rows into the proof before the
    /// commit, optionally expanding native rows on device from `compact` and
    /// overlaying family `rects`. The default delegates to [`Self::ingress`].
    fn ingress_compact<'a, S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        rows: TraceRows<'a, Self::Resident>,
        _compact: Option<CompactIngressInputs<'_>>,
        _rects: &[Rect],
    ) -> Result<TraceRows<'a, Self::Resident>, BinaryJoltProverError> {
        self.ingress(checked, rows)
    }

    /// Stages and commits a compact host trace, optionally overlapping host
    /// expansion prebuild with the device commit when not prepared ahead of the cut.
    #[expect(
        clippy::too_many_arguments,
        reason = "forwards checked inputs, commit setup, compact rows, reader, and transcript"
    )]
    fn ingress_and_commit_compact<S: BitsCommitmentProver, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        commit: TraceCommit<'_, S>,
        rows: &Arc<[BitsRow]>,
        compact: Option<CompactIngressInputs<'_>>,
        rects: &[Rect],
        reader: Option<CycleReader<'_, D>>,
        transcript: &mut T,
        execution: CommitExecution,
    ) -> Result<(S::Commitment, Self::Oracle<S>), PcsDispatchError> {
        let _ = reader;
        let staged = self
            .ingress_compact(checked, TraceRows::Host(rows), compact, rects)
            .map_err(|error| PcsDispatchError::Scheme(Box::new(error)))?;
        self.commit_trace(commit, staged, transcript, execution)
    }

    /// Commits device-resident rows owned by [`ResidentRowHandle`] without
    /// touching host `BitsRow` memory or comparing a host pointer. The default
    /// refuses with [`PcsDispatchError::MissingResidentLease`] before any write.
    fn commit_resident_trace<S: BitsCommitmentProver, T: PreparedTranscript>(
        &self,
        _commit: TraceCommit<'_, S>,
        _rows: ResidentRowHandle,
        _transcript: &mut T,
    ) -> Result<(S::Commitment, Self::Oracle<S>), PcsDispatchError> {
        Err(PcsDispatchError::MissingResidentLease)
    }

    /// Commits the trace rows that [`Self::ingress`] returned, absorbing the
    /// scheme's commitment messages, and retains the oracle for the opening.
    fn commit_trace<S: BitsCommitmentProver, T: PreparedTranscript>(
        &self,
        commit: TraceCommit<'_, S>,
        rows: TraceRows<'_, Self::Resident>,
        transcript: &mut T,
        execution: CommitExecution,
    ) -> Result<(S::Commitment, Self::Oracle<S>), PcsDispatchError> {
        let bits = rows.host();
        S::commit_dispatched(
            commit.setup,
            commit.suite,
            commit.parameters,
            commit.geometry,
            commit.trace_opening,
            bits,
            transcript,
            execution,
        )
        .map(|(commitment, state)| (commitment, Self::from_host_state::<S>(state)))
    }

    /// Releases regenerable codeword storage while a continuation runs its
    /// native stages. The oracle can still answer [`Self::open_trace_stream`]. A
    /// device-resident oracle passes through unchanged.
    fn defer_trace<S: BitsCommitmentProver>(&self, oracle: Self::Oracle<S>) -> Self::Oracle<S> {
        match Self::host_state::<S>(oracle) {
            Ok(state) => Self::from_host_state::<S>(S::defer_trace_codeword(state)),
            Err(resident) => resident,
        }
    }

    /// Consumes the oracle to answer the proof's trace opening. The default
    /// opens a CPU oracle and refuses a device-resident one, which only a
    /// backend's own override can open.
    fn open_trace_stream<S: BitsCommitmentProver, T: PreparedTranscript>(
        &self,
        setup: &S::ProverSetup,
        oracle: Self::Oracle<S>,
        request: TraceOpeningRequest<'_, '_, S>,
        transcript: &mut T,
        wire: &mut Output,
    ) -> Result<(), PcsDispatchError> {
        let state = Self::host_state::<S>(oracle).map_err(|_| PcsDispatchError::DeviceOracle)?;
        match request {
            TraceOpeningRequest::Public(trace) => {
                S::open_dispatched_stream(setup, state, trace, transcript, wire)
            }
            TraceOpeningRequest::Committed {
                trace,
                static_state,
                statics,
            } => S::open_committed_dispatched_stream(
                setup,
                state,
                static_state,
                trace,
                statics,
                transcript,
                wire,
            ),
        }
    }

    /// Proves batch `spartan.outer`: draws `tau` through `vectors`, then runs
    /// the lane zero-check. A device override reads the cycle lanes from
    /// `witness` with [`spartan_outer::lane_split`].
    fn outer<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        _witness: BinaryWitnessView<'_>,
        transcript: &mut T,
        vectors: &mut VectorProver,
    ) -> Result<(BatchProof<LaneValues>, SpartanOuterBatchOutput), BinaryJoltProverError> {
        spartan_outer::prove(checked, kernels, transcript, vectors)
    }

    /// Send F2, the outer rounds and the native and hosted endpoints in order.
    fn outer_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        _witness: BinaryWitnessView<'_>,
        transcript: &mut T,
        vectors: &mut VectorProver,
        wire: &mut Output,
    ) -> Result<SpartanOuterBatchOutput, BinaryJoltProverError> {
        spartan_outer::prove_stream(checked, kernels, transcript, vectors, wire)
    }

    /// Proves the slot fold from the outer lane claims. Prefix members for
    /// `router.slots` are already queued when this method starts.
    fn router_slots<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        _witness: BinaryWitnessView<'_>,
        transcript: &mut T,
        outer: &SpartanOuterBatchOutput,
    ) -> Result<(BatchProof<RouterFoldValues>, RouterSlotsBatchOutput), BinaryJoltProverError> {
        router_slots::prove(checked, kernels, transcript, outer)
    }

    /// Send slot rounds, including any shared prefix exit, and the five folds.
    fn router_slots_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        _witness: BinaryWitnessView<'_>,
        transcript: &mut T,
        outer: &SpartanOuterBatchOutput,
        wire: &mut Output,
    ) -> Result<RouterSlotsBatchOutput, BinaryJoltProverError> {
        router_slots::prove_stream(checked, kernels, transcript, outer, wire)
    }

    /// Proves the cycle fold. Use `prepare_router_cycles` to register the
    /// port and straddle link members before taking `router.cycles`.
    fn router_cycles<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        witness: LinkWitness<'_>,
        transcript: (&mut T, &mut VectorProver),
        outer: &SpartanOuterBatchOutput,
        slots: &RouterSlotsBatchOutput,
    ) -> Result<(BatchProof<RouterCycleValues>, RouterCyclesBatchOutput), BinaryJoltProverError>
    {
        router_cycles::prove_with_ports(checked, kernels, transcript, outer, slots, Some(witness))
    }

    /// Stream the cycle links and keep their values for coverage and bytecode.
    fn router_cycles_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        witness: LinkWitness<'_>,
        channels: (&mut T, &mut VectorProver, &mut Output),
        outer: &SpartanOuterBatchOutput,
        slots: &RouterSlotsBatchOutput,
    ) -> Result<(RouterCycleValues, RouterCyclesBatchOutput), BinaryJoltProverError> {
        router_cycles::prove_with_ports_stream(checked, kernels, channels, outer, slots, witness)
    }

    /// Proves the read checks.
    fn memory_read<S: BitsCommitmentProver, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        transcript: &mut T,
        vectors: &mut VectorProver,
        inputs: MemoryReadInputs<'_>,
    ) -> Result<(BatchProof<ReadCheckingValues>, MemoryReadBatchOutput), BinaryJoltProverError>
    {
        let read = memory_read::prove_with_ports(
            checked,
            kernels,
            transcript,
            vectors,
            inputs.router_slots,
            inputs.memory,
            inputs.router_cycles,
        )?;
        Ok((read.proof, read.output))
    }

    /// Send the read batch and port openings.
    fn memory_read_stream<S: BitsCommitmentProver, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        channels: (&mut T, &mut VectorProver, &mut Output),
        inputs: MemoryReadInputs<'_>,
    ) -> Result<MemoryReadBatchOutput, BinaryJoltProverError> {
        memory_read::prove_stream(checked, kernels, channels, inputs)
    }

    /// Proves the initial RAM image evaluation for a committed program.
    fn memory_image<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        _witness: BinaryWitnessView<'_>,
        transcript: &mut T,
        slots: &RouterSlotsBatchOutput,
        read: &MemoryReadBatchOutput,
    ) -> Result<(ImageBatchProof, MemoryImageBatchOutput), BinaryJoltProverError> {
        memory_image::prove(checked, kernels, transcript, slots, read)
    }

    /// Send a committed program's initial image reduction.
    fn memory_image_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        _witness: BinaryWitnessView<'_>,
        (transcript, wire): (&mut T, &mut Output),
        slots: &RouterSlotsBatchOutput,
        read: &MemoryReadBatchOutput,
    ) -> Result<MemoryImageBatchOutput, BinaryJoltProverError> {
        memory_image::prove_stream(checked, kernels, transcript, slots, read, wire)
    }

    /// Proves the value checks.
    fn memory_value<S: BitsCommitmentProver, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        transcript: &mut T,
        inputs: MemoryValueInputs<'_>,
    ) -> Result<(BatchProof<ValEvaluationValues>, MemoryValueBatchOutput), BinaryJoltProverError>
    {
        memory_value::prove_with_advice(
            checked,
            kernels,
            transcript,
            inputs.router_slots,
            inputs.memory_read,
            inputs.memory_image,
            inputs.snapshots,
            inputs.advice,
        )
    }

    /// Send register and RAM value openings, followed by the port writes.
    fn memory_value_stream<S: BitsCommitmentProver, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        channels: (&mut T, &mut Output),
        inputs: MemoryValueInputs<'_>,
    ) -> Result<MemoryValueBatchOutput, BinaryJoltProverError> {
        memory_value::prove_stream(checked, kernels, channels, inputs)
    }

    /// Proves the bytecode address checks. Run `host` after drawing the native
    /// coefficient challenges and before recording the batch's input claims.
    fn memory_bytecode<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        transcript: &mut T,
        inputs: MemoryBytecodeInputs<'_>,
        host: impl FnOnce(&mut T, &mut CpuKernels<'_, D>) -> Result<(), BinaryJoltProverError>,
    ) -> Result<(BatchProof<BytecodeAddressValues>, MemoryBytecodeBatchOutput), BinaryJoltProverError>
    {
        memory_bytecode::prove_hosting_with_bigint(
            checked,
            kernels,
            transcript,
            inputs.router_slots,
            inputs.router_cycles,
            inputs.memory_read,
            inputs.memory_value,
            inputs.bigint_lanes,
            host,
        )
    }

    /// Register hosted bytecode members and send their messages on the batch stream.
    fn memory_bytecode_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        channels: (&mut T, &mut Output),
        inputs: MemoryBytecodeInputs<'_>,
        host: impl FnOnce(
            &mut T,
            &mut CpuKernels<'_, D>,
            &mut Output,
        ) -> Result<(), BinaryJoltProverError>,
    ) -> Result<MemoryBytecodeBatchOutput, BinaryJoltProverError> {
        memory_bytecode::prove_stream(checked, kernels, channels, inputs, host)
    }

    /// Proves the Keccak GKR at the early, fresh instance point. An override must return the proof and claims of
    /// [`prove_link_shards`] and leave `transcript` in the same state.
    #[cfg(not(target_os = "zkvm"))]
    fn keccak_port_shards<T: PreparedTranscript>(
        &self,
        partitions: &[PortPartition<'_>],
        events: &RamPortEvents,
        (transcript, vectors): (&mut T, &mut impl VectorChallenges<T>),
    ) -> Result<(KeccakNativeProof, RoutedClaims), KeccakProverError> {
        prove_link_shards(partitions, events, (transcript, vectors))
    }

    /// Emit routed messages, native GKR and split targets at their transcript calls.
    #[cfg(not(target_os = "zkvm"))]
    fn keccak_port_shards_stream<T: PreparedTranscript>(
        &self,
        partitions: &[PortPartition<'_>],
        events: &RamPortEvents,
        channels: (&mut T, &mut VectorProver),
        wire: &mut Output,
    ) -> Result<(KeccakNativeProof, RoutedClaims), KeccakProverError> {
        prove_link_shards_stream(partitions, events, channels, wire)
    }

    /// Proves the terminal cycle reduction. Run `families` after the reduce tag,
    /// then draw the native coefficient challenges before passing the claims to `host`.
    fn reduce_cycles<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        transcript: &mut T,
        inputs: ReduceCyclesInputs<'_>,
        families: impl FnOnce(&mut T) -> Result<Vec<TensorClaim>, BinaryJoltProverError>,
        host: impl FnOnce(
            Vec<TensorClaim>,
            &mut T,
            &mut CpuKernels<'_, D>,
        ) -> Result<(), BinaryJoltProverError>,
    ) -> Result<(BatchProof<BitsColumns>, ReduceCyclesBatchOutput), BinaryJoltProverError> {
        reduce_cycles::prove_reducing(
            checked,
            kernels,
            transcript,
            inputs.router_slots,
            inputs.router_cycles,
            inputs.memory_read,
            inputs.memory_value,
            inputs.memory_bytecode,
            inputs.bridge,
            families,
            host,
        )
    }

    /// Proves `open.columns` from device-resident committed rows when `FamilyTables::Resident`
    /// is active (no host committed table).
    fn reduce_columns<T: PreparedTranscript>(
        &self,
        _member: &FamilyMember,
        _point: &[F128],
        _columns: &[F128],
        _coefficient: F128,
        _residual: F128,
        _channels: (&mut T, &mut Output),
    ) -> Result<Option<ColumnsClaim>, BinaryJoltProverError> {
        Ok(None)
    }

    /// Send the trace columns before the column continuation or sheet fold.
    fn reduce_cycles_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        channels: (&mut T, &mut Output),
        inputs: ReduceCyclesInputs<'_>,
        families: impl FnOnce(&mut T) -> Result<Vec<TensorClaim>, BinaryJoltProverError>,
        host: impl FnOnce(
            Vec<TensorClaim>,
            &mut T,
            &mut CpuKernels<'_, D>,
        ) -> Result<(), BinaryJoltProverError>,
    ) -> Result<(BitsColumns, ReduceCyclesBatchOutput), BinaryJoltProverError> {
        reduce_cycles::prove_stream(checked, kernels, channels, inputs, families, host)
    }
}

/// The CPU proof session. It holds no state and runs every batch's CPU stage.
#[derive(Clone, Copy, Debug, Default)]
pub struct CpuBackend;

impl ProvingBackend for CpuBackend {
    type Oracle<S: BitsCommitmentProver> = S::DispatchState;
    type Resident = ();

    fn from_host_state<S: BitsCommitmentProver>(state: S::DispatchState) -> S::DispatchState {
        state
    }

    fn host_state<S: BitsCommitmentProver>(
        state: S::DispatchState,
    ) -> Result<S::DispatchState, S::DispatchState> {
        Ok(state)
    }
}
