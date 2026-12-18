//! Stream an advised program through the continuation prover.

use binary_jolt_arith::Configuration;
use binary_jolt_isa::DecodeMode;
#[cfg(any(
    all(feature = "cuda-plan", feature = "test-utils"),
    all(unix, any(target_arch = "aarch64", target_arch = "x86_64"))
))]
use binary_jolt_prover::prover::latch_warm_teardown;
#[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
use binary_jolt_prover::prover::{
    dispose_panic_payload, latch_warm_teardown_join, record_warm_teardown_fault,
};
use binary_jolt_prover::{
    continuation::{
        capacity::CapacityProfile, AssembledChunk, ChunkBuilder, PlannedChunk, ScoutedExecution,
    },
    prover::{CpuBackend, ProverPreprocessing, ProvingBackend},
};
#[cfg(feature = "test-utils")]
use binary_jolt_tracer::segment::{Checkpoint, ScoutFootprint};
#[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
use binary_jolt_tracer::transpile::{
    NativeSegmentOptions, NativeSegmentProgram, PreparedSegmentKey, TranspileError,
};
use binary_jolt_tracer::{
    segment::{RecordDomains, Scout},
    BinaryJoltProgram, SourceTracerBackend, WorkerPanicContext,
};
#[cfg(test)]
use binary_jolt_verifier::admission::{descriptor::rows, DescriptorPolicy};
use binary_jolt_verifier::{admission::Admission, statement::Statement, whir::WhirBits};
use common::{
    jolt_device::{JoltDevice, MemoryConfig, MemoryLayout},
    protected_words::ProtectedWords,
};
use jolt_program::execution::TraceInputs;
use serde_json::Value;
#[cfg(any(
    all(feature = "cuda-plan", feature = "test-utils"),
    all(unix, any(target_arch = "aarch64", target_arch = "x86_64"))
))]
use std::fmt::{Display, Formatter, Result as FmtResult};
#[cfg(all(feature = "cuda-plan", feature = "test-utils"))]
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc::Receiver,
    Arc,
};
use std::{
    cell::RefCell,
    error::Error,
    sync::mpsc::sync_channel,
    thread,
    time::{Duration, Instant},
};
#[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
use std::{
    panic::{catch_unwind, AssertUnwindSafe},
    thread::Builder,
};
use tracing::field::Empty;

use crate::{guest::fixture::FixtureExecution, tree::check_chunks, PipelineResult};
#[cfg(feature = "cuda-plan")]
pub(crate) mod cuda;
#[cfg(all(feature = "cuda-plan", feature = "test-utils"))]
use cuda::Streaming;
#[cfg(all(feature = "cuda-plan", feature = "test-utils"))]
pub use cuda::{
    arm_warm_teardown_watchdog, swallow_cleanup_panic, ReleaseStreamError, TeardownWatchdogGuard,
    WarmBlockInput, WarmProgramRunner, WARM_FAULT_TEARDOWN_TIMEOUT_MS, WARM_TEARDOWN_TIMEOUT_MS,
};
mod cuts;
pub use cuts::{ChunkCut, CutRefusal};
mod driver;
mod fixture;
#[cfg(feature = "scoped-eth")]
pub(crate) use scoped::replay_scoped_base;
mod guest_layout;
mod markers;
#[path = "scoped_eth/base_stream.rs"]
pub(crate) mod scoped;
mod types;
#[cfg(test)]
use driver::TestFault;
use driver::{prove_inner, MarkerOutput};
use guest_layout::check_guest_layout;
pub use guest_layout::BlockGuestLayoutError;
use markers::monotonic_ns;
pub(crate) use types::{advised_block_memory, ChunkPublication, StreamEvent, StreamPurpose};
pub use types::{BlockChunkTiming, BlockChunkWire, ChunkProfile, RamPlan};
use types::{CutPlanner, Fixed};

type StreamResult<T> = Result<T, Box<dyn Error + Send + Sync>>;
type PreparedChunk<P> = (AssembledChunk, ChunkCut, Option<CapacityProfile>, P);

#[cfg(any(
    all(feature = "cuda-plan", feature = "test-utils"),
    all(unix, any(target_arch = "aarch64", target_arch = "x86_64"))
))]
#[derive(Debug)]
pub(super) struct ScoutWorkerPanic(pub(super) &'static str);

#[cfg(any(
    all(feature = "cuda-plan", feature = "test-utils"),
    all(unix, any(target_arch = "aarch64", target_arch = "x86_64"))
))]
impl Display for ScoutWorkerPanic {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.write_str(self.0)
    }
}

#[cfg(any(
    all(feature = "cuda-plan", feature = "test-utils"),
    all(unix, any(target_arch = "aarch64", target_arch = "x86_64"))
))]
impl Error for ScoutWorkerPanic {}

pub(crate) const CHUNK_CAP: u32 = 256;

/// An advised execution and its continuation dimensions. Public input, advice
/// and output use the program's encoding.
#[derive(Clone)]
pub struct ProgramRequest<'a> {
    pub program: Vec<u8>,
    pub public_input: Vec<u8>,
    pub advice: &'a [u8],
    /// Maximum number of chunks. Recursive requests require a cap in `2..=256`.
    pub chunk_cap: u32,
    pub expected_output: Vec<u8>,
    pub memory: MemoryConfig,
    pub configuration: Configuration,
    pub log_T: u8,
    pub ram: RamPlan<'a>,
    /// Require exact replay of these cuts before publishing the requests to the tree.
    pub replay_cuts: Option<(&'a MemoryLayout, &'a [ChunkCut])>,
}

/// Benchmark request for an advice-only block with no public input.
#[cfg(feature = "test-utils")]
pub struct BlockChunksRequest<'a> {
    pub program: Vec<u8>,
    pub advice: &'a [u8],
    pub expected_output: Vec<u8>,
    pub memory: MemoryConfig,
    pub configuration: Configuration,
    pub log_T: u8,
    pub ram_exponents: Option<&'a [u8]>,
}

#[cfg(feature = "test-utils")]
impl<'a> BlockChunksRequest<'a> {
    fn program(self) -> ProgramRequest<'a> {
        ProgramRequest {
            program: self.program,
            public_input: Vec::new(),
            advice: self.advice,
            chunk_cap: CHUNK_CAP,
            expected_output: self.expected_output,
            memory: advised_block_memory(self.memory),
            configuration: self.configuration,
            log_T: self.log_T,
            ram: self
                .ram_exponents
                .map_or(RamPlan::Automatic, RamPlan::PerChunk),
            replay_cuts: None,
        }
    }

    pub fn scout_chunks(
        self,
        admission: &Admission,
        observe: impl FnMut(usize, &PlannedChunk) -> PipelineResult<()>,
    ) -> PipelineResult<(ScoutedExecution, Duration)> {
        self.program().scout_chunks(admission, observe)
    }

    pub fn scout_chunks_with_preprocessing(
        self,
        admission: &Admission,
        observe: impl FnMut(
            &ProverPreprocessing<WhirBits>,
            &Statement,
            &PlannedChunk,
        ) -> PipelineResult<()>,
    ) -> PipelineResult<(ScoutedExecution, Duration, ProverPreprocessing<WhirBits>)> {
        self.program()
            .scout_chunks_with_preprocessing(admission, observe)
    }

    pub fn prove_with_backend_wire(
        self,
        admission: &Admission,
        proving: &impl ProvingBackend,
        observe: impl FnMut(BlockChunkTiming, BlockChunkWire<'_>) -> PipelineResult<()>,
    ) -> PipelineResult<()> {
        self.program()
            .prove_with_backend_wire(admission, proving, observe)
    }

    /// Runs the shared overlapped continuation stream and `FlatDecoded` join,
    /// emitting standalone marker rows alongside chunk wire callbacks.
    #[expect(
        clippy::too_many_arguments,
        reason = "forwards runner session metadata and both observer callbacks"
    )]
    pub fn prove_with_backend_markers(
        self,
        admission: &Admission,
        proving: &impl ProvingBackend,
        run: &str,
        workload: &str,
        route: &str,
        observe: impl FnMut(BlockChunkTiming, BlockChunkWire<'_>) -> PipelineResult<()>,
        emit_marker: impl FnMut(Value) -> PipelineResult<()>,
    ) -> PipelineResult<()> {
        self.program().prove_with_backend_markers(
            admission,
            proving,
            run,
            workload,
            route,
            observe,
            emit_marker,
        )
    }
}

struct BlockProgram {
    source: BinaryJoltProgram,
    preprocessing: ProverPreprocessing<WhirBits>,
    memory: MemoryConfig,
    protected: ProtectedWords,
}

/// An admitted ELF, its static preprocessing, and its decoded tracer image,
/// reusable across scouting and proving without repeating static WHIR setup.
pub struct AdmittedBlockProgram {
    program: BlockProgram,
    requested_memory: MemoryConfig,
    configuration: Configuration,
}

#[cfg(all(feature = "cuda-plan", feature = "test-utils"))]
pub(super) struct PreStartedScout {
    pub(super) receive: Option<Receiver<PlannedChunk>>,
    pub(super) cancel: Arc<AtomicBool>,
    pub(super) done: Receiver<StreamResult<()>>,
    pub(super) warm: bool,
}

#[cfg(all(feature = "cuda-plan", feature = "test-utils"))]
impl Drop for PreStartedScout {
    fn drop(&mut self) {
        if self.warm && self.receive.is_some() {
            latch_warm_teardown(true);
        }
        self.cancel.store(true, Ordering::Release);
        drop(self.receive.take());
    }
}

pub(super) enum PreparedProgram<'a> {
    Owned(Box<AdmittedBlockProgram>),
    #[cfg_attr(
        not(all(feature = "cuda-plan", feature = "test-utils")),
        expect(dead_code, reason = "only used by the CUDA release stream pre-scout")
    )]
    Borrowed(&'a AdmittedBlockProgram),
    #[cfg(all(feature = "cuda-plan", feature = "test-utils"))]
    Bound(&'a AdmittedBlockProgram),
}

impl PreparedProgram<'_> {
    #[cfg(any(feature = "test-utils", feature = "cuda-plan"))]
    fn preprocessing(&self) -> &ProverPreprocessing<WhirBits> {
        match self {
            Self::Owned(admitted) => admitted.preprocessing(),
            Self::Borrowed(admitted) => admitted.preprocessing(),
            #[cfg(all(feature = "cuda-plan", feature = "test-utils"))]
            Self::Bound(admitted) => admitted.preprocessing(),
        }
    }
}

pub(super) struct PreparedBlock<'a> {
    pub(super) admitted: PreparedProgram<'a>,
    pub(super) plans: Option<Vec<PlannedChunk>>,
    #[cfg(all(feature = "cuda-plan", feature = "test-utils"))]
    pub(super) prestarted: Option<PreStartedScout>,
}

impl PreparedBlock<'static> {
    fn owned(admitted: AdmittedBlockProgram, plans: Option<Vec<PlannedChunk>>) -> Self {
        Self {
            admitted: PreparedProgram::Owned(Box::new(admitted)),
            plans,
            #[cfg(all(feature = "cuda-plan", feature = "test-utils"))]
            prestarted: None,
        }
    }
}

impl PreparedBlock<'_> {
    #[cfg(feature = "cuda-plan")]
    pub(super) fn preprocessing(&self) -> &ProverPreprocessing<WhirBits> {
        self.admitted.preprocessing()
    }
}

/// Default host-memory ceiling for retaining scouted cuts across device setup (8 GiB).
#[cfg(feature = "test-utils")]
pub const DEFAULT_SCOUT_RETENTION_MAX_BYTES: u64 = 8 * 1024 * 1024 * 1024;

/// Host-memory policy for keeping scouted cuts across device setup.
#[cfg(feature = "test-utils")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScoutRetention {
    /// Keep scouted cuts while their accounted host footprint stays within `max_bytes`.
    /// When any cut would exceed `max_bytes` (or host reservation fails), release all
    /// retained cuts immediately and finish sizing for live two-pass proving.
    Bounded { max_bytes: u64 },
    /// Drop each cut immediately after sizing and re-execute on the live stream.
    Disabled,
}

#[cfg(feature = "test-utils")]
impl Default for ScoutRetention {
    fn default() -> Self {
        Self::Bounded {
            max_bytes: DEFAULT_SCOUT_RETENTION_MAX_BYTES,
        }
    }
}

/// Typed result of applying a [`ScoutRetention`] policy during scouting.
#[cfg(feature = "test-utils")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScoutRetentionOutcome {
    /// Every cut stayed within `limit_bytes` and is retained for single-pass proving.
    Retained { bytes: u64, limit_bytes: u64 },
    /// Proving uses the live stream without retaining scout plans.
    Disabled,
    /// The first cut that exceeded the budget. Missing bytes mean accounting
    /// or allocation failed before a total could be established.
    FallbackToLive {
        cut: usize,
        bytes: Option<u64>,
        limit_bytes: u64,
    },
}

#[cfg(feature = "test-utils")]
impl ScoutRetentionOutcome {
    pub const fn is_retained(self) -> bool {
        matches!(self, Self::Retained { .. })
    }
}

#[cfg(feature = "test-utils")]
struct RetentionState {
    plans: Vec<PlannedChunk>,
    footprint: ScoutFootprint,
    metadata: usize,
    bytes: u64,
    limit_bytes: u64,
}

#[cfg(feature = "test-utils")]
impl RetentionState {
    fn charge(&mut self, cut: &PlannedChunk) -> Option<u64> {
        self.plans.try_reserve(1).ok()?;
        let mut offsets = cut.fragment_offsets();
        let (_, first) = offsets.next()?;
        // Budget a checkpoint per descriptor and double the logical offset
        // storage for vector growth. Split tails share a slab across cuts.
        let fragments = offsets.count().checked_add(1)?.max(4);
        let per_fragment = size_of::<Checkpoint>().checked_add(size_of_val(first))?;
        let metadata = fragments.checked_mul(2)?.checked_mul(per_fragment)?;
        self.metadata = self
            .metadata
            .checked_add(metadata)?
            .checked_add(size_of::<PlannedChunk>())?;
        let plans = self
            .plans
            .capacity()
            .checked_mul(size_of::<PlannedChunk>())?;
        let bytes = self.footprint.bytes(self.plans.len() + 1)?;
        u64::try_from(bytes.checked_add(self.metadata)?.checked_add(plans)?).ok()
    }
}

enum RetentionCollector {
    Live,
    #[cfg(feature = "cuda-plan")]
    Stream(Vec<PlannedChunk>),
    #[cfg(feature = "test-utils")]
    Active(RetentionState),
    #[cfg(feature = "test-utils")]
    Fallback(ScoutRetentionOutcome),
}

impl RetentionCollector {
    fn collect(&mut self, cut: PlannedChunk) {
        let chunk = cut.index();
        let plans: Option<&mut Vec<PlannedChunk>> = match self {
            Self::Live => None,
            #[cfg(feature = "cuda-plan")]
            Self::Stream(plans) => Some(plans),
            #[cfg(feature = "test-utils")]
            Self::Fallback(_) => None,
            #[cfg(feature = "test-utils")]
            Self::Active(state) => {
                let bytes = tracing::info_span!("continuation.block.pre.account_cut", chunk)
                    .in_scope(|| state.charge(&cut));
                let limit_bytes = state.limit_bytes;
                let Some(total) = bytes.filter(|&n| n <= limit_bytes) else {
                    let _span =
                        tracing::info_span!("continuation.block.pre.release_retained", chunk)
                            .entered();
                    drop(cut);
                    *self = Self::Fallback(ScoutRetentionOutcome::FallbackToLive {
                        cut: chunk,
                        bytes,
                        limit_bytes,
                    });
                    return;
                };
                state.bytes = total;
                Some(&mut state.plans)
            }
        };
        if let Some(plans) = plans {
            tracing::info_span!("continuation.block.pre.retain_cut", chunk)
                .in_scope(|| plans.push(cut));
        } else {
            tracing::info_span!("continuation.block.pre.release_cut", chunk).in_scope(|| drop(cut));
        }
    }
}

enum ScoutPurpose {
    Sizing,
    #[cfg(feature = "test-utils")]
    Proof(ScoutRetention),
    #[cfg(feature = "cuda-plan")]
    Stream {
        retain_cuts: bool,
    },
}

struct ScoutResult {
    execution: ScoutedExecution,
    elapsed: Duration,
    admitted: AdmittedBlockProgram,
    #[cfg(any(feature = "cuda-plan", feature = "test-utils"))]
    plans: Option<Vec<PlannedChunk>>,
    #[cfg(feature = "test-utils")]
    retention: ScoutRetentionOutcome,
}

/// The original request owns the inputs and borrows the same advice and RAM
/// schedule through assembly. Plans cannot be paired with another request and
/// drop when this block is proved or dropped.
#[cfg(feature = "test-utils")]
pub struct ScoutedBlock<'a> {
    request: ProgramRequest<'a>,
    prepared: PreparedBlock<'a>,
    retention: ScoutRetentionOutcome,
    #[cfg(feature = "cuda-plan")]
    streaming: Option<Streaming<'a>>,
}

#[cfg(feature = "test-utils")]
impl ScoutedBlock<'_> {
    pub fn preprocessing(&self) -> &ProverPreprocessing<WhirBits> {
        self.prepared.admitted.preprocessing()
    }

    pub const fn retention(&self) -> ScoutRetentionOutcome {
        self.retention
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "same backend, marker session and observers as the live stream"
    )]
    pub fn prove_with_backend_markers(
        self,
        admission: &Admission,
        proving: &impl ProvingBackend,
        run: &str,
        workload: &str,
        route: &str,
        observe: impl FnMut(BlockChunkTiming, BlockChunkWire<'_>) -> PipelineResult<()>,
        emit_marker: impl FnMut(Value) -> PipelineResult<()>,
    ) -> PipelineResult<()> {
        #[cfg(feature = "cuda-plan")]
        if let Some(planner) = self.streaming {
            return planner.prove(
                self.request,
                self.prepared,
                admission,
                (run, workload, route),
                observe,
                emit_marker,
            );
        }
        self.request.prove_markers_inner(
            Some(self.prepared),
            admission,
            (proving, &Fixed),
            run,
            workload,
            route,
            observe,
            emit_marker,
        )
    }
}

impl AdmittedBlockProgram {
    /// Admits an ELF once under `admission` so subsequent stream runs reuse its static setup.
    pub fn admit(
        elf: Vec<u8>,
        memory: MemoryConfig,
        configuration: Configuration,
        admission: &Admission,
    ) -> PipelineResult<Self> {
        let program = BlockProgram::admit(elf, memory, configuration, admission)
            .map_err(|error| -> Box<dyn Error> { error })?;
        Ok(Self {
            program,
            requested_memory: memory,
            configuration,
        })
    }

    #[cfg(all(feature = "cuda-plan", feature = "test-utils"))]
    pub(super) fn admit_predecoded(
        elf: Vec<u8>,
        memory: MemoryConfig,
        configuration: Configuration,
        admission: &Admission,
    ) -> PipelineResult<Self> {
        let program = BlockProgram::admit_predecoded(elf, memory, configuration, admission)
            .map_err(|error| -> Box<dyn Error> { error })?;
        Ok(Self {
            program,
            requested_memory: memory,
            configuration,
        })
    }

    #[cfg(all(feature = "cuda-plan", feature = "test-utils"))]
    pub(super) fn join_prebuilt_source(&self) -> PipelineResult<()> {
        self.program
            .source
            .join_prebuilt_segment_source()
            .map_err(Into::into)
    }

    #[cfg(all(feature = "cuda-plan", feature = "test-utils"))]
    pub(super) fn reset_request_caches(&mut self) -> PipelineResult<()> {
        self.program.preprocessing.reset_verifier_caches()?;
        self.join_prebuilt_source()?;
        Ok(())
    }

    pub fn preprocessing(&self) -> &ProverPreprocessing<WhirBits> {
        &self.program.preprocessing
    }

    #[cfg(all(feature = "cuda-plan", feature = "test-utils"))]
    pub(super) fn check_config_match(
        &self,
        memory: MemoryConfig,
        configuration: Configuration,
        admission: &Admission,
    ) -> StreamResult<()> {
        if self.requested_memory != memory
            || self.configuration != configuration
            || self.program.preprocessing.verifier().admission() != admission
        {
            return Err("admitted block program does not match request".into());
        }
        Ok(())
    }

    fn check_match(
        &self,
        elf: &[u8],
        memory: MemoryConfig,
        configuration: Configuration,
        admission: &Admission,
    ) -> StreamResult<()> {
        if self.program.source.elf_bytes() != elf
            || self.requested_memory != memory
            || self.configuration != configuration
            || self.program.preprocessing.verifier().admission() != admission
        {
            return Err("admitted block program does not match request".into());
        }
        Ok(())
    }

    fn into_matched(
        self,
        elf: &[u8],
        memory: MemoryConfig,
        configuration: Configuration,
        admission: &Admission,
    ) -> StreamResult<BlockProgram> {
        self.check_match(elf, memory, configuration, admission)?;
        Ok(self.program)
    }
}

impl BlockProgram {
    fn admit(
        elf: Vec<u8>,
        memory: MemoryConfig,
        configuration: Configuration,
        admission: &Admission,
    ) -> StreamResult<Self> {
        tracing::info_span!("continuation.block.pre.layout")
            .in_scope(|| check_guest_layout(&elf, memory))?;
        let (preprocessing, admitted) = ProverPreprocessing::new_advice_descriptor(
            &elf,
            memory,
            DecodeMode::DataHoles,
            (),
            configuration.ap(),
            configuration,
            admission,
        )?;
        let _span = tracing::info_span!("continuation.block.pre.program").entered();
        let (mut decoded, memory, protected) = admitted.into_parts();
        // Byte-level memory_init is only needed when building RAM from ELF bytes;
        // block_stream always supplies the admitted word image.
        decoded.memory_init = Vec::new();
        let source = BinaryJoltProgram::from_rv64_image_with_mode(
            elf,
            Vec::new(),
            decoded,
            preprocessing.bytecode().configuration().source_profile(),
            DecodeMode::DataHoles,
        );
        Ok(Self {
            source,
            preprocessing,
            memory,
            protected,
        })
    }

    #[cfg(all(feature = "cuda-plan", feature = "test-utils"))]
    fn admit_predecoded(
        elf: Vec<u8>,
        memory: MemoryConfig,
        configuration: Configuration,
        admission: &Admission,
    ) -> StreamResult<Self> {
        tracing::info_span!("continuation.block.pre.layout")
            .in_scope(|| check_guest_layout(&elf, memory))?;
        let (preprocessing, admitted) = ProverPreprocessing::new_advice_descriptor(
            &elf,
            memory,
            DecodeMode::DataHoles,
            (),
            configuration.ap(),
            configuration,
            admission,
        )?;
        let _span = tracing::info_span!("continuation.block.pre.program").entered();
        let (mut decoded, memory, protected) = admitted.into_parts();
        decoded.memory_init = Vec::new();
        let source = BinaryJoltProgram::from_predecoded_with_mode(
            elf,
            decoded,
            preprocessing.bytecode().configuration().source_profile(),
            DecodeMode::DataHoles,
        );
        Ok(Self {
            source,
            preprocessing,
            memory,
            protected,
        })
    }

    fn genesis(&self, inputs: Vec<u8>, outputs: Vec<u8>) -> StreamResult<Statement> {
        genesis_statement(&self.memory, inputs, outputs)
    }
}

fn genesis_statement(
    memory: &MemoryConfig,
    inputs: Vec<u8>,
    outputs: Vec<u8>,
) -> StreamResult<Statement> {
    Ok(Statement {
        continuation: None,
        device: JoltDevice {
            memory_layout: MemoryLayout::try_new(memory)?,
            inputs,
            outputs,
            trusted_advice: Vec::new(),
            untrusted_advice: Vec::new(),
            panic: false,
        },
    })
}

#[cfg(test)]
pub(crate) fn prove_block_chunks(
    request: ProgramRequest<'_>,
    publish: impl FnMut(StreamEvent<'_>) -> PipelineResult<()>,
) -> PipelineResult<()> {
    let row = rows::continuation_advice_benchmark(request.configuration)?;
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode())?;
    request.run_admitted(&admission, StreamPurpose::Flat(None), publish)
}

impl ProgramRequest<'_> {
    /// Measures an admitted execution and reports each planned cut without expanding witnesses.
    /// Checks the output bytes if the request supplies them.
    #[cfg(feature = "test-utils")]
    pub fn scout_chunks(
        self,
        admission: &Admission,
        mut observe: impl FnMut(usize, &PlannedChunk) -> PipelineResult<()>,
    ) -> PipelineResult<(ScoutedExecution, Duration)> {
        let (execution, elapsed, _) = self
            .scout_chunks_with_preprocessing(admission, |prep, _, cut| {
                observe(prep.bytecode().log_K(), cut)
            })?;
        Ok((execution, elapsed))
    }

    /// Scouts the execution with the admitted program and statement available for sizing.
    #[cfg(feature = "test-utils")]
    pub fn scout_chunks_with_preprocessing(
        self,
        admission: &Admission,
        observe: impl FnMut(
            &ProverPreprocessing<WhirBits>,
            &Statement,
            &PlannedChunk,
        ) -> PipelineResult<()>,
    ) -> PipelineResult<(ScoutedExecution, Duration, ProverPreprocessing<WhirBits>)> {
        let (execution, elapsed, admitted) = self.scout_chunks_with_program(admission, observe)?;
        Ok((execution, elapsed, admitted.program.preprocessing))
    }

    /// Scouts the execution and returns the full admitted program so a subsequent
    /// proof can skip re-decoding and static WHIR setup.
    pub fn scout_chunks_with_program(
        self,
        admission: &Admission,
        observe: impl FnMut(
            &ProverPreprocessing<WhirBits>,
            &Statement,
            &PlannedChunk,
        ) -> PipelineResult<()>,
    ) -> PipelineResult<(ScoutedExecution, Duration, AdmittedBlockProgram)> {
        let result = self.scout(admission, observe, ScoutPurpose::Sizing)?;
        Ok((result.execution, result.elapsed, result.admitted))
    }

    /// Size a stream proof, optionally retaining the planned cuts so the subsequent
    /// proving pass does not re-execute the guest.
    #[cfg(feature = "cuda-plan")]
    pub(super) fn scout_for_stream(
        self,
        admission: &Admission,
        retain_cuts: bool,
        observe: impl FnMut(
            &ProverPreprocessing<WhirBits>,
            &Statement,
            &PlannedChunk,
        ) -> PipelineResult<()>,
    ) -> PipelineResult<(ScoutedExecution, PreparedBlock<'static>)> {
        let result = self.scout(admission, observe, ScoutPurpose::Stream { retain_cuts })?;
        Ok((
            result.execution,
            PreparedBlock::owned(result.admitted, result.plans),
        ))
    }
}

#[cfg(feature = "test-utils")]
impl<'a> ProgramRequest<'a> {
    /// Size a flat proof, retaining scouted cuts while their accounted host
    /// footprint stays within `retention`'s ceiling. If any cut would exceed
    /// that ceiling (or host reservation fails), all retained cuts are dropped
    /// immediately and proving falls back to the live backpressured stream.
    pub fn scout_for_proof(
        self,
        admission: &Admission,
        retention: ScoutRetention,
        observe: impl FnMut(
            &ProverPreprocessing<WhirBits>,
            &Statement,
            &PlannedChunk,
        ) -> PipelineResult<()>,
    ) -> PipelineResult<(ScoutedExecution, ScoutedBlock<'a>)> {
        let request = tracing::info_span!("continuation.block.pre.clone").in_scope(|| self.clone());
        let result = request.scout(admission, observe, ScoutPurpose::Proof(retention))?;
        Ok((
            result.execution,
            ScoutedBlock {
                request: self,
                prepared: PreparedBlock::owned(result.admitted, result.plans),
                retention: result.retention,
                #[cfg(feature = "cuda-plan")]
                streaming: None,
            },
        ))
    }
}

impl ProgramRequest<'_> {
    fn scout(
        self,
        admission: &Admission,
        mut observe: impl FnMut(
            &ProverPreprocessing<WhirBits>,
            &Statement,
            &PlannedChunk,
        ) -> PipelineResult<()>,
        purpose: ScoutPurpose,
    ) -> PipelineResult<ScoutResult> {
        let ProgramRequest {
            program,
            public_input,
            chunk_cap,
            advice,
            expected_output,
            memory,
            configuration,
            log_T,
            ram,
            replay_cuts,
        } = self;
        if replay_cuts.is_some() {
            return Err("replaying cuts requires proving the verified stream".into());
        }
        let admitted = tracing::info_span!("continuation.block.pre.admit_program")
            .in_scope(|| AdmittedBlockProgram::admit(program, memory, configuration, admission))?;
        let setup = tracing::info_span!("continuation.block.pre.builder").entered();
        let program = &admitted.program;
        let genesis = program
            .genesis(public_input, expected_output)
            .map_err(|error| -> Box<dyn Error> { error })?;
        let source = BlockSource {
            genesis: &genesis,
            source: &program.source,
            preprocessing: &program.preprocessing,
            memory: program.memory,
            protected: &program.protected,
            advice,
        };
        let parameters = program.preprocessing.registered_parameters()?;
        let builder = ram
            .builder(&program.preprocessing, &genesis, log_T, &parameters)
            .map_err(|error| -> Box<dyn Error> { error })?
            .with_untrusted_advice(advice, chunk_cap)?;
        let (cutter, _) = builder.into_scout_stages()?;
        drop(setup);
        let (mut retention, require_output) = match purpose {
            ScoutPurpose::Sizing => (RetentionCollector::Live, !genesis.device.outputs.is_empty()),
            #[cfg(feature = "cuda-plan")]
            ScoutPurpose::Stream { retain_cuts } => {
                let collector = if retain_cuts {
                    RetentionCollector::Stream(Vec::new())
                } else {
                    RetentionCollector::Live
                };
                (collector, true)
            }
            #[cfg(feature = "test-utils")]
            ScoutPurpose::Proof(ScoutRetention::Disabled) => (RetentionCollector::Live, true),
            #[cfg(feature = "test-utils")]
            ScoutPurpose::Proof(ScoutRetention::Bounded { max_bytes }) => (
                RetentionCollector::Active(RetentionState {
                    plans: Vec::new(),
                    footprint: ScoutFootprint::default(),
                    metadata: 0,
                    bytes: 0,
                    limit_bytes: max_bytes,
                }),
                true,
            ),
        };
        #[cfg(feature = "test-utils")]
        let footprint = match &retention {
            RetentionCollector::Active(state) => Some(state.footprint.clone()),
            _ => None,
        };
        let _span = tracing::info_span!("continuation.block.pre.scout").entered();
        let next_cut =
            |chunk: usize| tracing::info_span!("continuation.block.pre.scout_cut", chunk).entered();
        let mut active = Some(next_cut(0));
        let started = Instant::now();
        let traced = cutter.plan_execution(
            |domains, image| -> PipelineResult<Scout> {
                let scout = tracing::info_span!("continuation.block.pre.scout_start")
                    .in_scope(|| source.start(domains, image))
                    .map_err(|error| -> Box<dyn Error> { error })?;
                #[cfg(feature = "test-utils")]
                if let Some(observer) = footprint {
                    let mut scout = scout;
                    scout.track_retention(&observer);
                    return Ok(scout);
                }
                Ok(scout)
            },
            |scout| {
                let _span = tracing::info_span!("continuation.block.pre.halt_io").entered();
                if require_output || scout.device().panic {
                    source
                        .check_halt(scout, None)
                        .map_err(|error| -> Box<dyn Error> { error })?;
                }
                Ok(())
            },
            |cut| {
                let chunk = cut.index();
                let terminal = cut.is_terminal();
                tracing::info_span!("continuation.block.pre.size_cut", chunk)
                    .in_scope(|| observe(&program.preprocessing, &genesis, &cut))?;
                retention.collect(cut);
                drop(active.take());
                if !terminal {
                    active = Some(next_cut(chunk + 1));
                }
                Ok(true)
            },
        );
        let elapsed = started.elapsed();
        let execution = traced?.ok_or("block scout stopped before the terminal cut")?;
        #[cfg(feature = "test-utils")]
        let outcome = match &retention {
            RetentionCollector::Active(state) => ScoutRetentionOutcome::Retained {
                bytes: state.bytes,
                limit_bytes: state.limit_bytes,
            },
            RetentionCollector::Fallback(outcome) => *outcome,
            RetentionCollector::Live => ScoutRetentionOutcome::Disabled,
            #[cfg(feature = "cuda-plan")]
            RetentionCollector::Stream(_) => ScoutRetentionOutcome::Disabled,
        };
        #[cfg(any(feature = "cuda-plan", feature = "test-utils"))]
        let plans: Option<Vec<PlannedChunk>> = match retention {
            RetentionCollector::Live => None,
            #[cfg(feature = "cuda-plan")]
            RetentionCollector::Stream(plans) => Some(plans),
            #[cfg(feature = "test-utils")]
            RetentionCollector::Active(state) => Some(state.plans),
            #[cfg(feature = "test-utils")]
            RetentionCollector::Fallback(_) => None,
        };
        #[cfg(any(feature = "cuda-plan", feature = "test-utils"))]
        if let Some(cuts) = &plans {
            let last = cuts.len().checked_sub(1).ok_or_else(|| CutRefusal {
                index: 0,
                check: "missing terminal scout cut".into(),
            })?;
            for (index, cut) in cuts.iter().enumerate() {
                if cut.index() != index || cut.is_terminal() != (index == last) {
                    return Err(CutRefusal {
                        index,
                        check: "scout cut order or terminal position".into(),
                    }
                    .into());
                }
            }
        }
        Ok(ScoutResult {
            execution,
            elapsed,
            admitted,
            #[cfg(any(feature = "cuda-plan", feature = "test-utils"))]
            plans,
            #[cfg(feature = "test-utils")]
            retention: outcome,
        })
    }
}

impl ProgramRequest<'_> {
    /// Proves and verifies the admitted block with one caller-supplied session.
    /// The host uses optimized CPU kernels for batches the session leaves on the CPU.
    pub fn prove_with_backend(
        self,
        admission: &Admission,
        proving: &impl ProvingBackend,
    ) -> PipelineResult<()> {
        self.prove_with_backend_observed(admission, proving, |_| Ok(()))
    }

    /// Like `prove_with_backend`, with a callback after each verified chunk.
    /// Successful return also requires verification of the full block join.
    pub fn prove_with_backend_observed(
        self,
        admission: &Admission,
        proving: &impl ProvingBackend,
        mut observe: impl FnMut(BlockChunkTiming) -> PipelineResult<()>,
    ) -> PipelineResult<()> {
        self.prove_with_backend_wire(admission, proving, |timing, _| observe(timing))
    }

    /// Publishes canonical proof and certificate bytes alongside the chunk timing.
    /// The final join verifies the certificates before this method returns successfully.
    pub fn prove_with_backend_wire(
        self,
        admission: &Admission,
        proving: &impl ProvingBackend,
        mut observe: impl FnMut(BlockChunkTiming, BlockChunkWire<'_>) -> PipelineResult<()>,
    ) -> PipelineResult<()> {
        self.run_with_backend(
            admission,
            proving,
            StreamPurpose::Flat(None),
            |event| match event {
                StreamEvent::Chunk(publication) => {
                    let index = publication.timing.index;
                    observe(
                        publication.timing,
                        BlockChunkWire {
                            proof: publication.proof(index)?,
                            certificate: publication.certificate(index)?,
                        },
                    )
                }
                StreamEvent::Released => Ok(()),
            },
        )
    }

    /// Runs the shared overlapped continuation stream and `FlatDecoded` join,
    /// emitting standalone marker rows alongside chunk wire callbacks.
    #[expect(
        clippy::too_many_arguments,
        reason = "runner session metadata and both observer callbacks stay explicit"
    )]
    pub fn prove_with_backend_markers(
        self,
        admission: &Admission,
        proving: &impl ProvingBackend,
        run: &str,
        workload: &str,
        route: &str,
        observe: impl FnMut(BlockChunkTiming, BlockChunkWire<'_>) -> PipelineResult<()>,
        emit_marker: impl FnMut(Value) -> PipelineResult<()>,
    ) -> PipelineResult<()> {
        self.prove_markers_inner(
            None,
            admission,
            (proving, &Fixed),
            run,
            workload,
            route,
            observe,
            emit_marker,
        )
    }

    /// Like [`Self::prove_with_backend_markers`], reusing a previously admitted
    /// [`AdmittedBlockProgram`] instead of repeating ELF decode and static WHIR setup.
    #[expect(
        clippy::too_many_arguments,
        reason = "pre-admitted program, runner session metadata, and both observer callbacks stay explicit"
    )]
    pub fn prove_with_backend_markers_admitted(
        self,
        admitted: AdmittedBlockProgram,
        admission: &Admission,
        proving: &impl ProvingBackend,
        run: &str,
        workload: &str,
        route: &str,
        observe: impl FnMut(BlockChunkTiming, BlockChunkWire<'_>) -> PipelineResult<()>,
        emit_marker: impl FnMut(Value) -> PipelineResult<()>,
    ) -> PipelineResult<()> {
        self.prove_markers_inner(
            Some(PreparedBlock::owned(admitted, None)),
            admission,
            (proving, &Fixed),
            run,
            workload,
            route,
            observe,
            emit_marker,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "optional pre-admitted program, runner session metadata, and both observer callbacks"
    )]
    fn prove_markers_inner(
        self,
        prepared: Option<PreparedBlock<'_>>,
        admission: &Admission,
        proving: (&impl ProvingBackend, &impl CutPlanner),
        run: &str,
        workload: &str,
        route: &str,
        mut observe: impl FnMut(BlockChunkTiming, BlockChunkWire<'_>) -> PipelineResult<()>,
        mut emit_marker: impl FnMut(Value) -> PipelineResult<()>,
    ) -> PipelineResult<()> {
        if rayon::current_thread_index().is_some() {
            return Err("the CPU continuation stream must run outside Rayon workers".into());
        }
        let mut marker_sink = |row: Value| emit_marker(row).map_err(|error| error.to_string());
        prove_inner(
            self,
            prepared,
            admission,
            proving,
            StreamPurpose::Flat(None),
            |source, domains, image| source.start(domains, image),
            |event| match event {
                StreamEvent::Chunk(publication) => {
                    let index = publication.timing.index;
                    observe(
                        publication.timing,
                        BlockChunkWire {
                            proof: publication.proof(index)?,
                            certificate: publication.certificate(index)?,
                        },
                    )
                }
                StreamEvent::Released => Ok(()),
            },
            Some(MarkerOutput {
                run,
                workload,
                route,
                sink: &mut marker_sink,
            }),
            #[cfg(test)]
            TestFault::None,
        )
        .map_err(|error| -> Box<dyn Error> { error })
    }

    pub(crate) fn run_admitted(
        self,
        admission: &Admission,
        purpose: StreamPurpose<'_>,
        publish: impl FnMut(StreamEvent<'_>) -> PipelineResult<()>,
    ) -> PipelineResult<()> {
        self.run_with_backend(admission, &CpuBackend, purpose, publish)
    }

    #[cfg(feature = "cuda-plan")]
    pub(crate) fn run_with_backend_prepared(
        self,
        prepared: PreparedBlock<'_>,
        admission: &Admission,
        proving: &impl ProvingBackend,
        purpose: StreamPurpose<'_>,
        publish: impl FnMut(StreamEvent<'_>) -> PipelineResult<()>,
    ) -> PipelineResult<()> {
        if rayon::current_thread_index().is_some() {
            return Err("the CPU continuation stream must run outside Rayon workers".into());
        }
        prove_inner(
            self,
            Some(prepared),
            admission,
            (proving, &Fixed),
            purpose,
            |source, domains, image| source.start(domains, image),
            publish,
            None,
            #[cfg(test)]
            TestFault::None,
        )
        .map_err(|error| -> Box<dyn Error> { error })
    }

    fn run_with_backend(
        self,
        admission: &Admission,
        proving: &impl ProvingBackend,
        purpose: StreamPurpose<'_>,
        publish: impl FnMut(StreamEvent<'_>) -> PipelineResult<()>,
    ) -> PipelineResult<()> {
        if rayon::current_thread_index().is_some() {
            return Err("the CPU continuation stream must run outside Rayon workers".into());
        }
        self.prove(
            admission,
            proving,
            purpose,
            |source, domains, image| source.start(domains, image),
            publish,
        )
        .map_err(|error| -> Box<dyn Error> { error })
    }

    fn prove(
        self,
        admission: &Admission,
        proving: &impl ProvingBackend,
        purpose: StreamPurpose<'_>,
        start: impl FnOnce(&BlockSource<'_>, RecordDomains, &[(u64, u64)]) -> StreamResult<Scout> + Send,
        publish: impl FnMut(StreamEvent<'_>) -> PipelineResult<()>,
    ) -> StreamResult<()> {
        prove_inner(
            self,
            None,
            admission,
            (proving, &Fixed),
            purpose,
            start,
            publish,
            None,
            #[cfg(test)]
            TestFault::None,
        )
    }

    #[cfg(test)]
    pub(crate) fn prove_with_fault(
        self,
        admission: &Admission,
        proving: &impl ProvingBackend,
        publish: impl FnMut(StreamEvent<'_>) -> PipelineResult<()>,
        mut emit_marker: impl FnMut(Value) -> PipelineResult<()>,
        fault: TestFault,
    ) -> StreamResult<()> {
        let mut marker_sink = |row: Value| emit_marker(row).map_err(|error| error.to_string());
        prove_inner(
            self,
            None,
            admission,
            (proving, &Fixed),
            StreamPurpose::Flat(None),
            |source, domains, image| source.start(domains, image),
            publish,
            Some(MarkerOutput {
                run: "c3-fault",
                workload: "block_stream_fault",
                route: "cpu_stream",
                sink: &mut marker_sink,
            }),
            fault,
        )
    }
}

#[cfg_attr(
    not(all(feature = "cuda-plan", feature = "test-utils")),
    expect(
        dead_code,
        reason = "native scout diagnostic fields are consumed on the cuda-plan test-utils stream"
    )
)]
struct NativeScoutStatus {
    used_native: bool,
    reason: String,
    load_ms: f64,
    interp_ms: f64,
}

#[cfg(all(
    test,
    feature = "test-utils",
    unix,
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod native_loader_hook {
    use std::sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Mutex, MutexGuard, PoisonError,
    };

    static LOCK: Mutex<()> = Mutex::new(());
    static STARTS: AtomicUsize = AtomicUsize::new(0);
    static RAYON_STARTS: AtomicUsize = AtomicUsize::new(0);
    static PANIC_ON_LOAD: AtomicBool = AtomicBool::new(false);

    pub(super) struct Guard<'a> {
        _lock: MutexGuard<'a, ()>,
        starts: &'static AtomicUsize,
        rayon_starts: &'static AtomicUsize,
    }

    impl Guard<'_> {
        pub(super) fn starts(&self) -> usize {
            self.starts.load(Ordering::Acquire)
        }

        pub(super) fn rayon_starts(&self) -> usize {
            self.rayon_starts.load(Ordering::Acquire)
        }
    }

    impl Drop for Guard<'_> {
        fn drop(&mut self) {
            PANIC_ON_LOAD.store(false, Ordering::Release);
            STARTS.store(0, Ordering::Release);
            RAYON_STARTS.store(0, Ordering::Release);
        }
    }

    pub(super) fn install(panic_on_load: bool) -> Guard<'static> {
        let lock = LOCK.lock().unwrap_or_else(PoisonError::into_inner);
        STARTS.store(0, Ordering::Release);
        RAYON_STARTS.store(0, Ordering::Release);
        PANIC_ON_LOAD.store(panic_on_load, Ordering::Release);
        Guard {
            _lock: lock,
            starts: &STARTS,
            rayon_starts: &RAYON_STARTS,
        }
    }

    pub(super) fn on_load_start() {
        let _ = STARTS.fetch_add(1, Ordering::AcqRel);
        if rayon::current_thread_index().is_some() {
            let _ = RAYON_STARTS.fetch_add(1, Ordering::AcqRel);
        }
        assert!(
            !PANIC_ON_LOAD.load(Ordering::Acquire),
            "injected native scout loader panic"
        );
    }
}

#[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
enum NativeLoadOutcome {
    Disabled,
    Loaded(Result<NativeSegmentProgram, TranspileError>),
    SpawnFailed(&'static str),
    WorkerPanicked(&'static str),
}

#[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
fn native_scout_enabled() -> bool {
    std::env::var_os("BINARY_JOLT_DISABLE_NATIVE_SCOUT")
        .is_none_or(|value| value.is_empty() || value == "0")
}

#[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
fn load_native_scout_with_key(
    source: &BinaryJoltProgram,
    preprocessing: &ProverPreprocessing<WhirBits>,
    protected: &ProtectedWords,
    domains: &RecordDomains,
    prepared_key: Option<PreparedSegmentKey<'_>>,
) -> Result<NativeSegmentProgram, TranspileError> {
    #[cfg(all(test, feature = "test-utils"))]
    native_loader_hook::on_load_start();
    tracing::info_span!("continuation.native_scout.warm").in_scope(|| {
        let precompile = std::env::var_os("BINARY_JOLT_PRECOMPILE_NATIVE_SCOUT")
            .is_some_and(|value| value == "1");
        if let Some(key) = prepared_key {
            if precompile {
                NativeSegmentProgram::warm_disk_cached_with_key(
                    &key,
                    source,
                    DecodeMode::DataHoles,
                    preprocessing.bytecode(),
                    Some(protected.clone()),
                    domains,
                    NativeSegmentOptions::default(),
                )
            } else {
                NativeSegmentProgram::load_disk_cached_with_key(
                    &key,
                    source,
                    DecodeMode::DataHoles,
                    preprocessing.bytecode(),
                    Some(protected.clone()),
                    domains,
                    NativeSegmentOptions::default(),
                )
            }
        } else if precompile {
            NativeSegmentProgram::warm_disk_cached(
                source,
                DecodeMode::DataHoles,
                preprocessing.bytecode(),
                Some(protected.clone()),
                domains,
                NativeSegmentOptions::default(),
            )
        } else {
            NativeSegmentProgram::load_disk_cached(
                source,
                DecodeMode::DataHoles,
                preprocessing.bytecode(),
                Some(protected.clone()),
                domains,
                NativeSegmentOptions::default(),
            )
        }
    })
}

#[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
fn load_native_scout_isolated(
    source: &BinaryJoltProgram,
    preprocessing: &ProverPreprocessing<WhirBits>,
    protected: &ProtectedWords,
    domains: &RecordDomains,
    prepared_key: Option<PreparedSegmentKey<'_>>,
) -> NativeLoadOutcome {
    if !native_scout_enabled() {
        return NativeLoadOutcome::Disabled;
    }
    if rayon::current_thread_index().is_some() {
        // Never block a Rayon worker in an OS-thread join when the loader may
        // submit parallel decode work to the same pool.
        return match catch_unwind(AssertUnwindSafe(|| {
            load_native_scout_with_key(source, preprocessing, protected, domains, prepared_key)
        })) {
            Ok(result) => NativeLoadOutcome::Loaded(result),
            Err(payload) => {
                latch_warm_teardown(true);
                record_warm_teardown_fault(|| "native scout loader thread panicked".to_owned());
                dispose_panic_payload(payload);
                NativeLoadOutcome::WorkerPanicked("native loader panicked")
            }
        };
    }
    let dispatch = tracing::dispatcher::get_default(Clone::clone);
    let panic_context = WorkerPanicContext::current();
    thread::scope(|scope| {
        let spawned = Builder::new()
            .name("jolt-native-scout-load".into())
            .spawn_scoped(scope, move || {
                panic_context.in_scope(|| {
                    tracing::dispatcher::with_default(&dispatch, || {
                        load_native_scout_with_key(
                            source,
                            preprocessing,
                            protected,
                            domains,
                            prepared_key,
                        )
                    })
                })
            });
        match spawned {
            Ok(handle) => {
                let join_latch = latch_warm_teardown_join();
                match handle.join() {
                    Ok(result) => {
                        if let Some(latch) = join_latch {
                            latch.release();
                        }
                        NativeLoadOutcome::Loaded(result)
                    }
                    Err(payload) => {
                        latch_warm_teardown(true);
                        record_warm_teardown_fault(|| {
                            "native scout loader thread panicked".to_owned()
                        });
                        dispose_panic_payload(payload);
                        NativeLoadOutcome::WorkerPanicked("native loader panicked")
                    }
                }
            }
            Err(_) => NativeLoadOutcome::SpawnFailed("native loader thread spawn failed"),
        }
    })
}

struct BlockSource<'a> {
    genesis: &'a Statement,
    source: &'a BinaryJoltProgram,
    preprocessing: &'a ProverPreprocessing<WhirBits>,
    memory: MemoryConfig,
    protected: &'a ProtectedWords,
    advice: &'a [u8],
}

impl BlockSource<'_> {
    fn tracer(&self) -> SourceTracerBackend {
        let bytecode = self.preprocessing.bytecode();
        SourceTracerBackend::for_bytecode(bytecode, DecodeMode::DataHoles)
            .with_protected_words(self.protected.clone())
    }

    fn inputs(&self) -> TraceInputs {
        TraceInputs::new(
            self.genesis.device.inputs.clone(),
            self.advice.to_vec(),
            Vec::new(),
            self.memory,
        )
    }

    fn start(&self, domains: RecordDomains, image: &[(u64, u64)]) -> StreamResult<Scout> {
        Ok(self.start_with_mode(domains, image)?.0)
    }

    fn start_with_mode(
        &self,
        domains: RecordDomains,
        image: &[(u64, u64)],
    ) -> StreamResult<(Scout, NativeScoutStatus)> {
        #[cfg(not(all(unix, any(target_arch = "aarch64", target_arch = "x86_64"))))]
        {
            self.start_interpreter_with_status(domains, image, "unsupported_target".to_owned(), 0.0)
        }
        #[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            let load_started = Instant::now();
            let outcome = load_native_scout_isolated(
                self.source,
                self.preprocessing,
                self.protected,
                &domains,
                None,
            );
            let load_ms = if matches!(outcome, NativeLoadOutcome::Disabled) {
                0.0
            } else {
                load_started.elapsed().as_secs_f64() * 1e3
            };
            self.start_with_outcome(domains, image, outcome, load_ms)
        }
    }

    #[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
    fn start_with_outcome(
        &self,
        domains: RecordDomains,
        image: &[(u64, u64)],
        outcome: NativeLoadOutcome,
        load_ms: f64,
    ) -> StreamResult<(Scout, NativeScoutStatus)> {
        let reason = match outcome {
            NativeLoadOutcome::Disabled => "disabled_by_env".to_owned(),
            NativeLoadOutcome::SpawnFailed(reason) => reason.to_owned(),
            NativeLoadOutcome::WorkerPanicked(reason) => {
                return Err(Box::new(ScoutWorkerPanic(reason)));
            }
            NativeLoadOutcome::Loaded(Err(TranspileError::WorkerPanicked(reason))) => {
                return Err(Box::new(ScoutWorkerPanic(reason)));
            }
            NativeLoadOutcome::Loaded(native) => {
                match self.finish_native_start(native, image, load_ms) {
                    Ok(started) => return Ok(started),
                    Err(reason) => reason,
                }
            }
        };
        self.start_interpreter_with_status(domains, image, reason, load_ms)
    }

    #[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
    fn finish_native_start(
        &self,
        native: Result<NativeSegmentProgram, TranspileError>,
        image: &[(u64, u64)],
        load_ms: f64,
    ) -> Result<(Scout, NativeScoutStatus), String> {
        match native {
            Ok(program) => match program.start_with_ram(self.inputs(), Some(image)) {
                Ok(scout) => Ok((
                    scout,
                    NativeScoutStatus {
                        used_native: true,
                        reason: "ok".to_owned(),
                        load_ms,
                        interp_ms: 0.0,
                    },
                )),
                Err(error) => Err(format!("start_with_ram: {error}")),
            },
            Err(error) => Err(format!("load_disk_cached: {error}")),
        }
    }

    fn start_interpreter_with_status(
        &self,
        domains: RecordDomains,
        image: &[(u64, u64)],
        reason: String,
        load_ms: f64,
    ) -> StreamResult<(Scout, NativeScoutStatus)> {
        let interp_started = Instant::now();
        let scout = self.tracer().start_interpreter_scout(
            self.source,
            self.inputs(),
            domains,
            Some(image),
        )?;
        let interp_ms = interp_started.elapsed().as_secs_f64() * 1e3;
        Ok((
            scout,
            NativeScoutStatus {
                used_native: false,
                reason,
                load_ms,
                interp_ms,
            },
        ))
    }

    #[cfg_attr(
        all(feature = "cuda-plan", feature = "test-utils"),
        expect(
            clippy::too_many_arguments,
            reason = "stream assembly keeps builder, start callback, optional prestarted scout, planner, and publisher explicit"
        )
    )]
    fn assemble<P: CutPlanner>(
        self,
        builder: ChunkBuilder<'_, WhirBits>,
        start: impl FnOnce(&Self, RecordDomains, &[(u64, u64)]) -> StreamResult<Scout> + Send,
        (plans, planner): (Option<Vec<PlannedChunk>>, &P),
        #[cfg(all(feature = "cuda-plan", feature = "test-utils"))] prestarted: Option<
            PreStartedScout,
        >,
        purpose: StreamPurpose<'_>,
        expected: Option<&[ChunkCut]>,
        publish: &mut dyn FnMut(PreparedChunk<P::Plan>) -> StreamResult<()>,
    ) -> StreamResult<()> {
        let (cutter, mut assembler) = builder.into_scout_stages()?;
        let profiled = matches!(purpose, StreamPurpose::Profiled(_));
        let (execution, recursive) = match purpose {
            StreamPurpose::Flat(execution) => (execution, false),
            StreamPurpose::Recursive | StreamPurpose::Profiled(_) => (None, true),
        };
        let (preprocessing, genesis) = (self.preprocessing, self.genesis);
        let assembly = tracing::info_span!("continuation.block.assemble");
        let mut assemble = |cut: PlannedChunk, release: &mut dyn FnMut()| -> StreamResult<()> {
            let active = assembly.enter();
            let chunk = tracing::info_span!(
                "continuation.block.assemble_chunk",
                chunk = cut.index(),
                start_ns = monotonic_ns()
            )
            .entered();
            let geometry = ChunkCut::from(cut.geometry());
            if let Some(cuts) = expected {
                geometry.check_geometry(cut.index(), cuts)?;
            }
            if recursive && cut.is_terminal() {
                check_chunks(cut.index() + 1)?;
            }
            let declared = cut.declared_profile().cloned();
            if profiled && declared.is_none() {
                return Err(CutRefusal {
                    index: cut.index(),
                    check: "missing planned capacities".into(),
                }
                .into());
            }
            let (plan, witness) =
                planner.plan_and_assemble(preprocessing, genesis, cut, |cut| {
                    assembler.assemble_planned(cut, release).map_err(Into::into)
                })?;
            let (plan, witness) = assembler.run_in_expansion_pool(|| {
                planner.prepare(&plan, &witness);
                (plan, witness)
            });
            drop(chunk);
            drop(active);
            publish((witness, geometry, declared, plan))
        };
        if let Some(plans) = plans {
            drop(cutter);
            for cut in plans {
                assemble(cut, &mut || {})?;
            }
            return Ok(());
        }
        #[cfg(all(feature = "cuda-plan", feature = "test-utils"))]
        if let Some(mut prestarted) = prestarted {
            drop(cutter);
            drop(start);
            let expanded = (|| -> StreamResult<()> {
                let Some(receive) = prestarted.receive.as_ref() else {
                    return Err("missing prestarted scout channel".into());
                };
                loop {
                    let wait = tracing::info_span!("continuation.block.plan_wait", chunk = Empty)
                        .entered();
                    let Ok(cut) = receive.recv() else {
                        break;
                    };
                    let _ = wait.record("chunk", cut.index());
                    drop(wait);
                    assemble(cut, &mut || {})?;
                }
                Ok(())
            })();
            if expanded.is_err() {
                if prestarted.warm {
                    latch_warm_teardown(true);
                }
                prestarted.cancel.store(true, Ordering::Release);
            }
            drop(prestarted.receive.take());
            expanded?;
            tracing::info_span!("continuation.block.trace_join")
                .in_scope(|| prestarted.done.recv())
                .map_err(|_| "block scout panicked")??;
            return Ok(());
        }
        let cutter = if !profiled && expected.is_none() {
            cutter.with_chunk0_streaming()
        } else {
            cutter
        };
        let dispatch = tracing::dispatcher::get_default(Clone::clone);
        let panic_context = WorkerPanicContext::current();
        // Buffered cuts own immutable RAM versions. Only the rendezvous path
        // holds the scout at the boundary until the assembler releases RAM.
        let (send, receive) = sync_channel::<PlannedChunk>(P::BUFFERED_CUTS);
        let (release_ram, wait_ram) = sync_channel(0);
        thread::scope(|scope| {
            let trace = scope.spawn(move || {
                panic_context.in_scope(|| {
                    tracing::dispatcher::with_default(&dispatch, || {
                        let _span = tracing::info_span!(
                            "continuation.block.trace",
                            start_ns = monotonic_ns()
                        )
                        .entered();
                        let execution = RefCell::new(execution);
                        cutter.plan_execution(
                            |domains, image| start(&self, domains, image),
                            |scout| self.check_halt(scout, execution.borrow_mut().as_deref_mut()),
                            |cut| {
                                if let Some(execution) = execution
                                    .borrow_mut()
                                    .as_deref_mut()
                                    .filter(|_| !cut.is_terminal())
                                {
                                    execution.count_rows(cut.admitted_rows())?;
                                }
                                tracing::info_span!(
                                    "continuation.block.trace_wait",
                                    chunk = cut.index(),
                                    start_ns = monotonic_ns()
                                )
                                .in_scope(|| {
                                    send.send(cut).map_err(|_| "chunk assembler stopped")?;
                                    if P::BUFFERED_CUTS == 0 {
                                        wait_ram.recv().map_err(|_| "chunk assembler stopped")?;
                                    }
                                    Ok::<_, &'static str>(())
                                })?;
                                Ok::<_, Box<dyn Error + Send + Sync>>(true)
                            },
                        )
                    })
                })
            });
            let expanded = (move || -> StreamResult<()> {
                loop {
                    let wait = tracing::info_span!("continuation.block.plan_wait", chunk = Empty)
                        .entered();
                    let Ok(cut) = receive.recv() else {
                        break;
                    };
                    let _ = wait.record("chunk", cut.index());
                    drop(wait);
                    assemble(cut, &mut || {
                        if P::BUFFERED_CUTS == 0 {
                            let _ = release_ram.send(());
                        }
                    })?;
                }
                Ok(())
            })();
            let traced =
                tracing::info_span!("continuation.block.trace_join").in_scope(|| trace.join());
            expanded?;
            let _ = traced.map_err(|_| "block scout panicked")??;
            Ok(())
        })
    }

    fn check_halt(
        &self,
        scout: &Scout,
        execution: Option<&mut FixtureExecution>,
    ) -> StreamResult<()> {
        let device = scout.device();
        let expected = &self.genesis.device;
        if device.panic {
            return Err("an advised terminal chunk must end at a SUCCESS halt".into());
        }
        if device.inputs != expected.inputs
            || device.trusted_advice != expected.trusted_advice
            || device.outputs != expected.outputs
            || device.memory_layout != expected.memory_layout
        {
            return Err("trace public I/O differs from statement".into());
        }
        if let Some(execution) = execution {
            let rows = scout
                .dimensions()
                .trace_length
                .checked_sub(execution.rows)
                .ok_or("fixture row count exceeds execution")?;
            execution.count_rows(rows)?;
            execution.check_halt(self.preprocessing.bytecode(), scout.checkpoint().pc)?;
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests;
