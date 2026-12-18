//! The proof state binary kernels prepare from and retire into, and the front
//! requests it serves between batches.

mod hosted;
use hosted::HostQueues;
#[cfg(not(target_os = "zkvm"))]
pub(crate) use hosted::TakeStraddleFields;
pub use hosted::{
    Host, HostMembers, MemberGroup, PublishHosted, RestoreHosted, TakeHosted, TakeHostedOutcomes,
};
mod memory;
pub use memory::{
    AddressColumn, AddressColumnState, MemoryTraceState, TakeReadChecks, ValGroup, ValueGroupState,
};

use crate::error::BinaryJoltProverError;
use crate::key::StaticRows;
use crate::optimized::routers::CycleState;
use crate::optimized::source::{ProofIdentity, SharedSource, SourcePreparation, SourceTrace};
use crate::plane::{
    BinaryWitnessView, CycleReader, DigitWord, InitialRam, OwnedWitnessBits, ReplayInput,
    SharedWords, TraceRef,
};
use crate::stages::link::cycle::prepare::LinkPreparation;
pub use crate::stages::reduce::cycles::walk::CycleWalkLanes;
use crate::stages::reduce::cycles::walk::CycleWalkState;
#[cfg(feature = "allocative")]
use allocative::Allocative;
use binary_jolt_arith::{BitsRow, Bytecode, Layout};
use binary_jolt_kernels::backend::Backend;
use binary_jolt_kernels::memory::{RamPortEvents, ReadCycles};
use binary_jolt_kernels::residency::CpuResidency;
use binary_jolt_kernels::router::cycle::CycleSupport;
use binary_jolt_kernels::router::shape::RouterShape;
use binary_jolt_kernels::source::trace::TraceView;
use binary_jolt_kernels::source::PresentGroup;
use binary_jolt_verifier::bitz::bridge::ports::OwnedPortPrefix;
use binary_jolt_verifier::grinding::{PhaseNonces, PlannedPhase};
use binary_jolt_verifier::public::routes::RouteTensors;
use binary_jolt_verifier::stages::link::keccak_port::link::KeccakPortLinkDraw;
use binary_jolt_verifier::stages::router::cycles::ports::PortLinkValues;
use binary_jolt_verifier::transcript::BinaryJoltTranscript;
use jolt_field::{JoltField, F128};
use jolt_kernels::{ApplyState, ExternalState, KernelError, LifecycleViolation};

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use thiserror::Error;

mod router;
pub use router::{CpuFieldBuffer, FoldState, FoldTables};
mod slot;
pub use router::{TakeRouterSlots, TakeRouters};
pub use slot::{CrossBatch, Slot};
mod image;
use image::ImageTablesState;
pub use image::{CompleteImage, PrepareImageTables, TakeImage};
mod tail;
pub use tail::{CompleteTail, TakeTail};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
#[error("the witness view is not the one this proof state was built from")]
pub struct ForeignWitness;

/// Kernel state for one proof. Construction installs router shapes and shared static rows.
/// Other groups and handoffs start empty. The commitment scheme owns its state.
#[cfg_attr(
    feature = "allocative",
    derive(Allocative),
    allocative(bound = "D: DigitWord, B: Backend<Table<F128>: Allocative>")
)]
pub struct BinaryProofState<D: DigitWord = u64, B: Backend = CpuResidency> {
    #[cfg_attr(feature = "allocative", allocative(skip))]
    trace: ReplayInput<D>,
    pub(crate) source: SharedSource<D>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    preparation: SourcePreparation,
    /// This state's identity, which scoped RAM receipts and resident device inputs name.
    #[cfg_attr(feature = "allocative", allocative(skip))]
    scope: ProofScope,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    witness: WitnessBinding,
    fold: FoldState,
    router_shapes: Arc<[RouterShape]>,
    pub(crate) straddle_counts: Arc<[CycleSupport; 2]>,
    pub(crate) straddle_present: [bool; 2],
    pub(crate) cycle: CycleState<D>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    pub(crate) cycle_walk: CycleWalkState,
    pub(crate) slots: CrossBatch<B>,
    memory: MemoryTraceState,
    /// Batch `memory.read`'s cycle cell while the batch prepares its members.
    #[cfg_attr(feature = "allocative", allocative(skip))]
    pub(crate) read_cycles: Option<ReadCycles>,
    address: AddressColumnState,
    pub(crate) value_group: ValueGroupState,
    static_rows: Option<StaticRows>,
    image_tables: ImageTablesState,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    hosted: HostQueues,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    port_replay: Option<PortReplayState>,
    pub(crate) links: LinkPreparation,
}

/// Proof-time snapshot captured around `ports::prepare` so device `memory.bytecode`
/// can replay the verifier's real `prepare_ports` check over all port families.
pub struct PortReplayState {
    pub prefix: Option<OwnedPortPrefix>,
    pub values: PortLinkValues,
    pub keccak_addresses: Vec<F128>,
    pub keccak_draws: Vec<KeccakPortLinkDraw>,
    pub keccak_headers: Vec<Vec<[u32; 4]>>,
    pub nonces: PhaseNonces,
    pub plan: Vec<PlannedPhase>,
    transcript: BinaryJoltTranscript,
}

impl PortReplayState {
    pub fn new(
        prefix: Option<OwnedPortPrefix>,
        values: PortLinkValues,
        keccak_addresses: Vec<F128>,
        nonces: PhaseNonces,
        plan: Vec<PlannedPhase>,
        transcript: &BinaryJoltTranscript,
    ) -> Self {
        let mut snapshot = BinaryJoltTranscript::new_with_seed(&[0u8; 32].into(), &0u64, [0; 32]);
        snapshot.duplex_sponge_state = transcript.duplex_sponge_state.clone();
        Self {
            prefix,
            values,
            keccak_addresses,
            keccak_draws: Vec::new(),
            keccak_headers: Vec::new(),
            nonces,
            plan,
            transcript: snapshot,
        }
    }

    pub fn with_peer_draws(
        mut self,
        keccak_draws: Vec<KeccakPortLinkDraw>,
        keccak_headers: Vec<Vec<[u32; 4]>>,
    ) -> Self {
        self.keccak_draws = keccak_draws;
        self.keccak_headers = keccak_headers;
        self
    }

    pub fn clone_transcript(&self) -> BinaryJoltTranscript {
        let mut copy = BinaryJoltTranscript::new_with_seed(&[0u8; 32].into(), &0u64, [0; 32]);
        copy.duplex_sponge_state = self.transcript.duplex_sponge_state.clone();
        copy
    }
}

pub(crate) struct SetPortReplay(pub PortReplayState);

impl<D: DigitWord, B: Backend> ApplyState<SetPortReplay> for BinaryProofState<D, B> {
    type Output = ();

    fn apply_state(&mut self, request: SetPortReplay) {
        self.port_replay = Some(request.0);
    }
}

impl<D: DigitWord, B: Backend> ExternalState for BinaryProofState<D, B> {}

/// A proof state's identity: a counter value no other state of this process
/// carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProofScope(u64);

static SCOPES: AtomicU64 = AtomicU64::new(0);

impl ProofScope {
    #[cfg(feature = "test-utils")]
    pub fn fixture() -> Result<Self, KernelError<F128>> {
        Self::issue()
    }

    pub fn issue() -> Result<Self, KernelError<F128>> {
        SCOPES
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |scopes| {
                scopes.checked_add(1)
            })
            .map(Self)
            .map_err(|_| KernelError::geometry("proof state identities are exhausted"))
    }
}

/// The owners of the witness a state was built from. The retained `Arc`s keep
/// their addresses from being reused while the state lives, so pointer equality
/// identifies the owner, not merely equal contents.
struct WitnessBinding {
    layout: Layout,
    bytecode: Arc<Bytecode>,
    bits: OwnedWitnessBits,
    cycle_count: usize,
    ram_ports: Option<Box<ScopedRamBinding>>,
}

struct ScopedRamBinding {
    events: RamPortEvents,
    initial: SharedWords,
}

impl WitnessBinding {
    fn of(common: BinaryWitnessView<'_>) -> Result<Self, KernelError<F128>> {
        let ram_ports = if common.ram_ports.is_empty() {
            None
        } else {
            Some(Box::new(ScopedRamBinding {
                events: common.ram_ports.clone(),
                initial: Arc::clone(common.initial_ram.shared()?),
            }))
        };
        Ok(Self {
            layout: common.layout.clone(),
            bytecode: Arc::clone(common.bytecode),
            bits: OwnedWitnessBits::of(common.bits),
            cycle_count: common.cycle_count,
            ram_ports,
        })
    }

    fn matches(&self, common: BinaryWitnessView<'_>) -> bool {
        self.bits.matches(common.bits)
            && Arc::ptr_eq(&self.bytecode, common.bytecode)
            && self.layout == *common.layout
            && self.cycle_count == common.cycle_count
    }
}

impl<D: DigitWord> BinaryProofState<D> {
    /// By memory.read and memory.value the router queues must be empty.
    /// Bytecode members are queued only after both native stages finish.
    pub fn ensure_native(&self, _batch: &'static str) -> Result<(), BinaryJoltProverError> {
        if self.hosted.has_pending() {
            return Err(BinaryJoltProverError::Prover(
                KernelError::geometry("native batch cannot host members").into(),
            ));
        }
        Ok(())
    }

    /// `routes` must be derived from the trace's layout: router short reads its
    /// supports from these shapes rather than from its relation.
    pub(crate) fn new(
        trace: TraceRef<'_, D>,
        routes: &RouteTensors,
        static_rows: Option<StaticRows>,
    ) -> Result<Self, KernelError<F128>> {
        let shapes = tracing::info_span!("router.shapes")
            .in_scope(|| Self::router_shapes_of(trace, routes))?;
        Self::with_router_shapes(trace, shapes.into(), static_rows)
    }

    pub(crate) fn with_router_shapes(
        trace: TraceRef<'_, D>,
        shapes: Arc<[RouterShape]>,
        static_rows: Option<StaticRows>,
    ) -> Result<Self, KernelError<F128>> {
        let common = trace.plane_view();
        let view = trace.replay();
        Ok(Self {
            trace: view,
            source: SharedSource::default(),
            preparation: SourcePreparation::Cpu,
            scope: ProofScope::issue()?,
            witness: WitnessBinding::of(common)?,
            fold: FoldState::Unwritten,
            router_shapes: shapes,
            straddle_counts: Arc::default(),
            straddle_present: [false; 2],
            cycle: CycleState::Unprepared,
            cycle_walk: CycleWalkState::default(),
            slots: CrossBatch::default(),
            memory: MemoryTraceState::Unwritten,
            read_cycles: None,
            address: AddressColumnState::Unwritten,
            value_group: ValueGroupState::Unprepared,
            static_rows,
            image_tables: ImageTablesState::Unwritten,
            hosted: HostQueues::default(),
            port_replay: None,
            links: LinkPreparation::default(),
        })
    }

    /// State for standalone adapter runs, with the canonical lane routes of the
    /// witness layout and no static rows.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn for_witness(trace: TraceRef<'_, D>) -> Result<Self, KernelError<F128>> {
        let routes =
            RouteTensors::lane(trace.plane_view().layout, false).map_err(KernelError::backend)?;
        Self::new(trace, &routes, None)
    }

    /// Pairs the state's trace view with `common`'s layout, bytecode and
    /// committed rows; `common` must view the witness the state was built from.
    pub fn cycle_reader<'a>(
        &'a self,
        common: BinaryWitnessView<'a>,
    ) -> Result<CycleReader<'a, D>, KernelError<F128>> {
        Ok(CycleReader::new(common, self.trace.host()?))
    }

    pub(crate) fn host_replay_trace(&self) -> Result<Arc<TraceView<D>>, KernelError<F128>> {
        self.trace.host().map(Arc::clone)
    }

    /// Whether host replay trace words are available for CPU link kernels.
    pub fn has_host_replay_trace(&self) -> bool {
        self.trace.host().is_ok()
    }

    /// Strips host replay words so device tests verify resident-only execution
    /// without any fallback to `host_replay_trace()`.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn drop_host_replay_trace_for_test(&mut self) {
        if let ReplayInput::Host(trace) = &self.trace {
            self.trace = ReplayInput::DeviceOnly {
                layout: Arc::clone(trace.layout()),
                bytecode: Arc::clone(trace.bytecode()),
                cycles: trace.cycles(),
                decode_plan: trace.decode_plan(),
            };
        }
    }

    /// The canonical encoded bytecode retained by preprocessing, when present.
    pub fn encoded_bytecode(&self) -> Option<&[BitsRow]> {
        self.static_rows
            .as_ref()
            .and_then(StaticRows::bytecode_rows)
    }

    /// Proof-time port replay inputs captured when `ports::prepare` queued port members.
    pub fn port_replay(&self) -> Option<&PortReplayState> {
        self.port_replay.as_ref()
    }

    /// The preprocessing rows shared into this proof; only `for_witness` state lacks them.
    pub(crate) fn static_rows<F: JoltField>(&self) -> Result<&StaticRows, KernelError<F>> {
        self.static_rows.as_ref().ok_or(KernelError::Lifecycle {
            resource: "static rows",
            violation: LifecycleViolation::Unwritten,
        })
    }
}

impl<D: DigitWord> BinaryProofState<D> {
    pub(crate) fn prover_self_checks(&self) -> bool {
        match &self.trace {
            ReplayInput::Host(_) => true,
            #[cfg(any(test, feature = "test-utils"))]
            ReplayInput::DeviceOnly { .. } => false,
        }
    }

    pub fn with_preparation(mut self, preparation: SourcePreparation) -> Self {
        self.preparation = preparation;
        self
    }

    #[cfg(feature = "test-utils")]
    pub(crate) fn preparation(&self) -> &SourcePreparation {
        &self.preparation
    }

    /// Identifies inputs and receipts that may only be reused within this proof.
    pub fn proof_scope(&self) -> ProofScope {
        self.scope
    }

    pub(crate) fn has_scoped_ram(&self) -> bool {
        self.witness.ram_ports.is_some()
    }

    pub(crate) fn check_scoped_ram_witness(
        &self,
        common: BinaryWitnessView<'_>,
    ) -> Result<(), KernelError<F128>> {
        let matches = self.witness.ram_ports.as_ref().is_some_and(|ram| {
            ram.events.shares_source(common.ram_ports)
                && matches!(common.initial_ram, InitialRam::Shared(words) if Arc::ptr_eq(words, &ram.initial))
        });
        if matches && self.witness.matches(common) {
            Ok(())
        } else {
            Err(KernelError::backend(ForeignWitness))
        }
    }

    /// Canonical lazy source preparation, shared by every optimized consumer.
    pub fn prepare_source(&mut self) -> Result<SourceTrace<D>, KernelError<F128>> {
        self.prepare_shared_source_inner()
    }

    fn ensure_source(&mut self) -> Result<(), KernelError<F128>> {
        if self.source.is_prepared() {
            Ok(())
        } else {
            self.prepare_source().map(|_| ())
        }
    }

    fn prepare_shared_source_inner(&mut self) -> Result<SourceTrace<D>, KernelError<F128>> {
        if let Some(trace) = self.source.prepared_trace() {
            return Ok(trace);
        }
        #[expect(unused_mut, reason = "only a device seal retains Bits")]
        let mut identity = self.source_identity();
        self.source.prepare(
            self.trace.host()?,
            &self.router_shapes,
            &self.preparation,
            identity,
        )
    }

    fn source_identity(&self) -> ProofIdentity {
        ProofIdentity { scope: self.scope }
    }
}

/// Batch `reduce.cycles`'s inputs for a backend that proves its chunk members.
/// The RAM chunks come from [`BinaryProofState::take_ram_group`].
impl<D: DigitWord> BinaryProofState<D> {
    /// The source's bytecode chunks, given out once, after [`Self::prepare_source`].
    pub fn take_bytecode_group(&mut self) -> Result<PresentGroup, KernelError<F128>> {
        self.source.take_bytecode_group()
    }

    /// The source's position chunks, which the mirror test reads; given out
    /// once, after [`Self::prepare_source`].
    pub fn take_pos_group(&mut self) -> Result<PresentGroup, KernelError<F128>> {
        self.source.take_pos_group()
    }

    /// Takes the inputs that the bytecode and RAM product preparations
    /// registered for the cycle walk, once, after both preparations and before
    /// the mirror's forms the walk. The CPU members of both products can then
    /// no longer prove, so the caller must prove them. Any other call is a
    /// lifecycle error that takes nothing. Under a capture term the bytecode
    /// product is never registered, and RAM stays with its CPU member.
    pub fn take_cycle_walk_lanes(&mut self) -> Result<CycleWalkLanes, KernelError<F128>> {
        self.cycle_walk.take_lanes()
    }
}

/// Inspection and seeding of the migrated handoffs for standalone adapter runs.
#[cfg(any(test, feature = "test-utils"))]
impl<D: DigitWord> BinaryProofState<D> {
    pub fn fold_state(&self) -> &FoldState {
        &self.fold
    }

    pub fn replace_fold_state(&mut self, state: FoldState) -> FoldState {
        std::mem::replace(&mut self.fold, state)
    }

    pub fn source_mut(&mut self) -> &mut SharedSource<D> {
        &mut self.source
    }

    pub fn slots(&self) -> &CrossBatch<CpuResidency> {
        &self.slots
    }

    pub fn slots_mut(&mut self) -> &mut CrossBatch<CpuResidency> {
        &mut self.slots
    }

    pub fn memory_state(&self) -> &MemoryTraceState {
        &self.memory
    }

    pub fn address_state(&self) -> &AddressColumnState {
        &self.address
    }

    pub fn value_group_state(&self) -> &ValueGroupState {
        &self.value_group
    }
}

/// The concrete device producers whose complete stage controls publication.
pub enum DeviceBatch {
    Routers,
    RouterSlots,
    ReadChecks,
    Value,
}

impl DeviceBatch {}

/// Commits or cancels the device producer from the complete captured stage
/// result, including the recorder and checked output construction.
pub struct CompleteDeviceBatch<T> {
    pub batch: DeviceBatch,
    pub stage: Result<T, BinaryJoltProverError>,
}

impl<D: DigitWord, T> ApplyState<CompleteDeviceBatch<T>> for BinaryProofState<D> {
    type Output = Result<T, BinaryJoltProverError>;
    fn apply_state(&mut self, request: CompleteDeviceBatch<T>) -> Self::Output {
        if matches!(request.batch, DeviceBatch::Routers) {
            // Device rounds read the registrations without taking the CPU core.
            // Release their tables when the stage has published its outcomes.
            self.cycle = CycleState::Taken;
            self.links.attached = None;
        }
        request.stage
    }
}

/// Captures the original bytecode source before the complete address stage starts.
pub struct TakeBytecode;
impl<D: DigitWord> ApplyState<TakeBytecode> for BinaryProofState<D> {
    type Output = Result<(), BinaryJoltProverError>;
    fn apply_state(&mut self, _: TakeBytecode) -> Self::Output {
        Ok(())
    }
}

/// Completes bytecode rounds, derived evaluations, columns and verifier stage checks.
pub struct CompleteBytecode<T> {
    pub stage: Result<T, BinaryJoltProverError>,
}
impl<D: DigitWord, T> ApplyState<CompleteBytecode<T>> for BinaryProofState<D> {
    type Output = Result<T, BinaryJoltProverError>;
    fn apply_state(&mut self, request: CompleteBytecode<T>) -> Self::Output {
        request.stage
    }
}

/// Runs a test closure on the proof state held by a kernel context.
#[cfg(any(test, feature = "test-utils"))]
pub struct WithState<F>(pub F);

#[cfg(any(test, feature = "test-utils"))]
impl<D: DigitWord, F: FnOnce(&mut BinaryProofState<D>) -> T, T> ApplyState<WithState<F>>
    for BinaryProofState<D>
{
    type Output = T;
    fn apply_state(&mut self, WithState(f): WithState<F>) -> T {
        f(self)
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "fixture failures fail the test"
)]
mod tests;
