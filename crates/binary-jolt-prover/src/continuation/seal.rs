use super::{
    advice::ChunkAdvice,
    certificate::{CertificateInput, ChunkReceipt, PendingCertificate},
    resources, AssembledChunk, BuiltChunk, CertificateWorker, ChunkWitness, ChunkingError,
    PendingChunk, ProvenChunk, SkippedChunk,
};
use crate::{
    backend::BinaryJoltBackend,
    commitment::BitsCommitmentProver,
    error::BinaryJoltProverError,
    optimized::source::SourcePreparation,
    plane::{BinaryJoltWitness, WitnessTrace},
    prover::{
        prove_admitted_imported_owned, prove_admitted_with_advice_owned, prove_cpu_owned,
        CpuBackend, ProverPreprocessing, ProvingBackend, WitnessAdmission,
    },
};
use binary_jolt_arith::{records::ExecutionRecords, BitsRow, SHEET_COLUMNS};
use binary_jolt_kernels::memory::ports::{RamPortBuffers, RamPortWord};
use binary_jolt_pcs::{release_large_slabs, snapshot::Snapshot};
use binary_jolt_tracer::segment::ColumnBuffers;
use binary_jolt_verifier::snapshot::{SnapshotCertificate, SnapshotRequest};
use binary_jolt_verifier::{
    advice::CheckedAdvisedExecution,
    continuation::Continuation,
    join::ChunkProof,
    snapshot::{SnapshotContext, SnapshotIdentity},
    statement::Statement,
    transcript::Identity,
    verifier::{verify, Chunk, VerifyRequest},
};
use jolt_field::F128;
use std::collections::VecDeque;
use std::mem::size_of;
use std::sync::{
    mpsc::{channel, Sender},
    Arc, Mutex, PoisonError, Weak,
};
use std::thread::{self, Builder, JoinHandle};

struct PendingSeal {
    index: usize,
    snapshot: SealSnapshot,
    receipt: Option<ChunkReceipt>,
}

/// Side of a continuation snapshot request within one chunk: incoming from the
/// predecessor cut or outgoing to the successor cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SnapshotSlotSide {
    Incoming,
    Outgoing,
}

/// A committed snapshot lease that can move to the certificate worker.
pub trait ResidentSnapshot: Send {
    fn identity(&self) -> SnapshotIdentity;

    /// Non-zero generation identifying this exclusive resident slot lease.
    fn generation(&self) -> u64 {
        1
    }

    /// Transitions an outgoing snapshot lease to incoming for the successor cut.
    fn promote_to_incoming(&self) {}

    /// Announces that the sealer will consume this lease to open its certificate.
    fn begin_retirement(&self) {}

    /// Cancels an in-flight or unconsumed lease so no readable result survives.
    fn cancel(&self) {}

    /// Thread-safe hook invoked by [`CertificateWorker::cancel_and_drain`] to
    /// cancel both device and pinned copy destinations while an opening is in flight.
    fn cancel_handle(&self) -> Option<Arc<dyn Fn() + Send + Sync>> {
        None
    }

    fn prove_certificate(
        self: Box<Self>,
        context: &SnapshotContext,
        out: &SnapshotRequest,
        input: &SnapshotRequest,
        seals: &[[u8; 32]; 2],
    ) -> Result<SnapshotCertificate, ChunkingError>;

    /// Proves a certificate after verifying the 32-byte authorization digest
    /// and slot generation. Device backends override this to enforce the C2
    /// two-copy protocol and generation binding.
    fn prove_certificate_authorized(
        self: Box<Self>,
        context: &SnapshotContext,
        generation: u64,
        authorization: [u8; 32],
        out: &SnapshotRequest,
        input: &SnapshotRequest,
        seals: &[[u8; 32]; 2],
    ) -> Result<SnapshotCertificate, ChunkingError> {
        if generation != self.generation() {
            return Err(ChunkingError::Dimension);
        }
        let expected = super::certificate::worker_authorization_digest(
            context, generation, out, input, seals,
        )?;
        if expected != authorization {
            return Err(ChunkingError::Dimension);
        }
        self.prove_certificate(context, out, input, seals)
    }
}

/// Snapshot support shared by the witness producer and the proving session.
pub trait ContinuationSnapshots: Sync {
    /// Lets the producer start host trace prebuild as soon as trace expansion completes.
    fn on_trace_expanded(&self, _index: usize, _witness: &BinaryJoltWitness) {}

    /// Lets the producer prepare host trace inputs while the preceding chunk seals.
    fn prebuild_expansion(&self, _index: usize, _witness: &BinaryJoltWitness) {}

    /// Commits the canonical snapshot of a dense RAM image. `used_words` is
    /// the extent through its last nonzero word.
    fn commit(
        &self,
        image: &[u64],
        used_words: usize,
    ) -> Result<Box<dyn ResidentSnapshot>, ChunkingError>;

    /// Commits the canonical outgoing snapshot for `cut` from a dense RAM
    /// image. Backends that retain multiple equal-root slots override this to
    /// bind each lease to its cut and generation.
    fn commit_for_cut(
        &self,
        cut: u32,
        image: &[u64],
        used_words: usize,
    ) -> Result<Box<dyn ResidentSnapshot>, ChunkingError> {
        let _ = cut;
        self.commit(image, used_words)
    }

    /// Evaluates the live snapshot's packed columns at the supplied row point.
    /// A snapshot supplied by the host has no resident lease and returns `None`.
    fn columns(
        &self,
        snapshot: SnapshotIdentity,
        row: &[F128],
    ) -> Result<Option<Box<[F128; SHEET_COLUMNS]>>, BinaryJoltProverError>;

    /// Evaluates the packed columns for the live snapshot bound to `(cut, side)`.
    /// Backends that track concurrent equal-root incoming and outgoing slots
    /// override this to resolve by side and cut without ambiguity.
    fn columns_for_cut(
        &self,
        cut: u32,
        side: SnapshotSlotSide,
        snapshot: SnapshotIdentity,
        row: &[F128],
    ) -> Result<Option<Box<[F128; SHEET_COLUMNS]>>, BinaryJoltProverError> {
        let _ = (cut, side);
        self.columns(snapshot, row)
    }
}

pub(super) enum SealSnapshot {
    Host(Box<Snapshot>),
    Resident(Box<dyn ResidentSnapshot>),
}

impl SealSnapshot {
    pub(super) fn identity(&self) -> SnapshotIdentity {
        match self {
            Self::Host(snapshot) => snapshot.identity(),
            Self::Resident(snapshot) => snapshot.identity(),
        }
    }

    pub(super) fn host(&self) -> Option<&Snapshot> {
        match self {
            Self::Host(snapshot) => Some(snapshot),
            Self::Resident(_) => None,
        }
    }

    pub(super) fn generation(&self) -> u64 {
        match self {
            Self::Host(_) => 1,
            Self::Resident(snapshot) => snapshot.generation(),
        }
    }

    pub(super) fn cancel(&self) {
        if let Self::Resident(snapshot) = self {
            snapshot.cancel();
        }
    }

    pub(super) fn cancel_handle(&self) -> Option<Arc<dyn Fn() + Send + Sync>> {
        match self {
            Self::Host(_) => None,
            Self::Resident(snapshot) => snapshot.cancel_handle(),
        }
    }

    pub(super) fn prove_certificate_authorized(
        self,
        context: &SnapshotContext,
        generation: u64,
        authorization: [u8; 32],
        out: &SnapshotRequest,
        input: &SnapshotRequest,
        seals: &[[u8; 32]; 2],
    ) -> Result<SnapshotCertificate, ChunkingError> {
        match self {
            Self::Host(snapshot) => {
                let expected = super::certificate::worker_authorization_digest(
                    context, generation, out, input, seals,
                )?;
                if expected != authorization {
                    return Err(ChunkingError::Dimension);
                }
                Ok(snapshot.prove_certificate(context, out, input, seals)?)
            }
            Self::Resident(snapshot) => snapshot.prove_certificate_authorized(
                context,
                generation,
                authorization,
                out,
                input,
                seals,
            ),
        }
    }

    fn defer_host_codeword(&mut self) {
        if let Self::Host(snapshot) = self {
            snapshot.defer_codeword();
        }
    }

    fn begin_retirement(&self) {
        if let Self::Resident(snapshot) = self {
            snapshot.begin_retirement();
        }
    }

    fn promote_to_incoming(&self) {
        if let Self::Resident(snapshot) = self {
            snapshot.promote_to_incoming();
        }
    }
}

enum SealState {
    First,
    Next(Box<PendingSeal>),
    Closed,
}

const MAX_RECYCLE_RAM_WORDS: usize = (512 << 20) / size_of::<u64>();
const MAX_RECYCLE_SPARSE_WORDS: usize = (512 << 20) / size_of::<(u64, u64)>();
const MAX_RECYCLE_PORT_WORDS: usize = (768 << 20) / size_of::<RamPortWord>();
const MAX_RECYCLE_PORT_STARTS: usize = (64 << 20) / size_of::<(usize, usize)>();
const MAX_RECYCLE_PRECOMPILE_BYTES: usize = 256 << 20;

/// Host buffers reclaimed from a retired chunk for reuse in a later chunk of
/// the same block.
pub(super) struct RecycledChunkBuffers {
    pub(super) columns: ColumnBuffers<u64>,
    pub(super) final_ram: Option<Vec<u64>>,
    pub(super) initial_ram: Option<Vec<(u64, u64)>>,
    pub(super) port_starts: Vec<(usize, usize)>,
    pub(super) port_words: Vec<RamPortWord>,
    pub(super) precompile_records: Option<ExecutionRecords>,
}

struct RetiredWitness {
    chunk: usize,
    buffers: Option<(WitnessAdmission, BinaryJoltWitness)>,
}

impl Drop for RetiredWitness {
    fn drop(&mut self) {
        if let Some(buffers) = self.buffers.take() {
            tracing::info_span!("rv64i.witness_drop", chunk = self.chunk)
                .in_scope(|| drop(buffers));
        }
    }
}

fn release_retired_witness(mut retired: Box<RetiredWitness>) {
    let _span = tracing::info_span!("rv64i.witness_drop", chunk = retired.chunk).entered();
    let Some((admission, witness)) = retired.buffers.take() else {
        return;
    };
    let columns = match &witness.trace {
        WitnessTrace::Narrow(packed) => packed.trace.column_identity().upgrade(),
        WitnessTrace::Wide(_) => None,
    };
    let mut bits = Arc::clone(witness.bits());
    let mut final_ram = Arc::clone(&witness.final_ram);
    drop(admission);
    drop(witness);
    let mut cols = columns.and_then(|c| Arc::try_unwrap(c).ok());
    let mut u64_slabs: Vec<&mut [u64]> = Vec::with_capacity(8);
    if let Some(cols) = &mut cols {
        for word in &mut cols.words {
            u64_slabs.push(word.as_mut_slice());
        }
        u64_slabs.push(cols.digits.as_mut_slice());
    }
    if let Some(ram) = Arc::get_mut(&mut final_ram) {
        u64_slabs.push(ram.as_mut_slice());
    }
    let mut row_slabs: Vec<&mut [BitsRow]> = Vec::with_capacity(1);
    if let Some(rows) = Arc::get_mut(&mut bits) {
        row_slabs.push(rows);
    }
    release_large_slabs(&mut u64_slabs, &mut row_slabs);
    drop((u64_slabs, row_slabs));
    drop((cols, bits, final_ram));
}

/// Request-scoped background worker that releases unrecycled terminal/abandoned
/// witness slabs off the seal thread and joins before the block request returns.
pub struct RetirementDropper {
    sender: Option<Sender<Box<RetiredWitness>>>,
    worker: Option<JoinHandle<()>>,
    warm: bool,
}

impl Drop for RetirementDropper {
    fn drop(&mut self) {
        if !self.warm {
            drop(self.sender.take());
            if let Some(handle) = self.worker.take() {
                let _ = handle.join();
            }
            return;
        }
        let _lease = crate::prover::enter_warm_teardown_lease(thread::panicking());
        drop(self.sender.take());
        if let Some(handle) = self.worker.take() {
            if let Err(payload) = handle.join() {
                crate::prover::record_warm_teardown_fault(|| {
                    "witness retirement thread panicked".to_owned()
                });
                crate::prover::dispose_panic_payload(payload);
            }
        }
    }
}

pub(super) struct RetirementSlot {
    capacity: usize,
    pending: Mutex<VecDeque<Box<RetiredWitness>>>,
    dropper: Mutex<Option<Sender<Box<RetiredWitness>>>>,
}

impl Default for RetirementSlot {
    fn default() -> Self {
        Self::with_capacity(1)
    }
}

impl Drop for RetirementSlot {
    fn drop(&mut self) {
        let pending = std::mem::take(
            self.pending
                .get_mut()
                .unwrap_or_else(PoisonError::into_inner),
        );
        if pending.is_empty() {
            return;
        }
        let sender = self
            .dropper
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        for retired in pending {
            if let Some(tx) = &sender {
                let _ = tx.send(retired);
            } else {
                drop(retired);
            }
        }
    }
}

impl RetirementSlot {
    fn with_capacity(capacity: usize) -> Self {
        Self {
            capacity,
            pending: Mutex::new(VecDeque::with_capacity(capacity)),
            dropper: Mutex::new(None),
        }
    }

    fn push(&self, retired: RetiredWitness) -> Option<RetiredWitness> {
        let mut pending = self.pending.lock().unwrap_or_else(PoisonError::into_inner);
        if pending.len() < self.capacity {
            pending.push_back(Box::new(retired));
            None
        } else {
            Some(retired)
        }
    }

    fn take(&self) -> Option<Box<RetiredWitness>> {
        self.pending
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop_back()
    }

    fn set_dropper(&self, tx: Sender<Box<RetiredWitness>>) {
        *self.dropper.lock().unwrap_or_else(PoisonError::into_inner) = Some(tx);
    }

    pub(super) fn recycle(&self) -> Option<RecycledChunkBuffers> {
        let retired = self.take()?;
        let (_, witness) = retired.buffers.as_ref()?;
        let WitnessTrace::Narrow(packed) = &witness.trace else {
            return None;
        };
        let columns = packed.trace.column_identity().upgrade()?;
        let bits = Arc::clone(witness.bits());
        let final_ram = Arc::clone(&witness.final_ram);
        let initial_ram = Arc::clone(&witness.initial_ram);
        let ram_ports = witness.ram_ports.clone();
        let precompile_records = witness.precompile_records.clone();
        // Admission and its family witnesses can share these allocations.
        drop(retired);
        let columns = Arc::try_unwrap(columns).ok()?;
        let final_ram = Arc::try_unwrap(final_ram)
            .ok()
            .filter(|ram| ram.capacity() <= MAX_RECYCLE_RAM_WORDS);
        let initial_ram = Arc::try_unwrap(initial_ram)
            .ok()
            .filter(|ram| ram.capacity() <= MAX_RECYCLE_SPARSE_WORDS)
            .map(|mut ram| {
                ram.clear();
                ram
            });
        let (port_starts, port_words) = ram_ports
            .try_into_buffers()
            .map(|RamPortBuffers { starts, words }| {
                let starts = if starts.capacity() <= MAX_RECYCLE_PORT_STARTS {
                    starts
                } else {
                    Vec::new()
                };
                let words = if words.capacity() <= MAX_RECYCLE_PORT_WORDS {
                    words
                } else {
                    Vec::new()
                };
                (starts, words)
            })
            .unwrap_or_default();
        let precompile_records = precompile_records
            .and_then(|records| Arc::try_unwrap(records).ok())
            .map(|mut records| {
                records.bigint.clear();
                records.keccak.clear();
                records.gf.clear();
                records.carryless.clear();
                records
            })
            .filter(|records| {
                let bytes = records
                    .bigint
                    .capacity()
                    .saturating_mul(160)
                    .saturating_add(records.keccak.capacity().saturating_mul(512));
                bytes <= MAX_RECYCLE_PRECOMPILE_BYTES
            });
        Some(RecycledChunkBuffers {
            columns: (columns.words, columns.digits, bits),
            final_ram,
            initial_ram,
            port_starts,
            port_words,
            precompile_records,
        })
    }
}

fn retirement_slot() -> (Weak<RetirementSlot>, impl Fn() + Send + 'static) {
    let slot = Arc::new(RetirementSlot::default());
    (Arc::downgrade(&slot), move || drop(slot.take()))
}

impl RetiredWitness {
    fn release(
        slot: Option<&Weak<RetirementSlot>>,
        dropper: Option<&Sender<Box<RetiredWitness>>>,
        chunk: usize,
        admission: WitnessAdmission,
        witness: BinaryJoltWitness,
    ) {
        let mut retired = Self {
            chunk,
            buffers: Some((admission, witness)),
        };
        if let Some(slot) = slot.and_then(Weak::upgrade) {
            let Some(overflow) = slot.push(retired) else {
                return;
            };
            retired = overflow;
        }
        if let Some(tx) = dropper {
            let _ = tx.send(Box::new(retired));
        }
    }
}

// keep: (c) only one retired witness can wait, even if the producer stops early
#[cfg(all(test, feature = "test-programs"))]
#[test]
fn retired_witness_is_bounded_and_released_on_disconnect() -> Result<(), BinaryJoltProverError> {
    use crate::test_programs::{program_fixture, Program};

    let (slot, retire) = retirement_slot();
    let release = |target, chunk| {
        let (statement, pp, witness) = program_fixture(Program::CountingLoop, 6);
        let (_, admission) = WitnessAdmission::new(&pp, &statement, &witness)?;
        let ram = Arc::downgrade(&witness.final_ram);
        RetiredWitness::release(target, None, chunk, admission, witness);
        Ok::<_, BinaryJoltProverError>(ram)
    };
    let first = release(Some(&slot), 0)?;
    assert!(first.upgrade().is_some());
    assert!(release(Some(&slot), 1)?.upgrade().is_none());
    retire();
    assert!(first.upgrade().is_none());
    let pending = release(Some(&slot), 2)?;
    drop(retire);
    assert!(pending.upgrade().is_none());
    assert!(release(Some(&slot), 3)?.upgrade().is_none());
    assert!(release(None, 4)?.upgrade().is_none());
    Ok(())
}

/// Proves ordered witnesses and joins adjacent receipts without retaining witnesses.
/// A failed or terminal proof closes the sealer. Whole-execution admission and
/// seam verification still belong to the verifier's `join::compose`.
pub struct ChunkSealer<'a, S: BitsCommitmentProver, B: ProvingBackend = CpuBackend> {
    preprocessing: &'a ProverPreprocessing<S>,
    parameters: &'a S::TraceParameters,
    identity: Identity,
    backend: &'a BinaryJoltBackend<F128>,
    proving: &'a B,
    state: SealState,
    retirement: Weak<RetirementSlot>,
    dropper: Option<Sender<Box<RetiredWitness>>>,
    pub(super) advice: Option<ChunkAdvice>,
}

impl<'a, S: BitsCommitmentProver, B: ProvingBackend> ChunkSealer<'a, S, B> {
    pub(super) fn new_with_backend(
        preprocessing: &'a ProverPreprocessing<S>,
        parameters: &'a S::TraceParameters,
        identity: Identity,
        backend: &'a BinaryJoltBackend<F128>,
        proving: &'a B,
    ) -> Self {
        Self {
            preprocessing,
            parameters,
            identity,
            backend,
            proving,
            state: SealState::First,
            retirement: Weak::new(),
            dropper: None,
            advice: None,
        }
    }

    fn register_retirement(&mut self, slot: Weak<RetirementSlot>) {
        if !cfg!(any(target_os = "zkvm", feature = "continuation-heap")) {
            self.retirement = slot;
        }
    }

    /// Spawns a request-scoped background thread to release unrecycled retired
    /// witness slabs off the seal thread. Dropping the returned handle joins it.
    pub fn spawn_dropper(&mut self) -> Result<RetirementDropper, ChunkingError> {
        self.spawn_dropper_with_policy(false)
    }

    /// Warm-runner variant of [`spawn_dropper`](Self::spawn_dropper) with
    /// watchdog-bounded join and fault reporting on drop.
    pub fn spawn_warm_dropper(&mut self) -> Result<RetirementDropper, ChunkingError> {
        self.spawn_dropper_with_policy(true)
    }

    fn spawn_dropper_with_policy(
        &mut self,
        warm: bool,
    ) -> Result<RetirementDropper, ChunkingError> {
        if cfg!(any(target_os = "zkvm", feature = "continuation-heap")) {
            return Ok(RetirementDropper {
                sender: None,
                worker: None,
                warm,
            });
        }
        let (tx, rx) = channel::<Box<RetiredWitness>>();
        let dispatch = tracing::dispatcher::get_default(Clone::clone);
        let handle = Builder::new()
            .name("witness-drop".into())
            .spawn(move || {
                tracing::dispatcher::with_default(&dispatch, || {
                    while let Ok(retired) = rx.recv() {
                        release_retired_witness(retired);
                    }
                });
            })
            .map_err(|error| BinaryJoltProverError::Scheme(Box::new(error)))?;
        if let Some(slot) = self.retirement.upgrade() {
            slot.set_dropper(tx.clone());
        }
        self.dropper = Some(tx.clone());
        Ok(RetirementDropper {
            sender: Some(tx),
            worker: Some(handle),
            warm,
        })
    }

    /// Call the returned function on the assembly thread after each blocking
    /// handoff. Cut k is then dead before that thread allocates cut k + 2.
    #[doc(hidden)]
    pub fn producer_retirement(&mut self) -> impl Fn() + Send + 'static {
        let (slot, retire) = retirement_slot();
        self.register_retirement(slot);
        retire
    }

    pub(super) fn recycle_columns(&mut self, capacity: usize) -> Arc<RetirementSlot> {
        let slot = Arc::new(RetirementSlot::with_capacity(capacity));
        if let Some(tx) = self.dropper.clone() {
            slot.set_dropper(tx);
        }
        self.register_retirement(Arc::downgrade(&slot));
        slot
    }

    /// Borrow the ordered seal state for one cut. The working backend must
    /// share the original advice and snapshot provider.
    #[cfg(feature = "test-utils")]
    pub fn with_cut_backend<C: ProvingBackend, T>(
        &mut self,
        proving: &C,
        seal: impl FnOnce(&mut ChunkSealer<'_, S, C>) -> Result<T, ChunkingError>,
    ) -> Result<T, ChunkingError> {
        let mut cut = ChunkSealer {
            preprocessing: self.preprocessing,
            parameters: self.parameters,
            identity: self.identity,
            backend: self.backend,
            proving,
            state: std::mem::replace(&mut self.state, SealState::Closed),
            retirement: self.retirement.clone(),
            dropper: self.dropper.clone(),
            advice: self.advice.take(),
        };
        let result = seal(&mut cut);
        self.state = cut.state;
        self.advice = cut.advice;
        result
    }

    pub(super) fn close(&mut self) {
        if let SealState::Next(pending) = std::mem::replace(&mut self.state, SealState::Closed) {
            pending.snapshot.cancel();
        }
    }

    /// The immutable context selected by the builder for this execution.
    pub fn advised_execution(&self) -> Option<&CheckedAdvisedExecution> {
        self.advice
            .as_ref()
            .map(|advice| advice.execution.context().as_ref())
    }

    /// Consumes the next ordered witness. An error invalidates the execution,
    /// including any proofs returned before the error.
    pub fn prove(&mut self, chunk: ChunkWitness) -> Result<ProvenChunk, ChunkingError> {
        self.prove_assembled(chunk.into(), None)?.finish()
    }

    /// Seals the next witness and dispatches its certificate, if any.
    /// Finish returned chunks in order before publishing them or completing the execution.
    pub fn prove_with_certificate_worker(
        &mut self,
        chunk: ChunkWitness,
        worker: &CertificateWorker,
    ) -> Result<PendingChunk, ChunkingError> {
        self.prove_assembled(chunk.into(), Some(worker))
    }

    /// Seals an assembled chunk and optionally overlaps its certificate.
    pub fn prove_assembled(
        &mut self,
        chunk: AssembledChunk,
        worker: Option<&CertificateWorker>,
    ) -> Result<PendingChunk, ChunkingError> {
        self.seal_built(chunk.0, worker)
    }

    fn take_next(
        &mut self,
        statement: &Statement,
        outgoing: Option<&SealSnapshot>,
    ) -> Result<(usize, Option<Box<PendingSeal>>), ChunkingError> {
        let (index, pending) = match std::mem::replace(&mut self.state, SealState::Closed) {
            SealState::First => (0, None),
            SealState::Next(pending) => (pending.index, Some(pending)),
            SealState::Closed => return Err(ChunkingError::Dimension),
        };
        let continuation = statement.continuation.as_ref();
        let snapshot_in = pending.as_ref().map(|pending| pending.snapshot.identity());
        let snapshot_out = outgoing.map(SealSnapshot::identity);
        if index >= u32::MAX as usize
            || continuation.map_or(0, Continuation::index) as usize != index
            || continuation.and_then(Continuation::snapshot_in).copied() != snapshot_in
            || continuation.and_then(Continuation::snapshot_out).copied() != snapshot_out
        {
            return Err(ChunkingError::Dimension);
        }
        Ok((index, pending))
    }

    fn advance(
        &mut self,
        index: usize,
        snapshot: Option<SealSnapshot>,
        receipt: Option<ChunkReceipt>,
        _continuation: Option<&Continuation>,
    ) {
        resources::record_snapshot("outgoing_snapshot", None);
        resources::record_snapshot(
            "incoming_snapshot",
            snapshot.as_ref().and_then(SealSnapshot::host),
        );
        self.state = match snapshot {
            Some(snapshot) => {
                snapshot.promote_to_incoming();
                SealState::Next(Box::new(PendingSeal {
                    index: index + 1,
                    snapshot,
                    receipt,
                }))
            }
            None => SealState::Closed,
        };
    }

    /// Advances across a planned benchmark cut without expanding its fragments.
    pub fn skip_planned(&mut self, skipped: SkippedChunk) -> Result<(), ChunkingError> {
        if self.advice.is_some() {
            self.close();
            return Err(ChunkingError::UnsupportedExecution);
        }
        let SkippedChunk {
            statement,
            mut snapshot,
        } = skipped;
        let (index, pending) = self.take_next(&statement, snapshot.as_ref())?;
        drop(pending);
        if let Some(snapshot) = &mut snapshot {
            snapshot.defer_host_codeword();
        }
        self.advance(index, snapshot, None, None);
        Ok(())
    }

    /// Checks the next isolated benchmark cut before timing its proofs and carries its snapshot.
    pub fn sample_cut(&mut self, chunk: AssembledChunk) -> Result<ChunkWitness, ChunkingError> {
        if self.advice.is_some() {
            self.close();
            return Err(ChunkingError::UnsupportedExecution);
        }
        let chunk = chunk.0;
        let (index, pending) = self.take_next(&chunk.statement, chunk.snapshot_out.as_ref())?;
        let BuiltChunk {
            statement,
            mut snapshot_out,
            witness,
            admission,
        } = chunk;
        drop(pending);
        if let Some(snapshot) = &mut snapshot_out {
            snapshot.defer_host_codeword();
        }
        self.advance(index, snapshot_out, None, None);
        Ok(ChunkWitness {
            statement,
            witness,
            snapshot_out: None,
            admission,
        })
    }

    fn seal_built(
        &mut self,
        mut chunk: BuiltChunk<SealSnapshot>,
        worker: Option<&CertificateWorker>,
    ) -> Result<PendingChunk, ChunkingError> {
        let (index, mut pending) = self.take_next(&chunk.statement, chunk.snapshot_out.as_ref())?;
        let _seal = tracing::info_span!("continuation.seal", chunk = index).entered();
        let _span = tracing::info_span!("continuation.prove.total", chunk = index).entered();
        if let Some(previous) = &mut pending {
            previous.snapshot.defer_host_codeword();
        }
        if let Some(snapshot) = &mut chunk.snapshot_out {
            snapshot.defer_host_codeword();
        }
        resources::record_snapshot(
            "incoming_snapshot",
            pending
                .as_ref()
                .and_then(|previous| previous.snapshot.host()),
        );
        resources::record_snapshot(
            "outgoing_snapshot",
            chunk.snapshot_out.as_ref().and_then(SealSnapshot::host),
        );
        let (chunk, snapshot_out) = self.prove_body(index, chunk)?;
        resources::record_witness(None);
        self.verify_and_publish(index, chunk, pending, snapshot_out, worker)
    }

    fn verify_and_publish(
        &mut self,
        index: usize,
        chunk: ChunkProof,
        pending: Option<Box<PendingSeal>>,
        snapshot_out: Option<SealSnapshot>,
        worker: Option<&CertificateWorker>,
    ) -> Result<PendingChunk, ChunkingError> {
        let preprocessing = self.preprocessing;
        let receipt = tracing::info_span!("continuation.verify")
            .in_scope(|| {
                let common = self
                    .advice
                    .as_ref()
                    .map(|advice| advice.execution.context().as_ref());
                verify(VerifyRequest::chunk_bytes(
                    preprocessing.verifier(),
                    &chunk.statement,
                    &chunk.proof,
                    Chunk(common),
                ))
            })
            .map_err(BinaryJoltProverError::from)?;
        self.publish(
            index,
            chunk,
            pending,
            snapshot_out,
            ChunkReceipt::Verified(receipt),
            worker,
        )
    }

    fn publish(
        &mut self,
        index: usize,
        chunk: ChunkProof,
        pending: Option<Box<PendingSeal>>,
        snapshot_out: Option<SealSnapshot>,
        receipt: ChunkReceipt,
        worker: Option<&CertificateWorker>,
    ) -> Result<PendingChunk, ChunkingError> {
        let certificate = pending
            .and_then(|pending| {
                let PendingSeal {
                    snapshot, receipt, ..
                } = *pending;
                receipt.map(|receipt| (snapshot, receipt))
            })
            .map(|(snapshot, previous)| {
                self.prove_seam(index as u32, snapshot, &previous, &receipt, worker)
            })
            .transpose()?;
        self.advance(
            index,
            snapshot_out,
            Some(receipt),
            chunk.statement.continuation.as_ref(),
        );
        Ok(PendingChunk { chunk, certificate })
    }

    fn prove_body(
        &mut self,
        index: usize,
        chunk: BuiltChunk<SealSnapshot>,
    ) -> Result<(ChunkProof, Option<SealSnapshot>), ChunkingError> {
        let BuiltChunk {
            statement,
            witness,
            snapshot_out,
            admission,
        } = chunk;
        let preprocessing = self.preprocessing;
        let backend = self.backend;
        let proving = self.proving;
        let resident = matches!(snapshot_out, Some(SealSnapshot::Resident(_)));
        let slot = resident.then_some(&self.retirement);
        let dropper = self.dropper.as_ref();
        let retire = |admission, witness| {
            RetiredWitness::release(slot, dropper, index, admission, witness);
        };
        let proof = match &mut self.advice {
            Some(advice) => {
                let common = Arc::clone(advice.execution.context());
                if index >= common.n_max() as usize
                    || (snapshot_out.is_some() && index + 1 >= common.n_max() as usize)
                {
                    return Err(ChunkingError::Dimension);
                }
                if index == 0 {
                    let source = advice
                        .source
                        .take()
                        .ok_or(ChunkingError::UnsupportedExecution)?;
                    let genesis = source
                        .genesis(common)
                        .map_err(BinaryJoltProverError::from)?;
                    prove_admitted_with_advice_owned(
                        preprocessing,
                        &statement,
                        witness,
                        admission,
                        backend,
                        proving,
                        self.parameters,
                        SourcePreparation::Cpu,
                        genesis,
                        retire,
                    )
                } else {
                    if advice.source.is_some() || advice.replay.is_some() {
                        return Err(ChunkingError::UnsupportedExecution);
                    }
                    prove_admitted_imported_owned(
                        preprocessing,
                        &statement,
                        witness,
                        admission,
                        backend,
                        proving,
                        self.parameters,
                        SourcePreparation::Cpu,
                        common,
                        retire,
                    )
                }
            }
            None => prove_cpu_owned(
                preprocessing,
                &statement,
                witness,
                admission,
                backend,
                proving,
                self.parameters,
                |_| {},
                retire,
            ),
        }?;
        Ok((ChunkProof { statement, proof }, snapshot_out))
    }

    fn prove_seam(
        &self,
        cut: u32,
        snapshot: SealSnapshot,
        previous: &ChunkReceipt,
        receipt: &ChunkReceipt,
        worker: Option<&CertificateWorker>,
    ) -> Result<PendingCertificate, ChunkingError> {
        let generation = snapshot.generation();
        let input = CertificateInput::new(
            SnapshotContext {
                identity: self.identity,
                key_digest: self.preprocessing.verifier().snapshot_key_digest(),
                cut,
            },
            generation,
            previous,
            receipt,
        )?;
        snapshot.begin_retirement();
        match worker {
            Some(worker) => worker.submit(snapshot, input),
            None => input.open(snapshot).map(PendingCertificate::Ready),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{RetiredWitness, RetirementDropper, RetirementSlot};
    use crate::prover::{WarmFaultScope, WarmRequestFault};
    use std::sync::{mpsc::channel, Arc};
    use std::thread;

    // keep: (b) panicked witness retirement thread records a warm teardown fault on Drop
    #[test]
    #[expect(clippy::panic, reason = "test simulates a panicked retirement worker")]
    fn retirement_dropper_records_panicked_join_in_warm_scope() {
        let fault = Arc::new(WarmRequestFault::default());
        let _scope = WarmFaultScope::enter(Arc::clone(&fault));
        let worker = thread::spawn(|| panic!("simulated retirement worker panic"));
        drop(RetirementDropper {
            sender: None,
            worker: Some(worker),
            warm: true,
        });
        assert!(fault.is_faulted());
        let error = fault.take_error();
        assert_eq!(error.as_deref(), Some("witness retirement thread panicked"));
    }

    // keep: (b) two-slot retirement retains two spares without evicting and drains all on drop
    #[test]
    fn retirement_slot_capacity_retains_two_spares_and_bounds_overflow() {
        let empty = |chunk| RetiredWitness {
            chunk,
            buffers: None,
        };
        let default_slot = RetirementSlot::default();
        assert!(default_slot.push(empty(0)).is_none());
        assert_eq!(default_slot.push(empty(1)).map(|r| r.chunk), Some(1));

        let slot = RetirementSlot::with_capacity(2);
        assert!(slot.push(empty(0)).is_none());
        assert!(slot.push(empty(1)).is_none());
        assert_eq!(slot.push(empty(2)).map(|r| r.chunk), Some(2));
        assert_eq!(slot.take().map(|r| r.chunk), Some(1));
        assert_eq!(slot.take().map(|r| r.chunk), Some(0));
        assert!(slot.take().is_none());

        let (tx, rx) = channel();
        slot.set_dropper(tx);
        assert!(slot.push(empty(3)).is_none());
        assert!(slot.push(empty(4)).is_none());
        drop(slot);
        let drained: Vec<_> = rx.try_iter().map(|r| r.chunk).collect();
        assert_eq!(drained, [3, 4]);
    }
}
