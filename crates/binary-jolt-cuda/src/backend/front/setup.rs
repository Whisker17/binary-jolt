//! Typed resident front handoff `ResidentSetup<'p, Phase>` (`Front -> Validated
//! -> ReadyForOuter -> Reduced`) and [`ResidentFront`], with one-use ticket
//! resolution, single-writer exclusivity, fail-closed metadata/device predicate
//! checks, and Keccak native -> Xbigint -> Keccak RAM ordering.

mod transitions;

use std::collections::{BTreeMap, BTreeSet};
use std::marker::PhantomData;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use binary_jolt_prover::prover::{FrontTicket, FrontTicketKey, FrontTicketMeta};
use binary_jolt_verifier::bitz::auxiliary::AuxSource;
use binary_jolt_verifier::bitz::bridge::ports::PortProvider;
use binary_jolt_verifier::bitz::plan::BitzPlan;
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::hash_suite::SUB_PROTOCOL_SUITE;
use binary_jolt_verifier::stages::reduce::cycles::columns::ColumnsClaim;
use binary_jolt_verifier::whir::wire::{WhirCommitment, WhirOpeningProof};
use binary_jolt_verifier::whir::WhirBits;
use jolt_field::F128;
use jolt_transcript::FieldTranscript;
use thiserror::Error;

pub(crate) use crate::backend::bitz::{BridgeExit, RegistrationReceipt};

const LEASE_ALIGN: u64 = 256;

/// Typed stage failure for resident front lifecycle and registration predicates.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub(crate) enum FrontError {
    #[error("invalid or incomplete front ticket key")]
    InvalidKey,
    #[error("front ticket belongs to a foreign proof arena or session")]
    ForeignArena,
    #[error("front ticket was already resolved or consumed")]
    AlreadyResolved,
    #[error("front ticket was invalidated before resolution")]
    TicketInvalidated,
    #[error("stale, zero, or mismatched proof generation")]
    StaleGeneration,
    #[error("device lease is empty, unaligned, or exceeds arena bounds")]
    LeaseBounds,
    #[error("device leases overlap in the proof arena")]
    LeaseOverlap,
    #[error("exclusive writer is already active or poisoned for this generation")]
    WriterPoisoned,
    #[error("front metadata disagrees with checked plan or route")]
    FrontMismatch,
    #[error("auxiliary commitment/reduction/opening state violates protocol contract")]
    AuxStateMismatch,
    #[error("auxiliary commitment root or parameters failed verifier check")]
    AuxRootInvalid,
    #[error("decoder pieces were not separated before front handoff")]
    DecoderNotSeparated,
    #[error("normalized endpoint identities contain duplicates or invalid entries")]
    InvalidNormalizedIdentity,
    #[error("registration or prefix gather order violated K6 -> X -> K7 or M -> X -> Hash")]
    RegistrationOrder,
    #[error("pending Keccak split was not consumed once")]
    SplitNotConsumed,
    #[error("Keccak provider geometry disagrees with immutable Z history")]
    ProviderMismatch,
    #[error("outer outcome count disagrees with sparse prologue or auxiliary state")]
    OuterOutcomeCount,
    #[error("outer auxiliary point or partial count failed LOG_SHEET_COLUMNS check")]
    OuterPointShape,
    #[error("required intervening batch receipt {0} is missing before open")]
    MissingBatchReceipt(&'static str),
    #[error("auxiliary WHIR opening failed verifier decode or range check")]
    OpeningInvalid,
    #[error("unconsumed pending auxiliary claim or active commitment remained at open")]
    UnconsumedPendingClaim,
    #[error("M staging registration exceeds the [344, 408) MiB staging window or the 147 MiB combined cap")]
    StagingOverflow,
    #[error("empty M placement cannot bind staging child or perform accesses")]
    EmptyMForbiddenAccess,
}

pub(crate) type Stage<T> = Result<T, FrontError>;

/// Monotonic device readiness/last-reader event token.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct EventId(pub u64);

/// Monotonic completion receipt token bound to one generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ReceiptId {
    pub id: u64,
    pub generation: u64,
}

/// Checked byte range inside a device proof or sidecar buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ByteRange {
    pub offset: u64,
    pub len: u64,
}

impl ByteRange {
    pub(crate) fn end(self) -> Option<u64> {
        self.offset.checked_add(self.len)
    }

    pub(crate) fn overlaps(self, other: Self) -> bool {
        let (Some(a_end), Some(b_end)) = (self.end(), other.end()) else {
            return true;
        };
        self.offset < b_end && other.offset < a_end
    }
}

static NEXT_ARENA_TOKEN: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Default)]
struct ActiveReservations {
    arena_ranges: BTreeMap<u64, Vec<ByteRange>>,
    proof_ranges: BTreeMap<u64, Vec<ByteRange>>,
}

/// Proof arena lifetime owner enforcing single-writer exclusivity across
/// overlapping arena and proof-buffer ranges and generation poisoning through drain.
#[derive(Debug)]
pub(crate) struct ProofArena {
    id: u64,
    instance_token: u64,
    capacity: u64,
    reservations: Mutex<ActiveReservations>,
    poisoned: Mutex<BTreeSet<u64>>,
    enqueued_events: Mutex<Vec<EventId>>,
}

impl ProofArena {
    pub(crate) fn new(id: u64, capacity: u64) -> Result<Self, FrontError> {
        if id == 0 || capacity == 0 {
            return Err(FrontError::InvalidKey);
        }
        Ok(Self {
            id,
            instance_token: NEXT_ARENA_TOKEN.fetch_add(1, Ordering::AcqRel),
            capacity,
            reservations: Mutex::new(ActiveReservations::default()),
            poisoned: Mutex::new(BTreeSet::new()),
            enqueued_events: Mutex::new(Vec::new()),
        })
    }

    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    pub(crate) fn same_instance(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
            && self.instance_token == other.instance_token
            && self.id == other.id
    }

    pub(crate) fn capacity(&self) -> u64 {
        self.capacity
    }

    pub(crate) fn is_poisoned(&self, generation: u64) -> bool {
        self.poisoned
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .contains(&generation)
    }

    pub(crate) fn poison(&self, generation: u64) {
        let _ = self
            .poisoned
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(generation);
    }

    pub(crate) fn clear_after_drain(&self, generation: u64) {
        let _ = self
            .poisoned
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&generation);
    }

    fn acquire_writer(
        &self,
        generation: u64,
        arena_ranges: Vec<ByteRange>,
        proof_ranges: Vec<ByteRange>,
    ) -> Stage<()> {
        if generation == 0 || self.is_poisoned(generation) {
            return Err(FrontError::WriterPoisoned);
        }
        check_proof_ranges_disjoint(&proof_ranges)?;
        let mut reservations = self
            .reservations
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if reservations.arena_ranges.contains_key(&generation)
            || reservations.proof_ranges.contains_key(&generation)
        {
            return Err(FrontError::WriterPoisoned);
        }
        for other_ranges in reservations.arena_ranges.values() {
            for &mine in &arena_ranges {
                if other_ranges.iter().any(|&other| mine.overlaps(other)) {
                    return Err(FrontError::LeaseOverlap);
                }
            }
        }
        for other_ranges in reservations.proof_ranges.values() {
            for &mine in &proof_ranges {
                if other_ranges.iter().any(|&other| mine.overlaps(other)) {
                    return Err(FrontError::LeaseOverlap);
                }
            }
        }
        let _ = reservations.arena_ranges.insert(generation, arena_ranges);
        let _ = reservations.proof_ranges.insert(generation, proof_ranges);
        Ok(())
    }

    fn extend_reservations(
        &self,
        generation: u64,
        extra_arena: &[ByteRange],
        extra_proof: &[ByteRange],
    ) -> Stage<()> {
        check_proof_ranges_disjoint(extra_proof)?;
        let mut reservations = self
            .reservations
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        for other_ranges in reservations.arena_ranges.values() {
            for &added in extra_arena {
                if other_ranges
                    .iter()
                    .any(|&existing| added.overlaps(existing))
                {
                    return Err(FrontError::LeaseOverlap);
                }
            }
        }
        for existing_ranges in reservations.proof_ranges.values() {
            for &added in extra_proof {
                if existing_ranges
                    .iter()
                    .any(|&existing| added.overlaps(existing))
                {
                    return Err(FrontError::LeaseOverlap);
                }
            }
        }
        if !reservations.arena_ranges.contains_key(&generation)
            || !reservations.proof_ranges.contains_key(&generation)
        {
            return Err(FrontError::WriterPoisoned);
        }
        if let Some(mine) = reservations.arena_ranges.get_mut(&generation) {
            mine.extend_from_slice(extra_arena);
        }
        if let Some(mine) = reservations.proof_ranges.get_mut(&generation) {
            mine.extend_from_slice(extra_proof);
        }
        Ok(())
    }

    fn extend_proof_ranges(&self, generation: u64, extra: &[ByteRange]) -> Stage<()> {
        self.extend_reservations(generation, &[], extra)
    }

    fn owns_proof_ranges(&self, generation: u64, expected: &[ByteRange]) -> bool {
        let reservations = self
            .reservations
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let Some(mine) = reservations.proof_ranges.get(&generation) else {
            return false;
        };
        expected.iter().all(|want| mine.contains(want))
    }

    fn release_writer(&self, generation: u64) {
        let mut reservations = self
            .reservations
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let _ = reservations.arena_ranges.remove(&generation);
        let _ = reservations.proof_ranges.remove(&generation);
    }

    fn enqueue_ready(&self, ready: EventId) {
        self.enqueued_events
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(ready);
    }
}

/// Non-cloneable typed byte lease scoped to `'p` inside [`ProofArena`].
#[derive(Debug)]
pub(crate) struct Lease<'p, T> {
    pub key: FrontTicketKey,
    arena: &'p ProofArena,
    pub region: &'static str,
    pub offset: u64,
    pub len: u64,
    pub ready: EventId,
    pub last_reader: EventId,
    consumed: bool,
    ty: PhantomData<T>,
}

impl<'p, T> Lease<'p, T> {
    pub(crate) fn new(
        key: FrontTicketKey,
        arena: &'p ProofArena,
        region: &'static str,
        offset: u64,
        len: u64,
        ready: EventId,
        last_reader: EventId,
    ) -> Stage<Self> {
        if !key.is_valid() || key.arena != arena.id() {
            return Err(FrontError::ForeignArena);
        }
        let end = offset.checked_add(len).ok_or(FrontError::LeaseBounds)?;
        if len == 0 || !offset.is_multiple_of(LEASE_ALIGN) || end > arena.capacity() {
            return Err(FrontError::LeaseBounds);
        }
        Ok(Self {
            key,
            arena,
            region,
            offset,
            len,
            ready,
            last_reader,
            consumed: false,
            ty: PhantomData,
        })
    }

    pub(crate) fn bounds(&self) -> (u64, u64) {
        (self.offset, self.len)
    }

    pub(crate) fn belongs_to_arena(&self, arena: &ProofArena) -> bool {
        self.arena.same_instance(arena)
    }

    pub(crate) fn arena_id(&self) -> u64 {
        self.arena.id()
    }

    pub(crate) fn consume(&mut self) -> Stage<()> {
        if self.consumed {
            return Err(FrontError::AlreadyResolved);
        }
        self.consumed = true;
        Ok(())
    }
}

/// Marker slot types for [`Lease`].
#[derive(Debug)]
pub(crate) struct DuplexSlot;
#[derive(Debug)]
pub(crate) struct BoundPieceSlot;
#[derive(Debug)]
pub(crate) struct EndpointSlot;
#[derive(Debug)]
pub(crate) struct TensorSlot;
#[derive(Debug)]
pub(crate) struct WhirAuxSlot;
#[derive(Debug)]
pub(crate) struct GatherSlot;
#[derive(Debug)]
pub(crate) struct PortGeometrySlot;
#[derive(Debug)]
pub(crate) struct ProviderSlot;
#[derive(Debug)]
pub(crate) struct RecordViewSlot;

/// Arena-relative raw lease descriptor carried inside a [`FrontTicket`] before
/// resolution attaches the `'p` borrow to [`ProofArena`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RawLease {
    pub region: &'static str,
    pub offset: u64,
    pub len: u64,
    pub ready: EventId,
    pub last_reader: EventId,
}

impl RawLease {
    pub(crate) fn bind<T>(self, key: FrontTicketKey, arena: &ProofArena) -> Stage<Lease<'_, T>> {
        Lease::new(
            key,
            arena,
            self.region,
            self.offset,
            self.len,
            self.ready,
            self.last_reader,
        )
    }
}

/// Proof output ranges owned by the exclusive resident writer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ProofRanges {
    pub arithmetic: ByteRange,
    pub ticks: Option<ByteRange>,
}

/// Proof ranges for the reduced/opened auxiliary WHIR proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AuxProofRanges {
    pub commitment: ByteRange,
    pub partials: ByteRange,
    pub opening: ByteRange,
}

/// Device predicate receipt recorded in [`ResidentWriter::ledger`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PredicateReceipt {
    pub generation: u64,
    pub tag: &'static str,
    pub count: u32,
}

/// Exclusive proof writer for one generation on [`ProofArena`].
#[derive(Debug)]
pub(crate) struct ResidentWriter<'p> {
    pub key: FrontTicketKey,
    arena: &'p ProofArena,
    pub duplex: Lease<'p, DuplexSlot>,
    pub lane_cursor: u64,
    pub vector_cursor: u64,
    pub ranges: ProofRanges,
    error_latch: u32,
    ledger: Vec<PredicateReceipt>,
}

impl<'p> ResidentWriter<'p> {
    fn new(
        key: FrontTicketKey,
        arena: &'p ProofArena,
        duplex: Lease<'p, DuplexSlot>,
        ranges: ProofRanges,
        arena_ranges: Vec<ByteRange>,
        extra_proof_ranges: Vec<ByteRange>,
    ) -> Stage<Self> {
        let mut proof_ranges = Vec::with_capacity(2 + extra_proof_ranges.len());
        if ranges.arithmetic.len > 0 {
            proof_ranges.push(ranges.arithmetic);
        }
        if let Some(ticks) = ranges.ticks {
            if ticks.len > 0 {
                proof_ranges.push(ticks);
            }
        }
        for range in extra_proof_ranges {
            if !proof_ranges.contains(&range) {
                proof_ranges.push(range);
            }
        }
        arena.acquire_writer(key.generation, arena_ranges, proof_ranges)?;
        Ok(Self {
            key,
            arena,
            duplex,
            lane_cursor: 0,
            vector_cursor: 0,
            ranges,
            error_latch: 0,
            ledger: Vec::new(),
        })
    }

    fn extend_reservations(
        &self,
        extra_arena: &[ByteRange],
        extra_proof: &[ByteRange],
    ) -> Stage<()> {
        self.arena
            .extend_reservations(self.key.generation, extra_arena, extra_proof)
    }

    fn extend_proof_ranges(&self, extra: &[ByteRange]) -> Stage<()> {
        self.arena.extend_proof_ranges(self.key.generation, extra)
    }

    fn owns_proof_ranges(&self, expected: &[ByteRange]) -> bool {
        self.arena.owns_proof_ranges(self.key.generation, expected)
    }

    pub(crate) fn is_poisoned(&self) -> bool {
        self.error_latch != 0 || self.arena.is_poisoned(self.key.generation)
    }

    pub(crate) fn poison(&mut self, code: u32) {
        if self.error_latch == 0 {
            self.error_latch = code.max(1);
        }
        self.arena.poison(self.key.generation);
    }

    pub(crate) fn record_once(&mut self, tag: &'static str, count: u32) -> Stage<()> {
        if self.is_poisoned() {
            return Err(FrontError::WriterPoisoned);
        }
        if self.ledger.iter().any(|entry| entry.tag == tag) {
            self.poison(0x4933_0001);
            return Err(FrontError::RegistrationOrder);
        }
        self.ledger.push(PredicateReceipt {
            generation: self.key.generation,
            tag,
            count,
        });
        Ok(())
    }

    pub(crate) fn has_receipt(&self, tag: &'static str) -> bool {
        self.ledger
            .iter()
            .any(|entry| entry.tag == tag && entry.generation == self.key.generation)
    }

    pub(crate) fn ledger(&self) -> &[PredicateReceipt] {
        &self.ledger
    }
}

impl Drop for ResidentWriter<'_> {
    fn drop(&mut self) {
        self.arena.release_writer(self.key.generation);
    }
}

/// Strictly one arithmetic route per proof (never both).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ArithmeticRoute {
    Integer,
    Bigint,
}

/// Checked resident arithmetic slots from the front stage.
#[derive(Debug)]
pub(crate) struct ArithmeticSlots<'p> {
    pub plan_id: u64,
    pub route: ArithmeticRoute,
    pub wire: ProofRanges,
    pub records: Lease<'p, RecordViewSlot>,
    pub decoder: Lease<'p, BoundPieceSlot>,
    pub native: Lease<'p, EndpointSlot>,
    pub bigint_native: Option<Lease<'p, EndpointSlot>>,
    pub auxiliary: Option<Lease<'p, TensorSlot>>,
    pub sparse: Lease<'p, EndpointSlot>,
    pub advice: Lease<'p, TensorSlot>,
    pub normalized_identities: Vec<u64>,
    pub decoder_separated: bool,
    pub sparse_outcomes: Vec<SparseOutcomeView>,
}

/// Auxiliary WHIR state machine: `Absent` or `Committed -> Reduced -> (opened)`.
#[derive(Debug)]
pub(crate) enum AuxState<'p> {
    Absent,
    Committed {
        source: AuxSource,
        root_bytes: Vec<u8>,
        state: Lease<'p, WhirAuxSlot>,
    },
    Reduced {
        source: AuxSource,
        root_bytes: Vec<u8>,
        state: Lease<'p, WhirAuxSlot>,
        claim: Box<ColumnsClaim>,
        proof: AuxProofRanges,
    },
}

/// Completed front receipt bound to one key and ready event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FrontReceipt {
    pub key: FrontTicketKey,
    pub ready: EventId,
}

/// Resident front payload owned by [`ResidentSetup`].
#[derive(Debug)]
pub(crate) struct FrontParts<'p> {
    pub arithmetic: Option<ArithmeticSlots<'p>>,
    pub aux: AuxState<'p>,
    pub ready: FrontReceipt,
}

/// Raw ticket payload stored in [`TicketRegistry`] until resolved once.
#[derive(Clone, Debug)]
pub(crate) struct RawArithmeticSpec {
    pub plan_id: u64,
    pub route: ArithmeticRoute,
    pub wire: ProofRanges,
    pub records: RawLease,
    pub decoder: RawLease,
    pub native: RawLease,
    pub bigint_native: Option<RawLease>,
    pub auxiliary: Option<RawLease>,
    pub sparse: RawLease,
    pub advice: RawLease,
    pub normalized_identities: Vec<u64>,
    pub decoder_separated: bool,
}

/// Raw auxiliary state carried inside a ticket before resolution.
#[derive(Clone, Debug)]
pub(crate) enum RawAuxSpec {
    Absent,
    Committed {
        source: AuxSource,
        root_bytes: Vec<u8>,
        state: RawLease,
    },
}

/// Complete specification registered in [`TicketRegistry::issue`].
#[derive(Clone, Debug)]
pub(crate) struct IssuedFrontSpec {
    pub key: FrontTicketKey,
    pub ready: EventId,
    pub duplex: RawLease,
    pub writer_ranges: ProofRanges,
    pub arithmetic: Option<RawArithmeticSpec>,
    pub aux: RawAuxSpec,
}

#[derive(Debug)]
enum TicketSlotState {
    Live(Box<IssuedFrontSpec>),
    Consumed,
    Invalidated,
}

struct TicketEntry {
    registry_id: u64,
    slot: Arc<Mutex<TicketSlotState>>,
    consumed: bool,
}

impl Drop for TicketEntry {
    fn drop(&mut self) {
        if !self.consumed {
            let mut state = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
            if matches!(*state, TicketSlotState::Live(_)) {
                *state = TicketSlotState::Invalidated;
            }
        }
    }
}

/// Session-scoped issuer of one-use [`FrontTicket`] handles. Only the registry
/// constructs tickets, and dropping an unresolved ticket invalidates its slot.
#[derive(Debug)]
pub(crate) struct TicketRegistry {
    registry_id: u64,
    next_id: AtomicU64,
    slots: Mutex<Vec<Arc<Mutex<TicketSlotState>>>>,
}

impl TicketRegistry {
    pub(crate) fn new(registry_id: u64) -> Self {
        Self {
            registry_id,
            next_id: AtomicU64::new(1),
            slots: Mutex::new(Vec::new()),
        }
    }

    pub(crate) fn issue(&self, spec: IssuedFrontSpec) -> Stage<FrontTicket> {
        self.issue_with_ticks(spec, false)
    }

    pub(crate) fn issue_with_ticks(
        &self,
        spec: IssuedFrontSpec,
        shared_ticks: bool,
    ) -> Stage<FrontTicket> {
        if !spec.key.is_valid() {
            return Err(FrontError::InvalidKey);
        }
        let _id = self.next_id.fetch_add(1, Ordering::AcqRel);
        let (aux_source, aux_committed) = match &spec.aux {
            RawAuxSpec::Absent => (None, false),
            RawAuxSpec::Committed { source, .. } => (Some(source.clone()), true),
        };
        let meta = FrontTicketMeta {
            arithmetic_present: spec.arithmetic.is_some(),
            auxiliary_source: aux_source,
            auxiliary_committed: aux_committed,
            auxiliary_pending: false,
            has_auxiliary_proof: false,
            has_normalized_auxiliary: spec
                .arithmetic
                .as_ref()
                .is_some_and(|a| a.auxiliary.is_some()),
            decoder_separated: spec.arithmetic.as_ref().is_none_or(|a| a.decoder_separated),
            shared_ticks,
        };
        let key = spec.key;
        let slot = Arc::new(Mutex::new(TicketSlotState::Live(Box::new(spec))));
        self.slots
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(Arc::clone(&slot));
        let entry = TicketEntry {
            registry_id: self.registry_id,
            slot,
            consumed: false,
        };
        Ok(FrontTicket::new(key, meta, entry))
    }

    pub(crate) fn invalidated_slots(&self) -> usize {
        self.slots
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .filter(|slot| {
                matches!(
                    *slot.lock().unwrap_or_else(PoisonError::into_inner),
                    TicketSlotState::Invalidated
                )
            })
            .count()
    }

    fn take(&self, ticket: FrontTicket) -> Stage<IssuedFrontSpec> {
        let (key, _meta, mut entry) = ticket
            .downcast::<TicketEntry>()
            .map_err(|_| FrontError::ForeignArena)?;
        if entry.registry_id != self.registry_id {
            return Err(FrontError::ForeignArena);
        }
        let mut state = entry.slot.lock().unwrap_or_else(PoisonError::into_inner);
        let spec = match std::mem::replace(&mut *state, TicketSlotState::Consumed) {
            TicketSlotState::Live(spec) => *spec,
            TicketSlotState::Consumed => return Err(FrontError::AlreadyResolved),
            TicketSlotState::Invalidated => return Err(FrontError::TicketInvalidated),
        };
        entry.consumed = true;
        if spec.key != key {
            return Err(FrontError::InvalidKey);
        }
        Ok(spec)
    }
}

/// Checked Z history provider expectation validated against Keccak provider tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ProviderCheck {
    pub provider: PortProvider,
    pub words: usize,
    pub log_records: u8,
    pub live: u64,
    pub max_cycle: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ZHistoryExpectation {
    pub trace_len: u64,
    pub providers: Vec<ProviderCheck>,
}

/// Registered Xbigint bridge handle carried into `ReadyForOuter`.
#[derive(Debug)]
pub(crate) struct RegisteredX<'p> {
    pub key: FrontTicketKey,
    pub placement: [u8; 32],
    pub gathers: Lease<'p, GatherSlot>,
    pub coefficients: Lease<'p, F128>,
    pub tensors: Lease<'p, TensorSlot>,
    pub completion: ReceiptId,
}

/// Sealed Keccak native and joint tick handle carried into `ReadyForOuter`.
#[derive(Debug)]
pub(crate) struct NativeAndTicks<'p> {
    pub key: FrontTicketKey,
    pub native_range: ByteRange,
    pub ticks_range: ByteRange,
    pub pending_split_consumed: bool,
    pub providers: Vec<ProviderCheck>,
    pub completion: ReceiptId,
    pub _arena: PhantomData<&'p ProofArena>,
}

/// Registered Keccak RAM gathers carried into `ReadyForOuter`.
#[derive(Debug)]
pub(crate) struct RegisteredRam<'p> {
    pub key: FrontTicketKey,
    pub gathers: [Lease<'p, GatherSlot>; 2],
    pub geometry: Lease<'p, PortGeometrySlot>,
    pub providers: Lease<'p, ProviderSlot>,
    pub bigint_ported: usize,
    pub trace: u64,
    pub claims: Lease<'p, TensorSlot>,
    pub receipt: ReceiptId,
}

/// Explicit handoff tokens connecting `Validated` -> `ReadyForOuter`.
pub(crate) struct ComposeHandoff<'p> {
    pub bridge: Option<(RegisteredX<'p>, RegistrationReceipt)>,
    pub keccak: Option<NativeAndTicks<'p>>,
    pub ram: Option<(RegisteredRam<'p>, BridgeExit)>,
    pub z_history: Option<ZHistoryExpectation>,
    pub vector_delta: u64,
    pub shared_ticks: bool,
    pub registration_scheduled: bool,
}

/// Outer sparse outcome view consumed by [`ResidentFront::finish_outer`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SparseOutcomeView {
    pub point: Vec<F128>,
    pub output_claims: Vec<F128>,
}

/// Outer auxiliary outcome view consumed by [`ResidentFront::finish_outer`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct AuxOutcomeView {
    pub point: Vec<F128>,
    pub output_claims: Vec<F128>,
    pub proof_ranges: AuxProofRanges,
}

/// Checked outer outcomes passed to [`ResidentFront::finish_outer`].
#[derive(Clone, Debug)]
pub(crate) struct OutcomeViews {
    pub prologue_members: usize,
    pub sparse: Vec<SparseOutcomeView>,
    pub auxiliary: Vec<AuxOutcomeView>,
    pub outer_receipt: ReceiptId,
    pub decoder_consumed: bool,
    pub records_consumed: bool,
}

/// Cryptographically verified auxiliary WHIR opening bound to one committed
/// root and one reduced [`ColumnsClaim`]. Constructible only via [`Self::verify`],
/// which invokes verifier WHIR commit and opening owners directly.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct VerifiedAuxOpening {
    root_bytes: Vec<u8>,
    claim: Box<ColumnsClaim>,
    opening_bytes: Vec<u8>,
}

impl VerifiedAuxOpening {
    pub(crate) fn verify<T: FieldTranscript<F128>>(
        source: &AuxSource,
        root_bytes: &[u8],
        claim: &ColumnsClaim,
        opening_bytes: &[u8],
        commit_transcript: &mut T,
        open_transcript: &mut T,
    ) -> Stage<Self> {
        let commitment =
            WhirCommitment::read_for(root_bytes, source.geometry(), AuxSource::OPENING)
                .filter(|root| root.parameters == source.parameters())
                .ok_or(FrontError::AuxRootInvalid)?;
        let state = WhirBits::verify_commit(
            &(),
            SUB_PROTOCOL_SUITE,
            source.geometry(),
            AuxSource::OPENING,
            &commitment,
            commit_transcript,
        )
        .map_err(|_| FrontError::AuxRootInvalid)?;
        let proof = WhirOpeningProof::read_for(
            opening_bytes,
            source.geometry(),
            source.parameters(),
            AuxSource::OPENING,
        )
        .ok_or(FrontError::OpeningInvalid)?;
        WhirBits::verify_opening(&(), state, &claim.opening(), &proof, open_transcript)
            .map_err(|_| FrontError::OpeningInvalid)?;
        Ok(Self {
            root_bytes: root_bytes.to_vec(),
            claim: Box::new(claim.clone()),
            opening_bytes: opening_bytes.to_vec(),
        })
    }
}

/// Main opening receipt and optional verified auxiliary opening for [`ResidentFront::open`].
#[derive(Clone, Debug)]
pub(crate) struct MainOpenReceipt {
    pub key: FrontTicketKey,
    pub receipt: ReceiptId,
    pub auxiliary_opening: Option<VerifiedAuxOpening>,
    pub auxiliary_proof_ranges: Option<AuxProofRanges>,
    pub required_batches: Vec<&'static str>,
}

/// Sealed arithmetic and optional auxiliary proof ranges and retained claims returned at `open`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ArithmeticRanges {
    pub route: ArithmeticRoute,
    pub wire: ProofRanges,
    pub auxiliary: Option<AuxProofRanges>,
    pub auxiliary_claim: Option<Box<ColumnsClaim>>,
    pub sparse_outcomes: Vec<SparseOutcomeView>,
}

/// Phase markers for [`ResidentSetup`].
#[derive(Debug)]
pub(crate) struct Front;
#[derive(Debug)]
pub(crate) struct Validated;
#[derive(Debug)]
pub(crate) struct ReadyForOuter;
#[derive(Debug)]
pub(crate) struct Reduced;

/// Typed, non-cloneable resident proof setup carrying exclusive writer and
/// checked front/bridge/Keccak/RAM handles across `Front -> Validated ->
/// ReadyForOuter -> Reduced`.
#[derive(Debug)]
pub(crate) struct ResidentSetup<'p, Phase> {
    pub writer: ResidentWriter<'p>,
    pub front: FrontParts<'p>,
    pub bridge: Option<RegisteredX<'p>>,
    pub keccak: Option<NativeAndTicks<'p>>,
    pub ram: Option<RegisteredRam<'p>>,
    phase: Phase,
}

/// Consuming phase transitions of [`ResidentSetup`].
pub(crate) trait ResidentFront<'p> {
    fn resolve(
        registry: &TicketRegistry,
        ticket: FrontTicket,
        arena: &'p ProofArena,
    ) -> Stage<ResidentSetup<'p, Front>>;

    fn validate_front(
        run: ResidentSetup<'p, Front>,
        plan: Option<&BitzPlan>,
        source: Option<&AuxSource>,
    ) -> Stage<ResidentSetup<'p, Validated>>;

    fn compose(
        run: ResidentSetup<'p, Validated>,
        handoff: ComposeHandoff<'p>,
    ) -> Stage<ResidentSetup<'p, ReadyForOuter>>;

    fn finish_outer(
        run: ResidentSetup<'p, ReadyForOuter>,
        outcomes: OutcomeViews,
    ) -> Stage<ResidentSetup<'p, Reduced>>;

    fn open(
        run: ResidentSetup<'p, Reduced>,
        main: MainOpenReceipt,
    ) -> Stage<(ResidentWriter<'p>, Option<ArithmeticRanges>)>;
}

/// Concrete implementation of [`ResidentFront`].
pub(crate) struct ResidentFrontAdapter;

fn check_proof_ranges_disjoint(ranges: &[ByteRange]) -> Stage<()> {
    for (i, &range) in ranges.iter().enumerate() {
        if range.len == 0 || range.end().is_none() {
            return Err(FrontError::LeaseBounds);
        }
        for &other in &ranges[i + 1..] {
            if range.overlaps(other) {
                return Err(FrontError::LeaseOverlap);
            }
        }
    }
    Ok(())
}
