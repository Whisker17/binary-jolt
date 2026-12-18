//! One chronological directory for every occupied RAM family. The address scan
//! consumes lane weights. Only their two sums per event cross into cycle rounds.
pub mod history;
pub mod indexed;
use history::HistoryIdentity;
use indexed::overlay::PortFields;
use indexed::IncomingImage;
pub(crate) use indexed::RawHistory;
pub use indexed::{FamilyHistory, HistoryLayout, IndexedHistory, IndexedPorts, IndexedProjection};
mod prefix;
pub use prefix::Prefix;
mod rounds;
mod source;
pub(crate) use rounds::{History, Projected};
pub(crate) use source::LiveSource;
use source::PortKinds;
pub use source::{CallCounts, ResidentPorts};

use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_arith::straddle::{kind_code, Family};
use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_isa::PortCall;
use binary_jolt_kernels::round::eq::eq_table;
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_prover::state::ProofScope;
use binary_jolt_transcript::schedule::Failure;
use binary_jolt_verifier::stages::memory::read::ports::{RamPortFamily, RamReadPorts};
use binary_jolt_verifier::stages::memory::read::RamPortPlan;
use binary_jolt_verifier::stages::reduce::ports::{FamilyLowering, PortFamilies, PortGeometry};
use jolt_field::F128;

pub use super::allocation::RamPortCounts;
use super::joint::Program;
use super::RamTrace;
use crate::device::ffi::{Handle, Status};
use crate::device::schedule::ScheduleError;
use crate::device::{
    DeviceTable, ExpandedTrace, ProofContext, Shape, TableId, MEMORY_BYTECODE, MEMORY_READ,
    MEMORY_VALUE,
};
use indexed::replay::next_invocation;

fn invalid() -> ScheduleError {
    ScheduleError::at(0, Failure::TableShape)
}

/// Maximum verifier port family slots supported by compact scatter
/// (matches `ranked::MaxStreams` in `cuda/device/ram/stream.cuh`).
pub const MAX_COMPACT_SLOTS: usize = 16;

/// Trailing `u32` words appended after `live_max[slot_count]` and
/// `emitted_count[slot_count]` in `compact_meta`:
/// `[fault, slot_count, invocation_lo, invocation_hi, generation_lo, generation_hi]`.
pub const COMPACT_META_TRAILER_WORDS: usize = 6;

/// Exact `u32` element count of the shared `compact_meta` device table.
pub const fn compact_meta_words(slot_count: usize) -> usize {
    2 * slot_count + COMPACT_META_TRAILER_WORDS
}

/// Family kind for a `port_emit` compact scatter slot (non-Bigint families).
/// Discriminants match `ranked::Kind` in `cuda/device/ram/stream.cuh`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum CompactPortKind {
    /// StraddleLoad (`id = 2304`): `keys: u64[cap]`, `words: u64[2 * cap]` (`[0, 0]`, tile rank order).
    StraddleLoad = 1,
    /// StraddleStore (`id = 2560`): `keys: u64[cap]`, `words: u64[2 * cap]` (direct XOR deltas, tile rank order).
    StraddleStore = 2,
    /// Keccak Short (`id = 512`): `headers: u32[4 * cap]`, `deltas: u64[4 * cap]`.
    KeccakShort = 3,
    /// Keccak Sponge (`id = 513`): `headers: u32[4 * cap]`, `deltas: u64[25 * cap]`.
    KeccakSponge = 4,
}

impl CompactPortKind {
    pub const fn word_stride(self) -> usize {
        match self {
            Self::StraddleLoad | Self::StraddleStore => 2,
            Self::KeccakShort => 4,
            Self::KeccakSponge => 25,
        }
    }

    pub const fn is_crossing(self) -> bool {
        matches!(self, Self::StraddleLoad | Self::StraddleStore)
    }

    pub const fn max_local_flavours(self) -> usize {
        match self {
            Self::StraddleLoad => 26,
            Self::StraddleStore => 11,
            Self::KeccakShort | Self::KeccakSponge => 2,
        }
    }

    /// Returns `Ok(None)` for Bigint families (which use `staged_views` / Z2, not `port_emit` scatter).
    pub fn for_family(family: &RamPortFamily) -> Result<Option<Self>, ScheduleError> {
        if let Some(straddle) = family.lowering.straddle_family() {
            return Ok(Some(match straddle {
                Family::StraddleLoad => Self::StraddleLoad,
                Family::StraddleStore => Self::StraddleStore,
            }));
        }
        let first = family.lowering.flavours().first().ok_or_else(invalid)?.call;
        match first {
            PortCall::Keccak(call) => Ok(Some(match KeccakPartition::of(call) {
                KeccakPartition::Short => Self::KeccakShort,
                KeccakPartition::Sponge => Self::KeccakSponge,
            })),
            PortCall::Bigint(_) => Ok(None),
        }
    }
}

/// Scattered per-record header/key table in `MEMORY_READ..=MEMORY_BYTECODE`.
#[derive(Clone, Debug)]
pub enum CompactPortHeaders {
    /// `keys[g] = cycle | (base0 << 32) | (local << 57)`.
    Crossing(DeviceTable<u64>),
    /// `headers[4g..4g+4] = [cycle | (local << 26), base0, base1, base2]`.
    Keccak(DeviceTable<u32>),
}

impl CompactPortHeaders {
    pub fn device_addr(&self) -> u64 {
        match self {
            Self::Crossing(t) => t.device().addr() as u64,
            Self::Keccak(t) => t.device().addr() as u64,
        }
    }

    pub fn ordered_fields(&self) -> DeviceTable<F128> {
        match self {
            Self::Crossing(t) => t.ordered_fields(),
            Self::Keccak(t) => t.ordered_fields(),
        }
    }

    pub fn capacity_records(&self) -> usize {
        match self {
            Self::Crossing(t) => t.len(),
            Self::Keccak(t) => t.len() / 4,
        }
    }

    fn into_read_only(self) -> Self {
        match self {
            Self::Crossing(t) => Self::Crossing(t.into_read_only()),
            Self::Keccak(t) => Self::Keccak(t.into_read_only()),
        }
    }
}

/// Proof-scoped identity bound to a compact scatter invocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompactPortIdentity {
    pub proof: ProofScope,
    pub generation: u64,
    pub log_t: u32,
    pub address_bits: u32,
    pub lowest_address: u64,
    pub families_count: u32,
}

impl CompactPortIdentity {
    pub fn check(&self) -> Result<(), ScheduleError> {
        if self.generation == 0
            || !(1..=26).contains(&self.log_t)
            || !(1..=25).contains(&self.address_bits)
            || !self.lowest_address.is_multiple_of(8)
            || self
                .lowest_address
                .checked_add((8u64 << self.address_bits) - 1)
                .is_none()
            || self.families_count == 0
            || self.families_count as usize > MAX_COMPACT_SLOTS
        {
            return Err(invalid());
        }
        Ok(())
    }
}

/// Descriptor-derived metadata for one scattered non-Bigint slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompactSlotSpec {
    pub slot: usize,
    pub family_id: usize,
    pub kind: CompactPortKind,
    pub record_bits: usize,
    pub capacity: usize,
}

/// Unvalidated read-only device tables for one scattered non-Bigint family slot.
#[derive(Clone, Debug)]
pub struct CompactPortSlot {
    pub slot: usize,
    pub family_id: usize,
    pub kind: CompactPortKind,
    pub record_bits: usize,
    pub capacity: usize,
    pub headers: Option<CompactPortHeaders>,
    pub words: Option<DeviceTable<u64>>,
}

/// Validated device tables for one scattered non-Bigint family slot with proven
/// `[0, live)` contiguity.
#[derive(Clone, Debug)]
pub struct ValidatedCompactPortSlot {
    pub slot: usize,
    pub family_id: usize,
    pub kind: CompactPortKind,
    pub record_bits: usize,
    pub capacity: usize,
    pub live: usize,
    pub headers: Option<CompactPortHeaders>,
    pub words: Option<DeviceTable<u64>>,
}

/// Proof-scoped handle published after `MEMORY_READ`, retaining
/// `MEMORY_READ..=MEMORY_BYTECODE` compact scatter tables, `compact_meta`,
/// and `ReadLayout`'s existing `Prefix` table.
#[derive(Clone, Debug)]
pub struct CompactPortIngress {
    identity: CompactPortIdentity,
    invocation: u64,
    slot_count: usize,
    slots: Vec<CompactPortSlot>,
    meta: DeviceTable<u32>,
    prefix: Option<DeviceTable<F128>>,
    address: Vec<F128>,
    bit: Vec<F128>,
}

/// Validated compact port ingress ready for `PortProjectionPlan` in `MEMORY_BYTECODE`.
#[derive(Clone, Debug)]
pub struct ValidatedCompactPortIngress {
    identity: CompactPortIdentity,
    invocation: u64,
    slots: Vec<ValidatedCompactPortSlot>,
    prefix: Option<DeviceTable<F128>>,
    address: Vec<F128>,
    bit: Vec<F128>,
}

/// Pure validation of `compact_meta` counters, fault latch, generation, and
/// invocation. Returns `live[i]` aligned with `slots[i]` when every check passes.
pub fn validate_compact_meta(
    meta: &[u32],
    slot_count: usize,
    expected_generation: u64,
    expected_invocation: u64,
    slots: &[CompactSlotSpec],
) -> Result<Vec<usize>, ScheduleError> {
    if slot_count == 0
        || slot_count > MAX_COMPACT_SLOTS
        || expected_generation == 0
        || expected_invocation == 0
        || meta.len() != compact_meta_words(slot_count)
    {
        return Err(invalid());
    }
    let fault = meta[2 * slot_count];
    let recorded_slots = meta[2 * slot_count + 1] as usize;
    let recorded_invocation =
        u64::from(meta[2 * slot_count + 2]) | (u64::from(meta[2 * slot_count + 3]) << 32);
    let recorded_generation =
        u64::from(meta[2 * slot_count + 4]) | (u64::from(meta[2 * slot_count + 5]) << 32);
    if fault != 0
        || recorded_slots != slot_count
        || recorded_invocation != expected_invocation
        || recorded_generation != expected_generation
    {
        return Err(invalid());
    }
    let mut covered = [false; MAX_COMPACT_SLOTS];
    let mut live_counts = Vec::with_capacity(slots.len());
    for spec in slots {
        if spec.slot >= slot_count || covered[spec.slot] || spec.record_bits > 31 {
            return Err(invalid());
        }
        covered[spec.slot] = true;
        let max_cube = 1usize
            .checked_shl(spec.record_bits as u32)
            .ok_or_else(invalid)?;
        if spec.capacity > max_cube {
            return Err(invalid());
        }
        let live_max = meta[spec.slot] as usize;
        let emitted = meta[slot_count + spec.slot] as usize;
        if emitted != live_max || live_max > spec.capacity || live_max > max_cube {
            return Err(invalid());
        }
        live_counts.push(live_max);
    }
    // Non-scattered (Bigint) slots must have zero compact emissions.
    for s in 0..slot_count {
        if !covered[s] && (meta[s] != 0 || meta[slot_count + s] != 0) {
            return Err(invalid());
        }
    }
    Ok(live_counts)
}

impl CompactPortIngress {
    pub fn identity(&self) -> CompactPortIdentity {
        self.identity
    }

    pub fn invocation(&self) -> u64 {
        self.invocation
    }

    pub fn slot_count(&self) -> usize {
        self.slot_count
    }

    pub fn matches(&self, expected: CompactPortIdentity, expected_invocation: u64) -> bool {
        expected_invocation != 0
            && self.invocation == expected_invocation
            && self.identity == expected
    }

    pub fn prefix(&self) -> Option<&DeviceTable<F128>> {
        self.prefix.as_ref()
    }

    pub fn address(&self) -> &[F128] {
        &self.address
    }

    pub fn bit(&self) -> &[F128] {
        &self.bit
    }

    pub fn meta(&self) -> &DeviceTable<u32> {
        &self.meta
    }

    pub fn slots(&self) -> &[CompactPortSlot] {
        &self.slots
    }

    pub fn slot_for_family(&self, family_id: usize) -> Option<&CompactPortSlot> {
        self.slots.iter().find(|s| s.family_id == family_id)
    }

    /// Reads `compact_meta` from the device, checks identity, generation,
    /// invocation, fault latch, `[0, live)` contiguity, and `PortGeometry::capacity()`.
    pub fn validate(
        &self,
        expected: CompactPortIdentity,
        expected_invocation: u64,
        families: &PortFamilies,
    ) -> Result<ValidatedCompactPortIngress, ScheduleError> {
        expected.check()?;
        if !self.matches(expected, expected_invocation)
            || families.families().len() != self.slot_count
            || expected.families_count as usize != self.slot_count
        {
            return Err(invalid());
        }
        let cycles = 1usize.checked_shl(expected.log_t).ok_or_else(invalid)?;
        let mut specs = Vec::with_capacity(self.slots.len());
        let mut geom_caps = Vec::with_capacity(self.slots.len());
        for slot in &self.slots {
            let geometry = families.families().get(slot.slot).ok_or_else(invalid)?;
            let geom_cap = usize::try_from(geometry.capacity().map_err(|_| invalid())?)
                .map_err(|_| invalid())?;
            let max_cube = 1usize
                .checked_shl(geometry.family.records as u32)
                .ok_or_else(invalid)?;
            if geometry.id != slot.family_id
                || geometry.family.records != slot.record_bits
                || slot.capacity > geom_cap
                || slot.capacity > cycles
                || slot.capacity > max_cube
            {
                return Err(invalid());
            }
            specs.push(CompactSlotSpec {
                slot: slot.slot,
                family_id: slot.family_id,
                kind: slot.kind,
                record_bits: slot.record_bits,
                capacity: slot.capacity,
            });
            geom_caps.push(geom_cap);
        }
        let meta_words = self.meta.to_host()?;
        let live_counts = validate_compact_meta(
            &meta_words,
            self.slot_count,
            expected.generation,
            expected_invocation,
            &specs,
        )?;
        let mut validated = Vec::with_capacity(self.slots.len());
        for ((slot, live), geom_cap) in self.slots.iter().zip(live_counts).zip(geom_caps) {
            if live > geom_cap {
                return Err(invalid());
            }
            validated.push(ValidatedCompactPortSlot {
                slot: slot.slot,
                family_id: slot.family_id,
                kind: slot.kind,
                record_bits: slot.record_bits,
                capacity: slot.capacity,
                live,
                headers: slot.headers.clone(),
                words: slot.words.clone(),
            });
        }
        Ok(ValidatedCompactPortIngress {
            identity: self.identity,
            invocation: self.invocation,
            slots: validated,
            prefix: self.prefix.clone(),
            address: self.address.clone(),
            bit: self.bit.clone(),
        })
    }
}

impl ValidatedCompactPortIngress {
    pub fn identity(&self) -> CompactPortIdentity {
        self.identity
    }

    pub fn invocation(&self) -> u64 {
        self.invocation
    }

    pub fn prefix(&self) -> Option<&DeviceTable<F128>> {
        self.prefix.as_ref()
    }

    pub fn address(&self) -> &[F128] {
        &self.address
    }

    pub fn bit(&self) -> &[F128] {
        &self.bit
    }

    pub fn slots(&self) -> &[ValidatedCompactPortSlot] {
        &self.slots
    }

    pub fn slot_for_family(&self, family_id: usize) -> Option<&ValidatedCompactPortSlot> {
        self.slots.iter().find(|s| s.family_id == family_id)
    }
}

#[derive(Debug)]
enum CompactHeaderTableId {
    Crossing(TableId<u64>),
    Keccak(TableId<u32>),
}

#[derive(Debug)]
struct CompactSlotLayout {
    spec: CompactSlotSpec,
    headers: Option<CompactHeaderTableId>,
    words: Option<TableId<u64>>,
}

#[derive(Debug)]
struct CompactScatterLayout {
    slot_count: usize,
    meta: TableId<u32>,
    slots: Vec<CompactSlotLayout>,
}

#[derive(Debug)]
enum CompactState {
    Reserved {
        identity: CompactPortIdentity,
        invocation: u64,
    },
    Published(CompactPortIngress),
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct CompactStream {
    headers: u64,
    words: u64,
    capacity: u32,
    kind: u32,
}
const _: () = assert!(size_of::<CompactStream>() == 24);

#[derive(Clone, Copy, Debug)]
#[repr(C)]
struct CompactScatter {
    streams: [CompactStream; MAX_COMPACT_SLOTS],
    meta: Handle,
    invocation: u64,
    generation: u64,
    slot_count: u32,
    enabled: u32,
}
const _: () = assert!(size_of::<CompactScatter>() == MAX_COMPACT_SLOTS * 24 + 3 * 8 + 2 * 4);

struct BuiltCompact {
    identity: CompactPortIdentity,
    invocation: u64,
    slot_count: usize,
    slots: Vec<CompactPortSlot>,
    meta: DeviceTable<u32>,
}

#[derive(Clone, Copy)]
pub(crate) struct AddressPorts<'a> {
    pub(crate) counts: RamPortCounts,
    pub(crate) cycles: &'a DeviceTable<F128>,
    pub(crate) occurrences: &'a DeviceTable<F128>,
    pub(crate) reads: &'a DeviceTable<F128>,
    pub(crate) writers: &'a DeviceTable<F128>,
    pub(crate) deltas: &'a DeviceTable<F128>,
    pub(crate) q: Option<&'a DeviceTable<F128>>,
}

#[derive(Debug)]
pub(crate) struct Layout {
    pub(crate) plan: RamPortPlan,
    log_t: usize,
    bits: usize,
    counts: RamPortCounts,
    kinds: PortKinds,
    rules: Vec<[u32; 8]>,
    rule_table: TableId<F128>,
    directory: TableId<F128>,
    records: Option<TableId<u64>>,
    progress: TableId<u64>,
    occurrences: TableId<F128>,
    writers: TableId<F128>,
    reads: TableId<F128>,
    deltas: TableId<F128>,
    blocks: TableId<F128>,
    q: TableId<F128>,
    prefix: TableId<F128>,
    prefix_capacity: usize,
    projected: TableId<F128>,
    shares: TableId<F128>,
    compact: Option<CompactScatterLayout>,
    compact_generation: AtomicU64,
    compact_state: Arc<CompactPortState>,
    state: Arc<PortState>,
}

#[derive(Debug)]
enum Binding {
    Source(LiveSource),
    Indexed {
        ports: IndexedPorts,
        programs: Box<[Program; 2]>,
    },
    Resident(Option<Pending>),
    Ready {
        projection: PortProjection,
        writes: Option<Projected>,
    },
}

/// Inputs shared with hosted port members after Read. Each index corresponds
/// to the same row of `events` and packs record (low 32), flag (next 16)
/// and verifier family slot (high 16). LinkAddr and PortBounds use the same
/// remapped bases as PortAccess and PortWrite. The optional tensor packet
/// supplies both pushed views through `ram/prefix.cuh`.
#[derive(Debug, Clone)]
pub struct PortProjection {
    pub indices: DeviceTable<u64>,
    pub events: DeviceTable<u64>,
    pub call_deltas: Option<DeviceTable<u64>>,
    pub prefix: Option<DeviceTable<F128>>,
    pub address: Vec<F128>,
    pub bit: Vec<F128>,
}

const PROGRESS_WORDS: usize = 10;

#[derive(Debug, Clone)]
struct Pending {
    projection: IndexedProjection,
    progress: DeviceTable<u64>,
    terminal: [u64; 2],
}

fn check_completion(
    words: &[u64],
    generation: u64,
    invocation: u64,
    bits: u32,
    terminal: [u64; 2],
) -> Result<(), ScheduleError> {
    if words.len() != PROGRESS_WORDS
        || invocation == 0
        || words[..3] != [generation, invocation, u64::from(bits)]
        || words[6..] != [invocation, terminal[0], invocation, terminal[1]]
    {
        return Err(ScheduleError::Unsupported {
            op_index: 0,
            op: "incomplete resident RAM program",
        });
    }
    Ok(())
}

impl PortBinding<'_> {
    /// Drain once both programs have been enqueued. No consumer gets a
    /// projection until both terminal absorptions and the history check pass.
    pub fn indexed_projection(
        &self,
        expected: HistoryIdentity,
        invocation: u64,
    ) -> Result<IndexedProjection, ScheduleError> {
        let pending = self.pending(expected, invocation)?;
        check_completion(
            &pending.progress.to_host()?,
            expected.generation,
            invocation,
            expected.address_bits,
            pending.terminal,
        )?;
        let (_, fault) = pending.projection.pending_image(expected, invocation)?;
        if fault.to_host()?.first() != Some(&0) {
            return Err(invalid());
        }
        Ok(pending.projection)
    }

    fn pending(
        &self,
        expected: HistoryIdentity,
        invocation: u64,
    ) -> Result<Pending, ScheduleError> {
        let slot = self.0.state.lock().map_err(|_| invalid())?;
        match slot.as_ref() {
            Some((scope, Binding::Resident(Some(pending))))
                if *scope == expected.proof && pending.projection.matches(expected, invocation) =>
            {
                Ok(pending.clone())
            }
            _ => Err(invalid()),
        }
    }

    pub fn projection(&self, proof: ProofScope) -> Result<PortProjection, ScheduleError> {
        let slot = self.0.state.lock().map_err(|_| invalid())?;
        match slot.as_ref() {
            Some((scope, Binding::Ready { projection, .. })) if *scope == proof => {
                Ok(projection.clone())
            }
            _ => Err(invalid()),
        }
    }
}

fn rules(plan: &RamPortPlan, families: &PortFamilies) -> Result<Vec<[u32; 8]>, ScheduleError> {
    if plan.families().len() != families.families().len() {
        return Err(invalid());
    }
    let mut rules = Vec::new();
    for (slot, (family, geometry)) in plan.families().iter().zip(families.families()).enumerate() {
        let lowering = &family.lowering;
        if geometry.id != family.id
            || geometry.family.lowering != *lowering
            || geometry.family.records > 31
            || slot > u16::MAX as usize
            || lowering.flags() > u16::MAX as usize
            || lowering.ports() > 3
        {
            return Err(invalid());
        }
        append_rules(&mut rules, lowering, slot, geometry.family.records)?;
    }
    Ok(rules)
}

fn append_rules(
    rules: &mut Vec<[u32; 8]>,
    lowering: &FamilyLowering,
    slot: usize,
    records: usize,
) -> Result<(), ScheduleError> {
    // The high halves of the three port specs carry selector, byte width and pair
    // count for crossings, or the two instruction halves and global flavour for calls.
    if lowering.straddle_family().is_some() {
        let pairs = lowering.pairs();
        let config = Configuration::RV64I.with(Addon::Zicclsm);
        let mut port_specs = [0u32; 3];
        for (_, port, word) in lowering.active() {
            if word.words > 255 || port >= 3 {
                return Err(invalid());
            }
            port_specs[port] |= word.words as u32 | (u32::from(word.increment.is_some()) << 8);
        }
        for (flag, &pair) in pairs.iter().enumerate() {
            let selector = config
                .variants()
                .find(|v| v.line_for(config).access.and_then(|a| a.kind) == Some(pair.kind))
                .and_then(|v| config.selector(v))
                .ok_or_else(invalid)?;
            let code =
                u32::from(kind_code(pair.kind).ok_or_else(invalid)?) | u32::from(pair.offset) << 8;
            let kind = 1 + u32::from(pair.kind.is_store());
            let instruction = selector as u32 | u32::from(pair.kind.width()) << 16;
            let mut row = [0; 8];
            row[..4].copy_from_slice(&[code, slot as u32, kind, records as u32]);
            row[4] = (instruction << 16) | port_specs[0];
            row[5] = (instruction & 0xffff_0000) | port_specs[1];
            row[6] = ((pairs.len() as u32) << 16) | port_specs[2];
            row[7] = flag as u32;
            rules.push(row);
        }
        return Ok(());
    }
    for flag in lowering.active_flavours() {
        let call = lowering.flavours().get(flag).ok_or_else(invalid)?.call;
        let (raw, flavour) = match call {
            PortCall::Keccak(k) => (k.word(), k.index() as u32),
            PortCall::Bigint(b) => (b.word(), u32::from(b.index())),
        };
        let mut row = [0; 8];
        row[..4].copy_from_slice(&[call.advice_code(), slot as u32, 0, records as u32]);
        row[4] = raw << 16;
        row[5] = raw & 0xffff_0000;
        row[6] = flavour << 16;
        row[7] = flag as u32;
        for (_, port, word) in lowering.active().filter(|(f, _, _)| *f == flag) {
            if word.words > 255 || port >= 3 {
                return Err(invalid());
            }
            row[4 + port] |= word.words as u32 | (u32::from(word.increment.is_some()) << 8);
        }
        rules.push(row);
    }
    Ok(())
}

/// Keeps one proof's resident port tables live through its memory stages.
#[must_use]
#[derive(Debug)]
pub struct PortBinding<'a>(&'a Layout);

type PortState = Mutex<Option<(ProofScope, Binding)>>;
type CompactPortState = Mutex<Option<CompactState>>;

/// Holds the automatic Read projection until the matching Value finishes.
#[derive(Debug)]
pub(crate) struct PortLease(Arc<PortState>);

impl Drop for PortLease {
    fn drop(&mut self) {
        if let Ok(mut slot) = self.0.lock() {
            *slot = None;
        }
    }
}

/// Keeps one proof's compact port reservation or published ingress live until
/// `memory.bytecode` consumes it or the proof scope ends.
#[derive(Debug)]
pub(crate) struct CompactPortLease(Arc<CompactPortState>);

impl Drop for CompactPortLease {
    fn drop(&mut self) {
        if let Ok(mut slot) = self.0.lock() {
            *slot = None;
        }
    }
}

impl Drop for PortBinding<'_> {
    fn drop(&mut self) {
        if let Ok(mut slot) = self.0.state.lock() {
            *slot = None;
        }
        self.0.clear_compact_ingress();
    }
}

/// Exact per-family record capacity shared by compact scatter declarations and
/// compact port projection plans: `min(geometry.capacity(), 2^log_t, 2^m)`.
pub(crate) fn compact_family_capacity(
    geometry: &PortGeometry,
    log_t: u32,
) -> Result<usize, ScheduleError> {
    let cycles = 1usize.checked_shl(log_t).ok_or_else(invalid)?;
    let geom_cap =
        usize::try_from(geometry.capacity().map_err(|_| invalid())?).map_err(|_| invalid())?;
    let max_cube = 1usize
        .checked_shl(geometry.family.records as u32)
        .ok_or_else(invalid)?;
    Ok(geom_cap.min(cycles).min(max_cube))
}

fn declare_compact_layout(
    shape: &mut Shape,
    log_t: u32,
    plan: &RamPortPlan,
    families: &PortFamilies,
) -> Result<CompactScatterLayout, ScheduleError> {
    let slot_count = plan.families().len();
    if slot_count == 0 || slot_count > MAX_COMPACT_SLOTS || slot_count != families.families().len()
    {
        return Err(invalid());
    }
    let retained = MEMORY_READ..=MEMORY_BYTECODE;
    let meta = shape.table(compact_meta_words(slot_count), retained.clone())?;
    let mut slots = Vec::new();
    for (slot, (family, geometry)) in plan.families().iter().zip(families.families()).enumerate() {
        let Some(kind) = CompactPortKind::for_family(family)? else {
            continue;
        };
        let cap = compact_family_capacity(geometry, log_t)?;
        let (headers, words) = if cap == 0 {
            (None, None)
        } else {
            let h = if kind.is_crossing() {
                CompactHeaderTableId::Crossing(shape.table(cap, retained.clone())?)
            } else {
                let len = cap.checked_mul(4).ok_or_else(invalid)?;
                CompactHeaderTableId::Keccak(shape.table(len, retained.clone())?)
            };
            let w_len = cap.checked_mul(kind.word_stride()).ok_or_else(invalid)?;
            let w = shape.table(w_len, retained.clone())?;
            (Some(h), Some(w))
        };
        slots.push(CompactSlotLayout {
            spec: CompactSlotSpec {
                slot,
                family_id: family.id,
                kind,
                record_bits: geometry.family.records,
                capacity: cap,
            },
            headers,
            words,
        });
    }
    Ok(CompactScatterLayout {
        slot_count,
        meta,
        slots,
    })
}

impl Layout {
    pub(crate) fn has_compact(&self) -> bool {
        self.compact.is_some()
    }

    pub(crate) fn matches_families(&self, families: &PortFamilies) -> bool {
        rules(&self.plan, families).is_ok_and(|r| r == self.rules)
    }

    pub(crate) fn matches(&self, plan: &RamPortPlan, families: &PortFamilies) -> bool {
        &self.plan == plan && self.matches_families(families)
    }

    pub(crate) fn declare(
        shape: &mut Shape,
        bits: usize,
        plan: &RamPortPlan,
        families: &PortFamilies,
        counts: RamPortCounts,
        prefix_capacity: usize,
    ) -> Result<Self, ScheduleError> {
        Self::from_rules(
            shape,
            bits,
            plan,
            rules(plan, families)?,
            counts,
            prefix_capacity,
        )
    }

    pub(crate) fn declare_with_compact(
        shape: &mut Shape,
        bits: usize,
        plan: &RamPortPlan,
        families: &PortFamilies,
        counts: RamPortCounts,
        prefix_capacity: usize,
    ) -> Result<Self, ScheduleError> {
        let log_t = shape.log_t();
        let compact = declare_compact_layout(shape, log_t, plan, families)?;
        Self::from_rules_inner(
            shape,
            bits,
            plan,
            rules(plan, families)?,
            counts,
            prefix_capacity,
            Some(compact),
        )
    }

    fn from_rules(
        shape: &mut Shape,
        bits: usize,
        plan: &RamPortPlan,
        rules: Vec<[u32; 8]>,
        counts: RamPortCounts,
        prefix_capacity: usize,
    ) -> Result<Self, ScheduleError> {
        Self::from_rules_inner(shape, bits, plan, rules, counts, prefix_capacity, None)
    }

    fn from_rules_inner(
        shape: &mut Shape,
        bits: usize,
        plan: &RamPortPlan,
        rules: Vec<[u32; 8]>,
        counts: RamPortCounts,
        prefix_capacity: usize,
        compact: Option<CompactScatterLayout>,
    ) -> Result<Self, ScheduleError> {
        let cycles = 1usize.checked_shl(shape.log_t()).ok_or_else(invalid)?;
        Self::check_counts(cycles, bits, plan, counts)?;
        if prefix_capacity > u32::MAX as usize {
            return Err(invalid());
        }
        let fields = PortFields::new(counts, bits, rules.len(), prefix_capacity);
        let read = MEMORY_READ;
        let shared = read..=MEMORY_VALUE;
        let retained = read..=MEMORY_BYTECODE;
        let mut table = |n: usize| shape.table(n.max(1), read..=read);
        Ok(Self {
            occurrences: table(fields.occurrences)?,
            writers: table(fields.writers)?,
            reads: table(fields.reads)?,
            deltas: table(fields.deltas)?,
            blocks: table(fields.blocks)?,
            q: table(fields.q)?,
            progress: shape.table(PROGRESS_WORDS, retained.clone())?,
            records: (fields.records != 0)
                .then(|| shape.table(fields.records, retained.clone()))
                .transpose()?,
            prefix: shape.table(fields.prefix, retained)?,
            prefix_capacity,
            rule_table: shape.table(fields.rule_table, shared.clone())?,
            directory: shape.table(fields.directory, shared.clone())?,
            projected: shape.table(fields.projected, shared.clone())?,
            shares: shape.table(fields.shares, shared)?,
            compact,
            compact_generation: AtomicU64::new(0),
            compact_state: Arc::default(),
            state: Arc::default(),
            log_t: cycles.ilog2() as usize,
            bits,
            plan: plan.clone(),
            kinds: PortKinds::of(plan),
            rules,
            counts,
        })
    }

    pub(crate) fn reserve_compact(
        &self,
        proof: ProofScope,
        lowest_address: u64,
    ) -> Result<Option<CompactPortLease>, ScheduleError> {
        let Some(compact) = &self.compact else {
            return Ok(None);
        };
        let generation = self
            .compact_generation
            .fetch_add(1, Ordering::AcqRel)
            .checked_add(1)
            .ok_or_else(invalid)?;
        let invocation = next_invocation()?;
        let identity = CompactPortIdentity {
            proof,
            generation,
            log_t: self.log_t as u32,
            address_bits: self.bits as u32,
            lowest_address,
            families_count: compact.slot_count as u32,
        };
        identity.check()?;
        let mut slot = self.compact_state.lock().map_err(|_| invalid())?;
        *slot = Some(CompactState::Reserved {
            identity,
            invocation,
        });
        Ok(Some(CompactPortLease(Arc::clone(&self.compact_state))))
    }

    pub(crate) fn compact_reservation(
        &self,
        proof: ProofScope,
    ) -> Option<(CompactPortIdentity, u64)> {
        let slot = self.compact_state.lock().ok()?;
        match slot.as_ref()? {
            CompactState::Reserved {
                identity,
                invocation,
            } if identity.proof == proof => Some((*identity, *invocation)),
            CompactState::Published(ingress) if ingress.identity.proof == proof => {
                Some((ingress.identity, ingress.invocation))
            }
            _ => None,
        }
    }

    #[cfg(all(test, feature = "test-utils"))]
    pub(crate) fn compact_ingress(
        &self,
        expected: CompactPortIdentity,
        invocation: u64,
    ) -> Result<CompactPortIngress, ScheduleError> {
        let slot = self.compact_state.lock().map_err(|_| invalid())?;
        match slot.as_ref() {
            Some(CompactState::Published(ingress)) if ingress.matches(expected, invocation) => {
                Ok(ingress.clone())
            }
            _ => Err(invalid()),
        }
    }

    pub(crate) fn take_compact_ingress(
        &self,
        expected: CompactPortIdentity,
        invocation: u64,
    ) -> Result<CompactPortIngress, ScheduleError> {
        let mut slot = self.compact_state.lock().map_err(|_| invalid())?;
        match slot.as_ref() {
            Some(CompactState::Published(ingress)) if ingress.matches(expected, invocation) => {
                match slot.take() {
                    Some(CompactState::Published(ingress)) => Ok(ingress),
                    _ => Err(invalid()),
                }
            }
            _ => Err(invalid()),
        }
    }

    pub(crate) fn clear_compact_ingress(&self) {
        if let Ok(mut slot) = self.compact_state.lock() {
            *slot = None;
        }
    }

    pub(crate) fn bind_indexed(
        &self,
        expected: HistoryIdentity,
        invocation: u64,
        incoming: &IncomingImage,
        source: IndexedPorts,
        programs: [&Program; 2],
    ) -> Result<PortBinding<'_>, ScheduleError> {
        let mut slot = self.state.lock().map_err(|_| invalid())?;
        if slot.is_some()
            || !source
                .history
                .matches_incoming(expected, invocation, incoming)
            || !source.accepts(self)
            || !source.claim()
        {
            return Err(invalid());
        }
        // Z2 replay explicitly suppresses host-source compact scatter.
        self.clear_compact_ingress();
        *slot = Some((
            source.identity().proof,
            Binding::Indexed {
                ports: source,
                programs: Box::new(programs.map(Clone::clone)),
            },
        ));
        Ok(PortBinding(self))
    }

    pub(crate) fn is_indexed(&self, proof: ProofScope) -> Result<bool, ScheduleError> {
        let slot = self.state.lock().map_err(|_| invalid())?;
        match slot.as_ref() {
            Some((scope, Binding::Indexed { .. })) if *scope == proof => Ok(true),
            Some((_, Binding::Indexed { .. } | Binding::Resident(_))) => Err(invalid()),
            _ => Ok(false),
        }
    }

    pub(crate) fn ready(&self, proof: ProofScope) -> Result<bool, ScheduleError> {
        let slot = self.state.lock().map_err(|_| invalid())?;
        match slot.as_ref() {
            Some((_, Binding::Indexed { .. } | Binding::Resident(_))) => Err(invalid()),
            Some((scope, Binding::Ready { .. })) => Ok(*scope == proof),
            _ => Ok(false),
        }
    }

    pub(crate) fn publish(
        &self,
        proof: ProofScope,
        built: &Built,
        address: &[F128],
    ) -> Result<(), ScheduleError> {
        let mut slot = self.state.lock().map_err(|_| invalid())?;
        let Some((scope, binding)) = slot.as_mut() else {
            return Err(invalid());
        };
        let Binding::Source(bound) = binding else {
            return Err(invalid());
        };
        // A guard may have been dropped and rebound while Read was in flight.
        if *scope != proof || !Arc::ptr_eq(&bound.source, &built.source) {
            return Err(invalid());
        }
        if let Some(compact) = &built.compact {
            let mut compact_slot = self.compact_state.lock().map_err(|_| invalid())?;
            match compact_slot.as_ref() {
                Some(CompactState::Reserved {
                    identity,
                    invocation,
                }) if *identity == compact.identity
                    && identity.proof == proof
                    && *invocation == compact.invocation => {}
                _ => return Err(invalid()),
            }
            *compact_slot = Some(CompactState::Published(CompactPortIngress {
                identity: compact.identity,
                invocation: compact.invocation,
                slot_count: compact.slot_count,
                slots: compact.slots.clone(),
                meta: compact.meta.clone(),
                prefix: built.prefix.clone(),
                address: address.to_vec(),
                bit: built.bit.clone(),
            }));
        }
        let writes = (self.counts.writer_families != 0).then(|| built.projected());
        let source = &built.source;
        *binding = Binding::Ready {
            projection: PortProjection {
                indices: built.records.clone().into_read_only(),
                events: source.events.clone().into_read_only(),
                call_deltas: source.call_deltas.clone().map(DeviceTable::into_read_only),
                prefix: built.prefix.clone(),
                address: address.to_vec(),
                bit: built.bit.clone(),
            },
            writes,
        };
        Ok(())
    }

    pub(crate) fn take_value(
        &self,
        proof: ProofScope,
        address: &[F128],
        bit: &[F128],
    ) -> Result<Option<Projected>, ScheduleError> {
        let mut slot = self.state.lock().map_err(|_| invalid())?;
        match slot.as_mut() {
            Some((scope, Binding::Ready { projection, writes }))
                if *scope == proof && projection.address == address && projection.bit == bit =>
            {
                let projected = writes.take();
                if self.counts.writer_families != 0 && projected.is_none() {
                    return Err(invalid());
                }
                Ok(projected)
            }
            _ => Err(invalid()),
        }
    }

    pub(crate) fn prepare_build<'a>(
        &self,
        ctx: &'a ProofContext,
        live: LiveSource,
        expanded: &ExpandedTrace,
        bit: &[F128],
        lift: TableId<F128>,
    ) -> Result<Option<PreparedBuild<'a>>, ScheduleError> {
        let LiveSource { source, counts: c } = live;
        let Some(trace) = expanded.ram_trace() else {
            return Ok(None);
        };
        let cycles = 1 << self.log_t;
        if !self.counts.covers(c)
            || trace.log_t() != self.log_t
            || trace.address_bits() != self.bits
            || expanded.index().len() != cycles
            || bit.len() != 6
        {
            return Ok(None);
        }
        if !source.prefix.matches(&self.plan, bit)
            || self.rules.iter().any(|rule| {
                source.prefix.field_count() != 0
                    && self
                        .plan
                        .families()
                        .get(rule[1] as usize)
                        .is_some_and(RamPortFamily::reads_virtually)
                    && source.prefix.record_bits(rule[1] as usize) != Some(rule[3] as usize)
            })
        {
            return Ok(None);
        }
        let word = |index: usize| expanded.words().get(index).filter(|t| t.len() == cycles);
        let (Some(inc), Some(rd_pre)) = (
            word(TraceLayout::inc_word()),
            word(TraceLayout::rd_pre_value()),
        ) else {
            return Ok(None);
        };
        let lift = DeviceTable::from_host(ctx, lift, &eq_table(bit, None))?.into_read_only();
        let rules = self
            .rules
            .as_flattened()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| {
                F128::from_raw(
                    v.iter()
                        .rev()
                        .fold(0u128, |x, &word| (x << 32) | u128::from(word)),
                )
            })
            .collect::<Vec<_>>();
        let prefix = (source.prefix.field_count() != 0)
            .then(|| {
                DeviceTable::from_host(ctx, self.prefix, source.prefix.fields())
                    .map(DeviceTable::into_read_only)
            })
            .transpose()?;

        let (built_compact, compact_args, compact_tables) = if let Some(layout) = &self.compact {
            let bound_proof = {
                let slot = self.state.lock().map_err(|_| invalid())?;
                match slot.as_ref() {
                    Some((scope, Binding::Source(bound)))
                        if Arc::ptr_eq(&bound.source, &source) =>
                    {
                        *scope
                    }
                    _ => return Err(invalid()),
                }
            };
            let (identity, invocation) = {
                let slot = self.compact_state.lock().map_err(|_| invalid())?;
                match slot.as_ref() {
                    Some(CompactState::Reserved {
                        identity,
                        invocation,
                    }) if identity.proof == bound_proof => (*identity, *invocation),
                    _ => return Err(invalid()),
                }
            };
            let meta = ctx.reserve(layout.meta, compact_meta_words(layout.slot_count))?;
            let mut scatter = CompactScatter {
                streams: [CompactStream::default(); MAX_COMPACT_SLOTS],
                meta: meta.device_mut(),
                invocation,
                generation: identity.generation,
                slot_count: layout.slot_count as u32,
                enabled: 1,
            };
            let mut compact_slots = Vec::with_capacity(layout.slots.len());
            let mut extra_tables = Vec::with_capacity(1 + 2 * layout.slots.len());
            extra_tables.push(meta.ordered_fields());
            for entry in &layout.slots {
                let spec = entry.spec;
                let (headers, words, h_addr, w_addr) = match (&entry.headers, &entry.words) {
                    (Some(h_id), Some(w_id)) => {
                        let headers = match *h_id {
                            CompactHeaderTableId::Crossing(id) => {
                                CompactPortHeaders::Crossing(ctx.reserve(id, spec.capacity)?)
                            }
                            CompactHeaderTableId::Keccak(id) => {
                                CompactPortHeaders::Keccak(ctx.reserve(id, 4 * spec.capacity)?)
                            }
                        };
                        let words = ctx.reserve(*w_id, spec.capacity * spec.kind.word_stride())?;
                        let h_addr = headers.device_addr();
                        let w_addr = words.device().addr() as u64;
                        extra_tables.push(headers.ordered_fields());
                        extra_tables.push(words.ordered_fields());
                        (
                            Some(headers.into_read_only()),
                            Some(words.into_read_only()),
                            h_addr,
                            w_addr,
                        )
                    }
                    (None, None) => (None, None, 0, 0),
                    _ => return Err(invalid()),
                };
                scatter.streams[spec.slot] = CompactStream {
                    headers: h_addr,
                    words: w_addr,
                    capacity: spec.capacity as u32,
                    kind: spec.kind as u32,
                };
                compact_slots.push(CompactPortSlot {
                    slot: spec.slot,
                    family_id: spec.family_id,
                    kind: spec.kind,
                    record_bits: spec.record_bits,
                    capacity: spec.capacity,
                    headers,
                    words,
                });
            }
            (
                Some(BuiltCompact {
                    identity,
                    invocation,
                    slot_count: layout.slot_count,
                    slots: compact_slots,
                    meta: meta.into_read_only(),
                }),
                Some(scatter),
                extra_tables,
            )
        } else {
            (None, None, Vec::new())
        };

        let f = PortFields::new(c, self.bits, self.rules.len(), self.prefix_capacity);
        let built = Built {
            prefix,
            source,
            counts: c,
            lift,
            rules: DeviceTable::from_host(ctx, self.rule_table, &rules)?,
            cycles: ctx.reserve(self.directory, f.directory)?,
            records: ctx.reserve(self.records.ok_or_else(invalid)?, f.records)?,
            occurrences: ctx.reserve(self.occurrences, f.occurrences)?,
            writers: ctx.reserve(self.writers, f.writers)?,
            reads: ctx.reserve(self.reads, f.reads)?,
            deltas: ctx.reserve(self.deltas, f.deltas)?,
            projected: ctx.reserve(self.projected, f.projected)?,
            shares: ctx.reserve(self.shares, f.shares)?,
            bit: bit.to_vec(),
            compact: built_compact,
        };
        let blocks = ctx.reserve(self.blocks, f.blocks)?;
        let mut args = built.args(trace);
        args.blocks = blocks.device_mut();
        args.inc = inc.device();
        args.rd_pre = rd_pre.device();
        let mut tables = built.inputs(trace);
        tables.extend([
            built.projected.clone(),
            blocks,
            inc.ordered_fields(),
            rd_pre.ordered_fields(),
        ]);
        tables.extend(compact_tables);
        Ok(Some(PreparedBuild {
            ctx,
            built,
            args,
            compact_args,
            tables,
        }))
    }
}

/// The table leases keep every pointer in the launch arguments live.
pub(crate) struct PreparedBuild<'a> {
    ctx: &'a ProofContext,
    built: Built,
    args: Build,
    compact_args: Option<CompactScatter>,
    tables: Vec<DeviceTable<F128>>,
}

impl PreparedBuild<'_> {
    #[cfg(all(test, not(feature = "cuda")))]
    pub(crate) fn layout_for_test(&self) -> &Built {
        &self.built
    }

    pub(crate) fn launch(self) -> Result<Built, ScheduleError> {
        let compact_ptr = self
            .compact_args
            .as_ref()
            .map_or(ptr::null(), |args| &raw const *args);
        self.ctx
            .launch("bjg_ram_ports_build", self.tables.iter(), |stream| {
                #[cfg(feature = "cuda")]
                crate::device::telemetry::called("bjg_ram_ports_build");
                // SAFETY: all inputs have matching leases and checked capacities.
                unsafe { raw::bjg_ram_ports_build(&raw const self.args, compact_ptr, stream) }
            })?;
        Ok(self.built)
    }
}

pub(crate) struct Built {
    source: Arc<ResidentPorts>,
    counts: RamPortCounts,
    cycles: DeviceTable<F128>,
    rules: DeviceTable<F128>,
    records: DeviceTable<u64>,
    prefix: Option<DeviceTable<F128>>,
    occurrences: DeviceTable<F128>,
    writers: DeviceTable<F128>,
    reads: DeviceTable<F128>,
    deltas: DeviceTable<F128>,
    projected: DeviceTable<F128>,
    shares: DeviceTable<F128>,
    lift: DeviceTable<F128>,
    bit: Vec<F128>,
    compact: Option<BuiltCompact>,
}

#[repr(C)]
struct Build {
    events: *const c_void,
    raw_deltas: *const c_void,
    trace: *const c_void,
    inc: *const c_void,
    rd_pre: *const c_void,
    lift: *const c_void,
    rules: *const c_void,
    cycles: Handle,
    occurrences: Handle,
    writers: Handle,
    records: Handle,
    deltas: Handle,
    blocks: Handle,
    count: u32,
    words: u32,
    writes: u32,
    rules_count: u32,
    log_t: u32,
    address_bits: u32,
    raw_count: u32,
    writer_groups: u32,
    seen: Handle,
}

impl Built {
    fn args(&self, trace: &RamTrace) -> Build {
        let raw = self.source.call_deltas.as_ref();
        Build {
            events: self.source.events.device(),
            raw_deltas: raw.map_or(ptr::null(), DeviceTable::device),
            trace: trace.table().device(),
            inc: ptr::null(),
            rd_pre: ptr::null(),
            lift: self.lift.device(),
            rules: self.rules.device(),
            cycles: self.cycles.device_mut(),
            occurrences: self.occurrences.device_mut(),
            writers: self.writers.device_mut(),
            records: self.records.device_mut(),
            deltas: self.deltas.device_mut(),
            blocks: ptr::null_mut(),
            count: self.counts.groups as u32,
            words: self.counts.occurrences as u32,
            writes: self.counts.writers as u32,
            rules_count: (self.rules.len() / 2) as u32,
            log_t: trace.log_t() as u32,
            address_bits: trace.address_bits() as u32,
            raw_count: raw.map_or(0, |t| t.len() as u32),
            writer_groups: self.counts.writer_groups as u32,
            seen: self.projected.device_mut(),
        }
    }

    fn inputs(&self, trace: &RamTrace) -> Vec<DeviceTable<F128>> {
        let mut inputs = vec![
            trace.table().clone(),
            self.lift.clone(),
            self.rules.clone(),
            self.cycles.clone(),
            self.occurrences.clone(),
            self.writers.clone(),
            self.deltas.clone(),
        ];
        inputs.push(self.records.ordered_fields());
        inputs.push(self.source.events.ordered_fields());
        inputs.extend(
            self.source
                .call_deltas
                .as_ref()
                .map(DeviceTable::ordered_fields),
        );
        inputs
    }

    pub(super) fn apply(
        &self,
        ctx: &ProofContext,
        trace: &RamTrace,
        words: &DeviceTable<F128>,
    ) -> Result<(), ScheduleError> {
        if self.counts.writers == 0 {
            return Ok(());
        }
        if words.is_read_only() || words.len() != 1 << (trace.address_bits() - 1) {
            return Err(invalid());
        }
        let args = self.args(trace);
        let tables = self.inputs(trace);
        ctx.launch(
            "bjg_ram_ports_final",
            tables.iter().chain([words]),
            |stream| {
                #[cfg(feature = "cuda")]
                crate::device::telemetry::called("bjg_ram_ports_final");
                // SAFETY: the builder checked the occurrence and delta indices on this stream.
                unsafe { raw::bjg_ram_ports_final(&raw const args, words.device_mut(), stream) }
            },
        )?;
        Ok(())
    }

    pub(crate) fn address<'a>(&'a self, q: Option<&'a DeviceTable<F128>>) -> AddressPorts<'a> {
        AddressPorts {
            counts: self.counts,
            cycles: &self.cycles,
            occurrences: &self.occurrences,
            reads: &self.reads,
            writers: &self.writers,
            deltas: &self.deltas,
            q,
        }
    }
}

#[repr(C)]
struct Weight {
    events: *const c_void,
    cycles: *const c_void,
    records: *const c_void,
    rules: *const c_void,
    lift: *const c_void,
    point: *const c_void,
    prefix: *const c_void,
    reads: Handle,
    target: Handle,
    scale: [u64; 2],
    count: u32,
    family: u32,
    bits: u32,
    compare: u32,
    prefix_len: u64,
}

impl Built {
    pub(crate) fn lift(&self) -> &DeviceTable<F128> {
        &self.lift
    }

    fn weight(&self, ctx: &ProofContext, scale: F128) -> Result<(), ScheduleError> {
        let prefix = self.prefix.as_ref().ok_or_else(invalid)?;
        let args = Weight {
            events: self.source.events.device(),
            cycles: self.cycles.device(),
            records: self.records.device(),
            rules: self.rules.device(),
            lift: self.lift.device(),
            point: ptr::null(),
            prefix: prefix.device(),
            reads: self.reads.device_mut(),
            target: ptr::null_mut(),
            scale: [scale.to_raw() as u64, (scale.to_raw() >> 64) as u64],
            count: self.counts.groups as u32,
            family: 0,
            bits: 0,
            compare: 0,
            prefix_len: prefix.len() as u64,
        };
        let records = self.records.ordered_fields();
        let events = self.source.events.ordered_fields();
        ctx.launch(
            "bjg_ram_ports_weight",
            [
                &self.cycles,
                &self.rules,
                &self.lift,
                &self.reads,
                &records,
                &events,
                prefix,
            ]
            .into_iter(),
            |stream| {
                #[cfg(feature = "cuda")]
                crate::device::telemetry::called("bjg_ram_ports_weight");
                // SAFETY: record IDs and rule slots were checked by the builder.
                unsafe { raw::bjg_ram_ports_weight(&raw const args, stream) }
            },
        )?;
        Ok(())
    }

    pub(crate) fn prepare(
        &self,
        ctx: &ProofContext,
        layout: &Layout,
        ports: &RamReadPorts<F128>,
    ) -> Result<Option<DeviceTable<F128>>, ScheduleError> {
        if ports.plan() != &layout.plan {
            return Err(invalid());
        }
        if let Some(memory) = &ports.memory {
            self.weight(ctx, memory.fold)?;
        }
        ports
            .q
            .as_ref()
            .map(|q| DeviceTable::from_host(ctx, layout.q, q).map_err(ScheduleError::from))
            .transpose()
    }
}

#[cfg(feature = "cuda")]
mod raw {
    use super::{Build, CompactScatter, Handle, Status, Weight};
    extern "C" {
        pub(super) fn bjg_ram_ports_build(
            args: *const Build,
            compact: *const CompactScatter,
            stream: Handle,
        ) -> Status;
        pub(super) fn bjg_ram_ports_final(
            args: *const Build,
            words: Handle,
            stream: Handle,
        ) -> Status;
        pub(super) fn bjg_ram_ports_weight(args: *const Weight, stream: Handle) -> Status;
    }
}
#[cfg(not(feature = "cuda"))]
mod raw {
    use super::{Build, CompactScatter, Handle, Status, Weight};
    use crate::device::ffi::ERROR_NO_DEVICE;
    pub(super) unsafe fn bjg_ram_ports_build(
        _: *const Build,
        _: *const CompactScatter,
        _: Handle,
    ) -> Status {
        ERROR_NO_DEVICE
    }
    pub(super) unsafe fn bjg_ram_ports_final(_: *const Build, _: Handle, _: Handle) -> Status {
        ERROR_NO_DEVICE
    }
    pub(super) unsafe fn bjg_ram_ports_weight(_: *const Weight, _: Handle) -> Status {
        ERROR_NO_DEVICE
    }
}

// keep: (c) each active flavour preserves the ISA's base order, word count and direction
#[test]
#[expect(clippy::unwrap_used, reason = "all catalogue entries must lower")]
fn ram_call_rules_match_every_isa_port() {
    use binary_jolt_isa::{BigintFlavour, KeccakCall, PortCall};
    let calls = KeccakCall::ALL.into_iter().map(PortCall::Keccak).chain(
        (0..=u8::MAX)
            .filter_map(BigintFlavour::from_index)
            .map(PortCall::Bigint),
    );
    for call in calls {
        let lowering = FamilyLowering::new(&[call]).unwrap();
        let mut entries = Vec::new();
        append_rules(&mut entries, &lowering, 7, 4).unwrap();
        assert_eq!(entries.len(), 1);
        let row = entries[0];
        assert_eq!(row[..4], [call.advice_code(), 7, 0, 4]);
        assert_eq!(lowering.flavours()[row[7] as usize].call, call);
        let mut widths = [0; 3];
        for (p, word) in call.ports().enumerate() {
            widths[p] = word.words as u32 | (u32::from(word.access.writes()) << 8);
        }
        assert_eq!([row[4], row[5], row[6]].map(|p| p & 0xffff), widths);
        let raw = (row[4] >> 16) | (row[5] & 0xffff_0000);
        assert_eq!(
            raw,
            match call {
                PortCall::Keccak(k) => k.word(),
                PortCall::Bigint(b) => b.word(),
            }
        );
        assert_eq!(row[6] >> 16, call.advice_code() & 255);
    }
}

// keep: (c) every straddle pair lowers to a valid crossing rule and matches verifier dyadic tile ranks
#[test]
#[expect(clippy::unwrap_used, reason = "fixed valid straddle catalogue")]
fn straddle_rules_and_tile_ranks_match_verifier() {
    use binary_jolt_arith::family::capacity::{RecordEntries, RecordEntry, RecordType};
    use binary_jolt_arith::FamilyKind;
    for family in Family::ALL {
        let lowering = FamilyLowering::straddle(family);
        let mut entries = Vec::new();
        append_rules(&mut entries, &lowering, 3, 6).unwrap();
        let pairs = family.pairs();
        assert_eq!(entries.len(), pairs.len());
        let expected_kind = 1 + u32::from(family == Family::StraddleStore);
        let expected_port = if family == Family::StraddleStore {
            258
        } else {
            2
        };
        for (flag, (row, &pair)) in entries.iter().zip(pairs).enumerate() {
            let code = u32::from(kind_code(pair.kind).unwrap()) | (u32::from(pair.offset) << 8);
            assert_eq!(row[..4], [code, 3, expected_kind, 6]);
            assert_eq!(row[4] & 0xffff, expected_port);
            assert_eq!(row[5] >> 16, u32::from(pair.kind.width()));
            assert_eq!(row[5] & 0xffff, 0);
            assert_eq!(row[6], (pairs.len() as u32) << 16);
            assert_eq!(row[7], flag as u32);
        }
    }
    let counts = [(0usize, 0u32), (10, 5), (22, 3), (25, 1)];
    let declared = RecordEntries::new([
        RecordEntry::new(RecordType::StraddleLoad(0), 2, Some(0)).unwrap(),
        RecordEntry::new(RecordType::StraddleLoad(10), 6, Some(5)).unwrap(),
        RecordEntry::new(RecordType::StraddleLoad(22), 4, Some(3)).unwrap(),
        RecordEntry::new(RecordType::StraddleLoad(25), 1, Some(1)).unwrap(),
    ])
    .unwrap();
    let table = declared.class_tiles(FamilyKind::StraddleLoad).unwrap();
    let mut totals = [0u32; 37];
    for &(local, count) in &counts {
        totals[local] = count;
    }
    for tile in table.tiles() {
        assert_eq!(tile.class_id.family(), FamilyKind::StraddleLoad);
        let local = tile.class_id.straddle_index().unwrap();
        for offset in 0..(1u32 << tile.log_size) {
            let k = tile.local_start as u32 + offset;
            assert_eq!(
                host_compact::straddle_public_rank(&totals, 1, local, k).unwrap(),
                tile.global_start as u32 + offset
            );
        }
    }
}

#[cfg(test)]
pub(crate) mod host_compact {
    use super::*;
    #[cfg(feature = "test-utils")]
    use binary_jolt_arith::family::capacity::{RecordEntries, RecordType};
    #[cfg(feature = "test-utils")]
    use binary_jolt_arith::FamilyKind;
    #[cfg(feature = "test-utils")]
    use binary_jolt_verifier::stages::memory::read::ports::RamMemoryRead;
    #[cfg(feature = "test-utils")]
    use jolt_field::Zero;
    #[cfg(feature = "test-utils")]
    use std::collections::BTreeMap;
    use std::collections::HashSet;
    #[cfg(feature = "test-utils")]
    use std::ops::Range;

    const STORE_BIT: u64 = 1 << 63;
    const LOAD_PAIRS: usize = 26;
    const STORE_PAIRS: usize = 11;
    const STRADDLE_CLASSES: usize = LOAD_PAIRS + STORE_PAIRS;

    pub(super) fn straddle_public_rank(
        totals: &[u32; STRADDLE_CLASSES],
        kind: u32,
        local: usize,
        k: u32,
    ) -> Result<u32, HostEmitError> {
        let (base, count) = if kind == 2 {
            (LOAD_PAIRS, STORE_PAIRS)
        } else {
            (0, LOAD_PAIRS)
        };
        if local >= count {
            return Err(HostEmitError::Trap("invalid straddle class"));
        }
        let c = totals[base + local];
        if k >= c {
            return Err(HostEmitError::Trap("straddle class ordinal out of range"));
        }
        let b = (c ^ k).ilog2();
        let wider_mask = if b >= 31 { 0u32 } else { !0u32 << (b + 1) };
        let same_bit = 1u32 << b;
        let mut global_start = 0u32;
        for (j, &cj) in totals[base..base + count].iter().enumerate() {
            global_start += cj & wider_mask;
            if j < local {
                global_start += cj & same_bit;
            }
        }
        Ok(global_start + (k & (same_bit - 1)))
    }

    #[derive(Debug, Default)]
    pub(crate) struct HostSlotOutput {
        pub(crate) keys: Vec<u64>,
        pub(crate) headers: Vec<u32>,
        pub(crate) words: Vec<u64>,
    }

    #[derive(Debug)]
    pub(crate) struct HostEmitOutput {
        pub(crate) slots: Vec<HostSlotOutput>,
        pub(crate) meta: Vec<u32>,
        pub(crate) records: Vec<u64>,
        pub(crate) rule_indices: Vec<usize>,
    }

    #[derive(Debug, PartialEq, Eq)]
    pub(crate) enum HostEmitError {
        Trap(&'static str),
        Invalid,
    }

    /// Host mirror of `cuda/device/ram/ports.cuh::{pack_rows, port_scan_tiles, port_emit, port_scatter_compact}`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors FlatBuild + CompactScatter launch parameters"
    )]
    pub(crate) fn emit_compact(
        events: &[[u64; 6]],
        raw_deltas: &[u64],
        trace: &[u64],
        inc: &[u64],
        rd_pre: &[u64],
        rules: &[[u32; 8]],
        log_t: u32,
        address_bits: u32,
        slot_count: usize,
        specs: &[CompactSlotSpec],
        generation: u64,
        invocation: u64,
    ) -> Result<HostEmitOutput, HostEmitError> {
        if log_t == 0
            || log_t > 26
            || address_bits == 0
            || address_bits > 25
            || slot_count == 0
            || slot_count > MAX_COMPACT_SLOTS
            || generation == 0
            || invocation == 0
            || trace.len() < (1 << log_t)
            || inc.len() < (1 << log_t)
            || rd_pre.len() < (1 << log_t)
        {
            return Err(HostEmitError::Invalid);
        }
        let mut slot_specs: [Option<CompactSlotSpec>; MAX_COMPACT_SLOTS] =
            [None; MAX_COMPACT_SLOTS];
        let mut slot_index: [Option<usize>; MAX_COMPACT_SLOTS] = [None; MAX_COMPACT_SLOTS];
        let mut outputs = Vec::with_capacity(specs.len());
        for (idx, &spec) in specs.iter().enumerate() {
            if spec.slot >= slot_count
                || slot_specs[spec.slot].is_some()
                || spec.capacity > (1usize << log_t)
            {
                return Err(HostEmitError::Invalid);
            }
            slot_specs[spec.slot] = Some(spec);
            slot_index[spec.slot] = Some(idx);
            let mut out = HostSlotOutput::default();
            if spec.kind.is_crossing() {
                out.keys.resize(spec.capacity, 0);
            } else {
                out.headers.resize(4 * spec.capacity, 0);
            }
            out.words.resize(spec.capacity * spec.kind.word_stride(), 0);
            outputs.push(out);
        }
        // Mirrors `compact_init_meta` in `port_scan_tiles` / `compact_init_zero_kernel`.
        let mut meta = vec![0u32; compact_meta_words(slot_count)];
        meta[2 * slot_count] = 0;
        meta[2 * slot_count + 1] = slot_count as u32;
        meta[2 * slot_count + 2] = invocation as u32;
        meta[2 * slot_count + 3] = (invocation >> 32) as u32;
        meta[2 * slot_count + 4] = generation as u32;
        meta[2 * slot_count + 5] = (generation >> 32) as u32;

        if events.is_empty() {
            return Ok(HostEmitOutput {
                slots: outputs,
                meta,
                records: Vec::new(),
                rule_indices: Vec::new(),
            });
        }

        let mut straddle_totals = [0u32; STRADDLE_CLASSES];
        for event in events {
            let header = event[0];
            let is_call = (header >> 63) != 0;
            let code = ((header & !(1u64 << 63)) >> 32) as u32;
            let rule = rules
                .iter()
                .find(|r| r[0] == code && (r[2] == 0) == is_call)
                .ok_or(HostEmitError::Trap("unknown rule"))?;
            if rule[2] == 1 {
                let local = rule[7] as usize;
                if local >= LOAD_PAIRS {
                    return Err(HostEmitError::Trap("invalid straddle class"));
                }
                straddle_totals[local] += 1;
            } else if rule[2] == 2 {
                let local = rule[7] as usize;
                if local >= STORE_PAIRS {
                    return Err(HostEmitError::Trap("invalid straddle class"));
                }
                straddle_totals[LOAD_PAIRS + local] += 1;
            }
        }

        let cycles = 1u32 << log_t;
        let limit = 1u64 << address_bits;
        let mut seen = HashSet::with_capacity(events.len());
        let mut class_ordinals = [0u32; STRADDLE_CLASSES];
        let mut records = Vec::with_capacity(events.len());
        let mut rule_indices = Vec::with_capacity(events.len());
        let mut prev_cycle = None;

        for event in events {
            let header = event[0];
            let is_call = (header >> 63) != 0;
            let code = ((header & !(1u64 << 63)) >> 32) as u32;
            let (rule_idx, rule) = rules
                .iter()
                .enumerate()
                .find(|(_, r)| r[0] == code && (r[2] == 0) == is_call)
                .ok_or(HostEmitError::Trap("unknown rule"))?;
            let cycle = header as u32;
            if cycle >= cycles {
                return Err(HostEmitError::Trap("cycle out of range"));
            }
            if prev_cycle.is_some_and(|prev| cycle <= prev) {
                return Err(HostEmitError::Trap("non-monotonic cycle"));
            }
            prev_cycle = Some(cycle);
            let tword = trace[cycle as usize];
            if (tword & STORE_BIT) != 0 && inc[cycle as usize] != 0 {
                return Err(HostEmitError::Trap("native store with port event"));
            }
            let straddle = rule[2] != 0;
            let mut writes = 0u32;
            for p in 0..3 {
                let port = rule[4 + p];
                if (port & 256) != 0 {
                    writes += port & 255;
                }
            }
            if straddle {
                let is_store = rule[2] == 2;
                if (tword & !STORE_BIT) != event[1] || ((tword & STORE_BIT) != 0) != is_store {
                    return Err(HostEmitError::Trap("straddle trace mismatch"));
                }
                let offset = rule[0] >> 8;
                let width = rule[5] >> 16;
                if offset >= 8 || width > 8 || offset + width <= 8 {
                    return Err(HostEmitError::Trap("invalid crossing rule"));
                }
                if is_store {
                    let shift = 8 * offset;
                    let mask = u64::MAX >> (64 - 8 * width);
                    let src = rd_pre[cycle as usize];
                    let lo = (event[2] ^ (src << shift)) & (mask << shift);
                    let hi = (event[3] ^ (src >> (64 - shift))) & (mask >> (64 - shift));
                    if event[4] != lo || event[5] != hi {
                        return Err(HostEmitError::Trap("straddle store delta mismatch"));
                    }
                } else if event[4] != 0 || event[5] != 0 {
                    return Err(HostEmitError::Trap("straddle load nonzero delta"));
                }
            } else if writes != 0
                && (event[4] > raw_deltas.len() as u64
                    || u64::from(writes) > raw_deltas.len() as u64 - event[4])
            {
                return Err(HostEmitError::Trap("raw_deltas out of bounds"));
            }
            let record = if straddle {
                let cls = if rule[2] == 2 { LOAD_PAIRS } else { 0 } + rule[7] as usize;
                let k = class_ordinals[cls];
                class_ordinals[cls] += 1;
                u64::from(straddle_public_rank(
                    &straddle_totals,
                    rule[2],
                    rule[7] as usize,
                    k,
                )?)
            } else {
                event[5]
            };
            if rule[3] > 31 || record >= (1u64 << rule[3]) {
                return Err(HostEmitError::Trap("record >= 2^m"));
            }
            let key = (u64::from(rule[1]) << 32) | (record + 1);
            if !seen.insert(key) {
                return Err(HostEmitError::Trap("duplicate (family, record)"));
            }
            records.push(record | (u64::from(rule[7]) << 32) | (u64::from(rule[1]) << 48));
            rule_indices.push(rule_idx);
            for p in 0..3 {
                let width = u64::from(rule[4 + p] & 255);
                if width == 0 {
                    continue;
                }
                let base = event[1 + p];
                if base >= limit || width > limit - base {
                    return Err(HostEmitError::Trap("base out of address range"));
                }
            }

            // Mirrors `port_scatter_compact`.
            let slot = rule[1] as usize;
            if slot >= slot_count {
                meta[2 * slot_count] |= 1;
                continue;
            }
            let Some(spec) = slot_specs[slot] else {
                continue;
            };
            let out_idx = slot_index[slot].ok_or(HostEmitError::Invalid)?;
            if record as usize >= spec.capacity {
                meta[2 * slot_count] |= 1;
                continue;
            }
            let local = rule[7];
            let rec = record as usize;
            let out = &mut outputs[out_idx];
            match spec.kind {
                CompactPortKind::StraddleLoad | CompactPortKind::StraddleStore => {
                    let expected_writes = if spec.kind == CompactPortKind::StraddleStore {
                        2
                    } else {
                        0
                    };
                    if rule[2] != spec.kind as u32
                        || writes != expected_writes
                        || event[1] >= (1u64 << 25)
                        || local as usize >= spec.kind.max_local_flavours()
                    {
                        meta[2 * slot_count] |= 1;
                        continue;
                    }
                    out.keys[rec] = u64::from(cycle) | (event[1] << 32) | (u64::from(local) << 57);
                    out.words[2 * rec] = event[4];
                    out.words[2 * rec + 1] = event[5];
                }
                CompactPortKind::KeccakShort | CompactPortKind::KeccakSponge => {
                    let delta_words = spec.kind.word_stride();
                    if rule[2] != 0
                        || writes as usize != delta_words
                        || cycle >= (1u32 << 26)
                        || local >= 2
                        || event[4] as usize + delta_words > raw_deltas.len()
                    {
                        meta[2 * slot_count] |= 1;
                        continue;
                    }
                    out.headers[4 * rec] = cycle | (local << 26);
                    out.headers[4 * rec + 1] = if (rule[4] & 255) != 0 {
                        event[1] as u32
                    } else {
                        0
                    };
                    out.headers[4 * rec + 2] = if (rule[5] & 255) != 0 {
                        event[2] as u32
                    } else {
                        0
                    };
                    out.headers[4 * rec + 3] =
                        if spec.kind == CompactPortKind::KeccakShort && (rule[6] & 255) != 0 {
                            event[3] as u32
                        } else {
                            0
                        };
                    let start = event[4] as usize;
                    out.words[delta_words * rec..delta_words * (rec + 1)]
                        .copy_from_slice(&raw_deltas[start..start + delta_words]);
                }
            }
            meta[slot] = meta[slot].max(record as u32 + 1);
            meta[slot_count + slot] += 1;
        }
        Ok(HostEmitOutput {
            slots: outputs,
            meta,
            records,
            rule_indices,
        })
    }

    /// Host mirror of `cuda/device/ram/prefix.cuh::port_weight_core`.
    #[cfg(feature = "test-utils")]
    pub(crate) fn eval_prefix_weight(
        prefix: &[F128],
        slot: usize,
        port: usize,
        lane: usize,
        record: u32,
        output: bool,
        record_bits: usize,
    ) -> Result<F128, HostEmitError> {
        let fields = prefix.len();
        if slot >= fields {
            return Err(HostEmitError::Trap("prefix slot out of range"));
        }
        let family = prefix[slot].to_raw();
        let fam_lo = family as u64 as usize;
        let fam_hi = (family >> 64) as u64;
        let lanes = (fam_hi & 0xffff) as usize;
        let ports = ((fam_hi >> 16) & 0xffff) as usize;
        let bits = (fam_hi >> 32) as usize;
        if port >= ports
            || ports > 3
            || lane >= lanes
            || lanes == 0
            || !lanes.is_power_of_two()
            || bits != record_bits
            || fam_lo >= fields
            || ports * lanes > fields - fam_lo
        {
            return Err(HostEmitError::Trap("invalid prefix family header"));
        }
        let range = prefix[fam_lo + port * lanes + lane].to_raw();
        let r_lo = range as u64 as usize;
        let r_hi = (range >> 64) as u64 as usize;
        if r_lo > r_hi || r_hi > fields {
            return Err(HostEmitError::Trap("invalid prefix range"));
        }
        let mut sum = F128::zero();
        let mut at = r_lo;
        while at < r_hi {
            let term = prefix[at].to_raw();
            at += 1;
            let start = term as u64;
            let tag = (term >> 64) as u64;
            let low = (tag & 255) as usize;
            let high = ((tag >> 8) & 255) as usize;
            let post = tag >> 16;
            let span = low + high;
            let rows = 1usize << low;
            if span > record_bits
                || span > 31
                || post > 1
                || start >= (1u64 << record_bits)
                || (span != 0 && (start & ((1u64 << span) - 1)) != 0)
                || rows + high > r_hi - at
            {
                return Err(HostEmitError::Trap("invalid prefix tensor header"));
            }
            let local = u64::from(record).wrapping_sub(start);
            if (local >> span) == 0 && (!output || post != 0) {
                let mut weight = prefix[at + (local as usize & (rows - 1))];
                for bit in 0..high {
                    let digit = (local >> (low + bit)) & 1;
                    weight *= prefix[at + rows + bit] + F128::from_raw(u128::from(1 ^ digit));
                }
                sum += weight;
            }
            at += rows + high;
        }
        Ok(sum)
    }

    /// Host mirror of `cuda/device/ram/weights.cuh::{virtual_weights, port_weights}`.
    #[cfg(feature = "test-utils")]
    pub(crate) fn eval_virtual_weights(
        emitted: &HostEmitOutput,
        rules: &[[u32; 8]],
        prefix: &[F128],
        scale: F128,
    ) -> Result<Vec<F128>, HostEmitError> {
        let mut reads = Vec::new();
        for (&packed, &rule_idx) in emitted.records.iter().zip(&emitted.rule_indices) {
            let rule = rules.get(rule_idx).ok_or(HostEmitError::Invalid)?;
            let record = packed as u32;
            let slot = rule[1] as usize;
            let record_bits = rule[3] as usize;
            for p in 0..3 {
                let width = (rule[4 + p] & 255) as usize;
                for lane in 0..width {
                    let w = eval_prefix_weight(prefix, slot, p, lane, record, false, record_bits)?;
                    reads.push(scale * w);
                }
            }
        }
        Ok(reads)
    }

    #[cfg(feature = "test-utils")]
    pub(crate) fn class_tile_ranges(
        entries: &RecordEntries,
        family: Family,
    ) -> Result<Vec<Vec<Range<usize>>>, HostEmitError> {
        let kind = if family == Family::StraddleStore {
            FamilyKind::StraddleStore
        } else {
            FamilyKind::StraddleLoad
        };
        let table = entries
            .class_tiles(kind)
            .map_err(|_| HostEmitError::Invalid)?;
        let mut ranges = vec![Vec::new(); family.pairs().len()];
        for tile in table.tiles().iter().rev() {
            let (RecordType::StraddleLoad(local) | RecordType::StraddleStore(local)) =
                tile.class_id
            else {
                return Err(HostEmitError::Invalid);
            };
            let start = tile.global_start as usize;
            ranges[usize::from(local)].push(start..start + (1 << tile.log_size));
        }
        Ok(ranges)
    }

    #[cfg(feature = "test-utils")]
    pub(crate) fn cpu_word_weights(
        memory: &RamMemoryRead<F128>,
    ) -> BTreeMap<(usize, usize, usize, usize), F128> {
        // RamPre and RamPost both contribute to a read-write port's old word.
        let mut weights = BTreeMap::new();
        for &(id, weight) in &memory.words {
            *weights.entry(id).or_insert(F128::zero()) += weight;
        }
        weights
    }

    #[cfg(feature = "test-utils")]
    pub(crate) fn check_mirror_weights(
        plan: &RamPortPlan,
        rules: &[[u32; 8]],
        emitted: &HostEmitOutput,
        prefix: &[F128],
        scale: F128,
        cpu_words: &BTreeMap<(usize, usize, usize, usize), F128>,
    ) -> Result<(), HostEmitError> {
        let mirror = eval_virtual_weights(emitted, rules, prefix, scale)?;
        let mut ordinals = vec![0usize; plan.families().len()];
        let mut occ = 0usize;
        for (&packed, &rule_idx) in emitted.records.iter().zip(&emitted.rule_indices) {
            let rule = rules.get(rule_idx).ok_or(HostEmitError::Invalid)?;
            let slot = rule[1] as usize;
            let family_id = plan.families()[slot].id;
            let record = if rule[2] != 0 {
                let ord = ordinals[slot];
                ordinals[slot] += 1;
                ord
            } else {
                packed as u32 as usize
            };
            for p in 0..3 {
                for lane in 0..(rule[4 + p] & 255) as usize {
                    let expected = cpu_words
                        .get(&(family_id, record, p, lane))
                        .copied()
                        .unwrap_or_else(F128::zero);
                    if mirror[occ] != scale * expected {
                        return Err(HostEmitError::Invalid);
                    }
                    occ += 1;
                }
            }
        }
        if occ != mirror.len() {
            return Err(HostEmitError::Invalid);
        }
        Ok(())
    }

    pub(crate) fn rules_for_test(
        plan: &RamPortPlan,
        families: &PortFamilies,
    ) -> Result<Vec<[u32; 8]>, ScheduleError> {
        rules(plan, families)
    }

    // keep: (e) contiguity, fault, generation, invocation and capacity checks reject every malformed scatter
    #[test]
    #[expect(clippy::unwrap_used, reason = "fixed valid test geometries")]
    fn compact_emitter_and_meta_reject_gaps_duplicates_and_bad_cycles() {
        use binary_jolt_isa::{KeccakCall, PortCall};
        let sponge_calls = [KeccakCall::KeccakF, KeccakCall::KeccakFXor].map(PortCall::Keccak);
        let lowering = FamilyLowering::new(&sponge_calls).unwrap();
        let mut r = Vec::new();
        append_rules(&mut r, &lowering, 0, 2).unwrap();
        let spec = CompactSlotSpec {
            slot: 0,
            family_id: 513,
            kind: CompactPortKind::KeccakSponge,
            record_bits: 2,
            capacity: 3, // strictly < 2^2 to verify capacity bound != 2^m
        };
        let trace = vec![0u64; 16];
        let inc = vec![0u64; 16];
        let rd_pre = vec![0u64; 16];
        let raw_deltas: Vec<u64> = (0..100).map(|i| 0x1000 + i).collect();
        let make_ev = |cycle: u64, record: u64, delta_off: u64| {
            [
                cycle
                    | (u64::from(PortCall::Keccak(KeccakCall::KeccakF).advice_code()) << 32)
                    | (1u64 << 63),
                0,
                0,
                0,
                delta_off,
                record,
            ]
        };

        // Gap: records {0, 2} -> live_max = 3 != emitted = 2 -> rejected by validate_compact_meta.
        let gap = emit_compact(
            &[make_ev(1, 0, 0), make_ev(2, 2, 25)],
            &raw_deltas,
            &trace,
            &inc,
            &rd_pre,
            &r,
            4,
            8,
            2, // slot 1 is Bigint (non-scattered)
            &[spec],
            7,
            42,
        )
        .unwrap();
        assert_eq!(gap.meta[0], 3);
        assert_eq!(gap.meta[2], 2);
        assert!(validate_compact_meta(&gap.meta, 2, 7, 42, &[spec]).is_err());

        // Duplicate record index {0, 0} -> trapped by emitter seen table.
        assert_eq!(
            emit_compact(
                &[make_ev(1, 0, 0), make_ev(2, 0, 25)],
                &raw_deltas,
                &trace,
                &inc,
                &rd_pre,
                &r,
                4,
                8,
                2,
                &[spec],
                7,
                42,
            )
            .unwrap_err(),
            HostEmitError::Trap("duplicate (family, record)")
        );

        // Out-of-range cycle (cycle >= 2^log_t) and non-monotonic cycle -> trapped.
        assert_eq!(
            emit_compact(
                &[make_ev(16, 0, 0)],
                &raw_deltas,
                &trace,
                &inc,
                &rd_pre,
                &r,
                4,
                8,
                2,
                &[spec],
                7,
                42,
            )
            .unwrap_err(),
            HostEmitError::Trap("cycle out of range")
        );
        assert_eq!(
            emit_compact(
                &[make_ev(5, 0, 0), make_ev(5, 1, 25)],
                &raw_deltas,
                &trace,
                &inc,
                &rd_pre,
                &r,
                4,
                8,
                2,
                &[spec],
                7,
                42,
            )
            .unwrap_err(),
            HostEmitError::Trap("non-monotonic cycle")
        );

        // Record == capacity (3 < 2^2 = 4) -> latches fault and validate_compact_meta rejects.
        let over_cap = emit_compact(
            &[
                make_ev(1, 0, 0),
                make_ev(2, 1, 25),
                make_ev(3, 2, 50),
                make_ev(4, 3, 75),
            ],
            &raw_deltas,
            &trace,
            &inc,
            &rd_pre,
            &r,
            4,
            8,
            2,
            &[spec],
            7,
            42,
        )
        .unwrap();
        assert_ne!(over_cap.meta[4], 0);
        assert!(validate_compact_meta(&over_cap.meta, 2, 7, 42, &[spec]).is_err());

        // Valid live = 3 (full capacity) passes, and wrong generation / invocation / non-zero Bigint fails.
        let ok = emit_compact(
            &[make_ev(1, 0, 0), make_ev(2, 1, 25), make_ev(3, 2, 50)],
            &raw_deltas,
            &trace,
            &inc,
            &rd_pre,
            &r,
            4,
            8,
            2,
            &[spec],
            7,
            42,
        )
        .unwrap();
        assert_eq!(
            validate_compact_meta(&ok.meta, 2, 7, 42, &[spec]).unwrap(),
            vec![3]
        );
        assert_eq!(ok.records, [0, 1, 2]);
        assert_eq!(ok.rule_indices, [0, 0, 0]);
        assert!(validate_compact_meta(&ok.meta, 2, 8, 42, &[spec]).is_err());
        assert!(validate_compact_meta(&ok.meta, 2, 7, 43, &[spec]).is_err());
        assert!(validate_compact_meta(&ok.meta, 2, 7, 0, &[spec]).is_err());
        let mut tampered_bigint = ok.meta.clone();
        tampered_bigint[1] = 1;
        assert!(validate_compact_meta(&tampered_bigint, 2, 7, 42, &[spec]).is_err());
    }
}
