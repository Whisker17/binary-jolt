//! Family-ranked RAM history and its Read and late projection leases.

pub mod overlay;
pub mod replay;
pub mod resident;
pub mod source;
use super::history::{HistoryIdentity, KeccakHistory, KeccakPartition};
use super::{invalid, rules, DeviceTable, Handle, ProofContext, ScheduleError, Shape, TableId};
use super::{Layout, RamTrace, Status};
#[cfg(not(feature = "cuda"))]
use crate::device::ffi::unlinked;
#[cfg(all(test, not(feature = "cuda")))]
use crate::device::ffi::ERROR_NO_DEVICE;
use crate::device::{ExpandedTrace, MEMORY_VALUE};

use binary_jolt_arith::straddle::Family;
use binary_jolt_isa::PortCall;
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_verifier::stages::memory::read::RamPortPlan;
use binary_jolt_verifier::stages::reduce::ports::PortFamilies;
use jolt_field::F128;
use replay::{Receipt, ReplayPlan};
use source::ReplayTrace;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

const MIB: usize = 1 << 20;
const FAMILIES: usize = 16;
const TILE: usize = 256;
const MAX_RULES: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
enum Kind {
    Load = 1,
    Store,
    Short,
    Sponge,
    Bigint,
}

impl Kind {
    fn from_rule(rule: &[u32; 8]) -> Result<Self, ScheduleError> {
        match rule[2] {
            1 => Ok(Self::Load),
            2 => Ok(Self::Store),
            0 => match PortCall::from_advice_code(rule[0]).ok_or_else(invalid)? {
                PortCall::Keccak(k) => Ok(match KeccakPartition::of(k) {
                    KeccakPartition::Short => Self::Short,
                    KeccakPartition::Sponge => Self::Sponge,
                }),
                PortCall::Bigint(_) => Ok(Self::Bigint),
            },
            _ => Err(invalid()),
        }
    }
}

/// Crossing keys are cycle | base<<32 | pair<<57. Payloads contain old0,
/// old1 and, for stores, the two XOR changes. X headers contain
/// cycle | flavour<<26 and three remapped bases.
#[derive(Clone, Debug)]
pub enum FamilyHistory {
    Crossing {
        family: Family,
        keys: DeviceTable<u64>,
        words: DeviceTable<u64>,
    },
    EmptyKeccak(KeccakPartition),
    Keccak(KeccakHistory),
    Bigint {
        headers: DeviceTable<u32>,
        old: DeviceTable<u64>,
        deltas: DeviceTable<u64>,
    },
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
struct Stream {
    headers: u64,
    old: u64,
    deltas: u64,
    start: u32,
    live: u32,
    kind: u32,
    stride: u16,
    delta_width: u16,
    first_rule: u32,
    rule_count: u32,
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub(super) struct Streams {
    fault: u64,
    families: [Stream; FAMILIES],
    count: u32,
    groups: u32,
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub(crate) struct RawHistory {
    pub(crate) native_old: u64,
    pub(crate) native_inc: u64,
    pub(crate) status: u64,
    pub(crate) records: u64,
    directory: u64,
    occurrences: u64,
    writers: u64,
    streams: Streams,
}

fn address<T>(table: &DeviceTable<T>) -> u64 {
    table.device().addr() as u64
}

fn aligned(count: usize, width: usize) -> Result<usize, ScheduleError> {
    count
        .checked_mul(width)
        .and_then(|n| n.checked_next_multiple_of(256))
        .ok_or_else(invalid)
}

#[derive(Clone, Copy, Debug)]
struct Extents {
    groups: usize,
    tiles: usize,
    maps: usize,
    summaries: usize,
}
impl Extents {
    fn new(log_t: u32, groups: usize) -> Result<Self, ScheduleError> {
        if !(1..=26).contains(&log_t) || groups > 1 << log_t {
            return Err(invalid());
        }
        let cycles = 1usize << log_t;
        let tiles = cycles.div_ceil(TILE);
        if aligned(groups, 1)? > 4 * MIB || aligned(tiles + 1, 4)? > 2 * MIB {
            return Err(invalid());
        }
        Ok(Self {
            groups,
            tiles,
            maps: cycles.div_ceil(64),
            summaries: tiles.div_ceil(TILE) + tiles.div_ceil(TILE * TILE),
        })
    }
}

#[derive(Debug)]
pub struct HistoryLayout {
    extent: Extents,
    ordinals: Option<TableId<u8>>,
    bases: TableId<u32>,
    summaries: TableId<u32>,
    presence: TableId<u64>,
    masks: [Option<TableId<u64>>; 2],
    initial: TableId<F128>,
    final_words: TableId<F128>,
    fault: TableId<u32>,
    rules: TableId<F128>,
    address: TableId<F128>,
    bits: usize,
    log_t: u32,
}

impl HistoryLayout {
    pub fn declare(
        shape: &mut Shape,
        bits: usize,
        groups: usize,
        crossings: [bool; 2],
        last_reader: u32,
    ) -> Result<Self, ScheduleError> {
        let log_t = shape.log_t();
        let extent = Extents::new(log_t, groups)?;
        if !(1..=25).contains(&bits) || last_reader < MEMORY_VALUE + 1 {
            return Err(invalid());
        }
        let read = MEMORY_VALUE - 1;
        let kept = 0..=last_reader;
        let [load, store] = crossings.map(|present| {
            present
                .then(|| shape.table(extent.maps, kept.clone()))
                .transpose()
        });
        Ok(Self {
            extent,
            ordinals: (extent.groups != 0)
                .then(|| shape.table(extent.groups, 0..=read))
                .transpose()?,
            bases: shape.table(extent.tiles + 1, 0..=read)?,
            summaries: shape.table(extent.summaries, 0..=0)?,
            presence: shape.table(extent.maps, 0..=0)?,
            masks: [load?, store?],
            initial: shape.table(1 << (bits - 1), kept.clone())?,
            final_words: shape.table(1 << (bits - 1), kept.clone())?,
            fault: shape.table(1 + MAX_RULES, kept.clone())?,
            rules: shape.table(2 * MAX_RULES, kept.clone())?,
            address: shape.table(32, 0..=last_reader)?,
            bits,
            log_t,
        })
    }
}

#[derive(Debug)]
struct Retained {
    identity: HistoryIdentity,
    receipt: Receipt,
    final_words: DeviceTable<F128>,
    plan: Arc<ReplayPlan>,
    leases: Vec<Option<FamilyTables>>,
    rules: DeviceTable<F128>,
    masks: [Option<DeviceTable<u64>>; 2],
}

impl Retained {
    fn matches(&self, expected: HistoryIdentity, invocation: u64) -> bool {
        self.identity == expected && self.receipt.invocation() == invocation
    }
}

/// A packed incoming image retains the logical word count selected at admission.
/// The final high half of an odd image must be zero. History checks it on device.
#[derive(Clone, Debug)]
pub struct IncomingImage {
    table: DeviceTable<F128>,
    words: usize,
}

impl IncomingImage {
    pub fn new(table: DeviceTable<F128>, words: usize) -> Result<Self, ScheduleError> {
        if words > 1 << 25 || table.len() != words.div_ceil(2) {
            return Err(invalid());
        }
        Ok(Self {
            table: table.into_read_only(),
            words,
        })
    }

    fn fits(&self, ctx: &ProofContext, id: HistoryIdentity) -> bool {
        self.words <= 1 << id.address_bits && ctx.same_context(&self.table.ctx)
    }

    fn matches(&self, other: &Self) -> bool {
        self.words == other.words && self.table.lease.same_claim(&other.table.lease)
    }
}

const TRACE_COLUMNS: usize = TraceLayout::TRACE_WORDS + TraceLayout::DELAYED_WORDS;

#[derive(Debug)]
struct ReplayColumns {
    index: DeviceTable<u32>,
    words: [DeviceTable<u64>; TRACE_COLUMNS],
}

impl ReplayColumns {
    fn capture(
        index: &DeviceTable<u32>,
        words: &[DeviceTable<u64>],
    ) -> Result<Self, ScheduleError> {
        let words: &[DeviceTable<u64>; TRACE_COLUMNS] = words.try_into().map_err(|_| invalid())?;
        if words.iter().any(|word| word.len() != index.len()) {
            return Err(invalid());
        }
        Ok(Self {
            index: index.clone().into_read_only(),
            words: words.each_ref().map(|w| w.clone().into_read_only()),
        })
    }

    fn native(&self) -> [&DeviceTable<u64>; 3] {
        [
            TraceLayout::ram_read_value(),
            TraceLayout::inc_word(),
            TraceLayout::rd_pre_value(),
        ]
        .map(|slot| &self.words[slot])
    }

    fn matches(&self, index: &DeviceTable<u32>, words: &[DeviceTable<u64>]) -> bool {
        self.index.lease.same_claim(&index.lease)
            && self.words.len() == words.len()
            && self
                .words
                .iter()
                .zip(words)
                .all(|(a, b)| a.lease.same_claim(&b.lease))
    }
}

#[derive(Debug)]
pub struct IndexedHistory {
    columns: ReplayColumns,
    claimed: AtomicBool,
    streams: Streams,
    retained: Arc<Retained>,
    incoming: IncomingImage,
    trace: DeviceTable<F128>,
    order: Arc<[DeviceTable<F128>]>,
    local: Option<DeviceTable<u8>>,
    bases: DeviceTable<u32>,
    initial: DeviceTable<F128>,
    address: DeviceTable<F128>,
}

impl IndexedHistory {
    pub(crate) fn replay_receipt(&self) -> Receipt {
        self.retained.receipt.reader()
    }

    pub fn invocation(&self) -> u64 {
        self.retained.receipt.invocation()
    }
    pub fn identity(&self) -> HistoryIdentity {
        self.retained.identity
    }
    fn uses_prefix(&self, supplied: bool) -> bool {
        self.retained
            .plan
            .recipes()
            .iter()
            .zip(self.retained.plan.population())
            .any(|(rule, population)| rule[2] == 0 && (supplied || population.live != 0))
    }

    pub fn crossing_dimensions(&self) -> [Option<(usize, usize)>; 2] {
        [Kind::Load, Kind::Store].map(|kind| {
            let plan = &self.retained.plan;
            let rule = plan.recipes().iter().find(|rule| rule[2] == kind as u32)?;
            let live = plan.rank_range(rule[1] as usize).ok()?.len();
            Some((rule[3] as usize, live))
        })
    }

    pub fn masks(&self) -> [Option<&DeviceTable<u64>>; 2] {
        self.retained.masks.each_ref().map(Option::as_ref)
    }
    pub fn matches_incoming(
        &self,
        expected: HistoryIdentity,
        invocation: u64,
        incoming: &IncomingImage,
    ) -> bool {
        self.retained.matches(expected, invocation) && self.incoming.matches(incoming)
    }
    pub fn matches_expansion(&self, invocation: u64, trace: &ExpandedTrace) -> bool {
        self.invocation() == invocation
            && trace.belongs_to_proof(self.identity().proof)
            && self.columns.matches(trace.index(), trace.words())
            && trace
                .ram_trace()
                .is_some_and(|ram| self.trace.lease.same_claim(&ram.table().lease))
    }
    pub fn failure(&self) -> &DeviceTable<u32> {
        self.retained.receipt.failure()
    }
    #[cfg(all(test, feature = "test-utils"))]
    pub(super) fn images(
        &self,
        expected: HistoryIdentity,
        invocation: u64,
    ) -> Result<(&DeviceTable<F128>, &DeviceTable<F128>), ScheduleError> {
        if !self.retained.matches(expected, invocation) {
            return Err(invalid());
        }
        Ok((&self.initial, &self.retained.final_words))
    }
}

/// Only the router that produced the weights can attest their draw lease.
/// The ordered recipes include each family's placement exponent and flavour.
#[derive(Clone, Debug)]
pub struct IndexedPrefix {
    owner: Arc<Retained>,
    bit: DeviceTable<F128>,
    fields: DeviceTable<F128>,
}

impl IndexedPrefix {
    fn matches(&self, history: &IndexedHistory, bit: &DeviceTable<F128>) -> bool {
        Arc::ptr_eq(&self.owner, &history.retained)
            && self.bit.lease.same_claim(&bit.lease)
            && self.fields.is_read_only()
            && !self.fields.is_empty()
            && bit.ctx.same_context(&self.fields.ctx)
            && !self.fields.lease.same_claim(&bit.lease)
    }
}

fn require_prefix(virtual_reads: bool, supplied: bool, bound: bool) -> Result<(), ScheduleError> {
    if supplied != virtual_reads || supplied != bound {
        return Err(ScheduleError::Unsupported {
            op_index: 0,
            op: "indexed RAM requires the matching router prefix and bit draws",
        });
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct IndexedPorts {
    pub(super) history: Arc<IndexedHistory>,
    pub(super) prefix: Option<DeviceTable<F128>>,
    pub(super) bit: DeviceTable<F128>,
    pub(super) address: DeviceTable<F128>,
}

impl IndexedPorts {
    pub fn from_router(
        history: IndexedHistory,
        expected: HistoryIdentity,
        invocation: u64,
        bit: DeviceTable<F128>,
        prefix: Option<IndexedPrefix>,
    ) -> Result<Self, ScheduleError> {
        require_prefix(
            history.uses_prefix(prefix.is_some()),
            prefix.is_some(),
            prefix.as_ref().is_some_and(|p| p.matches(&history, &bit)),
        )?;
        let fields = prefix.map(|p| p.fields);
        let _ = history
            .retained
            .plan
            .overlay(fields.as_ref().map_or(0, DeviceTable::len))?;
        if !history.retained.matches(expected, invocation)
            || bit.len() != 6
            || !history.initial.ctx.same_context(&bit.ctx)
        {
            return Err(invalid());
        }
        Ok(Self {
            address: history.address.clone(),
            history: Arc::new(history),
            bit: bit.into_read_only(),
            prefix: fields,
        })
    }
    pub fn identity(&self) -> HistoryIdentity {
        self.history.identity()
    }
    pub(super) fn rules(&self) -> DeviceTable<F128> {
        self.history.retained.rules.clone()
    }
    pub(super) fn matches_trace(&self, trace: &RamTrace) -> bool {
        trace.table().lease.same_claim(&self.history.trace.lease)
    }
    pub(super) fn claim(&self) -> bool {
        !self.history.claimed.swap(true, Ordering::AcqRel)
    }
    pub(super) fn accepts(&self, layout: &Layout) -> bool {
        let id = self.identity();
        layout.log_t == id.log_t as usize
            && layout.bits == id.address_bits as usize
            && layout.rules == self.history.retained.plan.recipes()
            && layout.counts == self.history.retained.plan.counts()
            && self
                .prefix
                .as_ref()
                .is_none_or(|p| p.len() == layout.prefix_capacity)
            && self.prefix.is_some() == self.history.uses_prefix(self.prefix.is_some())
    }
    pub(super) fn raw_inputs(&self) -> Vec<DeviceTable<F128>> {
        let mut tables = self.history.order.to_vec();
        tables.extend([self.address.clone(), self.bit.clone()]);
        tables
    }
    pub(super) fn pack(&self) -> Pack {
        Pack {
            streams: self.history.streams,
            local: self.history.local.as_ref().map_or(0, address),
            bases: address(&self.history.bases),
            bit: address(&self.bit),
        }
    }
    pub(super) fn ranks(&self) -> impl Iterator<Item = DeviceTable<F128>> + '_ {
        self.history
            .local
            .iter()
            .map(DeviceTable::ordered_fields)
            .chain([self.history.bases.ordered_fields()])
    }
    pub(super) fn projection(&self, records: Option<&DeviceTable<u64>>) -> IndexedProjection {
        IndexedProjection {
            retained: Arc::clone(&self.history.retained),
            records: records.cloned().map(DeviceTable::into_read_only),
            prefix: self.prefix.clone(),
            address: self.address.clone().into_read_only(),
            bit: self.bit.clone(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct IndexedProjection {
    retained: Arc<Retained>,
    records: Option<DeviceTable<u64>>,
    prefix: Option<DeviceTable<F128>>,
    address: DeviceTable<F128>,
    bit: DeviceTable<F128>,
}
impl IndexedProjection {
    pub(super) fn matches(&self, expected: HistoryIdentity, invocation: u64) -> bool {
        self.retained.matches(expected, invocation)
    }

    /// Use the invocation saved at replay reservation. Retries can share
    /// the full history identity. Check the returned fault at certificate drain.
    pub fn pending_image(
        &self,
        expected: HistoryIdentity,
        invocation: u64,
    ) -> Result<(&DeviceTable<F128>, &DeviceTable<u32>), ScheduleError> {
        if !self.matches(expected, invocation) {
            return Err(invalid());
        }
        Ok((&self.retained.final_words, self.retained.receipt.failure()))
    }
    pub fn invocation(&self) -> u64 {
        self.retained.receipt.invocation()
    }
    pub fn records(&self) -> Option<&DeviceTable<u64>> {
        self.records.as_ref()
    }
    pub fn prefix(&self) -> Option<&DeviceTable<F128>> {
        self.prefix.as_ref()
    }
    pub fn address(&self) -> &DeviceTable<F128> {
        &self.address
    }
    pub fn bit(&self) -> &DeviceTable<F128> {
        &self.bit
    }
    pub fn identity(&self) -> HistoryIdentity {
        self.retained.identity
    }
    pub fn recipes(&self) -> &[[u32; 8]] {
        self.retained.plan.recipes()
    }
    pub fn family(&self, slot: usize) -> Result<RetainedFamily<'_>, ScheduleError> {
        let (live, stride) = self.retained.plan.family_shape(slot)?;
        let tables = self.retained.leases.get(slot).ok_or_else(invalid)?.as_ref();
        if tables.is_some() != (live != 0) {
            return Err(invalid());
        }
        Ok(RetainedFamily {
            tables,
            live,
            stride,
        })
    }
}

/// One packed key per crossing or four u32 words per Keccak or bigint call.
#[derive(Clone, Debug)]
pub enum RetainedHeaders {
    Crossing(DeviceTable<u64>),
    Call(DeviceTable<u32>),
}

type FamilyTables = (RetainedHeaders, DeviceTable<u64>);

pub struct RetainedFamily<'a> {
    tables: Option<&'a FamilyTables>,
    live: usize,
    stride: usize,
}

impl RetainedFamily<'_> {
    pub fn headers(&self) -> Option<&RetainedHeaders> {
        self.tables.map(|(headers, _)| headers)
    }
    /// Bigint retains only deltas after Read. Other families retain old words and changes.
    pub fn data(&self) -> Option<&DeviceTable<u64>> {
        self.tables.map(|(_, data)| data)
    }
    pub fn live(&self) -> usize {
        self.live
    }
    pub fn stride(&self) -> usize {
        self.stride
    }
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub(super) struct Pack {
    pub(super) streams: Streams,
    local: u64,
    bases: u64,
    bit: u64,
}

/// Replay supplies the packed incoming image with an explicit logical length.
/// Zero extension stops at the admitted RAM extent, including a partial u128.
struct HistoryInputs<'a> {
    receipt: &'a Receipt,
    pub identity: HistoryIdentity,
    pub trace: ReplayTrace<'a>,
    pub incoming: &'a IncomingImage,
    directory: Directory,
    plan: &'a Arc<ReplayPlan>,
    order: Arc<[DeviceTable<F128>]>,
}

#[derive(Debug)]
struct Directory {
    streams: Streams,
    leases: Vec<Option<FamilyTables>>,
}

#[repr(C)]
struct Prepare {
    streams: Streams,
    incoming: u64,
    trace: u64,
    inc: u64,
    rd_pre: u64,
    old: u64,
    initial: u64,
    final_words: u64,
    presence: u64,
    masks: [u64; 2],
    bases: u64,
    local: u64,
    summaries: u64,
    cycles: u32,
    entries: u32,
    words: u32,
    tiles: u32,
    rules: u64,
    expected: [u32; MAX_RULES],
    completion: u64,
    generation: u64,
    invocation: u64,
}

const _: () = assert!(size_of::<Prepare>() == 1448);

impl HistoryLayout {
    fn prepare(
        &self,
        ctx: &ProofContext,
        inputs: HistoryInputs<'_>,
    ) -> Result<IndexedHistory, ScheduleError> {
        let identity = inputs.identity;
        identity.check()?;
        let trace = inputs.trace.ram;
        let cycles = 1usize << self.log_t;
        let entries = 1usize << self.bits;
        let e = self.extent;
        if self.log_t != identity.log_t
            || self.bits != identity.address_bits as usize
            || trace.log_t() != self.log_t as usize
            || trace.address_bits() != self.bits
            || inputs.trace.index.len() != cycles
            || !inputs.incoming.fits(ctx, identity)
        {
            return Err(invalid());
        }
        let recipes = inputs.plan.recipes();
        if inputs.plan.dimensions() != (self.log_t, self.bits) {
            return Err(invalid());
        }
        let directory = inputs.directory;
        if inputs.plan.cycle_maps() != self.masks.map(|id| id.is_some())
            || directory.streams.groups as usize != e.groups
        {
            return Err(invalid());
        }
        let columns = ReplayColumns::capture(inputs.trace.index, inputs.trace.words)?;
        let [old, inc, rd] = columns.native();
        let local = self
            .ordinals
            .map(|id| ctx.reserve(id, e.groups))
            .transpose()?;
        let bases = ctx.reserve(self.bases, e.tiles + 1)?;
        let summaries = ctx.reserve(self.summaries, e.summaries)?;
        let presence = ctx.reserve(self.presence, e.maps)?;
        let [l, s] = self
            .masks
            .map(|id| id.map(|i| ctx.reserve(i, e.maps)).transpose());
        let masks = [l?, s?];
        let initial = ctx.reserve(self.initial, entries / 2)?;
        let final_words = ctx.reserve(self.final_words, entries / 2)?;
        if recipes.len() > MAX_RULES {
            return Err(invalid());
        }
        let rules = ctx.reserve(self.rules, 2 * recipes.len())?;
        let window = ctx.reserve(self.address, self.bits)?;
        let args = Prepare {
            completion: address(inputs.receipt.completion()),
            invocation: inputs.receipt.invocation(),
            generation: identity.generation,
            expected: inputs.plan.expected(),
            rules: address(&rules),
            streams: directory.streams,
            incoming: address(&inputs.incoming.table),
            trace: address(trace.table()),
            inc: address(inc),
            rd_pre: address(rd),
            old: address(old),
            initial: address(&initial),
            final_words: address(&final_words),
            presence: address(&presence),
            masks: masks.each_ref().map(|t| t.as_ref().map_or(0, address)),
            bases: address(&bases),
            local: local.as_ref().map_or(0, address),
            summaries: address(&summaries),
            cycles: cycles as u32,
            entries: entries as u32,
            words: inputs.incoming.words as u32,
            tiles: e.tiles as u32,
        };
        let mut tables = vec![
            inc.ordered_fields(),
            rd.ordered_fields(),
            old.ordered_fields(),
            bases.ordered_fields(),
            summaries.ordered_fields(),
            presence.ordered_fields(),
        ];
        tables.extend(local.iter().map(DeviceTable::ordered_fields));
        tables.extend(masks.iter().flatten().map(DeviceTable::ordered_fields));
        let all = tables.iter().chain(inputs.order.iter()).chain([
            &inputs.incoming.table,
            trace.table(),
            &initial,
            &final_words,
            &rules,
        ]);
        ctx.launch("bjg_ram_history", all, |stream| {
            // SAFETY: the checked directory owns every live stream and the launch orders all output leases.
            unsafe {
                bjg_ram_history(
                    &raw const args,
                    recipes.as_ptr(),
                    recipes.len() as u32,
                    stream,
                )
            }
        })?;
        Ok(IndexedHistory {
            columns,
            streams: directory.streams,
            claimed: AtomicBool::new(false),
            retained: Arc::new(Retained {
                identity,
                receipt: inputs.receipt.reader(),
                final_words: final_words.into_read_only(),
                plan: Arc::clone(inputs.plan),
                leases: directory.leases,
                rules: rules.into_read_only(),
                masks: masks.map(|t| t.map(DeviceTable::into_read_only)),
            }),
            trace: trace.table().clone().into_read_only(),
            incoming: inputs.incoming.clone(),
            order: inputs.order,
            local: local.map(DeviceTable::into_read_only),
            bases: bases.into_read_only(),
            initial: initial.into_read_only(),
            address: window,
        })
    }
}

#[cfg(feature = "cuda")]
extern "C" {
    fn bjg_ram_history(
        args: *const Prepare,
        recipes: *const [u32; 8],
        count: u32,
        stream: Handle,
    ) -> Status;
}
#[cfg(not(feature = "cuda"))]
unsafe fn bjg_ram_history(_: *const Prepare, _: *const [u32; 8], _: u32, _: Handle) -> Status {
    unlinked()
}

#[cfg(all(test, feature = "test-utils"))]
impl RawHistory {
    pub(crate) fn crossing_test(
        records: u64,
        directory: u64,
        occurrences: u64,
        writers: u64,
        [headers, payload]: [u64; 2],
        groups: u32,
        fault: u64,
    ) -> Self {
        let mut streams = Streams {
            fault,
            count: 1,
            groups,
            ..Streams::default()
        };
        streams.families[0] = Stream {
            headers,
            old: payload,
            live: groups,
            kind: Kind::Store as u32,
            stride: 4,
            delta_width: 2,
            ..Stream::default()
        };
        Self {
            records,
            directory,
            occurrences,
            writers,
            streams,
            ..Self::default()
        }
    }
}

#[cfg(all(test, feature = "test-utils"))]
mod tests;

// keep: (e) An unbound table cannot authorize a virtual read even at the expected capacity.
#[cfg(test)]
#[test]
fn only_router_bound_prefixes_authorize_virtual_reads() {
    for supplied in [false, true] {
        assert!(require_prefix(true, supplied, false).is_err());
    }
    assert!(require_prefix(false, true, true).is_err());
    assert!(require_prefix(true, true, true).is_ok());
    assert!(require_prefix(false, false, false).is_ok());
}

#[cfg(all(test, feature = "test-utils"))]
mod joint_test;
#[cfg(all(test, feature = "test-utils"))]
mod mixed;
