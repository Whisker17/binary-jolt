//! Preflight the verifier-ordered streams before Stage A chooses a cut. All
//! allocations depend only on the admitted counts, never on host trace rows.

use super::super::history::KeccakPartitionExt;
use super::super::RamPortCounts;
use super::overlay::Buffer;
use super::source::ReplayTrace;
use super::{
    address, aligned, invalid, DeviceTable, Directory, Extents, Family, FamilyHistory,
    HistoryIdentity, HistoryInputs, HistoryLayout, IncomingImage, IndexedHistory, KeccakHistory,
    KeccakPartition, Kind, PortFamilies, ProofContext, RamPortPlan, ScheduleError, Shape, Stream,
    Streams, TableId, FAMILIES, MAX_RULES, MIB,
};
use super::{rules, RetainedHeaders};
use crate::device::schedule::ram::address::address_plan;
#[cfg(all(test, feature = "test-utils"))]
use crate::device::MEMORY_VALUE;
use binary_jolt_isa::PortCall;
use jolt_field::F128;
use std::mem::size_of;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

pub(super) const RECEIPT_WORDS: usize = 4;
static NEXT_INVOCATION: AtomicU64 = AtomicU64::new(1);

pub(crate) fn next_invocation() -> Result<u64, ScheduleError> {
    NEXT_INVOCATION
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
        .map_err(|_| invalid())
}

/// One reservation per scatter, even for two attempts at the same generation.
#[derive(Clone, Debug)]
pub(crate) struct Receipt {
    pub(super) invocation: u64,
    pub(super) completion: DeviceTable<u64>,
    pub(super) fault: DeviceTable<u32>,
}

impl Receipt {
    fn reserve(ctx: &ProofContext, layout: &ReplayLayout) -> Result<Self, ScheduleError> {
        let invocation = next_invocation()?;
        Ok(Self {
            invocation,
            completion: ctx.reserve(layout.completion, RECEIPT_WORDS)?,
            fault: ctx.reserve(layout.history.fault, 1 + MAX_RULES)?,
        })
    }

    pub(crate) fn reader(&self) -> Self {
        Self {
            invocation: self.invocation,
            completion: self.completion.clone().into_read_only(),
            fault: self.fault.clone().into_read_only(),
        }
    }
    pub(crate) fn invocation(&self) -> u64 {
        self.invocation
    }
    pub(crate) fn completion(&self) -> &DeviceTable<u64> {
        &self.completion
    }
    pub(crate) fn failure(&self) -> &DeviceTable<u32> {
        &self.fault
    }
}

/// Counts refer to live records before dyadic placement. Keep a zero for
/// each active flavour with no occurrences in this cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Population {
    pub family: usize,
    pub flag: usize,
    pub live: usize,
}

#[derive(Clone, Debug)]
pub struct ReplayPlan {
    log_t: u32,
    address_bits: usize,
    streams: Vec<StreamPlan>,
    rules: Vec<[u32; 8]>,
    populations: Vec<Population>,
    counts: RamPortCounts,
    crossings: [bool; 2],
}

#[derive(Clone, Debug)]
struct StreamPlan {
    kind: Kind,
    rules: Range<usize>,
    records: Range<usize>,
    stride: usize,
    delta_width: usize,
}

impl StreamPlan {
    fn new(
        rules: &[[u32; 8]],
        range: Range<usize>,
        populations: &[Population],
        counts: &mut RamPortCounts,
        limit: usize,
        writes: bool,
    ) -> Result<Self, ScheduleError> {
        let selected = rules
            .get(range.clone())
            .filter(|r| !r.is_empty())
            .ok_or_else(invalid)?;
        let kind = Kind::from_rule(&selected[0])?;
        let start = counts.groups;
        let mut widths = None;
        for (recipe, population) in selected.iter().zip(&populations[range.clone()]) {
            if Kind::from_rule(recipe)? != kind
                || recipe[1] as usize != population.family
                || recipe[3] != selected[0][3]
                || recipe[3] > 31
                || recipe[7] > u16::MAX as u32
                || recipe[7] as usize != population.flag
            {
                return Err(invalid());
            }
            counts.groups = counts
                .groups
                .checked_add(population.live)
                .filter(|&n| n <= limit && n - start <= 1usize << recipe[3])
                .ok_or_else(invalid)?;
            let mut old = 0;
            let mut delta = 0;
            for &port in &recipe[4..7] {
                let lanes = (port & 255) as usize;
                old += lanes;
                if port & 256 != 0 {
                    delta += lanes;
                }
            }
            let stride = match kind {
                Kind::Short => KeccakPartition::Short.stride(),
                Kind::Sponge => KeccakPartition::Sponge.stride(),
                Kind::Load | Kind::Store => old + delta,
                Kind::Bigint => old,
            };
            if writes != (delta != 0)
                || widths
                    .replace((stride, delta))
                    .is_some_and(|w| w != (stride, delta))
            {
                return Err(invalid());
            }
            counts.occurrences += old * population.live;
            counts.writers += delta * population.live;
            counts.writer_groups += usize::from(writes) * population.live;
        }
        let (stride, delta_width) = widths.ok_or_else(invalid)?;
        let end = counts.groups;
        // Keccak partitions and rebound Xbigint classes may admit zero live rows.
        if start == end && !matches!(kind, Kind::Short | Kind::Sponge | Kind::Bigint) {
            return Err(invalid());
        }
        Ok(Self {
            kind,
            rules: range,
            records: start..end,
            stride,
            delta_width,
        })
    }

    fn payloads(&self, slot: usize) -> impl Iterator<Item = (Buffer, usize)> {
        let n = self.records.len();
        let keys = matches!(self.kind, Kind::Load | Kind::Store);
        let words = self.kind != Kind::Bigint;
        [
            (Buffer::Keys(slot), usize::from(keys) * n),
            (Buffer::Payload(slot), usize::from(words) * n * self.stride),
        ]
        .into_iter()
        .filter(|&(_, count)| count != 0)
    }
}

impl ReplayPlan {
    pub fn new(
        log_t: u32,
        address_bits: usize,
        plan: &RamPortPlan,
        families: &PortFamilies,
        populations: &[Population],
    ) -> Result<Self, ScheduleError> {
        Self::from_rules(
            log_t,
            address_bits,
            plan,
            rules(plan, families)?,
            populations,
        )
    }

    pub(super) fn from_rules(
        log_t: u32,
        address_bits: usize,
        plan: &RamPortPlan,
        rules: Vec<[u32; 8]>,
        populations: &[Population],
    ) -> Result<Self, ScheduleError> {
        if !(1..=26).contains(&log_t)
            || !(1..=25).contains(&address_bits)
            || plan.is_empty()
            || plan.families().len() > FAMILIES
        {
            return Err(invalid());
        }
        if rules.len() > MAX_RULES || populations.len() != rules.len() {
            return Err(invalid());
        }
        let mut streams = Vec::with_capacity(plan.families().len());
        let mut crossings = [false; 2];
        let mut counts = RamPortCounts::default();
        let mut payload = 0;
        let mut first = 0;
        for (slot, family) in plan.families().iter().enumerate() {
            let end = first
                + rules[first..]
                    .iter()
                    .take_while(|r| r[1] as usize == slot)
                    .count();
            let stream = StreamPlan::new(
                &rules,
                first..end,
                populations,
                &mut counts,
                1 << log_t,
                family.writes,
            )?;
            if matches!(stream.kind, Kind::Load | Kind::Store) {
                let index = usize::from(stream.kind == Kind::Store);
                if std::mem::replace(&mut crossings[index], true) {
                    return Err(invalid());
                }
            }
            for (_, n) in stream.payloads(slot) {
                payload += aligned(n, size_of::<u64>())?;
            }
            if payload > 162 * MIB {
                return Err(invalid());
            }
            counts.writer_families += usize::from(family.writes);
            streams.push(stream);
            first = end;
        }
        counts.families = streams.len();
        counts.cycles = counts.groups;
        counts.protected = counts.writer_families != 0;
        if first != rules.len() || counts.writer_families != plan.writers().count() {
            return Err(invalid());
        }
        let _ = Extents::new(log_t, counts.groups)?;
        let _ = address_plan(1 << log_t, address_bits, counts)?;
        Ok(Self {
            log_t,
            address_bits,
            streams,
            rules,
            populations: populations.to_vec(),
            counts,
            crossings,
        })
    }

    pub fn dimensions(&self) -> (u32, usize) {
        (self.log_t, self.address_bits)
    }
    pub fn counts(&self) -> RamPortCounts {
        self.counts
    }
    pub(crate) fn call_extents(&self) -> (u64, u64) {
        let mut calls = 0;
        let mut posts = 0;
        for stream in &self.streams {
            if !matches!(stream.kind, Kind::Load | Kind::Store) {
                calls += stream.records.len();
                posts += stream.delta_width * stream.records.len();
            }
        }
        (calls as u64, posts as u64)
    }
    pub fn cycle_maps(&self) -> [bool; 2] {
        self.crossings
    }
    /// The failure latch precedes one counter per admitted flavour, including empty ones.
    #[cfg(any(feature = "cuda", feature = "test-utils"))]
    pub(crate) fn keccak_rules(
        &self,
    ) -> impl Iterator<Item = (KeccakPartition, u32, Population, u16)> + '_ {
        self.streams.iter().flat_map(move |s| {
            s.rules.clone().filter_map(move |i| {
                let part = match s.kind {
                    Kind::Short => KeccakPartition::Short,
                    Kind::Sponge => KeccakPartition::Sponge,
                    _ => return None,
                };
                Some((part, self.rules[i][3], self.populations[i], (i + 1) as u16))
            })
        })
    }

    pub fn population(&self) -> &[Population] {
        &self.populations
    }
    pub fn recipes(&self) -> &[[u32; 8]] {
        &self.rules
    }
    pub(super) fn payloads(&self) -> impl Iterator<Item = (Buffer, usize)> + '_ {
        self.streams
            .iter()
            .enumerate()
            .flat_map(|(i, s)| s.payloads(i))
    }
    pub(super) fn family_shape(&self, slot: usize) -> Result<(usize, usize), ScheduleError> {
        let stream = self.streams.get(slot).ok_or_else(invalid)?;
        let stride = if stream.kind == Kind::Bigint {
            stream.delta_width
        } else {
            stream.stride
        };
        Ok((stream.records.len(), stride))
    }

    pub fn rank_range(&self, slot: usize) -> Result<Range<usize>, ScheduleError> {
        self.streams
            .get(slot)
            .map(|s| s.records.clone())
            .ok_or_else(invalid)
    }

    pub fn call(&self, slot: usize, flag: usize) -> Result<PortCall, ScheduleError> {
        let stream = self.streams.get(slot).ok_or_else(invalid)?;
        let recipe = self.rules[stream.rules.clone()]
            .iter()
            .find(|r| r[7] as usize == flag && r[2] == 0)
            .ok_or_else(invalid)?;
        PortCall::from_advice_code(recipe[0]).ok_or_else(invalid)
    }
}

#[derive(Debug)]
enum Slots {
    EmptyKeccak(KeccakPartition),
    Crossing {
        family: Family,
        keys: TableId<u64>,
        words: TableId<u64>,
    },
    Keccak {
        partition: KeccakPartition,
        headers: TableId<u32>,
        words: TableId<u64>,
    },
    Bigint {
        headers: TableId<u32>,
        old: TableId<u64>,
        deltas: TableId<u64>,
    },
}

impl StreamPlan {
    fn declare(&self, shape: &mut Shape, last_reader: u32) -> Result<Slots, ScheduleError> {
        let retained = 0..=last_reader;
        let n = self.records.len();
        let words = n * self.stride;
        Ok(match self.kind {
            Kind::Load | Kind::Store => Slots::Crossing {
                family: if self.kind == Kind::Load {
                    Family::StraddleLoad
                } else {
                    Family::StraddleStore
                },
                keys: shape.table(n, retained.clone())?,
                words: shape.table(words, retained)?,
            },
            Kind::Short | Kind::Sponge => {
                let partition = if self.kind == Kind::Short {
                    KeccakPartition::Short
                } else {
                    KeccakPartition::Sponge
                };
                if n == 0 {
                    Slots::EmptyKeccak(partition)
                } else {
                    Slots::Keccak {
                        partition,
                        headers: shape.table(4 * n, retained.clone())?,
                        words: shape.table(words, retained)?,
                    }
                }
            }
            Kind::Bigint => Slots::Bigint {
                headers: shape.table((4 * n).max(1), retained.clone())?,
                old: shape.table(words.max(1), retained.clone())?,
                deltas: shape.table((self.delta_width * n).max(1), retained)?,
            },
        })
    }
}

#[derive(Debug)]
pub struct ReplayLayout {
    plan: Arc<ReplayPlan>,
    slots: Vec<Slots>,
    history: HistoryLayout,
    completion: TableId<u64>,
}

impl ReplayPlan {
    /// Allocate the family tables once. K and X borrow these same allocations.
    pub fn declare(
        self,
        shape: &mut Shape,
        last_reader: u32,
    ) -> Result<ReplayLayout, ScheduleError> {
        if shape.log_t() != self.log_t {
            return Err(invalid());
        }
        shape.declare_or_withdraw(|s| {
            let history = HistoryLayout::declare(
                s,
                self.address_bits,
                self.counts.groups,
                self.crossings,
                last_reader,
            )?;
            let slots = self
                .streams
                .iter()
                .map(|stream| stream.declare(s, last_reader))
                .collect::<Result<_, _>>()?;
            Ok(ReplayLayout {
                completion: s.table(RECEIPT_WORDS, 0..=last_reader)?,
                plan: Arc::new(self),
                slots,
                history,
            })
        })
    }
    pub(super) fn expected(&self) -> [u32; MAX_RULES] {
        let mut expected = [0; MAX_RULES];
        for (target, p) in expected.iter_mut().zip(&self.populations) {
            *target = p.live as u32;
        }
        expected
    }
}

/// The fragment scatter writes only live rows. The stream directory is passed
/// by value to the common replay kernel and never copied from trace rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub(super) struct ReplayOutputs {
    streams: [Stream; FAMILIES],
    count: u32,
    groups: u32,
}
const _: () = assert!(size_of::<ReplayOutputs>() == 776);

/// Before scatter, consumers may retain only an opaque ordering handle.
/// A retry can reuse every address before any data has been initialized.
///
/// ```compile_fail,E0616
/// use binary_jolt_cuda::device::schedule::ram::ports::indexed::replay::ReplayTargets;
/// fn read_previous(targets: &ReplayTargets<'_>) {
///     let _ = targets.ordering().tables[0].to_host();
/// }
/// ```
#[derive(Debug)]
pub struct ReplayTargets<'a> {
    layout: &'a ReplayLayout,
    identity: HistoryIdentity,
    directory: Directory,
    pub(super) receipt: Receipt,
    families: Vec<FamilyHistory>,
    order: ReplayOrder,
}

/// Keeps claims live across the consuming scatter call without exposing
/// uninitialized storage. A retry cannot open the preceding attempt.
#[derive(Debug, Clone)]
pub struct ReplayOrder {
    tables: Arc<[DeviceTable<F128>]>,
}

impl ReplayOrder {
    #[cfg(any(feature = "cuda", feature = "test-utils"))]
    pub(crate) fn completion<'a>(
        &self,
        replayed: &'a Replayed,
    ) -> Result<&'a DeviceTable<u64>, ScheduleError> {
        self.tables(replayed)
            .map(|_| replayed.history.retained.receipt.completion())
    }

    /// Completion, fault, then each live family's headers, payload and
    /// optional bigint deltas. These handles order launches only. Read typed data through family().
    pub fn tables(&self, replayed: &Replayed) -> Result<&[DeviceTable<F128>], ScheduleError> {
        if !Arc::ptr_eq(&self.tables, &replayed.history.order) {
            return Err(invalid());
        }
        Ok(&self.tables)
    }
}

impl Slots {
    fn reserve(
        &self,
        ctx: &ProofContext,
        identity: HistoryIdentity,
        stream: &StreamPlan,
        receipt: &Receipt,
    ) -> Result<FamilyHistory, ScheduleError> {
        let n = stream.records.len();
        let words = stream.stride * n;
        Ok(match *self {
            Self::EmptyKeccak(partition) => FamilyHistory::EmptyKeccak(partition),
            Self::Crossing {
                family,
                keys,
                words: data,
            } => FamilyHistory::Crossing {
                family,
                keys: ctx.reserve(keys, n)?.into_read_only(),
                words: ctx.reserve(data, words)?.into_read_only(),
            },
            Self::Keccak {
                partition,
                headers,
                words: data,
            } => FamilyHistory::Keccak(KeccakHistory::reserve(
                ctx, identity, partition, headers, data, n, receipt,
            )?),
            Self::Bigint {
                headers,
                old,
                deltas,
            } => FamilyHistory::Bigint {
                headers: ctx.reserve(headers, 4 * n)?.into_read_only(),
                old: ctx.reserve(old, words)?.into_read_only(),
                deltas: ctx
                    .reserve(deltas, stream.delta_width * n)?
                    .into_read_only(),
            },
        })
    }
}

impl ReplayLayout {
    pub fn plan(&self) -> &ReplayPlan {
        &self.plan
    }
    #[cfg_attr(
        any(not(test), feature = "cuda", not(feature = "test-utils")),
        expect(dead_code, reason = "consumed by Stage A failure-latch binding")
    )]
    pub(crate) fn fault_table(&self) -> TableId<u32> {
        self.history.fault
    }
    pub fn reserve(
        &self,
        ctx: &ProofContext,
        identity: HistoryIdentity,
    ) -> Result<ReplayTargets<'_>, ScheduleError> {
        identity.check()?;
        if identity.log_t != self.plan.log_t
            || identity.address_bits as usize != self.plan.address_bits
        {
            return Err(invalid());
        }
        let receipt = Receipt::reserve(ctx, self)?;
        let mut directory = Directory {
            streams: Streams {
                fault: address(receipt.failure()),
                count: self.slots.len() as u32,
                groups: self.plan.counts.groups as u32,
                ..Streams::default()
            },
            leases: Vec::with_capacity(self.slots.len()),
        };
        let mut tables = vec![
            receipt.completion.ordered_fields(),
            receipt.fault.ordered_fields(),
        ];
        let mut families = Vec::with_capacity(self.slots.len());
        for (i, (slot, stream)) in self.slots.iter().zip(&self.plan.streams).enumerate() {
            let family = slot.reserve(ctx, identity, stream, &receipt)?;
            let row = &mut directory.streams.families[i];
            *row = Stream {
                start: stream.records.start as u32,
                live: stream.records.len() as u32,
                kind: stream.kind as u32,
                stride: stream.stride as u16,
                delta_width: stream.delta_width as u16,
                first_rule: stream.rules.start as u32,
                rule_count: stream.rules.len() as u32,
                ..Stream::default()
            };
            let data = match &family {
                FamilyHistory::EmptyKeccak(_) => None,
                FamilyHistory::Crossing { keys, words, .. } => {
                    row.headers = address(keys);
                    tables.push(keys.ordered_fields());
                    Some((RetainedHeaders::Crossing(keys.clone()), words, None))
                }
                FamilyHistory::Keccak(k) => {
                    let (headers, payload) = k.tables(identity)?;
                    row.headers = address(headers);
                    tables.push(headers.ordered_fields());
                    Some((RetainedHeaders::Call(headers.clone()), payload, None))
                }
                FamilyHistory::Bigint {
                    headers,
                    old,
                    deltas,
                } => {
                    if headers.is_empty() {
                        None
                    } else {
                        row.headers = address(headers);
                        tables.push(headers.ordered_fields());
                        Some((RetainedHeaders::Call(headers.clone()), old, Some(deltas)))
                    }
                }
            };
            if data.is_some() != (row.live != 0) {
                return Err(invalid());
            }
            directory.leases.push(data.map(|(headers, old, delta)| {
                row.old = address(old);
                tables.push(old.ordered_fields());
                if let Some(delta) = delta {
                    row.deltas = address(delta);
                    tables.push(delta.ordered_fields());
                }
                (headers, delta.unwrap_or(old).clone())
            }));
            families.push(family);
        }
        for (i, table) in tables.iter().enumerate() {
            if !ctx.same_context(&table.ctx)
                || tables[..i]
                    .iter()
                    .any(|other| address(other) == address(table))
            {
                return Err(invalid());
            }
        }
        Ok(ReplayTargets {
            layout: self,
            identity,
            directory,
            receipt,
            families,
            order: ReplayOrder {
                tables: tables.into(),
            },
        })
    }
}

impl ReplayTargets<'_> {
    pub fn plan(&self) -> &ReplayPlan {
        self.layout.plan()
    }
    pub fn identity(&self) -> HistoryIdentity {
        self.identity
    }
    /// Writable handle to this reservation's shared failure latch (word 0 of
    /// `receipt.fault`) so Stage A kernels and the replay receipt share one claim.
    pub(crate) fn failure_latch(&self) -> DeviceTable<u32> {
        self.receipt.fault.clone()
    }
    /// Save this before scatter to match later consumers to this reservation.
    pub fn invocation(&self) -> u64 {
        self.receipt.invocation()
    }
    pub(super) fn outputs(&self) -> ReplayOutputs {
        let streams = &self.directory.streams;
        ReplayOutputs {
            streams: streams.families,
            count: streams.count,
            groups: streams.groups,
        }
    }
    pub fn ordering(&self) -> ReplayOrder {
        self.order.clone()
    }

    pub(super) fn scatter_tables(&self) -> &[DeviceTable<F128>] {
        &self.order.tables
    }

    /// Order the history jobs after the last scatter and seam check on
    /// the proof stream. Keep the original typed family views for K and X.
    pub(super) fn finish(
        self,
        ctx: &ProofContext,
        trace: ReplayTrace<'_>,
        incoming: &IncomingImage,
    ) -> Result<Replayed, ScheduleError> {
        for (family, slot) in self.families.iter().zip(&self.directory.streams.families) {
            if let FamilyHistory::Keccak(k) = family {
                k.check(&self.receipt, slot.headers, slot.old)?;
            }
        }
        let history = self.layout.history.prepare(
            ctx,
            HistoryInputs {
                receipt: &self.receipt,
                identity: self.identity,
                trace,
                incoming,
                directory: self.directory,
                plan: &self.layout.plan,
                order: self.order.tables,
            },
        )?;
        Ok(Replayed {
            history,
            families: self.families,
        })
    }
}

#[derive(Debug)]
pub struct Replayed {
    history: IndexedHistory,
    families: Vec<FamilyHistory>,
}

impl Replayed {
    pub fn history(&self) -> &IndexedHistory {
        &self.history
    }
    pub fn family(&self, slot: usize) -> Result<&FamilyHistory, ScheduleError> {
        self.families.get(slot).ok_or_else(invalid)
    }
    pub fn families(&self) -> &[FamilyHistory] {
        &self.families
    }
    /// Empty partitions retain their recipes and counters in history but
    /// have no tables to attach to the Keccak consumer.
    pub fn keccak(&self, partition: KeccakPartition) -> Option<&KeccakHistory> {
        self.families.iter().find_map(|family| match family {
            FamilyHistory::Keccak(k) if k.partition() == partition => Some(k),
            _ => None,
        })
    }
    pub fn into_history(self) -> IndexedHistory {
        self.history
    }
}

#[cfg(all(test, feature = "test-utils"))]
#[expect(
    clippy::unwrap_used,
    reason = "test trace creates an authentic proof scope"
)]
pub(super) fn fixture_identity() -> HistoryIdentity {
    use binary_jolt_prover::plane::WitnessTraceRef;
    use binary_jolt_prover::state::BinaryProofState;
    use binary_jolt_prover::test_programs::{program_fixture, Program};
    use binary_jolt_verifier::HashSuite;

    let (_, _, witness) = program_fixture(Program::CountingLoop, 6);
    let proof = match witness.trace() {
        WitnessTraceRef::Narrow(t) => BinaryProofState::for_witness(t).unwrap().proof_scope(),
        WitnessTraceRef::Wide(t) => BinaryProofState::for_witness(t).unwrap().proof_scope(),
    };
    HistoryIdentity {
        proof,
        cut: 1,
        generation: 1,
        statement: [1; 32],
        program: [2; 32],
        descriptor: [3; 32],
        suite: HashSuite::Sha3_256,
        incoming: [4; 32],
        lowest_address: 0,
        address_bits: 8,
        log_t: 9,
    }
}

#[cfg(all(test, feature = "test-utils"))]
use std::error::Error;

#[cfg(all(test, feature = "test-utils"))]
pub(super) fn check_cached_projection() -> Result<(), Box<dyn Error>> {
    use super::super::{Binding, Pending, PortBinding, PROGRESS_WORDS};
    use super::{
        mixed::{checked_plans, port_layout, Scenario},
        IndexedProjection, Retained,
    };
    use binary_jolt_isa::BigintFlavour;
    let bigint = BigintFlavour::from_index(0).ok_or_else(invalid)?;
    let (plan, recipe) = checked_plans(8, Scenario::Mixed, Some(bigint))?;
    let mut shape = Shape::new(9, 1, Vec::new());
    let layout = port_layout(&mut shape, &plan, &recipe, 0)?;
    let a = recipe.clone().declare(&mut shape, MEMORY_VALUE + 1)?;
    let b = recipe.declare(&mut shape, MEMORY_VALUE + 1)?;
    let image = shape.table(128, 0..=MEMORY_VALUE + 1)?;
    #[cfg(not(feature = "cuda"))]
    let ctx = ProofContext::unsubmitted(&shape)?;
    #[cfg(feature = "cuda")]
    let ctx = {
        use crate::device::Device;
        Device::new(0, &shape)?.begin()?
    };
    let id = fixture_identity();
    let first = a.reserve(&ctx, id)?;
    let retry = b.reserve(&ctx, id)?;
    let fields = ctx.reserve(image, 128)?.into_read_only();
    let projection = IndexedProjection {
        retained: Arc::new(Retained {
            identity: id,
            receipt: first.receipt.reader(),
            final_words: fields.clone(),
            plan: Arc::clone(&a.plan),
            leases: first.directory.leases.clone(),
            rules: fields.clone(),
            masks: [None, None],
        }),
        records: Some(
            ctx.reserve(layout.records.ok_or_else(invalid)?, layout.counts.groups)?
                .into_read_only(),
        ),
        prefix: None,
        address: fields.clone(),
        bit: fields,
    };
    let binding = PortBinding(&layout);
    let pending = Pending {
        projection,
        progress: ctx.reserve(layout.progress, PROGRESS_WORDS)?,
        terminal: [7, 11],
    };
    *layout.state.lock().map_err(|_| invalid())? =
        Some((id.proof, Binding::Resident(Some(pending))));
    let token = first.invocation();
    let cached = binding.pending(id, token)?.projection;
    for (slot, stride) in [16, 67, BigintFlavour::WORDS, 2, 4].into_iter().enumerate() {
        let family = cached.family(slot)?;
        assert_eq!(family.stride(), stride);
        assert_eq!(family.data().ok_or_else(invalid)?.len(), stride);
        match family.headers().ok_or_else(invalid)? {
            RetainedHeaders::Crossing(t) => assert!(slot >= 3 && t.len() == 1),
            RetainedHeaders::Call(t) => assert!(slot < 3 && t.len() == 4),
        }
    }
    // keep: (b) The late bigint consumer reads changes, never the pre-call operands.
    let FamilyHistory::Bigint { old, deltas, .. } = &first.families[2] else {
        return Err(invalid().into());
    };
    let data = cached.family(2)?;
    let payload = data.data().ok_or_else(invalid)?;
    assert!(!payload.lease.same_claim(&old.lease));
    assert!(payload.lease.same_claim(&deltas.lease));
    #[cfg(feature = "cuda")]
    {
        use crate::device::ffi::cuda_memset_async;
        for (table, byte) in [(old, 0x31), (deltas, 0xa7)] {
            ctx.launch("cudaMemsetAsync", first.scatter_tables().iter(), |stream| {
                // SAFETY: the fixture owns the unsubmitted scatter outputs and orders both writes.
                unsafe {
                    cuda_memset_async(
                        table.device_mut(),
                        byte,
                        table.len() * size_of::<u64>(),
                        stream,
                    )
                }
            })?;
        }
        assert_eq!(
            old.to_host()?,
            vec![u64::from_ne_bytes([0x31; 8]); old.len()]
        );
        assert_eq!(
            payload.to_host()?,
            [u64::from_ne_bytes([0xa7; 8]); BigintFlavour::WORDS]
        );
    }
    let (_, fault) = cached.pending_image(id, token)?;
    assert!(fault.lease.same_claim(&first.receipt.failure().lease));
    assert!(!fault.lease.same_claim(&retry.receipt.failure().lease));
    let other = HistoryIdentity {
        cut: id.cut + 1,
        ..id
    };
    for (key, attempt) in [(id, retry.invocation()), (other, token)] {
        assert!(binding.indexed_projection(key, attempt).is_err());
        assert!(cached.pending_image(key, attempt).is_err());
    }
    Ok(())
}

#[cfg(all(test, feature = "test-utils", not(feature = "cuda")))]
mod tests;
