//! Fixed device addresses for the live regions of a proof.

use std::any::TypeId;
use std::cmp::Reverse;
use std::marker::PhantomData;
use std::mem::{align_of, size_of};
use std::ops::{Range, RangeInclusive};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use jolt_field::F128;
use thiserror::Error;

use crate::device::budget::{DEVICE_BYTES, OPEN};
use crate::device::schedule::ScheduleStorage;
use crate::device::table::DeviceCopy;
use crate::device::whir::{
    OpeningPlan, STATIC_CODEWORD, STATIC_GROUPS, STATIC_OPEN, STATIC_ROWS, STATIC_TREE,
};

/// Alignment of every planned table, enough for any vector load.
pub const ALIGN: u64 = 256;

/// F128 partials in the reduction scratch: one per block and output of the
/// largest single-kernel reduction (4,096 blocks of a three-output round).
pub(crate) const SCRATCH_PARTIALS: u64 = 3 * 4096;

/// The live transcript sponge starts after the reduction scratch.
pub(crate) const SPONGE_OFFSET: u64 = SCRATCH_PARTIALS * 16 + ALIGN;
/// Partials, block counter, and a 208-byte sponge in its own aligned region.
pub(crate) const SCRATCH_BYTES: u64 = SPONGE_OFFSET + ALIGN;

static NEXT_PLAN: AtomicU64 = AtomicU64::new(1);

/// A typed region declared before the device is allocated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TableId<T> {
    pub(crate) plan: u64,
    pub(crate) index: usize,
    element: PhantomData<fn() -> T>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum PlanError {
    #[error("a table's live span {first}..={last} is empty")]
    Lifetime { first: u32, last: u32 },
    #[error("{len} elements of {element} bytes overflow 64 bits")]
    Bytes { len: usize, element: usize },
    #[error("element alignment {alignment} exceeds device table alignment {ALIGN}")]
    Alignment { alignment: usize },
    #[error("the planned arena overflows 64 bits")]
    Overflow,
}

/// A shape reservation counted by fitting and placed by the same allocator as tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub name: &'static str,
    pub bytes: u64,
    pub first: u32,
    pub last: u32,
    pub estimated: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StaticInput {
    Fetched,
    Operands,
    Router,
    RouterWords(usize),
    ReduceFamily,
    Bytecode,
    CompactRows,
    RamInitial,
}

#[derive(Clone, Copy, Debug)]
struct Request {
    input: Option<StaticInput>,
    len: usize,
    bytes: u64,
    first: u32,
    last: u32,
    adoption: Option<TypeId>,
    variant: Option<usize>,
}

struct Packing {
    bytes: u64,
    ranges: Vec<(u64, u64)>,
}

impl Packing {
    fn first_fit(requests: &[Request], order: &[usize]) -> Option<Self> {
        let mut ranges = vec![(SCRATCH_BYTES, SCRATCH_BYTES); requests.len()];
        let common_end = order.partition_point(|&index| requests[index].variant.is_none());
        let (common, variants) = order.split_at(common_end);
        let mut placed = Vec::with_capacity(common.len());
        let mut bytes = place_requests(requests, common, &mut placed, &mut ranges)?;
        for variant in variants.chunk_by(|&a, &b| requests[a].variant == requests[b].variant) {
            bytes = bytes.max(place_requests(
                requests,
                variant,
                &mut placed.clone(),
                &mut ranges,
            )?);
        }
        Some(Self {
            bytes: align_up(bytes)?,
            ranges,
        })
    }
}

impl From<&Region> for Request {
    fn from(region: &Region) -> Self {
        Self {
            len: 0,
            bytes: region.bytes,
            first: region.first,
            last: region.last,
            adoption: None,
            variant: None,
            input: None,
        }
    }
}

impl Request {
    fn meets(self, other: Self) -> bool {
        self.first <= other.last && other.first <= self.last
    }
}

#[derive(Debug)]
pub(crate) struct PlanBuilder {
    plan: u64,
    requests: Vec<Request>,
    pub(super) whir_schedule: Option<ScheduleStorage>,
    variant: Option<usize>,
}

/// An arena table and the other slots whose placements alias it across steps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Placement {
    pub offset: u64,
    pub len: usize,
    pub shares: Vec<usize>,
    pub adoption: Option<TypeId>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WhirReadbackOracle {
    Trace,
    Auxiliary,
    Static,
}

/// The layout that [fits](crate::fits) admits and the device allocates. Two
/// plans are equal when they come from the same [`Shape`](crate::Shape) with
/// the same declarations, so equal plans accept the same [`TableId`]s.
#[derive(Debug, PartialEq, Eq)]
pub struct ArenaPlan {
    pub(crate) id: u64,
    pub(crate) tables: Vec<Placement>,
    pub(crate) whir_schedule: Option<ScheduleStorage>,
    pub(super) whir_openings: Vec<Arc<OpeningPlan>>,
    pub(super) trace_log_rows: Vec<usize>,
    bytes: u64,
    open_high_water: u64,
    upload_bytes: usize,
    whir_readback_ends: [usize; 3],
    reservations: Vec<(Region, u64)>,
    committed_rows: Option<usize>,
    pub(crate) variable_trace_rows: bool,
}

impl PlanBuilder {
    pub(crate) fn new() -> Self {
        Self {
            plan: NEXT_PLAN.fetch_add(1, Ordering::Relaxed),
            requests: Vec::new(),
            whir_schedule: None,
            variant: None,
        }
    }

    pub(super) fn set_variant(&mut self, variant: Option<usize>) {
        self.variant = variant;
    }

    pub(crate) fn table<T: DeviceCopy>(
        &mut self,
        len: usize,
        live: RangeInclusive<u32>,
    ) -> Result<TableId<T>, PlanError> {
        self.declare(len, live, None)
    }

    pub(super) fn static_input(
        &mut self,
        input: StaticInput,
        len: usize,
        live: RangeInclusive<u32>,
        stream: bool,
    ) -> Result<TableId<F128>, PlanError> {
        if !stream {
            let id = self.table(len, live)?;
            self.requests[id.index].input = Some(input);
            return Ok(id);
        }
        if let Some(index) = self
            .requests
            .iter()
            .position(|r| r.input == Some(input) && r.len == len)
        {
            return Ok(TableId {
                plan: self.plan,
                index,
                element: PhantomData,
            });
        }
        let id = self.table(len, 0..=u32::MAX)?;
        let request = &mut self.requests[id.index];
        request.variant = None;
        request.input = Some(input);
        Ok(id)
    }

    /// The tables declared so far.
    pub(crate) fn len(&self) -> usize {
        self.requests.len()
    }

    /// Withdraws every table declared after the first `len`.
    pub(crate) fn truncate(&mut self, len: usize) {
        self.requests.truncate(len);
    }

    pub(crate) fn adoption<T: DeviceCopy>(
        &mut self,
        len: usize,
        live: RangeInclusive<u32>,
    ) -> Result<(), PlanError> {
        let _ = self.declare::<T>(len, live, Some(TypeId::of::<T>()))?;
        Ok(())
    }

    fn declare<T: DeviceCopy>(
        &mut self,
        len: usize,
        live: RangeInclusive<u32>,
        adoption: Option<TypeId>,
    ) -> Result<TableId<T>, PlanError> {
        let (first, last) = live.into_inner();
        if first > last {
            return Err(PlanError::Lifetime { first, last });
        }
        let alignment = align_of::<T>();
        if alignment as u64 > ALIGN {
            return Err(PlanError::Alignment { alignment });
        }
        let element = size_of::<T>();
        let bytes = u64::try_from(len)
            .ok()
            .and_then(|len| len.checked_mul(element as u64))
            .ok_or(PlanError::Bytes { len, element })?;
        let index = self.requests.len();
        self.requests.push(Request {
            len,
            bytes,
            first,
            last,
            adoption,
            variant: self.variant,
            input: None,
        });
        Ok(TableId {
            plan: self.plan,
            index,
            element: PhantomData,
        })
    }

    /// Try three first-fit orders to reduce holes between tables of mixed widths.
    /// Place common tables before each cut's tables in every order. Keep the
    /// original start order when the preferred peaks tie.
    pub(crate) fn finish(
        &self,
        reservations: Vec<Region>,
        upload_bytes: usize,
        whir_readback_bytes: [usize; 3],
    ) -> Result<ArenaPlan, PlanError> {
        let [trace, auxiliary, statics] = whir_readback_bytes;
        let aux_end = trace.checked_add(auxiliary).ok_or(PlanError::Overflow)?;
        let total = aux_end.checked_add(statics).ok_or(PlanError::Overflow)?;
        let mut requests = self.requests.clone();
        requests.extend(reservations.iter().map(Request::from));
        // In a single proof, even a tie between packing orders can relocate
        // the router. Choose the order by the peak before adding resident WHIR.
        let stable = self.whir_schedule.is_some() && requests.iter().all(|r| r.variant.is_none());
        let late = |i: usize| {
            stable
                && (self
                    .whir_schedule
                    .is_some_and(|storage| storage.contains(i))
                    || i.checked_sub(self.requests.len()).is_some_and(|index| {
                        matches!(
                            reservations[index].name,
                            STATIC_ROWS
                                | STATIC_CODEWORD
                                | STATIC_TREE
                                | STATIC_OPEN
                                | STATIC_GROUPS
                        )
                    }))
        };
        let pack = |preserve: bool| {
            let mut order: Vec<usize> = (0..requests.len()).collect();
            let group = |i: usize| {
                let request = &requests[i];
                (
                    request.variant,
                    preserve && late(i),
                    request.input == Some(StaticInput::ReduceFamily),
                )
            };
            order.sort_unstable_by_key(|&i| (group(i), requests[i].first, i));
            let by_start = Packing::first_fit(&requests, &order);
            order.sort_unstable_by_key(|&i| (group(i), Reverse(requests[i].bytes), i));
            let by_size = Packing::first_fit(&requests, &order);
            order.sort_unstable_by_key(|&i| {
                let request = requests[i];
                (
                    group(i),
                    Reverse(request.last.saturating_sub(request.first)),
                    Reverse(request.bytes),
                    i,
                )
            });
            let by_lifetime = Packing::first_fit(&requests, &order);
            [by_start, by_size, by_lifetime]
                .into_iter()
                .flatten()
                .min_by_key(|packing| {
                    if !preserve || packing.bytes >= DEVICE_BYTES {
                        return packing.bytes;
                    }
                    let peak = packing
                        .ranges
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| !late(*i))
                        .map(|(_, &(_, end))| end)
                        .max()
                        .unwrap_or(SCRATCH_BYTES);
                    align_up(peak).unwrap_or(packing.bytes)
                })
        };
        // Capacity takes precedence when the extra banks only fit between other tables.
        let Packing { bytes, ranges } = match pack(stable) {
            Some(layout) if layout.bytes < DEVICE_BYTES || !stable => layout,
            _ => pack(false).ok_or(PlanError::Overflow)?,
        };

        // Every region read or written during `OPEN` lives in the common group
        // (`variant.is_none()`) with `last >= OPEN`.
        let open_high_water = align_up(
            requests
                .iter()
                .zip(&ranges)
                .filter(|(req, _)| req.variant.is_none() && req.bytes != 0 && req.last >= OPEN)
                .map(|(_, &(_, stop))| stop)
                .max()
                .unwrap_or(SCRATCH_BYTES),
        )
        .ok_or(PlanError::Overflow)?;
        let (table_ranges, reservation_ranges) = ranges.split_at(self.requests.len());
        let tables = self
            .requests
            .iter()
            .zip(table_ranges)
            .enumerate()
            .map(|(index, (request, &(start, stop)))| Placement {
                offset: start,
                len: request.len,
                shares: table_ranges
                    .iter()
                    .enumerate()
                    .filter(|&(other, &(other_start, other_stop))| {
                        other != index && start < other_stop && other_start < stop
                    })
                    .map(|(other, _)| other)
                    .collect(),
                adoption: request.adoption,
            })
            .collect();
        let reservations = reservations
            .into_iter()
            .zip(reservation_ranges.iter().map(|&(offset, _)| offset))
            .collect();
        Ok(ArenaPlan {
            id: self.plan,
            tables,
            whir_schedule: self.whir_schedule,
            whir_openings: Vec::new(),
            trace_log_rows: Vec::new(),
            bytes,
            open_high_water,
            upload_bytes,
            whir_readback_ends: [trace, aux_end, total],
            reservations,
            committed_rows: None,
            variable_trace_rows: false,
        })
    }

    #[cfg(test)]
    pub(super) fn assert_disjoint(&self, plan: &ArenaPlan) {
        assert!(plan.tables.len() >= self.requests.len());
        let tables = self.requests.iter().zip(&plan.tables);
        let regions = plan.reservations.iter();
        let placements = tables
            .map(|(request, table)| (*request, table.offset))
            .chain(regions.map(|(region, offset)| (Request::from(region), *offset)))
            .filter(|(request, _)| request.bytes != 0)
            .collect::<Vec<_>>();
        for (i, &(a, start)) in placements.iter().enumerate() {
            assert_eq!(start % ALIGN, 0);
            assert!(start >= SCRATCH_BYTES && start + a.bytes <= plan.bytes());
            for &(b, other) in &placements[..i] {
                let same_cut = a.variant.is_none() || b.variant.is_none() || a.variant == b.variant;
                if same_cut && a.meets(b) {
                    assert!(start + a.bytes <= other || other + b.bytes <= start);
                }
            }
        }
    }
}

fn place_requests(
    requests: &[Request],
    order: &[usize],
    placed: &mut Vec<usize>,
    ranges: &mut [(u64, u64)],
) -> Option<u64> {
    let mut bytes = SCRATCH_BYTES;
    for &index in order {
        let request = requests[index];
        if request.bytes == 0 {
            continue;
        }
        let mut at = SCRATCH_BYTES;
        // An earlier placement can overlap even if it starts after this request.
        for &other in placed.iter() {
            if !requests[other].meets(request) {
                continue;
            }
            let (start, stop) = ranges[other];
            if at.checked_add(request.bytes)? <= start {
                break;
            }
            if at < stop {
                at = align_up(stop)?;
            }
        }
        let end = at.checked_add(request.bytes)?;
        bytes = bytes.max(end);
        ranges[index] = (at, end);
        let position = placed.partition_point(|&other| ranges[other].0 < at);
        placed.insert(position, index);
    }
    Some(bytes)
}

impl ArenaPlan {
    pub(super) fn allows_smaller_trace(&self) -> bool {
        self.variable_trace_rows
    }

    /// Adds a typed handle for a reservation that stays live throughout the proof.
    pub(crate) fn expose_committed_rows(&mut self, name: &'static str) -> Result<(), PlanError> {
        let Some(&(region, offset)) = self
            .reservations
            .iter()
            .find(|(region, _)| region.name == name)
        else {
            return Err(PlanError::Overflow);
        };
        let len = usize::try_from(region.bytes / size_of::<F128>() as u64)
            .map_err(|_| PlanError::Overflow)?;
        self.tables.push(Placement {
            offset,
            len,
            shares: Vec::new(),
            adoption: None,
        });
        self.committed_rows = Some(self.tables.len() - 1);
        Ok(())
    }

    pub(crate) fn committed_rows(&self) -> Option<TableId<F128>> {
        self.committed_rows.map(|index| TableId {
            plan: self.id,
            index,
            element: PhantomData,
        })
    }
    /// Arena bytes the plan needs, including the reduction scratch.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Highest aligned byte offset in the common arena group that stays live
    /// into `OPEN` (stage 10). Bytes at or above this offset are dead after
    /// `REDUCE_CYCLES` finishes on `device.compute`.
    pub fn open_high_water(&self) -> u64 {
        self.open_high_water
    }

    /// Capacity of one checkpoint and value-tape slot, shared by host and device.
    pub fn upload_bytes(&self) -> usize {
        self.upload_bytes
    }

    pub(super) fn whir_readback_bytes(&self) -> usize {
        self.whir_readback_ends[2]
    }

    pub(super) fn whir_readback_range(&self, oracle: WhirReadbackOracle) -> Range<usize> {
        let [trace, auxiliary, total] = self.whir_readback_ends;
        match oracle {
            WhirReadbackOracle::Trace => 0..trace,
            WhirReadbackOracle::Auxiliary => trace..auxiliary,
            WhirReadbackOracle::Static => auxiliary..total,
        }
    }

    /// The named inventory and each reservation's arena offset.
    pub fn regions(&self) -> &[(Region, u64)] {
        &self.reservations
    }
}

pub(crate) fn align_up(bytes: u64) -> Option<u64> {
    bytes.checked_next_multiple_of(ALIGN)
}

#[cfg(test)]
mod tests {
    #![expect(clippy::unwrap_used, reason = "the fixture sizes fit the planner")]

    use super::{PlanBuilder, PlanError, Region, StaticInput, ALIGN, SCRATCH_BYTES};
    use jolt_field::F128;
    use proptest::prelude::*;

    // keep: (b) equal-sized family and router programs must stay resident at distinct addresses
    #[test]
    fn family_jobs_leave_router_placement_unchanged() {
        for stream in [false, true] {
            let mut builder = PlanBuilder::new();
            let router = builder
                .static_input(StaticInput::Router, 128, 4..=4, stream)
                .unwrap();
            let before = builder.finish(Vec::new(), 0, [0; 3]).unwrap();
            let jobs = builder
                .static_input(StaticInput::ReduceFamily, 128, 0..=u32::MAX, stream)
                .unwrap();
            let after = builder.finish(Vec::new(), 0, [0; 3]).unwrap();
            assert_eq!(before.tables[router.index], after.tables[router.index]);
            assert_ne!(
                after.tables[router.index].offset,
                after.tables[jobs.index].offset
            );
        }
    }

    // keep: (b) declaring equal-size intervals out of order used an extra 6 GiB
    #[test]
    fn four_six_gib_tables_use_two_slots() {
        let mut builder = PlanBuilder::new();
        let size = 6_usize << 26;
        let ids =
            [1..=2, 4..=5, 2..=3, 3..=4].map(|live| builder.table::<F128>(size, live).unwrap());
        let plan = builder.finish(Vec::new(), 0, [0; 3]).unwrap();
        assert_eq!(plan.bytes() - SCRATCH_BYTES, 12 << 30);
        assert_eq!(
            plan.tables[ids[0].index].offset,
            plan.tables[ids[3].index].offset
        );
        assert_eq!(
            plan.tables[ids[1].index].offset,
            plan.tables[ids[2].index].offset
        );
    }

    // keep: (b) cut alternatives may alias each other and preserve shared live tables.
    #[test]
    fn cut_alternatives_preserve_shared_tables() {
        let mut builder = PlanBuilder::new();
        let snapshot = builder.table::<F128>(16, 0..=u32::MAX).unwrap();
        builder.set_variant(Some(0));
        let first = builder.table::<F128>(32, 3..=7).unwrap();
        builder.set_variant(Some(1));
        let second = builder.table::<F128>(64, 3..=7).unwrap();
        builder.set_variant(None);
        let advice = builder.table::<F128>(16, 0..=u32::MAX).unwrap();
        let plan = builder.finish(Vec::new(), 0, [0; 3]).unwrap();
        let table = |index| &plan.tables[index];
        assert_eq!(table(first.index).offset, table(second.index).offset);
        assert_eq!(table(first.index).shares, vec![second.index]);
        assert_eq!(table(snapshot.index).shares, [] as [usize; 0]);
        assert_eq!(table(advice.index).shares, [] as [usize; 0]);
        assert_eq!(plan.bytes() - SCRATCH_BYTES, 96 * 16);
        builder.assert_disjoint(&plan);
    }

    // keep: (c) open_high_water excludes regions dead before OPEN and per-cut variants
    #[test]
    fn open_high_water_bounds_common_open_regions() {
        let mut builder = PlanBuilder::new();
        let _rows = builder.table::<u8>(4096, 0..=10).unwrap();
        let _reduce = builder.table::<u8>(8192, 2..=9).unwrap();
        builder.set_variant(Some(0));
        let _cut_scratch = builder.table::<u8>(16384, 2..=9).unwrap();
        builder.set_variant(None);
        let plan = builder.finish(Vec::new(), 0, [0; 3]).unwrap();
        assert_eq!(plan.open_high_water(), SCRATCH_BYTES + 4096);
        assert!(plan.bytes() >= plan.open_high_water() + 16384);
    }

    // keep: (b) a late table skipped for an early request still conflicts with a bridging reservation
    #[test]
    fn out_of_order_reservation_checks_all_placed_tables() {
        let mut builder = PlanBuilder::new();
        let early = builder
            .table::<u8>((3 * ALIGN - 1) as usize, 1..=2)
            .unwrap();
        let late = builder
            .table::<u8>((8 * ALIGN - 1) as usize, 4..=6)
            .unwrap();
        let bridge = Region {
            name: "bridge",
            bytes: 3 * ALIGN - 1,
            first: 2,
            last: 4,
            estimated: false,
        };
        let plan = builder.finish(vec![bridge], 0, [0; 3]).unwrap();
        assert_eq!(plan.bytes(), SCRATCH_BYTES + 11 * ALIGN);
        assert_eq!(plan.regions(), &[(bridge, SCRATCH_BYTES + 8 * ALIGN)]);
        assert_eq!(plan.tables[early.index].shares, [late.index]);
        assert_eq!(plan.tables[late.index].shares, [early.index]);
        builder.assert_disjoint(&plan);
    }

    proptest! {
        // keep: (c) live memory never aliases even with arbitrary widths and declaration order
        #[test]
        fn live_tables_never_share_memory(
            requests in prop::collection::vec(
                (0_usize..1 << 16, 0_u32..12, 0_u32..4, prop::option::of(0_usize..3)),
                0..24
            ),
        ) {
            let mut builder = PlanBuilder::new();
            let mut spans = Vec::new();
            for &(len, first, span, variant) in &requests {
                builder.set_variant(variant);
                let _ = builder.table::<F128>(len, first..=first + span).unwrap();
                spans.push((len as u64 * 16, first, first + span, variant));
            }
            let plan = builder.finish(Vec::new(), 0, [0; 3]).unwrap();
            for (i, a) in plan.tables.iter().enumerate() {
                prop_assert_eq!(a.offset % ALIGN, 0);
                prop_assert!(a.offset >= SCRATCH_BYTES);
                prop_assert!(a.offset + spans[i].0 <= plan.bytes());
                for (j, b) in plan.tables.iter().enumerate().skip(i + 1) {
                    let memory = a.offset < b.offset + spans[j].0 && b.offset < a.offset + spans[i].0;
                    let time = spans[i].1 <= spans[j].2 && spans[j].1 <= spans[i].2;
                    let same_cut = spans[i].3.is_none() || spans[j].3.is_none() || spans[i].3 == spans[j].3;
                    prop_assert!(!(memory && time && same_cut), "tables {} and {} collide", i, j);
                    prop_assert_eq!(memory, a.shares.contains(&j));
                }
            }
        }

        // keep: (c) equal-width intervals attain the maximum live sum
        #[test]
        fn equal_width_arena_matches_live_peak(
            spans in prop::collection::vec((0_u32..16, 0_u32..8), 0..24),
            units in 1_usize..128,
        ) {
            let mut builder = PlanBuilder::new();
            let bytes = units * ALIGN as usize;
            for &(start, span) in &spans {
                let _ = builder.table::<u8>(bytes, start..=start + span).unwrap();
            }
            let peak = (0..=23)
                .map(|step| spans.iter().filter(|&&(start, span)| start <= step && step <= start + span).count())
                .max()
                .unwrap();
            let plan = builder.finish(Vec::new(), 0, [0; 3]).unwrap();
            prop_assert_eq!(plan.bytes(), SCRATCH_BYTES + (bytes * peak) as u64);
        }

        // keep: (e) arbitrary caller geometry yields a plan or a typed error
        #[test]
        fn arbitrary_geometry_is_typed(
            requests in prop::collection::vec((any::<usize>(), any::<u32>(), any::<u32>()), 0..8),
        ) {
            let mut builder = PlanBuilder::new();
            let mut largest = 0;
            for (len, first, last) in requests {
                let bytes = len as u128 * 32;
                match builder.table::<[u64; 4]>(len, first..=last) {
                    Ok(_) => {
                        prop_assert!(first <= last);
                        prop_assert!(bytes <= u64::MAX as u128);
                        largest = largest.max(bytes);
                    }
                    Err(PlanError::Lifetime { .. }) => prop_assert!(first > last),
                    Err(PlanError::Bytes { .. }) => prop_assert!(bytes > u64::MAX as u128),
                    Err(other) => prop_assert!(false, "unexpected {other:?}"),
                }
            }
            match builder.finish(Vec::new(), 0, [0; 3]) {
                Ok(plan) => prop_assert!(plan.bytes() as u128 >= largest + SCRATCH_BYTES as u128),
                Err(PlanError::Overflow) => {},
                Err(other) => prop_assert!(false, "unexpected {other:?}"),
            }
        }
    }
}
