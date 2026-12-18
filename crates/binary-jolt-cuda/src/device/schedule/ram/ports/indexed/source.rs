//! Checked, absolute cursor ranges for fragment replay.

use super::replay::{ReplayOutputs, ReplayPlan, ReplayTargets, Replayed, RECEIPT_WORDS};
use super::{
    address, invalid, DeviceTable, HistoryIdentity, IncomingImage, ProofContext, ScheduleError,
    MAX_RULES,
};
use crate::device::ffi::{cuda_memset_async, Handle, Status, SUCCESS};
use crate::device::schedule::ram::RamTrace;
use crate::device::ExpandedTrace;
use binary_jolt_kernels::source::layout::TraceLayout;
use jolt_field::F128;
use std::mem::size_of;
use std::ops::Range;

const FRAGMENT_ROWS: u64 = 1024;

/// A slice of the absolute execution stream. Counts use the element type
/// of the source. A port record consists of three consecutive u64s.
#[derive(Clone, Copy, Debug)]
pub struct Slab<'a> {
    pub first: u64,
    pub words: Option<&'a DeviceTable<u64>>,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
struct DeviceSlab {
    data: u64,
    first: u64,
    count: u64,
}

impl DeviceSlab {
    fn end(self) -> u64 {
        self.first + self.count
    }
    fn matches(self, range: &Range<u64>) -> bool {
        self.first == range.start && self.end() == range.end
    }
}

impl Slab<'_> {
    fn bind(
        self,
        ctx: &ProofContext,
        width: usize,
        tables: &mut Vec<DeviceTable<F128>>,
    ) -> Result<DeviceSlab, ScheduleError> {
        let Some(words) = self.words else {
            return Ok(DeviceSlab {
                first: self.first,
                count: 0,
                data: 0,
            });
        };
        if !ctx.same_context(&words.ctx) || words.is_empty() || !words.len().is_multiple_of(width) {
            return Err(invalid());
        }
        let count = (words.len() / width) as u64;
        if self.first.checked_add(count).is_none() {
            return Err(invalid());
        }
        tables.push(words.ordered_fields());
        Ok(DeviceSlab {
            first: self.first,
            count,
            data: address(words),
        })
    }
}

#[derive(Clone, Debug)]
pub struct SourceRanges {
    pub rows: Range<u64>,
    pub tape: Range<u64>,
    pub ports: Range<u64>,
    pub posts: Range<u64>,
    pub x32: u64,
}

/// The split points come from the admitted length list. At most the
/// two outer fragments may be shorter than a full absolute tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fragments {
    origin: u64,
    end: u64,
    first_tile: u64,
    count: usize,
}

impl Fragments {
    pub fn new(rows: Range<u64>, log_t: u32) -> Result<Self, ScheduleError> {
        if !(1..=26).contains(&log_t) || rows.is_empty() || rows.end - rows.start > 1 << log_t {
            return Err(invalid());
        }
        let first_tile = rows.start / FRAGMENT_ROWS;
        let count = (rows.end.div_ceil(FRAGMENT_ROWS) - first_tile) as usize;
        Ok(Self {
            origin: rows.start,
            end: rows.end,
            first_tile,
            count,
        })
    }
    pub fn count(&self) -> usize {
        self.count
    }
    pub fn checkpoints(&self) -> usize {
        self.count + 1
    }
    pub fn row(&self, i: usize) -> Result<u64, ScheduleError> {
        if i > self.count {
            return Err(invalid());
        }
        Ok(if i == 0 {
            self.origin
        } else if i == self.count {
            self.end
        } else {
            (self.first_tile + i as u64) * FRAGMENT_ROWS
        })
    }
    pub fn fragment(&self, i: usize) -> Result<Range<u64>, ScheduleError> {
        if i >= self.count {
            return Err(invalid());
        }
        Ok(self.row(i)?..self.row(i + 1)?)
    }
    pub fn prefix_entries(&self, plan: &ReplayPlan) -> usize {
        self.checkpoints() * plan.counts().families
    }
}

pub struct SourceTables<'a> {
    pub tape: Slab<'a>,
    pub overflow: Slab<'a>,
    pub ports: Slab<'a>,
    pub posts: Slab<'a>,
    pub prefixes: &'a DeviceTable<u32>,
}

/// Wire counterpart of z_history::Source. The common kernel points rules at
/// the by-value recipe packet before constructing a Cursor.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Source {
    tape: DeviceSlab,
    overflow: DeviceSlab,
    ports: DeviceSlab,
    posts: DeviceSlab,
    origin: u64,
    rows: u64,
    x32: u64,
    prefixes: u64,
    rules: u64,
    fragments: u32,
    rule_count: u32,
}

/// The same index, RAM and word leases serve both seam validation and Read.
#[derive(Clone, Copy)]
pub struct ReplayTrace<'a> {
    pub(super) ram: &'a RamTrace,
    pub(super) index: &'a DeviceTable<u32>,
    pub(super) words: &'a [DeviceTable<u64>],
    expanded: Option<&'a ExpandedTrace>,
}

impl<'a> ReplayTrace<'a> {
    pub fn expanded(trace: &'a ExpandedTrace) -> Result<Self, ScheduleError> {
        Ok(Self {
            ram: trace.ram_trace().ok_or_else(invalid)?,
            index: trace.index(),
            words: trace.words(),
            expanded: Some(trace),
        })
    }

    /// Constructs a [`ReplayTrace`] directly from device-resident Stage A
    /// expansion tables without requiring host witness rows or a conflicting
    /// pre-existing `ExpandedTrace` WHIR claim.
    pub fn resident(
        ctx: &ProofContext,
        ram: &'a RamTrace,
        index: &'a DeviceTable<u32>,
        words: &'a [DeviceTable<u64>],
    ) -> Result<Self, ScheduleError> {
        let cycles = 1usize.checked_shl(ram.log_t() as u32).ok_or_else(invalid)?;
        if !ctx.same_context(&ram.table().ctx)
            || !ctx.same_context(&index.ctx)
            || index.len() != cycles
            || ram.table().len() != cycles / 2
            || words.len() != TraceLayout::TRACE_WORDS + TraceLayout::DELAYED_WORDS
            || words
                .iter()
                .any(|t| !ctx.same_context(&t.ctx) || t.len() != cycles)
        {
            return Err(invalid());
        }
        Ok(Self {
            ram,
            index,
            words,
            expanded: None,
        })
    }

    #[cfg(all(test, feature = "test-utils"))]
    pub(crate) fn fixture(
        ram: &'a RamTrace,
        index: &'a DeviceTable<u32>,
        words: &'a [DeviceTable<u64>],
    ) -> Self {
        Self {
            ram,
            index,
            words,
            expanded: None,
        }
    }
}

pub struct PatchTables<'a> {
    pub pairs: &'a DeviceTable<u64>,
    pub count: &'a DeviceTable<u64>,
}

pub struct ReplayChecks<'a> {
    pub original: &'a DeviceTable<u64>,
    pub text: &'a DeviceTable<u64>,
    pub pad_index: u64,
    pub pad_fall: u64,
    pub pos_start: u32,
    pub patches: Option<PatchTables<'a>>,
}

#[derive(Debug)]
#[repr(C)]
struct Seams {
    indices: u64,
    ram: u64,
    original: u64,
    prev_address: u64,
    prev_ft2: u64,
    text: u64,
    text_rows: u64,
    cycles: u64,
    active: u64,
    pad_index: u64,
    pad_fall: u64,
    pos_start: u32,
    reserved: u32,
}

#[derive(Debug)]
#[repr(C)]
pub struct ScatterArgs {
    source: Source,
    outputs: ReplayOutputs,
    recipes: [[u32; 8]; MAX_RULES],
    seams: Seams,
    completion: u64,
    generation: u64,
    invocation: u64,
    incoming: u64,
    incoming_words: u64,
    patch_pairs: u64,
    patch_count: u64,
    patch_capacity: u64,
}

const _: () = assert!(size_of::<Source>() == 144 && size_of::<ScatterArgs>() == 5176);

pub struct Scatter<'a> {
    source: Source,
    tables: Vec<DeviceTable<F128>>,
    owner: ReplayTargets<'a>,
    incoming: IncomingImage,
}

impl<'a> ReplayTargets<'a> {
    pub fn scatter(
        self,
        ctx: &ProofContext,
        expected: HistoryIdentity,
        ranges: &SourceRanges,
        tables: SourceTables<'_>,
        incoming: &IncomingImage,
    ) -> Result<Scatter<'a>, ScheduleError> {
        if self.identity() != expected || !incoming.fits(ctx, expected) {
            return Err(invalid());
        }
        let plan = self.plan();
        let fragments = Fragments::new(ranges.rows.clone(), expected.log_t)?;
        let rows = ranges.rows.end - ranges.rows.start;
        if rows < plan.counts().groups as u64
            || !ctx.same_context(&tables.prefixes.ctx)
            || tables.prefixes.len() != fragments.prefix_entries(plan)
        {
            return Err(invalid());
        }
        let mut leases = vec![
            tables.prefixes.ordered_fields(),
            incoming.table.ordered_fields(),
        ];
        let tape = tables.tape.bind(ctx, 1, &mut leases)?;
        let overflow = tables.overflow.bind(ctx, 1, &mut leases)?;
        let ports = tables.ports.bind(ctx, 3, &mut leases)?;
        let posts = tables.posts.bind(ctx, 1, &mut leases)?;
        if !ports.matches(&ranges.ports)
            || !posts.matches(&ranges.posts)
            || tape.first != ranges.tape.start
            || (overflow.count == 0 && tape.end() != ranges.tape.end)
            || (overflow.count != 0
                && (tape.end() != overflow.first || overflow.end() != ranges.tape.end))
        {
            return Err(invalid());
        }
        let (calls, changes) = plan.call_extents();
        let required = plan.counts().occurrences as u64;
        // Native loads and stores may each supply one further tape word.
        let tape_words = ranges.tape.end - ranges.tape.start;
        if ports.count != calls
            || posts.count != changes
            || tape_words < required
            || tape_words - required > rows - plan.counts().groups as u64
        {
            return Err(invalid());
        }
        if !ctx.same_context(&self.receipt.completion.ctx) {
            return Err(invalid());
        }
        let source = Source {
            tape,
            overflow,
            ports,
            posts,
            origin: ranges.rows.start,
            rows,
            x32: ranges.x32,
            prefixes: address(tables.prefixes),
            rules: 0,
            fragments: fragments.count() as u32,
            rule_count: plan.recipes().len() as u32,
        };
        Ok(Scatter {
            source,
            tables: leases,
            owner: self,
            incoming: incoming.clone(),
        })
    }
}

pub const REPLAY_COMPLETE: u64 = 0x5a32_444f_4e45;

/// Opaque proof of submission. Device consumers also check the final stamp
/// and the shared failure word before reading any history.
pub struct ReplayCompletion<'a, 'b> {
    scatter: Scatter<'a>,
    trace: ReplayTrace<'b>,
    ctx: &'b ProofContext,
}

impl<'a> Scatter<'a> {
    pub fn identity(&self) -> HistoryIdentity {
        self.owner.identity()
    }

    /// Run the common replay and its final collective seam and patch check
    /// on one stream. No independently supplied status can certify the result.
    pub fn enqueue<'b, 'c>(
        mut self,
        ctx: &'b ProofContext,
        trace: ReplayTrace<'b>,
        checks: ReplayChecks<'_>,
        extra: impl IntoIterator<Item = &'c DeviceTable<F128>>,
        launch: impl FnOnce(&ScatterArgs, Handle) -> Status,
    ) -> Result<ReplayCompletion<'a, 'b>, ScheduleError> {
        let id = self.identity();
        let cycles = 1usize << id.log_t;
        if trace
            .expanded
            .is_some_and(|t| !t.belongs_to_proof(id.proof))
            || trace.index.len() != cycles
            || trace.ram.log_t() != id.log_t as usize
            || trace.ram.address_bits() != id.address_bits as usize
            || trace.ram.table().len() != cycles / 2
            || trace.words.len() != TraceLayout::TRACE_WORDS + TraceLayout::DELAYED_WORDS
            || trace.words.iter().any(|t| t.len() != cycles)
            || checks.original.len() != 4 * cycles
            || checks.text.is_empty()
            || !checks.text.len().is_multiple_of(8)
            || checks.pos_start > 249
        {
            return Err(invalid());
        }
        let (patch_pairs, patch_count, patch_capacity) = if let Some(patches) = checks.patches {
            if patches.count.len() != 1
                || !patches.pairs.len().is_multiple_of(2)
                || patches.pairs.is_empty()
                || patches.pairs.len() > 12 * cycles
            {
                return Err(invalid());
            }
            self.tables.extend([
                patches.count.ordered_fields(),
                patches.pairs.ordered_fields(),
            ]);
            (
                address(patches.pairs),
                address(patches.count),
                (patches.pairs.len() / 2) as u64,
            )
        } else {
            (0, 0, 0)
        };
        self.tables.extend([
            checks.original.ordered_fields(),
            checks.text.ordered_fields(),
            trace.index.ordered_fields(),
            trace.ram.table().ordered_fields(),
        ]);
        self.tables
            .extend(trace.words.iter().map(DeviceTable::ordered_fields));
        let outputs = self.owner.scatter_tables();
        for (i, table) in self.tables.iter().enumerate() {
            if self.tables[..i]
                .iter()
                .chain(outputs)
                .any(|t| t.lease.same_claim(&table.lease))
            {
                return Err(invalid());
            }
        }
        self.tables.extend(extra.into_iter().cloned());
        let rules = self.owner.plan().recipes();
        let mut recipes = [[0; 8]; MAX_RULES];
        recipes[..rules.len()].copy_from_slice(rules);
        let receipt = &self.owner.receipt;
        let args = ScatterArgs {
            source: self.source,
            outputs: self.owner.outputs(),
            recipes,
            seams: Seams {
                indices: address(trace.index),
                ram: address(trace.ram.table()),
                original: address(checks.original),
                prev_address: address(&trace.words[TraceLayout::prev_address()]),
                prev_ft2: address(&trace.words[TraceLayout::prev_ft2()]),
                text: address(checks.text),
                text_rows: (checks.text.len() / 8) as u64,
                cycles: cycles as u64,
                active: self.source.rows,
                pad_index: checks.pad_index,
                pad_fall: checks.pad_fall,
                pos_start: checks.pos_start,
                reserved: 0,
            },
            completion: address(&receipt.completion),
            generation: id.generation,
            invocation: receipt.invocation,
            incoming: address(&self.incoming.table),
            incoming_words: self.incoming.words as u64,
            patch_pairs,
            patch_count,
            patch_capacity,
        };
        ctx.launch(
            "bjg_history_scatter",
            self.tables.iter().chain(outputs),
            |stream| {
                // SAFETY: this scatter exclusively owns the reserved receipt and
                // clears the entire allocation before its first use on this stream.
                let status = unsafe {
                    cuda_memset_async(
                        receipt.completion.device_mut(),
                        0,
                        RECEIPT_WORDS * size_of::<u64>(),
                        stream,
                    )
                };
                if status == SUCCESS {
                    launch(&args, stream)
                } else {
                    status
                }
            },
        )?;
        Ok(ReplayCompletion {
            scatter: self,
            trace,
            ctx,
        })
    }
}

impl ReplayCompletion<'_, '_> {
    pub fn finish(self) -> Result<Replayed, ScheduleError> {
        self.scatter
            .owner
            .finish(self.ctx, self.trace, &self.scatter.incoming)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // keep: (c) The cut-relative rank starts at zero even for a singleton predecessor.
    #[test]
    fn absolute_splits_keep_both_endpoints() -> Result<(), ScheduleError> {
        for origin in [0, 1, 1023, 1024, u64::MAX - 2049] {
            let end = origin + 2049;
            let plan = Fragments::new(origin..end, 12)?;
            assert_eq!(plan.row(0)?, origin);
            assert_eq!(plan.row(plan.count())?, end);
            assert_eq!(plan.checkpoints(), 4);
            for i in 0..plan.count() {
                let rows = plan.fragment(i)?;
                assert!(rows.start < rows.end && rows.end - rows.start <= 1024);
                if i > 0 {
                    assert_eq!(rows.start % 1024, 0);
                }
            }
            assert!(plan.fragment(plan.count()).is_err());
        }
        assert!(Fragments::new(0..1025, 10).is_err());
        assert!(Fragments::new(0..0, 10).is_err());
        Ok(())
    }
}
