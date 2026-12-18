//! The folded cycle rounds of `ram_read_checking`: `Σ_j eq(r_cycle, j) ra(j)
//! Val(j)` at the address point `a` the schedule drew, cycle bits low first.
//!
//! `ra(j) = eq(a, addr_j)` and `Val(j) = Init(a) + Σ_{i < j, store_i} ra(i)
//! Inc(i)`, plus `pw Inc(j)` at a store, where `pw` is `gamma` times the
//! protected-word mask at `a`. Round 0 first builds the point table and `pw`
//! from the draws, sums the initial words at `a`, then each chunk's stored
//! `ra Inc` and their prefixes. The decoding rounds rebuild `Val` inside each
//! chunk with a block scan. The outputs are `[ra, Val]` at the bound point.

use std::ffi::c_void;
use std::ops::Range;

use binary_jolt_transcript::schedule::Failure;
use jolt_field::F128;

use super::ports::{Built, Projected};
use super::{
    point_fields, point_launch, point_lo_bits, producer, state, ChunkArgs, Kind, Launch, Member,
    PairCore, PairRegions, PairSource, RamInitial, RamPlan, RamRanges, RamStep, RamTrace,
    SourceArgs, State, WordsArgs, CHUNK, CYCLE, MAX_POINT_BITS,
};
use crate::device::schedule::outer::{Slots, Table};
use crate::device::schedule::ScheduleError;
use crate::device::DeviceTable;

/// The cycle rounds of a read check over `address_bits` address and `log_t`
/// cycle variables, alone in a schedule that draws the batching coefficient
/// (draw 0) and then the address point (draws `1..=address_bits`).
pub fn cycle_member(address_bits: usize, log_t: usize) -> Member {
    Member {
        kind: Kind::Cycle,
        coefficient: 0,
        point: 1,
        address_bits,
        first: 0,
        rounds: log_t,
    }
}

/// The chunk-offset fields of `log_t` cycles, if `2^log_t` fits a `usize`.
pub fn chunk_fields(log_t: usize) -> Option<usize> {
    let cycles = 1usize.checked_shl(u32::try_from(log_t).ok()?)?;
    Some(cycles.div_ceil(CHUNK))
}

/// Bit 63 of a packed trace word: the cycle stores.
pub const STORE: u64 = 1 << 63;

/// Device storage of the folded cycle rounds.
#[derive(Clone, Copy)]
pub struct CycleTables<'a> {
    /// Bank `a`, `[ra, Val]`, with the first of [`super::bank_fields`] fields per column.
    pub a: [&'a DeviceTable<F128>; 2],
    /// Bank `b`, with the second of [`super::bank_fields`] fields per column.
    pub b: [&'a DeviceTable<F128>; 2],
    /// `r_cycle`, one field per cycle bit.
    pub r_cycle: &'a DeviceTable<F128>,
    /// The table of [`super::suffix_equality`] at `r_cycle`.
    pub eq: &'a DeviceTable<F128>,
    /// [`super::SCRATCH_FIELDS`] fields this run owns.
    pub scratch: &'a DeviceTable<F128>,
    /// The checked trace: per cycle, the word address with [`STORE`] set at
    /// a store, over the plan's address bits and cycle count.
    pub trace: &'a RamTrace,
    /// The lifted increment per cycle.
    pub inc: &'a DeviceTable<F128>,
    /// The checked initial words over the plan's address bits.
    pub initial: &'a RamInitial,
    /// The 64 bit-lift weights.
    pub lift: &'a DeviceTable<F128>,
    /// The checked protected word ranges over the plan's address bits.
    pub ranges: &'a RamRanges,
    /// The protection challenge `gamma`.
    pub gamma: &'a DeviceTable<F128>,
    /// [`super::point_fields`] fields round 0 writes the address point's table into.
    pub table: &'a DeviceTable<F128>,
    /// [`chunk_fields`] fields round 0 writes each chunk's starting value into.
    pub chunks: &'a DeviceTable<F128>,
}

/// The source regions of the cycle rounds.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CycleRegions<T> {
    pub(crate) trace: T,
    pub(crate) inc: T,
    pub(crate) initial: T,
    pub(crate) lift: T,
    pub(crate) ranges: T,
    pub(crate) gamma: T,
    pub(crate) table: T,
    pub(crate) chunks: T,
    pub(crate) address_bits: usize,
}

impl<T: Table> CycleRegions<T> {
    pub(super) fn regions(&self) -> Vec<T> {
        vec![
            self.trace,
            self.inc,
            self.initial,
            self.lift,
            self.ranges,
            self.gamma,
            self.table,
            self.chunks,
        ]
    }

    /// Whether the trace and increments cover the cycles, the range count
    /// fits a `u32`, and the point and chunk tables fit.
    pub(super) fn valid(&self, rounds: usize) -> bool {
        let fields = |table: T| table.region().fields;
        let Some((cycles, chunks)) = (u32::try_from(rounds).ok())
            .and_then(|bits| 1usize.checked_shl(bits))
            .zip(chunk_fields(rounds))
        else {
            return false;
        };
        (1..=MAX_POINT_BITS).contains(&self.address_bits)
            && fields(self.trace)
                .checked_mul(2)
                .is_some_and(|n| n >= cycles)
            && fields(self.inc) >= cycles
            && fields(self.lift) == 64
            && fields(self.gamma) >= 1
            && u32::try_from(fields(self.ranges)).is_ok()
            && fields(self.table) >= point_fields(self.address_bits)
            && fields(self.chunks) >= chunks
    }

    pub(super) fn decode(
        &self,
        step: &impl Slots<T>,
        rounds: usize,
    ) -> Result<SourceArgs, Failure> {
        Ok(SourceArgs {
            ports: Default::default(),
            words: step.input(self.trace)?,
            extra: step.input(self.inc)?,
            weights: step.input(self.table)?,
            chunks: step.input(self.chunks)?,
            entries: 1 << rounds,
            start: 0,
            end: 0,
            point_lo: point_lo_bits(self.address_bits) as u32,
            kind: CYCLE,
            point_bits: self.address_bits as u32,
            pad: 0,
        })
    }

    /// Round 0's preparation: the point table at the `point` draws and `pw`,
    /// the initial words at the point, each chunk's stored `ra Inc`, then
    /// their prefixes. The chunk launches cover the logical chunks of the
    /// cycles, whatever the chunk table's capacity.
    pub(super) fn prepare(
        &self,
        step: &impl Slots<T>,
        scratch: *const c_void,
        source: SourceArgs,
        point: Range<usize>,
    ) -> Result<Vec<Launch>, Failure> {
        let fields = self.ranges.region().fields;
        let mut point = point_launch(step, point, source.weights)?;
        point.ranges = step.input(self.ranges)?;
        point.gamma = step.input(self.gamma)?;
        point.pw = state(scratch, State::Pw);
        point.range_count = u32::try_from(fields).map_err(|_| Failure::TableShape)?;
        let words = WordsArgs {
            words: step.input(self.initial)?,
            weights: step.input(self.lift)?,
            table: source.weights,
            scratch,
            dest: state(scratch, State::Base),
            count: self.initial.region().fields as u64,
            start: 0,
            point_lo: source.point_lo,
            dense: 0,
            point_bits: source.point_bits,
            pad: 0,
        };
        let chunks = |scan: u32| ChunkArgs {
            source,
            scratch,
            chunks: source.entries.div_ceil(CHUNK as u64),
            scan,
            pad: 0,
        };
        Ok(vec![
            Launch::Point(point),
            Launch::Words(words),
            Launch::Chunks(chunks(0)),
            Launch::Chunks(chunks(1)),
        ])
    }
}

/// The folded cycle rounds of `ram_read_checking`.
pub struct FoldedCycle<'a> {
    core: PairCore<'a, &'a DeviceTable<F128>>,
    inputs: Vec<&'a DeviceTable<F128>>,
}

impl<'a> FoldedCycle<'a> {
    pub(crate) fn emit_ports(
        &self,
        step: &impl Slots<&'a DeviceTable<F128>>,
        local: RamStep,
        ports: &'a Projected,
        built: &'a Built,
        q: Option<&'a DeviceTable<F128>>,
    ) -> Result<(i32, u8), Failure> {
        let kernels = ports.kernels(
            step,
            local,
            Some((built, q)),
            self.core.plan.member().rounds,
        )?;
        self.core.emit(step, &kernels, local)
    }

    /// `windows` are [`super::suffix_windows`] of the plan's rounds. The
    /// trace, initial words and ranges must be checked over the plan's
    /// address bits, and the trace over its rounds. Every table must occupy
    /// its own device range; the banks, scratch, point and chunk tables must
    /// be writable.
    pub fn new(
        plan: &'a RamPlan,
        tables: CycleTables<'a>,
        windows: Vec<[usize; 4]>,
    ) -> Result<Self, ScheduleError> {
        let member = plan.member();
        let address_bits = member.address_bits;
        let bound = tables.trace.address_bits() == address_bits
            && tables.trace.log_t() == member.rounds
            && tables.initial.address_bits() == address_bits
            && tables.ranges.address_bits() == address_bits;
        if !bound {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        let regions = PairRegions {
            a: tables.a,
            b: tables.b,
            point: tables.r_cycle,
            eq: tables.eq,
            scratch: tables.scratch,
        };
        let source = CycleRegions {
            trace: tables.trace.table(),
            inc: tables.inc,
            initial: tables.initial.table(),
            lift: tables.lift,
            ranges: tables.ranges.table(),
            gamma: tables.gamma,
            table: tables.table,
            chunks: tables.chunks,
            address_bits,
        };
        let core = PairCore::new(plan, regions, PairSource::Cycle(source), windows)?;
        let inputs = core.regions();
        Ok(Self { core, inputs })
    }
}

producer!(FoldedCycle);
