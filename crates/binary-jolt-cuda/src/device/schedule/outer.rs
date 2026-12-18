//! The folded `spartan.outer` producer over `cuda/outer/outer.cu`, with its row
//! rounds and the first [`DECODED_CYCLES`] cycle rounds in [`rows`]. The lane-only
//! schedule reads its challenges on the device. With hosted members, the same
//! kernels use each challenge from the joint recorder.
//!
//! No round writes a full-length bank. The decoded cycle rounds read the lane
//! words at the full row point, and round 1 writes bank `a` at half the cycles;
//! the fused rounds then alternate `b`, `a`, … at a quarter and less. At
//! `log T = 26` the banks take 2.25 GiB rather than six full columns' 6 GiB.

use std::ffi::c_void;
use std::ptr;

mod hosted;
pub(crate) use hosted::{NativeRounds, ProductRounds};
mod rows;
pub use rows::{
    row_fields, FoldedOuterRows, RowPatches, RowTables, PATCH_BLOCKS, ROW_BLOCKS, ROW_PATCH_FIELDS,
};
pub(crate) use rows::{DecodeArgs, RowArgs};
use rows::{RowCore, RowRegions};

use binary_jolt_transcript::schedule::{
    replay_stream, Failure, FieldSource, Mismatch, Op, Output as WireOutput, ReducedClaim,
    RoundForm, Run, Schedule, Values,
};
use binary_jolt_transcript::LaneKeccak;
use binary_jolt_verifier::stages::spartan::lane::LANE_ROW_VARIABLES;
use jolt_field::{One, Zero, F128};
use jolt_transcript::ProverState;

use super::{Producer, ProducerStep, ScheduleError};
use crate::device::ffi::{
    bjg_outer_decode, bjg_outer_round, bjg_outer_round_message, bjg_outer_rows, bjg_outer_terminal,
    Handle, Status, SUCCESS,
};
use crate::device::DeviceTable;

const DEGREE: usize = 3;
const OUTPUTS: usize = 3;
const THREADS: u64 = 256;
/// Block partials the round kernel may write, as in `cuda/outer/outer.cu`.
pub const MAX_BLOCKS: usize = 4096;
/// Scratch fields: block partials and the running scalar.
pub const SCRATCH_FIELDS: usize = 3 * MAX_BLOCKS + 1;
/// Cycle rounds that decode the lanes from the row inputs rather than read a bank.
pub const DECODED_CYCLES: usize = 2;

/// Fields per column of banks `a` and `b` at `log_t`. The last decoded round
/// writes `a` at half the cycles (all of them when `log_t` is 1), and the first
/// fused round writes `b` at a quarter. The terminal reads two fields of either.
pub fn bank_fields(log_t: usize) -> Option<[usize; 2]> {
    let cycles = 1usize.checked_shl(u32::try_from(log_t).ok()?)?;
    Some([(cycles / 2).max(2), (cycles / 4).max(2)])
}

#[derive(Clone, Copy)]
struct CyclePrefix(usize);

impl CyclePrefix {
    fn new(plan: &OuterPlan, cycles: usize) -> Result<Self, ScheduleError> {
        let logical = plan.cycle_count()?;
        (cycles.is_power_of_two() && (logical.min(4)..=logical).contains(&cycles))
            .then_some(Self(cycles))
            .ok_or(ScheduleError::at(0, Failure::TableShape))
    }

    fn log_t(self) -> usize {
        self.0.ilog2() as usize
    }

    /// Keep both endpoints of the last live pair after the prefix folds to one.
    fn pairs(self, cycle: usize) -> u64 {
        ((self.0 as u64) >> (cycle + 1)).max(1)
    }
}

/// Whether cycle round `cycle` writes bank `a`: the decoded rounds do (round 0
/// only when it is the last), and the fused rounds from round 2 write `b`, `a`, …
fn writes_a(cycle: usize) -> bool {
    cycle < DECODED_CYCLES || cycle % 2 == 1
}

/// `OuterRoundArgs` in `cuda/outer/outer.cu`.
#[repr(C)]
pub(crate) struct RoundArgs {
    a: [*const c_void; 3],
    b: [*const c_void; 3],
    eq: *const c_void,
    partials: *const c_void,
    eq_len: u64,
    lo_offset: u64,
    hi_offset: u64,
    hi_len: u64,
    pairs: u64,
    challenge_lo: u64,
    challenge_hi: u64,
    lo_bits: u32,
    blocks: u32,
    at_one: u32,
    fused: u32,
    challenge: *const c_void,
}

/// `OuterTerminalArgs` in `cuda/outer/outer.cu`.
#[repr(C)]
pub(crate) struct TerminalArgs {
    tables: [*const c_void; 3],
    reply: *const c_void,
    challenge_lo: u64,
    challenge_hi: u64,
    challenge: *const c_void,
    lanes: u64,
}

/// `OuterMessageArgs` in `cuda/outer/outer.cu`.
#[repr(C)]
pub(crate) struct MessageArgs {
    partials: *const c_void,
    coefficient: *const c_void,
    tau: *const c_void,
    scalar: *const c_void,
    out: *const c_void,
    bound: [*const c_void; 8],
    first_bound: u32,
    bound_count: u32,
    coordinate: u32,
    reset: u32,
    blocks: u64,
}

const _: () = assert!(size_of::<RoundArgs>() == 16 * 8 + 4 * 4);
const _: () = assert!(size_of::<TerminalArgs>() == 8 * 8);
const _: () = assert!(size_of::<MessageArgs>() == 14 * 8 + 4 * 4);

/// What the folded producer does at one scheduled op.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OuterStep {
    /// Row round `round`, enqueued by the row producer.
    Row { round: usize },
    /// Cycle round `cycle`, which first binds the previous variable with draw `bind`.
    Cycle { cycle: usize, bind: usize },
    /// Outputs `first..first + len` of `[az, bz, cz]` at slots from `slot`, bound with draw `bind`.
    Terminal {
        first: usize,
        len: usize,
        slot: u32,
        bind: usize,
    },
}

/// The value-independent map from `spartan.outer` schedule ops to folded steps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OuterPlan {
    log_t: usize,
    steps: Vec<(usize, OuterStep)>,
    /// The schedule op behind each step, in step order.
    ops: Vec<Op>,
}

impl OuterPlan {
    fn cycle_count(&self) -> Result<usize, ScheduleError> {
        u32::try_from(self.log_t)
            .ok()
            .and_then(|shift| 1usize.checked_shl(shift))
            .ok_or(ScheduleError::at(0, Failure::TableShape))
    }

    /// Checks that `schedule` is the outer batch at `log_t`: draw 0 is the batching
    /// coefficient, round `k` of degree 3 follows draw `k`, rows come first, and
    /// the computed absorbs carry exactly the three output claims after the last
    /// round's draw.
    pub fn new(schedule: &Schedule, log_t: usize) -> Result<Self, ScheduleError> {
        let (mut draws, mut rounds, mut outputs) = (0, 0, 0);
        let (mut steps, mut ops) = (Vec::new(), Vec::new());
        for (index, op) in schedule.ops().iter().copied().enumerate() {
            let shape = |ok: bool| {
                ok.then_some(())
                    .ok_or(ScheduleError::at(index, Failure::TableShape))
            };
            match op {
                Op::Squeeze { into } => draws += into.len as usize,
                Op::AbsorbRound { round, form, .. } => {
                    shape(
                        matches!(form, RoundForm::Plain { degree: DEGREE })
                            && round as usize == rounds
                            && draws == rounds + 1,
                    )?;
                    let step = match rounds.checked_sub(LANE_ROW_VARIABLES) {
                        None => OuterStep::Row { round: rounds },
                        Some(cycle) => OuterStep::Cycle {
                            cycle,
                            bind: draws - 1,
                        },
                    };
                    steps.push((index, step));
                    ops.push(op);
                    rounds += 1;
                }
                Op::Absorb {
                    values,
                    source: FieldSource::Computed,
                    ..
                } if values.len != 0 => {
                    let len = values.len as usize;
                    shape(
                        rounds == LANE_ROW_VARIABLES + log_t
                            && draws == rounds + 1
                            && outputs + len <= OUTPUTS,
                    )?;
                    let (first, slot, bind) = (outputs, values.start, draws - 1);
                    steps.push((
                        index,
                        OuterStep::Terminal {
                            first,
                            len,
                            slot,
                            bind,
                        },
                    ));
                    ops.push(op);
                    outputs += len;
                }
                _ => {}
            }
        }
        let end = schedule.ops().len();
        let complete = log_t != 0 && rounds == LANE_ROW_VARIABLES + log_t && outputs == OUTPUTS;
        complete
            .then_some(Self { log_t, steps, ops })
            .ok_or(ScheduleError::at(end, Failure::TableShape))
    }

    /// The folded step at schedule op `index`, provided the lowered schedule
    /// holds the same op there. The executor sizes a computed destination from
    /// that op's field count, so the check bounds every terminal write.
    pub fn step_for(&self, index: usize, op: Op) -> Result<OuterStep, Failure> {
        let at = self
            .steps
            .binary_search_by_key(&index, |(op, _)| *op)
            .map_err(|_| Failure::Sink)?;
        match (self.steps.get(at), self.ops.get(at)) {
            (Some(&(_, step)), Some(&planned)) if planned == op => Ok(step),
            _ => Err(Failure::TableShape),
        }
    }

    /// Each scheduled op with its folded step, in op order.
    pub fn steps(&self) -> &[(usize, OuterStep)] {
        &self.steps
    }

    /// Low and high suffix-equality halves of each cycle round, concatenated:
    /// cycle round `j` weights pair `i` by `eq(tau[7 + j..], i)`. Returns the
    /// table and each round's `(lo_offset, lo_bits, hi_offset, hi_bits)`, which
    /// are [`Self::cycle_windows`].
    pub fn cycle_equality(&self, tau: &[F128]) -> Option<(Vec<F128>, Vec<[usize; 4]>)> {
        let cycles = tau.get(LANE_ROW_VARIABLES..)?;
        (cycles.len() == self.log_t).then_some(())?;
        let windows = self.cycle_windows();
        let capacity = windows
            .last()
            .map_or(0, |[_, _, hi, hi_bits]| hi + (1usize << hi_bits));
        let mut table = Vec::with_capacity(capacity);
        for cycle in 0..self.log_t {
            let suffix = &cycles[cycle + 1..];
            let (lo, hi) = suffix.split_at(suffix.len() / 2);
            extend_equality(&mut table, lo);
            extend_equality(&mut table, hi);
        }
        Some((table, windows))
    }

    /// The value-independent windows of [`Self::cycle_equality`].
    pub fn cycle_windows(&self) -> Vec<[usize; 4]> {
        let mut offset = 0;
        (0..self.log_t)
            .map(|cycle| {
                let bits = self.log_t - cycle - 1;
                let (lo_bits, hi_bits) = (bits / 2, bits - bits / 2);
                let window = [offset, lo_bits, offset + (1 << lo_bits), hi_bits];
                offset += (1 << lo_bits) + (1 << hi_bits);
                window
            })
            .collect()
    }
}

/// Appends `eq(point, x)` for every `x` into `out`, using one multiplication
/// per entry in characteristic 2 (`v * (1 + c) = v + v * c`).
pub(super) fn extend_equality(out: &mut Vec<F128>, point: &[F128]) {
    let start = out.len();
    let len = 1usize << point.len();
    out.resize(start + len, F128::zero());
    out[start] = F128::one();
    for (k, &coordinate) in point.iter().enumerate() {
        let half = 1usize << k;
        for i in 0..half {
            let value = out[start + i];
            let high = value * coordinate;
            out[start + i] = value + high;
            out[start + half + i] = high;
        }
    }
}

/// `eq(point, x)` for every `x`, coordinate `k` paired with bit `k` of `x`.
pub fn equality(point: &[F128]) -> Vec<F128> {
    let mut table = Vec::with_capacity(1usize << point.len());
    extend_equality(&mut table, point);
    table
}

/// Matches `MOMENT_TILE` (256 items/warp, 8 warps/block = 2048 items/block)
/// in `cuda/outer/equality.cuh` so medium rounds do not launch empty CTAs.
pub(super) fn launch_blocks(work: u64, lo_bits: usize, max_blocks: usize) -> u32 {
    const MOMENT_TILE: u64 = 256;
    const TILED_BLOCK_WORK: u64 = (THREADS / 32) * MOMENT_TILE;
    let per_block = if lo_bits >= 8 && work >= MOMENT_TILE {
        TILED_BLOCK_WORK
    } else {
        THREADS
    };
    work.div_ceil(per_block).min(max_blocks as u64) as u32
}

/// Device storage of a folded outer run. The runs write the banks and the
/// scratch, so those must not be read-only ([`DeviceTable::is_read_only`]).
#[derive(Clone, Copy)]
pub struct OuterTables<'a> {
    /// Bank `a`: the three columns that the last decoded cycle round writes,
    /// then the odd fused rounds' target. Each column has the first of
    /// [`bank_fields`] fields.
    pub a: [&'a DeviceTable<F128>; 3],
    /// Bank `b`: the even fused rounds' target, with the second of
    /// [`bank_fields`] fields per column.
    pub b: [&'a DeviceTable<F128>; 3],
    /// `tau`, row coordinates first.
    pub tau: &'a DeviceTable<F128>,
    /// The table of [`OuterPlan::cycle_equality`].
    pub eq: &'a DeviceTable<F128>,
    /// [`SCRATCH_FIELDS`] fields this run owns.
    pub scratch: &'a DeviceTable<F128>,
}

impl<'a> OuterTables<'a> {
    fn handles(self) -> OuterRegions<&'a DeviceTable<F128>> {
        OuterRegions {
            a: self.a,
            b: self.b,
            tau: self.tau,
            eq: self.eq,
            scratch: self.scratch,
        }
    }
}

/// A device range: its address, its length in fields and whether it may only be
/// read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Region {
    pub(crate) address: usize,
    pub(crate) fields: usize,
    pub(crate) read_only: bool,
}

/// Checks the byte ranges of tables that must be disjoint, including read-only inputs.
pub(super) fn disjoint(regions: impl IntoIterator<Item = Region>) -> bool {
    compatible(regions.into_iter().map(|region| Region {
        read_only: false,
        ..region
    }))
}

pub(super) fn compatible(regions: impl Iterator<Item = Region>) -> bool {
    let ranges: Option<Vec<_>> = regions
        .filter(|region| region.fields != 0)
        .map(|region| {
            let bytes = region.fields.checked_mul(size_of::<F128>())?;
            Some((
                region.address,
                region.address.checked_add(bytes)?,
                region.read_only,
            ))
        })
        .collect();
    let Some(mut ranges) = ranges else {
        return false;
    };
    ranges.sort_unstable();
    // A short nested reader must not hide a longer reader from a later writer.
    let (mut all, mut writable) = (0, 0);
    for (start, end, read_only) in ranges {
        if start < if read_only { writable } else { all } {
            return false;
        }
        all = all.max(end);
        if !read_only {
            writable = writable.max(end);
        }
    }
    true
}

/// A table a folded core launches: a [`DeviceTable`] on the device. The core
/// checks its [`Region`] when it is built and takes the address each step
/// launches from [`Slots::input`].
pub(crate) trait Table: Copy {
    fn region(self) -> Region;
}

impl Table for &DeviceTable<F128> {
    fn region(self) -> Region {
        Region {
            address: self.device().addr(),
            fields: self.len(),
            read_only: self.is_read_only(),
        }
    }
}

/// The handles of [`OuterTables`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct OuterRegions<T = Region> {
    pub(crate) a: [T; 3],
    pub(crate) b: [T; 3],
    pub(crate) tau: T,
    pub(crate) eq: T,
    pub(crate) scratch: T,
}

impl<T: Table> OuterRegions<T> {
    fn banks(&self) -> impl Iterator<Item = T> + '_ {
        self.a.iter().chain(&self.b).copied()
    }

    fn all(&self) -> impl Iterator<Item = T> + '_ {
        self.banks().chain([self.tau, self.eq, self.scratch])
    }

    /// Whether every column of `a` and `b` holds [`bank_fields`] at `log_t`.
    fn sized(&self, log_t: usize) -> bool {
        bank_fields(log_t).is_some_and(|[a, b]| {
            self.a.iter().all(|t| t.region().fields >= a)
                && self.b.iter().all(|t| t.region().fields >= b)
        })
    }

    /// Whether the banks and the scratch, which the launches write, all allow it.
    fn writable(&self) -> bool {
        let mut written = self.banks().chain([self.scratch]);
        written.all(|table| !table.region().read_only)
    }

    /// Bank `a` or `b`, each column resolved through the step's leases.
    fn bank(&self, step: &impl Slots<T>, a: bool) -> Result<[*const c_void; 3], Failure> {
        let [x, y, z] = if a { self.a } else { self.b };
        Ok([step.input(x)?, step.input(y)?, step.input(z)?])
    }
}

fn running_scalar(scratch: *const c_void) -> *const c_void {
    scratch.wrapping_byte_add(3 * MAX_BLOCKS * size_of::<F128>())
}

/// The schedule step a folded launch reads: its op, the device slots of its
/// draws, its leased tables and its destination.
pub(crate) trait Slots<T> {
    fn index(&self) -> usize;
    fn op(&self) -> Op;
    /// The device address of draw `draw`, which this step must already have.
    fn draw(&self, draw: usize) -> Result<*const c_void, Failure>;
    /// The device address of `table`, which this step must lease.
    fn input(&self, table: T) -> Result<*const c_void, Failure>;
    /// The output address and the stream.
    fn destination(&self) -> (*mut c_void, Handle);
}

impl Slots<&DeviceTable<F128>> for ProducerStep<'_> {
    fn index(&self) -> usize {
        ProducerStep::index(self)
    }

    fn op(&self) -> Op {
        ProducerStep::op(self)
    }

    fn draw(&self, draw: usize) -> Result<*const c_void, Failure> {
        let scalar = self.challenge(draw).ok_or(Failure::UnsetValue)?;
        self.scalar(scalar).map(|(pointer, _, _)| pointer)
    }

    fn input(&self, table: &DeviceTable<F128>) -> Result<*const c_void, Failure> {
        ProducerStep::input(self, table)
    }

    fn destination(&self) -> (*mut c_void, Handle) {
        ProducerStep::destination(self)
    }
}

/// One kernel launch of a folded step.
#[derive(Clone, Copy)]
pub(crate) enum Launch<'a> {
    Rows(&'a RowArgs),
    Decode(&'a DecodeArgs),
    Round {
        args: &'a RoundArgs,
        zero_high: bool,
    },
    Message(&'a MessageArgs),
    Terminal(&'a TerminalArgs),
}

/// The only device calls a folded step makes: kernel launches. None waits.
pub(crate) trait Kernels {
    /// Enqueues `launch` on `stream` and returns its launch status.
    ///
    /// # Safety
    /// Every address in the arguments is live device memory of the length the
    /// kernel reads or writes, and stays so until the kernel completes.
    unsafe fn launch(&self, launch: Launch<'_>, stream: Handle) -> Status;
}

/// The CUDA launchers of `cuda/outer/outer.cu` and `cuda/outer/first.cuh`.
pub(crate) struct Cuda;

impl Kernels for Cuda {
    unsafe fn launch(&self, launch: Launch<'_>, stream: Handle) -> Status {
        // SAFETY: forwarded from this function's contract; each launcher copies
        // its arguments by value.
        unsafe {
            match launch {
                Launch::Rows(args) => bjg_outer_rows(args, stream),
                Launch::Decode(args) => bjg_outer_decode(args, stream),
                Launch::Round { args, zero_high } => bjg_outer_round(args, zero_high, stream),
                Launch::Message(args) => bjg_outer_round_message(args, stream),
                Launch::Terminal(args) => bjg_outer_terminal(args, stream),
            }
        }
    }
}

/// Enqueues `launches` in order and returns the first failing status.
///
/// # Safety
/// As for [`Kernels::launch`], for every launch.
unsafe fn launch_all(kernels: &impl Kernels, stream: Handle, launches: &[Launch<'_>]) -> Status {
    for &launch in launches {
        // SAFETY: forwarded from this function's contract.
        let status = unsafe { kernels.launch(launch, stream) };
        if status != SUCCESS {
            return status;
        }
    }
    SUCCESS
}

/// The checked cycle and terminal launches of a plan over fixed tables.
pub(crate) struct OuterCore<'a, T> {
    plan: &'a OuterPlan,
    prefix: CyclePrefix,
    tables: OuterRegions<T>,
    windows: Vec<[usize; 4]>,
}

impl<'a, T: Table> OuterCore<'a, T> {
    /// Refuses read-only or short banks or scratch, a short `tau`, windows other
    /// than the plan's or that miss a cycle round's pairs, and any two
    /// overlapping regions.
    pub(crate) fn new(
        plan: &'a OuterPlan,
        tables: OuterRegions<T>,
        windows: Vec<[usize; 4]>,
    ) -> Result<Self, ScheduleError> {
        Self::for_prefix(plan, tables, windows, CyclePrefix(plan.cycle_count()?))
    }

    fn for_prefix(
        plan: &'a OuterPlan,
        tables: OuterRegions<T>,
        windows: Vec<[usize; 4]>,
        prefix: CyclePrefix,
    ) -> Result<Self, ScheduleError> {
        let valid = tables.writable()
            && tables.sized(prefix.log_t())
            && tables.scratch.region().fields >= SCRATCH_FIELDS
            && tables.tau.region().fields == LANE_ROW_VARIABLES + plan.log_t
            && windows == plan.cycle_windows()
            && windows_fit(plan.log_t, tables.eq.region().fields, &windows)
            && disjoint(tables.all().map(Table::region));
        valid
            .then_some(Self {
                plan,
                prefix,
                tables,
                windows,
            })
            .ok_or(ScheduleError::at(0, Failure::TableShape))
    }

    /// The cores of the built-in pair over one plan and one set of `tables`, so
    /// the row rounds write the banks the cycle rounds read.
    pub(crate) fn with_rows(
        plan: &'a OuterPlan,
        tables: OuterRegions<T>,
        windows: Vec<[usize; 4]>,
        rows: RowRegions<T>,
        active_cycles: usize,
    ) -> Result<(Self, RowCore<'a, T>), ScheduleError> {
        let prefix = CyclePrefix::new(plan, active_cycles)?;
        let rows = RowCore::for_prefix(plan, tables, rows, prefix)?;
        Ok((Self::for_prefix(plan, tables, windows, prefix)?, rows))
    }

    /// Matches the step's op against the plan, then hands a row round or a
    /// decoded cycle round to `rows` and enqueues a fused cycle round or an
    /// output bind itself.
    pub(crate) fn enqueue<S: Slots<T>>(
        &self,
        step: S,
        kernels: &impl Kernels,
        rows: impl FnOnce(S) -> Result<(i32, u8), Failure>,
    ) -> Result<(i32, u8), Failure> {
        match self.plan.step_for(step.index(), step.op())? {
            OuterStep::Row { .. } => rows(step),
            OuterStep::Cycle { cycle, .. } if cycle < DECODED_CYCLES => rows(step),
            OuterStep::Cycle { cycle, bind } => self.cycle(&step, kernels, cycle, bind),
            OuterStep::Terminal {
                first, len, bind, ..
            } => self.terminal(&step, kernels, first, len, bind),
        }
    }

    fn cycle(
        &self,
        step: &impl Slots<T>,
        kernels: &impl Kernels,
        cycle: usize,
        bind: usize,
    ) -> Result<(i32, u8), Failure> {
        let tables = &self.tables;
        let scratch = step.input(tables.scratch)?;
        let [lo, lo_bits, hi, hi_bits] = *self.windows.get(cycle).ok_or(Failure::TableShape)?;
        let pairs = self.prefix.pairs(cycle);
        let blocks = launch_blocks(pairs, lo_bits, MAX_BLOCKS);
        // A fused round reads the bank its predecessor wrote and writes the other.
        let from_a = writes_a(cycle - 1);
        let (a, b) = (tables.bank(step, from_a)?, tables.bank(step, !from_a)?);
        let round = RoundArgs {
            a,
            b,
            eq: step.input(tables.eq)?,
            partials: scratch,
            eq_len: tables.eq.region().fields as u64,
            lo_offset: lo as u64,
            hi_offset: hi as u64,
            hi_len: 1 << hi_bits,
            pairs,
            challenge_lo: 0,
            challenge_hi: 0,
            lo_bits: lo_bits as u32,
            blocks,
            at_one: 1,
            fused: 1,
            challenge: step.draw(bind)?,
        };
        let message = cycle_message(step, tables.tau, scratch, blocks, cycle, bind)?;
        let (_, stream) = step.destination();
        let launches = [
            Launch::Round {
                args: &round,
                zero_high: cycle >= self.prefix.log_t(),
            },
            Launch::Message(&message),
        ];
        // SAFETY: every address is a leased input or this step's challenge slot,
        // sized and disjoint as `new` checked.
        Ok((
            unsafe { launch_all(kernels, stream, &launches) },
            DEGREE as u8,
        ))
    }

    fn terminal(
        &self,
        step: &impl Slots<T>,
        kernels: &impl Kernels,
        first: usize,
        len: usize,
        bind: usize,
    ) -> Result<(i32, u8), Failure> {
        let bank = self.tables.bank(step, writes_a(self.plan.log_t - 1))?;
        let mut tables = [ptr::null(); 3];
        for (slot, column) in tables.iter_mut().zip(bank.iter().skip(first).take(len)) {
            *slot = *column;
        }
        let challenge = step.draw(bind)?;
        let (out, stream) = step.destination();
        let args = TerminalArgs {
            tables,
            reply: out.cast_const(),
            challenge_lo: 0,
            challenge_hi: 0,
            challenge,
            lanes: len as u64,
        };
        // SAFETY: the tables are leased banks holding two bound fields each and
        // `enqueue` matched the op, whose destination holds its `len` slots.
        let status = unsafe { launch_all(kernels, stream, &[Launch::Terminal(&args)]) };
        Ok((status, 0))
    }
}

/// The message launch of cycle round `cycle`, whose bind draw is `bind`: round 0
/// first folds all the row draws into the running scalar, a later round its
/// predecessor's draw.
fn cycle_message<T: Table>(
    step: &impl Slots<T>,
    tau: T,
    scratch: *const c_void,
    blocks: u32,
    cycle: usize,
    bind: usize,
) -> Result<MessageArgs, Failure> {
    let folded = if cycle == 0 { LANE_ROW_VARIABLES } else { 1 };
    let mut bound = [ptr::null(); 8];
    for (k, pointer) in bound.iter_mut().take(folded).enumerate() {
        *pointer = step.draw(bind + 1 + k - folded)?;
    }
    let (out, _) = step.destination();
    Ok(MessageArgs {
        partials: scratch,
        coefficient: step.draw(0)?,
        tau: step.input(tau)?,
        scalar: running_scalar(scratch),
        out: out.cast_const(),
        bound,
        first_bound: (LANE_ROW_VARIABLES + cycle - folded) as u32,
        bound_count: folded as u32,
        coordinate: (LANE_ROW_VARIABLES + cycle) as u32,
        reset: u32::from(cycle == 0),
        blocks: u64::from(blocks),
    })
}

/// The folded `spartan.outer` producer. Row rounds and the decoded cycle rounds
/// go to `rows`, which must leave [`OuterTables::a`] as documented, as
/// [`FoldedOuterRows`] does when [`FoldedOuter::with_rows`] builds the pair; the
/// fused cycle rounds and the output claims run `cuda/outer/outer.cu` with
/// device challenge reads.
pub struct FoldedOuter<'a, R> {
    rows: R,
    core: OuterCore<'a, &'a DeviceTable<F128>>,
    inputs: Vec<&'a DeviceTable<F128>>,
}

impl<'a, R: Producer> FoldedOuter<'a, R> {
    /// `row_inputs` lists every table the row producer reads or writes. The
    /// bank columns, `tau`, the equality table and the scratch must occupy
    /// pairwise disjoint device ranges.
    pub fn new(
        rows: R,
        plan: &'a OuterPlan,
        tables: OuterTables<'a>,
        windows: Vec<[usize; 4]>,
        row_inputs: &[&'a DeviceTable<F128>],
    ) -> Result<Self, ScheduleError> {
        let core = OuterCore::new(plan, tables.handles(), windows)?;
        Ok(Self::over(rows, core, row_inputs))
    }

    fn over(
        rows: R,
        core: OuterCore<'a, &'a DeviceTable<F128>>,
        row_inputs: &[&'a DeviceTable<F128>],
    ) -> Self {
        let mut inputs = row_inputs.to_vec();
        inputs.extend(core.tables.all());
        Self { rows, core, inputs }
    }
}

impl<'a> FoldedOuter<'a, FoldedOuterRows<'a>> {
    /// The built-in pair: [`FoldedOuterRows`] over `rows`, then the cycle rounds,
    /// both on the banks, `tau` and scratch of one `tables`.
    pub fn with_rows(
        plan: &'a OuterPlan,
        tables: OuterTables<'a>,
        windows: Vec<[usize; 4]>,
        rows: RowTables<'a>,
    ) -> Result<Self, ScheduleError> {
        Self::with_rows_prefix(plan, tables, windows, rows, plan.cycle_count()?)
    }

    /// Runs the full logical schedule with zero rows above `active_cycles`.
    /// The row words, flags and patches describe the prefix. Its length must
    /// be a power of two from `min(4, 2^log_t)` through `2^log_t`. Size the banks
    /// and row inputs for the prefix, and use logical `log_t` for `tau` and both
    /// equality tables.
    pub fn with_rows_prefix(
        plan: &'a OuterPlan,
        tables: OuterTables<'a>,
        windows: Vec<[usize; 4]>,
        rows: RowTables<'a>,
        active_cycles: usize,
    ) -> Result<Self, ScheduleError> {
        let (core, rows) = OuterCore::with_rows(
            plan,
            tables.handles(),
            windows,
            rows.handles(),
            active_cycles,
        )?;
        let rows = FoldedOuterRows::over(rows);
        let row_inputs = rows.tables().to_vec();
        Ok(Self::over(rows, core, &row_inputs))
    }
}

impl<R: Producer> Producer for FoldedOuter<'_, R> {
    fn inputs(&self) -> &[&DeviceTable<F128>] {
        &self.inputs
    }

    fn enqueue(&self, step: ProducerStep<'_>) -> Result<(i32, u8), Failure> {
        self.core
            .enqueue(step, &Cuda, |step| self.rows.enqueue(step))
    }
}

/// Whether each cycle round's equality windows lie in the `eq_len`-field table
/// and cover exactly its pairs. Round `j` weights pair `i < 2^(log_t - j - 1)`
/// by `lo[i & (2^lo_bits - 1)] hi[i >> lo_bits]`, so the two windows must split
/// those suffix bits.
fn windows_fit(log_t: usize, eq_len: usize, windows: &[[usize; 4]]) -> bool {
    windows.len() == log_t
        && windows
            .iter()
            .enumerate()
            .all(|(cycle, &window)| window_fits(eq_len, window, log_t - cycle - 1))
}

/// Whether the window `(lo_offset, lo_bits, hi_offset, hi_bits)` lies in the
/// `eq_len`-field table and splits exactly `bits` bits.
fn window_fits(eq_len: usize, [lo, lo_bits, hi, hi_bits]: [usize; 4], bits: usize) -> bool {
    let inside = |offset: usize, bits: usize| {
        u32::try_from(bits)
            .ok()
            .and_then(|bits| 1usize.checked_shl(bits))
            .and_then(|len| offset.checked_add(len))
            .is_some_and(|end| end <= eq_len)
    };
    lo_bits.checked_add(hi_bits) == Some(bits) && inside(lo, lo_bits) && inside(hi, hi_bits)
}

/// Replays a folded receipt against the proof: `wire` holds the proof's
/// compressed round coefficients in round order and `outputs` its `[az, bz, cz]`.
/// The first receipt entry that disagrees fails at its op.
pub fn replay_outer(
    plan: &OuterPlan,
    schedule: &Schedule,
    transcript: &mut ProverState<LaneKeccak>,
    values: &mut Values,
    run: &Run,
    (wire, outputs): (&[F128], &[F128; OUTPUTS]),
    out: &mut WireOutput,
) -> Result<Option<ReducedClaim>, Mismatch> {
    replay_stream(
        schedule,
        transcript,
        values,
        run,
        wire,
        |slot, _| {
            plan.steps()
                .iter()
                .find_map(|(_, step)| match *step {
                    OuterStep::Terminal {
                        first,
                        len,
                        slot: start,
                        ..
                    } => {
                        let offset = slot.checked_sub(start).filter(|&k| (k as usize) < len)?;
                        outputs.get(first + offset as usize).copied()
                    }
                    _ => None,
                })
                .ok_or(Failure::UnsetValue)
        },
        out,
    )
}

/// The host model of one folded cycle message, as `binary_jolt_outer_round_message`
/// computes it: `[c0, c2, c3, c1]` of `coefficient * l(X) q(X)`.
pub fn message(reply: [F128; 3], scalar: F128, tau: F128, coefficient: F128) -> [F128; 4] {
    let [q0, leading, q1] = reply;
    let b = q0 + q1 + leading;
    let l0 = scalar * (F128::one() + tau);
    [
        l0 * q0,
        l0 * leading + scalar * b,
        scalar * leading,
        l0 * b + scalar * q0,
    ]
    .map(|c| c * coefficient)
}

#[cfg(test)]
mod tests;
