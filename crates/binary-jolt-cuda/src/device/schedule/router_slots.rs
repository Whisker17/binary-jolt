//! The `router.slots` producer over `cuda/device/router_slots.cu`. The fold
//! builds the five complete router folds at `r_1` from the expanded trace words,
//! the bytecode index and the resident committed rows. The producer enqueues it
//! on round 0's stream, then runs the shared short rounds and the five output
//! claims as schedule steps that read their challenges on the device, so the
//! batch returns nothing to the host before the schedule's own boundary.
//!
//! Each round is one launch over every shape: a block binds the previous slot
//! of one shape and sums its message terms, and the last block to finish turns
//! the sums into the batched message as `RouterShortCore` does.

mod hosted;
mod program;
#[cfg(test)]
mod tests;

use std::ffi::c_void;
use std::ptr;
use std::sync::{Mutex, MutexGuard};

use crate::device::StaticInput;
pub use program::{route_weights, FoldProgram, Unsupported, MAX_COLUMNS, MAX_SOURCES};
use program::{shards, Addresses, RouteWeights, MAX_TRACE_WORDS};
pub(crate) use program::{FoldArgs, SelectorProgram};

use binary_jolt_arith::straddle::Family;
use binary_jolt_kernels::memory::ports::RamPortEvents;
use binary_jolt_kernels::router::shape::RouterShape;
use binary_jolt_prover::stages::hosted::device::BridgeGatherSpec;
use binary_jolt_transcript::schedule::{
    EndState, Failure, FieldSource, Op, RoundForm, Run, Schedule, ValueRange, Values,
};
use binary_jolt_verifier::public::routes::SHORT_VARIABLES;
use jolt_field::F128;

use super::outer::{disjoint, Region, Slots, Table};
use super::ram::ports::{history::HistoryIdentity, IndexedHistory};
use super::{Producer, ProducerStep, ScheduleError, SchedulePlan, TailMode};
use crate::device::budget::{OUTER, ROUTER_CYCLES, ROUTER_SLOTS};
use crate::device::context::lock;
use crate::device::context::LeaseToken;
pub(crate) use crate::device::expand::TraceOrigin;
use crate::device::expand::TraceRows;
use crate::device::ffi::{Handle, Status, SUCCESS};
use crate::device::plan::{PlanError, TableId};
use crate::device::{whir, DeviceTable, ExpandedTrace, ProofContext, Shape};
use crate::CudaSession;
pub(crate) use hosted::validate_gather;
pub use hosted::{validate_resident_gather_fields, ResidentGatherPlan, ResidentPrefixTables};
use hosted::{GatherExit, GatherLayout, GatherRound, GatherTables, PrefixPlan};

/// Router shapes, in `ROUTERS` order.
pub const SHAPES: usize = 5;
const DEGREE: usize = 2;
const MISSING_EXPANSION: ScheduleError = ScheduleError::Unsupported {
    op_index: 0,
    op: "a run without a resident expanded trace",
};
/// Threads per round block, as in `cuda/device/router_slots.cu`.
const ROUND_THREADS: usize = 256;
/// Blocks one shape's round may take.
const SHAPE_BLOCKS: usize = 256;
/// Block partials a round may write.
pub const MAX_BLOCKS: usize = SHAPES * SHAPE_BLOCKS;
/// Fields of each shape's running state: the sum, the idle scalar and the
/// previous round polynomial.
const STATE_FIELDS: usize = 5;
/// Scratch fields: three partials per block, the shape states, then the block
/// counter that the fold zeroes and every round's last block resets.
pub const SCRATCH_FIELDS: usize = 3 * MAX_BLOCKS + SHAPES * STATE_FIELDS + 1;

/// Round modes: bind the previous slot, sum this slot's message terms, and
/// (round 0) sum the whole table for the starting claim.
const BIND: u32 = 1;
const ACTIVE: u32 = 2;
const TOTAL: u32 = 4;

/// One shape's part of a round, `RouterShapeRound` in the CUDA file.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct ShapeRound {
    fold_in: *const c_void,
    weight_in: *const c_void,
    fold_out: *const c_void,
    weight_out: *const c_void,
    items: u64,
    first_block: u32,
    blocks: u32,
    mode: u32,
    pad: u32,
}

impl Default for ShapeRound {
    fn default() -> Self {
        Self {
            fold_in: ptr::null(),
            weight_in: ptr::null(),
            fold_out: ptr::null(),
            weight_out: ptr::null(),
            items: 0,
            first_block: 0,
            blocks: 0,
            mode: 0,
            pad: 0,
        }
    }
}

/// `RouterRoundArgs` in the CUDA file.
#[repr(C)]
pub(crate) struct RoundArgs {
    shapes: [ShapeRound; SHAPES],
    challenge: *const c_void,
    coefficient: *const c_void,
    scratch: *const c_void,
    out: *const c_void,
    blocks: u32,
    first: u32,
}

/// `RouterTerminalArgs` in the CUDA file.
#[repr(C)]
pub(crate) struct TerminalArgs {
    folds: [*const c_void; SHAPES],
    challenge: *const c_void,
    out: *const c_void,
    first: u32,
    len: u32,
    bind: u32,
    pad: u32,
}

const _: () = assert!(size_of::<ShapeRound>() == 56);
const _: () = assert!(size_of::<RoundArgs>() == SHAPES * 56 + 4 * 8 + 2 * 4);
const _: () = assert!(size_of::<TerminalArgs>() == 7 * 8 + 4 * 4);

/// What the producer does at one scheduled op.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotsStep {
    /// Round `round` binds the previous slot after the first round.
    Round { round: usize },
    /// The prefix exit claim and its weighted exit fields.
    Exit {
        first: usize,
        len: usize,
        bind: usize,
    },
    /// Outputs `first..first + len` of the five folds at slots from `slot`,
    /// after the last slot binds with draw `bind`.
    Terminal {
        first: usize,
        len: usize,
        slot: u32,
        bind: usize,
    },
}

/// One shape at one round: its table length before the round's bind, the
/// binds done before it, and whether it binds and has an active slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ShapeAt {
    len: usize,
    bound: usize,
    bind: bool,
    active: bool,
}

/// The value-independent map from `router.slots` schedule ops to device steps,
/// with each shape's occupied slots.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RouterSlotsPlan {
    slots: usize,
    occupied: Vec<Vec<usize>>,
    steps: Vec<(usize, SlotsStep)>,
    ops: Vec<Op>,
    coefficients: ValueRange,
    bindings: Vec<usize>,
    prefix: Option<PrefixPlan>,
}

impl RouterSlotsPlan {
    /// Checks that `shapes` are five shapes over the verifier's
    /// [`SHORT_VARIABLES`] slots, each with an occupied slot, and that
    /// `schedule` is a native `router.slots` batch (one native coefficient and
    /// no prefix exit).
    pub fn new(schedule: &Schedule, shapes: &[RouterShape]) -> Result<Self, ScheduleError> {
        Self::with_prefix_members(schedule, shapes, 0)
    }

    /// Checks a hosted prefix batch of `prefix_members` gathers sharing one
    /// prefix coefficient after the native coefficient, exiting at a scheduled
    /// restart before the remaining native rounds.
    pub fn new_prefix(
        schedule: &Schedule,
        shapes: &[RouterShape],
        prefix_members: usize,
    ) -> Result<Self, ScheduleError> {
        if prefix_members == 0 || u32::try_from(prefix_members).is_err() {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        Self::with_prefix_members(schedule, shapes, prefix_members)
    }

    fn with_prefix_members(
        schedule: &Schedule,
        shapes: &[RouterShape],
        prefix_members: usize,
    ) -> Result<Self, ScheduleError> {
        let canonical = shapes.len() == SHAPES
            && shapes
                .iter()
                .all(|s| s.slots() == SHORT_VARIABLES && !s.slot_map().is_empty());
        if !canonical {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        let slots = SHORT_VARIABLES;
        let occupied = shapes
            .iter()
            .map(|shape| shape.slot_map().iter().map(|&(slot, _)| slot).collect())
            .collect();
        let (mut draws, mut rounds, mut outputs) = (0, 0, 0);
        let (mut steps, mut ops) = (Vec::new(), Vec::new());
        let claim = schedule
            .batch_claim()
            .ok_or_else(|| ScheduleError::at(0, Failure::ClaimShape))?;
        let coefficients = claim.coefficients;
        let expected_coefficients = 1 + u32::from(prefix_members != 0);
        if coefficients.len != expected_coefficients {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        let end_coefficient = coefficients.start + coefficients.len;
        let overlap = |writes: ValueRange| {
            writes.start.max(coefficients.start)..(writes.start + writes.len).min(end_coefficient)
        };
        let mut written = vec![false; coefficients.len as usize];
        let mut bindings = Vec::with_capacity(slots);
        let (mut prefix_fields, mut exit_from, mut exit_round) = (0_usize, None, None);
        let mut restart = false;
        for (index, op) in schedule.ops().iter().copied().enumerate() {
            let shape = |ok: bool| {
                ok.then_some(())
                    .ok_or(ScheduleError::at(index, Failure::TableShape))
            };
            match op {
                Op::Squeeze { into } if into.len != 0 => {
                    if rounds == 0 {
                        for slot in overlap(into) {
                            let flag = &mut written[(slot - coefficients.start) as usize];
                            shape(!*flag)?;
                            *flag = true;
                        }
                    } else {
                        shape(
                            bindings.len() + 1 == rounds
                                && into.len == 1
                                && overlap(into).is_empty(),
                        )?;
                        bindings.push(draws);
                    }
                    draws += into.len as usize;
                }
                Op::SqueezeIndices { into, count, .. } => {
                    shape(
                        overlap(ValueRange {
                            start: into,
                            len: count,
                        })
                        .is_empty(),
                    )?;
                }
                Op::RestartClaim { from } => {
                    shape(!restart && exit_from == Some(from) && exit_round == Some(rounds))?;
                    restart = true;
                }
                Op::AbsorbRound { round, form, .. } => {
                    shape(
                        matches!(form, RoundForm::Plain { degree: DEGREE })
                            && round as usize == rounds
                            && bindings.len() == rounds
                            && (rounds != 0 || written.iter().all(|&set| set))
                            && (exit_round.is_none() || restart),
                    )?;
                    steps.push((index, SlotsStep::Round { round: rounds }));
                    ops.push(op);
                    rounds += 1;
                }
                Op::Absorb {
                    values,
                    source: FieldSource::Computed,
                    ..
                } if values.len != 0 => {
                    let len = values.len as usize;
                    shape(bindings.len() == rounds && overlap(values).is_empty())?;
                    let bind = *bindings
                        .last()
                        .ok_or_else(|| ScheduleError::at(index, Failure::RoundChallenge))?;
                    let step = if rounds == slots {
                        shape(outputs + len <= SHAPES)?;
                        let first = outputs;
                        outputs += len;
                        SlotsStep::Terminal {
                            first,
                            len,
                            slot: values.start,
                            bind,
                        }
                    } else {
                        shape(
                            prefix_members != 0
                                && rounds != 0
                                && exit_round.is_none_or(|r| r == rounds),
                        )?;
                        exit_round = Some(rounds);
                        exit_from = exit_from.or(Some(values.start));
                        let first = prefix_fields;
                        prefix_fields = first
                            .checked_add(len)
                            .filter(|count| u32::try_from(*count).is_ok())
                            .ok_or_else(|| ScheduleError::at(index, Failure::TableShape))?;
                        SlotsStep::Exit { first, len, bind }
                    };
                    steps.push((index, step));
                    ops.push(op);
                }
                _ => {}
            }
        }
        let end = schedule.ops().len();
        let prefix = exit_round.map(|rounds| PrefixPlan {
            members: prefix_members,
            rounds,
            shares: prefix_fields - 1,
        });
        let complete = coefficients.len == expected_coefficients
            && claim.inputs.len == claim.coefficients.len
            && slots != 0
            && rounds == slots
            && bindings.len() == rounds
            && outputs == SHAPES
            && (prefix_members != 0) == restart;
        complete
            .then_some(Self {
                slots,
                occupied,
                steps,
                ops,
                coefficients,
                bindings,
                prefix,
            })
            .ok_or(ScheduleError::at(end, Failure::TableShape))
    }

    /// The step at schedule op `index`, provided the lowered schedule holds the
    /// same op there, which bounds every terminal write.
    pub fn step_for(&self, index: usize, op: Op) -> Result<SlotsStep, Failure> {
        let at = self
            .steps
            .binary_search_by_key(&index, |(op, _)| *op)
            .map_err(|_| Failure::Sink)?;
        match (self.steps.get(at), self.ops.get(at)) {
            (Some(&(_, step)), Some(&planned)) if planned == op => Ok(step),
            _ => Err(Failure::TableShape),
        }
    }

    /// Each scheduled op with its step, in op order.
    pub fn steps(&self) -> &[(usize, SlotsStep)] {
        &self.steps
    }

    /// Number of port-prefix exit share fields absorbed after `c_native`.
    pub fn prefix_shares(&self) -> usize {
        self.prefix.map_or(0, |prefix| prefix.shares)
    }

    /// Number of hosted prefix members declared in this schedule.
    pub fn prefix_members(&self) -> usize {
        self.prefix.map_or(0, |prefix| prefix.members)
    }

    /// The fields of the fold and weight tables: every shape's table, in order.
    pub fn fold_fields(&self) -> usize {
        self.offsets()[SHAPES]
    }

    /// The fields of the half tables a bind writes into, at least one.
    pub fn half_fields(&self) -> usize {
        (self.fold_fields() / 2).max(1)
    }

    fn prefix_coefficient(&self) -> Result<ValueRange, Failure> {
        (self.prefix.is_some() && self.coefficients.len == 2)
            .then_some(ValueRange {
                start: self.coefficients.start + 1,
                len: 1,
            })
            .ok_or(Failure::TableShape)
    }

    fn binding<T>(&self, step: &impl Slots<T>, round: usize) -> Result<*const c_void, Failure> {
        match round.checked_sub(1) {
            Some(previous) => {
                step.draw(*self.bindings.get(previous).ok_or(Failure::RoundChallenge)?)
            }
            None => Ok(ptr::null()),
        }
    }

    fn offsets(&self) -> [usize; SHAPES + 1] {
        let mut offsets = [0; SHAPES + 1];
        for (s, occupied) in self.occupied.iter().enumerate() {
            offsets[s + 1] = offsets[s] + (1 << occupied.len());
        }
        offsets
    }

    /// Shape `shape` at round `round`; the terminal is round [`Self::slots`].
    fn at(&self, shape: usize, round: usize) -> ShapeAt {
        let occupied = &self.occupied[shape];
        let bind = round > 0 && occupied.binary_search(&(round - 1)).is_ok();
        let bound = occupied.partition_point(|&slot| slot < round) - usize::from(bind);
        ShapeAt {
            len: 1 << (occupied.len() - bound),
            bound,
            bind,
            active: occupied.binary_search(&round).is_ok(),
        }
    }
}

/// Device storage of one run. The fold writes `fold` and zeroes the scratch
/// counter; the rounds bind `fold` and `weight` into their half tables and
/// back, so none may be read-only.
#[derive(Clone, Copy)]
pub(crate) struct RouterSlotsTables<'a> {
    /// The five folds, [`RouterSlotsPlan::fold_fields`] fields in shape order.
    pub(crate) fold: &'a DeviceTable<F128>,
    /// [`RouterSlotsPlan::half_fields`] fields.
    pub(crate) fold_half: &'a DeviceTable<F128>,
    /// [`route_weights`], laid out as `fold`.
    pub(crate) weight: &'a DeviceTable<F128>,
    /// [`RouterSlotsPlan::half_fields`] fields.
    pub(crate) weight_half: &'a DeviceTable<F128>,
    /// [`SCRATCH_FIELDS`] fields this run owns.
    pub(crate) scratch: &'a DeviceTable<F128>,
}

/// The handles of [`RouterSlotsTables`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct SlotsRegions<T = Region> {
    pub(crate) fold: T,
    pub(crate) fold_half: T,
    pub(crate) weight: T,
    pub(crate) weight_half: T,
    pub(crate) scratch: T,
}

impl<T: Table> SlotsRegions<T> {
    fn all(&self) -> [T; 5] {
        [
            self.fold,
            self.fold_half,
            self.weight,
            self.weight_half,
            self.scratch,
        ]
    }
}

impl<'a> RouterSlotsTables<'a> {
    fn handles(self) -> SlotsRegions<&'a DeviceTable<F128>> {
        SlotsRegions {
            fold: self.fold,
            fold_half: self.fold_half,
            weight: self.weight,
            weight_half: self.weight_half,
            scratch: self.scratch,
        }
    }
}

/// One kernel launch of the batch.
#[derive(Clone, Copy)]
pub(crate) enum Launch<'a> {
    Fold(&'a FoldArgs),
    Round(&'a RoundArgs),
    Terminal(&'a TerminalArgs),
}

/// The only device calls the batch makes: kernel launches. None waits.
pub(crate) trait Kernels {
    /// Enqueues `launch` on `stream` and returns its launch status.
    ///
    /// # Safety
    /// Every address in the arguments is live device memory of the length the
    /// kernel reads or writes, and stays so until the kernel completes.
    unsafe fn launch(&self, launch: Launch<'_>, stream: Handle) -> Status;
}

/// The CUDA launchers of `cuda/device/router_slots.cu`.
pub(crate) struct Cuda;

impl Kernels for Cuda {
    unsafe fn launch(&self, launch: Launch<'_>, stream: Handle) -> Status {
        // SAFETY: forwarded from this function's contract; each launcher copies
        // its arguments by value.
        unsafe {
            match launch {
                Launch::Fold(args) => ffi::fold(args, stream),
                Launch::Round(args) => ffi::round(args, stream),
                Launch::Terminal(args) => ffi::terminal(args, stream),
            }
        }
    }
}

/// The checked round and terminal launches of a plan over fixed tables, and
/// the fold that round 0 enqueues first.
pub(crate) struct SlotsCore<'a, T> {
    plan: &'a RouterSlotsPlan,
    tables: SlotsRegions<T>,
    fold: Option<FoldArgs>,
}

trait LiveSlots {
    fn values(&self, range: ValueRange) -> Result<*const c_void, Failure>;
}

impl LiveSlots for ProducerStep<'_> {
    fn values(&self, range: ValueRange) -> Result<*const c_void, Failure> {
        self.value_slots(range)
    }
}

impl<'a, T: Table> SlotsCore<'a, T> {
    /// Refuses read-only or short tables and any two overlapping tables.
    pub(crate) fn new(
        plan: &'a RouterSlotsPlan,
        tables: SlotsRegions<T>,
    ) -> Result<Self, ScheduleError> {
        let fields = |table: T| table.region().fields;
        let valid = tables.all().iter().all(|table| !table.region().read_only)
            && fields(tables.fold) >= plan.fold_fields()
            && fields(tables.weight) >= plan.fold_fields()
            && fields(tables.fold_half) >= plan.half_fields()
            && fields(tables.weight_half) >= plan.half_fields()
            && fields(tables.scratch) >= SCRATCH_FIELDS
            && disjoint(tables.all().map(Table::region));
        valid
            .then_some(Self {
                plan,
                tables,
                fold: None,
            })
            .ok_or(ScheduleError::at(0, Failure::TableShape))
    }

    /// Enqueues `fold` on round 0's stream before that round, so the fold
    /// runs inside the schedule's submission, after its uploads. Refuses a
    /// fold whose output or counter is not this core's fold table and scratch
    /// counter, or whose fields differ from the plan's.
    pub(crate) fn with_fold(self, fold: FoldArgs) -> Result<Self, ScheduleError> {
        let (table, scratch) = (self.tables.fold.region(), self.tables.scratch.region());
        let scratch = ptr::without_provenance::<c_void>(scratch.address);
        let bound = fold.fold.addr() == table.address
            && fold.counter == counter(scratch)
            && fold.fold_fields == self.plan.fold_fields() as u64;
        bound
            .then_some(Self {
                fold: Some(fold),
                ..self
            })
            .ok_or(ScheduleError::at(0, Failure::TableShape))
    }

    /// Matches the step's op against the plan and enqueues its one launch.
    fn enqueue(
        &self,
        step: &(impl Slots<T> + LiveSlots),
        kernels: &impl Kernels,
    ) -> Result<(i32, u8), Failure> {
        let (_, stream) = step.destination();
        let launched = |launch: Launch<'_>| {
            // SAFETY: every address is a leased table, this step's challenge
            // slot or its destination, sized and disjoint as `new` checked; the
            // plan matched the op, so a terminal writes at most the op's slots.
            // The fold writes the fold table and counter `with_fold` checked
            // and reads the resident inputs its builder checked.
            unsafe { kernels.launch(launch, stream) }
        };
        match self.plan.step_for(step.index(), step.op())? {
            SlotsStep::Round { round } => {
                let args = self.round(step, round)?;
                if let Some(fold) = self.fold.as_ref().filter(|_| round == 0) {
                    let status = launched(Launch::Fold(fold));
                    if status != SUCCESS {
                        return Ok((status, DEGREE as u8));
                    }
                }
                Ok((launched(Launch::Round(&args)), DEGREE as u8))
            }
            SlotsStep::Terminal {
                first, len, bind, ..
            } => {
                let args = self.terminal(step, first, len, bind)?;
                Ok((launched(Launch::Terminal(&args)), 0))
            }
            SlotsStep::Exit { .. } => Err(Failure::TableShape),
        }
    }

    fn terminal(
        &self,
        step: &impl Slots<T>,
        first: usize,
        len: usize,
        bind: usize,
    ) -> Result<TerminalArgs, Failure> {
        let mut args = TerminalArgs {
            folds: [ptr::null(); SHAPES],
            challenge: step.draw(bind)?,
            out: step.destination().0.cast_const(),
            first: first as u32,
            len: len as u32,
            bind: 0,
            pad: 0,
        };
        for (s, fold) in args.folds.iter_mut().enumerate() {
            let at = self.plan.at(s, self.plan.slots);
            *fold = self.bank(step, at.bound, s)?[0];
            args.bind |= u32::from(at.bind) << s;
        }
        Ok(args)
    }

    /// The fold and weight tables of shape `shape` after `bound` binds: the
    /// full tables for an even count, the half tables for an odd one.
    fn bank(
        &self,
        step: &impl Slots<T>,
        bound: usize,
        shape: usize,
    ) -> Result<[*const c_void; 2], Failure> {
        let offset = self.plan.offsets()[shape];
        let tables = &self.tables;
        let (fold, weight, offset) = if bound.is_multiple_of(2) {
            (tables.fold, tables.weight, offset)
        } else {
            (tables.fold_half, tables.weight_half, offset / 2)
        };
        let byte = offset * size_of::<F128>();
        Ok([
            step.input(fold)?.wrapping_byte_add(byte),
            step.input(weight)?.wrapping_byte_add(byte),
        ])
    }

    fn round(
        &self,
        step: &(impl Slots<T> + LiveSlots),
        round: usize,
    ) -> Result<RoundArgs, Failure> {
        let mut shapes = [ShapeRound::default(); SHAPES];
        let mut first_block = 0;
        for (s, shape) in shapes.iter_mut().enumerate() {
            let at = self.plan.at(s, round);
            let [fold_in, weight_in] = self.bank(step, at.bound, s)?;
            let [fold_out, weight_out] = if at.bind {
                self.bank(step, at.bound + 1, s)?
            } else {
                [ptr::null(); 2]
            };
            let pairs = at.len / 2;
            let items = match (at.bind, at.active) {
                (true, true) => pairs / 2,
                (true, false) => pairs,
                (false, active) if active || round == 0 => pairs,
                (false, _) => 0,
            };
            let blocks = items.div_ceil(ROUND_THREADS).min(SHAPE_BLOCKS);
            let flag = |set: bool, bit: u32| if set { bit } else { 0 };
            let mode = flag(at.bind, BIND) | flag(at.active, ACTIVE) | flag(round == 0, TOTAL);
            *shape = ShapeRound {
                fold_in,
                weight_in,
                fold_out,
                weight_out,
                items: items as u64,
                first_block,
                blocks: blocks as u32,
                mode,
                pad: 0,
            };
            first_block += blocks as u32;
        }
        let (out, _) = step.destination();
        Ok(RoundArgs {
            shapes,
            challenge: self.plan.binding(step, round)?,
            coefficient: step.values(ValueRange {
                start: self.plan.coefficients.start,
                len: 1,
            })?,
            scratch: step.input(self.tables.scratch)?,
            out: out.cast_const(),
            blocks: first_block.max(1),
            first: u32::from(round == 0),
        })
    }
}

/// Planned arena tables for staging Z3 crossing bitmaps from `RamPortEvents`
/// when Z2's `IndexedHistory` has not already published them for the active proof.
#[derive(Clone, Debug)]
pub(crate) struct CrossingUploadLayout {
    maps: [TableId<u64>; 2],
    fault: TableId<u32>,
    words: usize,
    log_t: u32,
}

#[derive(Debug)]
pub(crate) struct CrossingInput {
    source: RamPortEvents,
    log_t: u32,
    bitmaps: [Vec<u64>; 2],
    counts: [usize; 2],
}

impl CrossingUploadLayout {
    pub(crate) fn prepare_input(
        &self,
        ram_ports: &RamPortEvents,
    ) -> Result<CrossingInput, ScheduleError> {
        let refuse = || ScheduleError::at(0, Failure::TableShape);
        let cycles = 1_usize.checked_shl(self.log_t).ok_or_else(refuse)?;
        let mut bitmaps = [vec![0_u64; self.words], vec![0_u64; self.words]];
        let mut counts = [0_usize; 2];
        let load_id = Family::StraddleLoad.ram_port_id();
        let store_id = Family::StraddleStore.ram_port_id();
        for (cycle, words) in ram_ports.records() {
            if cycle >= cycles {
                return Err(refuse());
            }
            for word in words {
                if word.id.lane != 0 {
                    continue;
                }
                if word.id.family == load_id {
                    bitmaps[0][cycle >> 6] |= 1_u64 << (cycle & 63);
                    counts[0] += 1;
                } else if word.id.family == store_id {
                    bitmaps[1][cycle >> 6] |= 1_u64 << (cycle & 63);
                    counts[1] += 1;
                }
            }
        }
        Ok(CrossingInput {
            source: ram_ports.clone(),
            log_t: self.log_t,
            bitmaps,
            counts,
        })
    }

    pub(crate) fn declare(shape: &mut Shape) -> Result<Self, ScheduleError> {
        let log_t = shape.log_t();
        let cycles = 1_usize
            .checked_shl(log_t)
            .ok_or_else(|| ScheduleError::at(0, Failure::TableShape))?;
        let words = cycles.div_ceil(64);
        let live = OUTER..=ROUTER_CYCLES;
        Ok(Self {
            maps: [
                shape.table::<u64>(words, live.clone())?,
                shape.table::<u64>(words, live.clone())?,
            ],
            fault: shape.table::<u32>(1, live)?,
            words,
            log_t,
        })
    }

    /// Uploads load/store straddle bitmaps from `ram_ports` into the planned
    /// read-only device tables under the caller's pre-scatter `invocation`.
    pub(crate) fn upload_from_ports(
        &self,
        ctx: &ProofContext,
        identity: HistoryIdentity,
        invocation: u64,
        declared: [Option<usize>; 2],
        ram_ports: &RamPortEvents,
        trace: &ExpandedTrace,
    ) -> Result<CrossingMaps, ScheduleError> {
        let refuse = || ScheduleError::at(0, Failure::TableShape);
        identity.check()?;
        if identity.log_t != self.log_t {
            return Err(refuse());
        }
        let prepared = lock(&trace.crossing_input).take();
        let input = match prepared {
            Some(input) if input.log_t == self.log_t && input.source.shares_source(ram_ports) => {
                input
            }
            _ => self.prepare_input(ram_ports)?,
        };
        let records = [0, 1].map(|i| declared[i].map(|exp| (exp, input.counts[i])));
        let fault = DeviceTable::from_host(ctx, self.fault, &[0_u32])?.into_read_only();
        let mut masks: [Option<DeviceTable<u64>>; 2] = [None, None];
        for i in 0..2 {
            if records[i].is_some() {
                let map = DeviceTable::from_host(ctx, self.maps[i], &input.bitmaps[i])?;
                masks[i] = Some(map.into_read_only());
            }
        }
        let mut maps = CrossingMaps::from_validated_bitmaps(
            ctx,
            identity,
            invocation,
            records,
            [masks[0].as_ref(), masks[1].as_ref()],
            &fault,
            trace,
            false,
        )?;
        maps.counted_ports = Some(input.source);
        Ok(maps)
    }
}

/// Validated placed crossing count maps from Z2 `IndexedHistory`, ordered for
/// device router folds and cycle endpoints without host witness materialization.
/// Retains validated trace identity and crossing dimensions for downstream re-checks.
#[derive(Clone, Debug)]
pub struct CrossingMaps {
    pub(crate) maps: [Option<DeviceTable<F128>>; 2],
    pub(crate) fault: DeviceTable<F128>,
    pub(crate) addresses: [*const c_void; 2],
    pub(crate) fault_address: *const c_void,
    pub(crate) present: [bool; 2],
    identity: HistoryIdentity,
    invocation: u64,
    records: [Option<(usize, usize)>; 2],
    counted_ports: Option<RamPortEvents>,
    index_lease: LeaseToken,
    words_leases: Vec<LeaseToken>,
    ram_lease: Option<LeaseToken>,
}

// SAFETY: device pointers inside `CrossingMaps` are immutable read-only arena
// addresses backed by the cloned `DeviceTable` leases owned by the same struct.
unsafe impl Send for CrossingMaps {}
// SAFETY: all fields are immutable after construction.
unsafe impl Sync for CrossingMaps {}

impl CrossingMaps {
    /// Validates `history` against the admitted identity, invocation, crossing
    /// `(log_records, live)` dimensions and expanded trace, returning stream-ordered
    /// read-only leases for the load/store bitmaps and generation fault latch.
    pub fn from_history(
        ctx: &ProofContext,
        expected: HistoryIdentity,
        invocation: u64,
        records: [Option<(usize, usize)>; 2],
        history: &IndexedHistory,
        trace: &ExpandedTrace,
    ) -> Result<Self, ScheduleError> {
        let refuse = || ScheduleError::at(0, Failure::TableShape);
        expected.check()?;
        if history.identity() != expected
            || !history.matches_expansion(invocation, trace)
            || history.crossing_dimensions() != records
        {
            return Err(refuse());
        }
        Self::from_validated_bitmaps(
            ctx,
            expected,
            invocation,
            records,
            history.masks(),
            history.failure(),
            trace,
            true,
        )
    }

    #[expect(clippy::too_many_arguments, reason = "validated bitmap binding inputs")]
    fn from_validated_bitmaps(
        ctx: &ProofContext,
        expected: HistoryIdentity,
        invocation: u64,
        records: [Option<(usize, usize)>; 2],
        masks: [Option<&DeviceTable<u64>>; 2],
        fault: &DeviceTable<u32>,
        trace: &ExpandedTrace,
        require_ram_lease: bool,
    ) -> Result<Self, ScheduleError> {
        let refuse = || ScheduleError::at(0, Failure::TableShape);
        let cycles = 1usize.checked_shl(expected.log_t).ok_or_else(refuse)?;
        let words = cycles.div_ceil(64);
        if fault.is_empty() || !fault.is_read_only() || !ctx.same_context(&fault.ctx) {
            return Err(refuse());
        }
        let mut remaining = cycles;
        for (record, map) in records.into_iter().zip(masks) {
            match (record, map) {
                (None, None) => {}
                (Some((log, live)), Some(map))
                    if log <= expected.log_t as usize
                        && (1..=1usize << log).contains(&live)
                        && live <= remaining
                        && map.len() == words
                        && map.is_read_only()
                        && !map.lease.same_claim(&fault.lease)
                        && ctx.same_context(&map.ctx) =>
                {
                    remaining -= live;
                }
                _ => return Err(refuse()),
            }
        }
        if let [Some(load), Some(store)] = masks {
            if load.lease.same_claim(&store.lease) {
                return Err(refuse());
            }
        }
        let ram_lease = match trace.ram_trace() {
            Some(ram) => Some(ram.table().lease.token()),
            None if require_ram_lease => return Err(refuse()),
            None => None,
        };
        let present = masks.map(|map| map.is_some());
        let addresses = masks.map(|map| map.map_or(ptr::null(), DeviceTable::device));
        let fault_address = fault.device();
        let maps = masks.map(|map| map.map(DeviceTable::ordered_fields));
        let index_lease = trace.index().lease.token();
        let words_leases = trace
            .words()
            .iter()
            .map(|word| word.lease.token())
            .collect();
        Ok(Self {
            maps,
            fault: fault.ordered_fields(),
            addresses,
            fault_address,
            present,
            identity: expected,
            invocation,
            records,
            counted_ports: None,
            index_lease,
            words_leases,
            ram_lease,
        })
    }

    pub fn any_present(&self) -> bool {
        self.present[0] || self.present[1]
    }

    pub fn identity(&self) -> HistoryIdentity {
        self.identity
    }

    pub fn invocation(&self) -> u64 {
        self.invocation
    }

    pub fn records(&self) -> [Option<(usize, usize)>; 2] {
        self.records
    }

    pub(crate) fn counted_from(&self, ports: &RamPortEvents) -> bool {
        self.counted_ports
            .as_ref()
            .is_some_and(|source| source.shares_source(ports))
    }

    /// Re-verifies that these crossing maps belong to `ctx`, `trace`, `log_t`,
    /// `expected_invocation`, and the live index, word, and RAM trace leases.
    pub fn matches_trace(
        &self,
        ctx: &ProofContext,
        trace: &ExpandedTrace,
        log_t: usize,
        expected_invocation: u64,
    ) -> bool {
        self.invocation == expected_invocation
            && self.identity.log_t as usize == log_t
            && ctx.same_context(&self.fault.ctx)
            && self
                .maps
                .iter()
                .flatten()
                .all(|table| ctx.same_context(&table.ctx))
            && trace.belongs_to_proof(self.identity.proof)
            && self.index_lease.matches(&trace.index().lease)
            && trace.words().len() == self.words_leases.len()
            && trace
                .words()
                .iter()
                .zip(&self.words_leases)
                .all(|(word, token)| token.matches(&word.lease))
            && self.ram_lease.as_ref().is_none_or(|token| {
                trace
                    .ram_trace()
                    .is_some_and(|ram| token.matches(&ram.table().lease))
            })
    }

    /// Checks that each declared straddle family's `(exponent, live_count)`
    /// matches these maps exactly.
    pub fn matches_records(&self, declared: [Option<(usize, usize)>; 2]) -> bool {
        self.records == declared
    }
}

/// The device `router.slots` producer. Either its fold (see
/// [`RouterSlots::with_fold`]) or the caller must write the folds into
/// [`RouterSlotsTables::fold`], and the caller must upload [`route_weights`]
/// into [`RouterSlotsTables::weight`], before round 0.
pub(crate) struct RouterSlots<'a> {
    core: SlotsCore<'a, &'a DeviceTable<F128>>,
    inputs: Vec<&'a DeviceTable<F128>>,
    gathers: Option<&'a GatherTables>,
}

impl<'a> RouterSlots<'a> {
    /// The tables must occupy pairwise disjoint device ranges.
    pub(crate) fn new(
        plan: &'a RouterSlotsPlan,
        tables: RouterSlotsTables<'a>,
    ) -> Result<Self, ScheduleError> {
        let core = SlotsCore::new(plan, tables.handles())?;
        let inputs = core.tables.all().to_vec();
        Ok(Self {
            core,
            inputs,
            gathers: None,
        })
    }

    /// The producer that folds with `args` on round 0's stream first. The
    /// schedule leases `inputs` with the run's tables, so the fold waits for
    /// their uploads.
    pub(crate) fn with_fold(
        self,
        inputs: FoldInputs<'a>,
        args: FoldArgs,
    ) -> Result<Self, ScheduleError> {
        let fields = FoldProgram::partial_fields(
            args.cycles as usize,
            args.fold_fields as usize,
            args.bytecode_rows as usize,
        );
        let fold_inputs = [inputs.program, inputs.eq, inputs.partials];
        let regions = self
            .inputs
            .iter()
            .copied()
            .chain(fold_inputs)
            .map(Table::region);
        if fields != Some(inputs.partials.len())
            || args.shards as usize != shards(args.cycles as usize)
            || args.partials != inputs.partials.device()
            || inputs.partials.region().read_only
            || !disjoint(regions)
        {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        let core = self.core.with_fold(args)?;
        let mut leased = self.inputs;
        leased.extend(fold_inputs);
        Ok(Self {
            core,
            inputs: leased,
            gathers: self.gathers,
        })
    }

    fn with_gathers(mut self, gathers: Option<&'a GatherTables>) -> Self {
        if let Some(gathers) = gathers {
            self.inputs.extend([&gathers.fields, &gathers.receipt]);
        }
        self.gathers = gathers;
        self
    }

    fn with_crossings(mut self, crossings: Option<&'a CrossingMaps>) -> Self {
        if let Some(crossings) = crossings {
            self.inputs.extend(crossings.maps.iter().flatten());
            self.inputs.push(&crossings.fault);
        }
        self
    }
}

impl Producer for RouterSlots<'_> {
    fn inputs(&self) -> &[&DeviceTable<F128>] {
        &self.inputs
    }

    fn enqueue(&self, step: ProducerStep<'_>) -> Result<(i32, u8), Failure> {
        let Some(gathers) = self.gathers else {
            return self.core.enqueue(&step, &Cuda);
        };
        let plan = self.core.plan;
        let prefix = plan.prefix.ok_or(Failure::TableShape)?;
        let stream = step.destination().1;
        match plan.step_for(step.index(), step.op())? {
            SlotsStep::Round { round } if round < prefix.rounds => {
                let bind = plan.binding::<&DeviceTable<F128>>(&step, round)?;
                let coefficient = step.values(plan.prefix_coefficient()?)?;
                let args = gathers.round(&step, round, bind, coefficient)?;
                let (status, width) = self.core.enqueue(&step, &Cuda)?;
                if status != SUCCESS {
                    return Ok((status, width));
                }
                // SAFETY: the plan checked the output width and round, and
                // the gather arguments use leased tables and prior draws.
                Ok((unsafe { ffi::gather_round(&args, stream) }, width))
            }
            SlotsStep::Exit { first, len, bind } => {
                let coefficient = step.values(plan.prefix_coefficient()?)?;
                let args = gathers.exit(&step, first, len, bind, coefficient)?;
                // SAFETY: the planned absorb bounds the output. The input
                // tables are leased and the bind is the final prefix draw.
                Ok((unsafe { ffi::gather_exit(&args, stream) }, 0))
            }
            _ => self.core.enqueue(&step, &Cuda),
        }
    }
}

/// The tables of the fold besides the run's: the [`FoldProgram::fields`] and
/// the [`FoldProgram::equality`] of `r_1`.
#[derive(Clone, Copy)]
pub(crate) struct FoldInputs<'a> {
    pub(crate) program: &'a DeviceTable<F128>,
    pub(crate) eq: &'a DeviceTable<F128>,
    pub(crate) partials: &'a DeviceTable<F128>,
}

/// The resident inputs of a fold: the expanded trace words and bytecode index,
/// and what the expansion read them from.
pub(crate) struct Resident<'a> {
    words: &'a [DeviceTable<u64>],
    index: &'a DeviceTable<u32>,
    rows: &'a TraceRows,
    constant_suffix: Option<usize>,
}

/// The device addresses of a [`Resident`] that one fold reads.
struct ResidentAddresses {
    words: [*const c_void; MAX_TRACE_WORDS],
    index: *const c_void,
    rows: *const c_void,
}

impl<'a> Resident<'a> {
    /// The inputs of a trace lent by [`CudaSession::with_expanded_trace`].
    pub(crate) fn of(trace: &'a ExpandedTrace) -> Option<Self> {
        Some(Self {
            words: trace.words(),
            index: trace.index(),
            rows: trace.rows()?,
            constant_suffix: trace.constant_suffix(),
        })
    }

    /// The addresses a fold of `program` over `cycles` cycles reads on `ctx`.
    /// Refuses a trace whose tables belong to another proof context, a trace
    /// of another length, layout or bytecode table, and committed rows that
    /// miss a sheet the program reads or lack a matching claim in `ctx`.
    fn addresses(
        &self,
        ctx: &ProofContext,
        program: &FoldProgram,
        cycles: usize,
    ) -> Result<ResidentAddresses, ScheduleError> {
        let refuse = |op| Err(ScheduleError::Unsupported { op_index: 0, op });
        let ours = self.words.iter().all(|word| word.ctx.same_context(ctx));
        if !ours {
            return refuse("a trace of another proof context");
        }
        let sized = self.words.iter().all(|word| word.len() == cycles)
            && (program.trace_words()..=MAX_TRACE_WORDS).contains(&self.words.len());
        if !sized {
            return refuse("a trace of another length or word count");
        }
        let rows = self.rows_address(ctx, program.origin(), program.sheets(), cycles)?;
        let mut words = [ptr::null(); MAX_TRACE_WORDS];
        for (slot, word) in words.iter_mut().zip(self.words) {
            *slot = word.device();
        }
        Ok(ResidentAddresses {
            words,
            index: self.index_address(),
            rows,
        })
    }

    pub(crate) fn index_address(&self) -> *const c_void {
        self.index.device()
    }

    pub(crate) fn rows_address(
        &self,
        ctx: &ProofContext,
        origin: &TraceOrigin,
        sheets: usize,
        cycles: usize,
    ) -> Result<*const c_void, ScheduleError> {
        let refuse = |op| Err(ScheduleError::Unsupported { op_index: 0, op });
        if !self.index.ctx.same_context(ctx) {
            return refuse("a trace of another proof context");
        }
        if self.index.len() != cycles {
            return refuse("a trace of another length or word count");
        }
        if self.rows.origin.layout != origin.layout {
            return refuse("a trace of another layout");
        }
        if self.rows.origin.bytecode != origin.bytecode {
            return refuse("a trace of another bytecode table");
        }
        if !self.rows.claim.belongs_to(ctx.whir_workspace()) {
            return refuse("committed rows without a matching live claim");
        }
        let staged = self.rows.claim.rows();
        let covered = sheets
            .checked_mul(cycles)
            .is_some_and(|read| read <= self.rows.native)
            && self.rows.native <= staged;
        if !covered {
            return refuse("committed rows that miss a sheet the fold reads");
        }
        let Some(offset) = whir::rows_offset(&ctx.device().plan, staged) else {
            return refuse("committed rows the plan does not hold");
        };
        let rows = ctx.device().arena.addr().wrapping_add(offset as usize);
        Ok(ptr::with_exposed_provenance(rows))
    }
}

/// One run's point, output weights and transcript.
#[derive(Clone, Copy)]
pub struct RouterSlotsInputs<'a> {
    pub r_1: &'a [F128],
    pub output_weights: &'a [F128],
    pub start: &'a EndState,
    pub values: &'a Values,
    pub mode: TailMode,
}

/// The schedule, ordered shapes and table capacities of a router batch.
/// The bytecode-dependent fold program can be supplied once the proof starts.
#[derive(Debug)]
pub struct RouterSlotsProgram {
    plan: RouterSlotsPlan,
    shapes: Vec<RouterShape>,
    program_fields: usize,
    layout: RouterSlotsLayout,
    weights: Mutex<RouteWeights>,
    gathers: Option<GatherLayout>,
    lowered: SchedulePlan,
    log_t: usize,
}

impl RouterSlotsProgram {
    /// Declares space for a program of at most `program_fields` fields.
    /// A failed declaration leaves the shape's table requests unchanged.
    pub fn declare(
        shape: &mut Shape,
        schedule: Schedule,
        shapes: &[RouterShape],
        program_fields: usize,
    ) -> Result<Self, ScheduleError> {
        Self::declare_with_gathers(shape, schedule, shapes, program_fields, None)
    }

    /// Declares a prefix batch with room for `prefix_members` gathers and their total gather pairs.
    pub fn declare_prefix(
        shape: &mut Shape,
        schedule: Schedule,
        shapes: &[RouterShape],
        program_fields: usize,
        prefix_members: usize,
        gather_pairs: usize,
    ) -> Result<Self, ScheduleError> {
        Self::declare_with_gathers(
            shape,
            schedule,
            shapes,
            program_fields,
            Some((prefix_members, gather_pairs)),
        )
    }

    fn declare_with_gathers(
        shape: &mut Shape,
        schedule: Schedule,
        shapes: &[RouterShape],
        program_fields: usize,
        gather_prefix: Option<(usize, usize)>,
    ) -> Result<Self, ScheduleError> {
        let plan = match gather_prefix {
            Some((members, _)) => RouterSlotsPlan::new_prefix(&schedule, shapes, members)?,
            None => RouterSlotsPlan::new(&schedule, shapes)?,
        };
        let config = match (plan.prefix, gather_prefix) {
            (Some(prefix), Some((_, pairs))) => Some((prefix, pairs)),
            (None, None) => None,
            _ => return Err(ScheduleError::at(0, Failure::TableShape)),
        };
        let log_t = shape.log_t() as usize;
        let (layout, gathers, lowered) = shape.declaring(|shape| {
            let mut layout = RouterSlotsLayout::declare(shape, &plan, log_t, program_fields)?;
            let gathers = config
                .map(|(prefix, pairs)| GatherLayout::declare(shape, prefix, pairs))
                .transpose()?;
            if let Some(gathers) = &gathers {
                layout.bytes = layout
                    .bytes
                    .checked_add(gathers.bytes())
                    .ok_or(PlanError::Overflow)?;
            }
            let lowered = SchedulePlan::with_fused_grinds(shape, schedule)?;
            Ok::<_, ScheduleError>((layout, gathers, lowered))
        })?;
        Ok(Self {
            weights: Mutex::new(RouteWeights::new(shapes, plan.fold_fields())),
            plan,
            shapes: shapes.to_vec(),
            program_fields,
            layout,
            gathers,
            lowered,
            log_t,
        })
    }

    fn weights(&self, output: &[F128]) -> Option<MutexGuard<'_, RouteWeights>> {
        let mut weights = lock(&self.weights);
        weights.fill(&self.shapes, output)?;
        Some(weights)
    }

    /// The schedule this program runs.
    pub fn schedule(&self) -> &Schedule {
        &self.lowered.schedule
    }

    /// Whether the fold program uses the same ordered shapes and fits.
    pub fn accepts(&self, program: &FoldProgram) -> bool {
        program.shapes() == self.shapes.as_slice()
            && program.fold_fields() == self.plan.fold_fields()
            && program.fields_len() <= self.program_fields
    }

    /// Whether the members fit the declared prefix schedule. Malformed
    /// descriptors for that prefix return a shape error.
    pub fn accepts_prefix(&self, gathers: &[BridgeGatherSpec<'_>]) -> Result<bool, ScheduleError> {
        self.gathers.as_ref().zip(self.plan.prefix).map_or_else(
            || Ok(gathers.is_empty()),
            |(layout, plan)| Ok(layout.accepts(plan, gathers)?.is_some()),
        )
    }

    /// Whether the declared prefix schedule matches a resident prefix batch of
    /// `members` gathers and `shares` exit share fields.
    pub fn accepts_resident_prefix(&self, members: usize, shares: usize) -> bool {
        self.gathers.is_some()
            && self
                .plan
                .prefix
                .is_some_and(|plan| plan.members == members && plan.shares == shares)
    }

    /// The value-independent step map.
    pub fn plan(&self) -> &RouterSlotsPlan {
        &self.plan
    }

    /// The declared tables.
    pub fn layout(&self) -> &RouterSlotsLayout {
        &self.layout
    }

    /// Folds the resident expanded trace and runs this program's schedule.
    /// The only readback is the schedule receipt at the batch boundary.
    ///
    /// The run holds the session's expanded-trace lock until the receipt is
    /// back, so no opening or new WHIR claim can drop the trace or restage the
    /// committed rows while the fold may still read them. Refuses a session
    /// without an expanded trace, a session of another plan, and a trace or
    /// committed rows that do not match the program (see [`Resident`]) before
    /// any upload or launch. Calling this from a
    /// [`CudaSession::with_expanded_trace`] reader deadlocks.
    pub fn run(
        &self,
        session: &CudaSession<'_>,
        program: &FoldProgram,
        call: RouterSlotsInputs<'_>,
    ) -> Result<Run, ScheduleError> {
        self.run_prefix(session, program, call, &[])
            .map(|(run, _)| run)
    }

    /// Runs a standalone batch with a hosted prefix and reads each member's
    /// unweighted final claim in queue order at the batch boundary.
    pub fn run_prefix(
        &self,
        session: &CudaSession<'_>,
        program: &FoldProgram,
        call: RouterSlotsInputs<'_>,
        gathers: &[BridgeGatherSpec<'_>],
    ) -> Result<(Run, Vec<F128>), ScheduleError> {
        if !self.accepts(program) {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        session
            .with_expanded_trace(|trace| {
                self.run_resident(session.context(), trace, program, call, gathers)
            })
            .unwrap_or(Err(MISSING_EXPANSION))
    }

    /// Runs with the caller holding the expansion lock through the receipt.
    pub(crate) fn run_resident(
        &self,
        ctx: &ProofContext,
        trace: &ExpandedTrace,
        program: &FoldProgram,
        call: RouterSlotsInputs<'_>,
        gathers: &[BridgeGatherSpec<'_>],
    ) -> Result<(Run, Vec<F128>), ScheduleError> {
        self.run_resident_with_crossings(ctx, trace, program, call, gathers, None)
    }

    /// Streams `gathers` directly into this program's declared prefix table
    /// without materializing an intermediate host buffer, returning
    /// `(fields, plan)` ready for [`crate::CudaSession::publish_resident_prefix`].
    pub(crate) fn stage_prefix_table(
        &self,
        ctx: &ProofContext,
        gathers: &[BridgeGatherSpec<'_>],
    ) -> Result<(DeviceTable<F128>, ResidentGatherPlan), ScheduleError> {
        let Some((plan, layout)) = self.plan.prefix.zip(self.gathers.as_ref()) else {
            return Err(ScheduleError::at(0, Failure::TableShape));
        };
        layout.stage_resident(ctx, plan, gathers)
    }

    /// Runs with optional validated Z2 crossing maps bound into Variant's fold,
    /// verifying `maps` against the independently reserved `expected_invocation`.
    pub(crate) fn run_resident_with_crossings(
        &self,
        ctx: &ProofContext,
        trace: &ExpandedTrace,
        program: &FoldProgram,
        call: RouterSlotsInputs<'_>,
        gathers: &[BridgeGatherSpec<'_>],
        crossings: Option<(&CrossingMaps, u64)>,
    ) -> Result<(Run, Vec<F128>), ScheduleError> {
        self.run_resident_input(
            ctx,
            trace,
            program,
            call,
            (PrefixInput::Host(gathers), crossings),
            || {},
        )
    }

    /// Runs with pre-built device-resident prefix pairs and optional Z2 crossing
    /// maps (zero host gather upload), verifying `maps` against the independently
    /// reserved `expected_invocation`.
    pub fn run_resident_prefix(
        &self,
        ctx: &ProofContext,
        trace: &ExpandedTrace,
        program: &FoldProgram,
        call: RouterSlotsInputs<'_>,
        resident_pairs: (DeviceTable<F128>, &ResidentGatherPlan),
        crossings: Option<(&CrossingMaps, u64)>,
    ) -> Result<(Run, Vec<F128>), ScheduleError> {
        self.run_resident_input(
            ctx,
            trace,
            program,
            call,
            (
                PrefixInput::Bound(resident_pairs.0, resident_pairs.1),
                crossings,
            ),
            || {},
        )
    }

    pub(crate) fn run_resident_input(
        &self,
        ctx: &ProofContext,
        trace: &ExpandedTrace,
        program: &FoldProgram,
        call: RouterSlotsInputs<'_>,
        (prefix, crossings): (PrefixInput<'_>, Option<(&CrossingMaps, u64)>),
        prepare: impl FnOnce(),
    ) -> Result<(Run, Vec<F128>), ScheduleError> {
        let _span = tracing::info_span!("cuda.router.slots").entered();
        if !self.accepts(program) {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        let maps = match crossings {
            Some((maps, expected_invocation)) => {
                if !maps.matches_trace(ctx, trace, self.log_t, expected_invocation) {
                    return Err(ScheduleError::at(0, Failure::TableShape));
                }
                Some(maps)
            }
            None => None,
        };
        let resident = Resident::of(trace).ok_or(MISSING_EXPANSION)?;
        self.run_on(ctx, &resident, program, &call, (prefix, maps), prepare)
    }

    /// Runs the batch over `resident` on `ctx`. Every check and blocking
    /// upload comes before the schedule submits, and the fold enqueues inside
    /// that submission, so no host copy waits for it.
    fn run_on(
        &self,
        ctx: &ProofContext,
        resident: &Resident<'_>,
        fold_program: &FoldProgram,
        call: &RouterSlotsInputs<'_>,
        (prefix, crossings): (PrefixInput<'_>, Option<&CrossingMaps>),
        prepare: impl FnOnce(),
    ) -> Result<(Run, Vec<F128>), ScheduleError> {
        let shape_error = || ScheduleError::at(0, Failure::TableShape);
        let [fold_id, fold_half, weight, weight_half, scratch, eq, program] = self.layout.tables;
        if fold_id.plan != ctx.device().plan.id {
            return Err(ScheduleError::Unsupported {
                op_index: 0,
                op: "a proof context of another plan",
            });
        }
        let weights = tracing::info_span!("rv64i.router.slots.weights")
            .in_scope(|| self.weights(call.output_weights))
            .filter(|_| call.r_1.len() == self.log_t)
            .ok_or_else(shape_error)?;
        let cycles = 1_usize << self.log_t;
        let trace = resident.addresses(ctx, fold_program, cycles)?;
        let partial_fields = FoldProgram::partial_fields(
            cycles,
            self.plan.fold_fields(),
            fold_program.bytecode_rows(),
        )
        .ok_or_else(shape_error)?;
        let uploaded = {
            let _span = tracing::info_span!("cuda.router.slots.upload").entered();
            let gathers = match (self.gathers.as_ref().zip(self.plan.prefix), prefix) {
                (Some((layout, plan)), PrefixInput::Host(gathers)) => {
                    Some(layout.prepare(ctx, plan, gathers)?)
                }
                (Some((layout, plan)), PrefixInput::Resident(tables)) => {
                    Some(layout.prepare_resident(ctx, plan, tables)?)
                }
                (Some((layout, plan)), PrefixInput::Bound(fields, resident_plan)) => {
                    Some(layout.bind_resident(ctx, plan, fields, resident_plan)?)
                }
                (None, PrefixInput::Host([])) => None,
                _ => return Err(shape_error()),
            };
            let prepared = self.lowered.prepare(ctx)?;
            let (fields, half) = (self.plan.fold_fields(), self.plan.half_fields());
            let tables = [
                ctx.reserve(fold_id, fields)?,
                ctx.reserve(fold_half, half)?,
                {
                    let table = DeviceTable::from_host(ctx, weight, &weights.fields)?;
                    drop(weights);
                    table
                },
                ctx.reserve(weight_half, half)?,
                ctx.reserve(scratch, SCRATCH_FIELDS)?,
                DeviceTable::from_host(ctx, eq, &FoldProgram::equality(call.r_1))?,
                match &resident.rows.stream {
                    Some(cache) => cache.fields(
                        ctx,
                        program,
                        fold_program.fields_len(),
                        fold_program.packed_fields(),
                    )?,
                    None => DeviceTable::from_host(ctx, program, fold_program.packed_fields())?,
                },
            ];
            let partials = ctx.reserve(self.layout.partials, partial_fields)?;
            (prepared, tables, partials, gathers)
        };
        let (
            prepared,
            [fold, fold_half, weight, weight_half, scratch, eq, program],
            partials,
            gathers,
        ) = uploaded;
        let args = fold_program
            .args(Addresses {
                words: trace.words,
                index: trace.index,
                rows: trace.rows,
                program: program.device(),
                eq: eq.device(),
                fold: fold.device(),
                partials: partials.device(),
                counter: counter(scratch.device()),
                cycles,
                constant_suffix: resident.constant_suffix,
                crossings_bound: crossings.is_some(),
                crossings: crossings.map_or([ptr::null(); 2], |c| c.addresses),
                history_fault: crossings.map_or(ptr::null(), |c| c.fault_address),
            })
            .ok_or_else(shape_error)?;
        let tables = RouterSlotsTables {
            fold: &fold,
            fold_half: &fold_half,
            weight: &weight,
            weight_half: &weight_half,
            scratch: &scratch,
        };
        let inputs = FoldInputs {
            program: &program,
            eq: &eq,
            partials: &partials,
        };
        let producer = RouterSlots::new(&self.plan, tables)?
            .with_fold(inputs, args)?
            .with_gathers(gathers.as_ref())
            .with_crossings(crossings);
        let result = tracing::info_span!("cuda.router.slots.schedule").in_scope(|| {
            let pending = prepared.submit_async(call.start, call.values, &producer, call.mode)?;
            prepare();
            pending.finish()
        });
        if result.is_err() {
            // A per-round submission can fail after it enqueues the fold.
            let _ = ctx.sync();
        }
        let run = result?;
        let finals = gathers
            .as_ref()
            .map(GatherTables::output)
            .transpose()?
            .unwrap_or_default();
        Ok((run, finals))
    }
}

pub(crate) enum PrefixInput<'a> {
    Host(&'a [BridgeGatherSpec<'a>]),
    Resident(&'a ResidentPrefixTables),
    Bound(DeviceTable<F128>, &'a ResidentGatherPlan),
}

/// A router batch declared together with its bytecode-dependent program.
#[derive(Debug)]
pub struct RouterSlotsJob {
    runtime: RouterSlotsProgram,
    program: FoldProgram,
}

impl RouterSlotsJob {
    /// Declares and binds a fold program to a schedule and ordered shapes.
    pub fn declare(
        shape: &mut Shape,
        schedule: Schedule,
        shapes: &[RouterShape],
        program: FoldProgram,
    ) -> Result<Self, ScheduleError> {
        if program.shapes() != shapes {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        let runtime = RouterSlotsProgram::declare(shape, schedule, shapes, program.fields_len())?;
        Ok(Self { runtime, program })
    }

    pub fn plan(&self) -> &RouterSlotsPlan {
        self.runtime.plan()
    }

    pub fn layout(&self) -> &RouterSlotsLayout {
        self.runtime.layout()
    }

    /// Folds the session's resident trace and runs the declared schedule.
    /// Holds the expanded trace through the receipt readback. Calling this
    /// from a `CudaSession::with_expanded_trace` reader deadlocks.
    pub fn run(
        &self,
        session: &CudaSession<'_>,
        r_1: &[F128],
        output_weights: &[F128],
        start: &EndState,
        values: &Values,
        mode: TailMode,
    ) -> Result<Run, ScheduleError> {
        self.runtime.run(
            session,
            &self.program,
            RouterSlotsInputs {
                r_1,
                output_weights,
                start,
                values,
                mode,
            },
        )
    }
}

/// The block counter inside a scratch table.
fn counter(scratch: *const c_void) -> *const c_void {
    scratch.wrapping_byte_add((SCRATCH_FIELDS - 1) * size_of::<F128>())
}

/// The engine's tables in a [`Shape`]'s plan, all live at ROUTER_SLOTS only.
#[derive(Debug)]
pub struct RouterSlotsLayout {
    /// Fold, fold half, weight, weight half, scratch, equality, program.
    pub tables: [TableId<F128>; 7],
    partials: TableId<F128>,
    bytes: u64,
}

impl RouterSlotsLayout {
    /// Declares the tables of `plan` at `2^log_t` cycles with a program of
    /// `program` fields ([`FoldProgram::fields_len`]). Refuses a cycle count
    /// past the kernels' `u32` bound before any declaration, and withdraws
    /// the tables it declared when a later one fails.
    pub fn declare(
        shape: &mut Shape,
        plan: &RouterSlotsPlan,
        log_t: usize,
        program: usize,
    ) -> Result<Self, PlanError> {
        let cycles = u32::try_from(log_t)
            .ok()
            .and_then(|bits| 1_u32.checked_shl(bits))
            .ok_or(PlanError::Overflow)? as usize;
        let lens = [
            plan.fold_fields(),
            plan.half_fields(),
            plan.fold_fields(),
            plan.half_fields(),
            SCRATCH_FIELDS,
            FoldProgram::equality_len(cycles),
            program,
        ];
        let partial_fields =
            FoldProgram::partial_fields(cycles, plan.fold_fields(), FoldProgram::max_rows(program))
                .ok_or(PlanError::Overflow)?;
        let (tables, partials, bytes) = shape.declaring(|shape| {
            let tables = lens
                .iter()
                .enumerate()
                .map(|(index, &len)| {
                    let live = ROUTER_SLOTS..=ROUTER_SLOTS;
                    if index == lens.len() - 1 {
                        shape.static_input(StaticInput::Router, len, live)
                    } else {
                        shape.table::<F128>(len, live)
                    }
                })
                .collect::<Result<Vec<_>, _>>()?;
            let partials = shape.table::<F128>(partial_fields, ROUTER_SLOTS..=ROUTER_SLOTS)?;
            let bytes = lens
                .iter()
                .try_fold(partial_fields, |sum, &len| sum.checked_add(len))
                .and_then(|fields| fields.checked_mul(size_of::<F128>()))
                .and_then(|bytes| u64::try_from(bytes).ok())
                .ok_or(PlanError::Overflow)?;
            let tables = tables.try_into().map_err(|_| PlanError::Overflow)?;
            Ok::<_, PlanError>((tables, partials, bytes))
        })?;
        Ok(Self {
            tables,
            partials,
            bytes,
        })
    }

    /// The bytes of every table.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}

#[cfg(feature = "cuda")]
mod ffi {
    use super::{
        FoldArgs, GatherExit, GatherRound, Handle, RoundArgs, Status, TerminalArgs, SUCCESS,
    };

    mod raw {
        use super::{FoldArgs, GatherExit, GatherRound, Handle, RoundArgs, Status, TerminalArgs};
        extern "C" {
            pub(super) fn bjg_router_slots_fold(args: *const FoldArgs, stream: Handle) -> Status;
            pub(super) fn bjg_router_slots_fold_statics(
                args: *const FoldArgs,
                stream: Handle,
            ) -> Status;
            pub(super) fn bjg_router_slots_fold_merge(
                args: *const FoldArgs,
                stream: Handle,
            ) -> Status;
            pub(super) fn bjg_router_slots_round(args: *const RoundArgs, stream: Handle) -> Status;
            pub(super) fn bjg_router_slots_gather_round(
                args: *const GatherRound,
                stream: Handle,
            ) -> Status;
            pub(super) fn bjg_router_slots_gather_exit(
                args: *const GatherExit,
                stream: Handle,
            ) -> Status;
            pub(super) fn bjg_router_slots_terminal(
                args: *const TerminalArgs,
                stream: Handle,
            ) -> Status;
        }
    }

    /// # Safety
    /// As for [`super::Kernels::launch`].
    pub(super) unsafe fn fold(args: &FoldArgs, stream: Handle) -> Status {
        crate::device::telemetry::called("bjg_router_slots_fold");
        // SAFETY: forwarded from the caller.
        let status = unsafe { raw::bjg_router_slots_fold(args, stream) };
        if status != SUCCESS {
            return status;
        }
        crate::device::telemetry::called("bjg_router_slots_fold_statics");
        // SAFETY: the same tables are leased on the same stream.
        let status = unsafe { raw::bjg_router_slots_fold_statics(args, stream) };
        if status != SUCCESS {
            return status;
        }
        crate::device::telemetry::called("bjg_router_slots_fold_merge");
        // SAFETY: the same tables are leased on the same stream.
        unsafe { raw::bjg_router_slots_fold_merge(args, stream) }
    }

    /// # Safety
    /// As for [`super::Kernels::launch`].
    pub(super) unsafe fn round(args: &RoundArgs, stream: Handle) -> Status {
        crate::device::telemetry::called("bjg_router_slots_round");
        // SAFETY: forwarded from the caller.
        unsafe { raw::bjg_router_slots_round(args, stream) }
    }

    pub(super) unsafe fn gather_round(args: &GatherRound, stream: Handle) -> Status {
        crate::device::telemetry::called("bjg_router_slots_gather_round");
        // SAFETY: forwarded from the caller.
        unsafe { raw::bjg_router_slots_gather_round(args, stream) }
    }

    pub(super) unsafe fn gather_exit(args: &GatherExit, stream: Handle) -> Status {
        crate::device::telemetry::called("bjg_router_slots_gather_exit");
        // SAFETY: forwarded from the caller.
        unsafe { raw::bjg_router_slots_gather_exit(args, stream) }
    }

    /// # Safety
    /// As for [`super::Kernels::launch`].
    pub(super) unsafe fn terminal(args: &TerminalArgs, stream: Handle) -> Status {
        crate::device::telemetry::called("bjg_router_slots_terminal");
        // SAFETY: forwarded from the caller.
        unsafe { raw::bjg_router_slots_terminal(args, stream) }
    }
}

#[cfg(not(feature = "cuda"))]
mod ffi {
    use super::{FoldArgs, GatherExit, GatherRound, Handle, RoundArgs, Status, TerminalArgs};
    use crate::device::ffi::ERROR_NO_DEVICE;

    pub(super) unsafe fn fold(_: &FoldArgs, _: Handle) -> Status {
        ERROR_NO_DEVICE
    }

    pub(super) unsafe fn round(_: &RoundArgs, _: Handle) -> Status {
        ERROR_NO_DEVICE
    }

    pub(super) unsafe fn gather_round(_: &GatherRound, _: Handle) -> Status {
        ERROR_NO_DEVICE
    }

    pub(super) unsafe fn gather_exit(_: &GatherExit, _: Handle) -> Status {
        ERROR_NO_DEVICE
    }

    pub(super) unsafe fn terminal(_: &TerminalArgs, _: Handle) -> Status {
        ERROR_NO_DEVICE
    }
}
