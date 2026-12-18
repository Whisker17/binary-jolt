//! The folded `router.cycles` producer over `cuda/device/router_cycles.cu`: the
//! five native weighted members (variant, the two triples, memory and branch)
//! read the words, bytecode index, and selectors of an
//! [`ExpandedTrace`](crate::device::ExpandedTrace). The schedule combines their
//! rounds with registered hosted producers before drawing each challenge.
//! The final openings use the same device draws and travel in the batch receipt.
//!
//! Early rounds lift the sources and gather selectors directly from the trace.
//! The last such round writes bank `a`. Later rounds bind the bank they read
//! into the other one. Resident inputs materialize one round earlier than
//! standalone inputs with provisioned packed digits.
//!
//! [`RouterCyclesLayout`] binds the validated schedule to its lowering and
//! declares the run's tables; [`RouterCyclesLayout::prepare`] uploads them
//! into a [`RouterCycles`] unit that owns them and borrows the expanded trace,
//! so a run always pairs the producer with its own commands, coefficients,
//! claims and tables, and no unit outlives
//! [`CudaSession::with_expanded_trace`](crate::CudaSession::with_expanded_trace).

pub mod bridge;
pub(crate) mod hosted;
pub use hosted::{HostedCyclesCapacity, HostedCyclesProgram};
mod image;
#[cfg(test)]
mod model;
#[cfg(test)]
mod tests;

use std::ffi::c_void;
use std::mem::size_of;
use std::ops::{Range, RangeInclusive};

use binary_jolt_arith::straddle::Family;
use binary_jolt_arith::LOG_T_MAX;
use binary_jolt_transcript::schedule::{
    BatchClaim, EndState, Failure, FieldSource, Op, RoundEncoding, RoundForm, Run, Schedule, Values,
};
use binary_jolt_verifier::public::routes::{Factor, SourceWord};
use jolt_field::{Field, F128};

use self::hosted::HostedCycles;
pub use self::image::{
    digit_words, ImageError, ImageShape, RouterCyclesImage, FACTORS, MAX_DIGITS, MAX_WORDS, SHAPES,
};
pub(crate) use self::image::{ImageArgs, ResidentProgram};
use self::state::FIELDS;
use super::compile::{Step, FIELDS as SCHEDULE_FIELDS};
use super::outer::{equality, Region, Slots, Table};
use super::router_slots::{CrossingMaps, Resident, SelectorProgram};
use super::{PreparedSchedule, Producer, ProducerStep, ScheduleError, SchedulePlan, TailMode};
pub(crate) use crate::device::budget::ROUTER_CYCLES;
use crate::device::ffi::{Handle, Status, SUCCESS};
use crate::device::{
    DeviceTable, ExpandedTrace, GpuError, ProofContext, Shape, StreamInputs, TableId,
};

/// Last round that can lift from the trace words rather than read a bank.
pub const DECODED_ROUNDS: usize = 3;
const RESIDENT_DECODED_ROUND: usize = 2;
/// Degree of a round message: a quartic product times the equality factor.
pub const DEGREE: usize = 5;
/// Bank columns: the sources, the selector factors and the additive column.
pub const COLUMNS: usize = SHAPES + FACTORS + 1;
/// Block partials one round may write, as in `cuda/device/router_cycles.cu`.
pub const MAX_BLOCKS: usize = 4096;
/// Threads per block of the round kernels.
const THREADS: u64 = 128;
/// Native reply, one partial lane each: `[q(0), leading, q(α), q(α + 1), q(1)]`.
const REPLY: usize = 5;
const ENDPOINT_WORDS: usize = MAX_WORDS + 4;
pub(crate) const SCANNED_FIELDS: usize = ENDPOINT_WORDS + 3;
const OPENINGS_PER_OP: usize = 32;
const FACTOR_CACHE_LEN: usize = 257;

/// A field emitted by the canonical cycle schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouterCyclesOpening {
    Word(SourceWord),
    Factor(Factor),
    VariantBits,
    Exit,
    Advice,
    StraddleCount(Family),
    Hosted,
}

/// Fields of the run state, as `cuda/device/router_cycles.cu` lays it out.
pub mod state {
    use super::{FACTORS, FACTOR_CACHE_LEN, MAX_BLOCKS, REPLY};
    /// Per-factor coefficient scale, then its inverse.
    pub const SCALE: usize = 0;
    pub const INVERSE: usize = 8;
    /// The additive column's scale and inverse.
    pub const ADDITIVE: usize = 16;
    /// Bit `r` of the low limb marks role `r` active.
    pub const ACTIVE: usize = 18;
    /// The running equality scalar and native claim.
    pub const SCALAR: usize = 19;
    pub const CLAIM: usize = 20;
    /// The previous native message, six coefficients.
    pub const MESSAGE: usize = 21;
    /// Block partials, [`REPLY`] per block.
    pub const PARTIALS: usize = MESSAGE + 6;
    /// Scaled factor tables that fit the per-factor cache.
    pub const FACTOR_CACHE: usize = PARTIALS + REPLY * MAX_BLOCKS;
    /// Every field a run writes.
    pub const FIELDS: usize = FACTOR_CACHE + FACTORS * FACTOR_CACHE_LEN;
}

/// What the folded producer does at one scheduled op.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouterCyclesStep {
    /// Round `round`, which binds draw `bind` (the previous round's challenge).
    Round { round: usize, bind: Option<usize> },
    /// Terminal outputs `first..first + len` at the slots of the absorb, bound
    /// with draw `bind`.
    Terminal {
        first: usize,
        len: usize,
        bind: usize,
    },
}

/// The value-independent map from `router.cycles` schedule ops to folded steps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RouterCyclesPlan {
    log_t: usize,
    claim: BatchClaim,
    /// Draws before round 0; round `k` holds `start + k` draws.
    start: usize,
    coefficients: Vec<usize>,
    members: [usize; SHAPES],
    openings: Option<Vec<RouterCyclesOpening>>,
    additive: bool,
    steps: Vec<(usize, RouterCyclesStep)>,
    ops: Vec<Op>,
}

impl RouterCyclesPlan {
    /// Checks that `schedule` is the `router.cycles` batch at `log_t` and reads
    /// its member coefficients from the schedule's [`BatchClaim`], which holds
    /// exactly [`SHAPES`] coefficient slots that weight the native members in
    /// shape order. Every coefficient slot must be drawn before round 0 and no
    /// input claim slot may be, round `k` is a private round of degree
    /// [`DEGREE`] and follows exactly `k` draws after round 0's, and the
    /// computed absorbs carry the terminal outputs after the last round's draw.
    /// Fails closed on any other shape, including ops other than labels,
    /// absorbs, digests, rounds, round grinds and squeezes. Round grinds have
    /// the preceding round's nonce index and follow that round immediately.
    pub fn new(schedule: &Schedule, log_t: usize, additive: bool) -> Result<Self, ScheduleError> {
        if schedule.batch_claim().map(|c| c.coefficients.len) != Some(SHAPES as u32) {
            return Err(ScheduleError::at(schedule.ops().len(), Failure::TableShape));
        }
        Self::build(schedule, log_t, additive, std::array::from_fn(|i| i), None)
    }

    fn build(
        schedule: &Schedule,
        log_t: usize,
        additive: bool,
        members: [usize; SHAPES],
        openings: Option<&[RouterCyclesOpening]>,
    ) -> Result<Self, ScheduleError> {
        let refuse = || ScheduleError::at(schedule.ops().len(), Failure::TableShape);
        if !(1..=usize::from(LOG_T_MAX)).contains(&log_t) {
            return Err(refuse());
        }
        let claim = schedule
            .batch_claim()
            .filter(|claim| claim.coefficients.len == claim.inputs.len)
            .ok_or_else(refuse)?;
        if members.iter().enumerate().any(|(i, &member)| {
            member >= claim.inputs.len as usize || members[..i].contains(&member)
        }) {
            return Err(refuse());
        }
        let range_end = |start: u32, len| start.checked_add(len).ok_or_else(refuse);
        let inputs_end = range_end(claim.inputs.start, claim.inputs.len)?;
        let coefficients_end = range_end(claim.coefficients.start, claim.coefficients.len)?;
        // Lowering stores each draw after the schedule header and declared fields.
        let max_draws = (u32::MAX - SCHEDULE_FIELDS)
            .checked_sub(schedule.slot_counts().0)
            .ok_or_else(refuse)? as usize;
        let outputs_total = openings.map_or(SHAPES + FACTORS + usize::from(additive), <[_]>::len);
        let (mut draws, mut rounds, mut outputs) = (0_usize, 0, 0);
        let mut previous_round = None;
        let mut first = None;
        let mut coefficients = vec![None; claim.coefficients.len as usize];
        let mut planned = Vec::with_capacity(log_t + outputs_total);
        for (index, op) in schedule.ops().iter().copied().enumerate() {
            let error = || ScheduleError::at(index, Failure::TableShape);
            let shape = |ok: bool| ok.then_some(()).ok_or_else(error);
            let expected_draws = |start: usize| start.checked_add(rounds) == Some(draws);
            let step = match op {
                Op::Squeeze { into } if into.len != 0 => {
                    let next = draws
                        .checked_add(into.len as usize)
                        .filter(|&total| total <= max_draws)
                        .ok_or_else(error)?;
                    if first.is_none() {
                        let range = into.start..range_end(into.start, into.len)?;
                        shape(range.end <= claim.inputs.start || inputs_end <= range.start)?;
                        // The interpreter reads the latest draw into each coefficient slot.
                        for (position, slot) in coefficients
                            .iter_mut()
                            .zip(claim.coefficients.start..coefficients_end)
                        {
                            if range.contains(&slot) {
                                *position = Some(
                                    draws
                                        .checked_add((slot - range.start) as usize)
                                        .ok_or_else(error)?,
                                );
                            }
                        }
                    }
                    draws = next;
                    continue;
                }
                Op::AbsorbRound {
                    round,
                    form,
                    encoding,
                } => {
                    let start = *first.get_or_insert(draws);
                    shape(
                        matches!(form, RoundForm::Plain { degree: DEGREE })
                            && matches!(encoding, RoundEncoding::Private)
                            && round as usize == rounds
                            && rounds < log_t
                            && expected_draws(start),
                    )?;
                    let step = RouterCyclesStep::Round {
                        round: rounds,
                        bind: rounds.checked_sub(1).map(|_| draws - 1),
                    };
                    rounds += 1;
                    previous_round = Some(index);
                    step
                }
                Op::Grind { nonce, .. } => {
                    shape(
                        previous_round.is_some_and(|round_op| round_op + 1 == index)
                            && (nonce as usize).checked_add(1) == Some(rounds),
                    )?;
                    continue;
                }
                Op::Absorb {
                    values,
                    source: FieldSource::Computed,
                    ..
                } if values.len != 0 => {
                    let len = values.len as usize;
                    shape(
                        rounds == log_t
                            && first.is_some_and(expected_draws)
                            && len <= OPENINGS_PER_OP
                            && len <= outputs_total - outputs,
                    )?;
                    let step = RouterCyclesStep::Terminal {
                        first: outputs,
                        len,
                        bind: draws - 1,
                    };
                    outputs += len;
                    step
                }
                Op::Label(_) | Op::Absorb { .. } | Op::AbsorbDigest { .. } | Op::Squeeze { .. } => {
                    continue;
                }
                _ => return Err(error()),
            };
            planned.push(((index, step), op));
        }
        if rounds != log_t || outputs != outputs_total {
            return Err(refuse());
        }
        let start = first.ok_or_else(refuse)?;
        let coefficients = coefficients
            .into_iter()
            .collect::<Option<_>>()
            .ok_or_else(refuse)?;
        let (steps, ops) = planned.into_iter().unzip();
        Ok(Self {
            log_t,
            claim,
            start,
            coefficients,
            members,
            openings: openings.map(<[_]>::to_vec),
            additive,
            steps,
            ops,
        })
    }

    /// The member claims and coefficients the schedule opens its batch with.
    pub fn batch_claim(&self) -> BatchClaim {
        self.claim
    }

    /// The fields of the public table: `r_cycle`, the member claims, then
    /// [`Self::cycle_equality`].
    fn public_fields(&self) -> usize {
        let equality: usize = (0..self.log_t)
            .map(|round| {
                let bits = self.log_t - round - 1;
                (1 << (bits / 2)) + (1 << (bits - bits / 2))
            })
            .sum();
        self.log_t + SHAPES + equality
    }

    /// Kernel launches the producer enqueues over the batch: a configure
    /// launch, a native and a finish launch per round, and one launch per
    /// terminal absorb.
    pub fn producer_launches(&self) -> usize {
        (self.steps.iter())
            .map(|&(_, step)| match step {
                RouterCyclesStep::Round { round, .. } => 2 + usize::from(round == 0),
                RouterCyclesStep::Terminal { first, .. } => {
                    1 + 3 * usize::from(first == 0 && self.openings.is_some())
                }
            })
            .sum()
    }

    pub fn log_t(&self) -> usize {
        self.log_t
    }

    /// The folded step at schedule op `index`, provided the lowered schedule
    /// holds the same op there.
    pub fn step_for(&self, index: usize, op: Op) -> Result<RouterCyclesStep, Failure> {
        let at = self
            .steps
            .binary_search_by_key(&index, |(op, _)| *op)
            .map_err(|_| Failure::Sink)?;
        match (self.steps.get(at), self.ops.get(at)) {
            (Some(&(_, step)), Some(&planned)) if planned == op => Ok(step),
            _ => Err(Failure::TableShape),
        }
    }

    pub(crate) fn coefficient_draw(&self, member: usize) -> Option<usize> {
        self.coefficients.get(member).copied()
    }

    pub(crate) fn first_round_draw(&self) -> usize {
        self.start
    }

    /// The draws the schedule has taken when it reaches `step`.
    pub fn draws_at(&self, step: RouterCyclesStep) -> usize {
        match step {
            RouterCyclesStep::Round { round, .. } => self.start + round,
            RouterCyclesStep::Terminal { .. } => self.start + self.log_t,
        }
    }

    /// Each scheduled op with its folded step, in op order.
    pub fn steps(&self) -> &[(usize, RouterCyclesStep)] {
        &self.steps
    }

    /// The first round that writes a bank: the last decoded round.
    pub fn first_write(&self) -> usize {
        let last = if self.openings.is_some() {
            RESIDENT_DECODED_ROUND
        } else {
            DECODED_ROUNDS
        };
        last.min(self.log_t - 1)
    }

    /// Fields per column of banks `a` and `b`.
    pub fn bank_fields(&self) -> [usize; 2] {
        bank_fields_at(self.log_t, self.first_write())
    }

    /// Whether round `round` writes bank `a`; rounds before the first write
    /// write nothing.
    fn writes_a(&self, round: usize) -> bool {
        (round - self.first_write()).is_multiple_of(2)
    }

    /// The low and high suffix-equality halves of each round, concatenated:
    /// round `k` weights pair `i` by `eq(r_cycle[k + 1..], i)`.
    pub fn cycle_equality(&self, r_cycle: &[F128]) -> Option<Vec<F128>> {
        (r_cycle.len() == self.log_t).then_some(())?;
        let mut table = Vec::new();
        for round in 0..self.log_t {
            let suffix = &r_cycle[round + 1..];
            let (lo, hi) = suffix.split_at(suffix.len() / 2);
            table.extend(equality(lo));
            table.extend(equality(hi));
        }
        Some(table)
    }

    /// Each round's `(lo_offset, lo_bits, hi_offset)` in [`Self::cycle_equality`].
    pub fn cycle_windows(&self) -> Vec<[usize; 3]> {
        let mut offset = 0;
        (0..self.log_t)
            .map(|round| {
                let bits = self.log_t - round - 1;
                let (lo_bits, hi_bits) = (bits / 2, bits - bits / 2);
                let window = [offset, lo_bits, offset + (1 << lo_bits)];
                offset += (1 << lo_bits) + (1 << hi_bits);
                window
            })
            .collect()
    }
}

/// Fields per column of banks `a` and `b` at `log_t`: the last decoded round
/// writes `a` with its pairs' halves, the next round `b` at half that.
pub fn bank_fields(log_t: usize) -> [usize; 2] {
    let first = DECODED_ROUNDS.min(log_t.saturating_sub(1));
    bank_fields_at(log_t, first)
}

fn bank_fields_at(log_t: usize, first: usize) -> [usize; 2] {
    let a = (1_usize << log_t.min(usize::BITS as usize - 1)) >> first;
    [a.max(2), (a / 2).max(2)]
}

/// Bytes of both banks at `log_t`, all [`COLUMNS`] columns, saturated at
/// `u64::MAX` if the extent exceeds it.
pub fn bank_bytes(log_t: usize) -> u64 {
    let [a, b] = bank_fields(log_t);
    ((a + b) as u64).saturating_mul((COLUMNS * size_of::<F128>()) as u64)
}

/// A device range of a non-field table: its address and its element count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Raw {
    pub(crate) address: usize,
    pub(crate) len: usize,
}

impl<T> From<&DeviceTable<T>> for Raw {
    fn from(table: &DeviceTable<T>) -> Self {
        Self {
            address: table.device().addr(),
            len: table.len(),
        }
    }
}

/// The resolved regions of a run's tables: the trace words, the index, the
/// digits and flags, and the field tables.
#[derive(Clone, Debug)]
pub(crate) struct Regions<T> {
    pub(crate) words: Vec<Raw>,
    pub(crate) index: Raw,
    pub(crate) digits: Option<Raw>,
    pub(crate) flags: Option<Raw>,
    pub(crate) image: T,
    pub(crate) public: T,
    pub(crate) banks: [T; 2],
    pub(crate) state: T,
    pub(crate) endpoint: Option<T>,
    pub(crate) resident: Option<RouterCyclesResident>,
}

impl<T: Table> Regions<T> {
    fn fields(&self) -> impl Iterator<Item = T> + '_ {
        [
            self.image,
            self.public,
            self.banks[0],
            self.banks[1],
            self.state,
        ]
        .into_iter()
        .chain(self.endpoint)
    }
}

/// `RcRoundArgs` in `cuda/device/router_cycles.cu`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct RoundArgs {
    pub words: [u64; MAX_WORDS],
    pub index: u64,
    pub digits: u64,
    pub flags: u64,
    pub rows: u64,
    pub cycles: u64,
    pub image: u64,
    pub state: u64,
    pub eq: u64,
    pub read: u64,
    pub write: u64,
    pub r_cycle: u64,
    pub draws: [u64; DECODED_ROUNDS],
    pub pairs: u64,
    pub prefix_pairs: u64,
    pub read_last: u64,
    pub read_stride: u64,
    pub write_stride: u64,
    pub lo_offset: u64,
    pub hi_offset: u64,
    pub crossings: [u64; 2],
    pub history_fault: u64,
    pub lo_bits: u32,
    pub bound: u32,
    pub decoded: u32,
    pub blocks: u32,
    pub layout: ImageArgs,
}

const _: () = assert!(size_of::<RoundArgs>() == 32 * 8 + 4 * 4 + size_of::<ImageArgs>());

/// `RcConfigureArgs` in `cuda/device/router_cycles.cu`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ConfigureArgs {
    pub state: u64,
    pub claims: u64,
    pub image: u64,
    pub coefficients: [u64; SHAPES],
    pub factor_tables: [u64; FACTORS],
    pub factor_lens: [u32; FACTORS],
    pub kind: [u32; FACTORS],
    pub sources: [u32; SHAPES],
    pub additive_role: u32,
}

/// `RcFinishArgs` in `cuda/device/router_cycles.cu`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct FinishArgs {
    pub state: u64,
    pub r_cycle: u64,
    pub out: u64,
    pub bind: u64,
    /// The schedule's status field, which an inconsistent singular round sets
    /// to `(op + 1, kind)` with the kind of [`Failure::RoundSum`] when no
    /// earlier op failed the batch.
    pub status: u64,
    /// The round's schedule op index.
    pub op: u64,
    pub blocks: u32,
    pub round: u32,
    pub inv_a: [u64; 2],
    pub inv_a1: [u64; 2],
    pub a4: [u64; 2],
}

/// `RcEndpointArgs` in `cuda/device/router_cycles.cu`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct EndpointArgs {
    pub words: [u64; MAX_WORDS],
    pub index: u64,
    pub image: u64,
    pub scratch: u64,
    pub draws: [u64; LOG_T_MAX as usize],
    pub cycles: u64,
    pub prefix: u64,
    pub crossings: [u64; 2],
    pub history_fault: u64,
    pub hist: u64,
    pub hist_cap: u64,
    pub words_len: u32,
    pub blocks: u32,
    pub log_t: u32,
    pub pad: u32,
    pub layout: ImageArgs,
}

/// `RcTerminalArgs` in `cuda/device/router_cycles.cu`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct TerminalArgs {
    pub bank: u64,
    pub state: u64,
    pub out: u64,
    pub bind: u64,
    pub stride: u64,
    pub endpoint: u64,
    pub image: u64,
    pub first: u32,
    pub len: u32,
    pub codes: [u32; OPENINGS_PER_OP],
    pub layout: ImageArgs,
}

const _: () =
    assert!(size_of::<ConfigureArgs>() == (3 + SHAPES + FACTORS) * 8 + (14 + FACTORS) * 4);
const _: () = assert!(size_of::<FinishArgs>() == 6 * 8 + 2 * 4 + 6 * 8);
const _: () = assert!(
    size_of::<TerminalArgs>() == 7 * 8 + (2 + OPENINGS_PER_OP) * 4 + size_of::<ImageArgs>()
);
const _: () = assert!(
    size_of::<EndpointArgs>()
        == (MAX_WORDS + 10 + LOG_T_MAX as usize) * 8 + 4 * 4 + size_of::<ImageArgs>()
);

/// One kernel launch of a folded step.
#[derive(Clone, Copy)]
#[cfg_attr(
    not(any(feature = "cuda", test)),
    expect(dead_code, reason = "read by the CUDA launch and the host model")
)]
pub(crate) enum Launch<'a> {
    Configure(&'a ConfigureArgs),
    Round(&'a RoundArgs),
    Finish(&'a FinishArgs),
    Endpoint(&'a EndpointArgs),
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

/// The CUDA launchers of `cuda/device/router_cycles.cu`.
pub(crate) struct Cuda;

impl Kernels for Cuda {
    unsafe fn launch(&self, launch: Launch<'_>, stream: Handle) -> Status {
        // SAFETY: forwarded from this function's contract; each launcher copies
        // its arguments by value.
        unsafe { raw::launch(launch, stream) }
    }
}

#[cfg(feature = "cuda")]
mod raw {
    use super::{c_void, EndpointArgs, ImageArgs, TerminalArgs};
    use super::{ConfigureArgs, FinishArgs, Handle, Launch, RoundArgs, Status};
    extern "C" {
        fn bjg_router_cycles_image(
            args: *const ImageArgs,
            input: *const c_void,
            output: *mut c_void,
            stream: Handle,
        ) -> Status;
        fn bjg_router_cycles_configure(args: *const ConfigureArgs, stream: Handle) -> Status;
        fn bjg_router_cycles_round(args: *const RoundArgs, stream: Handle) -> Status;
        fn bjg_router_cycles_finish(args: *const FinishArgs, stream: Handle) -> Status;
        fn bjg_router_cycles_endpoint(args: *const EndpointArgs, stream: Handle) -> Status;
        fn bjg_router_cycles_terminal(args: *const TerminalArgs, stream: Handle) -> Status;
    }

    pub(super) unsafe fn build_image(
        args: &ImageArgs,
        input: *const c_void,
        output: *mut c_void,
        stream: Handle,
    ) -> Status {
        crate::device::telemetry::called("bjg_router_cycles_image");
        // SAFETY: the caller validated the device row and output extents.
        unsafe { bjg_router_cycles_image(args, input, output, stream) }
    }

    /// # Safety
    /// As for [`super::Kernels::launch`].
    pub(super) unsafe fn launch(launch: Launch<'_>, stream: Handle) -> Status {
        let (name, status) = match launch {
            // SAFETY: forwarded from the caller; each launcher copies its arguments.
            Launch::Configure(args) => ("bjg_router_cycles_configure", unsafe {
                bjg_router_cycles_configure(args, stream)
            }),
            // SAFETY: as above.
            Launch::Round(args) => ("bjg_router_cycles_round", unsafe {
                bjg_router_cycles_round(args, stream)
            }),
            // SAFETY: as above.
            Launch::Finish(args) => ("bjg_router_cycles_finish", unsafe {
                bjg_router_cycles_finish(args, stream)
            }),
            // SAFETY: as above.
            Launch::Endpoint(args) => ("bjg_router_cycles_endpoint", unsafe {
                bjg_router_cycles_endpoint(args, stream)
            }),
            // SAFETY: as above.
            Launch::Terminal(args) => ("bjg_router_cycles_terminal", unsafe {
                bjg_router_cycles_terminal(args, stream)
            }),
        };
        crate::device::telemetry::called(name);
        status
    }
}

#[cfg(not(feature = "cuda"))]
mod raw {
    use super::{c_void, Handle, ImageArgs, Launch, Status};
    use crate::device::ffi::ERROR_NO_DEVICE;

    pub(super) unsafe fn build_image(
        _: &ImageArgs,
        _: *const c_void,
        _: *mut c_void,
        _: Handle,
    ) -> Status {
        crate::device::ffi::unlinked()
    }

    /// # Safety
    /// Never touches memory; a featureless build has no device.
    pub(super) unsafe fn launch(_: Launch<'_>, _: Handle) -> Status {
        ERROR_NO_DEVICE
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

fn raw_f128(value: F128) -> [u64; 2] {
    let bits = value.to_raw();
    [bits as u64, (bits >> 64) as u64]
}

/// The interpolation constants of the finish kernel: `1/α`, `1/(α + 1)`, `α^4`.
fn node_constants() -> Option<[[u64; 2]; 3]> {
    let alpha = F128::from_raw(2);
    let inv_a = alpha.inverse()?;
    let inv_a1 = (alpha + F128::from_raw(1)).inverse()?;
    Some([inv_a, inv_a1, F128::from_raw(16)].map(raw_f128))
}

/// The schedule's status field, where a producer kernel fails the batch at
/// its op (see [`ProducerStep::status`]).
pub(crate) trait StatusField {
    fn status(&self) -> *mut c_void;
}

impl StatusField for ProducerStep<'_> {
    fn status(&self) -> *mut c_void {
        ProducerStep::status(self)
    }
}

/// The checked launches of a plan over fixed tables.
pub(crate) struct RouterCyclesCore<'a, T> {
    plan: &'a RouterCyclesPlan,
    image: &'a RouterCyclesImage,
    tables: Regions<T>,
    windows: Vec<[usize; 3]>,
}

impl<'a, T: Table> RouterCyclesCore<'a, T> {
    /// Refuses a word count other than the image's, short or read-only banks
    /// and state, a public table other than the plan's, a missing digit or
    /// flag table the image reads, and overlapping writable regions.
    pub(crate) fn new(
        plan: &'a RouterCyclesPlan,
        image: &'a RouterCyclesImage,
        tables: Regions<T>,
    ) -> Result<Self, ScheduleError> {
        let cycles = 1_usize << plan.log_t;
        let [a, b] = plan.bank_fields();
        let layout = image.layout();
        let writable = [tables.banks[0], tables.banks[1], tables.state]
            .into_iter()
            .all(|t| !t.region().read_only);
        let resident = tables.resident.is_some();
        let digits_ok = match (layout.digits, tables.digits) {
            (0, _) => true,
            (count, Some(raw)) => cycles
                .checked_mul(count as usize)
                .is_some_and(|entries| raw.len >= entries.div_ceil(4)),
            (_, None) => resident,
        };
        let flags_ok = !layout.has_additive
            || resident
            || tables.flags.is_some_and(|f| f.len >= cycles.div_ceil(64));
        let valid = writable
            && tables.words.len() == layout.words as usize
            && tables.words.iter().all(|w| w.len == cycles)
            && tables.index.len == cycles
            && digits_ok
            && flags_ok
            && resident == image.resident.is_some()
            && resident == plan.openings.is_some()
            && resident == tables.endpoint.is_some()
            && tables.resident.is_none_or(|r| {
                r.cycles == cycles
                    && r.prefix.is_power_of_two()
                    && r.prefix <= cycles
                    && ((r.crossings[0] == 0 && r.crossings[1] == 0) || r.prefix == cycles)
            })
            && tables.endpoint.is_none_or(|table| {
                let region = table.region();
                !region.read_only && region.fields >= endpoint_fields(plan.log_t)
            })
            && plan.openings.as_ref().is_none_or(|openings| {
                openings.iter().all(|&opening| {
                    image.opening_code(opening).is_some()
                        && (plan.additive || opening != RouterCyclesOpening::Exit)
                })
            })
            && layout.has_additive == plan.additive
            && tables.image.region().fields >= image.device_fields()
            && tables.public.region().fields >= plan.public_fields()
            && tables.banks[0].region().fields >= a * COLUMNS
            && tables.banks[1].region().fields >= b * COLUMNS
            && tables.state.region().fields >= FIELDS
            && disjoint(tables.fields().map(Table::region));
        let windows = plan.cycle_windows();
        valid
            .then_some(Self {
                plan,
                image,
                tables,
                windows,
            })
            .ok_or(ScheduleError::at(0, Failure::TableShape))
    }

    /// Matches the step's op against the plan, checks that the step holds
    /// exactly the draws the schedule has taken there, and enqueues its launches.
    pub(crate) fn enqueue<S: Slots<T> + StatusField>(
        &self,
        step: &S,
        kernels: &impl Kernels,
    ) -> Result<(i32, u8), Failure> {
        let planned = self.plan.step_for(step.index(), step.op())?;
        let draws = self.plan.draws_at(planned);
        let last = draws.checked_sub(1).ok_or(Failure::TableShape)?;
        match (step.draw(last), step.draw(draws)) {
            (Err(kind), _) => return Err(kind),
            (Ok(_), Ok(_)) => return Err(Failure::TableShape),
            (Ok(_), Err(_)) => {}
        }
        match planned {
            RouterCyclesStep::Round { round, bind } => self.round(step, kernels, round, bind),
            RouterCyclesStep::Terminal { first, len, bind } => {
                self.terminal(step, kernels, first, len, bind)
            }
        }
    }

    fn address(step: &impl Slots<T>, table: T) -> Result<u64, Failure> {
        step.input(table).map(|p| p.addr() as u64)
    }

    fn round(
        &self,
        step: &(impl Slots<T> + StatusField),
        kernels: &impl Kernels,
        round: usize,
        bind: Option<usize>,
    ) -> Result<(i32, u8), Failure> {
        let _span = tracing::info_span!("cuda.router_cycles.round", round).entered();
        let tables = &self.tables;
        let plan = self.plan;
        let state = Self::address(step, tables.state)?;
        let public = Self::address(step, tables.public)?;
        let (out, stream) = step.destination();
        let mut launches = Vec::with_capacity(3);
        let configure;
        if round == 0 {
            let image = self.image.args();
            let mut args = ConfigureArgs {
                state,
                claims: public + (plan.log_t * size_of::<F128>()) as u64,
                image: Self::address(step, tables.image)?,
                factor_tables: image.factor_tables,
                factor_lens: image.factor_lens,
                kind: self.image.kinds(),
                sources: image.sources,
                additive_role: u32::from(plan.additive) * 4 + u32::from(!plan.additive) * 255,
                ..ConfigureArgs::default()
            };
            for (slot, &member) in args.coefficients.iter_mut().zip(&plan.members) {
                *slot = step
                    .draw(plan.coefficient_draw(member).ok_or(Failure::TableShape)?)?
                    .addr() as u64;
            }
            configure = args;
            launches.push(Launch::Configure(&configure));
        }
        let native = self.native_args(step, round, public, state)?;
        launches.push(Launch::Round(&native));
        let [inv_a, inv_a1, a4] = node_constants().ok_or(Failure::Sink)?;
        let finish = FinishArgs {
            state,
            r_cycle: public,
            out: out.addr() as u64,
            bind: bind
                .map(|d| step.draw(d))
                .transpose()?
                .map_or(0, |p| p.addr() as u64),
            status: step.status().addr() as u64,
            op: step.index() as u64,
            blocks: native.blocks,
            round: round as u32,
            inv_a,
            inv_a1,
            a4,
        };
        launches.push(Launch::Finish(&finish));
        // SAFETY: every address is a leased input, a resident read-only
        // expansion table, this step's draw or the schedule's status field,
        // sized and disjoint as `new` checked.
        Ok((
            unsafe { launch_all(kernels, stream, &launches) },
            DEGREE as u8,
        ))
    }

    fn native_args(
        &self,
        step: &impl Slots<T>,
        round: usize,
        public: u64,
        state: u64,
    ) -> Result<RoundArgs, Failure> {
        let plan = self.plan;
        let tables = &self.tables;
        // Both fused launches address the same quads and the same per-block grid.
        let fused = plan.log_t >= 3 && round < 2;
        let window = if fused { 1 } else { round };
        let [lo_offset, lo_bits, hi_offset] =
            *self.windows.get(window).ok_or(Failure::TableShape)?;
        let eq_base = public + ((plan.log_t + SHAPES) * size_of::<F128>()) as u64;
        let cycles = 1_u64 << plan.log_t;
        let prefix = tables.resident.map_or(cycles, |r| r.prefix as u64);
        let pair_counts = |round| {
            let span = 2_u64 << round;
            let pairs = cycles / span;
            let prefix_pairs = prefix.div_ceil(span);
            (pairs, prefix_pairs, pairs.min(prefix_pairs + 1))
        };
        let (pairs, prefix_pairs, work) = pair_counts(window);
        let blocks = work.div_ceil(THREADS).min(MAX_BLOCKS as u64) as u32;
        let first_write = plan.first_write();
        let decoded = round <= first_write;
        let [a_fields, b_fields] = plan.bank_fields();
        let bank = |a: bool| -> Result<(u64, u64), Failure> {
            let (table, fields) = if a {
                (tables.banks[0], a_fields)
            } else {
                (tables.banks[1], b_fields)
            };
            Ok((Self::address(step, table)?, fields as u64))
        };
        let (write, write_stride) = if round >= first_write {
            bank(plan.writes_a(round))?
        } else {
            (0, 0)
        };
        let (read, read_stride) = if fused {
            // Before the first bank write, bank A holds the bivariate grid.
            bank(true)?
        } else if decoded {
            (0, 0)
        } else {
            bank(plan.writes_a(round - 1))?
        };
        // A compressed bank ends with a representative of its remaining entries.
        let read_last = if decoded {
            0
        } else {
            2 * pair_counts(round - 1).2 - 1
        };
        let mut words = [0; MAX_WORDS];
        for (slot, word) in words.iter_mut().zip(&tables.words) {
            *slot = word.address as u64;
        }
        let mut draws = [0; DECODED_ROUNDS];
        if decoded {
            for (k, slot) in draws.iter_mut().enumerate().take(round) {
                *slot = step.draw(plan.start + k)?.addr() as u64;
            }
        } else {
            draws[0] = step.draw(plan.start + round - 1)?.addr() as u64;
        }
        Ok(RoundArgs {
            words,
            index: tables.index.address as u64,
            digits: tables.digits.map_or(0, |d| d.address as u64),
            flags: tables.flags.map_or(0, |f| f.address as u64),
            rows: tables.resident.map_or(0, |r| r.rows),
            cycles,
            image: Self::address(step, tables.image)?,
            state,
            eq: eq_base,
            read,
            write,
            r_cycle: public + (round * size_of::<F128>()) as u64,
            draws,
            pairs,
            prefix_pairs,
            read_last,
            read_stride,
            write_stride,
            lo_offset: lo_offset as u64,
            hi_offset: hi_offset as u64,
            crossings: tables.resident.map_or([0; 2], |r| r.crossings),
            history_fault: tables.resident.map_or(0, |r| r.history_fault),
            lo_bits: lo_bits as u32,
            bound: if decoded { round as u32 } else { 1 },
            decoded: u32::from(decoded),
            blocks,
            layout: self.image.args(),
        })
    }

    fn terminal(
        &self,
        step: &impl Slots<T>,
        kernels: &impl Kernels,
        first: usize,
        len: usize,
        bind: usize,
    ) -> Result<(i32, u8), Failure> {
        let _span = tracing::info_span!("cuda.router_cycles.terminal", first, len).entered();
        let plan = self.plan;
        let a = plan.writes_a(plan.log_t - 1);
        let table = self.tables.banks[usize::from(!a)];
        let stride = plan.bank_fields()[usize::from(!a)];
        // The bank not written by the final round is dead once terminal openings begin
        // and serves as zero-allocation scratch for the endpoint PC histogram.
        let dead_bank = self.tables.banks[usize::from(a)];
        let dead_fields = plan.bank_fields()[usize::from(a)] * COLUMNS;
        let (out, stream) = step.destination();
        let mut args = TerminalArgs {
            bank: Self::address(step, table)?,
            state: Self::address(step, self.tables.state)?,
            out: out.addr() as u64,
            bind: step.draw(bind)?.addr() as u64,
            stride: stride as u64,
            first: first as u32,
            len: len as u32,
            ..TerminalArgs::default()
        };
        let mut launches = Vec::with_capacity(2);
        let endpoint_args;
        if let (Some(openings), Some(scratch), Some(resident)) =
            (&plan.openings, self.tables.endpoint, self.tables.resident)
        {
            let scratch = Self::address(step, scratch)?;
            args.image = Self::address(step, self.tables.image)?;
            args.layout = self.image.args();
            args.endpoint = scratch;
            for (code, &opening) in args.codes.iter_mut().zip(&openings[first..first + len]) {
                *code = self
                    .image
                    .opening_code(opening)
                    .ok_or(Failure::TableShape)?;
            }
            if first == 0 {
                let log_t = plan.log_t;
                let mut draws = [0; LOG_T_MAX as usize];
                for (i, dst) in draws[..log_t].iter_mut().enumerate() {
                    *dst = step.draw(plan.start + i)?.addr() as u64;
                }
                endpoint_args = EndpointArgs {
                    words: resident.words,
                    index: resident.index,
                    image: args.image,
                    scratch,
                    draws,
                    cycles: resident.cycles as u64,
                    prefix: resident.prefix as u64,
                    crossings: resident.crossings,
                    history_fault: resident.history_fault,
                    hist: Self::address(step, dead_bank)?,
                    hist_cap: dead_fields as u64,
                    words_len: resident.word_count as u32,
                    log_t: log_t as u32,
                    blocks: (resident.prefix + usize::from(resident.prefix < resident.cycles))
                        .div_ceil(THREADS as usize)
                        .min(MAX_BLOCKS) as u32,
                    pad: 0,
                    layout: args.layout,
                };
                launches.push(Launch::Endpoint(&endpoint_args));
            }
        }
        launches.push(Launch::Terminal(&args));
        // SAFETY: the bank holds two fields per column; the leased endpoint
        // scratch holds its reduced fields and every block partial.
        let status = unsafe { launch_all(kernels, stream, &launches) };
        Ok((status, 0))
    }
}

/// Whether no two writable regions overlap, and no read-only one overlaps a
/// writable one.
fn disjoint(regions: impl Iterator<Item = Region>) -> bool {
    super::outer::compatible(regions)
}

/// The graph nodes of one batch: one schedule interpreter kernel per
/// interpreted span, the producer's kernels, and one grind kernel per grind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraphNodes {
    pub interpreters: usize,
    pub producer: usize,
    pub grinds: usize,
    /// Spans of the lowered schedule, which is what
    /// [`PreparedSchedule::launches`] counts for [`TailMode::PerRound`].
    pub spans: usize,
}

impl GraphNodes {
    pub fn total(&self) -> usize {
        self.interpreters + self.producer + self.grinds
    }
}

/// The kernels of one batch of `plan` lowered as `lowered`.
fn graph_nodes(lowered: &SchedulePlan, plan: &RouterCyclesPlan) -> GraphNodes {
    let spans = &lowered.spans;
    let count = |f: fn(&Step) -> bool| spans.iter().filter(|s| f(&s.step)).count();
    GraphNodes {
        interpreters: count(|s| matches!(s, Step::Interpret(_))),
        producer: plan.producer_launches(),
        grinds: count(|s| matches!(s, Step::Grind(_))),
        spans: spans.len(),
    }
}

fn endpoint_fields(log_t: usize) -> usize {
    (1 << (log_t / 2)) + (1 << log_t.div_ceil(2)) + SCANNED_FIELDS * (MAX_BLOCKS + 1)
}

#[derive(Clone, Copy, Debug)]
pub struct RouterCyclesResident {
    pub(crate) words: [u64; MAX_WORDS],
    pub(crate) index: u64,
    pub(crate) rows: u64,
    pub(crate) cycles: usize,
    pub(crate) prefix: usize,
    pub(crate) word_count: usize,
    pub(crate) sheets: usize,
    pub(crate) crossings: [u64; 2],
    pub(crate) history_fault: u64,
    pub(crate) image: u64,
    pub(crate) image_bytes: u64,
    pub(crate) image_endpoints: u64,
    pub(crate) row_count: u64,
    pub(crate) endpoint: u64,
}

impl RouterCyclesResident {
    fn new(
        ctx: &ProofContext,
        trace: &ExpandedTrace,
        selectors: &SelectorProgram,
        log_t: usize,
        crossings: Option<&CrossingMaps>,
    ) -> Result<Self, ScheduleError> {
        let source = Resident::of(trace).ok_or(ScheduleError::at(0, Failure::TableShape))?;
        let cycles = 1 << log_t;
        let word_count = trace.words().len();
        let sheets = trace.rows().map_or(0, |rows| rows.native / cycles);
        if word_count > MAX_WORDS || sheets < selectors.sheets {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        let rows = source.rows_address(ctx, &selectors.origin, sheets, cycles)?;
        let mut words = [0; MAX_WORDS];
        for (out, word) in words.iter_mut().zip(trace.words()) {
            *out = word.device().addr() as u64;
        }
        let (crossing_addrs, history_fault, has_crossings) = match crossings {
            Some(maps) if maps.any_present() => (
                maps.addresses.map(|addr| addr.addr() as u64),
                maps.fault_address.addr() as u64,
                true,
            ),
            _ => ([0; 2], 0, false),
        };
        // With either count tail uncertified, scan the full cycle domain.
        let prefix = if has_crossings {
            cycles
        } else {
            trace.constant_suffix().unwrap_or(cycles)
        };
        Ok(Self {
            words,
            index: source.index_address().addr() as u64,
            rows: rows.addr() as u64,
            cycles,
            prefix,
            word_count,
            sheets,
            crossings: crossing_addrs,
            history_fault,
            image: 0,
            image_bytes: 0,
            image_endpoints: 0,
            row_count: 0,
            endpoint: 0,
        })
    }
}

/// The arena tables a program declares.
#[derive(Clone, Copy, Debug)]
struct Ids {
    image: TableId<F128>,
    endpoint: Option<TableId<F128>>,
    public: TableId<F128>,
    banks: [TableId<F128>; 2],
    state: TableId<F128>,
    digits: Option<(TableId<u64>, usize)>,
    flags: Option<(TableId<u64>, usize)>,
}

impl Ids {
    /// Declares the run's tables live over `live`.
    fn declare(
        shape: &mut Shape,
        plan: &RouterCyclesPlan,
        image_fields: usize,
        digit_columns: usize,
        live: &RangeInclusive<u32>,
    ) -> Result<Self, ScheduleError> {
        let cycles = 1_usize << plan.log_t;
        let resident = plan.openings.is_some();
        let [a, b] = plan.bank_fields();
        let mut fields = |len: usize| shape.table::<F128>(len, live.clone());
        let image_id = fields(image_fields)?;
        let endpoint = resident
            .then(|| fields(endpoint_fields(plan.log_t)))
            .transpose()?;
        let public = fields(plan.public_fields())?;
        let banks = [fields(a * COLUMNS)?, fields(b * COLUMNS)?];
        let state = fields(FIELDS)?;
        let mut words = |len: usize| shape.table::<u64>(len, live.clone()).map(|id| (id, len));
        let digit_len = cycles
            .checked_mul(digit_columns)
            .ok_or(ScheduleError::at(0, Failure::TableShape))?
            .div_ceil(4);
        let digits = (!resident && digit_columns != 0)
            .then(|| words(digit_len))
            .transpose()?;
        let flags = (!resident && plan.additive)
            .then(|| words(cycles.div_ceil(64)))
            .transpose()?;
        Ok(Self {
            image: image_id,
            endpoint,
            public,
            banks,
            state,
            digits,
            flags,
        })
    }
}

/// A validated `router.cycles` schedule together with its lowering, its
/// image and the arena tables of a run. Only [`Self::prepare`] runs it, so
/// the producer always executes against the commands lowered from the
/// schedule it validated, with the member coefficients and claims of that
/// schedule's [`BatchClaim`].
#[derive(Debug)]
pub struct RouterCyclesProgram {
    layout: RouterCyclesLayout,
    image: RouterCyclesImage,
}

/// The arena and lowered commands of the cycle batch for runtime images.
#[derive(Debug)]
pub struct RouterCyclesLayout {
    plan: RouterCyclesPlan,
    lowered: SchedulePlan,
    image_fields: usize,
    ids: Ids,
}

/// The host inputs of one run.
#[derive(Clone, Copy)]
pub struct RouterCyclesInputs<'a> {
    /// The resident expansion: its words feed the decoded rounds. Lend it
    /// from [`CudaSession::with_expanded_trace`](crate::CudaSession::with_expanded_trace),
    /// whose lock keeps every WHIR write out of its memory while the
    /// prepared unit borrows it.
    pub trace: &'a ExpandedTrace,
    /// The cycle point of the batch's equality factor, `log T` fields.
    pub r_cycle: &'a [F128],
    /// Each native member's input claim in batch claim order.
    pub claims: &'a [F128],
    /// [`digit_words`] of the trace, or empty when the image reads no digits.
    pub digits: &'a [u64],
    /// The additive flags, bit `c % 64` of word `c / 64`, or empty without
    /// the additive column.
    pub flags: &'a [u64],
}

impl RouterCyclesProgram {
    /// Validates `schedule` at the shape's `log T` (see [`RouterCyclesPlan::new`])
    /// and checks that `image` matches its additive column, all before touching
    /// `shape`. Then declares the run's tables live over `live` and lowers the
    /// schedule into the same shape. When either step fails, the shape
    /// withdraws every table this call declared, so it plans as before.
    pub fn new(
        shape: &mut Shape,
        schedule: Schedule,
        image: RouterCyclesImage,
        live: RangeInclusive<u32>,
    ) -> Result<Self, ScheduleError> {
        let log_t = shape.log_t() as usize;
        let plan = RouterCyclesPlan::new(&schedule, log_t, image.layout().has_additive)?;
        let layout = RouterCyclesLayout::build(
            shape,
            schedule,
            plan,
            image.device_fields(),
            image.layout().digits as usize,
            live,
        )?;
        Ok(Self { layout, image })
    }

    pub fn plan(&self) -> &RouterCyclesPlan {
        self.layout.plan()
    }

    pub fn graph_nodes(&self) -> GraphNodes {
        self.layout.graph_nodes()
    }

    pub fn prepare<'p, 't>(
        &'p self,
        ctx: &ProofContext,
        inputs: RouterCyclesInputs<'t>,
    ) -> Result<RouterCycles<'p, 't>, ScheduleError> {
        self.layout.prepare(ctx, &self.image, inputs)
    }
}

struct DeviceImage {
    table: DeviceTable<F128>,
    _program_input: Option<DeviceTable<F128>>,
}

impl DeviceImage {
    fn prepare(
        ctx: &ProofContext,
        output: TableId<F128>,
        image: &RouterCyclesImage,
        cache: Option<&StreamInputs>,
    ) -> Result<Self, GpuError> {
        let _span = tracing::info_span!("cuda.router_cycles.image").entered();
        let table = ctx.reserve(output, image.device_fields())?;
        let prefix =
            DeviceTable::<F128>::new(ctx.clone(), table.lease.clone(), image.values().len());
        ctx.stage_table(&prefix, image.values())?;
        let input = match image
            .resident
            .as_ref()
            .and_then(|p| p.input.map(|id| (p, id)))
        {
            Some((program, id)) => {
                let fields = program.packed();
                let input = if let Some(cache) = cache {
                    cache.fields(ctx, id, fields.len(), fields)?
                } else {
                    let rows = ctx.reserve(id, fields.len())?;
                    ctx.stage_table(&rows, fields)?;
                    rows.into_read_only()
                };
                let args = image.args();
                ctx.launch(
                    "bjg_router_cycles_image",
                    [&input, &table].into_iter(),
                    |stream| {
                        // SAFETY: three input fields per row, an initialized prefix and
                        // both disjoint output sections fit in the leased tables.
                        unsafe {
                            raw::build_image(&args, input.device(), table.device_mut(), stream)
                        }
                    },
                )?;
                Some(input)
            }
            None => None,
        };
        Ok(Self {
            table: table.into_read_only(),
            _program_input: input,
        })
    }
}

impl RouterCyclesLayout {
    /// Declares space for the router's runtime image and canonical openings at
    /// the batch boundary. The schedule includes all hosted members' slots.
    pub fn declare(
        shape: &mut Shape,
        schedule: Schedule,
        openings: &[RouterCyclesOpening],
        image_fields: usize,
        native_members: [usize; SHAPES],
        additive: bool,
        live: RangeInclusive<u32>,
    ) -> Result<Self, ScheduleError> {
        let plan = RouterCyclesPlan::build(
            &schedule,
            shape.log_t() as usize,
            additive,
            native_members,
            Some(openings),
        )?;
        Self::build(shape, schedule, plan, image_fields, 0, live)
    }

    fn build(
        shape: &mut Shape,
        schedule: Schedule,
        plan: RouterCyclesPlan,
        image_fields: usize,
        digits: usize,
        live: RangeInclusive<u32>,
    ) -> Result<Self, ScheduleError> {
        let (ids, lowered) = shape.declare_or_withdraw(|shape| {
            let ids = Ids::declare(shape, &plan, image_fields, digits, &live)?;
            Ok::<_, ScheduleError>((ids, SchedulePlan::with_fused_grinds(shape, schedule)?))
        })?;
        Ok(Self {
            plan,
            lowered,
            image_fields,
            ids,
        })
    }

    pub fn plan(&self) -> &RouterCyclesPlan {
        &self.plan
    }

    pub fn schedule(&self) -> &Schedule {
        &self.lowered.schedule
    }

    pub fn graph_nodes(&self) -> GraphNodes {
        graph_nodes(&self.lowered, &self.plan)
    }

    /// Uploads the image, the public values, the digits and the flags into
    /// this program's tables, reserves the banks and the state, and prepares
    /// the lowered schedule, all in `ctx`. The unit borrows `inputs.trace` for
    /// its whole life. Refuses inputs of any other length and a trace from
    /// another context.
    pub fn prepare<'p, 't>(
        &'p self,
        ctx: &ProofContext,
        image: &'p RouterCyclesImage,
        inputs: RouterCyclesInputs<'t>,
    ) -> Result<RouterCycles<'p, 't>, ScheduleError> {
        self.prepare_with_crossings(ctx, image, inputs, None)
    }

    /// Like [`Self::prepare`], additionally binding Z2 crossing bitmaps and
    /// their generation fault latch for placed straddle counts after verifying
    /// against the independently reserved `expected_invocation`.
    pub(crate) fn prepare_with_crossings<'p, 't>(
        &'p self,
        ctx: &ProofContext,
        image: &'p RouterCyclesImage,
        inputs: RouterCyclesInputs<'t>,
        crossings: Option<(CrossingMaps, u64)>,
    ) -> Result<RouterCycles<'p, 't>, ScheduleError> {
        let plan = &self.plan;
        let ids = self.ids;
        let refuse = || ScheduleError::at(0, Failure::TableShape);
        let trace = inputs.trace;
        let same = trace.words().iter().all(|w| ctx.same_context(&w.ctx))
            && ctx.same_context(&trace.index().ctx);
        let expected = |id: Option<(TableId<u64>, usize)>| id.map_or(0, |(_, len)| len);
        let valid = same
            && inputs.r_cycle.len() == plan.log_t
            && inputs.claims.len() == plan.claim.inputs.len as usize
            && image.device_fields() <= self.image_fields
            && image.resident.is_some() == plan.openings.is_some()
            && inputs.digits.len() == expected(ids.digits)
            && inputs.flags.len() == expected(ids.flags);
        if !valid {
            return Err(refuse());
        }
        let crossings = match crossings {
            Some((maps, expected_invocation)) => {
                if !maps.matches_trace(ctx, trace, plan.log_t, expected_invocation) {
                    return Err(refuse());
                }
                Some(maps)
            }
            None => None,
        };
        let resident = image
            .resident
            .as_ref()
            .map(|program| {
                RouterCyclesResident::new(
                    ctx,
                    trace,
                    &program.selectors,
                    plan.log_t,
                    crossings.as_ref(),
                )
            })
            .transpose()?;
        let mut public = inputs.r_cycle.to_vec();
        public.extend(plan.members.iter().map(|&member| inputs.claims[member]));
        public.extend(plan.cycle_equality(inputs.r_cycle).ok_or_else(refuse)?);
        let upload = |id, values: &[F128]| {
            let table = ctx.reserve(id, values.len())?;
            ctx.stage_table(&table, values)?;
            Ok::<_, GpuError>(table.into_read_only())
        };
        let raw = |id: Option<(TableId<u64>, usize)>, values: &[u64]| {
            id.map(|(id, _)| {
                DeviceTable::from_host(ctx, id, values).map(DeviceTable::into_read_only)
            })
            .transpose()
        };
        let image_table = DeviceImage::prepare(
            ctx,
            ids.image,
            image,
            trace.rows().and_then(|r| r.stream.as_deref()),
        )?;
        let endpoint = ids
            .endpoint
            .map(|id| ctx.reserve(id, endpoint_fields(plan.log_t)))
            .transpose()?;
        let image_args = image.args();
        let resident = resident.map(|mut r| {
            r.image = image_table.table.device().addr() as u64;
            r.image_bytes = image_args.bytes;
            r.image_endpoints = image_args.endpoints;
            r.row_count = image_args.row_count;
            r.endpoint = endpoint.as_ref().map_or(0, |e| e.device().addr() as u64);
            r
        });
        let [a, b] = plan.bank_fields();
        let unit = RouterCycles {
            layout: self,
            image_descriptor: image,
            schedule: self.lowered.prepare(ctx)?,
            claims: inputs.claims.to_vec(),
            trace,
            digits: raw(ids.digits, inputs.digits)?,
            flags: raw(ids.flags, inputs.flags)?,
            image: image_table,
            resident,
            crossings,
            endpoint,
            public: upload(ids.public, &public)?,
            banks: [
                ctx.reserve(ids.banks[0], a * COLUMNS)?,
                ctx.reserve(ids.banks[1], b * COLUMNS)?,
            ],
            state: ctx.reserve(ids.state, FIELDS)?,
        };
        drop(unit.producer()?);
        Ok(unit)
    }
}

/// A [`RouterCyclesProgram`] prepared in one proof context: its lowered
/// commands and every table a run reads or writes, none of which a caller
/// can replace. It borrows the expanded trace rather than holding its tables,
/// so it cannot outlive the borrow that
/// [`CudaSession::with_expanded_trace`](crate::CudaSession::with_expanded_trace)
/// lends.
pub struct RouterCycles<'p, 't> {
    layout: &'p RouterCyclesLayout,
    image_descriptor: &'p RouterCyclesImage,
    schedule: PreparedSchedule<'p>,
    claims: Vec<F128>,
    trace: &'t ExpandedTrace,
    digits: Option<DeviceTable<u64>>,
    flags: Option<DeviceTable<u64>>,
    image: DeviceImage,
    resident: Option<RouterCyclesResident>,
    crossings: Option<CrossingMaps>,
    endpoint: Option<DeviceTable<F128>>,
    public: DeviceTable<F128>,
    banks: [DeviceTable<F128>; 2],
    state: DeviceTable<F128>,
}

pub(crate) trait CycleAttachmentProducer {
    fn collect_inputs<'a>(&'a self, inputs: &mut Vec<&'a DeviceTable<F128>>);

    fn enqueue_round(
        &self,
        step: &ProducerStep<'_>,
        resident: RouterCyclesResident,
        round: usize,
        first_round_draw: usize,
        coefficient_draw: usize,
        degree: u8,
    ) -> Result<Status, Failure>;

    fn enqueue_terminal(
        &self,
        step: &ProducerStep<'_>,
        resident: RouterCyclesResident,
        first_round_draw: usize,
        first: usize,
        len: usize,
        offset: usize,
    ) -> Result<Status, Failure>;
}

impl CycleAttachmentProducer for HostedCycles {
    fn collect_inputs<'a>(&'a self, inputs: &mut Vec<&'a DeviceTable<F128>>) {
        inputs.extend(self.inputs());
    }

    fn enqueue_round(
        &self,
        step: &ProducerStep<'_>,
        resident: RouterCyclesResident,
        round: usize,
        first_round_draw: usize,
        coefficient_draw: usize,
        degree: u8,
    ) -> Result<Status, Failure> {
        self.enqueue_round(
            step,
            resident,
            round,
            first_round_draw,
            coefficient_draw,
            degree,
        )
    }

    fn enqueue_terminal(
        &self,
        step: &ProducerStep<'_>,
        resident: RouterCyclesResident,
        first_round_draw: usize,
        first: usize,
        len: usize,
        offset: usize,
    ) -> Result<Status, Failure> {
        self.enqueue_terminal(step, resident, first_round_draw, first, len, offset)
    }
}

pub(crate) struct HostedCycleMember<'a> {
    pub(crate) index: usize,
    pub(crate) openings: Range<usize>,
    pub(crate) producer: &'a dyn CycleAttachmentProducer,
}

impl RouterCycles<'_, '_> {
    /// Runs the batch from `start`. `values` must hold the claims this unit
    /// uploaded at the batch claim's input slots. A singular round whose
    /// endpoints do not sum to the running claim fails the run with
    /// [`Failure::RoundSum`] at that round's op.
    pub fn run(
        &self,
        start: &EndState,
        values: &Values,
        mode: TailMode,
    ) -> Result<Run, ScheduleError> {
        let _span =
            tracing::info_span!("cuda.router_cycles.run", log_t = self.layout.plan.log_t).entered();
        self.check_values(values)?;
        let plan = &self.layout.plan;
        if plan.claim.inputs.len as usize != SHAPES
            || plan
                .openings
                .as_ref()
                .is_some_and(|openings| openings.contains(&RouterCyclesOpening::Hosted))
        {
            return Err(ScheduleError::at(0, Failure::ClaimShape));
        }
        let producer = self.producer()?;
        let pending = self
            .schedule
            .submit_router_cycles(start, values, &producer, mode)?;
        pending.finish()
    }

    pub(crate) fn run_hosted(
        &self,
        start: &EndState,
        values: &Values,
        mode: TailMode,
        hosted: &[HostedCycleMember<'_>],
    ) -> Result<Run, ScheduleError> {
        let _span =
            tracing::info_span!("cuda.router_cycles.run", log_t = self.layout.plan.log_t).entered();
        self.check_values(values)?;
        let refuse = || ScheduleError::at(0, Failure::ClaimShape);
        let plan = &self.layout.plan;
        let resident = self.resident.ok_or_else(refuse)?;
        let openings = plan.openings.as_deref().ok_or_else(refuse)?;
        if plan.claim.inputs.len as usize != SHAPES + hosted.len()
            || hosted.iter().enumerate().any(|(i, member)| {
                plan.members.contains(&member.index)
                    || plan.coefficient_draw(member.index).is_none()
                    || hosted[..i]
                        .iter()
                        .any(|earlier| earlier.index == member.index)
                    || openings.get(member.openings.clone()).is_none_or(|slots| {
                        slots
                            .iter()
                            .any(|&slot| slot != RouterCyclesOpening::Hosted)
                    })
            })
            || openings.iter().enumerate().any(|(i, &opening)| {
                opening == RouterCyclesOpening::Hosted
                    && hosted
                        .iter()
                        .filter(|member| member.openings.contains(&i))
                        .count()
                        != 1
            })
        {
            return Err(refuse());
        }
        let mut native = self.producer()?;
        for member in hosted {
            member.producer.collect_inputs(&mut native.inputs);
        }
        let producer = CompositeCyclesProducer {
            native,
            hosted,
            resident,
        };
        let pending = self
            .schedule
            .submit_router_cycles(start, values, &producer, mode)?;
        pending.finish()
    }

    fn check_values(&self, values: &Values) -> Result<(), ScheduleError> {
        if values.read(self.layout.plan.claim.inputs) == Ok(&self.claims[..]) {
            Ok(())
        } else {
            Err(ScheduleError::at(0, Failure::ClaimShape))
        }
    }

    /// Host submissions of a run, as [`PreparedSchedule::launches`] counts them.
    pub fn launches(&self, mode: TailMode) -> Result<usize, ScheduleError> {
        self.schedule.launches(&self.producer()?, mode)
    }

    fn producer(&self) -> Result<RouterCyclesProducer<'_>, ScheduleError> {
        let mut inputs = vec![
            &self.image.table,
            &self.public,
            &self.banks[0],
            &self.banks[1],
            &self.state,
        ];
        inputs.extend(self.endpoint.iter());
        if let Some(crossings) = &self.crossings {
            inputs.push(&crossings.fault);
            inputs.extend(crossings.maps.iter().flatten());
        }
        let regions = Regions {
            words: self.trace.words().iter().map(Raw::from).collect(),
            index: Raw::from(self.trace.index()),
            digits: self.digits.as_ref().map(Raw::from),
            flags: self.flags.as_ref().map(Raw::from),
            image: &self.image.table,
            public: &self.public,
            banks: [&self.banks[0], &self.banks[1]],
            state: &self.state,
            resident: self.resident,
            endpoint: self.endpoint.as_ref(),
        };
        let core = RouterCyclesCore::new(&self.layout.plan, self.image_descriptor, regions)?;
        Ok(RouterCyclesProducer { core, inputs })
    }
}

/// The folded producer over a prepared unit's tables.
struct RouterCyclesProducer<'a> {
    core: RouterCyclesCore<'a, &'a DeviceTable<F128>>,
    inputs: Vec<&'a DeviceTable<F128>>,
}

impl Producer for RouterCyclesProducer<'_> {
    fn inputs(&self) -> &[&DeviceTable<F128>] {
        &self.inputs
    }

    fn enqueue(&self, step: ProducerStep<'_>) -> Result<(i32, u8), Failure> {
        self.core.enqueue(&step, &Cuda)
    }
}

struct CompositeCyclesProducer<'a, 'h> {
    native: RouterCyclesProducer<'a>,
    hosted: &'a [HostedCycleMember<'h>],
    resident: RouterCyclesResident,
}

impl Producer for CompositeCyclesProducer<'_, '_> {
    fn inputs(&self) -> &[&DeviceTable<F128>] {
        self.native.inputs()
    }

    fn enqueue(&self, step: ProducerStep<'_>) -> Result<(i32, u8), Failure> {
        let plan = self.native.core.plan;
        let planned = plan.step_for(step.index(), step.op())?;
        let (mut status, degree) = self.native.core.enqueue(&step, &Cuda)?;
        for member in self.hosted {
            if status != SUCCESS {
                break;
            }
            status = match planned {
                RouterCyclesStep::Round { round, .. } => {
                    let draw = plan
                        .coefficient_draw(member.index)
                        .ok_or(Failure::ClaimShape)?;
                    member.producer.enqueue_round(
                        &step,
                        self.resident,
                        round,
                        plan.first_round_draw(),
                        draw,
                        degree,
                    )?
                }
                RouterCyclesStep::Terminal { first, len, .. } => {
                    let start = first.max(member.openings.start);
                    let end = (first + len).min(member.openings.end);
                    if start >= end {
                        continue;
                    }
                    member.producer.enqueue_terminal(
                        &step,
                        self.resident,
                        plan.first_round_draw(),
                        start - member.openings.start,
                        end - start,
                        start - first,
                    )?
                }
            };
        }
        Ok((status, degree))
    }
}
